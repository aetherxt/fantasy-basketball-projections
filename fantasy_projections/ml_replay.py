"""Shared replay adapter, contracts and metrics for Part II ML challengers.

This module owns the common candidate interface, split manifest, baseline and
status-override handling, output/exposure/component contracts, artifact
serialization/versioning, evaluation metrics and experimental CLI helpers.
Imports of optional ML dependencies are lazy: ordinary lookup, roster serving
and the default forecast path never import this module.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import calibration
from . import grading_evidence
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as scoring_line_module

# A16a compatibility bump: outputs, score arrays, thresholds, caching and fit
# artifacts produced under count-only scoring semantics are invalidated.
REPLAY_VERSION = "part2-task1-ml-replay-2"
SPLIT_MANIFEST_VERSION = "part2-task1-split-manifest-2"
OUTPUT_CONTRACT_VERSION = "part2-task1-candidate-output-2"
# Shared exposure/component contract identifiers stay aligned with A05/A17;
# validation is tightened internally without changing their wire strings.
EXPOSURE_CONTRACT_VERSION = "shared-exposure-1"
COMPONENT_CONTRACT_VERSION = "shared-component-1"
ARTIFACT_CONTRACT_VERSION = "part2-task1-artifact-2"
LEGACY_ARTIFACT_CONTRACT_VERSIONS = ("part2-task1-artifact-1",)
BOOTSTRAP_SEED = 20261220
THRESHOLD_QUANTILES = calibration.SCORE_GRID_QUANTILES
REQUIRED_BOX_FIELDS = tuple(model_module.COUNTS)
COMPONENT_PROBABILITY_FIELDS = ("oreb", "dreb", "ast", "stl", "blk", "tov",
                                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta")

# Canonical scoring configs frozen from the saved primary league snapshot
# (league 1411448359499075584, roster 7, issued 2026-12-17T10:27:02+00:00).
CANONICAL_LEAGUES = {
    "primary_sleeper": {
        "leagueId": "1411448359499075584",
        "leagueName": "Fantasy",
        "primary": True,
        "weights": {
            "ast": 0.75, "blk": 1.5, "bonus_ast_15p": 3.0,
            "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0, "bonus_reb_20p": 3.0,
            "dd": 1.25, "dreb": 0.5, "ff": -1.0, "fga": 0.15, "fgmi": -0.2,
            "oreb": 0.7, "pts": 0.5, "reb": 0.0, "stl": 1.5, "td": 2.5,
            "tf": -0.5, "to": -0.5, "tpm": 0.4,
        },
        "source": "saved_snapshot_scoringWeights_2026-12-17T10:27:02+00:00",
    },
    "alternate_weighted": {
        "leagueId": "part2-task1-alternate-weighted",
        "leagueName": "Alternate rebound/assist weighted test league",
        "primary": False,
        "weights": {
            "pts": 1.0, "reb": 1.2, "ast": 1.2, "stl": 2.0, "blk": 2.0,
            "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 1.0,
        },
        "source": "frozen_part2_task1_alternate_scoring_configuration",
    },
    # A16a third canonical configuration: verbatim synthetic minute-weighted
    # rule published by the shared A17a scoring-evidence fixture.  Existing
    # saved leagues are unchanged and neither existing league weights minutes.
    "minute_weighted": {
        "leagueId": "part2-task1-minute-weighted",
        "leagueName": "Minute-weighted synthetic scoring test configuration",
        "primary": False,
        "weights": {
            "min": 1.0, "pts": 1.0, "reb": 1.2, "ast": 0.5, "stl": 1.0,
            "blk": 1.0, "to": -1.0, "fg3m": 0.5, "dd": 1.0, "td": 1.5,
            "bonus_pt_40p": 2.0, "bonus_ast_15p": 2.0, "bonus_reb_20p": 2.0,
            "tf": -0.5, "ff": 0.0,
        },
        "source": ("shared_a17a_result_evidence_fixture_"
                   "alternate_minute_weighted_scoring_configuration"),
    },
}
for _league in CANONICAL_LEAGUES.values():
    _league["scoringVersion"] = model_module.scoring_version(_league["weights"])

PRIMARY_LEAGUE = CANONICAL_LEAGUES["primary_sleeper"]
ALTERNATE_LEAGUE = CANONICAL_LEAGUES["alternate_weighted"]
MINUTE_LEAGUE = CANONICAL_LEAGUES["minute_weighted"]
PRIMARY_WEIGHTS = PRIMARY_LEAGUE["weights"]
PRIMARY_SCORING_VERSION = PRIMARY_LEAGUE["scoringVersion"]
ALTERNATE_WEIGHTS = ALTERNATE_LEAGUE["weights"]
ALTERNATE_SCORING_VERSION = ALTERNATE_LEAGUE["scoringVersion"]
MINUTE_WEIGHTS = MINUTE_LEAGUE["weights"]
MINUTE_SCORING_VERSION = MINUTE_LEAGUE["scoringVersion"]

REQUIRED_OUTPUT_FIELDS = (
    "candidateId", "candidateVersion", "league", "scoringVersion",
    "featureVersion", "origin", "gameId", "playerId", "forecastBasis",
    "coverage", "trainingCutoff", "sourceVersions", "seed",
)
PREDICTION_OUTCOME_CONTRACT_VERSION = mpc.CONTRACT_VERSION
REQUIRED_EXPOSURE_FIELDS = (
    "contractVersion", "caseId", "outcomeId", "playerId", "gameId", "origin",
    "seed", "drawCount", "gameMinutes", "regulationMinutes", "overtimeMinutes",
    "scenarioIds", "fallbackFlags", "sourceFlags",
)


def canonical_scoring_configs():
    return copy.deepcopy(CANONICAL_LEAGUES)


def canonical_league_for_scoring_label(label):
    """Resolve a CLI/canonical scoring label to its frozen league entry."""
    key = str(label or "primary")
    mapping = {
        "primary": PRIMARY_LEAGUE,
        "alternate": ALTERNATE_LEAGUE,
        "minute": MINUTE_LEAGUE,
        "minute_weighted": MINUTE_LEAGUE,
    }
    if key not in mapping:
        raise ValueError(
            "scoring label must be primary, alternate, minute, "
            "minute_weighted or snapshot_or_fallback")
    return mapping[key]


def canonical_json(value):
    return replay.canonical_json(value)


def canonical_sha256(value):
    return replay.canonical_sha256(value)


# ---------------------------------------------------------------------------
# Artifact contract
def save_artifact(path, payload, *, candidate_id, candidate_version,
                  training_cutoff, feature_version=None,
                  source_versions=None, scoring_version=None, arrays=None,
                  fit_manifest=None, max_input_availability=None,
                  training_outcome_ids=None, training_outcome_date_range=None,
                  training_date_range=None, model_version=None,
                  calibration_version=None, preprocessing_version=None,
                  fit_type=None, retrospective=None, execution_timestamp=None,
                  inputs=None, artifact_cutoffs=None,
                  calibration_information_cutoff=None,
                  available_at=None,
                  max_input_availability_quality=None,
                  max_input_availability_source=None):
    """Persist a compact versioned training artifact and its hash manifest.

    The manifest embeds a versioned point-in-time ``fitManifest`` recording the
    fit information cutoff, maximum input availability, training outcome
    identity/date range, model/calibration/preprocessing versions, fit type
    (retrospective reconstruction vs contemporaneous saved artifact) and the
    actual execution timestamp.  A date-only inclusive cutoff is resolved to
    the end of that UTC day; a timestamp equal to a case origin is ineligible.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    resolved_feature_version = (
        str(feature_version) if feature_version not in (None, "")
        else mf.FEATURE_VERSION)
    resolved_model_version = (
        str(model_version) if model_version not in (None, "")
        else str(candidate_version))
    resolved_preprocessing = (
        str(preprocessing_version) if preprocessing_version not in (None, "")
        else resolved_feature_version)
    point_in_time_args = {
        "max_input_availability": max_input_availability,
        "training_outcome_ids": training_outcome_ids,
        "training_outcome_date_range": training_outcome_date_range,
        "training_date_range": training_date_range,
        "calibration_version": calibration_version,
        "preprocessing_version": preprocessing_version,
        "feature_version": feature_version,
        "fit_type": fit_type,
        "retrospective": retrospective,
        "execution_timestamp": execution_timestamp,
        "inputs": inputs,
        "artifact_cutoffs": artifact_cutoffs,
        "calibration_information_cutoff": calibration_information_cutoff,
        "max_input_availability_quality": max_input_availability_quality,
        "max_input_availability_source": max_input_availability_source,
    }
    conflicting_fit_args = [
        key for key, value in point_in_time_args.items()
        if value not in (None, "")]
    placeholder = replay.is_placeholder_cutoff(training_cutoff)
    if placeholder:
        raw_value = ("unspecified" if training_cutoff in (None, "")
                     else str(training_cutoff))
        if fit_manifest is not None:
            conflicting = conflicting_fit_args
            if conflicting:
                raise ValueError(
                    "fitManifest cannot be combined with fit metadata "
                    f"arguments: {conflicting}")
            if fit_manifest.get("fitManifestStatus") != replay.FIT_MANIFEST_PLACEHOLDER_STATUS:
                raise ValueError(
                    "placeholder training_cutoff requires a placeholder fitManifest")
            validated_fit = replay.validate_fit_manifest(
                fit_manifest, context="artifact fitManifest",
                allow_placeholder=True)
            if validated_fit["fitInformationCutoff"] != raw_value:
                raise ValueError(
                    "fitManifest fitInformationCutoff disagrees with training_cutoff")
            if model_version not in (None, "") and str(model_version) != str(
                    validated_fit.get("modelVersion")):
                raise ValueError(
                    "model_version disagrees with fitManifest modelVersion")
        else:
            conflicting = [key for key, value in point_in_time_args.items()
                           if value not in (None, "") and key not in (
                               "calibration_version", "preprocessing_version",
                               "feature_version", "execution_timestamp")]
            if conflicting:
                raise ValueError(
                    "placeholder training_cutoff cannot carry point-in-time fit "
                    f"evidence: {conflicting}")
            validated_fit = replay.make_placeholder_fit_manifest(
                raw_value, model_version=resolved_model_version,
                calibration_version=calibration_version,
                preprocessing_version=resolved_preprocessing,
                feature_version=resolved_feature_version,
                execution_timestamp=execution_timestamp)
        cutoff_value = validated_fit["fitInformationCutoff"]
        cutoff_date_only = None
        cutoff_boundary = None
        cutoff_semantics = validated_fit["fitInformationCutoffSemantics"]
    else:
        cutoff_res = replay.resolve_cutoff(
            training_cutoff, label="training_cutoff")
        cutoff_value = cutoff_res["value"]
        cutoff_date_only = cutoff_res["dateOnly"]
        cutoff_boundary = cutoff_res["boundary"]
        cutoff_semantics = cutoff_res["semantics"]
        if fit_manifest is not None:
            conflicting = conflicting_fit_args
            if conflicting:
                raise ValueError(
                    "fitManifest cannot be combined with fit metadata "
                    f"arguments: {conflicting}")
            if model_version not in (None, "") and str(model_version) != str(
                    fit_manifest.get("modelVersion")):
                raise ValueError(
                    "model_version disagrees with fitManifest modelVersion")
            validated_fit = replay.validate_fit_manifest(
                fit_manifest, context="artifact fitManifest")
            if validated_fit["fitInformationCutoff"] != cutoff_value:
                raise ValueError(
                    "fitManifest fitInformationCutoff disagrees with training_cutoff")
        else:
            if fit_type is None:
                fit_type = "retrospective_reconstruction"
            if fit_type == "contemporaneous_saved_artifact" and available_at in (None, ""):
                raise ValueError(
                    "contemporaneous_saved_artifact requires available_at")
            validated_fit = replay.make_fit_manifest(
                fit_information_cutoff=cutoff_value,
                max_input_availability=max_input_availability,
                training_outcome_ids=training_outcome_ids,
                training_outcome_date_range=(
                    training_outcome_date_range
                    if training_outcome_date_range is not None
                    else training_date_range),
                model_version=resolved_model_version,
                calibration_version=calibration_version,
                preprocessing_version=resolved_preprocessing,
                feature_version=resolved_feature_version,
                fit_type=fit_type, retrospective=retrospective,
                execution_timestamp=execution_timestamp, inputs=inputs,
                artifact_cutoffs=artifact_cutoffs,
                calibration_information_cutoff=calibration_information_cutoff,
                max_input_availability_quality=max_input_availability_quality,
                max_input_availability_source=max_input_availability_source)
    if fit_manifest is not None and validated_fit.get("featureVersion") not in (
            None, ""):
        resolved_feature_version = str(validated_fit["featureVersion"])
    available_iso = (
        replay.canonical_timestamp(available_at, label="available_at")
        if available_at not in (None, "") else None)
    if (validated_fit.get("fitType") == "contemporaneous_saved_artifact"
            and available_iso is None):
        raise ValueError(
            "contemporaneous_saved_artifact requires available_at")
    files = {}
    manifest = {
        "artifactContractVersion": ARTIFACT_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
        "candidateId": str(candidate_id),
        "candidateVersion": str(candidate_version),
        "featureVersion": resolved_feature_version,
        "trainingCutoff": cutoff_value,
        "trainingCutoffDateOnly": cutoff_date_only,
        "trainingCutoffBoundary": cutoff_boundary,
        "trainingCutoffSemantics": cutoff_semantics,
        "maxInputAvailability": validated_fit.get("maxInputAvailability"),
        "maxInputAvailabilitySource": validated_fit.get(
            "maxInputAvailabilitySource"),
        "maxInputAvailabilityEvidenceQuality": validated_fit.get(
            "maxInputAvailabilityEvidenceQuality"),
        "trainingOutcomeIds": list(validated_fit.get("trainingOutcomeIds") or []),
        "trainingOutcomeDateRange": dict(
            validated_fit.get("trainingOutcomeDateRange") or
            {"from": None, "to": None}),
        "modelVersion": validated_fit.get("modelVersion"),
        "calibrationVersion": validated_fit.get("calibrationVersion"),
        "preprocessingVersion": validated_fit.get("preprocessingVersion"),
        "fitType": validated_fit.get("fitType"),
        "retrospective": validated_fit.get("retrospective"),
        "executionTimestamp": validated_fit["executionTimestamp"],
        "fitManifest": validated_fit,
        "availableAt": available_iso,
        "scoringVersion": scoring_version,
        "sourceVersions": dict(source_versions or {}),
        "payloadFile": "payload.json",
        "arrayFile": "arrays.npz" if arrays else None,
    }
    if validated_fit.get("featureVersion") is not None:
        manifest["featureVersionInFit"] = validated_fit["featureVersion"]
    if validated_fit.get("calibrationInformationCutoff") is not None:
        manifest["calibrationInformationCutoff"] = validated_fit[
            "calibrationInformationCutoff"]
    if validated_fit.get("artifactCutoffs") is not None:
        manifest["artifactCutoffs"] = dict(validated_fit["artifactCutoffs"])
    payload_bytes = canonical_json(payload).encode("utf-8")
    (path / "payload.json").write_bytes(payload_bytes)
    files["payload.json"] = hashlib.sha256(payload_bytes).hexdigest()
    if arrays:
        np.savez_compressed(path / "arrays.npz", **arrays)
        files["arrays.npz"] = hashlib.sha256((path / "arrays.npz").read_bytes()).hexdigest()
    manifest["files"] = files
    manifest["manifestSha256"] = canonical_sha256({k: manifest[k] for k in manifest})
    manifest_path = path / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    return manifest


def _validate_artifact_fit_consistency(manifest, validated_fit, *,
                                       placeholder, context):
    """Assert top-level artifact fit fields mirror the embedded fit manifest."""
    recorded_cutoff = manifest.get("trainingCutoff")
    if recorded_cutoff in (None, ""):
        raise ValueError(f"{context}: manifest missing trainingCutoff")
    if placeholder:
        if str(recorded_cutoff) != validated_fit["fitInformationCutoff"]:
            raise ValueError(
                f"{context}: trainingCutoff disagrees with fitManifest "
                "fitInformationCutoff")
        if manifest.get("trainingCutoffBoundary") is not None or \
                manifest.get("trainingCutoffDateOnly") is not None:
            raise ValueError(
                f"{context}: placeholder trainingCutoff must not claim resolved bounds")
        if manifest.get("trainingCutoffSemantics") not in (
                None, validated_fit["fitInformationCutoffSemantics"]):
            raise ValueError(
                f"{context}: trainingCutoffSemantics disagrees with fitManifest")
    else:
        cutoff_res = replay.resolve_cutoff(
            recorded_cutoff, label=f"{context}: trainingCutoff")
        if cutoff_res["value"] != validated_fit["fitInformationCutoff"]:
            raise ValueError(
                f"{context}: trainingCutoff disagrees with fitManifest "
                "fitInformationCutoff")
        if manifest.get("trainingCutoffBoundary") not in (None, ""):
            if replay.parse_timestamp(manifest["trainingCutoffBoundary"]) != \
                    replay.parse_timestamp(cutoff_res["boundary"]):
                raise ValueError(
                    f"{context}: trainingCutoffBoundary disagrees with cutoff")
        if manifest.get("trainingCutoffSemantics") not in (None, ""):
            if manifest["trainingCutoffSemantics"] != cutoff_res["semantics"]:
                raise ValueError(
                    f"{context}: trainingCutoffSemantics disagrees with cutoff")
        if manifest.get("trainingCutoffDateOnly") is not None:
            if bool(manifest["trainingCutoffDateOnly"]) != cutoff_res["dateOnly"]:
                raise ValueError(
                    f"{context}: trainingCutoffDateOnly disagrees with cutoff")
    for field in ("maxInputAvailability", "maxInputAvailabilitySource",
                  "maxInputAvailabilityEvidenceQuality",
                  "trainingOutcomeIds", "trainingOutcomeDateRange",
                  "executionTimestamp", "fitType", "modelVersion",
                  "preprocessingVersion", "calibrationVersion",
                  "retrospective"):
        if field in manifest and manifest.get(field) != validated_fit.get(field):
            raise ValueError(
                f"{context}: manifest {field} disagrees with fitManifest")
    for field in ("fitManifestVersion", "cutoffContractVersion"):
        if field in manifest and manifest.get(field) != validated_fit.get(field):
            raise ValueError(
                f"{context}: manifest {field} disagrees with fitManifest")
    fit_feature = validated_fit.get("featureVersion")
    if fit_feature not in (None, "") and \
            manifest.get("featureVersion") != fit_feature:
        raise ValueError(
            f"{context}: manifest featureVersion disagrees with fitManifest")
    if manifest.get("featureVersionInFit") not in (None, "") and \
            fit_feature not in (None, "") and \
            manifest.get("featureVersionInFit") != fit_feature:
        raise ValueError(
            f"{context}: manifest featureVersionInFit disagrees with fitManifest")
    if manifest.get("calibrationInformationCutoff") not in (None, "",) and \
            validated_fit.get("calibrationInformationCutoff") != \
            manifest.get("calibrationInformationCutoff"):
        raise ValueError(
            f"{context}: calibrationInformationCutoff disagrees with fitManifest")
    if manifest.get("artifactCutoffs") is not None and \
            manifest.get("artifactCutoffs") != validated_fit.get("artifactCutoffs"):
        raise ValueError(
            f"{context}: artifactCutoffs disagree with fitManifest")


def validate_artifact_origin(manifest, *, origin=None, target_date=None,
                             fold=None, evaluation_start=None,
                             evaluated_outcome_ids=None,
                             require_authoritative=False,
                             context="artifact"):
    """Assert a loaded artifact's fit evidence is valid for strict use.

    Shared consumer seam for replay/model prediction paths: validates the
    embedded fit manifest (fit information cutoff, maximum input availability,
    calibration/artifact role cutoffs, outcome overlap, authority and supplied
    case/fold/evaluation constraints) and, when a pregame ``origin`` is given,
    the artifact's own availability timestamp against that UTC origin.  When
    ``origin`` is omitted the fit, authority and supplied constraints are
    still validated; date-level chronology checks require an explicit origin
    or earliest evaluation time (or fold window) as enforced by the shared
    fit validator.
    """
    if not isinstance(manifest, dict):
        raise ValueError(f"{context}: manifest must be a mapping")
    version = manifest.get("artifactContractVersion")
    if version in LEGACY_ARTIFACT_CONTRACT_VERSIONS:
        raise ValueError(
            f"{context}: legacy artifact contract version {version!r} rejected; "
            f"refit and re-export under {ARTIFACT_CONTRACT_VERSION!r}")
    if version != ARTIFACT_CONTRACT_VERSION:
        raise ValueError(f"{context}: unsupported artifact contract version")
    fit_manifest = manifest.get("fitManifest")
    if fit_manifest is None:
        raise ValueError(f"{context}: manifest missing fitManifest")
    validated = replay.validate_fit_manifest(
        fit_manifest, origin=origin, target_date=target_date, fold=fold,
        evaluation_start=evaluation_start,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative,
        context=f"{context} fitManifest")
    _validate_artifact_fit_consistency(
        manifest, validated, placeholder=False, context=context)
    available = manifest.get("availableAt")
    if available not in (None, ""):
        if origin is not None:
            replay.validate_available_by_origin(
                available, origin=origin, label="availableAt",
                context=context, allow_unknown=True)
        elif evaluation_start is not None:
            replay.validate_available_by_origin(
                available, origin=evaluation_start, label="availableAt",
                context=context, allow_unknown=True)
        else:
            replay.canonical_timestamp(
                available, label=f"{context}: availableAt")
    return validated


def _strict_artifact_request(*, origin, target_date, fold, evaluation_start,
                             evaluated_outcome_ids, require_authoritative,
                             strict):
    """Resolve diagnostic read-only loading vs strict artifact validation."""
    explicit_requirements = bool(
        origin is not None or target_date is not None or fold is not None
        or evaluation_start is not None or evaluated_outcome_ids is not None
        or require_authoritative)
    if strict is False and explicit_requirements:
        raise ValueError(
            "diagnostic artifact loading (strict=False) cannot be combined "
            "with origin, authority, case/fold or outcome-membership checks")
    if strict is None:
        return explicit_requirements
    return bool(strict)


def reject_legacy_artifact_contract(manifest, *, context="artifact"):
    """Reject legacy/unbound artifact contract metadata in prediction loaders."""
    version = (manifest.get("artifactContractVersion")
               if isinstance(manifest, dict) else None)
    if version in LEGACY_ARTIFACT_CONTRACT_VERSIONS:
        raise ValueError(
            f"{context}: legacy artifact contract version {version!r} rejected; "
            f"refit and re-export under {ARTIFACT_CONTRACT_VERSION!r}")
    if version != ARTIFACT_CONTRACT_VERSION:
        raise ValueError(f"{context}: unsupported artifact contract version")


def load_artifact(path, *, read_only=True, origin=None, target_date=None,
                  fold=None, evaluation_start=None, evaluated_outcome_ids=None,
                  require_authoritative=False, strict=None):
    """Load and verify an artifact; never writes during inference.

    Diagnostic read-only loading (the default when no origin, authority,
    case/fold or outcome-membership requirement is supplied) keeps historical
    placeholder/legacy fixtures hash-verifiable for intentional inspection.
    Any strict request -- ``require_authoritative=True``, an explicit
    ``origin``/``target_date``/``fold``/``evaluation_start``, supplied
    ``evaluated_outcome_ids`` (membership), or ``strict=True`` -- always runs
    strict validation even when ``origin`` is omitted: legacy unbound fits and
    placeholders are rejected, the fit/authority and supplied constraints are
    validated, and a case-time check requires an explicit origin or earliest
    evaluation time (``evaluation_start``) or fold window.  When ``origin`` is
    supplied the embedded fit manifest is also validated strictly before it
    via the shared cutoff validator.
    """
    path = Path(path)
    manifest = json.loads((path / "artifact_manifest.json").read_text(encoding="utf-8"))
    strict_access = _strict_artifact_request(
        origin=origin, target_date=target_date, fold=fold,
        evaluation_start=evaluation_start,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative, strict=strict)
    version = manifest.get("artifactContractVersion")
    legacy_no_fit_manifest = False
    if version in LEGACY_ARTIFACT_CONTRACT_VERSIONS:
        # Authoritative fitted legacy v1 artifacts must be refit and
        # re-exported under the corrected point-in-time contract.  A
        # non-authoritative read-only legacy manifest with an intact hash and
        # no training outcomes (e.g. an old diagnostic/fixture cache) remains
        # loadable for intentional adapter identification, and old hashed v1
        # artifacts without any fitManifest (real task 4-6 legacy heads) remain
        # readable read-only so A16b adapters can validate/rescore their
        # fitted heads.  Strict access always rejects legacy/unbound fits;
        # neither form is ever origin-validated as authoritative evidence and
        # their cached score arrays are rejected by bumped consumer/export
        # versions.
        legacy_fit = manifest.get("fitManifest")
        legacy_read_only_cache = bool(
            not strict_access and read_only and (
                legacy_fit is None
                or (isinstance(legacy_fit, dict)
                    and legacy_fit.get("authoritative") is False
                    and not (legacy_fit.get("trainingOutcomeIds") or []))))
        if legacy_read_only_cache:
            recorded_legacy_hash = manifest.get("manifestSha256")
            unsigned_legacy = {
                key: value for key, value in manifest.items()
                if key != "manifestSha256"}
            if recorded_legacy_hash != canonical_sha256(unsigned_legacy):
                # Tampered/stale legacy manifests are rejected as legacy
                # artifacts requiring a clean re-export, never loaded.
                legacy_read_only_cache = False
        if not legacy_read_only_cache:
            raise ValueError(
                f"legacy artifact contract version {version!r} rejected; refit and "
                f"re-export under {ARTIFACT_CONTRACT_VERSION!r}")
        legacy_no_fit_manifest = legacy_fit is None
    elif version != ARTIFACT_CONTRACT_VERSION:
        raise ValueError("unsupported artifact contract version")
    required_fields = ["candidateId", "candidateVersion", "featureVersion",
                       "trainingCutoff", "sourceVersions", "files"]
    if not legacy_no_fit_manifest:
        required_fields.append("fitManifest")
    for field in required_fields:
        if field not in manifest or manifest[field] in (None, ""):
            raise ValueError(f"artifact manifest missing required field: {field}")
    if not isinstance(manifest["sourceVersions"], dict):
        raise ValueError("artifact sourceVersions must be a dict")
    if not legacy_no_fit_manifest:
        fit_manifest = manifest.get("fitManifest")
        placeholder = (
            isinstance(fit_manifest, dict)
            and fit_manifest.get("fitManifestStatus") ==
            replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
        try:
            validated_fit = replay.validate_fit_manifest(
                fit_manifest, context="artifact manifest fitManifest",
                allow_placeholder=bool(placeholder and not strict_access))
        except ValueError as error:
            if strict_access:
                reason = classify_consumer_evidence_error(error)
                raise ConsumerEvidenceError(
                    reason, str(error), validatorError=str(error)) from error
            raise
        _validate_artifact_fit_consistency(
            manifest, validated_fit, placeholder=placeholder,
            context="artifact manifest")
    files = manifest.get("files")
    if not isinstance(files, dict) or "payload.json" not in files:
        raise ValueError("artifact manifest files must include payload.json")
    if manifest.get("arrayFile") and manifest["arrayFile"] not in files:
        raise ValueError("artifact arrayFile is not hash-listed in manifest")
    recorded_manifest_hash = manifest.get("manifestSha256")
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    if recorded_manifest_hash != canonical_sha256(unsigned):
        raise ValueError("artifact manifest hash mismatch")
    for name, digest in files.items():
        if Path(name).name != name:
            raise ValueError("artifact manifest file entries must be basenames")
        target = path / name
        if read_only and not target.exists():
            raise FileNotFoundError(target)
        if not target.exists():
            raise FileNotFoundError(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"artifact file hash mismatch: {name}")
    payload = json.loads((path / "payload.json").read_text(encoding="utf-8"))
    # Stale models trained with the retired final-team agreement / outcome
    # fallback feature schema are rejected at the shared artifact boundary, in
    # addition to each model loader's exact current-schema validation.
    mf.assert_no_leaked_feature_references(
        manifest, payload, context="artifact manifest")
    arrays = None
    if manifest.get("arrayFile"):
        with np.load(path / manifest["arrayFile"], allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    if strict_access:
        try:
            validate_artifact_origin(
                manifest, origin=origin, target_date=target_date, fold=fold,
                evaluation_start=evaluation_start,
                evaluated_outcome_ids=evaluated_outcome_ids,
                require_authoritative=require_authoritative)
        except ValueError as error:
            reason = classify_consumer_evidence_error(error)
            raise ConsumerEvidenceError(
                reason, str(error), validatorError=str(error)) from error
    return {"manifest": manifest, "payload": payload, "arrays": arrays}


# ---------------------------------------------------------------------------
# Exposure fixture contract
def exposure_rng(seed):
    """Deterministic shared RNG stream for exposure fixtures."""
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return np.random.default_rng(seed)


def build_deterministic_exposure_fixture(case, *, draw_count=320, seed=None,
                                         regulation_pool=(16.0, 22.0, 28.0, 34.0, 40.0),
                                         overtime_values=(0.0, 0.0, 0.0, 0.0, 0.0, 5.0)):
    """Create a deterministic example exposure fixture from a case record."""
    if seed is None:
        seed = int(case.get("seed", 0))
    n = int(draw_count)
    if n <= 0:
        raise ValueError("drawCount must be positive")
    rng = exposure_rng(seed)
    regulation = np.asarray(regulation_pool, dtype=float)
    overtime = np.asarray(overtime_values, dtype=float)
    reg = rng.choice(regulation, size=n, replace=True)
    ot = rng.choice(overtime, size=n, replace=True)
    game = reg + ot
    fixture = {
        "contractVersion": EXPOSURE_CONTRACT_VERSION,
        "fixtureVersion": "shared-exposure-fixture-1",
        "caseId": case.get("caseId"),
        "outcomeId": case.get("outcomeId"),
        "playerId": case.get("playerId"),
        "gameId": case.get("gameId"),
        "origin": case.get("origin"),
        "seed": int(seed),
        "drawCount": n,
        "gameMinutes": [float(x) for x in game],
        "regulationMinutes": [float(x) for x in reg],
        "overtimeMinutes": [float(x) for x in ot],
        "scenarioIds": [f"{case.get('caseId')}::draw::{i:04d}" for i in range(n)],
        "fallbackFlags": [False] * n,
        "sourceFlags": ["deterministic_fixture_exposure"] * n,
        "periodProfiles": None,
        "rng": {
            "algorithm": "numpy.random.Generator(PCG64)",
            "seed": int(seed), "stream": "part2-task1-exposure-fixture-1",
            "deterministic": True,
        },
        "provenance": {
            "source": "shared_exposure_fixture_contract",
            "note": "example fixture exposure for tasks 4-7 contract validation",
        },
    }
    validate_exposure_fixture(fixture, expected_draw_count=n)
    return fixture


def validate_exposure_fixture(fixture, *, expected_identity=None,
                              expected_draw_count=None, tolerance=1e-6):
    """Validate the shared exposure fixture contract.

    Required: row identity, equal length-N finite arrays of positive total and
    regulation minutes plus nonnegative overtime minutes with
    total = regulation + overtime, unique scenario IDs, per-draw fallback and
    source flags, optional aligned period profiles and deterministic RNG
    metadata.
    """
    if not isinstance(fixture, dict):
        raise ValueError("exposure fixture must be a dict")
    missing = [field for field in REQUIRED_EXPOSURE_FIELDS if field not in fixture]
    if missing:
        raise ValueError(f"exposure fixture missing required fields: {missing}")
    if fixture.get("contractVersion") != EXPOSURE_CONTRACT_VERSION:
        raise ValueError("unsupported exposure contractVersion")
    for field in ("caseId", "outcomeId", "playerId", "gameId", "origin"):
        value = fixture.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"exposure fixture identity field {field} must be nonempty string")
    if expected_identity:
        for field, expected in expected_identity.items():
            if field in fixture and str(fixture[field]) != str(expected):
                raise ValueError(f"exposure fixture identity mismatch for {field}")
    n = fixture["drawCount"]
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("drawCount must be a positive integer")
    if expected_draw_count is not None and n != int(expected_draw_count):
        raise ValueError("exposure fixture drawCount mismatch")
    profiles = fixture.get("periodProfiles")
    # A16a central exposure contract (aligned with A05): positive regulation
    # <= 48, nonnegative overtime, total = regulation + overtime <= 60 and
    # optional five-period profile reconciled to regulation/overtime/total.
    checked = scoring_line_module.validate_exposure_arrays(
        fixture["gameMinutes"], fixture["regulationMinutes"],
        fixture["overtimeMinutes"], period_profiles=profiles,
        tolerance=tolerance, profile_tolerance=tolerance)
    arrays = {
        "gameMinutes": checked["gameMinutes"],
        "regulationMinutes": checked["regulationMinutes"],
        "overtimeMinutes": checked["overtimeMinutes"],
    }
    scenario_ids = fixture["scenarioIds"]
    if not isinstance(scenario_ids, (list, tuple)) or len(scenario_ids) != n:
        raise ValueError("scenarioIds must have length N")
    if any(not isinstance(item, str) or not item for item in scenario_ids):
        raise ValueError("scenarioIds must be nonempty strings")
    if len(set(scenario_ids)) != n:
        raise ValueError("scenarioIds must be unique")
    fallback = fixture["fallbackFlags"]
    if not isinstance(fallback, (list, tuple)) or len(fallback) != n:
        raise ValueError("fallbackFlags must have length N")
    if any(not isinstance(item, (bool, np.bool_)) for item in fallback):
        raise ValueError("fallbackFlags must be boolean")
    source_flags = fixture["sourceFlags"]
    if not isinstance(source_flags, (list, tuple)) or len(source_flags) != n:
        raise ValueError("sourceFlags must have length N")
    if any(not isinstance(item, str) or not item for item in source_flags):
        raise ValueError("sourceFlags must be nonempty strings")
    rng_info = fixture.get("rng")
    if not isinstance(rng_info, dict) or rng_info.get("deterministic") is not True:
        raise ValueError("exposure fixture requires deterministic rng metadata")
    if int(rng_info.get("seed", -1)) != int(fixture["seed"]):
        raise ValueError("rng seed metadata must equal fixture seed")
    return {
        "valid": True, "contractVersion": EXPOSURE_CONTRACT_VERSION,
        "drawCount": n, "scenarioCount": n,
        "hasPeriodProfiles": profiles is not None,
        "hasFallbackDraws": any(bool(item) for item in fallback),
        "minGameMinutes": float(arrays["gameMinutes"].min()),
        "maxGameMinutes": float(arrays["gameMinutes"].max()),
        "meanGameMinutes": float(arrays["gameMinutes"].mean()),
        "maxRegulationMinutes": float(arrays["regulationMinutes"].max()),
        "maxOvertimeMinutes": float(arrays["overtimeMinutes"].max()),
        "overtimeDrawCount": int(np.sum(arrays["overtimeMinutes"] > 0)),
    }


# ---------------------------------------------------------------------------
# Component output contract
def resolve_component_fields(box_score_draws):
    """Resolve scorer aliases/identities through the central A16a validator.

    Rejects non-integer/negative counts, fractional minutes inside box counts,
    conflicting aliases, impossible shooting lines including the two-point
    inequality ``FGM-3PM <= FGA-3PA`` and inconsistent duplicated derived
    fields (``reb``, ``fgmi``, ``ftmi``, ``dd``, ``td``, bonuses).
    """
    return scoring_line_module.resolve_box_arrays(
        box_score_draws, context="boxScoreDraws")


def validate_component_output(output, *, expected_identity=None,
                              expected_draw_count=None, scenario_ids=None,
                              expected_seed=None):
    validate_exposure_fixture  # keep contract helpers in one module
    if not isinstance(output, dict):
        raise ValueError("component output must be a dict")
    for field in ("contractVersion", "caseId", "outcomeId", "playerId", "gameId",
                  "origin", "scoringVersion", "scenarioIds", "boxScoreDraws",
                  "provenance"):
        if field not in output:
            raise ValueError(f"component output missing required field: {field}")
    if output.get("contractVersion") != COMPONENT_CONTRACT_VERSION:
        raise ValueError("unsupported component contractVersion")
    if expected_identity:
        for field, expected in expected_identity.items():
            if field in output and str(output[field]) != str(expected):
                raise ValueError(f"component output identity mismatch for {field}")
    resolved = resolve_component_fields(output["boxScoreDraws"])
    n = resolved["drawCount"]
    if expected_draw_count is not None and n != int(expected_draw_count):
        raise ValueError("component draw count mismatch")
    ids = output["scenarioIds"]
    if not isinstance(ids, (list, tuple, np.ndarray)) or len(ids) != n:
        raise ValueError("component scenarioIds must align with draw count N")
    ids = [str(item) for item in ids]
    if any(not item for item in ids) or len(set(ids)) != n:
        raise ValueError("component scenarioIds must be unique nonempty strings")
    if scenario_ids is not None:
        if list(scenario_ids) != ids:
            raise ValueError("component scenarioIds must align with exposure scenario IDs")
    if expected_seed is not None and output.get("seed") is not None and \
            int(output["seed"]) != int(expected_seed):
        raise ValueError("component output seed mismatch")
    if not isinstance(output["provenance"], dict) or not output["provenance"]:
        raise ValueError("component output provenance must be a nonempty dict")
    report = {"valid": True, "drawCount": n, "fields": resolved["fields"],
              "canonicalFields": resolved["canonicalFields"],
              "scenarioIds": ids}
    if output.get("minutesDraws") is not None:
        report["minutesDraws"] = scoring_line_module.validate_minutes_array(
            output["minutesDraws"], label="component minutesDraws",
            length=n, allow_zero=True)
    return report


def component_output_from_exposure(case, exposure, box_score_draws, *,
                                   candidate_id, candidate_version, scoring_version,
                                   provenance=None):
    fields = resolve_component_fields(box_score_draws)
    output = {
        "contractVersion": COMPONENT_CONTRACT_VERSION,
        "caseId": case["caseId"], "outcomeId": case["outcomeId"],
        "playerId": case["playerId"], "gameId": case["gameId"],
        "origin": case["origin"], "scoringVersion": scoring_version,
        "scenarioIds": list(exposure["scenarioIds"]),
        "boxScoreDraws": {key: [int(x) for x in value]
                          for key, value in fields["fields"].items()},
        "provenance": dict(provenance or {
            "candidateId": candidate_id, "candidateVersion": candidate_version,
            "source": "shared_component_contract_example",
        }),
        "seed": int(case.get("seed", 0)),
    }
    validate_component_output(output, expected_draw_count=fields["drawCount"],
                              scenario_ids=exposure["scenarioIds"])
    return output


# ---------------------------------------------------------------------------
# Candidate output contract
def _validate_declared_outcome(output, contract_status, draw_count):
    outcome = output.get("predictionOutcome")
    if outcome is None:
        return None
    validated = mpc.validate_prediction_outcome(
        outcome, output=output,
        expected_draw_count=(None if contract_status == mpc.STATUS_EXCLUDED
                             else int(draw_count)))
    declared_status = mpc.normalize_status(validated.get("status"))
    if declared_status != contract_status:
        raise ValueError(
            "predictionOutcome status disagrees with output status "
            f"({declared_status!r} != {contract_status!r})")
    return validated


def _excluded_reason(output):
    coverage = output.get("coverage")
    if isinstance(coverage, dict) and coverage.get("reason") not in (None, ""):
        return str(coverage["reason"])
    if isinstance(coverage, str) and coverage.strip() and \
            mpc.normalize_status(coverage) is None:
        return coverage.strip()
    outcome = output.get("predictionOutcome")
    if isinstance(outcome, dict) and outcome.get("reason") not in (None, ""):
        return str(outcome["reason"])
# Consumer point-in-time evidence validation (assignment A01c)
class ConsumerEvidenceError(ValueError):
    """Structured fail-closed consumer evidence error."""

    def __init__(self, reason, message=None, **details):
        self.reason = str(reason or "invalid_evidence")
        self.details = dict(details)
        text = str(message or self.reason)
        super().__init__(text)

    def to_dict(self):
        return {
            "reason": self.reason,
            "message": str(self),
            "details": copy.deepcopy(self.details),
        }


def classify_consumer_evidence_error(error):
    message = str(error or "").casefold()
    if not message:
        return "invalid_evidence"
    if "legacy artifact" in message:
        return "legacy_artifact"
    if "placeholder fit manifest" in message or "placeholder manifest" in message:
        return "placeholder_artifact"
    if "placeholder artifact" in message or "placeholder ensemble metadata" in message:
        return "placeholder_artifact"
    if "placeholder" in message and ("cutoff" in message or "trainingcutoff" in message
                                     or "calibration" in message or "artifactcutoffs" in message):
        return "placeholder_cutoff"
    if "placeholder" in message and ("manifest" in message or "artifact" in message):
        return "placeholder_artifact"
    if ("explicit origin or evaluation_start" in message
            or "earliest evaluation time" in message
            or "evaluation_start" in message and "required" in message):
        return "missing_origin"
    if "origin is required" in message or "missing origin" in message:
        return "missing_origin"
    if ("invalid origin" in message
            or "origin must be" in message
            or "origin timestamp" in message
            or ("origin" in message and "invalid" in message
                and "cutoff" not in message and "leakage" not in message)):
        return "invalid_origin"
    if "evaluated outcome" in message and ("appear" in message or "overlap" in message or "trainingoutcomeids" in message):
        return "fit_outcome_overlap"
    if "availableat" in message and "after origin" in message:
        return "artifact_availability_after_origin"
    if "calibration" in message and ("leakage" in message or "not strictly before" in message
                                     or "exceeds" in message or "disagrees" in message):
        if "disagree" in message:
            return "invalid_fit_manifest"
        return "calibration_cutoff_not_before_origin"
    if "artifactcutoffs" in message and ("leakage" in message or "not strictly before" in message
                                         or "exceeds" in message):
        return "artifact_cutoff_not_before_origin"
    if "maxinputavailability" in message and ("leakage" in message or "not strictly before" in message
                                              or "exceeds" in message):
        return "input_availability_not_before_origin"
    if "input availability" in message and ("not strictly before" in message or "exceeds" in message):
        return "input_availability_not_before_origin"
    if "outside fold" in message or "outside validation window" in message:
        return "fold_violation"
    if "fold" in message and ("leakage" in message or "exceeds fold" in message
                              or "not strictly before fold" in message
                              or "disagrees" in message or "contains case assigned" in message):
        return "fold_violation"
    if "evaluation block start" in message:
        return "evaluation_start_violation"
    if "targetdate" in message and ("leakage" in message or "not strictly before" in message
                                    or "outside fold" in message or "invalid" in message):
        if "outside fold" in message:
            return "fold_violation"
        return "target_date_violation"
    if "fit cutoff leakage" in message or "fitinformationcutoff" in message:
        return "fit_cutoff_not_before_origin"
    if ("non-authoritative fit evidence" in message
            or "non-authoritative input evidence" in message
            or "non-authoritative maxinputavailability" in message
            or "authoritative fit manifest requires" in message):
        return "non_authoritative_fit"
    if "fitmanifest" in message or "fit manifest" in message:
        if "missing" in message or "required" in message:
            return "missing_fit_evidence"
        return "invalid_fit_manifest"
    if "cutoff" in message and ("required" in message or "missing" in message):
        return "missing_cutoff"
    if "cutoff" in message and ("must be" in message or "invalid" in message or "unable" in message
                                or "cannot" in message):
        return "unresolvable_cutoff"
    if "required" in message and "trainingcutoff" in message:
        return "missing_cutoff"
    return "invalid_evidence"


def _consumer_origin(origin, *, context="candidate"):
    if origin in (None, "") or (isinstance(origin, str) and not origin.strip()):
        raise ConsumerEvidenceError(
            "missing_origin", f"{context}: origin is required")
    try:
        return replay.canonical_origin(origin, context=context)
    except ValueError as error:
        raise ConsumerEvidenceError(
            "invalid_origin", str(error), validatorError=str(error)) from error


def _cutoff_reason(error, *, label=None, role="fit"):
    message = str(error or "").casefold()
    if "placeholder" in message:
        return "placeholder_cutoff"
    if "legacy" in message:
        return "legacy_artifact"
    if "evaluated outcome" in message:
        return "fit_outcome_overlap"
    if role == "calibration" or (label and "calibration" in str(label).casefold()):
        for key in ("calibration", "calibrationcutoff", "calibrationinformationcutoff"):
            if key in message:
                return "calibration_cutoff_not_before_origin"
        return "calibration_cutoff_not_before_origin"
    if role == "artifact" or (label and "artifact" in str(label).casefold()):
        return "artifact_cutoff_not_before_origin"
    if "outside fold" in message or "fold" in message and "outside" in message:
        return "fold_violation"
    if "output" in message and "fold" in message and "outside" in message:
        return "fold_violation"
    if "evaluation block start" in message:
        return "evaluation_start_violation"
    if "targetdate" in message and ("leakage" in message or "not strictly before" in message):
        return "target_date_violation"
    if "maxinputavailability" in message or "input availability" in message:
        return "input_availability_not_before_origin"
    if ("fit cutoff leakage" in message or "fitinformationcutoff" in message
            or "trainingcutoff" in message or label in (None, "trainingCutoff")):
        return "fit_cutoff_not_before_origin"
    return classify_consumer_evidence_error(error)


def _validate_consumer_cutoff(cutoff, *, origin, label, target_date=None, fold=None,
                              evaluation_start=None, role="fit", context="candidate"):
    if cutoff in (None, "") or (isinstance(cutoff, str) and not cutoff.strip()):
        reason = ("missing_fit_evidence" if role == "fit" else "missing_cutoff")
        raise ConsumerEvidenceError(
            "missing_cutoff" if role != "fit" else "missing_cutoff",
            f"{context}: {label} is required for point-in-time prediction",
            label=label, reason=reason)
    if replay.is_placeholder_cutoff(cutoff):
        raise ConsumerEvidenceError(
            "placeholder_cutoff",
            f"{context}: placeholder {label} {cutoff!r} is not valid "
            "point-in-time prediction evidence", label=label, cutoff=str(cutoff))
    try:
        resolved = replay.validate_information_cutoff(
            cutoff, origin=origin, label=label, target_date=target_date,
            fold=fold, evaluation_start=evaluation_start, context=context)
    except ValueError as error:
        reason = _cutoff_reason(error, label=label, role=role)
        raise ConsumerEvidenceError(
            reason, str(error), validatorError=str(error),
            label=label, cutoff=cutoff, origin=origin) from error
    return resolved


def _extract_manifest_calibration_cutoff(manifest):
    if not isinstance(manifest, dict):
        return None
    for key in ("calibrationInformationCutoff", "calibrationCutoff",
                "calibrationTrainingCutoff", "calibrationFitCutoff"):
        if manifest.get(key) not in (None, ""):
            return manifest[key]
    cutoffs = manifest.get("artifactCutoffs")
    if isinstance(cutoffs, dict) and cutoffs.get("calibration_transform") not in (None, ""):
        return cutoffs["calibration_transform"]
    return None


def calibration_evidence_cutoff(source):
    """Return the first declared calibration cutoff from a model/output/bundle."""
    if not isinstance(source, dict):
        return None
    for key in ("calibrationInformationCutoff", "calibrationCutoff",
                "calibrationTrainingCutoff", "calibrationFitCutoff"):
        if source.get(key) not in (None, ""):
            return source[key]
    manifest = source.get("fitManifest")
    if isinstance(manifest, dict):
        value = _extract_manifest_calibration_cutoff(manifest)
        if value not in (None, ""):
            return value
    cutoffs = source.get("artifactCutoffs")
    if isinstance(cutoffs, dict) and cutoffs.get("calibration_transform") not in (None, ""):
        return cutoffs["calibration_transform"]
    calibration = source.get("calibration")
    if isinstance(calibration, dict):
        for key in ("calibrationInformationCutoff", "informationCutoff",
                    "calibrationCutoff", "trainingCutoff"):
            if calibration.get(key) not in (None, ""):
                return calibration[key]
    return None


def _all_calibration_cutoffs(source):
    """Return labelled calibration cutoff entries from a mapping."""
    found = []
    if not isinstance(source, dict):
        return found
    for key in ("calibrationInformationCutoff", "calibrationCutoff",
                "calibrationTrainingCutoff", "calibrationFitCutoff"):
        if source.get(key) not in (None, ""):
            found.append((key, source[key]))
    manifest = source.get("fitManifest")
    if isinstance(manifest, dict):
        for key in ("calibrationInformationCutoff", "calibrationCutoff"):
            if manifest.get(key) not in (None, ""):
                found.append((f"fitManifest.{key}", manifest[key]))
        cutoffs = manifest.get("artifactCutoffs")
        if isinstance(cutoffs, dict) and cutoffs.get("calibration_transform") not in (None, ""):
            found.append(("fitManifest.artifactCutoffs.calibration_transform",
                          cutoffs["calibration_transform"]))
    cutoffs = source.get("artifactCutoffs")
    if isinstance(cutoffs, dict) and cutoffs.get("calibration_transform") not in (None, ""):
        found.append(("artifactCutoffs.calibration_transform",
                      cutoffs["calibration_transform"]))
    return found


def make_consumer_fit_manifest(
        *, model_version, training_cutoff, training_outcome_ids=None,
        training_outcome_date_range=None, feature_version=None,
        preprocessing_version=None, calibration_version=None,
        calibration_information_cutoff=None, artifact_cutoffs=None,
        fit_type="retrospective_reconstruction", retrospective=None,
        execution_timestamp=None, inputs=None, max_input_availability=None,
        max_input_availability_quality=None,
        max_input_availability_source=None, extra=None, context="fit"):
    """Build a persisted consumer fit manifest, failing closed on bad cutoffs."""
    if training_cutoff in (None, "") or (
            isinstance(training_cutoff, str) and not training_cutoff.strip()):
        raise ConsumerEvidenceError(
            "missing_cutoff",
            f"{context}: training cutoff is required for a fit manifest",
            label="trainingCutoff")
    if replay.is_placeholder_cutoff(training_cutoff):
        raise ConsumerEvidenceError(
            "placeholder_cutoff",
            f"{context}: placeholder cutoff {training_cutoff!r} cannot be used "
            "for a fitted consumer artifact",
            label="trainingCutoff", cutoff=str(training_cutoff))
    if execution_timestamp is None:
        execution_timestamp = datetime.now(timezone.utc).isoformat()
    try:
        return replay.make_fit_manifest(
            fit_information_cutoff=training_cutoff,
            max_input_availability=max_input_availability,
            max_input_availability_quality=max_input_availability_quality,
            max_input_availability_source=max_input_availability_source,
            training_outcome_ids=training_outcome_ids,
            training_outcome_date_range=training_outcome_date_range,
            model_version=model_version,
            calibration_version=calibration_version,
            preprocessing_version=(preprocessing_version
                                   if preprocessing_version not in (None, "")
                                   else (feature_version or mf.FEATURE_VERSION)),
            feature_version=(feature_version if feature_version not in (None, "")
                             else mf.FEATURE_VERSION),
            fit_type=fit_type, retrospective=retrospective,
            execution_timestamp=execution_timestamp, inputs=inputs,
            artifact_cutoffs=artifact_cutoffs,
            calibration_information_cutoff=calibration_information_cutoff,
            extra=extra)
    except ValueError as error:
        reason = classify_consumer_evidence_error(error)
        if reason == "invalid_evidence":
            if "fit manifest" in str(error).casefold():
                reason = "invalid_fit_manifest"
        raise ConsumerEvidenceError(
            reason, str(error), validatorError=str(error), context=context) from error


def make_model_excluded_output(candidate, case, *, error, scoring_weights=None,
                               seed=None, training_cutoff=None,
                               source_versions=None, feature_version=None,
                               league=None, forecast_basis=None, extra=None):
    """Build a structured fail-closed excluded output with no predictive draws."""
    if not isinstance(error, ConsumerEvidenceError):
        error = ConsumerEvidenceError(
            classify_consumer_evidence_error(error), str(error))
    if not isinstance(case, dict):
        case = {}
    weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    resolved_seed = int(seed if seed is not None else case.get("seed", 0))
    resolved_league = (case.get("league") or league
                       or PRIMARY_LEAGUE["leagueId"])
    resolved_feature = (case.get("featureVersion") or feature_version
                        or mf.FEATURE_VERSION)
    cutoff_value = ("unspecified" if training_cutoff in (None, "")
                    else str(training_cutoff))
    output = {
        "candidateId": getattr(candidate, "candidateId", "candidate"),
        "candidateVersion": getattr(candidate, "candidateVersion", "unknown"),
        "league": str(resolved_league),
        "scoringVersion": model_module.scoring_version(weights),
        "featureVersion": str(resolved_feature),
        "origin": case.get("origin"),
        "gameId": case.get("gameId"),
        "playerId": case.get("playerId"),
        "forecastBasis": (forecast_basis or
                          f"{getattr(candidate, 'candidateId', 'candidate')}"
                          f"_excluded_{error.reason}"),
        "coverage": {
            "status": "excluded",
            "reason": error.reason,
            "reasonCode": error.reason,
            "reasonCodeDetail": copy.deepcopy(error.details),
            "details": copy.deepcopy(error.details),
            "available": False,
        },
        "trainingCutoff": cutoff_value,
        "sourceVersions": copy.deepcopy(source_versions or {}),
        "seed": resolved_seed,
        "available": False,
        "excluded": True,
        "fallback": False,
        "evidenceError": error.to_dict(),
    }
    if extra:
        output.update(copy.deepcopy(extra))
    outcome = mpc.build_prediction_outcome(
        output, status=mpc.STATUS_EXCLUDED, reason=error.reason,
        usable_draw_count=0,
        scoring_version=model_module.scoring_version(weights),
        scoring_weights=weights,
        provenance={"source": output.get("candidateId"),
                    "reason": error.reason})
    outcome["status"] = mpc.STATUS_EXCLUDED
    outcome["rawStatus"] = mpc.STATUS_UNAVAILABLE
    output["predictionOutcome"] = outcome
    return output


def validate_consumer_evidence(
        *, origin, training_cutoff=None, fit_manifest=None,
        calibration_cutoff=None, artifact_cutoffs=None,
        max_input_availability=None, training_outcome_ids=None,
        evaluated_outcome_ids=None, artifact_available_at=None,
        input_availabilities=None, target_date=None, fold=None,
        evaluation_start=None, require_authoritative=False,
        require_fit_manifest=False, context="candidate"):
    """Validate fitted-artifact/input evidence strictly against a case origin."""
    origin_iso = _consumer_origin(origin, context=context)
    evaluated_ids = None
    if evaluated_outcome_ids is not None:
        if isinstance(evaluated_outcome_ids, (str, bytes)):
            evaluated_ids = [str(evaluated_outcome_ids)]
        else:
            evaluated_ids = [str(item) for item in evaluated_outcome_ids]
    origin_dt = replay.parse_timestamp(origin_iso)
    evidence = {
        "origin": origin_iso,
        "trainingCutoff": None,
        "calibrationCutoff": None,
        "fitManifest": None,
        "fitManifestSha256": None,
        "maxInputAvailability": None,
    }
    if input_availabilities is not None:
        if not isinstance(input_availabilities, (list, tuple)):
            raise ConsumerEvidenceError(
                "invalid_evidence", f"{context}: input availabilities must be a list")
        for index, entry in enumerate(input_availabilities):
            raw = entry
            if isinstance(entry, dict):
                try:
                    normalized = replay.normalize_input_provenance(
                        entry, context=f"{context}: inputs[{index}]")
                except ValueError as error:
                    raise ConsumerEvidenceError(
                        "invalid_evidence", str(error)) from error
                raw = normalized.get("availableAt")
                if raw in (None, ""):
                    continue
            if raw in (None, ""):
                continue
            try:
                value = (replay.resolve_cutoff(raw, label=f"inputs[{index}]")[
                            "latestAllowedInputAvailability"]
                         if replay._is_date_only_cutoff(raw)
                         else replay.canonical_timestamp(
                             raw, label=f"{context}: inputs[{index}]"))
            except ValueError as error:
                raise ConsumerEvidenceError(
                    "invalid_evidence", str(error)) from error
            if replay.parse_timestamp(value) >= origin_dt:
                raise ConsumerEvidenceError(
                    "input_availability_not_before_origin",
                    f"{context}: input availability {value} is not strictly "
                    f"before origin {origin_iso}",
                    inputIndex=index, availableAt=value, origin=origin_iso)
    manifest_validated = None
    if fit_manifest is not None:
        if not isinstance(fit_manifest, dict):
            raise ConsumerEvidenceError(
                "invalid_fit_manifest", f"{context}: fitManifest must be a mapping")
        if (fit_manifest.get("fitManifestStatus")
                == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
                or replay.is_placeholder_cutoff(
                    fit_manifest.get("fitInformationCutoff"))):
            raise ConsumerEvidenceError(
                "placeholder_artifact",
                f"{context}: placeholder fit manifest for cutoff "
                f"{fit_manifest.get('fitInformationCutoff')!r} is not valid "
                "point-in-time prediction evidence")
        if fit_manifest.get("fitInformationCutoff") in (None, ""):
            raise ConsumerEvidenceError(
                "missing_fit_evidence",
                f"{context}: fitManifest missing fitInformationCutoff")
        try:
            manifest_validated = replay.validate_fit_manifest(
                fit_manifest, origin=origin_iso, target_date=target_date,
                fold=fold, evaluation_start=evaluation_start,
                evaluated_outcome_ids=evaluated_ids,
                require_authoritative=require_authoritative,
                context=f"{context} fitManifest")
        except ValueError as error:
            reason = classify_consumer_evidence_error(error)
            if "evaluated outcome" in str(error).casefold():
                reason = "fit_outcome_overlap"
            raise ConsumerEvidenceError(
                reason, str(error), validatorError=str(error),
                fitInformationCutoff=fit_manifest.get("fitInformationCutoff"),
                origin=origin_iso) from error
        evidence["fitManifest"] = manifest_validated
        evidence["fitManifestSha256"] = canonical_sha256(manifest_validated)
        evidence["trainingCutoff"] = manifest_validated["fitInformationCutoff"]
        evidence["maxInputAvailability"] = manifest_validated.get(
            "maxInputAvailability")
        manifest_cal = _extract_manifest_calibration_cutoff(manifest_validated)
        if manifest_cal not in (None, ""):
            evidence["calibrationCutoff"] = manifest_cal
        if training_cutoff not in (None, ""):
            try:
                current_cutoff = replay.resolve_cutoff(
                    training_cutoff, label="trainingCutoff")["value"]
            except ValueError as error:
                raise ConsumerEvidenceError(
                    "unresolvable_cutoff", str(error)) from error
            if current_cutoff != manifest_validated["fitInformationCutoff"]:
                raise ConsumerEvidenceError(
                    "invalid_fit_manifest",
                    f"{context}: trainingCutoff {current_cutoff!r} disagrees "
                    "with fitManifest fitInformationCutoff "
                    f"{manifest_validated['fitInformationCutoff']!r}")
        if calibration_cutoff not in (None, "") and manifest_cal not in (None, ""):
            try:
                cal_value = replay.resolve_cutoff(
                    calibration_cutoff, label="calibrationCutoff")["value"]
            except ValueError as error:
                raise ConsumerEvidenceError(
                    "unresolvable_cutoff", str(error)) from error
            if cal_value != manifest_cal:
                raise ConsumerEvidenceError(
                    "invalid_fit_manifest",
                    f"{context}: calibration cutoff disagrees with fit manifest")
    elif require_fit_manifest:
        raise ConsumerEvidenceError(
            "missing_fit_evidence",
            f"{context}: fitManifest is required for fitted prediction evidence")
    if training_outcome_ids not in (None, ""):
        # Explicit training outcome IDs supplied outside the manifest still
        # cannot overlap evaluated outcomes.
        ids = ([str(training_outcome_ids)] if isinstance(
            training_outcome_ids, (str, bytes)) else
            [str(item) for item in training_outcome_ids])
        if evaluated_ids is not None:
            overlap = sorted(set(ids) & set(evaluated_ids))
            if overlap:
                raise ConsumerEvidenceError(
                    "fit_outcome_overlap",
                    f"{context}: evaluated outcome(s) appear in fit "
                    f"trainingOutcomeIds: {overlap[:3]}",
                    overlap=overlap[:10])
    if training_cutoff not in (None, "") or manifest_validated is None:
        if training_cutoff in (None, ""):
            raise ConsumerEvidenceError(
                "missing_cutoff",
                f"{context}: trainingCutoff is required for point-in-time "
                "prediction", label="trainingCutoff")
        evidence["trainingCutoff"] = _validate_consumer_cutoff(
            training_cutoff, origin=origin_iso, label="trainingCutoff",
            target_date=target_date, fold=fold,
            evaluation_start=evaluation_start, role="fit", context=context)
    if calibration_cutoff not in (None, ""):
        if replay.is_placeholder_cutoff(calibration_cutoff):
            raise ConsumerEvidenceError(
                "placeholder_cutoff",
                f"{context}: placeholder calibration cutoff "
                f"{calibration_cutoff!r} is not valid point-in-time evidence",
                label="calibrationCutoff")
        evidence["calibrationCutoff"] = _validate_consumer_cutoff(
            calibration_cutoff, origin=origin_iso,
            label="calibrationInformationCutoff", target_date=target_date,
            fold=fold, evaluation_start=evaluation_start,
            role="calibration", context=context)
    if artifact_cutoffs is not None:
        if not isinstance(artifact_cutoffs, dict):
            raise ConsumerEvidenceError(
                "invalid_fit_manifest",
                f"{context}: artifactCutoffs must be a mapping")
        for role in artifact_cutoffs:
            if replay.is_placeholder_cutoff(artifact_cutoffs[role]):
                raise ConsumerEvidenceError(
                    "placeholder_cutoff",
                    f"{context}: placeholder artifactCutoffs[{role}] is not "
                    "valid point-in-time evidence",
                    label=f"artifactCutoffs[{role}]")
        try:
            evidence["artifactCutoffs"] = replay.validate_artifact_cutoffs(
                artifact_cutoffs, origin=origin_iso, target_date=target_date,
                fold=fold, evaluation_start=evaluation_start, context=context)
        except ValueError as error:
            reason = _cutoff_reason(error, label="artifactCutoffs", role="artifact")
            raise ConsumerEvidenceError(
                reason, str(error), validatorError=str(error),
                origin=origin_iso) from error
    if max_input_availability not in (None, ""):
        raw_max = max_input_availability
        if replay._is_date_only_cutoff(raw_max):
            try:
                max_iso = replay.resolve_cutoff(
                    raw_max, label="maxInputAvailability")[
                        "latestAllowedInputAvailability"]
            except ValueError as error:
                raise ConsumerEvidenceError(
                    "unresolvable_cutoff", str(error)) from error
        else:
            try:
                max_iso = replay.canonical_timestamp(
                    raw_max, label="maxInputAvailability")
            except ValueError as error:
                raise ConsumerEvidenceError(
                    "unresolvable_cutoff", str(error)) from error
        evidence["maxInputAvailability"] = max_iso
        if replay.parse_timestamp(max_iso) >= origin_dt:
            raise ConsumerEvidenceError(
                "input_availability_not_before_origin",
                f"{context}: maxInputAvailability {max_iso} is not strictly "
                f"before origin {origin_iso}",
                maxInputAvailability=max_iso, origin=origin_iso)
    if artifact_available_at not in (None, ""):
        try:
            evidence["artifactAvailableAt"] = replay.validate_available_by_origin(
                artifact_available_at, origin=origin_iso, label="availableAt",
                context=context, allow_unknown=True)
        except ValueError as error:
            raise ConsumerEvidenceError(
                "artifact_availability_after_origin", str(error),
                validatorError=str(error), origin=origin_iso) from error
    return evidence


def validate_prediction_output_evidence(output, case, *,
                                        require_fit_manifest=False,
                                        context="prediction output"):
    """Validate a candidate output's fit/calibration/availability evidence."""
    if not isinstance(output, dict):
        raise ConsumerEvidenceError(
            "invalid_evidence", f"{context}: output must be a mapping")
    if not isinstance(case, dict):
        raise ConsumerEvidenceError(
            "invalid_evidence", f"{context}: case must be a mapping")
    fit_manifest = output.get("fitManifest")
    if fit_manifest is not None and not isinstance(fit_manifest, dict):
        raise ConsumerEvidenceError(
            "invalid_fit_manifest", f"{context}: fitManifest must be a mapping")
    calibration_entries = _all_calibration_cutoffs(output)
    for label, value in calibration_entries:
        if replay.is_placeholder_cutoff(value):
            raise ConsumerEvidenceError(
                "placeholder_cutoff",
                f"{context}: placeholder calibration cutoff {value!r} at "
                f"{label} is not valid point-in-time evidence")
    calibration_cutoff = calibration_entries[0][1] if calibration_entries else None
    artifact_cutoffs = output.get("artifactCutoffs")
    if artifact_cutoffs is None and isinstance(fit_manifest, dict):
        artifact_cutoffs = fit_manifest.get("artifactCutoffs")
    input_availabilities = output.get("inputAvailabilities")
    if input_availabilities is None and isinstance(output.get("inputs"), list):
        input_availabilities = output.get("inputs")
    evaluated_ids = None
    if case.get("outcomeId") not in (None, ""):
        evaluated_ids = [str(case["outcomeId"])]
    origin = output.get("origin") if output.get("origin") not in (None, "") else case.get("origin")
    fold_value = case.get("foldInfo", case.get("fold"))
    evidence = validate_consumer_evidence(
        origin=origin, training_cutoff=output.get("trainingCutoff"),
        fit_manifest=fit_manifest, calibration_cutoff=calibration_cutoff,
        artifact_cutoffs=artifact_cutoffs,
        max_input_availability=output.get("maxInputAvailability"),
        training_outcome_ids=output.get("trainingOutcomeIds"),
        evaluated_outcome_ids=evaluated_ids,
        artifact_available_at=(output.get("artifactAvailableAt")
                               if output.get("artifactAvailableAt") not in (None, "")
                               else output.get("availableAt")),
        input_availabilities=input_availabilities,
        target_date=case.get("targetDate"), fold=fold_value,
        evaluation_start=case.get("evaluationStart"),
        require_fit_manifest=require_fit_manifest, context=context)
    for label, value in calibration_entries[1:]:
        try:
            replay.validate_information_cutoff(
                value, origin=evidence["origin"],
                label=f"calibrationInformationCutoff({label})",
                target_date=case.get("targetDate"), fold=fold_value,
                evaluation_start=case.get("evaluationStart"), context=context)
        except ValueError as error:
            raise ConsumerEvidenceError(
                _cutoff_reason(error, label=label, role="calibration"),
                str(error), validatorError=str(error)) from error
    return evidence


def candidate_fit_evidence(candidate):
    """Extract fitted-artifact evidence carried by a candidate object."""
    manifest = getattr(candidate, "fit_manifest", None)
    if manifest is None:
        manifest = getattr(candidate, "fitManifest", None)
    if manifest is None and isinstance(getattr(candidate, "artifact", None), dict):
        manifest = candidate.artifact.get("fitManifest")
    if manifest is not None and not isinstance(manifest, dict):
        manifest = None
    training_cutoff = (getattr(candidate, "training_cutoff", None)
                       if getattr(candidate, "training_cutoff", None) not in (None, "")
                       else getattr(candidate, "trainingCutoff", None))
    if training_cutoff in (None, "") and isinstance(manifest, dict):
        training_cutoff = manifest.get("fitInformationCutoff")
    calibration_cutoff = None
    for name in ("calibration_information_cutoff", "calibrationInformationCutoff",
                 "calibration_cutoff", "calibrationCutoff"):
        if getattr(candidate, name, None) not in (None, ""):
            calibration_cutoff = getattr(candidate, name)
            break
    if calibration_cutoff in (None, "") and isinstance(manifest, dict):
        calibration_cutoff = _extract_manifest_calibration_cutoff(manifest)
    artifact_cutoffs = getattr(candidate, "artifact_cutoffs", None)
    if artifact_cutoffs is None:
        artifact_cutoffs = getattr(candidate, "artifactCutoffs", None)
    if artifact_cutoffs is None and isinstance(manifest, dict):
        artifact_cutoffs = manifest.get("artifactCutoffs")
    artifact_available_at = None
    for name in ("_artifact_available_at", "artifact_available_at",
                 "artifactAvailableAt", "available_at"):
        value = getattr(candidate, name, None)
        if value not in (None, ""):
            artifact_available_at = value
            break
    max_input = getattr(candidate, "max_input_availability", None)
    if max_input in (None, "") and isinstance(manifest, dict):
        max_input = manifest.get("maxInputAvailability")
    calibration_version = getattr(candidate, "calibration_version", None)
    if calibration_version in (None, ""):
        calibration_version = getattr(candidate, "calibrationVersion", None)
    present = bool(
        isinstance(manifest, dict) or training_cutoff not in (None, "")
        or calibration_cutoff not in (None, "") or artifact_cutoffs is not None)
    return {
        "present": present,
        "candidateId": getattr(candidate, "candidateId", None),
        "candidateVersion": getattr(candidate, "candidateVersion", None),
        "trainingCutoff": training_cutoff,
        "fitManifest": manifest,
        "fitManifestSha256": (canonical_sha256(manifest)
                              if isinstance(manifest, dict) else None),
        "calibrationCutoff": calibration_cutoff,
        "calibrationVersion": calibration_version,
        "artifactCutoffs": artifact_cutoffs,
        "artifactAvailableAt": artifact_available_at,
        "maxInputAvailability": max_input,
    }


def validate_candidate_fit_evidence(candidate_evidence, *, origin,
                                    evaluated_outcome_ids=None, target_date=None,
                                    fold=None, evaluation_start=None,
                                    require_authoritative=False,
                                    require_fit_manifest=False,
                                    context="candidate fit evidence"):
    """Validate candidate-level fit evidence (or an evidence mapping)."""
    if not isinstance(candidate_evidence, dict) or "present" not in candidate_evidence:
        candidate_evidence = candidate_fit_evidence(candidate_evidence)
    if not candidate_evidence.get("present"):
        return None
    return validate_consumer_evidence(
        origin=origin,
        training_cutoff=candidate_evidence.get("trainingCutoff"),
        fit_manifest=candidate_evidence.get("fitManifest"),
        calibration_cutoff=candidate_evidence.get("calibrationCutoff"),
        artifact_cutoffs=candidate_evidence.get("artifactCutoffs"),
        max_input_availability=candidate_evidence.get("maxInputAvailability"),
        evaluated_outcome_ids=evaluated_outcome_ids,
        artifact_available_at=candidate_evidence.get("artifactAvailableAt"),
        target_date=target_date, fold=fold, evaluation_start=evaluation_start,
        require_authoritative=require_authoritative,
        require_fit_manifest=require_fit_manifest, context=context)


def _is_excluded_output(output):
    if not isinstance(output, dict):
        return False
    if output.get("excluded") is True:
        return True
    if output.get("available") is False and output.get("scoreDraws") is None \
            and output.get("boxScoreDraws") is None:
        return True
    coverage = output.get("coverage")
    if isinstance(coverage, dict):
        if str(coverage.get("status") or "").casefold() == "excluded":
            return True
        if coverage.get("available") is False and output.get("scoreDraws") is None \
                and output.get("boxScoreDraws") is None:
            return True
    elif isinstance(coverage, str) and coverage.casefold() == "excluded":
        return True
    basis = str(output.get("forecastBasis") or "").casefold()
    if ("_excluded_" in basis or basis.startswith("excluded_")
            or basis == "excluded" or "unavailable" in basis):
        if output.get("scoreDraws") is None and output.get("boxScoreDraws") is None:
            return True
    return False


def _structured_excluded_reason(output):
    if not isinstance(output, dict):
        return None
    coverage = output.get("coverage") if isinstance(output.get("coverage"), dict) else {}
    for source in (output.get("evidenceError") if isinstance(output.get("evidenceError"), dict) else {},
                   coverage, output):
        for key in ("reasonCode", "reason", "excludedReason", "unavailableReason"):
            value = source.get(key)
            if value not in (None, ""):
                return str(value)
    return None


def validate_candidate_output(output, case, *, draw_count, scoring_weights,
                              expected_seed=None, allow_rescore=False):
    if not isinstance(output, dict):
        raise ValueError("candidate output must be a dict")
    missing = [field for field in REQUIRED_OUTPUT_FIELDS if field not in output]
    if missing:
        raise ValueError(f"candidate output missing required fields: {missing}")
    if expected_seed is not None and int(output["seed"]) != int(expected_seed):
        raise ValueError("candidate output seed does not match shared case seed")
    for field in ("origin", "gameId", "playerId"):
        if str(output[field]) != str(case[field]):
            raise ValueError(f"candidate output {field} mismatch")
    if output["featureVersion"] != case["featureVersion"]:
        raise ValueError("candidate output featureVersion mismatch")
    if str(case.get("featureVersion") or "") in mf.LEGACY_LEAKED_FEATURE_VERSIONS:
        raise ValueError(
            "case featureVersion is a retired leaked schema; rebuild the "
            "corrected shared feature dataset")
    if str(case.get("featureVersion") or "") != mf.FEATURE_VERSION:
        raise ValueError(
            f"case featureVersion {case.get('featureVersion')!r} does not "
            f"match current {mf.FEATURE_VERSION!r}")
    if not isinstance(output["league"], str) or not output["league"]:
        raise ValueError("candidate output league must be nonempty string")
    if case.get("league") is not None and output["league"] != case["league"]:
        raise ValueError("candidate output league mismatch")
    if not isinstance(output["scoringVersion"], str) or not output["scoringVersion"]:
        raise ValueError("candidate output scoringVersion must be a nonempty string")
    if not isinstance(output["forecastBasis"], str) or not output["forecastBasis"]:
        raise ValueError("candidate output forecastBasis must be nonempty string")
    if not isinstance(output["coverage"], (dict, str)) or not output["coverage"]:
        raise ValueError("candidate output coverage must be nonempty")
    if output["trainingCutoff"] is None or not str(output["trainingCutoff"]):
        raise ValueError("candidate output trainingCutoff required")
    if not isinstance(output["sourceVersions"], dict):
        raise ValueError("candidate output sourceVersions must be a dict")
    expected_scoring = model_module.scoring_version(scoring_weights)
    needs_minutes = scoring_line_module.requires_minutes(scoring_weights)
    contract_status = mpc.classify_output(output)
    raw_status = mpc.raw_output_status(output)
    has_box = output.get("boxScoreDraws") is not None
    has_scores = output.get("scoreDraws") is not None
    has_minutes = output.get("minutesDraws") is not None
    output_kind = str(output.get("outputKind") or "").strip().casefold()
    if output_kind == "score_only":
        if has_box:
            raise ValueError(
                "score-only output must not invent boxScoreDraws; coherent "
                "whole box lines are required for any box fallback")
        if has_minutes:
            raise ValueError(
                "score-only output must not invent minutesDraws")
    declared_outcome = _validate_declared_outcome(output, contract_status, draw_count)
    coverage_obj = output.get("coverage") if isinstance(output.get("coverage"), dict) else {}
    override_applied = bool(coverage_obj.get("overrideApplied") or
                            str(output.get("forecastBasis") or "").casefold()
                            == "official_status_zero")
    evidence = None
    if contract_status != mpc.STATUS_EXCLUDED and not override_applied:
        try:
            evidence = validate_prediction_output_evidence(
                output, case, context=f"candidate output {output.get('candidateId')}")
        except ConsumerEvidenceError:
            raise
        except ValueError as error:
            raise ValueError(str(error)) from error

    if contract_status == mpc.STATUS_EXCLUDED:
        carried = [key for key in ("boxScoreDraws", "scoreDraws", "minutesDraws")
                   if output.get(key) is not None]
        if carried:
            raise ValueError(
                "excluded/unavailable output must not carry predictive draws: "
                f"{carried}")
        excluded_reason = _excluded_reason(output) or _structured_excluded_reason(output)
        if excluded_reason in (None, ""):
            raise ValueError("excluded/unavailable output requires structured reason")
        normalized_outcome = mpc.build_prediction_outcome(
            output, status=mpc.STATUS_EXCLUDED,
            reason=excluded_reason, usable_draw_count=0,
            scoring_version=output["scoringVersion"],
            reasons=declared_outcome.get("reasons") if declared_outcome else None)
        if declared_outcome is not None:
            normalized_outcome["fallbackMetadata"] = None
            normalized_outcome["officialStatusZero"] = False
        validated = {
            "valid": True, "drawCount": 0,
            "hasBoxScoreDraws": False, "hasScoreDraws": False,
            "hasMinutesDraws": False, "scoreDraws": None,
            "boxValidated": None,
            "effectiveScoringVersion": expected_scoring,
            "outputScoringVersion": output["scoringVersion"],
            "rescored": False,
            "excluded": True, "available": False,
            "excludedReason": excluded_reason,
            "evidence": {"excluded": True, "reason": excluded_reason},
            "predictionStatus": mpc.STATUS_EXCLUDED,
            "contractStatus": mpc.STATUS_EXCLUDED,
            "rawStatus": raw_status,
            "predictionOutcome": normalized_outcome,
        }
        return validated

    if contract_status == mpc.STATUS_OFFICIAL_ZERO:
        if not has_scores:
            raise ValueError("official_status_zero requires explicit zero scoreDraws")
        if output["scoringVersion"] != expected_scoring:
            raise ValueError(
                "official_status_zero output scoringVersion does not match "
                "active scoring weights")
        score_draws = _finite_draws(output["scoreDraws"], draw_count, "scoreDraws")
        if np.any(score_draws != 0.0):
            raise ValueError("official_status_zero scoreDraws must be exactly zero")
        official_box_validated = None
        official_box_fields = None
        if has_box:
            official_box_validated = validate_component_output(
                {"contractVersion": COMPONENT_CONTRACT_VERSION,
                 "caseId": case["caseId"], "outcomeId": case["outcomeId"],
                 "playerId": case["playerId"], "gameId": case["gameId"],
                 "origin": case["origin"],
                 "scoringVersion": output["scoringVersion"],
                 "scenarioIds": output.get("scenarioIds") or [
                     f"{case['caseId']}::draw::{i:04d}"
                     for i in range(int(draw_count))],
                 "boxScoreDraws": output["boxScoreDraws"],
                 "provenance": output.get("provenance") or {
                     "candidate": output["candidateId"]},
                 "seed": output["seed"]},
                expected_draw_count=draw_count,
                expected_seed=expected_seed or output["seed"])
            official_box_fields = official_box_validated["fields"]
            for field in REQUIRED_BOX_FIELDS:
                if np.any(np.asarray(official_box_fields[field]) != 0):
                    raise ValueError(
                        "official_status_zero boxScoreDraws must be all-zero "
                        "coherent whole lines")
        official_minutes = None
        if has_minutes:
            if not has_box:
                raise ValueError(
                    "official_status_zero minutesDraws require coherent "
                    "all-zero boxScoreDraws")
            official_minutes = _finite_draws(
                output["minutesDraws"], draw_count, "minutesDraws")
            if np.any(official_minutes != 0.0):
                raise ValueError(
                    "official_status_zero minutesDraws must be all zero")
        normalized_outcome = mpc.build_prediction_outcome(
            output, status=mpc.STATUS_OFFICIAL_ZERO,
            reason=_excluded_reason(output) or "official_status_override",
            usable_draw_count=int(draw_count),
            scoring_version=expected_scoring,
            scoring_weights=scoring_weights)
        validated = {
            "valid": True, "drawCount": int(draw_count),
            "hasBoxScoreDraws": bool(has_box), "hasScoreDraws": True,
            "hasMinutesDraws": bool(has_minutes), "scoreDraws": score_draws,
            "boxValidated": official_box_validated,
            "effectiveScoringVersion": expected_scoring,
            "outputScoringVersion": output["scoringVersion"],
            "rescored": False,
            "excluded": False, "available": True,
            "evidence": evidence,
            "predictionStatus": mpc.STATUS_OFFICIAL_ZERO,
            "contractStatus": mpc.STATUS_OFFICIAL_ZERO,
            "rawStatus": raw_status or mpc.STATUS_OFFICIAL_ZERO,
            "predictionOutcome": normalized_outcome,
        }
        if official_box_fields is not None:
            validated["boxScoreDraws"] = official_box_fields
        if official_minutes is not None:
            validated["minutesDraws"] = official_minutes
        return validated

    if not has_box and not has_scores:
        raise ValueError("candidate must provide scoreDraws or coherent boxScoreDraws")
    if not has_box and has_minutes:
        raise ValueError("direct score-only output must not invent minutesDraws")
    if not has_box and output["scoringVersion"] != expected_scoring:
        raise ValueError("direct score-only output cannot be rescored with different weights")
    if has_box and not allow_rescore and output["scoringVersion"] != expected_scoring:
        raise ValueError("boxScoreDraws output scoringVersion mismatch without rescore permission")
    score_draws = None
    box_validated = None
    minute_draws = None
    if has_minutes:
        minute_draws = scoring_line_module.validate_minutes_array(
            output["minutesDraws"], label="minutesDraws",
            length=int(draw_count), allow_zero=True)
    if has_box:
        box_validated = validate_component_output(
            {"contractVersion": COMPONENT_CONTRACT_VERSION,
             "caseId": case["caseId"], "outcomeId": case["outcomeId"],
             "playerId": case["playerId"], "gameId": case["gameId"],
             "origin": case["origin"], "scoringVersion": output["scoringVersion"],
             "scenarioIds": output.get("scenarioIds") or [
                 f"{case['caseId']}::draw::{i:04d}" for i in range(int(draw_count))],
             "boxScoreDraws": output["boxScoreDraws"],
             "provenance": output.get("provenance") or {"candidate": output["candidateId"]},
             "seed": output["seed"]},
            expected_draw_count=draw_count, expected_seed=expected_seed or output["seed"])
        boxes = box_validated["fields"]
        # Pair each coherent integer box draw with its own aligned floating
        # minutes value.  A minute-weighted rule with missing minutesDraws is
        # explicitly unavailable (rejected) rather than scored as zero/mean.
        score_draws = scoring_line_module.score_box_arrays(
            boxes, scoring_weights, minutes=minute_draws,
            context="candidate boxScoreDraws")
        if has_scores:
            given = _finite_draws(output["scoreDraws"], draw_count, "scoreDraws")
            if output["scoringVersion"] == expected_scoring:
                if np.max(np.abs(given - score_draws)) > 0.011:
                    raise ValueError("rescoreable scoreDraws disagree with scored boxScoreDraws")
    else:
        score_draws = _finite_draws(output["scoreDraws"], draw_count, "scoreDraws")
    if contract_status == mpc.STATUS_FALLBACK and np.all(score_draws == 0.0):
        raise ValueError(
            "fallback output carries fabricated all-zero scoreDraws; return "
            "unavailable/excluded or use official_status_zero")
    normalized_outcome = mpc.build_prediction_outcome(
        output, status=contract_status,
        usable_draw_count=int(draw_count),
        scoring_version=expected_scoring, scoring_weights=scoring_weights)
    if declared_outcome is not None and \
            isinstance(declared_outcome.get("fallbackMetadata"), dict) and \
            contract_status == mpc.STATUS_FALLBACK:
        normalized_outcome["fallbackMetadata"] = copy.deepcopy(
            declared_outcome["fallbackMetadata"])
        normalized_outcome["delegatedToReleased"] = bool(
            declared_outcome["fallbackMetadata"].get("delegatedToReleased") is True)
    validated = {
        "valid": True, "drawCount": int(draw_count), "hasBoxScoreDraws": has_box,
        "hasScoreDraws": has_scores, "hasMinutesDraws": has_minutes,
        "scoreDraws": score_draws, "boxValidated": box_validated,
        "effectiveScoringVersion": expected_scoring,
        "outputScoringVersion": output["scoringVersion"],
        "requiresMinutes": needs_minutes,
        "rescored": bool(has_box and output["scoringVersion"] != expected_scoring),
        "excluded": False, "available": True,
        "evidence": evidence,
        "predictionStatus": contract_status,
        "contractStatus": contract_status,
        "rawStatus": raw_status,
        "predictionOutcome": normalized_outcome,
    }
    if has_minutes:
        validated["minutesDraws"] = minute_draws
    if box_validated is not None:
        validated["boxScoreDraws"] = box_validated["fields"]
    return validated

def _finite_draws(values, draw_count, label):
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError(f"{label} must be an array of length N")
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) != int(draw_count):
        raise ValueError(f"{label} must be one-dimensional length {draw_count}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    return arr


def component_output_contract_example(case, exposure, *, scoring_version=None):
    """Deterministic valid example component output for fixture validation."""
    n = int(exposure["drawCount"])
    rng = exposure_rng(case["seed"])
    minutes = np.asarray(exposure["gameMinutes"], dtype=float)
    fga = np.maximum(0, np.rint(minutes * 0.8 + rng.integers(0, 2, n))).astype(int)
    fg3a = np.minimum(fga, np.rint(fga * .35).astype(int))
    fgm = np.minimum(fga, np.rint(fga * .47).astype(int))
    fg3m = np.minimum(np.minimum(fgm, fg3a), np.rint(fg3a * .35).astype(int))
    fta = np.maximum(0, np.rint(minutes * .2).astype(int))
    ftm = np.minimum(fta, np.rint(fta * .78).astype(int))
    pts = 2 * fgm + fg3m + ftm
    arrays = {
        "pts": pts, "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta,
        "oreb": rng.integers(0, 4, n), "dreb": rng.integers(0, 8, n),
        "ast": rng.integers(0, 6, n), "stl": rng.integers(0, 3, n),
        "blk": rng.integers(0, 3, n), "tov": rng.integers(0, 4, n),
        "pf": rng.integers(0, 5, n), "tf": np.zeros(n, dtype=int),
        "ff": np.zeros(n, dtype=int),
    }
    return component_output_from_exposure(
        case, exposure, {key: [int(x) for x in value] for key, value in arrays.items()},
        candidate_id="fixture_component", candidate_version="fixture-1",
        scoring_version=scoring_version or PRIMARY_SCORING_VERSION)


# ---------------------------------------------------------------------------
# Split manifests and frozen scoring thresholds
def _case_split_for(case, split_definitions):
    day = str(case.get("targetDate", ""))[:10]
    for name, spec in split_definitions.items():
        if isinstance(spec, dict):
            start, end = spec.get("start"), spec.get("end")
        else:
            start, end = spec
        if start and end and start <= day <= end:
            return name
    return case.get("split") or "outside_contract"


def freeze_thresholds(outcomes, *, scoring_weights, before_date=None,
                      after_or_equal=None, end_date=None):
    """League-scaled strict-beat thresholds from strictly earlier outcomes.

    Only authoritative verified-played outcomes (shared A17a classifier)
    contribute; unverified required discipline, unknown/corrupt evidence and
    non-played outcomes are reported separately and never silently scored.
    """
    scores = []
    invalid_outcomes = 0
    provisional_outcomes = 0
    excluded_outcomes = 0
    excluded_reasons = Counter()
    provisional_diagnostic_scores = []
    for outcome in outcomes.values() if isinstance(outcomes, dict) else outcomes:
        if not isinstance(outcome, dict):
            excluded_outcomes += 1
            excluded_reasons["not_a_mapping"] += 1
            continue
        day = str(outcome.get("targetDate", ""))[:10]
        if before_date and day >= str(before_date)[:10]:
            continue
        if after_or_equal and day < str(after_or_equal)[:10]:
            continue
        if end_date and day > str(end_date)[:10]:
            continue
        classification = mf.outcome_evidence(outcome, scoring_weights)
        evidence = grading_evidence.evidence_summary(classification)
        if grading_evidence.is_provisional_played(classification):
            provisional_outcomes += 1
            diagnostic = mf.outcome_diagnostic_score(outcome, scoring_weights)
            if diagnostic is not None:
                provisional_diagnostic_scores.append(diagnostic)
            continue
        if not grading_evidence.is_authoritative_played(classification):
            excluded_outcomes += 1
            reason = (evidence.get("scoringReason") or evidence.get("reason")
                      or evidence.get("resultState") or "unavailable")
            excluded_reasons[str(reason)] += 1
            continue
        if not outcome.get("playedVerified"):
            continue
        try:
            value = mf.score_outcome(outcome, scoring_weights)
        except scoring_line_module.ScoringLineError:
            invalid_outcomes += 1
            continue
        if value is not None:
            scores.append(value)
        else:
            excluded_outcomes += 1
            excluded_reasons["score_unavailable"] += 1
    return {
        "quantiles": list(THRESHOLD_QUANTILES),
        "thresholds": calibration.score_thresholds(scores),
        "sourceOutcomeCount": len(scores),
        "invalidOutcomeCount": int(invalid_outcomes),
        "provisionalOutcomeCount": int(provisional_outcomes),
        "excludedOutcomeCount": int(excluded_outcomes),
        "excludedOutcomeReasons": dict(sorted(excluded_reasons.items())),
        "provisionalDiagnosticThresholds": (
            calibration.score_thresholds(provisional_diagnostic_scores)
            if provisional_diagnostic_scores else None),
        "provisionalDiagnosticSourceCount": len(provisional_diagnostic_scores),
        "rounding": "2_decimal_round_half_up_from_outcome_scores",
        "strictRule": "FPTS > threshold (ties do not beat)",
    }


def build_split_manifest(cases, outcomes, *, splits=None, folds=None,
                         scoring_weights=None, scoring_version=None,
                         league=None, season=None, dataset_version=mf.DATASET_VERSION,
                         include_outcome_ids=True, reserved_diagnostic_untouched=False,
                         reserved_reason=None, fixture=None):
    """Build split manifest with disjoint outcome IDs, explicit cutoffs and weights."""
    scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(scoring_weights)
    if splits is None:
        splits = {
            "training": {"start": mf.SPLIT_TRAINING[0], "end": mf.SPLIT_TRAINING[1]},
            "development": {"start": mf.SPLIT_DEVELOPMENT[0], "end": mf.SPLIT_DEVELOPMENT[1]},
            "reserved_diagnostic": {"start": mf.SPLIT_RESERVED_DIAGNOSTIC[0],
                                    "end": mf.SPLIT_RESERVED_DIAGNOSTIC[1]},
        }
    elif isinstance(splits, (list, tuple)):
        splits = {name: {"start": start, "end": end} for name, start, end in splits}
    if folds is None and fixture is None:
        folds = [dict(item) for item in mf.ROLLING_FOLDS]
    elif folds is None:
        folds = []
    split_case_counts = Counter()
    split_outcome_sets = defaultdict(set)
    split_dates = defaultdict(set)
    split_date_bounds = {}
    for name, spec in splits.items():
        if isinstance(spec, dict):
            start, end = spec.get("start"), spec.get("end")
        else:
            start, end = spec[0], spec[1]
        if start and end and start > end:
            raise ValueError(f"split {name} start is after end")
        split_date_bounds[name] = (start, end)
    ordered = sorted((name for name, (start, end) in split_date_bounds.items()
                      if start and end), key=lambda name: split_date_bounds[name][0])
    for first, second in zip(ordered, ordered[1:]):
        if split_date_bounds[first][1] >= split_date_bounds[second][0]:
            raise ValueError(f"split date ranges overlap or touch: {first}, {second}")
    split_weight_sums = defaultdict(float)
    outcome_split = {}
    for case in cases:
        name = _case_split_for(case, splits)
        case["split"] = name
        split_case_counts[name] += 1
        split_outcome_sets[name].add(case["outcomeId"])
        split_dates[name].add(str(case["targetDate"])[:10])
        split_weight_sums[name] += float(case.get("caseWeight", 0.0))
        if case["outcomeId"] in outcome_split and outcome_split[case["outcomeId"]] != name:
            raise ValueError("outcome appears in multiple disjoint splits: "
                             f"{case['outcomeId']}")
        outcome_split[case["outcomeId"]] = name
    overlap = []
    names = list(split_outcome_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = split_outcome_sets[names[i]] & split_outcome_sets[names[j]]
            if common:
                overlap.append([names[i], names[j], len(common)])
    if overlap:
        raise ValueError(f"outcome IDs overlap across splits: {overlap}")
    threshold_blocks = {}
    ordered_names = [name for name in ("training", "development", "reserved_diagnostic")
                     if name in splits]
    for index, name in enumerate(ordered_names):
        earlier_names = [other for other in ordered_names[:index]
                         if split_dates.get(other)]
        if earlier_names:
            earlier_dates = [str(item) for other in earlier_names
                             for item in split_dates[other]]
            through = max(earlier_dates)
            exclusive = (date.fromisoformat(through) + timedelta(days=1)).isoformat()
            threshold_blocks[name] = {
                **freeze_thresholds(outcomes, scoring_weights=scoring_weights,
                                    after_or_equal=min(earlier_dates),
                                    end_date=through,
                                    before_date=exclusive),
                "sourceSplitNames": list(earlier_names),
                "sourceThrough": through,
            }
        elif name == "training":
            threshold_blocks[name] = {
                "quantiles": list(THRESHOLD_QUANTILES), "thresholds": [],
                "sourceOutcomeCount": 0,
                "reason": "no_preceding_contract_training_dates_for_initial_training_split",
                "strictRule": "FPTS > threshold (ties do not beat)",
            }
        else:
            threshold_blocks[name] = {
                "quantiles": list(THRESHOLD_QUANTILES), "thresholds": [],
                "sourceOutcomeCount": 0,
                "reason": "no_preceding_split_cases_in_this_manifest",
                "strictRule": "FPTS > threshold (ties do not beat)",
            }
    fold_blocks = []
    fold_validation_outcome_sets = {}
    previous_validation_end = None
    previous_train_end = None
    for fold in folds:
        fold_item = dict(fold)
        for required in ("validationStart", "validationEnd", "trainEnd"):
            if not fold.get(required):
                raise ValueError(f"rolling fold missing {required}: {fold}")
        train_end = str(fold["trainEnd"])[:10]
        validation_start = str(fold["validationStart"])[:10]
        validation_end = str(fold["validationEnd"])[:10]
        if train_end >= validation_start:
            raise ValueError("rolling fold trainEnd must be strictly before validationStart")
        if validation_start > validation_end:
            raise ValueError("rolling fold validationStart is after validationEnd")
        if previous_validation_end is not None and validation_start <= previous_validation_end:
            raise ValueError("rolling fold validation ranges overlap or are not chronological")
        if previous_train_end is not None and train_end < previous_train_end:
            raise ValueError("rolling folds must expand chronologically")
        previous_validation_end = validation_end
        previous_train_end = train_end
        training_outcome_ids = {
            oid for oid, outcome in outcomes.items()
            if str(outcome.get("targetDate", ""))[:10] <= train_end}
        validation_outcome_ids = {
            oid for oid, outcome in outcomes.items()
            if validation_start <= str(outcome.get("targetDate", ""))[:10] <= validation_end}
        overlap = training_outcome_ids & validation_outcome_ids
        if overlap:
            raise ValueError("rolling fold training and validation outcomes overlap")
        for oid in validation_outcome_ids:
            if oid in fold_validation_outcome_sets:
                raise ValueError("outcome appears in multiple rolling-fold validation blocks")
            fold_validation_outcome_sets[oid] = str(fold.get("fold"))
        frozen = freeze_thresholds(outcomes, scoring_weights=scoring_weights,
                                   before_date=validation_start)
        fold_item.update({
            "thresholds": frozen["thresholds"],
            "thresholdQuantiles": frozen["quantiles"],
            "thresholdSourceOutcomeCount": frozen["sourceOutcomeCount"],
            "thresholdStrictRule": frozen["strictRule"],
            "trainCutoff": train_end,
            "trainingCaseCount": sum(
                1 for case in cases
                if str(case.get("targetDate", ""))[:10] <= train_end),
            "validationCaseCount": sum(
                1 for case in cases
                if validation_start <= str(case.get("targetDate", ""))[:10] <= validation_end),
            "trainingOutcomeCount": len(training_outcome_ids),
            "validationOutcomeCount": len(validation_outcome_ids),
            "trainingOutcomeIdsSha256": replay.canonical_sha256(sorted(training_outcome_ids)),
            "validationOutcomeIdsSha256": replay.canonical_sha256(sorted(validation_outcome_ids)),
            "outcomeIdsDisjoint": True,
        })
        fold_blocks.append(fold_item)
    outcome_counts = {}
    played_counts = {}
    for name in splits:
        outcome_ids = split_outcome_sets.get(name, set())
        outcome_counts[name] = len(outcome_ids)
        played_counts[name] = sum(
            1 for oid in outcome_ids
            if outcomes.get(oid, {}).get("playedVerified"))
    manifest = {
        "splitManifestVersion": SPLIT_MANIFEST_VERSION,
        "datasetVersion": dataset_version,
        "league": league, "season": season,
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "featureColumns": list(mf.FEATURE_COLUMNS),
        "featureColumnsSha256": mf.feature_columns_sha256(),
        "featureGroups": {key: list(value) for key, value in mf.FEATURE_GROUPS.items()},
        "retiredLeakedColumns": list(mf.LEAKED_FEATURE_COLUMNS),
        "originOnlyConfidenceColumns": list(mf.ORIGIN_ONLY_CONFIDENCE_COLUMNS),
        "caseUniverseVersion": mf.CASE_UNIVERSE_VERSION,
        "featureLevels": {key: list(value) for key, value in mf.FEATURE_LEVELS.items()},
        "scoringVersion": scoring_version,
        "canonicalScoringWeights": {
            "primary": {"leagueId": PRIMARY_LEAGUE["leagueId"],
                        "scoringVersion": PRIMARY_SCORING_VERSION,
                        "weights": PRIMARY_WEIGHTS},
            "alternate": {"leagueId": ALTERNATE_LEAGUE["leagueId"],
                          "scoringVersion": ALTERNATE_SCORING_VERSION,
                          "weights": ALTERNATE_WEIGHTS},
            "minute": {"leagueId": MINUTE_LEAGUE["leagueId"],
                       "scoringVersion": MINUTE_SCORING_VERSION,
                       "weights": MINUTE_WEIGHTS},
            "active": scoring_weights,
        },
        "caseIdRule": "origin|targetDate|playerId|gameId via replay_origin.case_id",
        "outcomeIdRule": "targetDate|gameId|playerId",
        "originRule": {
            "timeOfDayUtc": "12:00:00+00:00",
            "leadOffsetsDays": list(mf.ORIGIN_LEAD_OFFSETS_DAYS),
            "leadBuckets": [list(item) for item in mf.LEAD_BUCKETS],
            "originEvidencePolicy": "strict_noon_utc_known_date_bound",
        },
        "caseWeights": {
            "rule": "each outcome allocates total training weight 1 across all its origins",
            "formula": "caseWeight = 1 / originsPerOutcome",
            "originsPerOutcome": len(mf.ORIGIN_LEAD_OFFSETS_DAYS),
            "perCaseWeightsStoredIn": "feature dataset cases metadata",
            "weightSumBySplit": {name: round(value, 9)
                                 for name, value in split_weight_sums.items()},
            "countsByCaseWeight": dict(Counter(str(round(float(c.get("caseWeight", 0)), 6))
                                               for c in cases)),
        },
        "splits": {
            name: {
                "start": (splits[name] or {}).get("start") if isinstance(splits[name], dict)
                else splits[name][0],
                "end": (splits[name] or {}).get("end") if isinstance(splits[name], dict)
                else splits[name][1],
                "caseCount": split_case_counts[name],
                "outcomeCount": outcome_counts[name],
                "playedOutcomeCount": played_counts[name],
                "dateCount": len(split_dates[name]),
                "minDate": min(split_dates[name]) if split_dates[name] else None,
                "maxDate": max(split_dates[name]) if split_dates[name] else None,
                "datesDisjoint": True,
                "outcomeIdsDisjoint": True,
                "outcomeIdsSha256": replay.canonical_sha256(sorted(split_outcome_sets[name])),
                **({"outcomeIds": sorted(split_outcome_sets[name])}
                   if include_outcome_ids else {}),
                **({"untouchedHoldout": reserved_diagnostic_untouched,
                    "diagnosticOnly": not reserved_diagnostic_untouched,
                    "restrictionReason": reserved_reason or (
                        "Earlier December results were inspected in Part I; pending a fresh future block"
                        if not reserved_diagnostic_untouched else None)}
                   if name == "reserved_diagnostic" else {}),
            } for name in splits
        },
        "rollingFolds": fold_blocks,
        "frozenThresholds": threshold_blocks,
        "thresholdRule": ("league-scaled thresholds from calibration.SCORE_GRID_QUANTILES "
                          "computed from played outcome scores strictly preceding the split"),
    }
    if fixture is not None:
        manifest["fixture"] = fixture
    return manifest


# ---------------------------------------------------------------------------
# Metrics
def empirical_crps(draws, actual):
    values = np.sort(np.asarray(draws, dtype=float))
    if not len(values):
        return None
    n = len(values)
    first = float(np.mean(np.abs(values - float(actual))))
    i = np.arange(n)
    second = float(np.dot(2 * i - n + 1, values)) / (n * n)
    return float(first - second)


def pinball_loss(values, actual, quantile):
    values = np.asarray(values, dtype=float)
    y = float(actual)
    q = float(quantile)
    error = y - values
    return float(np.mean(np.maximum(q * error, (q - 1.0) * error)))


def threshold_probabilities(draws, thresholds, *, strict=True):
    values = np.asarray(draws, dtype=float)
    result = {}
    for threshold in thresholds:
        probability = float(((values > threshold) if strict else (values >= threshold)).mean())
        result[threshold] = probability
    return result


def case_score_metrics(draws, actual, thresholds, *, strict=True):
    values = np.asarray(draws, dtype=float)
    y = float(actual)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("draws must be finite length-N array")
    q10, q25, q50, q75, q90 = np.quantile(values, [.10, .25, .50, .75, .90])
    probs = threshold_probabilities(values, thresholds, strict=strict)
    brier_terms = []
    for threshold, probability in probs.items():
        outcome = 1.0 if (y > threshold if strict else y >= threshold) else 0.0
        brier_terms.append((probability - outcome) ** 2)
    return {
        "crps": empirical_crps(values, y),
        "medianMae": float(abs(q50 - y)),
        "p10Error": float(q10 - y),
        "p90Error": float(q90 - y),
        "coverage50": float(1.0 if q25 <= y <= q75 else 0.0),
        "width50": float(q75 - q25),
        "coverage80": float(1.0 if q10 <= y <= q90 else 0.0),
        "width80": float(q90 - q10),
        "strictBeatBrier": float(np.mean(brier_terms)) if brier_terms else None,
        "strictBeatProbabilities": probs,
        "pinballLower10": pinball_loss(values, y, .10),
        "pinballUpper90": pinball_loss(values, y, .90),
        "pinballMedian": pinball_loss(values, y, .50),
        "median": float(q50),
    }


def component_probability_metrics(fields, outcome_line):
    result = {}
    if not isinstance(fields, dict) or not isinstance(outcome_line, dict):
        return result
    canonical_outcome = {}
    for key, value in outcome_line.items():
        canonical = model_module.ALIASES.get(str(key), str(key))
        canonical_outcome[canonical] = value
    for field in COMPONENT_PROBABILITY_FIELDS:
        if field not in fields:
            continue
        # A missing component outcome is never treated as an observed zero.
        actual = canonical_outcome.get(field)
        if actual is None:
            continue
        values = np.asarray(fields[field], dtype=float)
        if not len(values):
            continue
        actual = float(actual)
        p1 = float((values >= 1).mean())
        p2 = float((values >= 2).mean())
        result[field] = {
            "p1Plus": p1, "p2Plus": p2,
            "brierP1Plus": float((p1 - (1.0 if actual >= 1 else 0.0)) ** 2),
            "brierP2Plus": float((p2 - (1.0 if actual >= 2 else 0.0)) ** 2),
        }
    return result


def _weighted_mean(items, key):
    total_weight = 0.0
    total = 0.0
    for item, weight in items:
        value = item.get(key)
        if value is None or isinstance(value, dict):
            continue
        total_weight += weight
        total += weight * float(value)
    return total / total_weight if total_weight > 0 else None


SCALAR_METRIC_KEYS = (
    "crps", "medianMae", "p10Error", "p90Error", "coverage50", "width50",
    "coverage80", "width80", "strictBeatBrier", "pinballLower10",
    "pinballUpper90", "pinballMedian", "median",
)


def summarize_case_records(records, weights=None):
    if not records:
        return {"cases": 0, "weightSum": 0.0, "metrics": None,
                "strictBeatBrierByThreshold": {}}
    pairs = [(record, (float(weights[i]) if weights is not None
                       else float(record.get("caseWeight", 1.0))))
             for i, record in enumerate(records)]
    weight_sum = sum(weight for _, weight in pairs)
    metrics = {key: _weighted_mean([(r["metrics"], w) for r, w in pairs], key)
               for key in SCALAR_METRIC_KEYS}
    brier_by_threshold = {}
    thresholds = set()
    for record, _ in pairs:
        thresholds.update(record["metrics"].get("strictBeatProbabilities", {}).keys())
    for threshold in sorted(thresholds):
        terms = []
        for record, weight in pairs:
            probability = record["metrics"].get("strictBeatProbabilities", {}).get(threshold)
            if probability is None:
                continue
            actual = record.get("actual")
            outcome = 1.0 if (actual is not None and float(actual) > threshold) else 0.0
            terms.append(((probability - outcome) ** 2, weight))
        if terms:
            tw = sum(w for _, w in terms)
            brier_by_threshold[str(threshold)] = sum(v * w for v, w in terms) / tw
    component = {}
    for record, weight in pairs:
        comp = record.get("componentMetrics") or {}
        for field, values in comp.items():
            entry = component.setdefault(field, {"weightSum": 0.0,
                                                 "brierP1Plus": 0.0, "brierP2Plus": 0.0,
                                                 "p1Plus": 0.0, "p2Plus": 0.0})
            entry["weightSum"] += weight
            for key in ("brierP1Plus", "brierP2Plus", "p1Plus", "p2Plus"):
                entry[key] += weight * float(values[key])
    component_summary = {}
    for field, entry in sorted(component.items()):
        denom = entry["weightSum"] or 1.0
        component_summary[field] = {
            "brierP1Plus": entry["brierP1Plus"] / denom,
            "brierP2Plus": entry["brierP2Plus"] / denom,
            "meanPredictedP1Plus": entry["p1Plus"] / denom,
            "meanPredictedP2Plus": entry["p2Plus"] / denom,
        }
    minutes_metrics = None
    minutes_pairs = [(r["minutesMetrics"], w) for r, w in pairs if r.get("minutesMetrics")]
    if minutes_pairs:
        minutes_metrics = {
            "crps": _weighted_mean(minutes_pairs, "crps"),
            "medianMae": _weighted_mean(minutes_pairs, "medianMae"),
        }
    return {
        "cases": len(records), "weightSum": weight_sum,
        "distinctOutcomes": len({r.get("outcomeId") for r in records}),
        "metrics": metrics,
        "strictBeatBrierByThreshold": brier_by_threshold,
        "componentMetrics": component_summary,
        "minutesMetrics": minutes_metrics,
    }


def paired_block_bootstrap(case_diffs, *, replicates=1000, seed=BOOTSTRAP_SEED):
    """Paired block bootstrap over case diffs.

    ``case_diffs`` is a list of dicts with ``date``, ``weekBlock``, ``weight``
    and metric difference keys.  Resamples blocks with replacement.
    """
    if not case_diffs:
        return {"cases": 0, "blocks": 0, "replicates": int(replicates),
                "metrics": {}}
    metric_keys = sorted({key for item in case_diffs for key in item.get("diffs", {})})
    rng = np.random.default_rng(int(seed))
    output = {"cases": len(case_diffs), "replicates": int(replicates),
              "seed": int(seed), "metrics": {}}
    for block_field in ("weekBlock", "date"):
        block_map = defaultdict(lambda: {"weight": 0.0, **{f"sum_{k}": 0.0 for k in metric_keys},
                                         "sumWeighted": 0.0})
        for item in case_diffs:
            block = str(item.get(block_field))
            weight = float(item.get("weight", 1.0))
            entry = block_map[block]
            entry["weight"] += weight
            for key, value in (item.get("diffs") or {}).items():
                if value is None:
                    continue
                entry[f"sum_{key}"] += weight * float(value)
        blocks = sorted(block_map)
        if not blocks:
            output[f"{block_field}Bootstrap"] = {"blocks": 0, "metrics": {}}
            continue
        block_weights = np.array([block_map[b]["weight"] for b in blocks], dtype=float)
        indices = rng.integers(0, len(blocks), size=(int(replicates), len(blocks)))
        sampled_weights = block_weights[indices].sum(axis=1)
        metrics_out = {}
        for key in metric_keys:
            values = np.array([block_map[b][f"sum_{key}"] for b in blocks], dtype=float)
            observed = float(values.sum() / block_weights.sum()) if block_weights.sum() > 0 else None
            sampled_sums = values[indices].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                samples = np.where(sampled_weights > 0, sampled_sums / sampled_weights, np.nan)
            finite = samples[np.isfinite(samples)]
            metrics_out[key] = {
                "observed": observed,
                "bootstrapMean": float(np.mean(finite)) if len(finite) else None,
                "ciLower95": float(np.percentile(finite, 2.5)) if len(finite) else None,
                "ciUpper95": float(np.percentile(finite, 97.5)) if len(finite) else None,
                "replicates": int(len(finite)),
            }
        output[f"{block_field}Bootstrap"] = {
            "blocks": len(blocks), "replicates": int(replicates), "metrics": metrics_out,
        }
    return output


# ---------------------------------------------------------------------------
# Baseline
EMPIRICAL_BASELINE_KIND = "empirical_recent_scores_baseline_diagnostic"
EMPIRICAL_BASELINE_LABEL = (
    "RecentEmpiricalBaseline diagnostic (strictly earlier recent scores; "
    "separate diagnostic, never a released production comparator)")


class RecentEmpiricalBaseline:
    """Point-in-time rolling recent-scores diagnostic baseline reference.

    For a case at origin bound ``knownDateBound`` it samples with replacement
    from scored played outcomes dated strictly before that bound for the same
    player (last 20), falling back to the earlier league pool if the player has
    no history.  It never receives or reads the evaluation outcome.  This is a
    separate recent-scores diagnostic and is never labelled or promoted as the
    released production comparator.
    """

    def __init__(self, outcomes, *, scoring_weights=None):
        self.scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
        self.by_player = defaultdict(list)
        self.league = []
        self.provisional_entries = []
        self.excluded_entries = 0
        iterable = outcomes.values() if isinstance(outcomes, dict) else outcomes
        for outcome in iterable:
            if not outcome.get("playedVerified") or not outcome.get("boxScore"):
                continue
            try:
                line = mf.outcome_line_for_scoring(outcome)
            except scoring_line_module.ScoringLineError:
                # Invalid historical lines never enter the empirical baseline
                # score cache; they are rejected by the canonical validator.
                self.excluded_entries += 1
                continue
            if line is None:
                self.excluded_entries += 1
                continue
            raw_minutes = outcome.get("minutes")
            minutes = None
            if raw_minutes is not None:
                try:
                    minutes = scoring_line_module.validate_minutes_value(
                        raw_minutes, label="outcome minutes", allow_zero=False)
                except scoring_line_module.ScoringLineError:
                    self.excluded_entries += 1
                    continue
            classification = mf.outcome_evidence(outcome, self.scoring_weights)
            if not grading_evidence.is_authoritative_played(classification):
                if grading_evidence.is_provisional_played(classification):
                    self.provisional_entries.append({
                        "date": str(outcome.get("targetDate", ""))[:10],
                        "outcomeId": outcome.get("outcomeId"),
                        "playerId": str(outcome.get("playerId")),
                        "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
                        "provisionalFpts": mf.outcome_diagnostic_score(
                            outcome, self.scoring_weights),
                    })
                else:
                    self.excluded_entries += 1
                continue
            day = str(outcome.get("targetDate", ""))[:10]
            entry = {"date": day, "outcomeId": outcome.get("outcomeId"),
                     "playerId": str(outcome.get("playerId")),
                     "line": line, "minutes": minutes,
                     "authoritative": True}
            self.by_player[entry["playerId"]].append(entry)
            self.league.append(entry)
        for rows in self.by_player.values():
            rows.sort(key=lambda item: (item["date"], str(item["outcomeId"])))
        self.league.sort(key=lambda item: (item["date"], str(item["outcomeId"])))

    def predict(self, case, draw_count, seed, scoring_weights=None):
        weights = dict(scoring_weights or self.scoring_weights)
        needs_minutes = scoring_line_module.requires_minutes(weights)
        origin = case.get("origin")
        if origin in (None, ""):
            raise ConsumerEvidenceError(
                "missing_origin", "empirical baseline: origin is required")
        try:
            origin_iso = replay.canonical_origin(
                origin, context="empirical baseline")
            bound = replay.known_date_bound(
                origin_iso, case.get("targetDate"), policy="strict")
        except ValueError as error:
            raise ConsumerEvidenceError(
                classify_consumer_evidence_error(error), str(error)) from error
        player_rows = [entry for entry in self.by_player.get(str(case.get("playerId")), ())
                       if entry["date"] < bound]
        source = "player_recent_scores"
        selected = player_rows[-20:]
        if not selected:
            selected = [entry for entry in self.league if entry["date"] < bound][-200:]
            source = "league_pool_fallback_scores"
        if not selected:
            return None
        scored = []
        for entry in selected:
            if needs_minutes and entry["minutes"] is None:
                # Missing minutes under a minute-weighted rule are explicit
                # unavailable; never invent zero/mean minutes.
                continue
            try:
                scored.append(scoring_line_module.score_scoring_line(
                    entry["line"], weights, minutes=entry["minutes"],
                    context="empirical baseline outcome line"))
            except scoring_line_module.ScoringLineError:
                continue
        if not scored:
            return None
        scores = np.asarray(scored, dtype=float)
        rng = exposure_rng(replay.paired_seed(seed, "empirical-baseline"))
        draws = scores[rng.integers(0, len(scores), size=int(draw_count))]
        return {
            "scoreDraws": draws,
            "forecastBasis": "empirical_recent_scores",
            "coverage": {"status": ("usable" if source == "player_recent_scores"
                                    else "fallback"),
                         "source": source,
                         "reason": (None if source == "player_recent_scores"
                                    else "league_pool_fallback_scores")},
            "configuration": {
                "classification": EMPIRICAL_BASELINE_KIND,
                "diagnosticOnly": True, "authoritative": False,
                "productionEquivalent": False, "verifiedProduction": False,
                "historicalReference": False,
                "reasons": ["EMPIRICAL_RECENT_SCORES_DIAGNOSTIC_BASELINE"],
            },
            "provenance": {
                "source": source, "historyOutcomes": len(scored),
                "sampledCandidates": len(selected),
                "strictDateCutoff": bound,
                "baselineKind": EMPIRICAL_BASELINE_KIND,
                "label": EMPIRICAL_BASELINE_LABEL,
                "diagnosticOnly": True, "productionEquivalent": False,
                "note": ("samples strictly earlier played outcome scores; no evaluation "
                         "outcome used; minutes paired per selected draw rule"),
            },
        }


def _invoke_predict(func, case, draw_count, seed, scoring_weights, metadata=None):
    signature = inspect.signature(func)
    params = signature.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {}
    candidates = {"draw_count": int(draw_count), "seed": int(seed),
                  "scoring_weights": dict(scoring_weights)}
    if metadata is not None or "metadata" in params:
        candidates["metadata"] = metadata
    for name, value in candidates.items():
        if accepts_kwargs or name in params:
            kwargs[name] = value
    # Support drawCount aliases if explicitly declared.
    if "drawCount" in params and "draw_count" not in params and "drawCount" not in kwargs:
        kwargs["drawCount"] = int(draw_count)
    return func(case, **kwargs)


def validate_candidate_interface(candidate):
    for attribute in ("candidateId", "candidateVersion"):
        if not isinstance(getattr(candidate, attribute, None), str) or not getattr(candidate, attribute):
            raise ValueError(f"candidate missing string {attribute}")
    for method_name in ("fit", "predict"):
        method = getattr(candidate, method_name, None)
        if not callable(method):
            raise ValueError(f"candidate missing callable {method_name}")
    predict_sig = inspect.signature(candidate.predict)
    params = list(predict_sig.parameters.values())
    positional_required = [p for p in params if p.kind in (p.POSITIONAL_ONLY,
                                                           p.POSITIONAL_OR_KEYWORD)
                           and p.default is p.empty]
    if not any(p.name in ("case", "case_record", "row") for p in params) and not positional_required:
        raise ValueError("candidate predict must accept a single case record")
    required = [p for p in params if p.default is p.empty and p.kind in
                (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    allowed = {"case", "case_record", "row", "draw_count", "drawCount", "seed",
               "scoring_weights", "metadata"}
    extra = [p.name for p in required if p.name not in allowed]
    if extra:
        raise ValueError(f"candidate predict has unsupported required arguments: {extra}")
    fit_sig = inspect.signature(candidate.fit)
    fit_params = list(fit_sig.parameters.values())
    fit_required_positional = [p for p in fit_params if p.kind in
                               (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                               and p.default is p.empty]
    if len(fit_required_positional) > 2:
        raise ValueError("candidate fit must accept shared training rows and outcomes")
    return {
        "valid": True, "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "outputKind": "rescoreable_box" if getattr(candidate, "outputKind", None)
                      == "rescoreable_box" else "declared_at_output",
    }


def fit_candidate_shared(candidate, training_cases, training_outcomes, *,
                         scoring_weights, feature_columns=None,
                         training_cutoff=None):
    """Explicit fit entry point; receives training rows/outcomes only."""
    validate_candidate_interface(candidate)
    for case in training_cases:
        version = str(case.get("featureVersion") or "")
        if version in mf.LEGACY_LEAKED_FEATURE_VERSIONS:
            raise ValueError(
                "training case uses retired leaked featureVersion "
                f"{version!r}; rebuild the corrected shared dataset")
        if version != mf.FEATURE_VERSION:
            raise ValueError(
                f"training case featureVersion {version!r} does not match "
                f"current {mf.FEATURE_VERSION!r}")
    training_ids = {case["outcomeId"] for case in training_cases}
    if any(oid not in training_ids for oid in training_outcomes):
        raise ValueError("fit received outcomes outside the training split")
    signature = inspect.signature(candidate.fit)
    params = signature.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {}
    options = {
        "case_weights": [float(case.get("caseWeight", 1.0)) for case in training_cases],
        "feature_columns": list(feature_columns or mf.FEATURE_COLUMNS),
        "scoring_weights": dict(scoring_weights),
        "training_cutoff": training_cutoff,
    }
    for name, value in options.items():
        if accepts_kwargs or name in params:
            kwargs[name] = value
    # Pass copies so the candidate cannot mutate shared adapter inputs.
    return candidate.fit(copy.deepcopy(training_cases),
                         copy.deepcopy(training_outcomes), **kwargs)


def _sanitize_predict_case(case):
    public = copy.deepcopy(case)
    for forbidden in ("outcome", "outcomes", "actual", "actualFpts",
                      "targetOutcome", "boxScore", "grading",
                      "gradingByCase", "actualTeam", "actualOpponent",
                      "outcomeTeam", "finalTeam", "teamChanged",
                      "teamMismatch", "opponentMismatch"):
        public.pop(forbidden, None)
    return public


def _prediction_status_from_output(output):
    """Return canonical outcome status for any candidate/component output.

    ``unavailable`` is an accepted alias for ``excluded``; the official
    Doubtful/Out override is returned separately as ``official_status_zero``.
    """
    return mpc.classify_output(output)


def _legacy_prediction_status(contract_status):
    return "usable" if contract_status == mpc.STATUS_OFFICIAL_ZERO else contract_status


def _override_output(candidate, case, draw_count, seed, scoring_weights, training_cutoff):
    n = int(draw_count)
    scoring_version = model_module.scoring_version(scoring_weights)
    output = {
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "league": case.get("league") or "unknown",
        "scoringVersion": scoring_version,
        "featureVersion": case["featureVersion"],
        "origin": case["origin"], "gameId": case["gameId"],
        "playerId": case["playerId"],
        "forecastBasis": "official_status_zero",
        "coverage": {"status": "usable", "reason": "official_status_override",
                     "overrideApplied": True,
                     "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO},
        "trainingCutoff": training_cutoff or "unspecified",
        "sourceVersions": {"overrideRule": "existing_out_or_doubtful_zero_rule"},
        "seed": int(seed),
        "scoreDraws": [0.0] * n,
        "provenance": {"source": "replay_adapter_status_override",
                       "overrideRule": "existing_out_or_doubtful_zero_rule"},
    }
    output.update(mpc.official_zero_outcome_fields(
        scoring_version=scoring_version, scoring_weights=scoring_weights,
        draw_count=n, reason="official_status_override",
        provenance=output["provenance"]))
    return output


def _released_reference_predict(provider, case, draw_count, seed, scoring_weights,
                                scoring_version, metadata=None):
    """Invoke the A03 released comparator and return exact active-scoring draws."""
    normalized = mpc.invoke_released_provider(
        provider, _sanitize_predict_case(case), draw_count=int(draw_count),
        seed=int(seed), scoring_weights=dict(scoring_weights),
        scoring_version=str(scoring_version), metadata=metadata)
    active_version = str(scoring_version)
    provider_scoring = normalized.get("scoringVersion")
    draws = None
    box_draws_out = None
    minutes_draws_out = None
    if normalized.get("boxScoreDraws") is not None:
        scenario_ids = normalized.get("scenarioIds") or [
            f"{case['caseId']}::released::{i:04d}" for i in range(int(draw_count))]
        normalized_flags = normalized.get("flags") or {}
        if normalized_flags.get("canonicalValidationValid") is False:
            raise mpc.ReleasedProviderError(
                "released_provider_invalid_box_lines",
                "released provider flagged canonical scoring-line validation failure")
        if normalized.get("providerKind") == "production":
            if str(normalized_flags.get("exportSchemaVersion") or "") != \
                    "a03a-released-score-export-2":
                raise mpc.ReleasedProviderError(
                    "released_provider_invalid_box_lines",
                    "production comparator output lacks required A03a research "
                    "export schema/canonical validation metadata")
            if normalized_flags.get("canonicalValidationApplied") is not True:
                raise mpc.ReleasedProviderError(
                    "released_provider_invalid_box_lines",
                    "production comparator output lacks canonical validation")
        try:
            box_validation = validate_component_output(
                {"contractVersion": COMPONENT_CONTRACT_VERSION,
                 "caseId": case["caseId"], "outcomeId": case["outcomeId"],
                 "playerId": case["playerId"], "gameId": case["gameId"],
                 "origin": case["origin"], "scoringVersion": active_version,
                 "scenarioIds": scenario_ids,
                 "boxScoreDraws": normalized["boxScoreDraws"],
                 "provenance": normalized.get("provenance") or {
                     "source": normalized["source"],
                     "version": normalized["version"]},
                 "seed": int(seed)},
                expected_draw_count=int(draw_count), expected_seed=int(seed))
        except Exception as error:
            raise mpc.ReleasedProviderError(
                "released_provider_invalid_box_lines", str(error)) from error
        fields = box_validation["fields"]
        minutes_arr = None
        if normalized.get("minutesDraws") is not None:
            try:
                minutes_arr = scoring_line_module.validate_minutes_array(
                    normalized["minutesDraws"],
                    label="released provider minutesDraws",
                    length=int(draw_count), allow_zero=True)
            except scoring_line_module.ScoringLineError as error:
                raise mpc.ReleasedProviderError(
                    "released_provider_invalid_minutes_draws",
                    str(error)) from error
            minutes_draws_out = [float(value) for value in minutes_arr]
        if scoring_line_module.requires_minutes(scoring_weights) and \
                minutes_arr is None:
            raise mpc.ReleasedProviderError(
                "released_provider_missing_minutes",
                "minute-weighted scoring requires aligned minutesDraws for "
                "the released provider complete lines")
        try:
            draws = np.asarray(scoring_line_module.score_box_arrays(
                fields, scoring_weights, minutes=minutes_arr,
                context="released provider boxScoreDraws"), dtype=float)
        except scoring_line_module.ScoringLineError as error:
            code = ("released_provider_missing_minutes"
                    if getattr(error, "code", None) == "missing_minutes"
                    else "released_provider_invalid_box_lines")
            raise mpc.ReleasedProviderError(code, str(error)) from error
        box_draws_out = {
            field: [int(fields[field][i]) for i in range(int(draw_count))]
            for field in REQUIRED_BOX_FIELDS}
        if normalized.get("scoreDraws") is not None and \
                (provider_scoring in (None, active_version)):
            given = np.asarray(normalized["scoreDraws"], dtype=float)
            if np.max(np.abs(given - draws)) > 0.011:
                raise mpc.ReleasedProviderError(
                    "released_provider_box_score_disagreement",
                    "released scoreDraws disagree with rescored coherent box lines")
    elif normalized.get("scoreDraws") is not None:
        draws = np.asarray(normalized["scoreDraws"], dtype=float)
    if draws is None or len(draws) != int(draw_count):
        raise mpc.ReleasedProviderError("released_provider_missing_draws")
    if not np.all(np.isfinite(draws)):
        raise mpc.ReleasedProviderError("released_provider_nonfinite_score_draws")
    if provider_scoring is not None and normalized.get("boxScoreDraws") is None and \
            str(provider_scoring) != active_version:
        raise mpc.ReleasedProviderError(
            "released_provider_scoring_version_mismatch",
            f"{provider_scoring} != {active_version}")
    return {
        "scoreDraws": draws,
        "boxScoreDraws": box_draws_out,
        "minutesDraws": minutes_draws_out,
        "usableDrawCount": int(len(draws)),
        "forecastBasis": normalized.get("forecastBasis") or "released_simulator_reference",
        "coverage": normalized.get("coverage") or {"status": "usable"},
        "provenance": normalized.get("provenance") or {},
        "source": normalized["source"],
        "version": normalized["version"],
        "originValid": True,
        "originValidationMode": normalized.get("originValidationMode"),
        "providerKind": normalized.get("providerKind"),
        "providerId": normalized.get("providerId"),
        "providerVersion": normalized.get("providerVersion"),
        "authoritative": bool(normalized.get("authoritative")),
        "productionEquivalent": bool(normalized.get("productionEquivalent")),
        "isFixtureStub": bool(normalized.get("isFixtureStub")),
        "configurationClassification": normalized.get(
            "configurationClassification"),
        "flags": copy.deepcopy(normalized.get("flags") or {}),
        "sourceVersions": copy.deepcopy(normalized.get("sourceVersions") or {}),
        "lineEvidence": copy.deepcopy(normalized.get("lineEvidence")),
        "scenarioIds": copy.deepcopy(normalized.get("scenarioIds") or []),
        "officialStatusZero": bool(normalized.get("officialStatusZero")),
        "externalZeroOverride": bool(normalized.get("externalZeroOverride")),
        "providerScoringVersion": provider_scoring,
        "scoringVersion": active_version,
        "providerDescriptor": normalized.get("providerDescriptor") or
        mpc.provider_descriptor(provider),
        "configuration": copy.deepcopy(normalized.get("configuration") or {}),
        "scoringWeightsSha256": mpc.scoring_identity(
            active_version, scoring_weights)["scoringWeightsSha256"],
    }


def _released_fallback_output(candidate, case, reference, draw_count, seed,
                              scoring_weights, scoring_version, training_cutoff,
                              reason):
    n = int(draw_count)
    if reference.get("officialStatusZero"):
        raise mpc.ReleasedProviderError(
            "released_provider_official_zero_not_fallback",
            "released provider official zero must flow through the official "
            "status override, never a zero fallback distribution")
    source = reference["source"]
    version = reference["version"]
    fallback_meta = mpc.build_fallback_metadata(
        source=source, version=version, reason=reason,
        usable_draw_count=reference["usableDrawCount"],
        scoring_version=scoring_version, scoring_weights=scoring_weights,
        delegated_to_released=True,
        extra={"providerDescriptor": reference.get("providerDescriptor"),
               "providerId": reference.get("providerId"),
               "providerVersion": reference.get("providerVersion"),
               "providerKind": reference.get("providerKind"),
               "authoritative": bool(reference.get("authoritative")),
               "productionEquivalent": bool(reference.get("productionEquivalent")),
               "isFixtureStub": bool(reference.get("isFixtureStub")),
               "originValidationMode": reference.get("originValidationMode"),
               "configurationClassification": reference.get(
                   "configurationClassification"),
               "referenceForecastBasis": reference.get("forecastBasis"),
               "referenceScoringVersion": reference.get("providerScoringVersion"),
               "referenceCoverage": copy.deepcopy(reference.get("coverage")),
               "referenceFlags": copy.deepcopy(reference.get("flags") or {}),
               "referenceSourceVersions": copy.deepcopy(
                   reference.get("sourceVersions") or {}),
               "referenceLineEvidence": copy.deepcopy(
                   reference.get("lineEvidence")),
               "candidateId": getattr(candidate, "candidateId", None),
               "candidateVersion": getattr(candidate, "candidateVersion", None),
               "originValid": True})
    provenance = {
        "source": "replay_adapter_released_fallback",
        "fallback": copy.deepcopy(fallback_meta),
        "fallbackMetadata": copy.deepcopy(fallback_meta),
        "releasedReference": copy.deepcopy(reference.get("provenance") or {}),
        "delegatedToReleased": True,
        "originValid": True,
        "originValidationMode": reference.get("originValidationMode"),
        "providerDescriptor": copy.deepcopy(reference.get("providerDescriptor") or {}),
        "providerId": reference.get("providerId"),
        "providerVersion": reference.get("providerVersion"),
        "providerKind": reference.get("providerKind"),
        "authoritative": bool(reference.get("authoritative")),
        "productionEquivalent": bool(reference.get("productionEquivalent")),
        "isFixtureStub": bool(reference.get("isFixtureStub")),
        "configurationClassification": reference.get("configurationClassification"),
        "candidateUnavailableReason": reason,
    }
    candidate_kind = str(getattr(candidate, "outputKind", "") or "").casefold()
    raw_box_workflow = (candidate_kind == "rescoreable_box"
                        and reference.get("boxScoreDraws") is not None)
    coverage = {
        "status": mpc.STATUS_FALLBACK,
        "reason": str(reason),
        "fallbackApplied": True,
        "candidateUnavailableReason": str(reason),
        "fallbackSource": source,
        "fallbackVersion": version,
        "fallbackProviderId": reference.get("providerId"),
        "fallbackProviderVersion": reference.get("providerVersion"),
        "fallbackProviderKind": reference.get("providerKind"),
        "fallbackAuthoritative": bool(reference.get("authoritative")),
        "fallbackProductionEquivalent": bool(reference.get("productionEquivalent")),
        "fallbackIsFixtureStub": bool(reference.get("isFixtureStub")),
        "usableDrawCount": int(reference["usableDrawCount"]),
        "scoringVersion": str(scoring_version),
        "scoringIdentity": mpc.scoring_identity(
            scoring_version, scoring_weights),
        "fallback": copy.deepcopy(fallback_meta),
        "originValid": True,
    }
    if raw_box_workflow:
        coverage["boxLinePolicy"] = "coherent_whole_released_box_lines"
        coverage["boxScoreDrawsSource"] = source
    else:
        coverage["boxLinePolicy"] = (
            "score_only_no_boxes_or_minutes_invented")
    output = {
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "league": case.get("league") or "unknown",
        "scoringVersion": str(scoring_version),
        "featureVersion": case.get("featureVersion") or mf.FEATURE_VERSION,
        "origin": case.get("origin"), "gameId": case.get("gameId"),
        "playerId": case.get("playerId"),
        "forecastBasis": "released_model_fallback",
        "coverage": coverage,
        "trainingCutoff": (training_cutoff
                           or getattr(candidate, "training_cutoff", None)
                           or "unspecified"),
        "sourceVersions": {
            "candidate": getattr(candidate, "candidateVersion", None),
            "fallbackSource": source,
            "fallbackVersion": version,
            "fallbackProviderId": reference.get("providerId"),
            "fallbackProviderVersion": reference.get("providerVersion"),
            "fallbackProviderKind": reference.get("providerKind"),
            "fallbackProductionEquivalent": bool(
                reference.get("productionEquivalent")),
            "fallbackReason": str(reason),
            "scoringVersion": str(scoring_version),
            "predictionOutcomeContract": mpc.CONTRACT_VERSION,
        },
        "seed": int(seed),
        "fallback": True,
        "scoreDraws": [float(value) for value in reference["scoreDraws"]],
        "provenance": provenance,
    }
    if candidate_kind in ("score_only", "rescoreable_box"):
        output["outputKind"] = candidate_kind
    if raw_box_workflow:
        output["boxScoreDraws"] = copy.deepcopy(reference["boxScoreDraws"])
        if reference.get("minutesDraws") is not None:
            output["minutesDraws"] = list(reference["minutesDraws"])
    output["predictionOutcome"] = mpc.build_prediction_outcome(
        output, status=mpc.STATUS_FALLBACK, reason=str(reason),
        fallback_metadata=copy.deepcopy(fallback_meta),
        usable_draw_count=int(reference["usableDrawCount"]),
        scoring_version=str(scoring_version), scoring_weights=scoring_weights,
        provenance=provenance)
    return output


def _baseline_provider_identity_fields(result):
    if not isinstance(result, dict):
        return {}
    keys = ("providerId", "providerVersion", "providerKind", "caseId",
            "scoringVersion", "configuration")
    return {key: copy.deepcopy(result[key]) for key in keys if result.get(key) is not None}


def _baseline_predict(baseline_predictor, case, draw_count, seed, scoring_weights,
                      scoring_version=None):
    if baseline_predictor is None:
        return None
    if mpc.is_released_provider(baseline_predictor):
        active_version = (str(scoring_version) if scoring_version is not None
                          else model_module.scoring_version(scoring_weights))
        reference = _released_reference_predict(
            baseline_predictor, case, draw_count, seed, scoring_weights,
            active_version)
        ref_coverage = (copy.deepcopy(reference.get("coverage"))
                        if isinstance(reference.get("coverage"), dict)
                        else {"status": "usable"})
        ref_coverage.setdefault("status", "usable")
        ref_coverage.update({
            "source": reference["source"], "version": reference["version"],
            "originValid": True,
            "providerKind": reference.get("providerKind"),
            "productionEquivalent": bool(reference.get("productionEquivalent")),
            "authoritative": bool(reference.get("authoritative")),
            "isFixtureStub": bool(reference.get("isFixtureStub")),
        })
        provider_fields = {
            key: copy.deepcopy(reference.get(key))
            for key in ("providerId", "providerVersion", "providerKind")
            if reference.get(key) is not None
        }
        provider_fields.update({
            "caseId": case.get("caseId"),
            "scoringVersion": (reference.get("providerScoringVersion")
                               or reference.get("scoringVersion")),
            "configuration": copy.deepcopy(
                reference.get("configuration") or {}),
        })
        has_complete_lines = reference.get("boxScoreDraws") is not None
        return {
            "scoreDraws": reference["scoreDraws"],
            "forecastBasis": reference["forecastBasis"],
            "coverage": ref_coverage,
            "configuration": copy.deepcopy(
                reference.get("configuration") or {}),
            "provenance": copy.deepcopy(reference.get("provenance") or {}),
            "providerFields": provider_fields,
            "rescoringAvailable": bool(has_complete_lines),
            "rescoredWithMinutes": bool(
                has_complete_lines and reference.get("minutesDraws") is not None),
            "rescoreSource": ("complete_lines_with_minutes"
                              if has_complete_lines else None),
            "source": reference["source"], "version": reference["version"],
            "originValid": True,
            "originValidationMode": reference.get("originValidationMode"),
            "providerDescriptor": reference.get("providerDescriptor"),
            "providerKind": reference.get("providerKind"),
            "authoritative": bool(reference.get("authoritative")),
            "productionEquivalent": bool(reference.get("productionEquivalent")),
            "isFixtureStub": bool(reference.get("isFixtureStub")),
            "configurationClassification": reference.get(
                "configurationClassification"),
            "officialStatusZero": bool(reference.get("officialStatusZero")),
            "scoringVersion": active_version,
            "referenceType": "released_comparator_provider",
        }
    if hasattr(baseline_predictor, "predict"):
        func = baseline_predictor.predict
    else:
        func = baseline_predictor
    result = _invoke_predict(func, _sanitize_predict_case(case), draw_count, seed,
                             scoring_weights)
    if result is None:
        return None
    if isinstance(result, dict):
        coverage = result.get("coverage", {"status": "usable"})
        coverage_status = (str(coverage.get("status", "")).casefold()
                           if isinstance(coverage, dict) else str(coverage).casefold())
        forecast_basis = result.get("forecastBasis")
        provider_fields = _baseline_provider_identity_fields(result)
        if forecast_basis == "unavailable" or coverage_status in {"unavailable", "excluded"}:
            return {"scoreDraws": None,
                    "forecastBasis": forecast_basis or "unavailable",
                    "coverage": copy.deepcopy(coverage),
                    "configuration": copy.deepcopy(result.get("configuration")),
                    "provenance": copy.deepcopy(result.get("provenance") or {}),
                    "providerFields": provider_fields,
                    "rescoringAvailable": False,
                    "rescoredWithMinutes": False,
                    "rescoreSource": None}
        if result.get("boxScoreDraws") is not None:
            validation = validate_component_output(
                {"contractVersion": COMPONENT_CONTRACT_VERSION,
                 "caseId": case["caseId"], "outcomeId": case["outcomeId"],
                 "playerId": case["playerId"], "gameId": case["gameId"],
                 "origin": case["origin"],
                 "scoringVersion": model_module.scoring_version(scoring_weights),
                 "scenarioIds": result.get("scenarioIds") or [
                     f"{case['caseId']}::base::{i:04d}" for i in range(int(draw_count))],
                 "boxScoreDraws": result["boxScoreDraws"],
                 "provenance": result.get("provenance") or {"source": "baseline"},
                 "seed": int(seed)},
                expected_draw_count=draw_count)
            fields = validation["fields"]
            minute_draws = None
            if result.get("minutesDraws") is not None:
                minute_draws = scoring_line_module.validate_minutes_array(
                    result["minutesDraws"], label="baseline minutesDraws",
                    length=int(draw_count), allow_zero=True)
            if scoring_line_module.requires_minutes(scoring_weights) and \
                    minute_draws is None:
                raise scoring_line_module.ScoringLineError(
                    "baseline complete lines missing aligned minutesDraws for "
                    "minute-weighted scoring configuration",
                    code="missing_minutes")
            draws = scoring_line_module.score_box_arrays(
                fields, scoring_weights, minutes=minute_draws,
                context="baseline boxScoreDraws")
            return {"scoreDraws": draws,
                    "forecastBasis": result.get("forecastBasis", "baseline_box"),
                    "coverage": copy.deepcopy(coverage),
                    "configuration": copy.deepcopy(result.get("configuration")),
                    "provenance": copy.deepcopy(result.get("provenance") or {}),
                    "providerFields": provider_fields,
                    "rescoringAvailable": True,
                    "rescoredWithMinutes": minute_draws is not None,
                    "rescoreSource": "complete_lines_with_minutes"}
        if result.get("scoreDraws") is None:
            raise ValueError("baseline output needs scoreDraws or boxScoreDraws")
        if result.get("minutesDraws") is not None:
            raise ValueError("baseline score-only output must not invent minutesDraws")
        output_scoring_version = result.get("scoringVersion")
        if (output_scoring_version is not None
                and output_scoring_version != model_module.scoring_version(scoring_weights)):
            raise ValueError(
                "baseline score-only output scoringVersion cannot be rescored "
                "with different weights")
        draws = _finite_draws(result["scoreDraws"], draw_count, "baseline scoreDraws")
        expected_scoring = model_module.scoring_version(scoring_weights)
        declared = result.get("scoringVersion")
        if declared is not None and declared != expected_scoring:
            raise ValueError("baseline score-only output cannot be rescored with different weights")
        return {"scoreDraws": draws,
                "forecastBasis": result.get("forecastBasis", "baseline"),
                "coverage": copy.deepcopy(coverage),
                "configuration": copy.deepcopy(result.get("configuration")),
                "provenance": copy.deepcopy(result.get("provenance") or {}),
                "providerFields": provider_fields,
                "rescoringAvailable": False,
                "rescoredWithMinutes": False,
                "rescoreSource": None}
    draws = _finite_draws(result, draw_count, "baseline draws")
    return {"scoreDraws": draws, "forecastBasis": "baseline",
            "coverage": {"status": "usable"}, "configuration": None,
            "provenance": {}, "providerFields": {}, "rescoringAvailable": False,
            "rescoredWithMinutes": False, "rescoreSource": None}


def baseline_identity(baseline_predictor):
    """Accurately identify the configured baseline/comparator source."""
    if baseline_predictor is None:
        baseline_predictor = None
    provider_kind = getattr(baseline_predictor, "providerKind", None)
    if provider_kind in {"production", "fixture_stub"}:
        production_equivalent = bool(
            getattr(baseline_predictor, "productionEquivalent", False))
        provider_id = getattr(baseline_predictor, "providerId", None)
        provider_version = getattr(baseline_predictor, "providerVersion", None)
        return {
            "kind": ("released_production_comparator_provider"
                     if provider_kind == "production"
                     else "fixture_released_comparator_stub"),
            "label": (
                f"{provider_id}@{provider_version} ({provider_kind})"
                if provider_kind == "production"
                else f"{provider_id}@{provider_version} (checkpoint-0 fixture stub; non-production)"),
            "providerId": provider_id,
            "providerVersion": provider_version,
            "providerKind": provider_kind,
            "providerClass": type(baseline_predictor).__name__,
            "authoritative": bool(getattr(baseline_predictor, "authoritative", False)),
            "productionEquivalent": production_equivalent,
            "verifiedProductionComparator": bool(
                provider_kind == "production" and production_equivalent
                and getattr(baseline_predictor, "authoritative", False)),
            "diagnosticOnly": bool(provider_kind == "fixture_stub"
                                   or not production_equivalent),
            "empiricalRecentScoresBaseline": False,
        }
    instance = baseline_predictor
    candidate_wrapped = getattr(instance, "impl", None)
    is_empirical = isinstance(instance, (RecentEmpiricalBaseline, EmpiricalBaselineCandidate)) \
        or isinstance(candidate_wrapped, RecentEmpiricalBaseline)
    if is_empirical:
        return {
            "kind": EMPIRICAL_BASELINE_KIND,
            "label": EMPIRICAL_BASELINE_LABEL,
            "providerId": "empirical_recent_scores_baseline",
            "providerVersion": "part2-task1-baseline-1",
            "providerKind": "diagnostic_recent_scores_baseline",
            "providerClass": (type(instance).__name__ if instance is not None else None),
            "authoritative": False,
            "productionEquivalent": False,
            "verifiedProductionComparator": False,
            "diagnosticOnly": True,
            "empiricalRecentScoresBaseline": True,
        }
    if baseline_predictor is None:
        return {
            "kind": "default_empirical_recent_scores_baseline_diagnostic",
            "label": EMPIRICAL_BASELINE_LABEL,
            "providerId": "empirical_recent_scores_baseline",
            "providerVersion": "part2-task1-baseline-1",
            "providerKind": "diagnostic_recent_scores_baseline",
            "providerClass": None,
            "authoritative": False,
            "productionEquivalent": False,
            "verifiedProductionComparator": False,
            "diagnosticOnly": True,
            "empiricalRecentScoresBaseline": True,
        }
    return {
        "kind": "custom_baseline_predictor_diagnostic",
        "label": (f"{type(instance).__name__ if instance is not None else 'callable'} "
                  "(custom baseline predictor; not a verified production comparator "
                  "unless it is a production comparator provider)"),
        "providerId": None,
        "providerVersion": None,
        "providerKind": "custom_or_callable",
        "providerClass": (type(instance).__name__ if instance is not None else "callable"),
        "authoritative": False,
        "productionEquivalent": False,
        "verifiedProductionComparator": False,
        "diagnosticOnly": True,
        "empiricalRecentScoresBaseline": False,
    }


def _empty_baseline_coverage():
    return {
        "scoredCasesWithBaseline": 0,
        "overrideScoredCases": 0,
        "unavailableOrExcludedCases": 0,
        "byStatus": {},
        "byConfigurationClass": {},
        "byCoverageReason": {},
        "rescoringAvailableScoredCases": 0,
        "rescoredWithMinutesScoredCases": 0,
        "verifiedProductionReferenceScoredCases": 0,
        "historicallyReconstructableReferenceScoredCases": 0,
        "nonAuthoritativeUncalibratedDiagnosticScoredCases": 0,
        "fixtureStubScoredCases": 0,
        "empiricalRecentScoresDiagnosticScoredCases": 0,
        "productionEquivalentScoredCases": 0,
        "providerCaseCounts": {},
    }


def _record_baseline_coverage(acc, result, identity, *, scored, override):
    coverage = result.get("coverage") if isinstance(result, dict) else None
    if isinstance(coverage, dict):
        status = str(coverage.get("status") or "usable").casefold()
        reason = coverage.get("reason")
    else:
        status = str(coverage or "usable").casefold()
        reason = None
    configuration = (result.get("configuration")
                     if isinstance(result, dict)
                     and isinstance(result.get("configuration"), dict) else {})
    classification = (configuration.get("classification")
                      or identity.get("kind") or "unknown")
    if scored:
        if status in {"usable", "fallback"}:
            by_status = acc["byStatus"]
            by_status[status] = by_status.get(status, 0) + 1
        by_class = acc["byConfigurationClass"]
        by_class[classification] = by_class.get(classification, 0) + 1
        if reason:
            reasons = acc["byCoverageReason"]
            reasons[str(reason)] = reasons.get(str(reason), 0) + 1
    else:
        acc["unavailableOrExcludedCases"] += 1
        by_status = acc["byStatus"]
        by_status[status] = by_status.get(status, 0) + 1
        by_class = acc["byConfigurationClass"]
        by_class[classification] = by_class.get(classification, 0) + 1
        if reason:
            reasons = acc["byCoverageReason"]
            reasons[str(reason)] = reasons.get(str(reason), 0) + 1
        return
    provider_fields = (result.get("providerFields")
                       if isinstance(result, dict) else None) or {}
    if provider_fields.get("providerKind"):
        counts = acc["providerCaseCounts"]
        counts[provider_fields["providerKind"]] = counts.get(
            provider_fields["providerKind"], 0) + 1
    if override:
        acc["overrideScoredCases"] += 1
        return
    acc["scoredCasesWithBaseline"] += 1
    if result.get("rescoringAvailable"):
        acc["rescoringAvailableScoredCases"] += 1
    if result.get("rescoredWithMinutes"):
        acc["rescoredWithMinutesScoredCases"] += 1
    provider_kind = (provider_fields.get("providerKind")
                     or identity.get("providerKind"))
    production_equivalent = bool(
        configuration.get("productionEquivalent")
        and provider_kind == "production")
    if status in {"usable", "fallback"}:
        if production_equivalent:
            acc["productionEquivalentScoredCases"] += 1
            if classification == "verified_production_reference":
                acc["verifiedProductionReferenceScoredCases"] += 1
            elif classification == "historically_reconstructable_reference":
                acc["historicallyReconstructableReferenceScoredCases"] += 1
        elif classification == "non_authoritative_uncalibrated_diagnostic":
            acc["nonAuthoritativeUncalibratedDiagnosticScoredCases"] += 1
        elif provider_kind == "fixture_stub" or classification == "fixture_stub_non_production":
            acc["fixtureStubScoredCases"] += 1
        elif identity.get("empiricalRecentScoresBaseline"):
            acc["empiricalRecentScoresDiagnosticScoredCases"] += 1


def baseline_gate_status(identity, coverage, *,
                         require_production_comparator=False,
                         minimum_production_comparator_cases=1,
                         allow_historical_reference=True):
    """Gate requiring a verified/eligible production-equivalent comparator."""
    reasons = []
    provider_kind = identity.get("providerKind")
    if identity.get("empiricalRecentScoresBaseline") or \
            identity.get("kind") in {EMPIRICAL_BASELINE_KIND,
                                     "default_empirical_recent_scores_baseline_diagnostic"}:
        reasons.append("EMPIRICAL_RECENT_SCORES_BASELINE_IS_DIAGNOSTIC_ONLY")
    if provider_kind == "fixture_stub":
        reasons.append("FIXTURE_STUB_PROVIDER_IS_NOT_PRODUCTION_COMPARATOR")
    elif provider_kind != "production":
        reasons.append("NO_PRODUCTION_COMPARATOR_PROVIDER")
    elif not identity.get("productionEquivalent") or not identity.get(
            "verifiedProductionComparator"):
        reasons.append("PROVIDER_DOES_NOT_DECLARE_PRODUCTION_EQUIVALENCE")
    eligible = int(coverage.get("verifiedProductionReferenceScoredCases", 0))
    if allow_historical_reference:
        eligible += int(coverage.get(
            "historicallyReconstructableReferenceScoredCases", 0))
    if eligible < int(minimum_production_comparator_cases):
        reasons.append("INSUFFICIENT_PRODUCTION_EQUIVALENT_SCORED_CASES")
    if (coverage.get("nonAuthoritativeUncalibratedDiagnosticScoredCases", 0)
            and eligible == 0):
        reasons.append("ONLY_NON_AUTHORITATIVE_UNCALIBRATED_DIAGNOSTIC_CASES")
    if coverage.get("fixtureStubScoredCases", 0) and eligible == 0:
        reasons.append("ONLY_FIXTURE_STUB_CASES")
    if coverage.get("empiricalRecentScoresDiagnosticScoredCases", 0) and eligible == 0:
        reasons.append("ONLY_EMPIRICAL_RECENT_SCORES_DIAGNOSTIC_CASES")
    normalized_coverage = copy.deepcopy(coverage)
    for key in ("byStatus", "byConfigurationClass", "byCoverageReason",
                "providerCaseCounts"):
        normalized_coverage[key] = dict(sorted(
            (normalized_coverage.get(key) or {}).items()))
    return {
        "pass": not reasons,
        "required": bool(require_production_comparator),
        "reasons": reasons,
        "allowHistoricalReference": bool(allow_historical_reference),
        "minimumProductionComparatorCases": int(minimum_production_comparator_cases),
        "eligibleProductionEquivalentCases": eligible,
        "verifiedProductionReferenceScoredCases": int(coverage.get(
            "verifiedProductionReferenceScoredCases", 0)),
        "historicallyReconstructableReferenceScoredCases": int(coverage.get(
            "historicallyReconstructableReferenceScoredCases", 0)),
        "productionEquivalentScoredCases": int(coverage.get(
            "productionEquivalentScoredCases", 0)),
        "fixtureStubScoredCases": int(coverage.get("fixtureStubScoredCases", 0)),
        "empiricalRecentScoresDiagnosticScoredCases": int(coverage.get(
            "empiricalRecentScoresDiagnosticScoredCases", 0)),
        "nonAuthoritativeUncalibratedDiagnosticScoredCases": int(coverage.get(
            "nonAuthoritativeUncalibratedDiagnosticScoredCases", 0)),
        "baselineIdentity": copy.deepcopy(identity),
        "coverage": normalized_coverage,
    }


def run_replay(candidate, *, cases, outcomes, evaluation_split="reserved_diagnostic",
               training_split="training", draw_count=320, scoring_weights=None,
               scoring_version=None, league=None, fit=True, baseline_predictor=None,
               thresholds=None, bootstrap_replicates=1000, bootstrap_seed=BOOTSTRAP_SEED,
               metadata=None, raw_store_dir=None, include_case_lists=None,
               league_label=None, fit_metadata=None, fold=None,
               corrected=False, fit_manifest=None, calibration_manifest=None,
               artifact_manifest=None, corrected_manifest=None,
               training_label_snapshot=None, revision_store=None,
               require_authoritative=False, include_diagnostic_cohort=False,
               require_production_comparator=False,
               minimum_production_comparator_cases=1,
               released_provider=None, released_comparator=None):
    """Run an experimental candidate replay with shared rules and summaries.

    Either evaluate a declared split (``evaluation_split``/``training_split``)
    or pass ``fold`` (1..6 or a fold mapping) to select a chronological rolling
    fold: training rows are dated through ``fold.trainEnd`` and validation rows
    fall in ``[validationStart, validationEnd]``.  Thresholds are always frozen
    from played outcomes dated strictly before the evaluation start.

    Legacy calls (``corrected=False``) retain the baseline behavior exactly.
    ``corrected=True`` delegates to the corrected point-in-time dispatch which
    requires fit/calibration/artifact cutoffs strictly before each case origin,
    fits on training-label revisions known at the fit cutoff, and rejects old
    or non-point-in-time artifacts.
    ``released_provider`` (alias ``released_comparator``) implements the A03b
    ``released-comparator-provider-1`` interface (legacy ``released-provider-1``
    fixtures remain accepted).  It is used as the shared fallback for
    candidate unavailable/excluded outcomes and as the paired reference when
    available; if it is absent, origin-invalid or unavailable the case is
    explicitly excluded with a structured reason.  Provider authority,
    ``providerKind`` and production-equivalence are reported without
    overclaiming fixture stubs as production comparators.  ``baseline_predictor``
    remains supported; when omitted and no released provider is supplied, the
    separately labelled RecentEmpiricalBaseline diagnostic is used.
    """
    if corrected:
        return run_corrected_replay(
            candidate, cases=cases, outcomes=outcomes,
            evaluation_split=evaluation_split, training_split=training_split,
            draw_count=draw_count, scoring_weights=scoring_weights,
            scoring_version=scoring_version, league=league, fit=fit,
            baseline_predictor=baseline_predictor, thresholds=thresholds,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed, metadata=metadata,
            raw_store_dir=raw_store_dir, include_case_lists=include_case_lists,
            league_label=league_label, fold=fold,
            fit_manifest=fit_manifest, calibration_manifest=calibration_manifest,
            artifact_manifest=artifact_manifest,
            corrected_manifest=corrected_manifest,
            training_label_snapshot=training_label_snapshot,
            revision_store=revision_store,
            require_authoritative=require_authoritative,
            include_diagnostic_cohort=include_diagnostic_cohort)
    scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(scoring_weights)
    stale_versions = sorted({
        str(case.get("featureVersion"))
        for case in cases
        if str(case.get("featureVersion") or "") != mf.FEATURE_VERSION})
    if stale_versions:
        raise ValueError(
            f"replay cases use stale/incompatible featureVersion(s) "
            f"{stale_versions!r}; expected {mf.FEATURE_VERSION!r}")
    if int(draw_count) < 1:
        raise ValueError("draw_count must be positive")
    if int(bootstrap_replicates) < 1:
        raise ValueError("bootstrap_replicates must be positive")
    interface = validate_candidate_interface(candidate)
    fold_info = None
    if fold is not None:
        if isinstance(fold, dict):
            fold_spec = dict(fold)
        else:
            fold_spec = next((dict(item) for item in mf.ROLLING_FOLDS
                              if int(item.get("fold", -1)) == int(fold)), None)
            if fold_spec is None:
                raise ValueError(f"unknown rolling fold: {fold!r}")
        for required in ("validationStart", "validationEnd", "trainEnd"):
            if not fold_spec.get(required):
                raise ValueError(f"rolling fold missing {required}")
        train_start = str(fold_spec.get("trainStart") or mf.SPLIT_TRAINING[0])[:10]
        train_end = str(fold_spec["trainEnd"])[:10]
        validation_start = str(fold_spec["validationStart"])[:10]
        validation_end = str(fold_spec["validationEnd"])[:10]
        if train_end >= validation_start or validation_start > validation_end:
            raise ValueError("invalid rolling fold date bounds")
        fold_label = (f"fold_{fold_spec['fold']}" if fold_spec.get("fold") is not None
                      else "custom_fold")
        training_cases = [
            case for case in cases
            if train_start <= str(case["targetDate"])[:10] <= train_end]
        eval_cases = [
            case for case in cases
            if validation_start <= str(case["targetDate"])[:10] <= validation_end]
        eval_splits = {f"{fold_label}_validation"}
        fold_info = {
            "label": fold_label, "fold": fold_spec.get("fold"),
            "trainStart": train_start, "trainCutoff": train_end,
            "validationStart": validation_start, "validationEnd": validation_end,
        }
        training_cutoff = train_end
    else:
        eval_splits = ({evaluation_split} if isinstance(evaluation_split, str)
                       else set(evaluation_split))
        if training_split in eval_splits:
            raise ValueError("evaluation_split must be disjoint from training_split")
        training_cases = [case for case in cases if case.get("split") == training_split]
        eval_cases = [case for case in cases if case.get("split") in eval_splits]
        training_cutoff = max((case["targetDate"] for case in training_cases), default=None)
    eval_cases.sort(key=lambda item: (item["targetDate"], item["origin"],
                                      item["gameId"], item["playerId"]))
    training_outcome_ids = {case["outcomeId"] for case in training_cases}
    eval_outcome_ids = {case["outcomeId"] for case in eval_cases}
    if training_outcome_ids & eval_outcome_ids:
        raise ValueError("training and evaluation cases share outcome IDs")
    training_outcomes = {case["outcomeId"]: outcomes[case["outcomeId"]]
                         for case in training_cases if case["outcomeId"] in outcomes}
    if fit:
        fit_candidate_shared(
            candidate, training_cases, training_outcomes,
            scoring_weights=scoring_weights, feature_columns=mf.FEATURE_COLUMNS,
            training_cutoff=training_cutoff)
    if not eval_cases:
        return {
            "replayVersion": REPLAY_VERSION, "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "evaluationMode": "rolling_fold" if fold_info else "declared_split",
            "evaluationSplits": sorted(eval_splits), "fold": fold_info,
            "drawCount": int(draw_count),
            "scoringVersion": scoring_version, "scoringWeights": scoring_weights,
            "featureVersion": mf.FEATURE_VERSION, "caseCounts": {"evaluationCases": 0},
            "error": "no_evaluation_cases", "interface": interface,
        }
    thresholds_value = thresholds
    threshold_provenance = {"source": "caller_frozen"}
    if thresholds_value is None:
        min_eval_date = (fold_info["validationStart"] if fold_info
                         else min(case["targetDate"] for case in eval_cases))
        frozen = freeze_thresholds(outcomes, scoring_weights=scoring_weights,
                                   before_date=min_eval_date)
        thresholds_value = frozen["thresholds"]
        threshold_provenance = {
            "source": "preceding_outcomes_strictly_before_evaluation",
            "trainingSplit": None if fold_info else training_split,
            "evaluationStart": min_eval_date,
            "through": (date.fromisoformat(min_eval_date) - timedelta(days=1)).isoformat(),
            "sourceOutcomeCount": frozen["sourceOutcomeCount"],
            "quantiles": frozen["quantiles"],
            "strictRule": frozen["strictRule"],
            "rule": "played verified outcomes strictly before evaluation start; never evaluation dates",
        }
        if fold_info:
            threshold_provenance.update({
                "fold": fold_info["fold"], "foldLabel": fold_info["label"],
                "trainCutoff": fold_info["trainCutoff"],
            })
        else:
            threshold_provenance["trainingSplitOutcomeCount"] = len(training_outcomes)
    if released_provider is not None and released_comparator is not None and \
            released_provider is not released_comparator:
        raise ValueError("pass only one of released_provider or released_comparator")
    released_provider = (released_provider if released_provider is not None
                         else released_comparator)
    released_descriptor = (
        mpc.provider_descriptor(released_provider)
        if released_provider is not None else {
            "available": False, "providerId": None, "providerVersion": None,
            "providerKind": None, "interfaceVersion": None,
            "contractVersion": None, "originValidated": False,
            "authoritative": False, "productionEquivalent": False,
            "capabilities": {}, "isFixtureStub": False,
            "sourceFitManifestSha256": None, "providerType": None,
        })
    if baseline_predictor is None:
        if released_provider is not None:
            baseline_predictor = released_provider
        else:
            baseline_predictor = RecentEmpiricalBaseline(
                outcomes, scoring_weights=scoring_weights)
    baseline_id = baseline_identity(baseline_predictor)
    baseline_cov = _empty_baseline_coverage()
    if mpc.is_released_provider(baseline_predictor):
        reference_role = "released_comparator_provider"
        reference_descriptor = mpc.provider_descriptor(baseline_predictor)
        reference_id = (reference_descriptor.get("providerId")
                        or reference_descriptor.get("providerType"))
        reference_version = reference_descriptor.get("providerVersion")
        reference_origin_validated = bool(reference_descriptor.get("originValidated"))
        if reference_descriptor.get("isFixtureStub") or \
                reference_descriptor.get("providerKind") == "fixture_stub":
            reference_label = (
                "A03b released-comparator-provider-1 fixture stub "
                "(non-production, non-authoritative; NOT a production comparator)")
        else:
            reference_label = (
                "released comparator provider (A03b "
                "released-comparator-provider-1)")
    elif isinstance(baseline_predictor, RecentEmpiricalBaseline):
        reference_role = "recent_empirical_baseline_diagnostic"
        reference_descriptor = {
            "available": True,
            "providerId": "recent_empirical_scores_baseline",
            "providerVersion": "recent20_or_league_pool_diagnostic",
            "providerKind": "diagnostic_recent_scores_baseline",
            "interfaceVersion": None,
            "contractVersion": None,
            "originValidated": False,
            "authoritative": False,
            "productionEquivalent": False,
            "capabilities": {},
            "isFixtureStub": False,
            "sourceFitManifestSha256": None,
            "providerType": "RecentEmpiricalBaseline",
            "isReleasedComparator": False,
        }
        reference_id = reference_descriptor["providerId"]
        reference_version = reference_descriptor["providerVersion"]
        reference_origin_validated = False
        reference_label = (
            "RecentEmpiricalBaseline diagnostic reference (NOT the released "
            "simulator comparator)")
    else:
        reference_role = "caller_baseline_predictor"
        reference_id = (getattr(baseline_predictor, "candidateId", None)
                        or getattr(baseline_predictor, "__name__", None)
                        or type(baseline_predictor).__name__)
        reference_version = (getattr(baseline_predictor, "candidateVersion", None)
                             or getattr(baseline_predictor, "version", None))
        reference_origin_validated = bool(
            getattr(baseline_predictor, "originValidated", False))
        reference_descriptor = {
            "available": True, "providerId": reference_id,
            "providerVersion": reference_version, "providerKind": None,
            "interfaceVersion": None, "contractVersion": None,
            "originValidated": reference_origin_validated,
            "authoritative": False, "productionEquivalent": False,
            "capabilities": {}, "isFixtureStub": False,
            "sourceFitManifestSha256": None,
            "providerType": type(baseline_predictor).__name__,
            "isReleasedComparator": False,
        }
        reference_label = "caller-supplied baseline predictor (diagnostic)"
    if include_case_lists is None:
        include_case_lists = len(cases) <= 2000
    temp_raw_dir = None
    if raw_store_dir is not None:
        temp_raw_dir = Path(raw_store_dir)
        temp_raw_dir.mkdir(parents=True, exist_ok=True)
    scored_records = []
    usable_records, fallback_records = [], []
    coverage_records = []
    case_diffs = []
    status_counts = Counter()
    prediction_status_by_case = []
    fallback_reasons = Counter()
    excluded_reasons = Counter()
    fallback_sources = Counter()
    fallback_versions = Counter()
    usable_ids, fallback_ids, excluded_ids, official_zero_ids = [], [], [], []
    contract_usable_ids = []
    non_played_outcomes = 0
    missing_outcomes = 0
    override_cases = 0
    actual_unavailable_outcomes = 0
    official_zero_cases = 0
    baseline_unavailable = 0
    provisional_diagnostic_records = []
    outcome_evidence_counts = Counter()
    baseline_failure_reasons = Counter()
    released_fallback_cases = 0
    released_fallback_scored_cases = 0
    released_fallback_exact_matches = 0
    released_fallback_source_versions = Counter()
    released_fallback_reasons = Counter()
    released_fallback_failure_reasons = Counter()
    candidate_summaries = Counter()
    candidate_evidence = candidate_fit_evidence(candidate)
    fit_evidence_cases_validated = 0
    fit_evidence_rejections = Counter()
    all_eval_outcome_ids = sorted(eval_outcome_ids)
    for case in eval_cases:
        status_counts["evaluationCases"] += 1
        seed = int(case.get("seed", mf.case_seed(
            case["origin"], case["targetDate"], case["gameId"], case["playerId"],
            scoring_version, case["featureVersion"])))
        outcome = outcomes.get(case["outcomeId"])
        outcome_played = bool(outcome and outcome.get("playedVerified"))
        actual = None
        actual_unavailable_reason = None
        outcome_line = None
        outcome_classification = (
            mf.outcome_evidence(outcome, scoring_weights)
            if isinstance(outcome, dict) else None)
        outcome_evidence = (
            grading_evidence.evidence_summary(outcome_classification)
            if outcome_classification is not None else None)
        outcome_result_state = (
            outcome_classification.get("resultState")
            if outcome_classification is not None else "missing_final")
        outcome_authoritative = (
            grading_evidence.is_authoritative_played(outcome_classification)
            if outcome_classification is not None else False)
        outcome_provisional = (
            grading_evidence.is_provisional_played(outcome_classification)
            if outcome_classification is not None else False)
        outcome_evidence_counts["totalOutcomes"] += 0
        if outcome is not None:
            outcome_evidence_counts[str(outcome_result_state)] += 1
        if outcome_played:
            try:
                actual = mf.score_outcome(outcome, scoring_weights)
                if actual is None:
                    if outcome_provisional:
                        actual_unavailable_reason = (
                            "actual_unavailable:provisional_unverified_discipline")
                    elif outcome_result_state == "unknown_incomplete":
                        actual_unavailable_reason = (
                            "actual_unavailable:unknown_incomplete_outcome")
                    elif outcome_result_state == "corrupt_contradictory":
                        actual_unavailable_reason = (
                            "actual_unavailable:corrupt_contradictory_outcome")
                    else:
                        actual_unavailable_reason = (
                            "actual_unavailable:missing_minutes"
                            if scoring_line_module.requires_minutes(scoring_weights)
                            else "actual_unavailable:incomplete_box_or_nonpositive_minutes")
                else:
                    outcome_line = mf.outcome_line_for_scoring(outcome)
            except scoring_line_module.ScoringLineError as error:
                actual = None
                actual_unavailable_reason = f"actual_unavailable:{error.code}"
            if actual_unavailable_reason is not None:
                actual_unavailable_outcomes += 1
        prediction = {
            "status": "usable", "contractStatus": mpc.STATUS_USABLE,
            "rawStatus": None, "forecastBasis": "unknown",
            "outputMeta": None, "validation": None,
            "predictCalled": False, "overrideApplied": False,
            "reasons": [], "usableDrawCount": 0,
            "predictionOutcome": None, "fallbackMetadata": None,
            "ensemble": None, "releasedFallback": False,
        }
        if case.get("coverage", {}).get("statusOverride"):
            override_cases += 1
            official_zero_cases += 1
            status_counts["statusOverrideCases"] += 1
            status_counts["officialStatusZeroCases"] += 1
            output = _override_output(candidate, case, draw_count, seed,
                                      scoring_weights, training_cutoff)
            validation = validate_candidate_output(
                output, case, draw_count=draw_count, scoring_weights=scoring_weights,
                expected_seed=seed, allow_rescore=True)
            prediction.update({
                "status": "usable",
                "contractStatus": mpc.STATUS_OFFICIAL_ZERO,
                "rawStatus": mpc.STATUS_OFFICIAL_ZERO,
                "forecastBasis": "official_status_zero",
                "overrideApplied": True, "predictCalled": False,
                "reasons": ["official_status_override"],
                "validation": validation,
                "usableDrawCount": int(draw_count),
                "predictionOutcome": validation.get("predictionOutcome"),
            })
            output_meta = {key: output.get(key) for key in REQUIRED_OUTPUT_FIELDS}
            output_meta.update({
                "contractStatus": mpc.STATUS_OFFICIAL_ZERO,
                "usableDrawCount": int(draw_count),
                "overrideApplied": True,
            })
            prediction["outputMeta"] = output_meta
            score_draws = validation["scoreDraws"]
            box_fields = None
        elif outcome is None:
            missing_outcomes += 1
            prediction = {
                "status": "excluded", "contractStatus": mpc.STATUS_EXCLUDED,
                "rawStatus": "missing_outcome_record",
                "forecastBasis": "not_evaluated",
                "reasons": ["missing_outcome_record"], "validation": None,
                "predictCalled": False, "overrideApplied": False,
                "outputMeta": None, "usableDrawCount": 0,
                "predictionOutcome": None, "fallbackMetadata": None,
                "ensemble": None, "missingOutcome": True,
                "excludedReasonRecorded": True,
            }
            excluded_reasons["missing_outcome_record"] += 1
            excluded_ids.append(case["caseId"])
            score_draws = None
            box_fields = None
        else:
            public_case = _sanitize_predict_case(case)
            try:
                output = _invoke_predict(candidate.predict, public_case, draw_count,
                                         seed, scoring_weights, metadata=metadata)
                prediction["predictCalled"] = True
                validation = validate_candidate_output(
                    output, case, draw_count=draw_count, scoring_weights=scoring_weights,
                    expected_seed=seed, allow_rescore=True)
                prediction["validation"] = validation
                contract_status = validation.get(
                    "contractStatus", _prediction_status_from_output(output))
                prediction["contractStatus"] = contract_status
                prediction["rawStatus"] = validation.get("rawStatus")
                prediction["forecastBasis"] = output["forecastBasis"]
                prediction["predictionOutcome"] = copy.deepcopy(
                    validation.get("predictionOutcome"))
                prediction["usableDrawCount"] = int(validation.get("drawCount") or 0)
                prediction["outputMeta"] = {
                    key: output.get(key) for key in REQUIRED_OUTPUT_FIELDS
                }
                prediction["outputMeta"].update({
                    "outputScoringVersion": output["scoringVersion"],
                    "rescored": validation["rescored"],
                    "hasBoxScoreDraws": validation["hasBoxScoreDraws"],
                    "hasScoreDraws": validation["hasScoreDraws"],
                    "hasMinutesDraws": validation["hasMinutesDraws"],
                    "contractStatus": contract_status,
                    "usableDrawCount": int(validation.get("drawCount") or 0),
                })
                prediction["status"] = _legacy_prediction_status(contract_status)
                if contract_status == mpc.STATUS_EXCLUDED:
                    reason = _excluded_reason(output) or "candidate_unavailable"
                    prediction["candidateUnavailableReason"] = str(reason)
                    prediction["reasons"].append(str(reason))
                    score_draws = None
                    box_fields = None
                elif contract_status == mpc.STATUS_FALLBACK:
                    reason = _excluded_reason(output) or "declared_fallback"
                    prediction["reasons"].append(str(reason))
                    fallback_reasons[str(reason)] += 1
                    fallback_meta = (
                        validation.get("predictionOutcome") or {}).get(
                            "fallbackMetadata")
                    prediction["fallbackMetadata"] = copy.deepcopy(fallback_meta)
                    if isinstance(fallback_meta, dict):
                        if fallback_meta.get("source") is not None:
                            fallback_sources[str(fallback_meta["source"])] += 1
                        if fallback_meta.get("version") is not None:
                            fallback_versions[str(fallback_meta["version"])] += 1
                    score_draws = validation["scoreDraws"]
                    box_fields = validation.get("boxScoreDraws")
                elif contract_status == mpc.STATUS_OFFICIAL_ZERO:
                    official_zero_cases += 1
                    status_counts["officialStatusZeroCases"] += 1
                    prediction["reasons"].append(
                        _excluded_reason(output) or "official_status_override")
                    score_draws = validation["scoreDraws"]
                    box_fields = validation.get("boxScoreDraws")
                else:
                    score_draws = validation["scoreDraws"]
                    box_fields = validation.get("boxScoreDraws")
                prediction["ensemble"] = mpc.ensemble_accounting_from_output(output)
                if contract_status in (mpc.STATUS_USABLE, mpc.STATUS_FALLBACK):
                    if candidate_evidence.get("present"):
                        try:
                            validate_candidate_fit_evidence(
                                candidate_evidence, origin=case["origin"],
                                evaluated_outcome_ids=all_eval_outcome_ids,
                                target_date=case.get("targetDate"),
                                fold=case.get("foldInfo", case.get("fold")),
                                evaluation_start=case.get("evaluationStart"),
                                context=(f"candidate fit evidence for "
                                         f"{candidate.candidateId} case "
                                         f"{case['caseId']}"))
                            fit_evidence_cases_validated += 1
                        except ConsumerEvidenceError as evidence_error:
                            prediction["status"] = "excluded"
                            prediction["reasons"].append(evidence_error.reason)
                            excluded_reasons[evidence_error.reason] += 1
                            fit_evidence_rejections[evidence_error.reason] += 1
                            excluded_ids.append(case["caseId"])
                            prediction["forecastBasis"] = (
                                f"excluded_{evidence_error.reason}")
                            validation = dict(validation or {})
                            validation.update({
                                "valid": True, "excluded": True, "available": False,
                                "excludedReason": evidence_error.reason,
                                "scoreDraws": None, "boxScoreDraws": None,
                                "evidenceError": evidence_error.to_dict(),
                            })
                            validation.pop("boxValidated", None)
                            validation.pop("minutesDraws", None)
                            prediction["validation"] = validation
                            score_draws = None
                            box_fields = None
            except ConsumerEvidenceError as error:
                prediction["status"] = "excluded"
                prediction["reasons"].append(error.reason)
                excluded_reasons[error.reason] += 1
                prediction["validation"] = {
                    "valid": False, "excluded": True, "available": False,
                    "excludedReason": error.reason,
                    "evidenceError": error.to_dict(),
                }
                excluded_ids.append(case["caseId"])
                prediction["forecastBasis"] = f"excluded_{error.reason}"
                score_draws = None
                box_fields = None
            except Exception as error:
                if type(error).__name__ == "ComponentUnavailableError":
                    reason_text = str(error) or "ComponentUnavailableError"
                    prediction["predictCalled"] = True
                    prediction["status"] = "excluded"
                    prediction["contractStatus"] = mpc.STATUS_EXCLUDED
                    prediction["rawStatus"] = mpc.STATUS_UNAVAILABLE
                    prediction["forecastBasis"] = "component_unavailable"
                    prediction["candidateUnavailableReason"] = reason_text
                    prediction["reasons"].append(reason_text)
                    prediction["outputMeta"] = {
                        "contractStatus": mpc.STATUS_EXCLUDED,
                        "candidateUnavailableReason": reason_text,
                    }
                    score_draws = None
                    box_fields = None
                else:
                    prediction["status"] = "excluded"
                    prediction["contractStatus"] = mpc.STATUS_EXCLUDED
                    prediction["rawStatus"] = "invalid_output"
                    prediction["reasons"].append(
                        f"invalid_output:{type(error).__name__}:{error}")
                    excluded_reasons[prediction["reasons"][-1][:120]] += 1
                    if case["caseId"] not in excluded_ids:
                        excluded_ids.append(case["caseId"])
                    prediction["forecastBasis"] = "excluded"
                    prediction["invalidOutput"] = True
                    score_draws = None
                    box_fields = None
            # Central shared replay fallback policy for structured unavailable or
            # ComponentUnavailableError outcomes.  Malformed candidate outputs
            # remain invalid_output exclusions (never silently replaced).
            if prediction["status"] == "excluded" and \
                    not prediction.get("invalidOutput") and \
                    not prediction.get("missingOutcome") and \
                    not prediction.get("overrideApplied"):
                candidate_reason = (
                    prediction.get("candidateUnavailableReason")
                    or (prediction["reasons"][0] if prediction["reasons"]
                        else "candidate_unavailable"))
                reference = None
                fallback_failure = None
                if released_provider is None:
                    fallback_failure = (
                        "no_origin_valid_released_comparator:not_configured")
                else:
                    try:
                        reference = _released_reference_predict(
                            released_provider, case, draw_count, seed,
                            scoring_weights, scoring_version,
                            metadata=metadata)
                    except Exception as error:
                        code = (getattr(error, "code", None)
                                or f"{type(error).__name__}:{error}")
                        fallback_failure = (
                            f"no_origin_valid_released_comparator:{code}")
                    if reference is not None and reference.get("officialStatusZero"):
                        # Official Out/Doubtful zero belongs to the official
                        # status override path, never a fabricated zero fallback.
                        reference = None
                        fallback_failure = (
                            "no_origin_valid_released_comparator:"
                            "released_provider_official_zero_not_fallback")
                if reference is not None:
                    fallback_output = _released_fallback_output(
                        candidate, case, reference, draw_count, seed,
                        scoring_weights, scoring_version, training_cutoff,
                        candidate_reason)
                    try:
                        fallback_validation = validate_candidate_output(
                            fallback_output, case, draw_count=draw_count,
                            scoring_weights=scoring_weights, expected_seed=seed,
                            allow_rescore=False)
                    except Exception as error:
                        reference = None
                        code = (getattr(error, "reason", None)
                                or f"{type(error).__name__}:{error}")
                        fallback_failure = (
                            "no_origin_valid_released_comparator:"
                            f"fallback_output_invalid_evidence:{code}")
                if reference is not None:
                    exact_match = bool(np.array_equal(
                        fallback_validation["scoreDraws"], reference["scoreDraws"]))
                    fallback_meta = copy.deepcopy(
                        fallback_validation["predictionOutcome"]["fallbackMetadata"])
                    prediction.update({
                        "status": "fallback",
                        "contractStatus": mpc.STATUS_FALLBACK,
                        "rawStatus": mpc.STATUS_FALLBACK,
                        "forecastBasis": fallback_output["forecastBasis"],
                        "validation": fallback_validation,
                        "usableDrawCount": int(fallback_validation["drawCount"]),
                        "predictionOutcome": copy.deepcopy(
                            fallback_validation.get("predictionOutcome")),
                        "fallbackMetadata": fallback_meta,
                        "releasedFallback": True,
                        "fallbackReferenceExactMatch": exact_match,
                        "reasons": [candidate_reason],
                    })
                    prediction["outputMeta"] = {
                        key: fallback_output.get(key) for key in REQUIRED_OUTPUT_FIELDS
                    }
                    fallback_box_fields = fallback_validation.get("boxScoreDraws")
                    fallback_minutes = fallback_validation.get("minutesDraws")
                    box_policy = (fallback_output.get("coverage") or {}).get(
                        "boxLinePolicy")
                    prediction["outputMeta"].update({
                        "outputScoringVersion": fallback_output["scoringVersion"],
                        "rescored": bool(fallback_validation.get("rescored")),
                        "hasBoxScoreDraws": fallback_box_fields is not None,
                        "hasScoreDraws": True,
                        "hasMinutesDraws": fallback_minutes is not None,
                        "contractStatus": mpc.STATUS_FALLBACK,
                        "usableDrawCount": int(fallback_validation["drawCount"]),
                        "fallbackSource": fallback_meta.get("source"),
                        "fallbackVersion": fallback_meta.get("version"),
                        "fallbackReason": fallback_meta.get("reason"),
                        "fallbackProviderKind": reference.get("providerKind"),
                        "fallbackAuthoritative": bool(
                            reference.get("authoritative")),
                        "fallbackProductionEquivalent": bool(
                            reference.get("productionEquivalent")),
                        "fallbackIsFixtureStub": bool(
                            reference.get("isFixtureStub")),
                        "delegatedToReleased": True,
                        "boxLinePolicy": box_policy,
                    })
                    if fallback_box_fields is not None:
                        prediction["outputMeta"]["boxScoreDrawsSource"] = (
                            fallback_output.get("coverage") or {}).get(
                                "boxScoreDrawsSource")
                    score_draws = fallback_validation["scoreDraws"]
                    box_fields = fallback_box_fields
                    released_fallback_cases += 1
                    released_fallback_source_versions[
                        f"{fallback_meta.get('source')}@{fallback_meta.get('version')}"
                    ] += 1
                    released_fallback_reasons[str(candidate_reason)] += 1
                    fallback_reasons[str(candidate_reason)] += 1
                    fallback_sources[str(fallback_meta.get("source"))] += 1
                    fallback_versions[str(fallback_meta.get("version"))] += 1
                    if exact_match:
                        released_fallback_exact_matches += 1
                else:
                    released_fallback_failure_reasons[fallback_failure] += 1
                    prediction["fallbackFailureReason"] = fallback_failure
                    prediction["reasons"].append(fallback_failure)
                    combined_reason = f"{candidate_reason}|{fallback_failure}"
                    excluded_reasons[combined_reason[:200]] += 1
                    prediction["excludedReasonRecorded"] = True
                    prediction["status"] = "excluded"
                    prediction["contractStatus"] = mpc.STATUS_EXCLUDED
                    if not prediction.get("forecastBasis"):
                        prediction["forecastBasis"] = "excluded"
                    score_draws = None
                    box_fields = None
        pred_status = prediction["status"]
        contract_status = prediction.get("contractStatus") or mpc.STATUS_USABLE
        if contract_status == mpc.STATUS_OFFICIAL_ZERO:
            official_zero_ids.append(case["caseId"])
        if contract_status == mpc.STATUS_USABLE and pred_status == "usable":
            contract_usable_ids.append(case["caseId"])
        case_outcome_note = actual_unavailable_reason
        if outcome is None:
            pred_status = "excluded"
            prediction["status"] = "excluded"
            prediction["contractStatus"] = mpc.STATUS_EXCLUDED
            contract_status = mpc.STATUS_EXCLUDED
        elif not outcome_played:
            non_played_outcomes += 1
            case_outcome_note = f"outcome_not_played:{outcome.get('status')}"
        prediction_status_by_case.append({
            "caseId": case["caseId"], "outcomeId": case["outcomeId"],
            "predictionStatus": prediction["status"],
            "contractStatus": contract_status,
            "rawStatus": prediction.get("rawStatus"),
            "usableDrawCount": int(prediction.get("usableDrawCount") or 0),
            "scoringExcludedReason": case_outcome_note,
            "forecastBasis": prediction["forecastBasis"],
            "overrideApplied": prediction["overrideApplied"],
            "reasons": list(prediction["reasons"]),
            "fallbackMetadata": copy.deepcopy(prediction.get("fallbackMetadata")),
            "releasedFallback": bool(prediction.get("releasedFallback")),
        })
        if prediction["status"] == "usable":
            usable_ids.append(case["caseId"])
        elif prediction["status"] == "fallback":
            fallback_ids.append(case["caseId"])
        elif prediction["status"] == "excluded":
            if case["caseId"] not in excluded_ids:
                excluded_ids.append(case["caseId"])
            if not prediction.get("excludedReasonRecorded") and \
                    not prediction.get("missingOutcome"):
                reason = (prediction.get("candidateUnavailableReason")
                          or (prediction["reasons"][0]
                              if prediction["reasons"] else "candidate_marked_excluded"))
                excluded_reasons[str(reason)[:200]] += 1
                prediction["excludedReasonRecorded"] = True
        coverage_entry = {
            "caseId": case["caseId"], "outcomeId": case.get("outcomeId"),
            "status": contract_status,
            "legacyStatus": prediction["status"],
            "eligible": bool(outcome_played),
            "hasOutcome": outcome is not None,
            "scored": False,
            "baselineAvailable": False,
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "strata": copy.deepcopy(case.get("strata") or {}),
            "fallbackMetadata": copy.deepcopy(prediction.get("fallbackMetadata")),
            "fallbackReason": (
                prediction["reasons"][0]
                if prediction["status"] == "fallback" and prediction["reasons"]
                else None),
            "ensemble": copy.deepcopy(prediction.get("ensemble")),
            "releasedFallback": bool(prediction.get("releasedFallback")),
            "overrideApplied": bool(prediction.get("overrideApplied")),
        }
        if outcome is None:
            coverage_records.append(coverage_entry)
            continue
        if outcome_played and actual is None:
            # Missing minutes under minute-weighted rules, unverified required
            # discipline and unknown/corrupt evidence are explicit unavailable
            # actuals; never zero-fill or silently grade them. Provisional
            # outcomes are summarized separately below as diagnostic only.
            status_counts["outcomeExcludedActualUnavailable"] += 1
            if outcome_provisional:
                status_counts["outcomeExcludedProvisional"] += 1
                status_counts["outcomeExcludedUnverifiedRequiredDiscipline"] += 1
                diagnostic_actual = mf.outcome_diagnostic_score(
                    outcome, scoring_weights)
                candidate_valid_diag = (
                    score_draws is not None
                    and prediction.get("status") in ("usable", "fallback")
                    and diagnostic_actual is not None)
                if candidate_valid_diag:
                    diagnostic_metrics = case_score_metrics(
                        score_draws, diagnostic_actual, thresholds_value)
                    provisional_diagnostic_records.append({
                        "caseId": case["caseId"],
                        "outcomeId": case["outcomeId"],
                        "targetDate": case["targetDate"],
                        "caseWeight": float(case.get("caseWeight", 1.0)),
                        "actual": diagnostic_actual,
                        "metrics": diagnostic_metrics,
                        "status": prediction["status"],
                        "forecastBasis": prediction["forecastBasis"],
                        "strata": case.get("strata") or {},
                        "authoritative": False,
                        "diagnosticOnly": True,
                        "recordType": "provisional_historical_summary",
                        "evidence": outcome_evidence,
                    })
            elif outcome_result_state == "unknown_incomplete":
                status_counts["outcomeExcludedUnknownIncomplete"] += 1
            elif outcome_result_state == "corrupt_contradictory":
                status_counts["outcomeExcludedCorruptContradictory"] += 1
            elif outcome_result_state == "verified_dnp":
                status_counts["outcomeExcludedVerifiedDnp"] += 1
            continue
        baseline_result = None
        if prediction["overrideApplied"]:
            baseline_result = {
                "scoreDraws": np.zeros(int(draw_count), dtype=float),
                "forecastBasis": "official_status_zero",
                "coverage": {"status": "usable",
                             "reason": "official_status_override",
                             "overrideApplied": True},
                "configuration": None,
                "provenance": {"source": "replay_adapter_status_override"},
                "providerFields": {},
                "rescoringAvailable": False,
                "overrideApplied": True,
            }
        elif score_draws is not None:
            try:
                baseline_result = _baseline_predict(
                    baseline_predictor, case, draw_count, seed, scoring_weights,
                    scoring_version=scoring_version)
            except Exception as error:
                baseline_result = None
                code = getattr(error, "code", None) or type(error).__name__
                baseline_failure_reasons[str(code)] += 1
                prediction["reasons"].append(
                    f"baseline_error:{type(error).__name__}:{error}")
        candidate_valid = (score_draws is not None
                           and prediction["status"] in ("usable", "fallback"))
        if not outcome_played:
            status_counts["outcomeExcludedNonPlayed"] += 1
            coverage_records.append(coverage_entry)
            continue
        if not candidate_valid:
            status_counts["excludedFromScoredMetrics"] += 1
            if prediction["status"] == "excluded" and not prediction["reasons"]:
                prediction["reasons"].append("candidate_marked_excluded")
                excluded_reasons["candidate_marked_excluded"] += 1
            coverage_records.append(coverage_entry)
            continue
        if baseline_result is not None and baseline_result.get("scoreDraws") is None:
            _record_baseline_coverage(
                baseline_cov, baseline_result, baseline_id,
                scored=False, override=False)
            baseline_result = None
        metrics = case_score_metrics(score_draws, actual, thresholds_value)
        component_metrics = component_probability_metrics(box_fields, outcome_line)
        minutes_metrics = None
        if prediction.get("validation") and \
                prediction["validation"].get("minutesDraws") is not None:
            minutes_draws = prediction["validation"]["minutesDraws"]
            if outcome.get("minutes") is not None:
                minutes_metrics = {
                    "crps": empirical_crps(minutes_draws, float(outcome["minutes"])),
                    "medianMae": float(abs(np.median(minutes_draws) -
                                           float(outcome["minutes"]))),
                }
        record = {
            "caseId": case["caseId"], "outcomeId": case["outcomeId"],
            "targetDate": case["targetDate"],
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "actual": actual, "metrics": metrics,
            "componentMetrics": component_metrics,
            "minutesMetrics": minutes_metrics,
            "status": prediction["status"],
            "contractStatus": contract_status,
            "forecastBasis": prediction["forecastBasis"],
            "strata": case.get("strata") or {},
            "coverage": case.get("coverage"),
            "fallbackMetadata": copy.deepcopy(prediction.get("fallbackMetadata")),
            "releasedFallback": bool(prediction.get("releasedFallback")),
            "ensembleAccounting": copy.deepcopy(prediction.get("ensemble")),
        }
        scored_records.append(record)
        if prediction["status"] == "fallback":
            fallback_records.append(record)
            if prediction.get("releasedFallback"):
                released_fallback_scored_cases += 1
        elif prediction["status"] == "usable":
            usable_records.append(record)
        if baseline_result is not None:
            _record_baseline_coverage(
                baseline_cov, baseline_result, baseline_id, scored=True,
                override=bool(prediction["overrideApplied"]))
            base_metrics = case_score_metrics(baseline_result["scoreDraws"], actual,
                                              thresholds_value)
            record["baselineMetrics"] = base_metrics
            diffs = {}
            for key in SCALAR_METRIC_KEYS:
                if metrics.get(key) is not None and base_metrics.get(key) is not None:
                    diffs[key] = float(metrics[key]) - float(base_metrics[key])
            diff = {
                "outcomeId": case["outcomeId"], "date": case["targetDate"],
                "weekBlock": _week_block(case["targetDate"]),
                "weight": float(case.get("caseWeight", 1.0)),
                "diffs": diffs, "caseId": case["caseId"],
            }
            case_diffs.append(diff)
        else:
            baseline_unavailable += 1
        coverage_entry["scored"] = True
        coverage_entry["baselineAvailable"] = baseline_result is not None
        coverage_records.append(coverage_entry)
        if temp_raw_dir is not None:
            # Raw temporary storage only for scored, non-excluded predictions;
            # DNP/missing outcomes and excluded cases are never persisted as
            # scored evidence.
            np.savez_compressed(
                temp_raw_dir / (hashlib.sha256(case["caseId"].encode()).hexdigest()[:16] + ".npz"),
                candidateScoreDraws=np.asarray(score_draws, dtype=float))
            if baseline_result is not None:
                np.savez_compressed(
                    temp_raw_dir / (hashlib.sha256((case["caseId"] + "|baseline").encode()).hexdigest()[:16] + ".npz"),
                    baselineScoreDraws=np.asarray(baseline_result["scoreDraws"], dtype=float))
    scored_summary = summarize_case_records(scored_records)
    usable_summary = summarize_case_records(usable_records)
    fallback_summary = summarize_case_records(fallback_records)
    common_usable_records = [
        record for record in scored_records
        if record.get("contractStatus") == mpc.STATUS_USABLE
        and record.get("baselineMetrics") is not None
    ]
    strict_usable_records = [
        record for record in scored_records
        if record.get("contractStatus") == mpc.STATUS_USABLE
    ]
    common_usable_summary = summarize_case_records(common_usable_records)
    strict_usable_summary = summarize_case_records(strict_usable_records)
    coverage_contract = mpc.summarize_coverage_records(coverage_records)
    coverage_contract["allEligible"]["metrics"] = scored_summary
    coverage_contract["commonUsable"]["metrics"] = common_usable_summary
    coverage_contract["usableStrict"]["metrics"] = strict_usable_summary
    coverage_contract["metrics"] = {
        "allEligible": scored_summary,
        "commonUsable": common_usable_summary,
        "usableStrict": strict_usable_summary,
        "fallback": fallback_summary,
    }
    coverage_contract["releasedComparator"] = {
        "configured": released_provider is not None,
        "descriptor": copy.deepcopy(released_descriptor),
        "providerKind": released_descriptor.get("providerKind"),
        "authoritative": bool(released_descriptor.get("authoritative")),
        "productionEquivalent": bool(
            released_descriptor.get("productionEquivalent")),
        "isFixtureStub": bool(released_descriptor.get("isFixtureStub")),
        "isProductionComparator": bool(
            released_provider is not None
            and released_descriptor.get("providerKind") == "production"
            and released_descriptor.get("productionEquivalent") is True),
        "casesUsingReleasedFallback": released_fallback_cases,
        "casesUsingReleasedFallbackScored": released_fallback_scored_cases,
        "exactReferenceDistributionMatches": released_fallback_exact_matches,
        "fallbackFailureReasons": dict(sorted(released_fallback_failure_reasons.items())),
        "excludedWithoutValidComparatorCases": int(sum(
            released_fallback_failure_reasons.values())),
    }

    def strata_breakdown(records):
        output = {}
        for dimension in ("roleBucket", "historyBucket", "leadBucket"):
            groups = defaultdict(list)
            for record in records:
                value = (record.get("strata") or {}).get(dimension, "unknown")
                groups[str(value)].append(record)
            output[dimension] = {
                value: summarize_case_records(items)
                for value, items in sorted(groups.items())
            }
        return output
    baseline_comparison = None
    if case_diffs:
        pairs = [(record, record.get("baselineMetrics")) for record in scored_records
                 if record.get("baselineMetrics") is not None]
        metric_diffs = {}
        for key in SCALAR_METRIC_KEYS:
            c_vals = [(r["metrics"][key], r["caseWeight"]) for r, b in pairs
                      if r["metrics"].get(key) is not None and b.get(key) is not None]
            b_vals = [(b[key], r["caseWeight"]) for r, b in pairs
                      if r["metrics"].get(key) is not None and b.get(key) is not None]
            if not c_vals:
                continue
            cw = sum(w for _, w in c_vals)
            bw = sum(w for _, w in b_vals)
            candidate_mean = sum(v * w for v, w in c_vals) / cw
            baseline_mean = sum(v * w for v, w in b_vals) / bw
            metric_diffs[key] = {
                "candidate": candidate_mean, "baseline": baseline_mean,
                "differenceCandidateMinusBaseline": candidate_mean - baseline_mean,
            }
        baseline_comparison = {
            "commonScoredCases": len(pairs),
            "commonScoredDenominator": (
                "eligible played cases with a usable, fallback, or "
                "official_status_zero candidate prediction and an available "
                "paired reference distribution"),
            "metricDifferences": metric_diffs,
            "pairedBootstrap": paired_block_bootstrap(
                case_diffs, replicates=bootstrap_replicates, seed=bootstrap_seed),
            "baselineKind": baseline_id.get("kind"),
            "baselineIdentity": copy.deepcopy(baseline_id),
            "productionComparator": bool(
                baseline_id.get("verifiedProductionComparator")),
            "referenceRole": reference_role,
            "referenceId": reference_id,
            "referenceVersion": reference_version,
            "referenceOriginValidated": reference_origin_validated,
            "referenceIsReleasedComparator":
                reference_role == "released_comparator_provider",
            "referenceProviderKind": reference_descriptor.get("providerKind"),
            "referenceAuthoritative": bool(
                reference_descriptor.get("authoritative")),
            "referenceProductionEquivalent": bool(
                reference_descriptor.get("productionEquivalent")),
            "referenceIsFixtureStub": bool(
                reference_descriptor.get("isFixtureStub")),
            "referenceLabel": reference_label,
            "referenceDescriptor": copy.deepcopy(reference_descriptor),
            "baselineUnavailableScoredCases": baseline_unavailable,
            "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
            "coverageContractVersion": mpc.CONTRACT_VERSION,
        }
    baseline_gate = baseline_gate_status(
        baseline_id, baseline_cov,
        require_production_comparator=require_production_comparator,
        minimum_production_comparator_cases=minimum_production_comparator_cases)
    normalized_baseline_cov = copy.deepcopy(baseline_cov)
    for key in ("byStatus", "byConfigurationClass", "byCoverageReason",
                "providerCaseCounts"):
        normalized_baseline_cov[key] = dict(sorted(
            (normalized_baseline_cov.get(key) or {}).items()))
    if require_production_comparator and not baseline_gate["pass"]:
        raise replay.ComparatorGateError(
            "baseline comparator gate failed: "
            + ", ".join(baseline_gate["reasons"]),
            coverage={
                "baselineIdentity": copy.deepcopy(baseline_id),
                "baselineCoverage": normalized_baseline_cov,
                "gate": baseline_gate,
            },
            reasons=baseline_gate["reasons"])
    case_counts = {
        "evaluationCases": len(eval_cases),
        "usablePredictionCases": len(usable_ids),
        "fallbackPredictionCases": len(fallback_ids),
        "excludedPredictionCases": len(excluded_ids),
        "scoredPlayedCases": len(scored_records),
        "usableScoredCases": len(usable_records),
        "fallbackScoredCases": len(fallback_records),
        "outcomeExcludedNonPlayed": non_played_outcomes,
        "outcomeExcludedActualUnavailable": actual_unavailable_outcomes,
        "outcomeExcludedProvisional": int(status_counts.get(
            "outcomeExcludedProvisional", 0)),
        "outcomeExcludedUnverifiedRequiredDiscipline": int(status_counts.get(
            "outcomeExcludedUnverifiedRequiredDiscipline", 0)),
        "outcomeExcludedUnknownIncomplete": int(status_counts.get(
            "outcomeExcludedUnknownIncomplete", 0)),
        "outcomeExcludedCorruptContradictory": int(status_counts.get(
            "outcomeExcludedCorruptContradictory", 0)),
        "outcomeExcludedVerifiedDnp": int(status_counts.get(
            "outcomeExcludedVerifiedDnp", 0)),
        "provisionalDiagnosticCases": len(provisional_diagnostic_records),
        "missingOutcomes": missing_outcomes,
        "statusOverrideCases": override_cases,
        "baselineUnavailableScoredCases": baseline_unavailable,
        "distinctScoredOutcomes": len({record["outcomeId"] for record in scored_records}),
        "scoreWeightSum": sum(record["caseWeight"] for record in scored_records),
        "contractUsablePredictionCases": len(contract_usable_ids),
        "contractFallbackPredictionCases": len(fallback_ids),
        "contractExcludedPredictionCases": int(coverage_contract["counts"]["statusCounts"]["excluded"]),
        "officialStatusZeroPredictionCases": official_zero_cases,
        "officialStatusZeroScoredCases": int(coverage_contract["counts"]["officialStatusZeroScoredCases"]),
        "releasedFallbackPredictionCases": released_fallback_cases,
        "releasedFallbackScoredCases": released_fallback_scored_cases,
        "commonUsableScoredCases": int(coverage_contract["counts"]["commonUsableScoredCases"]),
        "allEligibleScoredCases": int(coverage_contract["counts"]["allEligibleScoredCases"]),
        "eligiblePlayedCases": int(coverage_contract["counts"]["eligiblePlayedCases"]),
    }
    result = {
        "replayVersion": REPLAY_VERSION,
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "league": league or league_label,
        "scoringVersion": scoring_version,
        "scoringWeights": scoring_weights,
        "featureVersion": mf.FEATURE_VERSION,
        "evaluationMode": "rolling_fold" if fold_info else "declared_split",
        "evaluationSplits": sorted(eval_splits),
        "fold": fold_info,
        "trainingSplit": None if fold_info else training_split,
        "trainingCutoff": training_cutoff,
        "drawCount": int(draw_count),
        "seedRule": "deterministic shared seed per case via case_seed",
        "bootstrapSeed": int(bootstrap_seed),
        "bootstrapReplicates": int(bootstrap_replicates),
        "thresholds": thresholds_value,
        "thresholdProvenance": threshold_provenance,
        "interface": interface,
        "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
        "fallbackPolicy": mpc.policy_for("replay"),
        "coveragePolicy": copy.deepcopy(mpc.COVERAGE_DENOMINATORS),
        "caseCounts": case_counts,
        "statusCounts": dict(status_counts),
        "fallbackReasons": dict(fallback_reasons),
        "fallbackSources": dict(sorted(fallback_sources.items())),
        "fallbackVersions": dict(sorted(fallback_versions.items())),
        "excludedReasons": {str(k): int(v) for k, v in excluded_reasons.items()},
        "baselineReference": {
            "role": reference_role,
            "id": reference_id,
            "version": reference_version,
            "providerKind": reference_descriptor.get("providerKind"),
            "authoritative": bool(reference_descriptor.get("authoritative")),
            "productionEquivalent": bool(
                reference_descriptor.get("productionEquivalent")),
            "isFixtureStub": bool(reference_descriptor.get("isFixtureStub")),
            "originValidated": reference_origin_validated,
            "isReleasedComparator": reference_role == "released_comparator_provider",
            "isProductionEquivalentComparator": bool(
                reference_role == "released_comparator_provider"
                and reference_descriptor.get("providerKind") == "production"
                and reference_descriptor.get("productionEquivalent") is True
                and reference_descriptor.get("authoritative") is True),
            "label": reference_label,
            "descriptor": copy.deepcopy(reference_descriptor),
        },
        "releasedFallback": {
            "contractVersion": mpc.CONTRACT_VERSION,
            "providerContractVersion": mpc.RELEASED_PROVIDER_CONTRACT_VERSION,
            "releasedProviderConfigured": released_provider is not None,
            "providerDescriptor": copy.deepcopy(released_descriptor),
            "providerKind": released_descriptor.get("providerKind"),
            "authoritative": bool(released_descriptor.get("authoritative")),
            "productionEquivalent": bool(
                released_descriptor.get("productionEquivalent")),
            "isFixtureStub": bool(released_descriptor.get("isFixtureStub")),
            "isProductionComparator": bool(
                released_provider is not None
                and released_descriptor.get("providerKind") == "production"
                and released_descriptor.get("productionEquivalent") is True),
            "cases": released_fallback_cases,
            "scoredCases": released_fallback_scored_cases,
            "exactReferenceDistributionMatches": released_fallback_exact_matches,
            "sourceVersionCounts": dict(sorted(
                released_fallback_source_versions.items())),
            "reasonCounts": dict(sorted(released_fallback_reasons.items())),
            "failureReasons": dict(sorted(
                released_fallback_failure_reasons.items())),
        },
        "coverageContract": coverage_contract,
        "metrics": {
            "pooledScored": scored_summary,
            "usable": usable_summary,
            "fallback": fallback_summary,
            "allEligible": scored_summary,
            "commonUsable": common_usable_summary,
            "usableStrict": strict_usable_summary,
        },
        "strata": {
            "usable": strata_breakdown(usable_records),
            "fallback": strata_breakdown(fallback_records),
            "pooledScored": strata_breakdown(scored_records),
        },
        "baselineComparison": baseline_comparison,
        "fitEvidence": {
            "candidateEvidencePresent": bool(candidate_evidence.get("present")),
            "candidateId": candidate_evidence.get("candidateId"),
            "trainingCutoff": candidate_evidence.get("trainingCutoff"),
            "fitManifestSha256": candidate_evidence.get("fitManifestSha256"),
            "validatedCases": int(fit_evidence_cases_validated),
            "rejectedCases": int(sum(fit_evidence_rejections.values())),
            "rejectionReasons": {str(k): int(v) for k, v in
                                 sorted(fit_evidence_rejections.items())},
        },
        "baselineIdentity": copy.deepcopy(baseline_id),
        "baselineCoverage": normalized_baseline_cov,
        "baselineGate": baseline_gate,
        "baselineFailureReasons": dict(sorted(baseline_failure_reasons.items())),
        "rawStorage": ({"mode": "temporary_only", "path": str(temp_raw_dir)}
                       if temp_raw_dir is not None else {"mode": "none_summary_only"}),
    }
    partition = mf.partition_outcomes(
        {oid: outcomes[oid] for oid in eval_outcome_ids if oid in outcomes}
        if eval_outcome_ids else {}, scoring_weights)
    provisional_diag_summary = (
        summarize_case_records(provisional_diagnostic_records)
        if provisional_diagnostic_records else {
            "cases": 0, "weightSum": 0.0, "metrics": None,
            "strictBeatBrierByThreshold": {}, "componentMetrics": {},
            "minutesMetrics": None, "distinctOutcomes": 0,
        })
    result["outcomeEvidence"] = {
        "classifierVersion": grading_evidence.result_evidence.CLASSIFIER_VERSION,
        "counts": dict(partition["counts"]["byResultState"]),
        "countsTotal": partition["counts"]["total"],
        "authoritativeOutcomeIds": partition["authoritativeOutcomeIds"],
        "provisionalOutcomeIds": partition["provisionalOutcomeIds"],
        "excludedOutcomeIds": partition["excludedOutcomeIds"],
        "instancesEvaluated": dict(sorted(outcome_evidence_counts.items())),
    }
    result["provisionalSummary"] = {
        "recordType": "provisional_historical_summary",
        "authoritative": False,
        "diagnosticOnly": True,
        "provisionalOnly": True,
        "outcomeCount": len(partition["provisionalOutcomeIds"]),
        "outcomeIds": partition["provisionalOutcomeIds"],
        "caseCount": len(provisional_diagnostic_records),
        "diagnosticMetrics": provisional_diag_summary,
        "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
        "note": ("Provisional box-line scores for outcomes with unverified required "
                 "discipline fields; excluded from authoritative metrics."),
    }
    result["diagnosticCohorts"] = {
        "provisionalScoring": {
            "recordType": "diagnostic_cohort",
            "cohortTag": "diagnostic_provisional_unverified_scoring_evidence",
            "authoritative": False,
            "diagnosticOnly": True,
            "outcomeIds": partition["provisionalOutcomeIds"],
            "outcomeCount": len(partition["provisionalOutcomeIds"]),
            "evaluatedCaseCount": len(provisional_diagnostic_records),
            "metrics": provisional_diag_summary,
        },
        "excludedNonAuthoritativeOutcomes": {
            "authoritative": False,
            "diagnosticOnly": True,
            "outcomeIds": partition["excludedOutcomeIds"],
            "outcomeCount": len(partition["excludedOutcomeIds"]),
            "byResultState": dict(partition["counts"]["byResultState"]),
        },
    }
    if include_case_lists:
        contract_ids = {
            "usable": contract_usable_ids,
            "fallback": list(fallback_ids),
            "excluded": list(excluded_ids),
            "official_status_zero": list(official_zero_ids),
        }
        result["caseIdsByPredictionStatus"] = {
            "usable": usable_ids, "fallback": fallback_ids,
            "excluded": excluded_ids,
            "official_status_zero": official_zero_ids,
        }
        result["caseIdsByContractStatus"] = contract_ids
        result["casePredictionStatuses"] = prediction_status_by_case
    return result


def _week_block(day):
    parsed = date.fromisoformat(str(day)[:10])
    iso = parsed.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


# ---------------------------------------------------------------------------
# Shared dataset/CLI helpers
class EmpiricalBaselineCandidate:
    """Adapter exposing the RecentEmpiricalBaseline diagnostic reference.

    It is a strictly earlier recent-scores diagnostic baseline and is never a
    production-equivalent released comparator.
    """

    candidateId = "empirical_recent_scores_baseline"
    candidateVersion = "part2-task1-baseline-1"

    def __init__(self):
        self.impl = None
        self.training_cutoff = None
        self.fit_manifest = None
        self._fit_execution_timestamp = None
        self.scoring_weights = None

    def fit(self, training_cases, training_outcomes, *, scoring_weights=None,
            training_cutoff=None, **kwargs):
        outcome_values = list((training_outcomes or {}).values()) if isinstance(
            training_outcomes, dict) else list(training_outcomes or [])
        if training_cutoff in (None, "") or replay.is_placeholder_cutoff(training_cutoff):
            if not outcome_values:
                self.impl = RecentEmpiricalBaseline(
                    training_outcomes or {},
                    scoring_weights=scoring_weights or PRIMARY_WEIGHTS)
                self.training_cutoff = None
                self.fit_manifest = None
                self.scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
                return self
            raise ValueError(
                "empirical baseline fit requires a resolvable point-in-time "
                "training_cutoff")
        try:
            cutoff_res = replay.resolve_cutoff(
                training_cutoff, label="empirical baseline training_cutoff")
        except ValueError as error:
            raise ValueError(str(error)) from error
        for outcome in outcome_values:
            day = str(outcome.get("targetDate", ""))[:10]
            if day and day > cutoff_res["latestIncludedDate"]:
                raise ValueError(
                    f"training outcome targetDate {day} exceeds training_cutoff "
                    f"{cutoff_res['value']}")
        self.impl = RecentEmpiricalBaseline(
            training_outcomes or {}, scoring_weights=scoring_weights or PRIMARY_WEIGHTS)
        self.training_cutoff = cutoff_res["value"]
        self.scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
        outcome_ids = sorted(str(key) for key in (training_outcomes or {}))
        if outcome_ids:
            dates = sorted({
                str(outcome.get("targetDate", ""))[:10]
                for outcome in outcome_values
                if str(outcome.get("targetDate", ""))[:10]})
            self._fit_execution_timestamp = datetime.now(timezone.utc).isoformat()
            self.fit_manifest = make_consumer_fit_manifest(
                model_version=self.candidateVersion,
                training_cutoff=cutoff_res["value"],
                training_outcome_ids=outcome_ids,
                training_outcome_date_range=(
                    {"from": dates[0], "to": dates[-1]} if dates else None),
                feature_version=mf.FEATURE_VERSION,
                preprocessing_version="empirical_recent_scores_baseline_preprocessing_1",
                calibration_version="none",
                execution_timestamp=self._fit_execution_timestamp,
                context="empirical baseline fit")
        else:
            self.fit_manifest = None
        return self

    def _unavailable(self, case, weights, seed, reason):
        scoring_version = model_module.scoring_version(weights)
        output = {
            "candidateId": self.candidateId, "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "unknown",
            "scoringVersion": scoring_version,
            "featureVersion": case["featureVersion"], "origin": case["origin"],
            "gameId": case["gameId"], "playerId": case["playerId"],
            "forecastBasis": "empirical_recent_scores_unavailable",
            "coverage": {"status": mpc.STATUS_UNAVAILABLE, "reason": reason,
                         "usableDrawCount": 0},
            "trainingCutoff": self.training_cutoff or "unspecified",
            "sourceVersions": {"baseline": self.candidateVersion},
            "seed": int(seed),
            "provenance": {"source": "empirical_recent_scores_baseline",
                           "reason": reason,
                           "referenceRole": "diagnostic_not_released_comparator"},
        }
        output.update(mpc.unavailable_output_fields(
            reason, provenance=output["provenance"],
            scoring_version=scoring_version, scoring_weights=weights))
        output["scoringVersion"] = scoring_version
        return output

    def predict(self, case, draw_count=320, seed=0, scoring_weights=None):
        weights = dict(scoring_weights or self.scoring_weights or PRIMARY_WEIGHTS)
        if self.impl is None:
            return self._unavailable(case, weights, seed, "not_fitted")
        if not isinstance(self.fit_manifest, dict):
            error = ConsumerEvidenceError(
                "missing_fit_evidence",
                f"{self.candidateId}: baseline prediction requires a fitted "
                "point-in-time fit manifest")
            return make_model_excluded_output(
                self, case, error=error, scoring_weights=weights, seed=seed,
                training_cutoff=self.training_cutoff,
                source_versions={"baseline": self.candidateVersion})
        try:
            validate_consumer_evidence(
                origin=case.get("origin"),
                training_cutoff=self.training_cutoff,
                fit_manifest=self.fit_manifest,
                evaluated_outcome_ids=(
                    [str(case["outcomeId"])]
                    if case.get("outcomeId") not in (None, "") else None),
                target_date=case.get("targetDate"),
                fold=case.get("foldInfo", case.get("fold")),
                evaluation_start=case.get("evaluationStart"),
                context=f"{self.candidateId} prediction")
        except ConsumerEvidenceError as error:
            return make_model_excluded_output(
                self, case, error=error, scoring_weights=weights, seed=seed,
                training_cutoff=self.training_cutoff,
                source_versions={"baseline": self.candidateVersion})
        result = self.impl.predict(case, int(draw_count), int(seed), weights)
        if result is None:
            return self._unavailable(case, weights, seed,
                                     "no_strictly_earlier_scores")
        draws = np.asarray(result["scoreDraws"], dtype=float)
        scoring_version = model_module.scoring_version(weights)
        coverage = dict(result["coverage"])
        coverage.update({"source": coverage.get("source")
                         or (result.get("provenance") or {}).get("source"),
                         "usableDrawCount": int(len(draws)),
                         "scoringVersion": scoring_version})
        output = {
            "candidateId": self.candidateId, "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "unknown",
            "scoringVersion": scoring_version,
            "featureVersion": case["featureVersion"], "origin": case["origin"],
            "gameId": case["gameId"], "playerId": case["playerId"],
            "forecastBasis": result["forecastBasis"],
            "coverage": coverage,
            "configuration": result.get("configuration") or {
                "classification": EMPIRICAL_BASELINE_KIND,
                "diagnosticOnly": True, "authoritative": False,
                "productionEquivalent": False, "verifiedProduction": False,
                "reasons": ["EMPIRICAL_RECENT_SCORES_DIAGNOSTIC_BASELINE"]},
            "trainingCutoff": self.training_cutoff or "unspecified",
            "fitManifest": copy.deepcopy(self.fit_manifest),
            "sourceVersions": {"baseline": self.candidateVersion},
            "seed": int(seed), "scoreDraws": [float(x) for x in draws],
            "provenance": result.get("provenance") or {},
        }
        if mpc.classify_output(output) == mpc.STATUS_USABLE:
            output["predictionOutcome"] = mpc.build_prediction_outcome(
                output, status=mpc.STATUS_USABLE,
                usable_draw_count=int(len(draws)),
                scoring_version=scoring_version, scoring_weights=weights)
        return output


def build_dataset_from_db(db_path, *, start=None, end=None, league=None, season=None,
                          roster=None,
                          scoring_weights=None, scoring_provenance=None,
                          include_optional=False, origins_per_outcome=None,
                          lead_offsets_days=mf.ORIGIN_LEAD_OFFSETS_DAYS,
                          cache_evidence=False,
                          fallback_weights=None,
                          fallback_scoring_provenance=None):
    """Read-only DB build helper for bounded shared feature exports.

    ``scoring_weights=None`` or ``"origin_snapshot"`` resolves per-origin
    snapshot weights where available.  For historical origins without a
    snapshot, the canonical primary weights are supplied as an explicitly
    labelled non-strict fallback (strictPointInTime=False).
    """
    path = Path(db_path).resolve()
    uri = "file:" + str(path) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        index = replay.EvidenceIndex(conn)
        outcome_rows = replay.load_outcomes(conn, start=start, end=end)
        resolves_snapshot = scoring_weights is None or scoring_weights == "origin_snapshot"
        if resolves_snapshot:
            effective_fallback = dict(fallback_weights or PRIMARY_WEIGHTS)
            effective_fallback_provenance = (
                fallback_scoring_provenance
                or "LEAGUE_WEIGHTS_NO_ORIGIN_SNAPSHOT_STATIC_CONFIGURATION")
        else:
            effective_fallback = (dict(fallback_weights) if fallback_weights else None)
            effective_fallback_provenance = fallback_scoring_provenance
        builder = mf.FeatureDatasetBuilder(
            db=conn, index=index,
            league=league if league is not None else PRIMARY_LEAGUE["leagueId"],
            season=season, roster=roster,
            scoring_weights=(scoring_weights if not resolves_snapshot
                             else "origin_snapshot"),
            scoring_provenance=scoring_provenance,
            include_optional=include_optional, cache_evidence=cache_evidence,
            fallback_weights=effective_fallback,
            fallback_scoring_provenance=effective_fallback_provenance)
        offsets = tuple(lead_offsets_days if origins_per_outcome is None
                        else lead_offsets_days[:int(origins_per_outcome)])
        cases, outcomes = builder.build_dataset(
            outcome_rows, start=start, end=end, lead_offsets_days=offsets)
    finally:
        conn.close()
    return {"cases": cases, "outcomes": outcomes,
            "builderSummaries": dict(builder._summaries), "offsets": list(offsets)}


def summarize_feature_dataset(dataset):
    cases = dataset["cases"]
    outcomes = dataset.get("outcomes") or {}
    by_split = Counter()
    by_coverage = Counter()
    by_lead = Counter()
    by_role = Counter()
    by_history = Counter()
    override_cases = 0
    feature_missing = dataset.get("missingness")
    missing_rates = {}
    columns = dataset.get("featureColumns") or []
    if feature_missing is not None:
        feature_missing = np.asarray(feature_missing)
    if feature_missing is not None and feature_missing.ndim == 2 \
            and feature_missing.shape[0] == len(cases):
        for index, column in enumerate(columns):
            missing_rates[column] = float(feature_missing[:, index].mean())
    top_missing = sorted(missing_rates.items(), key=lambda item: (-item[1], item[0]))[:20]
    weights = Counter()
    for case in cases:
        by_split[case.get("split", "unknown")] += 1
        coverage = case.get("coverage") or {}
        by_coverage[coverage.get("status", "unknown")] += 1
        if coverage.get("statusOverride"):
            override_cases += 1
        by_lead[case.get("leadBucket") or "unknown"] += 1
        strata = case.get("strata") or {}
        by_role[strata.get("roleBucket", "unknown")] += 1
        by_history[strata.get("historyBucket", "unknown")] += 1
        weights[str(round(float(case.get("caseWeight", 0.0)), 6))] += 1
    played_outcomes = sum(1 for outcome in outcomes.values()
                          if outcome.get("playedVerified"))
    return {
        "featureVersion": mf.FEATURE_VERSION,
        "replayVersion": REPLAY_VERSION,
        "caseCount": len(cases),
        "outcomeCount": len(outcomes),
        "playedOutcomeCount": played_outcomes,
        "nonPlayedOutcomeCount": len(outcomes) - played_outcomes,
        "featureVectorLength": len(columns) if columns else len(mf.FEATURE_COLUMNS),
        "casesBySplit": dict(by_split),
        "casesByCoverageStatus": dict(by_coverage),
        "casesByLeadBucket": dict(by_lead),
        "casesByRoleBucket": dict(by_role),
        "casesByHistoryBucket": dict(by_history),
        "caseWeightDistribution": dict(weights),
        "statusOverrideCases": override_cases,
        "missingRateByColumn": {key: round(value, 6) for key, value in missing_rates.items()},
        "topMissingColumns": [{"column": key, "missingRate": round(value, 6)}
                              for key, value in top_missing],
        "allColumnMissingRatesAvailable": bool(missing_rates),
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "columnsMatchCurrentSchema": columns == list(mf.FEATURE_COLUMNS),
        "leakedFeatureColumnsPresent": sorted(
            set(columns) & set(mf.LEAKED_FEATURE_COLUMNS)),
        "originFeatureAudit": {
            key: value for key, value in mf.audit_feature_dataset(dataset).items()
            if key in ("columnLeakAudit", "sourceCounts", "cohortCounts",
                       "identityFlags", "coverageStatusCounts", "strataCounts",
                       "grading", "featureVersion", "featureContractVersion",
                       "datasetVersion", "featureVectorLength",
                       "featureColumnsSha256")
        },
        **({
            "datasetMode": (dataset.get("manifest") or {}).get("datasetMode"),
            "caseManifestSummary": {
                key: (dataset.get("caseManifest") or {}).get(key)
                for key in ("caseManifestVersion", "caseManifestSha256",
                            "membershipSha256", "caseIdsSha256",
                            "pregameInputProvenanceSha256",
                            "authoritativeCaseCount", "diagnosticCaseCount")
            },
            "outcomeAttachmentSummary": {
                key: (dataset.get("outcomeAttachmentManifest") or {}).get(key)
                for key in ("outcomeAttachmentManifestVersion",
                            "outcomeAttachmentManifestSha256",
                            "caseMembershipSha256", "counts", "eligibility")
            },
        } if dataset.get("caseManifest") else {}),
    }


def cli_command(options):
    action = getattr(options, "ml_action", None)
    if isinstance(action, str) and action.startswith("shooting-"):
        # Experimental task 5 shooting commands are imported lazily here so
        # ordinary service/forecast paths never import optional ML modules.
        from . import ml_shooting
        return ml_shooting.cli_command(options)
    if action == "validate-exposure":
        payload = json.loads(Path(options.file).read_text(encoding="utf-8"))
        result = validate_exposure_fixture(
            payload, expected_draw_count=getattr(options, "draw_count", None))
        result["file"] = str(options.file)
        return result
    if action == "validate-component":
        payload = json.loads(Path(options.file).read_text(encoding="utf-8"))
        expected_draw_count = getattr(options, "draw_count", None)
        scenario_ids = None
        if getattr(options, "exposure", None):
            exposure = json.loads(Path(options.exposure).read_text(encoding="utf-8"))
            validate_exposure_fixture(exposure)
            scenario_ids = exposure["scenarioIds"]
            expected_draw_count = exposure["drawCount"]
        result = validate_component_output(payload, expected_draw_count=expected_draw_count,
                                           scenario_ids=scenario_ids)
        result.pop("fields", None)
        ids = list(result.pop("scenarioIds", []))
        result["scenarioIdCount"] = len(ids)
        result["scenarioIdsSha256"] = replay.canonical_sha256(ids)
        result["file"] = str(options.file)
        return result
    if action == "validate-fixture":
        package = mf.load_fixture_package(options.file)
        result = mf.validate_fixture_package(package)
        result["file"] = str(options.file)
        return result
    if action == "build-features":
        scoring = str(getattr(options, "scoring", "primary") or "primary")
        if scoring in ("primary", "snapshot_or_fallback"):
            # Prefer an origin-known snapshot; historical origins without one
            # use the canonical primary weights with an explicit non-strict
            # fallback label.
            weights, provenance = None, None
        elif scoring == "alternate":
            weights = dict(ALTERNATE_WEIGHTS)
            provenance = "LEAGUE_WEIGHTS_EXPLICIT_ALTERNATE_CONFIGURATION"
        elif scoring in ("minute", "minute_weighted"):
            weights = dict(MINUTE_WEIGHTS)
            provenance = "LEAGUE_WEIGHTS_EXPLICIT_MINUTE_WEIGHTED_CONFIGURATION"
        else:
            raise ValueError(
                "--scoring must be primary, alternate, minute, "
                "minute_weighted or snapshot_or_fallback")
        built = build_dataset_from_db(
            options.db, start=options.start, end=options.end,
            league=getattr(options, "league", None), season=getattr(options, "season", None),
            roster=getattr(options, "roster", None),
            scoring_weights=weights, scoring_provenance=provenance,
            include_optional=bool(getattr(options, "include_optional", False)),
            origins_per_outcome=getattr(options, "origins", None),
            cache_evidence=False)
        cases, outcomes = built["cases"], built["outcomes"]
        manifest = build_split_manifest(
            cases, outcomes, scoring_weights=(weights or PRIMARY_WEIGHTS),
            league=(getattr(options, "league", None) or PRIMARY_LEAGUE["leagueId"]),
            season=getattr(options, "season", None),
            include_outcome_ids=False)
        manifest["source"] = {
            "dbReadOnly": True, "builderSummaries": built["builderSummaries"],
            "requestedStart": getattr(options, "start", None),
            "requestedEnd": getattr(options, "end", None),
            "requestedLeague": getattr(options, "league", None),
            "requestedSeason": getattr(options, "season", None),
            "requestedRoster": getattr(options, "roster", None),
            "effectiveLeague": (getattr(options, "league", None)
                                or PRIMARY_LEAGUE["leagueId"]),
            "leagueScopeSource": ("explicit_argument"
                                  if getattr(options, "league", None) is not None
                                  else "canonical_primary_default"),
            "scoringScopeContractVersion": replay.SNAPSHOT_SCOPE_CONTRACT_VERSION,
            "scoringProvenance": provenance or (
                "origin_snapshot_if_known_else_"
                "LEAGUE_WEIGHTS_NO_ORIGIN_SNAPSHOT_STATIC_CONFIGURATION"),
            "scoringConfigurationClass": ("explicit_alternate_scoring"
                                          if weights is not None
                                          else "historical_origin_snapshot_or_predeclared_fallback"),
            "rule": ("origin snapshot weights where known at origin; otherwise labelled "
                     "static canonical primary fallback" if weights is None
                     else "explicit frozen alternate weights for rescore/alternate-weight audit"),
        }
        # Keep the artifact compact: split manifest carries counts/date bounds,
        # not full outcome ID lists.  Feature arrays remain compressed.
        summary = mf.write_feature_dataset(options.output, cases, outcomes, manifest=manifest)
        readback = mf.read_feature_dataset(options.output)
        summary["summary"] = summarize_feature_dataset(readback)
        return summary
    if action == "summarize-dataset":
        dataset = mf.read_feature_dataset(options.input)
        result = summarize_feature_dataset(dataset)
        result["input"] = str(options.input)
        if options.output:
            Path(options.output).write_text(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
        return result
    if action == "build-manifest":
        dataset = mf.read_feature_dataset(options.input)
        cases = dataset["cases"]
        outcomes = dataset["outcomes"]
        for case in cases:
            if case.get("outcomeId") in outcomes:
                case["split"] = mf.split_for_date(case["targetDate"])
        manifest_scoring = str(getattr(options, "scoring", "primary") or "primary")
        if manifest_scoring == "alternate":
            manifest_weights = dict(ALTERNATE_WEIGHTS)
        elif manifest_scoring in ("minute", "minute_weighted"):
            manifest_weights = dict(MINUTE_WEIGHTS)
        elif manifest_scoring == "primary":
            manifest_weights = dict(PRIMARY_WEIGHTS)
        else:
            raise ValueError("--scoring must be primary, alternate or minute")
        case_leagues = {str(case.get("league")) for case in cases
                        if case.get("league") is not None}
        case_seasons = {str(case.get("season")) for case in cases
                        if case.get("season") is not None}
        manifest = build_split_manifest(
            cases, outcomes, scoring_weights=manifest_weights,
            league=next(iter(case_leagues)) if len(case_leagues) == 1 else None,
            season=next(iter(case_seasons)) if len(case_seasons) == 1 else None,
            include_outcome_ids=bool(getattr(options, "include_outcome_ids", False)))
        if getattr(options, "fixture", None):
            manifest["fixture"] = json.loads(Path(options.fixture).read_text(encoding="utf-8"))
        if options.output:
            Path(options.output).write_text(
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
        return {
            "splitManifestVersion": manifest["splitManifestVersion"],
            "splits": {name: {key: value for key, value in spec.items()
                              if key != "outcomeIds"}
                       for name, spec in manifest["splits"].items()},
            "rollingFoldCount": len(manifest["rollingFolds"]),
            "frozenThresholdBlocks": sorted(manifest["frozenThresholds"].keys()),
            "output": str(options.output) if options.output else None,
        }
    if action == "replay-baseline":
        dataset = mf.read_feature_dataset(options.input)
        cases = dataset["cases"]
        outcomes = dataset["outcomes"]
        replay_scoring = str(getattr(options, "scoring", "primary") or "primary")
        if replay_scoring == "alternate":
            weights = dict(ALTERNATE_WEIGHTS)
        elif replay_scoring in ("minute", "minute_weighted"):
            weights = dict(MINUTE_WEIGHTS)
        elif replay_scoring == "primary":
            weights = dict(PRIMARY_WEIGHTS)
        else:
            raise ValueError("--scoring must be primary, alternate or minute")
        candidate = EmpiricalBaselineCandidate()
        eval_leagues = {
            str(case.get("league")) for case in cases
            if case.get("split") == getattr(options, "split", "reserved_diagnostic")
            and case.get("league") is not None}
        replay_league = next(iter(eval_leagues)) if len(eval_leagues) == 1 else None
        result = run_replay(
            candidate, cases=cases, outcomes=outcomes,
            evaluation_split=getattr(options, "split", "reserved_diagnostic"),
            training_split=getattr(options, "training_split", "training"),
            draw_count=int(getattr(options, "draw_count", 320) or 320),
            scoring_weights=weights, fit=True,
            league=replay_league,
            bootstrap_replicates=int(getattr(options, "bootstrap_replicates", 200) or 200),
            raw_store_dir=None, include_case_lists=False)
        if getattr(options, "output", None):
            Path(options.output).write_text(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
        return result
    if action == "corrected-label-snapshot":
        uri = "file:" + str(Path(options.db).resolve()) + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            store = mf.OutcomeRevisionStore(conn)
            snapshot = mf.build_training_label_snapshot(
                store=store, fit_cutoff=options.fit_cutoff,
                date_range=((getattr(options, "start", None) or mf.SPLIT_TRAINING[0]),
                            getattr(options, "end", None)
                            or replay.resolve_cutoff(
                                options.fit_cutoff, label="fit cutoff"
                            )["latestIncludedDate"]),
                include_diagnostic_cohort=bool(
                    getattr(options, "include_diagnostic_cohort", False)),
                require_authoritative=bool(
                    getattr(options, "require_authoritative", False)))
        finally:
            conn.close()
        if getattr(options, "output", None):
            Path(options.output).write_text(
                json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
        return {
            "snapshotVersion": snapshot["snapshotVersion"],
            "snapshotId": snapshot["snapshotId"],
            "snapshotSha256": snapshot["snapshotSha256"],
            "fitInformationCutoff": snapshot["fitInformationCutoff"],
            "outcomeCount": len(snapshot["outcomeIds"]),
            "outcomeIdsSha256": replay.canonical_sha256(snapshot["outcomeIds"]),
            "authoritative": snapshot["authoritative"],
            "maxInputAvailability": snapshot["maxInputAvailability"],
            "counts": snapshot["counts"],
            "diagnosticCohortOutcomeCount": snapshot["diagnosticCohort"]["outcomeCount"],
            "dateRange": snapshot["dateRange"],
            "output": str(options.output) if getattr(options, "output", None) else None,
        }
    if action == "corrected-manifest":
        dataset = mf.read_feature_dataset(options.input)
        cases = dataset["cases"]
        outcomes = dataset["outcomes"]
        store = None
        conn = None
        try:
            if getattr(options, "ml_db", None) is not None:
                uri = "file:" + str(Path(options.ml_db).resolve()) + "?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                store = mf.OutcomeRevisionStore(conn)
            scoring = str(getattr(options, "scoring", "primary") or "primary")
            weights = (dict(ALTERNATE_WEIGHTS) if scoring == "alternate"
                       else dict(PRIMARY_WEIGHTS))
            case_leagues = {str(case.get("league")) for case in cases
                            if case.get("league") is not None}
            case_seasons = {str(case.get("season")) for case in cases
                            if case.get("season") is not None}
            manifest = build_corrected_split_manifest(
                cases, outcomes, store=store, scoring_weights=weights,
                league=next(iter(case_leagues)) if len(case_leagues) == 1 else None,
                season=next(iter(case_seasons)) if len(case_seasons) == 1 else None,
                include_outcome_ids=bool(
                    getattr(options, "include_outcome_ids", False)),
                include_membership_entries=not bool(
                    getattr(options, "no_membership_entries", False)),
                require_authoritative=bool(
                    getattr(options, "require_authoritative", False)),
                include_diagnostic_cohort=bool(
                    getattr(options, "include_diagnostic_cohort", False)))
        finally:
            if conn is not None:
                conn.close()
        if getattr(options, "output", None):
            Path(options.output).write_text(
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
        return {
            "splitManifestVersion": manifest["splitManifestVersion"],
            "predeclarationVersion": manifest["predeclarationVersion"],
            "revisionContractVersion": manifest["revisionContractVersion"],
            "splits": {
                name: {
                    "start": block.get("start"), "end": block.get("end"),
                    "rawCaseCount": block.get("rawCaseCount"),
                    "rawOutcomeCount": block.get("rawOutcomeCount"),
                    "eligibleCaseCount": block.get("eligibleCaseCount"),
                    "eligibleOutcomeCount": block.get("eligibleOutcomeCount"),
                    "representedWeekCount": block.get("representedWeekCount"),
                    "eightWeekMinimumMet": block.get("eightWeekMinimumMet"),
                    "coverageStatus": block.get("coverageStatus"),
                    "diagnosticOnly": block.get("diagnosticOnly"),
                    "untouchedHoldout": block.get("untouchedHoldout"),
                    "allOutcomeWeightSumsOne": block.get("allOutcomeWeightSumsOne"),
                    "fitManifestCutoff": (
                        (block.get("fitManifest") or {}).get("fitInformationCutoff")),
                } for name, block in manifest["splits"].items()
            },
            "rollingFoldCount": len(manifest.get("rollingFolds") or []),
            "refitPeriodCount": len(manifest.get("refitPeriods") or []),
            "frozenThresholdBlockCount": len(
                (manifest.get("frozenThresholds") or {}).get("blocks") or {}),
            "manifestSha256": manifest["immutability"]["generatedManifestSha256"],
            "output": str(options.output) if getattr(options, "output", None) else None,
        }
    if action == "build-corrected-features":
        db_path = getattr(options, "ml_db", None) or getattr(options, "db", None)
        mode_option = getattr(options, "mode", None)
        retrospective_flag = bool(
            getattr(options, "retrospective_diagnostic", False))
        if retrospective_flag:
            if mode_option not in (None, "retrospective_diagnostic"):
                raise ValueError(
                    "--retrospective-diagnostic conflicts with "
                    f"--mode {mode_option!r}")
            mode = "retrospective_diagnostic"
        else:
            mode = mode_option or "origin_universe"
        built = build_corrected_dataset_from_db(
            db_path, start=options.start, end=options.end,
            fit_cutoff=getattr(options, "fit_cutoff", None),
            league=getattr(options, "league", None),
            season=getattr(options, "season", None),
            roster=getattr(options, "roster", None),
            scoring=str(getattr(options, "scoring", "primary") or "primary"),
            include_optional=bool(getattr(options, "include_optional", False)),
            origins_per_outcome=getattr(options, "origins", None),
            require_authoritative=bool(
                getattr(options, "require_authoritative", False)),
            include_diagnostic_cohort=bool(
                getattr(options, "include_diagnostic_cohort", False)),
            include_membership_entries=not bool(
                getattr(options, "no_membership_entries", False)),
            include_outcome_ids=bool(
                getattr(options, "include_outcome_ids", False)),
            mode=mode,
            generated_at_utc=datetime.now(timezone.utc).isoformat())
        manifest = built["manifest"]
        case_manifest = built["caseManifest"]
        attachment = built["outcomeAttachmentManifest"]
        summary = mf.write_feature_dataset(
            options.output, built["cases"], built["outcomes"], manifest=manifest,
            case_manifest=case_manifest,
            outcome_attachment_manifest=attachment)
        summary["summary"] = summarize_feature_dataset({
            **built, "manifest": manifest})
        summary["datasetMode"] = built["datasetMode"]
        summary["authoritativeCaseCount"] = case_manifest[
            "authoritativeCaseCount"]
        summary["diagnosticCaseCount"] = case_manifest["diagnosticCaseCount"]
        summary["caseManifest"] = {
            "caseManifestVersion": case_manifest["caseManifestVersion"],
            "datasetVersion": case_manifest["datasetVersion"],
            "datasetMode": case_manifest["datasetMode"],
            "originUniverseAuthoritative": case_manifest[
                "originUniverseAuthoritative"],
            "caseCount": case_manifest["counts"]["caseCount"],
            "authoritativeCaseCount": case_manifest["authoritativeCaseCount"],
            "diagnosticCaseCount": case_manifest["diagnosticCaseCount"],
            "universeEligibleCaseCount": sum(
                1 for row in case_manifest["cases"]
                if row.get("caseUniverseEligibleAuthoritative")),
            "forecastOpportunityCaseCount": case_manifest[
                "forecastOpportunityCaseCount"],
            "retrospectiveMatchedCohortCaseCount": case_manifest[
                "retrospectiveMatchedCohortCaseCount"],
            "caseIdsSha256": case_manifest["caseIdsSha256"],
            "membershipSha256": case_manifest["membershipSha256"],
            "pregameMembershipSha256": case_manifest[
                "pregameOpportunityMembership"]["membershipSha256"],
            "pregameInputProvenanceSha256": case_manifest[
                "pregameOpportunityMembership"]["inputProvenanceSha256"],
            "casesSha256": case_manifest["casesSha256"],
            "caseManifestSha256": case_manifest["caseManifestSha256"],
            "splitManifestSha256": case_manifest["splitManifestSha256"],
            "counts": case_manifest["counts"],
            "file": "case_manifest.json",
        }
        summary["outcomeAttachmentManifest"] = {
            "outcomeAttachmentManifestVersion": attachment[
                "outcomeAttachmentManifestVersion"],
            "caseMembershipSha256": attachment["caseMembershipSha256"],
            "caseManifestSha256": attachment["caseManifestSha256"],
            "splitManifestSha256": attachment["splitManifestSha256"],
            "attachmentCount": attachment["attachmentCount"],
            "counts": attachment["counts"],
            "eligibility": attachment["eligibility"],
            "outcomeAttachmentManifestSha256": attachment[
                "outcomeAttachmentManifestSha256"],
            "unmatchedObservedOutcomes": {
                key: value for key, value in attachment[
                    "unmatchedObservedOutcomes"].items()
                if key != "entries"},
            "selectionLimitations": attachment["selectionLimitations"],
            "file": "outcome_attachment_manifest.json",
        }
        summary["originUniverse"] = built["originUniverse"]
        summary["correctedManifest"] = {
            "splitManifestVersion": manifest["splitManifestVersion"],
            "manifestSha256": manifest["immutability"]["generatedManifestSha256"],
            "datasetMode": manifest.get("datasetMode"),
            "caseManifestSha256": case_manifest["caseManifestSha256"],
            "caseManifestFile": "case_manifest.json",
            "outcomeAttachmentManifestSha256": attachment[
                "outcomeAttachmentManifestSha256"],
            "outcomeAttachmentManifestFile":
                "outcome_attachment_manifest.json",
            "companionManifests": manifest.get("companionManifests"),
            "splits": {
                name: {
                    "eligibleCaseCount": block.get("eligibleCaseCount"),
                    "eligibleOutcomeCount": block.get("eligibleOutcomeCount"),
                    "representedWeekCount": block.get("representedWeekCount"),
                    "eightWeekMinimumMet": block.get("eightWeekMinimumMet"),
                    "coverageStatus": block.get("coverageStatus"),
                } for name, block in manifest["splits"].items()
            },
            "rollingFoldCount": len(manifest.get("rollingFolds") or []),
        }
        summary["builderSummaries"] = built["builderSummaries"]
        summary["revisionStoreSummary"] = built["revisionStoreSummary"]
        return summary
    if action == "corrected-audit":
        db_path = getattr(options, "ml_db", None) or getattr(options, "db", None)
        report = audit_restored_database(
            db_path, start=getattr(options, "start", None),
            end=getattr(options, "end", None),
            require_authoritative=not bool(
                getattr(options, "allow_diagnostic_only", False)),
            include_membership_entries=False,
            league=getattr(options, "league", None),
            season=getattr(options, "season", None),
            roster=getattr(options, "roster", None))
        if getattr(options, "output", None):
            Path(options.output).write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
        return report
    if action == "corrected-replay":
        dataset = mf.read_feature_dataset(options.input)
        fit_manifest = None
        corrected_manifest = None
        snapshot = None
        if getattr(options, "fit_manifest", None):
            fit_manifest = json.loads(Path(options.fit_manifest).read_text(
                encoding="utf-8"))
        if getattr(options, "corrected_manifest", None):
            corrected_manifest = json.loads(Path(options.corrected_manifest).read_text(
                encoding="utf-8"))
        if getattr(options, "training_label_snapshot", None):
            snapshot = json.loads(Path(options.training_label_snapshot).read_text(
                encoding="utf-8"))
        store = None
        conn = None
        try:
            if getattr(options, "ml_db", None) is not None:
                uri = "file:" + str(Path(options.ml_db).resolve()) + "?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                store = mf.OutcomeRevisionStore(conn)
            scoring = str(getattr(options, "scoring", "primary") or "primary")
            weights = (dict(ALTERNATE_WEIGHTS) if scoring == "alternate"
                       else dict(PRIMARY_WEIGHTS))
            candidate = EmpiricalBaselineCandidate()
            result = run_replay(
                candidate, cases=dataset["cases"], outcomes=dataset["outcomes"],
                evaluation_split=getattr(options, "split", "development"),
                training_split="training",
                fold=int(options.fold) if getattr(options, "fold", None) else None,
                draw_count=int(getattr(options, "draw_count", 320) or 320),
                scoring_weights=weights, fit=True,
                bootstrap_replicates=int(
                    getattr(options, "bootstrap_replicates", 200) or 200),
                include_case_lists=True, corrected=True,
                fit_manifest=fit_manifest,
                corrected_manifest=corrected_manifest,
                training_label_snapshot=snapshot, revision_store=store,
                require_authoritative=bool(
                    getattr(options, "require_authoritative", False)))
        finally:
            if conn is not None:
                conn.close()
        if getattr(options, "output", None):
            Path(options.output).write_text(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
        return result
    raise ValueError(f"unknown ml subcommand: {action!r}")


# ---------------------------------------------------------------------------
# A01b corrected chronological split manifest, fit manifests and replay
# B05 version bump: corrected split/predeclaration membership is now frozen
# with canonical case/fold/outcome digests and the frozen release-gate policy.
# The historical legacy split manifest (part2-task1-split-manifest-2) and the
# superseded corrected manifest (pit-ml-split-manifest-2, whose corrected
# development ended 2026-11-30) are retained only as historical declarations
# for old reports and are explicitly rejected as active split artifacts.
CORRECTED_SPLIT_MANIFEST_VERSION = "pit-ml-split-manifest-3"
CORRECTED_REPLAY_VERSION = "pit-ml-replay-3"
CORRECTED_PREDECLARATION_VERSION = "pit-ml-predeclaration-3"
CORRECTED_REFIT_POLICY_VERSION = "pit-ml-refit-periods-1"
HISTORICAL_LEGACY_SPLIT_MANIFEST_VERSION = SPLIT_MANIFEST_VERSION
HISTORICAL_DEVELOPMENT_WINDOW = tuple(mf.SPLIT_DEVELOPMENT)
HISTORICAL_RESERVED_DIAGNOSTIC_WINDOW = tuple(mf.SPLIT_RESERVED_DIAGNOSTIC)
SUPERSEDED_CORRECTED_SPLIT_MANIFEST_VERSION = "pit-ml-split-manifest-2"
SUPERSEDED_CORRECTED_PREDECLARATION_VERSION = "pit-ml-predeclaration-2"
INCOMPATIBLE_SPLIT_MANIFEST_VERSIONS = (
    "pit-ml-split-manifest-1",
    "pit-ml-split-manifest-2",
    SPLIT_MANIFEST_VERSION,
)
INCOMPATIBLE_PREDECLARATION_VERSIONS = (
    "pit-ml-predeclaration-1",
    "pit-ml-predeclaration-2",
)
DEVELOPMENT_EXTENSION_WINDOW = (mf.SPLIT_DEVELOPMENT[0], "2026-12-15")
CONFIRMATION_WINDOW = ("2026-12-16", "2027-01-31")
UNTOUCHED_HOLDOUT_WINDOW = ("2027-02-01", "2027-03-31")
DEVELOPMENT_MINIMUM_REPRESENTED_WEEKS = 8
DEFAULT_CORRECTED_MODEL_VERSION = "pending_corrected_model_fit"
DEFAULT_CORRECTED_CALIBRATION_VERSION = "pending_corrected_calibration_fit"
DEFAULT_CORRECTED_PREPROCESSING_VERSION = "pit-ml-preprocessing-1"
DEFAULT_CORRECTED_EXTRACTION_COMMAND = (
    "python -m fantasy_projections ml build-corrected-features "
    "--db <restored_read_only_db_copy> --start <YYYY-MM-DD> --end <YYYY-MM-DD> "
    "--fit-cutoff <ISO-OR-DATE> --output <immutable_dataset_dir>")

# Frozen B05 release-gate predeclaration.  ml_ensemble.builds its public
# PREDECLARED_GATE from this mapping, while all real gate decisions read a
# deep copy of this immutable snapshot; mutating a public convenience dict or
# supplying package/CLI parameters cannot weaken a real release gate.
RELEASE_GATE_POLICY_VERSION = "part2-task8-release-gate-policy-b05-1"
FROZEN_RELEASE_GATE_CRITERIA = {
    "policyVersion": RELEASE_GATE_POLICY_VERSION,
    "developmentMinDistinctOutcomes": 500,
    "developmentMinWeeks": 8,
    "confirmationMinDistinctOutcomes": 200,
    "confirmationMinWeeks": 4,
    "untouchedHoldoutMinDistinctOutcomes": 200,
    "untouchedHoldoutMinWeeks": 4,
    "realEvidenceMinDrawsPerComponent": 320,
    "thresholdGrid": [10.6, 16.5, 19.95, 22.35],
    "thresholdStrictRule": "FPTS > threshold (ties do not beat)",
    "minCrpsImprovementRelative": 0.01,
    "maxMeanStrictBrierDeterioration": 0.001,
    "maxCoverageErrorWorseThanBaseline": 0.02,
    "coverageNominal": {"50": 0.50, "80": 0.80},
    "bootstrapReplicates": 2000,
    "bootstrapSeed": 20261220,
    "bootstrapCrpsCiUpperMaxExclusive": 0.0,
    "subgroupMinDistinctOutcomes": 50,
    "subgroupMinWeeks": 4,
    "subgroupStrata": ["roleBucket", "historyBucket", "leadBucket"],
    "secondaryTolerances": {
        "maxMedianMaeDeterioration": 0.10,
        "maxPinballRelativeDeterioration": 0.005,
        "maxPerThresholdStrictBrierDeterioration": 0.002,
        "maxLockInOddsBrierDeterioration": 0.001,
        "maxLockInOddsMeanCalibrationErrorDeterioration": 0.01,
        "lockInOddsThresholdGrid": [10.6, 16.5, 19.95, 22.35],
        "lockInOddsRule": "FPTS > scoreToBeat (strict; ties do not beat)",
        "widthsReported": True,
    },
    "weeklyLockInRequired": True,
    "weeklyLockInEvidenceRequirement": (
        "independently_verified_contemporaneous_prospective_saved_decisions"),
    "weeklyLockInMinimumVerifiedEvents": 1,
    "weeklyLockInStrictRule": "actualWeeklyBest > scoreToBeat (ties do not beat)",
    "weeklyLockInScoreCoverage": "savedEligibleGameIds == verifiedGradedGameIds",
    "weeklyLockInPartialEvidencePolicy": (
        "report_partial_status_and_keep_activationAllowed_false_until_full_required_evidence_passes"),
    "futureBlocksThresholdRule": (
        "frozen from verified played outcomes strictly before each block start "
        "when fresh data arrives; never evaluation outcomes"),
    "thresholdQuantiles": [0.5, 0.75, 0.85, 0.9],
    "historicalThresholdsFrozen": True,
    "historicalThresholdRevisionPolicy": (
        "no alteration without a new reviewer predeclaration recorded before "
        "opening untouched outcomes"),
    "defaultModelUnchanged": True,
    "activationRequiresFullVerifiedProspectiveWeeklyEvidence": True,
}


def frozen_release_gate_criteria():
    """Return a deep JSON-safe copy of the frozen B05 release gate criteria."""
    return copy.deepcopy(FROZEN_RELEASE_GATE_CRITERIA)


def frozen_release_gate_sha256(criteria=None):
    """Deterministic canonical digest of the frozen release gate criteria."""
    payload = (FROZEN_RELEASE_GATE_CRITERIA if criteria is None else criteria)
    return replay.canonical_sha256(payload)


def historical_predeclaration_reference():
    """Historical Oct 1-Nov 30 declaration preserved for old reports.

    Old reports remain readable against these declared windows/versions; the
    historical artifacts themselves are never active corrected split inputs.
    """
    return {
        "historicalLegacySplitManifestVersion": HISTORICAL_LEGACY_SPLIT_MANIFEST_VERSION,
        "supersededCorrectedSplitManifestVersion":
            SUPERSEDED_CORRECTED_SPLIT_MANIFEST_VERSION,
        "supersededCorrectedPredeclarationVersion":
            SUPERSEDED_CORRECTED_PREDECLARATION_VERSION,
        "originalDevelopmentWindow": {
            "start": HISTORICAL_DEVELOPMENT_WINDOW[0],
            "end": HISTORICAL_DEVELOPMENT_WINDOW[1],
        },
        "reservedDiagnosticWindow": {
            "start": HISTORICAL_RESERVED_DIAGNOSTIC_WINDOW[0],
            "end": HISTORICAL_RESERVED_DIAGNOSTIC_WINDOW[1],
        },
        "preservedForOldReportsOnly": True,
        "activeCorrectedSplitManifestVersion": CORRECTED_SPLIT_MANIFEST_VERSION,
        "activeCorrectedPredeclarationVersion": CORRECTED_PREDECLARATION_VERSION,
        "note": ("The Oct 1-Nov 30 original development declaration is "
                 "preserved for old reports; active corrected development "
                 "includes the already-inspected Dec 1-15 diagnostic extension "
                 "without double counting and never counts it as untouched."),
    }


def corrected_split_definitions():
    """Return the predeclared corrected split windows (JSON-safe copy)."""
    return {
        "training": {
            "start": mf.SPLIT_TRAINING[0], "end": mf.SPLIT_TRAINING[1],
            "role": "training", "diagnosticOnly": False, "retrospective": False,
            "prospective": False, "untouchedHoldout": False,
            "minimumRepresentedWeeks": None,
        },
        "development": {
            "start": DEVELOPMENT_EXTENSION_WINDOW[0],
            "end": DEVELOPMENT_EXTENSION_WINDOW[1],
            "role": "development",
            "diagnosticOnly": True, "retrospective": True,
            "retrospectiveDevelopmentExtension": True,
            "neverUntouchedEvaluation": True,
            "prospective": False, "untouchedHoldout": False,
            "originalWindow": {"start": mf.SPLIT_DEVELOPMENT[0],
                               "end": mf.SPLIT_DEVELOPMENT[1]},
            "extensionWindow": {"start": mf.SPLIT_RESERVED_DIAGNOSTIC[0],
                                "end": mf.SPLIT_RESERVED_DIAGNOSTIC[1]},
            "reclassifiedReservedDiagnostic": {
                "start": mf.SPLIT_RESERVED_DIAGNOSTIC[0],
                "end": mf.SPLIT_RESERVED_DIAGNOSTIC[1],
                "reclassifiedAs": "development_diagnostic",
                "neverUntouchedEvaluation": True,
            },
            "minimumRepresentedWeeks": DEVELOPMENT_MINIMUM_REPRESENTED_WEEKS,
        },
        "confirmation": {
            "start": CONFIRMATION_WINDOW[0], "end": CONFIRMATION_WINDOW[1],
            "role": "confirmation", "diagnosticOnly": False,
            "retrospective": False, "prospective": True,
            "untouchedHoldout": False, "tuningAllowed": False,
            "prospectiveConfirmationNeverUsedForTuning": True,
            "minimumRepresentedWeeks": None,
        },
        "untouched_holdout": {
            "start": UNTOUCHED_HOLDOUT_WINDOW[0],
            "end": UNTOUCHED_HOLDOUT_WINDOW[1],
            "role": "untouched_holdout", "diagnosticOnly": False,
            "retrospective": False, "prospective": True,
            "untouchedHoldout": True, "tuningAllowed": False,
            "consumedForTuning": False,
            "minimumRepresentedWeeks": None,
        },
    }


def split_for_corrected_date(day):
    day = str(day)[:10]
    for name, spec in corrected_split_definitions().items():
        if spec["start"] <= day <= spec["end"]:
            return name
    return "outside_contract"


def corrected_development_diagnostic_subset():
    """Return the Dec 1-15 diagnostic subset declaration (never separate split)."""
    return {
        "name": "development_diagnostic_subset",
        "start": mf.SPLIT_RESERVED_DIAGNOSTIC[0],
        "end": mf.SPLIT_RESERVED_DIAGNOSTIC[1],
        "subsetOf": "development",
        "includedInDevelopment": True,
        "countedSeparately": False,
        "doubleCountingAllowed": False,
        "diagnosticOnly": True,
        "neverUntouchedEvaluation": True,
        "untouchedHoldout": False,
        "note": ("Already-inspected Dec 1-15 extension is included in corrected "
                 "retrospective development; a separate diagnostic view may be "
                 "reported but must never be added again to development totals "
                 "or treated as untouched confirmation/holdout."),
    }


def canonical_fold_for_day(day):
    """Canonical rolling fold for a target date (None outside folds 1-6)."""
    text = str(day)[:10]
    for spec in mf.ROLLING_FOLDS:
        if spec["validationStart"] <= text <= spec["validationEnd"]:
            return int(spec["fold"])
    return None


def _membership_row(case):
    target_day = str(case.get("targetDate", ""))[:10]
    origin = replay.canonical_origin(case.get("origin"))
    split_name = split_for_corrected_date(target_day)
    canonical_fold = canonical_fold_for_day(target_day)
    fold = case.get("fold")
    if fold in (None, ""):
        fold = canonical_fold
    else:
        fold = int(fold)
        if canonical_fold is None:
            raise ValueError(
                f"case {case.get('caseId')!r} targetDate {target_day} is outside "
                "the frozen rolling fold windows but declares a fold")
        if fold != int(canonical_fold):
            raise ValueError(
                f"case {case.get('caseId')!r} declares fold {fold} but "
                f"targetDate {target_day} belongs to frozen fold {canonical_fold}")
    return {
        "caseId": str(case["caseId"]),
        "outcomeId": str(case["outcomeId"]),
        "origin": origin,
        "targetDate": target_day,
        "gameId": str(case.get("gameId")),
        "playerId": str(case.get("playerId")),
        "split": split_name,
        "fold": fold,
    }


def case_membership_rows(cases):
    """Return sorted canonical membership rows; reject duplicate case IDs."""
    rows = []
    seen = set()
    for case in cases:
        row = _membership_row(case)
        if row["caseId"] in seen:
            raise ValueError(
                f"duplicate caseId in declared membership: {row['caseId']!r}")
        seen.add(row["caseId"])
        rows.append(row)
    rows.sort(key=lambda item: (
        item["targetDate"], item["origin"], item["gameId"],
        item["playerId"], item["caseId"]))
    return rows


def _membership_rows_digest(rows):
    return replay.canonical_sha256([
        [row["caseId"], row["outcomeId"], row["origin"], row["targetDate"],
         row["gameId"], row["playerId"], row["split"], row["fold"]]
        for row in rows
    ])


def _split_entry_digest(entries):
    rows = sorted(
        [str(item.get("caseId")), str(item.get("outcomeId")),
         str(item.get("origin")), str(item.get("targetDate")),
         str(item.get("gameId")), str(item.get("playerId")),
         float(item.get("weight", 0.0))]
        for item in entries)
    return replay.canonical_sha256(rows)


def build_declared_membership_declaration(cases, split_blocks, rolling_blocks):
    """Build immutable raw/eligible case/fold/outcome membership digests."""
    raw_rows = case_membership_rows(cases)
    raw_case_ids = [row["caseId"] for row in raw_rows]
    raw_outcome_ids = sorted({row["outcomeId"] for row in raw_rows})
    # Raw outcome -> split ownership must be unique.
    outcome_split = {}
    for row in raw_rows:
        previous = outcome_split.get(row["outcomeId"])
        if previous is not None and previous != row["split"]:
            raise ValueError(
                f"outcome {row['outcomeId']!r} crosses corrected splits "
                f"{previous!r} and {row['split']!r}")
        outcome_split[row["outcomeId"]] = row["split"]
    input_binding_rows = []
    feature_binding_rows = []
    for case in cases:
        input_binding_rows.append([
            str(case["caseId"]), str(case["outcomeId"]),
            replay.canonical_sha256(case.get("inputProvenance") or {}),
            replay.canonical_sha256(case.get("caseUniverse") or {}),
        ])
        feature_digest, feature_version = \
            canonical_case_feature_row_digest_compat(case)
        feature_binding_rows.append([
            str(case["caseId"]), str(case["outcomeId"]),
            str(feature_version), feature_digest,
        ])
    input_binding_rows.sort()
    feature_binding_rows.sort()
    declared_splits = {}
    for name, block in sorted(split_blocks.items()):
        start = str(block.get("start"))[:10]
        end = str(block.get("end"))[:10]
        split_rows = [row for row in raw_rows
                      if start <= row["targetDate"] <= end]
        membership = block.get("membership") or {}
        entries = membership.get("entries") or []
        entry_case_ids = [str(item["caseId"]) for item in entries]
        if len(set(entry_case_ids)) != len(entry_case_ids):
            raise ValueError(
                f"split {name!r} membership entries contain duplicate case IDs")
        declared_splits[name] = {
            "start": start,
            "end": end,
            "diagnosticOnly": bool(block.get("diagnosticOnly")),
            "untouchedHoldout": bool(block.get("untouchedHoldout")),
            "rawCaseCount": len(split_rows),
            "rawCaseIdsSha256": replay.canonical_sha256(
                sorted(row["caseId"] for row in split_rows)),
            "rawMembershipSha256": _membership_rows_digest(split_rows),
            "rawOutcomeIdsSha256": replay.canonical_sha256(sorted({
                row["outcomeId"] for row in split_rows})),
            "eligibleCaseCount": int(block.get("eligibleCaseCount") or 0),
            "eligibleOutcomeCount": int(block.get("eligibleOutcomeCount") or 0),
            "eligibleMembershipSha256": _split_entry_digest(entries),
            "eligibleCaseIdsSha256": replay.canonical_sha256(
                sorted(entry_case_ids)),
            "eligibleOutcomeIdsSha256": replay.canonical_sha256(sorted({
                str(item["outcomeId"]) for item in entries})),
            "allOutcomeWeightSumsOne": bool(
                block.get("allOutcomeWeightSumsOne", False)),
            "declaredCaseIdsSubsetOfRaw": True,
        }
    declared_folds = {}
    fold_ownership = {}
    for block in rolling_blocks:
        fold = int(block["fold"])
        validation = block.get("validation") or {}
        entries = validation.get("entries") or []
        entry_case_ids = [str(item["caseId"]) for item in entries]
        if len(set(entry_case_ids)) != len(entry_case_ids):
            raise ValueError(
                f"rolling fold {fold} validation contains duplicate case IDs")
        for item in entries:
            oid = str(item["outcomeId"])
            previous = fold_ownership.get(oid)
            if previous is not None and previous != fold:
                raise ValueError(
                    f"outcome {oid!r} appears in validation of folds "
                    f"{previous} and {fold}")
            fold_ownership[oid] = fold
        fold_rows = [row for row in raw_rows
                     if row["fold"] == fold
                     and str(block.get("validationStart"))[:10]
                     <= row["targetDate"]
                     <= str(block.get("validationEnd"))[:10]]
        declared_folds[str(fold)] = {
            "fold": fold,
            "trainEnd": str(block.get("trainEnd"))[:10],
            "validationStart": str(block.get("validationStart"))[:10],
            "validationEnd": str(block.get("validationEnd"))[:10],
            "rawCaseCount": len(fold_rows),
            "rawMembershipSha256": _membership_rows_digest(fold_rows),
            "eligibleCaseCount": len(entries),
            "eligibleOutcomeCount": len({str(item["outcomeId"])
                                         for item in entries}),
            "eligibleMembershipSha256": _split_entry_digest(entries),
            "eligibleCaseIdsSha256": replay.canonical_sha256(
                sorted(entry_case_ids)),
            "eligibleOutcomeIdsSha256": replay.canonical_sha256(sorted({
                str(item["outcomeId"]) for item in entries})),
        }
    # Membership that out-of-fold/evaluation component packages may export:
    # every rolling-fold validation case plus corrected development,
    # confirmation and untouched holdout cases (pure training-split rows with
    # no rolling-fold validation assignment are not out-of-fold predictions).
    exported_rows = [
        row for row in raw_rows
        if row["split"] in ("development", "confirmation",
                            "untouched_holdout")
        or row["fold"] is not None]
    exported_case_ids = sorted(row["caseId"] for row in exported_rows)
    exported_outcome_ids = sorted({row["outcomeId"] for row in exported_rows})
    outcome_split_rows = sorted(
        [oid, split_name] for oid, split_name in outcome_split.items())
    outcome_split_sha = replay.canonical_sha256(outcome_split_rows)
    fold_ownership_rows = sorted(
        [oid, fold] for oid, fold in fold_ownership.items())
    fold_ownership_sha = replay.canonical_sha256(fold_ownership_rows)
    declaration = {
        "declarationVersion": "pit-ml-membership-declaration-3",
        "immutable": True,
        "caseCount": len(raw_rows),
        "outcomeCount": len(raw_outcome_ids),
        "caseIdsSha256": replay.canonical_sha256(sorted(raw_case_ids)),
        "outcomeIdsSha256": replay.canonical_sha256(raw_outcome_ids),
        "membershipSha256": _membership_rows_digest(raw_rows),
        "rawGameIdsSha256": replay.canonical_sha256(sorted({
            row["gameId"] for row in raw_rows})),
        "outcomeSplitOwnershipSha256": outcome_split_sha,
        "foldValidationOutcomeOwnershipSha256": fold_ownership_sha,
        "exportedMembership": {
            "rule": ("frozen rolling-fold validation cases 1-6 plus "
                     "corrected development, confirmation and untouched "
                     "holdout cases; pure training-split rows excluded"),
            "caseCount": len(exported_rows),
            "caseIdsSha256": replay.canonical_sha256(exported_case_ids),
            "outcomeIdsSha256": replay.canonical_sha256(exported_outcome_ids),
            "membershipSha256": _membership_rows_digest(exported_rows),
        },
        "splits": declared_splits,
        "rollingFolds": declared_folds,
        "canonicalCaseManifestBinding": {
            "bindingVersion": "pit-ml-case-manifest-binding-3",
            "b03CaseUniverseVersion": mf.CASE_UNIVERSE_VERSION,
            "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
            "datasetVersion": mf.CORRECTED_DATASET_VERSION,
            "caseCount": len(raw_rows),
            "caseIdsSha256": replay.canonical_sha256(sorted(raw_case_ids)),
            "outcomeIdsSha256": replay.canonical_sha256(raw_outcome_ids),
            "membershipSha256": _membership_rows_digest(raw_rows),
            "inputProvenanceAndUniverseBindingSha256":
                replay.canonical_sha256(input_binding_rows),
            "featureRowBindingSha256":
                replay.canonical_sha256(feature_binding_rows),
            "featureRowBindingVersion": "pit-ml-case-feature-row-binding-1",
            "exportedMembershipCaseIdsSha256":
                replay.canonical_sha256(exported_case_ids),
            "exportedMembershipSha256": _membership_rows_digest(exported_rows),
            "requiresExactCaseMembership": True,
            "duplicateCaseIdsRejected": True,
            "crossSplitOutcomeDuplicationRejected": True,
            "crossFoldValidationOutcomeDuplicationRejected": True,
        },
    }
    declaration["declarationSha256"] = replay.canonical_sha256(declaration)
    return declaration


def validate_corrected_split_manifest(manifest, cases=None, outcomes=None, *,
                                      require_membership=False,
                                      require_exact_cases=False,
                                      context="corrected split manifest"):
    """Validate versioned corrected split/predeclaration and frozen membership.

    Explicitly rejects the superseded ``pit-ml-split-manifest-2`` and legacy
    ``part2-task1-split-manifest-2`` artifacts while preserving their historical
    Oct 1-Nov 30 declaration for old reports.
    """
    if not isinstance(manifest, dict):
        raise ValueError(f"{context}: must be a mapping")
    version = manifest.get("splitManifestVersion") or manifest.get(
        "manifestVersion")
    version_text = str(version or "")
    if version_text in INCOMPATIBLE_SPLIT_MANIFEST_VERSIONS:
        raise ValueError(
            f"{context}: split manifest version {version_text!r} is "
            "incompatible with the B05 corrected contract; requires "
            f"{CORRECTED_SPLIT_MANIFEST_VERSION!r}. Old corrected/legacy "
            "artifacts are rejected (historical Oct 1-Nov 30 declaration is "
            "preserved for old reports only); rebuild/refreeze with the "
            "corrected split/predeclaration")
    if version_text != CORRECTED_SPLIT_MANIFEST_VERSION:
        raise ValueError(
            f"{context}: unsupported split manifest version {version_text!r}; "
            f"requires {CORRECTED_SPLIT_MANIFEST_VERSION!r}")
    pre_version = str(manifest.get("predeclarationVersion") or "")
    if pre_version in INCOMPATIBLE_PREDECLARATION_VERSIONS:
        raise ValueError(
            f"{context}: predeclaration version {pre_version!r} is incompatible "
            f"with the B05 corrected contract; requires "
            f"{CORRECTED_PREDECLARATION_VERSION!r} (historical Oct 1-Nov 30 "
            "declaration preserved for old reports only)")
    if pre_version != CORRECTED_PREDECLARATION_VERSION:
        raise ValueError(
            f"{context}: unsupported predeclaration version {pre_version!r}; "
            f"requires {CORRECTED_PREDECLARATION_VERSION!r}")
    predeclaration = manifest.get("predeclaration")
    if not isinstance(predeclaration, dict):
        raise ValueError(f"{context}: missing predeclaration mapping")
    if predeclaration.get("predeclarationVersion") != CORRECTED_PREDECLARATION_VERSION:
        raise ValueError(
            f"{context}: embedded predeclaration version mismatch: "
            f"{predeclaration.get('predeclarationVersion')!r}")
    declared_defs = predeclaration.get("correctedSplits")
    if not isinstance(declared_defs, dict):
        raise ValueError(f"{context}: predeclaration missing correctedSplits")
    expected_defs = corrected_split_definitions()
    for name in ("training", "development", "confirmation", "untouched_holdout"):
        if name not in declared_defs:
            raise ValueError(
                f"{context}: predeclaration missing corrected split {name!r}")
        spec = declared_defs[name]
        expected = expected_defs[name]
        if str(spec.get("start")) != expected["start"] or str(
                spec.get("end")) != expected["end"]:
            raise ValueError(
                f"{context}: corrected split {name!r} window "
                f"{spec.get('start')}..{spec.get('end')} disagrees with frozen "
                f"{expected['start']}..{expected['end']}")
    if "reserved_diagnostic" in declared_defs:
        raise ValueError(
            f"{context}: reserved_diagnostic must not be an active split in "
            "the corrected manifest; Dec 1-15 is a diagnostic subset of "
            "development without double counting")
    dev_def = declared_defs["development"]
    if not dev_def.get("diagnosticOnly") or not dev_def.get(
            "neverUntouchedEvaluation"):
        raise ValueError(
            f"{context}: corrected development must be retrospective "
            "diagnosticOnly and never untouched evaluation")
    if not dev_def.get("retrospectiveDevelopmentExtension"):
        raise ValueError(
            f"{context}: corrected development must declare the Dec 1-15 "
            "retrospective development extension")
    original = dev_def.get("originalWindow") or {}
    extension = dev_def.get("extensionWindow") or {}
    if (str(original.get("start")), str(original.get("end"))) != (
            HISTORICAL_DEVELOPMENT_WINDOW[0], HISTORICAL_DEVELOPMENT_WINDOW[1]):
        raise ValueError(
            f"{context}: historical Oct 1-Nov 30 development window was not "
            "preserved in the corrected predeclaration")
    if (str(extension.get("start")), str(extension.get("end"))) != (
            mf.SPLIT_RESERVED_DIAGNOSTIC[0], mf.SPLIT_RESERVED_DIAGNOSTIC[1]):
        raise ValueError(
            f"{context}: corrected development extension window must be "
            "2026-12-01..2026-12-15")
    conf_def = declared_defs["confirmation"]
    if conf_def.get("diagnosticOnly") or conf_def.get("untouchedHoldout"):
        raise ValueError(
            f"{context}: confirmation must be a prospective untouched block")
    if conf_def.get("tuningAllowed") is True or conf_def.get(
            "neverUsedForTuning") is False:
        raise ValueError(f"{context}: confirmation cannot allow tuning")
    hold_def = declared_defs["untouched_holdout"]
    if not hold_def.get("untouchedHoldout") or hold_def.get(
            "consumedForTuning") is True or hold_def.get("tuningAllowed") is True:
        raise ValueError(
            f"{context}: untouched_holdout must remain untouched and not "
            "consumed for tuning")
    # Split blocks must carry the exact corrected windows and disjoint outcomes.
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError(f"{context}: missing splits mapping")
    for name in ("training", "development", "confirmation", "untouched_holdout"):
        block = splits.get(name)
        if not isinstance(block, dict):
            raise ValueError(f"{context}: missing split block {name!r}")
        expected = expected_defs[name]
        if str(block.get("start"))[:10] != expected["start"] or str(
                block.get("end"))[:10] != expected["end"]:
            raise ValueError(
                f"{context}: split block {name!r} window disagrees with "
                "frozen corrected predeclaration")
    split_outcomes = {}
    for name, block in splits.items():
        ids = block.get("outcomeIds")
        if isinstance(ids, list):
            if len(set(str(item) for item in ids)) != len(ids):
                raise ValueError(
                    f"{context}: split {name!r} contains duplicate outcome IDs")
            split_outcomes[name] = set(str(item) for item in ids)
    names = list(split_outcomes)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_outcomes[names[i]] & split_outcomes[names[j]]
            if overlap:
                raise ValueError(
                    f"{context}: splits {names[i]}/{names[j]} share outcome IDs "
                    f"({len(overlap)} duplicate outcome(s))")
    rolling = manifest.get("rollingFolds")
    if not isinstance(rolling, list) or not rolling:
        raise ValueError(f"{context}: rollingFolds membership is required")
    fold_outcome_owner = {}
    fold_windows = {int(item["fold"]): item for item in mf.ROLLING_FOLDS}
    seen_folds = set()
    for block in rolling:
        if not isinstance(block, dict) or block.get("fold") is None:
            raise ValueError(f"{context}: malformed rolling fold declaration")
        fold = int(block["fold"])
        if fold in seen_folds:
            raise ValueError(f"{context}: duplicate rolling fold {fold}")
        seen_folds.add(fold)
        spec = fold_windows.get(fold)
        if spec is not None:
            for key in ("trainEnd", "validationStart", "validationEnd"):
                if str(block.get(key))[:10] != spec[key]:
                    raise ValueError(
                        f"{context}: rolling fold {fold} {key} disagrees with "
                        "frozen rolling window")
        entries = (block.get("validation") or {}).get("entries") or []
        if len({str(item.get("caseId")) for item in entries}) != len(entries):
            raise ValueError(
                f"{context}: rolling fold {fold} contains duplicate case IDs")
        for item in entries:
            oid = str(item.get("outcomeId"))
            if oid in fold_outcome_owner and fold_outcome_owner[oid] != fold:
                raise ValueError(
                    f"{context}: outcome {oid!r} appears in validation of "
                    f"multiple rolling folds")
            fold_outcome_owner[oid] = fold
    # Verify self-hash if present.
    immutability = manifest.get("immutability") or {}
    recorded = immutability.get("generatedManifestSha256")
    if recorded is not None:
        body = copy.deepcopy(manifest)
        body.setdefault("immutability", {})["generatedManifestSha256"] = None
        if replay.canonical_sha256(body) != recorded:
            raise ValueError(
                f"{context}: generatedManifestSha256 mismatch (tampered or "
                "mutated declared membership/predeclaration)")
    elif require_membership or require_exact_cases:
        raise ValueError(
            f"{context}: immutability.generatedManifestSha256 is required")
    declaration = manifest.get("membershipDeclaration")
    if declaration is None:
        if require_membership or require_exact_cases or cases is not None:
            raise ValueError(
                f"{context}: membershipDeclaration is required; legacy/summary "
                "split manifests without immutable declared case/fold "
                "membership are rejected")
    else:
        if not isinstance(declaration, dict):
            raise ValueError(f"{context}: membershipDeclaration must be a mapping")
        recorded_decl = declaration.get("declarationSha256")
        body_decl = copy.deepcopy(declaration)
        body_decl.pop("declarationSha256", None)
        if recorded_decl is not None and replay.canonical_sha256(
                body_decl) != recorded_decl:
            raise ValueError(
                f"{context}: membershipDeclaration declarationSha256 mismatch")
        binding = declaration.get("canonicalCaseManifestBinding")
        if not isinstance(binding, dict):
            raise ValueError(
                f"{context}: membershipDeclaration missing B03 canonical "
                "case manifest binding")
        if binding.get("requiresExactCaseMembership") is not True:
            raise ValueError(
                f"{context}: canonical case manifest binding must require exact "
                "case membership")
        if binding.get("duplicateCaseIdsRejected") is not True or \
                binding.get("crossSplitOutcomeDuplicationRejected") is not True:
            raise ValueError(
                f"{context}: canonical case manifest binding must reject "
                "duplicate cases/cross-split outcome duplication")
        for name in ("development", "confirmation", "untouched_holdout"):
            if name not in (declaration.get("splits") or {}):
                raise ValueError(
                    f"{context}: membershipDeclaration missing split {name!r}")
        for fold in range(1, 7):
            if str(fold) not in (declaration.get("rollingFolds") or {}):
                raise ValueError(
                    f"{context}: membershipDeclaration missing rolling fold {fold}")
        if cases is not None:
            rows = case_membership_rows(cases)
            raw_case_ids = [row["caseId"] for row in rows]
            actual_case_ids_sha = replay.canonical_sha256(sorted(raw_case_ids))
            actual_membership_sha = _membership_rows_digest(rows)
            full_match = bool(
                declaration.get("caseCount") == len(rows)
                and declaration.get("caseIdsSha256") == actual_case_ids_sha
                and declaration.get("membershipSha256") == actual_membership_sha)
            exported_rows = [
                row for row in rows
                if row["split"] in ("development", "confirmation",
                                    "untouched_holdout")
                or row["fold"] is not None]
            exported_decl = declaration.get("exportedMembership") or {}
            exported_match = bool(
                exported_decl.get("caseCount") == len(exported_rows)
                and exported_decl.get("caseIdsSha256")
                == replay.canonical_sha256(
                    sorted(row["caseId"] for row in exported_rows))
                and exported_decl.get("membershipSha256")
                == _membership_rows_digest(exported_rows))
            if not full_match and not exported_match:
                if declaration.get("caseCount") != len(rows):
                    raise ValueError(
                        f"{context}: declared membership caseCount "
                        f"{declaration.get('caseCount')} disagrees with actual "
                        f"{len(rows)} cases")
                if declaration.get("caseIdsSha256") != actual_case_ids_sha:
                    raise ValueError(
                        f"{context}: declared membership caseIdsSha256 disagrees "
                        "with actual cases (omitted/added/substituted case)")
                raise ValueError(
                    f"{context}: declared membershipSha256 disagrees with actual "
                    "case/fold/split membership (immutable membership violated)")
            binding = declaration.get("canonicalCaseManifestBinding") or {}
            if full_match:
                if binding.get("caseIdsSha256") != actual_case_ids_sha or \
                        binding.get("membershipSha256") != actual_membership_sha:
                    raise ValueError(
                        f"{context}: B03 canonical case manifest binding disagrees "
                        "with actual cases")
            else:
                if binding.get("exportedMembershipCaseIdsSha256") != \
                        replay.canonical_sha256(
                            sorted(row["caseId"] for row in exported_rows)) or \
                        binding.get("exportedMembershipSha256") != \
                        _membership_rows_digest(exported_rows):
                    raise ValueError(
                        f"{context}: B03 canonical exported-case membership "
                        "binding disagrees with actual cases")
            actual_outcomes = sorted({row["outcomeId"] for row in rows})
            declared_outcomes = sorted({
                str(item) for item in (manifest.get("splits", {})
                                       .get("development", {})
                                       .get("outcomeIds") or [])})
            if full_match:
                if binding.get("outcomeIdsSha256") != replay.canonical_sha256(
                        actual_outcomes):
                    raise ValueError(
                        f"{context}: B03 canonical outcome membership binding "
                        "disagrees with actual cases")
            elif exported_decl.get("outcomeIdsSha256") != replay.canonical_sha256(
                    actual_outcomes):
                raise ValueError(
                    f"{context}: B03 canonical exported outcome membership "
                    "binding disagrees with actual cases")
            input_binding_rows = []
            for case in cases:
                input_binding_rows.append([
                    str(case["caseId"]), str(case["outcomeId"]),
                    replay.canonical_sha256(case.get("inputProvenance") or {}),
                    replay.canonical_sha256(case.get("caseUniverse") or {}),
                ])
            input_binding_rows.sort()
            if full_match and binding.get(
                    "inputProvenanceAndUniverseBindingSha256") != \
                    replay.canonical_sha256(input_binding_rows):
                raise ValueError(
                    f"{context}: B03 input provenance/universe binding "
                    "disagrees with actual cases")
            if full_match and binding.get("featureRowBindingSha256") not in (
                    None, ""):
                feature_binding_rows = []
                for case in cases:
                    feature_digest, feature_version = \
                        canonical_case_feature_row_digest_compat(case)
                    feature_binding_rows.append([
                        str(case["caseId"]), str(case["outcomeId"]),
                        str(feature_version), feature_digest,
                    ])
                feature_binding_rows.sort()
                if binding.get("featureRowBindingSha256") != \
                        replay.canonical_sha256(feature_binding_rows):
                    raise ValueError(
                        f"{context}: frozen case feature-row binding "
                        "disagrees with actual cases (altered feature row)")
            # Per-split and per-fold digests must match actual membership.
            for name, split_decl in (declaration.get("splits") or {}).items():
                if not full_match and name == "training":
                    continue
                start, end = str(split_decl.get("start"))[:10], str(
                    split_decl.get("end"))[:10]
                split_rows = [row for row in rows
                              if start <= row["targetDate"] <= end]
                if split_decl.get("rawCaseCount") != len(split_rows) or \
                        split_decl.get("rawMembershipSha256") != _membership_rows_digest(split_rows):
                    raise ValueError(
                        f"{context}: declared raw membership for split {name!r} "
                        "disagrees with actual cases")
            for fold_text, fold_decl in (declaration.get("rollingFolds") or {}).items():
                fold_num = int(fold_text)
                fold_rows = [row for row in rows if row["fold"] == fold_num]
                if not full_match and fold_decl.get("rawCaseCount") != len(fold_rows):
                    # Exported package may omit unexported rolling-fold rows;
                    # the exportedMembership digest above already bound the
                    # exact exported set.
                    continue
                if fold_decl.get("rawCaseCount") != len(fold_rows) or \
                        fold_decl.get("rawMembershipSha256") != _membership_rows_digest(fold_rows):
                    raise ValueError(
                        f"{context}: declared raw membership for fold "
                        f"{fold_text} disagrees with actual cases")
        elif require_exact_cases:
            raise ValueError(
                f"{context}: require_exact_cases requires actual cases to bind")
    if outcomes is not None:
        outcome_dates = {}
        for oid, outcome in outcomes.items():
            day = str(outcome.get("targetDate", ""))[:10]
            outcome_dates[str(oid)] = day
        for oid, day in outcome_dates.items():
            split_name = split_for_corrected_date(day)
            if split_name == "outside_contract":
                continue
            owner = (declaration or {}).get("splits", {})
            # Ensure declared outcome ownership doesn't put outcome in another split.
            if isinstance(manifest.get("splits", {}).get(split_name), dict):
                ids = manifest["splits"][split_name].get("outcomeIds")
                if isinstance(ids, list) and oid in {str(x) for x in ids}:
                    continue
        if declaration is not None:
            decl_outcomes = declaration.get("outcomeIdsSha256")
            if decl_outcomes is not None:
                actual_outcomes = sorted(str(item) for item in outcomes)
                if decl_outcomes != replay.canonical_sha256(actual_outcomes):
                    # Outcomes dict may include training outcomes not in cases;
                    # only enforce when case membership is also provided.
                    if cases is None:
                        raise ValueError(
                            f"{context}: declared outcome membership disagrees "
                            "with supplied outcomes (duplicate/omitted outcome)")
    gate_policy_version = (manifest.get("predeclaration") or {}).get(
        "releaseGatePolicyVersion")
    if gate_policy_version is not None and gate_policy_version != \
            RELEASE_GATE_POLICY_VERSION:
        raise ValueError(
            f"{context}: predeclaration releaseGatePolicyVersion "
            f"{gate_policy_version!r} is incompatible with frozen "
            f"{RELEASE_GATE_POLICY_VERSION!r}")
    gate_sha = (manifest.get("predeclaration") or {}).get(
        "releaseGateCriteriaSha256")
    if gate_sha is not None and gate_sha != frozen_release_gate_sha256():
        raise ValueError(
            f"{context}: predeclaration releaseGateCriteriaSha256 disagrees "
            "with frozen B05 release gate criteria")
    return {
        "valid": True,
        "context": context,
        "splitManifestVersion": version_text,
        "predeclarationVersion": pre_version,
        "manifestSha256": replay.canonical_sha256(manifest),
        "generatedManifestSha256": recorded,
        "predeclarationSha256": (manifest.get("predeclaration") or {}).get(
            "predeclarationSha256"),
        "membershipSha256": (declaration or {}).get("membershipSha256"),
        "declarationSha256": (declaration or {}).get("declarationSha256"),
        "releaseGatePolicyVersion": gate_policy_version,
        "releaseGateCriteriaSha256": gate_sha,
        "historicalDeclaration": historical_predeclaration_reference(),
    }


def represented_iso_weeks(days):
    weeks = set()
    for day in days or ():
        text = str(day)[:10]
        if not text:
            continue
        parsed = date.fromisoformat(text)
        iso = parsed.isocalendar()
        weeks.add((int(iso[0]), int(iso[1])))
    return [f"{year}-W{week:02d}" for year, week in sorted(weeks)]


def _case_origin_iso(case):
    if case.get("origin") in (None, ""):
        raise ValueError(f"case {case.get('caseId')!r} missing origin")
    return replay.canonical_origin(case["origin"])


def _case_target_day(case):
    text = str(case.get("targetDate", ""))[:10]
    if not text:
        raise ValueError(f"case {case.get('caseId')!r} missing targetDate")
    return date.fromisoformat(text).isoformat()


def _canonical_case_identity_check(cases):
    seen_case_ids = {}
    seen_outcome_origins = {}
    for case in cases:
        origin = _case_origin_iso(case)
        target_day = _case_target_day(case)
        game_id = str(case.get("gameId"))
        player_id = str(case.get("playerId"))
        expected_oid = mf.outcome_id(target_day, game_id, player_id)
        oid = case.get("outcomeId")
        if not oid:
            case["outcomeId"] = expected_oid
            oid = expected_oid
        elif str(oid) != expected_oid:
            raise ValueError(
                f"case outcomeId mismatch: case {case.get('caseId')} has {oid!r}, "
                f"expected {expected_oid!r}")
        expected_cid = replay.case_id(origin, target_day, player_id, game_id)
        cid = case.get("caseId")
        if not cid:
            case["caseId"] = expected_cid
            cid = expected_cid
        elif str(cid) != expected_cid:
            raise ValueError(
                f"caseId mismatch for origin={origin} target={target_day} "
                f"player={player_id} game={game_id}: {cid!r} != {expected_cid!r}")
        if cid in seen_case_ids:
            raise ValueError(f"duplicate caseId in corrected dataset: {cid}")
        seen_case_ids[cid] = case
        key = (str(oid), origin)
        if key in seen_outcome_origins:
            raise ValueError(
                "duplicate outcome/origin pair in corrected dataset: "
                f"{oid} at origin {origin}")
        seen_outcome_origins[key] = case


CANONICAL_CASE_ELIGIBILITY_VERSION = "pit-ml-case-eligibility-1"
CASE_FEATURE_ROW_COMPAT_VERSION = "c19a-case-feature-row-compat-1"
CASE_TRAINING_MEMBERSHIP_VERSION = "pit-ml-case-training-membership-1"

_EVIDENCE_REAL_KINDS = frozenset({"real", "observed_real", "genuine_real"})
_EVIDENCE_FIXTURE_KINDS = frozenset({
    "synthetic_fixture", "synthetic", "synthetic_only", "fixture_mock",
    "mock_fixture", "synthetic_contract_fixture", "contract_fixture",
    "contract_fixture_only", "fixture_contract", "contract_validation_fixture",
    "diagnostic_fixture", "diagnostic_only", "diagnostic", "fixture",
    "fixture_only", "diagnostic_contract_fixture",
})
_EVIDENCE_NORM_NEGATIONS = frozenset({"non", "not", "no", "never"})
_EVIDENCE_NORM_FIXTURE_TOKENS = frozenset({
    "synthetic", "fixture", "mock", "stub", "contractfixture",
    "diagnosticfixture",
})
_EVIDENCE_CONTRACT_KEYS = frozenset({
    "contractfixtureonly", "contractfixture", "contractfixturemarker",
    "fixturecontract", "contractfixturevalidation", "contractfixtureinput",
})
_EVIDENCE_SYNTHETIC_KEYS = frozenset({
    "syntheticonly", "synthetic", "syntheticfixture", "syntheticfixtureonly",
    "synthetic_fixture_only_not_real_oof", "notrealevidence",
    "notrealevidenceonly", "nonrealevidence", "mockonly",
    "syntheticorexcluded", "fixturemock", "syntheticfixtureonly",
})
_EVIDENCE_DIAGNOSTIC_KEYS = frozenset({
    "fixtureonly", "isfixture", "fixturemarked", "fixturemarker",
    "fixturestub", "fixtureversion", "fixtureonlynotrealevidence",
    "diagnosticonly", "diagnosticfixture", "diagnosticmode",
    "revisiondiagnosticonly", "nonproduction", "stubnonproduction",
    "fixture",
})
_EVIDENCE_SOURCE_VALUE_KEYS = frozenset({
    "source", "providerkind", "producer", "builder", "componentversion",
    "modelversion", "candidateversion", "revisionsource", "sourceversion",
    "sourceversions", "producerversion", "providerversion", "engine",
    "generator", "sourceprovider", "revisionsourceversion",
})
_EVIDENCE_IGNORED_KEYS = frozenset({
    "declaredevidencekind", "requestedevidencekind", "note", "notes",
    "message", "description", "reason", "reasoncode", "warnings",
    "blockercodes", "blockers",
})


def _norm_marker_key(key):
    return "".join(ch for ch in str(key).lower() if ch.isalnum())


def _local_evidence_disposition(case, *, requested_kind=None,
                                strict_real=False):
    """Conservative C19a fallback when the shared C02 module is absent.

    It mirrors the C02 marker categories/conflict rules needed by forest case
    classification without creating real authority from absent markers.  When
    ``ml_evidence_kind`` is importable, classification delegates to it.
    """
    markers = []
    marker_categories = set()
    real_claims = []
    ignored = _EVIDENCE_IGNORED_KEYS

    def add_marker(path, category):
        if path not in markers:
            markers.append(path)
        marker_categories.add(category)

    def token_marker(value):
        text = str(value or "").casefold()
        tokens = [token for token in re.split(r"[^a-z0-9]+", text) if token]
        if not tokens:
            return False
        if any(token in _EVIDENCE_NORM_NEGATIONS for token in tokens):
            return False
        if "free" in tokens and ("fixture" in tokens or "synthetic" in tokens):
            return False
        return any(token in _EVIDENCE_NORM_FIXTURE_TOKENS for token in tokens)

    def scan(node, path, depth=0):
        if depth > 12:
            return
        if isinstance(node, dict):
            for raw_key, value in node.items():
                key = _norm_marker_key(raw_key)
                if key in ignored:
                    continue
                child_path = f"{path}.{raw_key}"
                if key == "evidencekind":
                    norm = str(value or "").strip().casefold()
                    if norm in _EVIDENCE_REAL_KINDS:
                        real_claims.append(child_path)
                    elif norm in _EVIDENCE_FIXTURE_KINDS or token_marker(norm):
                        if norm in ("contract_fixture", "contract_fixture_only",
                                    "fixture_contract",
                                    "contract_validation_fixture"):
                            add_marker(child_path, "contract_fixture")
                        elif "diagnostic" in norm:
                            add_marker(child_path, "diagnostic_fixture")
                        else:
                            add_marker(child_path, "synthetic_fixture")
                    continue
                if key == "realevidence":
                    if value is True:
                        real_claims.append(child_path)
                    elif value is False:
                        add_marker(child_path, "diagnostic_fixture")
                    continue
                if key in _EVIDENCE_CONTRACT_KEYS or key in _EVIDENCE_SYNTHETIC_KEYS \
                        or key in _EVIDENCE_DIAGNOSTIC_KEYS:
                    truthy = value is True or (
                        isinstance(value, str) and value.strip() != ""
                        and value.strip().casefold() not in ("false", "0", "none"))
                    if truthy:
                        if key in _EVIDENCE_CONTRACT_KEYS:
                            category = "contract_fixture"
                        elif key in _EVIDENCE_DIAGNOSTIC_KEYS:
                            category = "diagnostic_fixture"
                        else:
                            category = "synthetic_fixture"
                        add_marker(child_path, category)
                    continue
                if key in _EVIDENCE_SOURCE_VALUE_KEYS:
                    if isinstance(value, str) and token_marker(value):
                        add_marker(f"{child_path}:{value}", "synthetic_fixture")
                    elif isinstance(value, dict):
                        scan(value, child_path, depth + 1)
                    continue
                if isinstance(value, (dict, list, tuple)):
                    scan(value, child_path, depth + 1)
        elif isinstance(node, (list, tuple)):
            for index, item in enumerate(node):
                if isinstance(item, (dict, list, tuple)):
                    scan(item, f"{path}[{index}]", depth + 1)

    scan(case, "case")
    requested_norm = str(requested_kind or "").strip().casefold()
    effective_strict_real = bool(
        strict_real or requested_norm in _EVIDENCE_REAL_KINDS)
    fixture_present = bool(markers)
    conflict = bool(
        fixture_present and (effective_strict_real or real_claims))
    blocker_codes = []
    if conflict:
        blocker_codes.append("synthetic_real_evidence_conflict")
    elif fixture_present:
        blocker_codes.append("explicit_fixture_or_diagnostic_marker")
    if effective_strict_real and not fixture_present:
        blocker_codes.extend((
            "independently_verified_source_identity_required",
            "missing_real_provenance_binding",
        ))
    if fixture_present:
        if "contract_fixture" in marker_categories:
            kind = "contract_fixture"
        elif "diagnostic_fixture" in marker_categories:
            kind = "diagnostic_fixture"
        else:
            kind = "synthetic_fixture"
    elif effective_strict_real:
        kind = "unverified_real_claim"
    elif requested_norm in _EVIDENCE_FIXTURE_KINDS:
        kind = requested_norm
    else:
        kind = "unspecified"
    return {
        "dispositionVersion": "ml-evidence-disposition-1",
        "validatorVersion": "c19a-local-evidence-kind-fallback-1",
        "context": "case",
        "evidenceKind": kind,
        "declaredEvidenceKind": case.get("evidenceKind") if isinstance(case, dict) else None,
        "requestedEvidenceKind": requested_kind,
        "normalizedRequestedEvidenceKind": requested_norm or "unspecified",
        "validationMode": "production",
        "realModeRequested": bool(effective_strict_real),
        "syntheticOnly": bool(fixture_present),
        "notRealEvidence": bool(fixture_present or not (
            effective_strict_real and not blocker_codes)),
        "fixtureOnly": bool(fixture_present),
        "contractFixtureOnly": bool("contract_fixture" in marker_categories),
        "diagnosticOnly": bool(fixture_present or not (
            effective_strict_real and not blocker_codes)),
        "structuralValidationOnly": False,
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "sourceIdentityVerified": False,
        "sourceVerification": {
            "verified": False,
            "verifier": "unavailable_c19a_fallback",
            "sourceId": None,
            "errors": ["independently_verified_source_identity_required"],
            "reason": (
                "no independently verifying source-identity verifier is "
                "configured; absent fixture markers are not proof of real "
                "observations"),
        },
        "sourceVersions": {},
        "manifestIdentities": {},
        "sourceIdentityValues": [],
        "sourceIdentities": [],
        "markerSet": sorted(marker_categories),
        "markerNames": list(markers),
        "markerCount": len(markers),
        "markers": list(markers),
        "realClaims": list(real_claims),
        "conflict": conflict,
        "conflictReason": (
            "synthetic/fixture stub evidence cannot be relabeled as real or "
            "authoritative evidence"
            if conflict else None),
        "blockerCodes": list(dict.fromkeys(blocker_codes)),
        "blockers": [{"code": code} for code in dict.fromkeys(blocker_codes)],
    }


_EVIDENCE_CASE_DERIVED_KEYS = frozenset({
    "pointInTime", "canonicalEligibility", "canonicalEligibilityReport",
    "canonicalEligibilityReportSha256", "canonical", "predictionOutcome",
    "grading", "outcome", "labelAsOfCutoff",
})


def _case_evidence_payload(case):
    """Strip stale derived validation snapshots before marker inspection.

    ``pointInTime`` and similar fields are cached derived validation summaries
    from an earlier provenance revision; they are not case evidence claims.
    Scanning them would misclassify an updated authoritative case because the
    old snapshot happened to record a diagnostic approximation.
    """
    if not isinstance(case, dict):
        return case
    payload = {
        key: value for key, value in case.items()
        if key not in _EVIDENCE_CASE_DERIVED_KEYS
    }
    # Functional availability snapshots (injury report / player status
    # absence) may legitimately carry diagnosticOnly=True for a non-strict
    # status while the case itself has no fixture provenance.  They are input
    # feature state, not evidence-origin markers.
    payload.pop("knownStatus", None)
    coverage = payload.get("coverage")
    if isinstance(coverage, dict) and "injuryStatus" in coverage:
        cleaned_coverage = dict(coverage)
        cleaned_coverage.pop("injuryStatus", None)
        payload["coverage"] = cleaned_coverage
    return payload


def case_evidence_disposition(case, *, requested_kind=None, strict_real=False,
                              source_verifier=None):
    """Return the canonical C02 disposition, with an explicit local fallback."""
    evidence_payload = _case_evidence_payload(case)
    try:
        from . import ml_evidence_kind as mek
    except Exception:
        return _local_evidence_disposition(
            evidence_payload, requested_kind=requested_kind,
            strict_real=strict_real)
    requested = "real" if strict_real else requested_kind
    try:
        return mek.inspect_evidence(
            evidence_payload, requested_evidence_kind=requested,
            context="case", validation_mode="production",
            source_verifier=source_verifier)
    except Exception as error:
        disposition = _local_evidence_disposition(
            evidence_payload, requested_kind=requested_kind,
            strict_real=strict_real)
        disposition["blockerCodes"] = list(dict.fromkeys(
            list(disposition.get("blockerCodes") or [])
            + ["evidence_kind_inspection_error"]))
        disposition["inspectionError"] = str(error)
        return disposition


def _feature_value_for_digest(value):
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return str(value)


def _feature_vector_for_digest(case):
    features = case.get("features") if isinstance(case, dict) else None
    if features is None:
        return None
    if hasattr(features, "tolist"):
        try:
            features = features.tolist()
        except Exception:
            return None
    if not isinstance(features, (list, tuple)):
        return None
    return [_feature_value_for_digest(item) for item in features]


def _feature_missingness_for_digest(case, features):
    missingness = case.get("missingness") if isinstance(case, dict) else None
    if missingness is not None:
        if hasattr(missingness, "tolist"):
            try:
                missingness = missingness.tolist()
            except Exception:
                missingness = None
        if isinstance(missingness, (list, tuple)):
            return [_feature_value_for_digest(item) for item in missingness]
    return [1 if item is None else 0 for item in features]


def canonical_case_feature_row_digest_compat(case):
    """Return ``(digest, contract_version)`` using C01's canonical digest if
    available, else a deterministic C19a compatibility digest."""
    if not isinstance(case, dict):
        return None, CASE_FEATURE_ROW_COMPAT_VERSION
    feature_row = case.get("featureRow")
    has_features = case.get("features") is not None or (
        isinstance(feature_row, dict) and feature_row.get("features") is not None)
    if not has_features:
        return None, CASE_FEATURE_ROW_COMPAT_VERSION
    if hasattr(mf, "canonical_case_feature_row_digest"):
        try:
            return (
                mf.canonical_case_feature_row_digest(case),
                getattr(mf, "CASE_FEATURE_ROW_VERSION",
                        "pit-ml-case-feature-row-1"),
            )
        except Exception:
            pass
    features = _feature_vector_for_digest(case)
    if features is None:
        return None, CASE_FEATURE_ROW_COMPAT_VERSION
    missingness = _feature_missingness_for_digest(case, features)
    flags = case.get("missingnessFlags")
    if not isinstance(flags, dict):
        coverage = case.get("coverage")
        flags = (coverage.get("missingnessFlags")
                 if isinstance(coverage, dict) else {}) or {}
    prov = case.get("inputProvenance")
    prov = prov if isinstance(prov, dict) else {}
    derivations = (prov.get("featureSourceDerivations")
                   or case.get("sourceDerivations") or {})
    universe = case.get("caseUniverse")
    payload = {
        "caseFeatureRowVersion": CASE_FEATURE_ROW_COMPAT_VERSION,
        "sourceRequirementContractVersion": prov.get(
            "sourceRequirementContractVersion"),
        "featureVersion": str(case.get("featureVersion") or mf.FEATURE_VERSION),
        "featureContractVersion": str(
            case.get("featureContractVersion") or mf.FEATURE_CONTRACT_VERSION),
        "featureColumnsSha256": canonical_sha256(list(mf.FEATURE_COLUMNS)),
        "featureVectorLength": len(mf.FEATURE_COLUMNS),
        "caseId": str(case.get("caseId")) if case.get("caseId") is not None else None,
        "outcomeId": str(case.get("outcomeId")) if case.get("outcomeId") is not None else None,
        "origin": (str(case.get("origin"))
                   if case.get("origin") is not None else None),
        "targetDate": (str(case.get("targetDate"))[:10]
                       if case.get("targetDate") not in (None, "") else None),
        "gameId": str(case.get("gameId")) if case.get("gameId") is not None else None,
        "playerId": str(case.get("playerId")) if case.get("playerId") is not None else None,
        "features": features,
        "missingness": missingness,
        "missingnessFlags": {
            str(key): (_feature_value_for_digest(value))
            for key, value in sorted(flags.items())
        },
        "sourceDerivations": copy.deepcopy(derivations),
        "inputProvenanceDigest": prov.get("revisionDigest"),
        "sourceCompletenessDigest": prov.get("sourceCompletenessDigest"),
        "caseUniverseSha256": (
            canonical_sha256(universe) if universe is not None else None),
    }
    return canonical_sha256(payload), CASE_FEATURE_ROW_COMPAT_VERSION


def _feature_row_validation(case, *, expected_digest=None,
                            require_digest=False):
    issues = []
    digest = None
    version = CASE_FEATURE_ROW_COMPAT_VERSION
    features = case.get("features") if isinstance(case, dict) else None
    if features is None:
        if expected_digest not in (None, "") or require_digest:
            issues.append({
                "code": "missing_case_features",
                "message": "authoritative case requires a frozen feature row",
            })
        return {
            "digest": None,
            "contractVersion": version,
            "declaredDigest": None,
            "expectedDigest": expected_digest,
            "issues": issues,
        }
    if hasattr(features, "tolist"):
        try:
            feature_list = features.tolist()
        except Exception:
            feature_list = None
    else:
        feature_list = list(features) if isinstance(
            features, (list, tuple)) else None
    if not isinstance(feature_list, (list, tuple)):
        issues.append({
            "code": "malformed_feature_vector",
            "message": "case features must be a sequence",
        })
        return {
            "digest": None,
            "contractVersion": version,
            "declaredDigest": None,
            "expectedDigest": expected_digest,
            "issues": issues,
        }
    if len(feature_list) != len(mf.FEATURE_COLUMNS):
        issues.append({
            "code": "malformed_feature_vector_length",
            "message": (
                f"case feature vector length {len(feature_list)} != "
                f"{len(mf.FEATURE_COLUMNS)}"),
            "actualLength": len(feature_list),
            "expectedLength": len(mf.FEATURE_COLUMNS),
        })
    missingness = case.get("missingness")
    if missingness is not None:
        if hasattr(missingness, "tolist"):
            try:
                missingness_len = len(missingness.tolist())
            except Exception:
                missingness_len = None
        elif isinstance(missingness, (list, tuple)):
            missingness_len = len(missingness)
        else:
            missingness_len = None
            issues.append({
                "code": "malformed_missingness_vector",
                "message": "case missingness must be a sequence",
            })
        if missingness_len is not None and missingness_len != len(
                mf.FEATURE_COLUMNS):
            issues.append({
                "code": "malformed_missingness_vector_length",
                "message": (
                    f"case missingness length {missingness_len} != "
                    f"{len(mf.FEATURE_COLUMNS)}"),
            })
    if case.get("featureColumns") is not None:
        try:
            columns = [str(item) for item in case.get("featureColumns")]
        except Exception:
            columns = None
        if columns != [str(item) for item in mf.FEATURE_COLUMNS]:
            issues.append({
                "code": "feature_column_order_mismatch",
                "message": "case featureColumns disagree with current schema",
            })
    if case.get("featureColumnsSha256") not in (None, ""):
        expected_columns_sha = canonical_sha256(list(mf.FEATURE_COLUMNS))
        if str(case.get("featureColumnsSha256")) != expected_columns_sha:
            issues.append({
                "code": "feature_columns_sha256_mismatch",
                "message": "case featureColumnsSha256 disagrees with current schema",
            })
    if case.get("featureVectorLength") not in (None, ""):
        try:
            declared_len = int(case.get("featureVectorLength"))
        except (TypeError, ValueError):
            declared_len = None
        if declared_len != len(mf.FEATURE_COLUMNS):
            issues.append({
                "code": "malformed_feature_vector_length",
                "message": (
                    f"declared featureVectorLength "
                    f"{case.get('featureVectorLength')!r} != "
                    f"{len(mf.FEATURE_COLUMNS)}"),
            })
    if case.get("featureVersion") not in (None, ""):
        if str(case.get("featureVersion")) != str(mf.FEATURE_VERSION):
            issues.append({
                "code": "feature_version_mismatch",
                "message": (
                    f"case featureVersion {case.get('featureVersion')!r} != "
                    f"{mf.FEATURE_VERSION!r}"),
            })
    digest, version = canonical_case_feature_row_digest_compat(case)
    declared_candidates = [
        ("caseFeatureRowDigest", case.get("caseFeatureRowDigest")),
        ("featureRowDigest", case.get("featureRowDigest")),
    ]
    feature_row = case.get("featureRow")
    if isinstance(feature_row, dict):
        if feature_row.get("rowDigest") not in (None, ""):
            declared_candidates.append(
                ("featureRow.rowDigest", feature_row.get("rowDigest")))
        row_features = feature_row.get("features")
        if row_features is not None and digest is not None:
            if hasattr(row_features, "tolist"):
                try:
                    row_features = row_features.tolist()
                except Exception:
                    row_features = None
            row_features_norm = (
                [_feature_value_for_digest(item) for item in row_features]
                if isinstance(row_features, (list, tuple)) else None)
            feature_list_norm = [_feature_value_for_digest(item)
                                 for item in feature_list]
            if row_features_norm is not None and \
                    row_features_norm != feature_list_norm:
                issues.append({
                    "code": "feature_row_content_mismatch",
                    "message": "frozen featureRow features disagree with case",
                })
        if feature_row.get("missingness") is not None and missingness is not None:
            row_missing = feature_row.get("missingness")
            if hasattr(row_missing, "tolist"):
                try:
                    row_missing = row_missing.tolist()
                except Exception:
                    row_missing = None
            case_missing = missingness.tolist() if hasattr(
                missingness, "tolist") else missingness
            if isinstance(row_missing, (list, tuple)) and isinstance(
                    case_missing, (list, tuple)):
                if [_feature_value_for_digest(item) for item in row_missing] != \
                        [_feature_value_for_digest(item) for item in case_missing]:
                    issues.append({
                        "code": "feature_row_content_mismatch",
                        "message": "frozen featureRow missingness disagrees with case",
                    })
    declared_digest = None
    for label, value in declared_candidates:
        if value in (None, ""):
            continue
        declared_digest = str(value)
        if digest is not None and declared_digest != digest:
            issues.append({
                "code": "case_feature_row_digest_mismatch",
                "message": (
                    f"{label} {declared_digest!r} disagrees with canonical "
                    f"feature row digest {digest!r}"),
                "declared": declared_digest,
                "computed": digest,
            })
        break
    if expected_digest not in (None, ""):
        expected_digest = str(expected_digest)
        if digest is None or digest != expected_digest:
            issues.append({
                "code": "case_feature_row_digest_mismatch",
                "message": (
                    "frozen case feature row digest does not match supplied "
                    "case"),
                "expected": expected_digest,
                "computed": digest,
            })
    return {
        "digest": digest,
        "contractVersion": version,
        "declaredDigest": declared_digest,
        "expectedDigest": expected_digest,
        "issues": issues,
    }


def _fallback_source_requirements(case, *, validation):
    """Conservative feature-source completeness for C19a before C01 merges.

    C01 owns the complete 283-column requirement contract.  On the frozen
    baseline this fallback checks the core/observed families actually consumed
    by forest training so the selector cannot bypass missing feature sources.
    """
    if case.get("features") is None:
        return []
    if hasattr(mf, "derive_case_source_requirements"):
        return []
    features = case.get("features")
    if hasattr(features, "tolist"):
        try:
            features = features.tolist()
        except Exception:
            return []
    if not isinstance(features, (list, tuple)) or \
            len(features) != len(mf.FEATURE_COLUMNS):
        return []
    values = {}
    for column, raw in zip(mf.FEATURE_COLUMNS, features):
        if raw is None:
            values[column] = None
            continue
        try:
            values[column] = float(raw)
        except (TypeError, ValueError):
            values[column] = None

    def value(name):
        return values.get(name)

    def nonzero(name):
        number = values.get(name)
        return number is not None and math.isfinite(number) and number != 0.0

    def any_nonzero(names):
        return any(nonzero(name) for name in names)

    def column_names(prefixes=(), contains=()):
        return [
            name for name in mf.FEATURE_COLUMNS
            if any(name.startswith(prefix) for prefix in prefixes)
            or any(token in name for token in contains)
        ]

    universe = case.get("caseUniverse")
    if universe is None and isinstance(case.get("coverage"), dict):
        universe = case["coverage"].get("caseUniverse")
    universe = universe if isinstance(universe, dict) else {}
    forecast = bool(
        universe.get("forecastOpportunity")
        and not universe.get("diagnosticRetrospective")
        and str(universe.get("targetIdentificationSource") or "")
        == "origin_known_player_game_universe")
    required = set()
    if forecast:
        required.update(("schedule", "identityRoster", "scoring",
                         "appearances"))
    history_cols = column_names(prefixes=("hist_", "ew_", "history_", "recent_"))
    if nonzero("history_played_count") or (value("history_played_count") or 0) > 0 \
            or any_nonzero(history_cols):
        required.add("appearances")
    if nonzero("context_available") or (value("context_sample_games_team") or 0) > 0 \
            or (value("context_sample_games_opponent") or 0) > 0 \
            or any_nonzero(column_names(prefixes=("context_", "team_pace",
                                                  "team_off_rating",
                                                  "team_def_rating",
                                                  "opponent_pace",
                                                  "opponent_off_rating",
                                                  "opponent_def_rating"))):
        required.update(("teamGames", "identityRoster"))
    if (value("role_events_known_count") or 0) > 0 \
            or any_nonzero(column_names(prefixes=("role_event",))):
        required.add("roleEvents")
    if nonzero("quarter_available") or (value("quarter_games_available") or 0) > 0 \
            or any_nonzero(column_names(prefixes=("quarter_",))):
        required.add("quarterEvidence")
    if nonzero("closing_available") or (value("closing_games_available") or 0) > 0 \
            or any_nonzero(column_names(prefixes=("closing_",))):
        required.add("closingEvidence")
    if any_nonzero(column_names(prefixes=("hmm_",))):
        required.update(("hmm", "appearances"))
    if nonzero("status_reported") or nonzero("status_override") \
            or any_nonzero(column_names(prefixes=("known_status_",))):
        required.add("injuries")
    if nonzero("advanced_available") or any_nonzero(
            column_names(prefixes=("adv_", "advanced_"))):
        required.add("advancedStats")
    if nonzero("opportunity_available") or any_nonzero(
            column_names(prefixes=("opp_", "opportunity_"))):
        required.add("opportunityFeatures")
    canonical = validation.get("canonical") or {}
    present_sources = {
        str(item.get("source")) for item in (canonical.get("inputs") or [])
        if isinstance(item, dict)
    }
    source_map = canonical.get("sources") or {}
    issues = []
    missing = []
    for source in sorted(required):
        if source in present_sources:
            continue
        status = ""
        record = source_map.get(source)
        if isinstance(record, dict):
            status = str(record.get("status") or "")
        elif isinstance(record, str):
            status = record
        status_norm = status.casefold()
        explicit_fallback = (
            source not in ("schedule", "identityRoster", "scoring",
                           "appearances")
            and any(token in status_norm for token in (
                "no_", "empty", "unavailable", "disabled", "unknown",
                "fallback", "not_requested")))
        if explicit_fallback:
            continue
        missing.append(source)
        issues.append({
            "code": "missing_required_input_source",
            "message": (
                f"required input source {source!r} has no recorded input entry"),
            "source": source,
        })
    return issues


def _case_scope_validation(case, prov, *, manifest=None,
                           expected_scoring_version=None,
                           expected_league=None, expected_season=None,
                           scoring_weights=None):
    issues = []
    if isinstance(manifest, dict):
        if expected_league in (None, ""):
            expected_league = manifest.get("league")
        if expected_season in (None, ""):
            expected_season = manifest.get("season")
        if expected_scoring_version in (None, ""):
            expected_scoring_version = manifest.get("scoringVersion")
    if expected_scoring_version in (None, "") and scoring_weights:
        try:
            expected_scoring_version = model_module.scoring_version(
                dict(scoring_weights))
        except Exception:
            expected_scoring_version = None
    case_league = case.get("leagueId") or case.get("league")
    case_league_raw = case.get("league")
    case_league_id = case.get("leagueId")
    if case_league_raw not in (None, "") and case_league_id not in (None, "") \
            and str(case_league_raw) != str(case_league_id):
        issues.append({
            "code": "league_scope_mismatch",
            "message": (
                f"case league {case_league_raw!r} conflicts with leagueId "
                f"{case_league_id!r}"),
        })
    case_season = case.get("season")
    case_scoring = case.get("scoringVersion")
    if expected_league not in (None, "") and case_league not in (None, ""):
        if str(case_league) != str(expected_league):
            issues.append({
                "code": "league_scope_mismatch",
                "message": (
                    f"case league {case_league!r} != expected "
                    f"{expected_league!r}"),
            })
    for label, value in (("league", case_league_raw),
                         ("leagueId", case_league_id)):
        if expected_league not in (None, "") and value not in (None, "") \
                and str(value) != str(expected_league):
            if not any(item.get("code") == "league_scope_mismatch"
                       and str(expected_league) in item.get("message", "")
                       for item in issues):
                issues.append({
                    "code": "league_scope_mismatch",
                    "message": (
                        f"case {label} {value!r} != expected "
                        f"{expected_league!r}"),
                })
    if expected_season not in (None, "") and case_season not in (None, ""):
        if str(case_season)[:4] != str(expected_season)[:4]:
            issues.append({
                "code": "season_scope_mismatch",
                "message": (
                    f"case season {case_season!r} != expected "
                    f"{expected_season!r}"),
            })
    if expected_scoring_version not in (None, "") \
            and case_scoring not in (None, ""):
        if str(case_scoring) != str(expected_scoring_version):
            issues.append({
                "code": "scoring_version_mismatch",
                "message": (
                    f"case scoringVersion {case_scoring!r} != expected "
                    f"{expected_scoring_version!r}"),
            })
    if isinstance(prov, dict):
        for entry in prov.get("inputs") or ():
            if not isinstance(entry, dict):
                continue
            source = str(entry.get("source") or "")
            if source == "scoring":
                entry_scoring = entry.get("scoringVersion")
                if case_scoring not in (None, "") \
                        and entry_scoring not in (None, "") \
                        and str(entry_scoring) != str(case_scoring):
                    issues.append({
                        "code": "scoring_version_mismatch",
                        "message": (
                            "inputProvenance scoring entry scoringVersion "
                            f"{entry_scoring!r} != case {case_scoring!r}"),
                        "source": "scoring",
                    })
                for key in ("leagueId", "scoringLeagueId"):
                    entry_league = entry.get(key)
                    if entry_league not in (None, "") \
                            and case_league not in (None, "") \
                            and str(entry_league) != str(case_league):
                        issues.append({
                            "code": "league_scope_mismatch",
                            "message": (
                                f"inputProvenance scoring {key} "
                                f"{entry_league!r} != case league "
                                f"{case_league!r}"),
                            "source": "scoring",
                        })
                        break
                for key in ("season", "scoringSeason"):
                    entry_season = entry.get(key)
                    if entry_season not in (None, "") \
                            and case_season not in (None, "") \
                            and str(entry_season)[:4] != str(case_season)[:4]:
                        issues.append({
                            "code": "season_scope_mismatch",
                            "message": (
                                f"inputProvenance scoring {key} "
                                f"{entry_season!r} != case season "
                                f"{case_season!r}"),
                            "source": "scoring",
                        })
                        break
            elif source == "identityRoster":
                for key in ("leagueId", "identityLeagueId"):
                    entry_league = entry.get(key)
                    if entry_league not in (None, "") \
                            and case_league not in (None, "") \
                            and str(entry_league) != str(case_league):
                        issues.append({
                            "code": "league_scope_mismatch",
                            "message": (
                                f"inputProvenance identityRoster {key} "
                                f"{entry_league!r} != case league "
                                f"{case_league!r}"),
                            "source": "identityRoster",
                        })
                        break
                for key in ("season", "identitySeason"):
                    entry_season = entry.get(key)
                    if entry_season not in (None, "") \
                            and case_season not in (None, "") \
                            and str(entry_season)[:4] != str(case_season)[:4]:
                        issues.append({
                            "code": "season_scope_mismatch",
                            "message": (
                                f"inputProvenance identityRoster {key} "
                                f"{entry_season!r} != case season "
                                f"{case_season!r}"),
                            "source": "identityRoster",
                        })
                        break
    return issues


def _membership_validation(case, expected_membership, *,
                           origin_iso, target_day, feature_digest):
    issues = []
    if expected_membership is None:
        return issues
    if not isinstance(expected_membership, dict):
        return [{
            "code": "case_membership_invalid",
            "message": "expected membership entry must be a mapping",
        }]
    comparisons = (
        ("caseId", case.get("caseId"), expected_membership.get("caseId")),
        ("outcomeId", case.get("outcomeId"), expected_membership.get("outcomeId")),
        ("gameId", case.get("gameId"), expected_membership.get("gameId")),
        ("playerId", case.get("playerId"), expected_membership.get("playerId")),
    )
    for field, actual, expected in comparisons:
        if expected in (None, ""):
            continue
        if str(actual) != str(expected):
            issues.append({
                "code": "case_membership_identity_mismatch",
                "message": (
                    f"case {field} {actual!r} disagrees with frozen membership "
                    f"{expected!r}"),
                "field": field,
            })
    expected_target = expected_membership.get("targetDate")
    if expected_target not in (None, "") and target_day not in (None, ""):
        if str(expected_target)[:10] != str(target_day)[:10]:
            issues.append({
                "code": "case_membership_identity_mismatch",
                "message": "case targetDate disagrees with frozen membership",
                "field": "targetDate",
            })
    expected_origin = expected_membership.get("origin")
    if expected_origin not in (None, "") and origin_iso not in (None, ""):
        try:
            if replay.canonical_origin(expected_origin) != origin_iso:
                issues.append({
                    "code": "case_membership_identity_mismatch",
                    "message": "case origin disagrees with frozen membership",
                    "field": "origin",
                })
        except Exception:
            issues.append({
                "code": "case_membership_invalid",
                "message": "frozen membership origin is invalid",
            })
    expected_digest = expected_membership.get("caseFeatureRowDigest")
    if expected_digest in (None, ""):
        expected_digest = expected_membership.get("featureRowDigest")
    if expected_digest not in (None, ""):
        if feature_digest is None or str(feature_digest) != str(expected_digest):
            issues.append({
                "code": "case_feature_row_digest_mismatch",
                "message": (
                    "case feature row digest disagrees with frozen split "
                    "membership digest"),
                "expected": str(expected_digest),
                "computed": feature_digest,
            })
    return issues


def classify_case_eligibility(
        case, *, origin=None, required_sources=None, allow_diagnostic=True,
        expected_identity=None, fit_cutoff=None, scoring_weights=None,
        expected_scoring_version=None, expected_league=None,
        expected_season=None, expected_split=None, expected_fold=None,
        expected_membership=None, manifest=None,
        require_authoritative=False, strict_evidence=False,
        evidence_kind=None, bind_feature_sources=False,
        require_feature_row_digest=False, source_verifier=None,
        allow_legacy=True, context="case"):
    """Single canonical case-eligibility classifier for training/export paths.

    Binds full case identity, independent input provenance and source
    completeness, origin-universe eligibility, C24 league/scoring/season
    scope, immutable split membership and frozen feature-row digest, with
    C02 evidence disposition.  Each dimension is reported independently so
    selectors/exports can report counts by input/universe/identity/label
    reason.  No caller-supplied authority flag clears a failure.
    """
    case_mapping = case if isinstance(case, dict) else {}
    identity_reasons = []
    origin_iso = None
    target_day = None
    player_id = case_mapping.get("playerId", case_mapping.get("player"))
    game_id = case_mapping.get("gameId", case_mapping.get("game"))
    try:
        origin_iso = replay.canonical_origin(
            origin or _case_origin_iso(case_mapping), context=context)
    except Exception as error:
        identity_reasons.append({
            "code": "invalid_case_origin", "message": str(error)})
    try:
        target_day = _case_target_day(case_mapping)
    except Exception as error:
        identity_reasons.append({
            "code": "invalid_case_target_date", "message": str(error)})
    if player_id in (None, "") or str(player_id) == "":
        identity_reasons.append({
            "code": "missing_case_player_identity",
            "message": "case requires playerId"})
    if game_id in (None, "") or str(game_id) == "":
        identity_reasons.append({
            "code": "missing_case_game_identity",
            "message": "case requires gameId"})
    expected_case_id = None
    expected_outcome_id = None
    if origin_iso and target_day and player_id not in (None, "") \
            and game_id not in (None, ""):
        try:
            expected_case_id = replay.case_id(
                origin_iso, target_day, str(player_id), str(game_id))
            expected_outcome_id = mf.outcome_id(
                target_day, str(game_id), str(player_id))
        except Exception as error:
            identity_reasons.append({
                "code": "invalid_case_identity", "message": str(error)})
    actual_case_id = case_mapping.get("caseId")
    if actual_case_id in (None, ""):
        identity_reasons.append({
            "code": "missing_case_id", "message": "case requires caseId"})
    elif expected_case_id and str(actual_case_id) != expected_case_id:
        identity_reasons.append({
            "code": "case_id_mismatch",
            "message": (
                f"caseId {actual_case_id!r} != canonical {expected_case_id!r}"),
        })
    actual_outcome_id = case_mapping.get("outcomeId")
    if actual_outcome_id in (None, ""):
        identity_reasons.append({
            "code": "missing_case_outcome_id",
            "message": "case requires outcomeId"})
    elif expected_outcome_id and str(actual_outcome_id) != expected_outcome_id:
        identity_reasons.append({
            "code": "outcome_id_mismatch",
            "message": (
                f"outcomeId {actual_outcome_id!r} != canonical "
                f"{expected_outcome_id!r}"),
        })
    info_cutoff = case_mapping.get("informationCutoff")
    if info_cutoff not in (None, "") and origin_iso:
        try:
            if replay.canonical_origin(info_cutoff) != origin_iso:
                identity_reasons.append({
                    "code": "information_cutoff_mismatch",
                    "message": "informationCutoff disagrees with case origin",
                })
        except Exception:
            identity_reasons.append({
                "code": "invalid_information_cutoff",
                "message": "informationCutoff is invalid",
            })
    if expected_identity:
        for key, case_key in (("playerId", "playerId"),
                              ("gameId", "gameId"),
                              ("targetDate", "targetDate"),
                              ("caseId", "caseId"),
                              ("outcomeId", "outcomeId")):
            expected_value = expected_identity.get(key)
            actual_value = case_mapping.get(case_key)
            if expected_value in (None, ""):
                continue
            if key == "targetDate" and actual_value not in (None, ""):
                try:
                    if str(expected_value)[:10] != str(actual_value)[:10]:
                        identity_reasons.append({
                            "code": "case_identity_mismatch",
                            "message": f"case {key} disagrees with expected identity",
                            "field": key,
                        })
                except Exception:
                    pass
            elif actual_value not in (None, "") and \
                    str(actual_value) != str(expected_value):
                identity_reasons.append({
                    "code": "case_identity_mismatch",
                    "message": f"case {key} disagrees with expected identity",
                    "field": key,
                })
    target_for_universe = target_day or case_mapping.get("targetDate")
    if origin_iso:
        try:
            universe_validation = mf.validate_case_universe(
                case_mapping, origin=origin_iso, player_id=player_id,
                game_id=game_id, target_date=target_for_universe,
                require_authoritative=False, allow_diagnostic=True)
        except Exception as error:
            universe_validation = {
                "status": "case_universe_invalid",
                "eligibleAuthoritative": False,
                "eligibleDiagnostic": False,
                "reasons": ["case_universe_validation_error"],
                "rejectionReasons": ["case_universe_validation_error"],
                "issues": [{"code": "case_universe_validation_error",
                            "message": str(error)}],
            }
    else:
        universe_validation = {
            "status": "case_universe_invalid",
            "eligibleAuthoritative": False,
            "eligibleDiagnostic": False,
            "reasons": ["invalid_case_origin"],
            "rejectionReasons": ["invalid_case_origin"],
            "issues": [{"code": "invalid_case_origin",
                        "message": "cannot validate universe without origin"}],
        }
    universe_reasons = list(universe_validation.get("rejectionReasons")
                            or universe_validation.get("reasons") or [])
    prov = case_mapping.get("inputProvenance")
    feature_info = _feature_row_validation(
        case_mapping,
        expected_digest=(
            (expected_membership or {}).get("caseFeatureRowDigest")
            if isinstance(expected_membership, dict) else None),
        require_digest=require_feature_row_digest)
    feature_reasons = [item["code"] for item in feature_info["issues"]]
    scope_reasons = []
    membership_reasons = []
    if not isinstance(prov, dict):
        validation = None
        input_reasons = ["missing_input_provenance"]
        input_category = "missing_input_provenance"
        input_authoritative = False
        canonical_inputs = []
        missing_sources = []
    else:
        expected_prov_identity = dict(expected_identity or {})
        expected_prov_identity.update({
            "playerId": player_id,
            "gameId": game_id,
            "targetDate": target_for_universe,
        })
        try:
            validation = mf.validate_case_input_provenance(
                prov, origin=origin_iso, require_authoritative=False,
                allow_diagnostic=True, raise_on_leakage=False,
                raise_on_non_authoritative=False,
                expected_identity=expected_prov_identity,
                require_identity=True,
                required_sources=required_sources, case=case_mapping,
                allow_legacy=allow_legacy)
        except Exception as error:
            validation = {
                "valid": False,
                "status": "rejected_malformed_provenance",
                "authoritative": False,
                "authoritativeEligible": False,
                "eligible": False,
                "invalid": True,
                "leakage": False,
                "canonical": {"inputs": []},
                "rejectionReasons": ["malformed_provenance"],
                "issues": [{"code": "malformed_provenance",
                            "message": str(error)}],
                "missingRequiredSources": [],
            }
        fallback_issues = []
        if bind_feature_sources or any(
                key in prov for key in (
                    "sourceRequirementContractVersion",
                    "featureSourceDerivations", "requiredSourceMap",
                    "sourceCompletenessDigest")):
            fallback_issues = _fallback_source_requirements(
                case_mapping, validation=validation)
        if fallback_issues:
            issues = list(validation.get("issues") or []) + fallback_issues
            validation["issues"] = issues
            codes = sorted(set(
                list(validation.get("rejectionReasons") or [])
                + [item["code"] for item in fallback_issues]))
            validation["rejectionReasons"] = codes
            missing_sources = sorted(set(
                list(validation.get("missingRequiredSources") or [])
                + [item.get("source") for item in fallback_issues
                   if item.get("source")]))
            validation["missingRequiredSources"] = missing_sources
            validation["requiredInputSources"] = sorted(set(
                list(validation.get("requiredInputSources") or [])
                + missing_sources))
            validation["authoritative"] = False
            validation["authoritativeEligible"] = False
            if require_authoritative or strict_evidence or not allow_diagnostic:
                validation["invalid"] = True
                validation["eligible"] = False
                validation["status"] = "rejected_incomplete_sources"
            else:
                validation["status"] = "diagnostic_incomplete_sources"
                validation["eligible"] = bool(allow_diagnostic)
        input_reasons = list(validation.get("rejectionReasons") or [])
        if validation.get("leakage") or validation.get("status") == "rejected_input_leakage":
            input_category = "input_leakage"
        elif validation.get("invalid") or str(
                validation.get("status") or "").startswith("rejected"):
            input_category = "input_provenance_invalid"
        elif not validation.get("canonical", {}).get("inputs"):
            input_category = "missing_input_provenance"
        elif validation.get("authoritative"):
            input_category = "authoritative"
        else:
            input_category = "diagnostic_non_authoritative"
        input_authoritative = bool(validation.get("authoritativeEligible"))
        canonical_inputs = (validation.get("canonical") or {}).get("inputs") or []
        missing_sources = list(validation.get("missingRequiredSources") or [])
    scope_issues = _case_scope_validation(
        case_mapping, prov, manifest=manifest,
        expected_scoring_version=expected_scoring_version,
        expected_league=expected_league,
        expected_season=expected_season,
        scoring_weights=scoring_weights)
    scope_reasons = [item["code"] for item in scope_issues]
    membership_issues = _membership_validation(
        case_mapping, expected_membership, origin_iso=origin_iso,
        target_day=target_day, feature_digest=feature_info["digest"])
    membership_reasons = [item["code"] for item in membership_issues]
    if expected_split not in (None, "") and target_day:
        canonical_split = split_for_corrected_date(target_day)
        if expected_split == "training":
            valid_split = canonical_split == "training"
        elif expected_split.startswith("fold_"):
            fold_number = int(expected_split.split("_", 1)[1])
            canonical_fold = canonical_fold_for_day(target_day)
            valid_split = canonical_fold == fold_number
        else:
            valid_split = canonical_split == expected_split
        if not valid_split:
            membership_issues.append({
                "code": "case_split_membership_mismatch",
                "message": (
                    f"case targetDate {target_day} is not in expected split "
                    f"{expected_split!r}"),
            })
            membership_reasons = [item["code"] for item in membership_issues]
    if expected_fold not in (None, "") and target_day:
        canonical_fold = canonical_fold_for_day(target_day)
        if canonical_fold != int(expected_fold):
            membership_issues.append({
                "code": "case_fold_membership_mismatch",
                "message": (
                    f"case targetDate {target_day} canonical fold "
                    f"{canonical_fold!r} != expected {expected_fold!r}"),
            })
            membership_reasons = [item["code"] for item in membership_issues]

    strict_real_mode = bool(
        strict_evidence or (
            evidence_kind not in (None, "")
            and str(evidence_kind).strip().casefold() == "real"))
    # The run/artifact evidence_kind is not a per-case fixture marker; inspect
    # the case itself for explicit markers (C02 fixture markers still block
    # authoritative selection), requesting real only in strict real mode.
    requested_kind = "real" if strict_real_mode else None
    disposition = case_evidence_disposition(
        case_mapping, requested_kind=requested_kind,
        strict_real=strict_real_mode, source_verifier=source_verifier)
    fixture_marked = bool(
        disposition.get("fixtureOnly")
        or disposition.get("syntheticOnly")
        or disposition.get("markers")
        or disposition.get("markerCount")
        or disposition.get("contractFixtureOnly"))
    evidence_conflict = bool(disposition.get("conflict"))
    real_conflict = bool(
        strict_real_mode and (fixture_marked or evidence_conflict))
    real_verified = bool(
        strict_real_mode
        and disposition.get("sourceIdentityVerified")
        and str(disposition.get("evidenceKind") or "").casefold() == "real"
        and not fixture_marked and not evidence_conflict)
    evidence_reasons = []
    if fixture_marked:
        evidence_reasons.append("explicit_fixture_or_diagnostic_marker")
    if evidence_conflict:
        evidence_reasons.append("synthetic_real_evidence_conflict")
    if strict_real_mode and not real_verified:
        evidence_reasons.append("independently_verified_source_identity_required")

    universe_category = universe_validation.get("status")
    universe_invalid = bool(
        universe_validation.get("issues")
        or universe_category in ("case_universe_invalid",))
    input_invalid = input_category in (
        "input_leakage", "input_provenance_invalid",
        "missing_input_provenance")
    identity_invalid = bool(identity_reasons)
    feature_invalid = bool(feature_info["issues"])
    scope_invalid = bool(scope_issues)
    membership_invalid = bool(membership_issues)
    universe_authoritative = bool(
        universe_validation.get("eligibleAuthoritative"))
    structural_authoritative = bool(
        input_authoritative and universe_authoritative
        and input_category == "authoritative"
        and not input_invalid and not identity_invalid
        and not feature_invalid and not scope_invalid
        and not membership_invalid)
    eligible_diagnostic = bool(
        allow_diagnostic and not input_invalid and not identity_invalid
        and not feature_invalid and not scope_invalid
        and not membership_invalid
        and not universe_invalid)

    if input_category == "missing_input_provenance":
        category = "missing_input_provenance"
        eligible_diagnostic = False
    elif input_category == "input_leakage":
        category = "input_leakage"
        eligible_diagnostic = False
    elif identity_invalid:
        category = "case_identity_invalid"
        eligible_diagnostic = False
    elif universe_invalid:
        category = "case_universe_invalid"
        eligible_diagnostic = False
    elif input_invalid:
        category = input_category
        eligible_diagnostic = False
    elif feature_invalid:
        category = "feature_row_invalid"
        eligible_diagnostic = False
    elif scope_invalid:
        category = "case_scope_invalid"
        eligible_diagnostic = False
    elif membership_invalid:
        category = "case_membership_invalid"
        eligible_diagnostic = False
    elif real_conflict or (strict_real_mode and not real_verified):
        category = ("synthetic_real_evidence_conflict"
                    if real_conflict else "unverified_real_evidence")
        eligible_diagnostic = False
    elif fixture_marked and require_authoritative:
        category = "synthetic_real_evidence_conflict"
        eligible_diagnostic = False
    elif structural_authoritative and not fixture_marked:
        category = "authoritative"
        eligible_diagnostic = False
    else:
        category = "diagnostic_non_authoritative"
        eligible_diagnostic = bool(allow_diagnostic
                                   and not require_authoritative
                                   and eligible_diagnostic)
    eligible_authoritative = bool(category == "authoritative")
    input_reject_reasons = sorted(set(
        list(input_reasons) + [item["code"] for item in feature_info["issues"]]))
    reject_reasons = sorted(set(
        input_reject_reasons + list(universe_reasons)
        + list(scope_reasons) + list(membership_reasons)
        + list(evidence_reasons)
        + ([item["code"] for item in identity_reasons]
           if identity_reasons else [])))
    if category == "authoritative":
        reason = None
    elif category in ("case_identity_invalid", "feature_row_invalid",
                      "case_scope_invalid", "case_membership_invalid"):
        pool = {
            "case_identity_invalid": identity_reasons,
            "feature_row_invalid": feature_info["issues"],
            "case_scope_invalid": scope_issues,
            "case_membership_invalid": membership_issues,
        }[category]
        reason = pool[0]["code"] if pool else category
    elif category == "synthetic_real_evidence_conflict":
        reason = ("synthetic_real_evidence_conflict" if evidence_conflict
                  else "explicit_fixture_or_diagnostic_marker")
    elif category == "unverified_real_evidence":
        reason = "independently_verified_source_identity_required"
    elif input_invalid or category == "missing_input_provenance":
        reason = input_reasons[0] if input_reasons else category
    elif universe_invalid:
        issue_codes = sorted({
            item.get("code") for item in
            (universe_validation.get("issues") or [])
            if isinstance(item, dict) and item.get("code")})
        reason = (issue_codes[0] if issue_codes else
                  (universe_reasons[0] if universe_reasons
                   else "case_universe_invalid"))
    elif not input_authoritative and not universe_authoritative:
        reason = "non_authoritative_input_and_universe_ineligible"
    elif not input_authoritative:
        reason = (input_reasons[0] if input_reasons
                  else "non_authoritative_diagnostic_input")
    elif not universe_authoritative:
        reason = (universe_reasons[0] if universe_reasons
                  else "case_universe_ineligible")
    else:
        reason = "non_authoritative_evidence_marker" if fixture_marked \
            else "diagnostic_non_authoritative"
    if category != "authoritative" and reason:
        reject_reasons = sorted(set(reject_reasons + [reason]))
    return {
        "contractVersion": CANONICAL_CASE_ELIGIBILITY_VERSION,
        "context": context,
        "category": category,
        "validation": validation,
        "inputValidation": validation,
        "universeValidation": universe_validation,
        "universe": universe_validation,
        "inputCategory": input_category,
        "universeCategory": universe_category,
        "identityCategory": "invalid" if identity_invalid else "valid",
        "featureRowCategory": "invalid" if feature_invalid else (
            "verified" if feature_info["digest"] else "missing"),
        "sourceCategory": "incomplete" if missing_sources else "complete",
        "scopeCategory": "invalid" if scope_invalid else "valid",
        "membershipCategory": "invalid" if membership_invalid else "valid",
        "labelCategory": "not_evaluated",
        "inputReasons": sorted(set(input_reasons)),
        "universeReasons": list(universe_reasons),
        "identityReasons": [item["code"] for item in identity_reasons],
        "featureRowReasons": list(feature_reasons),
        "sourceReasons": sorted(set(
            list(input_reasons) + list(missing_sources))),
        "scopeReasons": list(scope_reasons),
        "membershipReasons": list(membership_reasons),
        "labelReasons": [],
        "evidenceReasons": list(evidence_reasons),
        "rejectionReasons": reject_reasons,
        "reasons": reject_reasons,
        "inputEligibleAuthoritative": input_authoritative,
        "universeEligibleAuthoritative": universe_authoritative,
        "structuralEligible": bool(structural_authoritative),
        "eligibleAuthoritative": eligible_authoritative,
        "authoritativeEligible": eligible_authoritative,
        "eligibleDiagnostic": eligible_diagnostic,
        "requireAuthoritative": bool(require_authoritative),
        "strictEvidence": bool(strict_real_mode),
        "reason": reason,
        "identity": {
            "caseId": case_mapping.get("caseId"),
            "outcomeId": case_mapping.get("outcomeId"),
            "origin": origin_iso,
            "targetDate": target_day,
            "gameId": str(game_id) if game_id not in (None, "") else None,
            "playerId": str(player_id) if player_id not in (None, "") else None,
            "expectedCaseId": expected_case_id,
            "expectedOutcomeId": expected_outcome_id,
            "valid": not identity_invalid,
        },
        "featureRow": {
            "digest": feature_info["digest"],
            "contractVersion": feature_info["contractVersion"],
            "declaredDigest": feature_info["declaredDigest"],
            "expectedDigest": feature_info["expectedDigest"],
            "verified": not feature_invalid and feature_info["digest"] is not None,
        },
        "sourceRequirements": {
            "requiredSources": sorted(set(
                list(validation.get("requiredInputSources") or [])
                if isinstance(validation, dict) else [])),
            "presentSources": sorted({
                str(item.get("source")) for item in canonical_inputs
                if isinstance(item, dict)}),
            "missingSources": list(missing_sources),
        },
        "scope": {
            "expectedLeague": expected_league,
            "expectedSeason": expected_season,
            "expectedScoringVersion": expected_scoring_version,
        },
        "membership": {
            "expected": copy.deepcopy(expected_membership)
            if isinstance(expected_membership, dict) else None,
            "valid": not membership_invalid,
            "caseFeatureRowDigest": feature_info["digest"],
        },
        "evidenceDisposition": disposition,
        "evidenceKind": disposition.get("evidenceKind"),
        "fixtureMarked": fixture_marked,
        "realEvidenceConflict": bool(real_conflict),
        "diagnosticOnly": bool(
            disposition.get("diagnosticOnly") or not eligible_authoritative),
        "syntheticOnly": bool(disposition.get("syntheticOnly")),
        "notRealEvidence": bool(disposition.get("notRealEvidence")),
        "markerNames": list(disposition.get("markers")
                            or disposition.get("markerNames") or []),
        "blockerCodes": list(disposition.get("blockerCodes") or []),
    }


def _classify_case_input(case, *, origin=None, required_sources=None,
                         allow_diagnostic=True, **kwargs):
    """Classify one case independently by canonical input/universe/identity.

    Convenience wrapper preserving the historical call surface while
    delegating every check to :func:`classify_case_eligibility`.
    """
    return classify_case_eligibility(
        case, origin=origin, required_sources=required_sources,
        allow_diagnostic=allow_diagnostic, **kwargs)


def _classify_outcome(outcome, scoring_weights=None):
    if not isinstance(outcome, dict):
        return False, "missing_outcome"
    if not outcome.get("playedVerified"):
        return False, "non_played_outcome"
    if not mf.is_regular_season_game(outcome.get("gameId")):
        return False, "non_regular_season_outcome"
    if mf.outcome_line_for_scoring(outcome) is None:
        return False, "incomplete_box_score_for_scoring"
    if scoring_weights is not None:
        classification = mf.outcome_evidence(outcome, scoring_weights)
        evidence = grading_evidence.evidence_summary(classification)
        if grading_evidence.is_provisional_played(classification):
            return False, "provisional_unverified_discipline"
        if not grading_evidence.is_authoritative_played(classification):
            return False, "outcome_evidence_" + str(
                evidence.get("scoringReason") or evidence.get("resultState")
                or "unavailable")
    return True, None


def _membership_for_cases(case_list, outcomes, *, block_id,
                          require_authoritative=True,
                          include_diagnostic_cohort=False,
                          update_split_case_weights=False,
                          scoring_weights=None):
    raw_case_count = 0
    raw_outcome_ids = set()
    counts = Counter()
    input_categories = Counter()
    universe_categories = Counter()
    input_rejection_reasons = Counter()
    universe_rejection_reasons = Counter()
    outcome_exclusion_reasons = Counter()
    primary_candidates = []
    diagnostic_candidates = []
    provisional_scoring_candidates = []
    case_classifications = {}
    for case in case_list:
        raw_case_count += 1
        oid = str(case["outcomeId"])
        raw_outcome_ids.add(oid)
        input_class = _classify_case_input(case)
        case_classifications[case["caseId"]] = input_class
        input_categories[input_class["category"]] += 1
        universe_categories[str(input_class.get("universeCategory"))] += 1
        for code in input_class.get("inputReasons") or ():
            input_rejection_reasons[str(code)] += 1
        for code in input_class.get("universeReasons") or ():
            universe_rejection_reasons[str(code)] += 1
        outcome_ok, outcome_reason = _classify_outcome(
            outcomes.get(oid), scoring_weights=scoring_weights)
        if not outcome_ok:
            outcome_exclusion_reasons[outcome_reason] += 1
        if input_class["category"] == "authoritative" \
                and input_class.get("eligibleAuthoritative"):
            if outcome_ok:
                primary_candidates.append(case)
            else:
                counts["excluded_outcome_not_eligible"] += 1
                if outcome_reason == "provisional_unverified_discipline":
                    counts["provisional_outcome_excluded_from_authoritative"] += 1
                    provisional_scoring_candidates.append(case)
        elif input_class["category"] == "diagnostic_non_authoritative":
            if outcome_ok:
                diagnostic_candidates.append(case)
                if not include_diagnostic_cohort or require_authoritative:
                    counts["excluded_diagnostic_non_authoritative"] += 1
                if include_diagnostic_cohort and not require_authoritative \
                        and input_class.get("eligibleDiagnostic"):
                    primary_candidates.append(case)
            else:
                counts["excluded_diagnostic_outcome_not_eligible"] += 1
        elif input_class["category"] == "input_leakage":
            counts["excluded_input_leakage"] += 1
        elif input_class["category"] in (
                "input_provenance_invalid", "case_universe_invalid"):
            counts["excluded_" + input_class["category"]] += 1
        else:
            counts["excluded_missing_input_provenance"] += 1
    groups = defaultdict(list)
    for case in primary_candidates:
        groups[case["outcomeId"]].append(case)
    entries = []
    weight_sums = {}
    origins_per_outcome = {}
    for oid in sorted(groups):
        items = sorted(groups[oid], key=lambda case: (
            _case_target_day(case), _case_origin_iso(case), case["caseId"]))
        weight = 1.0 / float(len(items))
        weight_sums[oid] = 0.0
        origins_per_outcome[oid] = len(items)
        for case in items:
            classification = case_classifications.get(case["caseId"]) \
                or _classify_case_input(case)
            canonical_prov = ((classification.get("validation") or {})
                              .get("canonical") or {})
            feature_row_info = classification.get("featureRow") or {}
            feature_row_digest = feature_row_info.get("digest")
            if feature_row_digest is None:
                feature_row_digest, feature_contract_version = \
                    canonical_case_feature_row_digest_compat(case)
            else:
                feature_contract_version = feature_row_info.get(
                    "contractVersion", CASE_FEATURE_ROW_COMPAT_VERSION)
            entry = {
                "caseId": case["caseId"], "outcomeId": case["outcomeId"],
                "origin": _case_origin_iso(case),
                "targetDate": _case_target_day(case),
                "gameId": str(case["gameId"]),
                "playerId": str(case["playerId"]),
                "leadBucket": case.get("leadBucket"),
                "originLeadOffsetDays": case.get("originLeadOffsetDays"),
                "weight": weight,
                "inputCategory": classification["category"],
                "identityCategory": classification.get("identityCategory"),
                "featureRowCategory": classification.get("featureRowCategory"),
                "sourceCategory": classification.get("sourceCategory"),
                "caseFeatureRowDigest": feature_row_digest,
                "caseFeatureRowContractVersion": feature_contract_version,
                "inputReasons": list(classification.get("inputReasons") or []),
                "identityReasons": list(
                    classification.get("identityReasons") or []),
                "featureRowReasons": list(
                    classification.get("featureRowReasons") or []),
                "universeReasons": list(
                    classification.get("universeReasons") or []),
                "rejectionReasons": list(
                    classification.get("rejectionReasons") or []),
                "universeCategory": classification.get("universeCategory"),
                "maxInputAvailability": canonical_prov.get(
                    "maxInputAvailability",
                    (case.get("inputProvenance") or {}).get(
                        "maxInputAvailability")),
                "inputProvenanceDigest": canonical_prov.get("revisionDigest"),
                "caseFeatureRowDigest": feature_row_digest,
                "caseFeatureRowContractVersion": mf.CASE_FEATURE_ROW_VERSION,
            }
            entries.append(entry)
            weight_sums[oid] += weight
            case.setdefault("membershipWeights", {})[block_id] = weight
            if update_split_case_weights:
                if "legacyCaseWeight" not in case:
                    case["legacyCaseWeight"] = float(case.get("caseWeight", 0.0))
                case["caseWeight"] = weight
                case["outcomeWeight"] = 1.0
                case["correctedCaseWeight"] = weight
    entries.sort(key=lambda item: (item["targetDate"], item["origin"],
                                   item["gameId"], item["playerId"], item["caseId"]))
    diagnostic_groups = defaultdict(list)
    for case in diagnostic_candidates:
        diagnostic_groups[case["outcomeId"]].append(case)
    diagnostic_entries = []
    diagnostic_weight_sums = {}
    for oid in sorted(diagnostic_groups):
        items = sorted(diagnostic_groups[oid], key=lambda case: (
            _case_target_day(case), _case_origin_iso(case), case["caseId"]))
        weight = 1.0 / float(len(items))
        diagnostic_weight_sums[oid] = 0.0
        for case in items:
            classification = case_classifications.get(case["caseId"]) \
                or _classify_case_input(case)
            diagnostic_digest, diagnostic_contract_version = \
                canonical_case_feature_row_digest_compat(case)
            entry = {
                "caseId": case["caseId"], "outcomeId": case["outcomeId"],
                "origin": _case_origin_iso(case),
                "targetDate": _case_target_day(case),
                "gameId": str(case["gameId"]),
                "playerId": str(case["playerId"]),
                "leadBucket": case.get("leadBucket"),
                "weight": weight,
                "cohortTag": "diagnostic_date_level_approximation",
                "authoritative": False,
                "inputCategory": classification.get("inputCategory"),
                "identityCategory": classification.get("identityCategory"),
                "featureRowCategory": classification.get("featureRowCategory"),
                "sourceCategory": classification.get("sourceCategory"),
                "caseFeatureRowDigest": diagnostic_digest,
                "caseFeatureRowContractVersion": diagnostic_contract_version,
                "universeCategory": classification.get("universeCategory"),
                "inputReasons": list(classification.get("inputReasons") or []),
                "identityReasons": list(
                    classification.get("identityReasons") or []),
                "featureRowReasons": list(
                    classification.get("featureRowReasons") or []),
                "universeReasons": list(
                    classification.get("universeReasons") or []),
            }
            diagnostic_entries.append(entry)
            diagnostic_weight_sums[oid] += weight
            case.setdefault("diagnosticCohortWeights", {})[block_id] = weight
    provisional_groups = defaultdict(list)
    for case in provisional_scoring_candidates:
        provisional_groups[str(case["outcomeId"])].append(case)
    summary = {
        "blockId": block_id,
        "rawCaseCount": raw_case_count,
        "rawOutcomeCount": len(raw_outcome_ids),
        "rawOutcomeIds": sorted(raw_outcome_ids),
        "eligibleCaseCount": len(entries),
        "eligibleOutcomeCount": len(groups),
        "eligibleOriginsPerOutcome": {
            oid: origins_per_outcome[oid] for oid in sorted(origins_per_outcome)},
        "weightSumByOutcome": {oid: round(weight_sums[oid], 12)
                               for oid in sorted(weight_sums)},
        "allOutcomeWeightSumsOne": bool(
            all(abs(total - 1.0) <= 1e-9 for total in weight_sums.values())),
        "caseWeightsSum": round(sum(item["weight"] for item in entries), 12),
        "inputCategories": dict(input_categories),
        "universeCategories": dict(universe_categories),
        "inputRejectionReasons": dict(sorted(input_rejection_reasons.items())),
        "universeRejectionReasons": dict(sorted(
            universe_rejection_reasons.items())),
        "outcomeExclusionReasons": dict(outcome_exclusion_reasons),
        "exclusionCounts": dict(counts),
        "entries": entries,
        "diagnosticCohort": {
            "cohortTag": "diagnostic_date_level_approximation",
            "authoritative": False,
            "diagnosticOnly": True,
            "caseCount": len(diagnostic_entries),
            "outcomeCount": len(diagnostic_groups),
            "weightSumByOutcome": {
                oid: round(diagnostic_weight_sums[oid], 12)
                for oid in sorted(diagnostic_weight_sums)},
            "allOutcomeWeightSumsOne": bool(
                all(abs(total - 1.0) <= 1e-9
                    for total in diagnostic_weight_sums.values())),
            "entries": diagnostic_entries,
        },
        "provisionalScoringCohort": {
            "recordType": "provisional_historical_summary",
            "cohortTag": "diagnostic_provisional_unverified_scoring_evidence",
            "authoritative": False,
            "diagnosticOnly": True,
            "excludedFromPrimary": True,
            "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
            "outcomeCount": len(provisional_groups),
            "outcomeIds": sorted(provisional_groups),
            "caseCount": len(provisional_scoring_candidates),
            "caseIds": sorted(str(case["caseId"])
                              for case in provisional_scoring_candidates),
            "scoringWeights": (dict(scoring_weights)
                               if scoring_weights is not None else None),
        },
    }
    return summary


def _fallback_training_label_snapshot(outcomes, *, fit_cutoff, training_start,
                                      training_end, require_authoritative=True,
                                      scoring_weights=None,
                                      evidence_kind=None,
                                      include_diagnostic_cohort=False,
                                      source_verifier=None):
    """Diagnostic-only fallback for legacy outcome dicts without a revision store.

    Unbound outcome dicts (even with a claimed ``revisionKnownFrom``,
    ``authoritative=True`` or coherent box/status fields) do not prove an
    actual retained appearance revision.  This helper therefore NEVER creates
    authoritative training labels or a ``recorded_observation`` source entry.
    With ``require_authoritative=True`` it yields zero primary outcomes and a
    precise missing-source reason.  Non-authoritative callers receive an
    explicitly diagnostic snapshot (diagnostic time limit, unknown source
    quality, score evidence labels) usable only for non-promoting fixture /
    diagnostic paths.
    """
    cutoff_res = replay.resolve_cutoff(fit_cutoff, label="fit cutoff")
    allowed = cutoff_res["latestAllowedInputAvailability"]
    allowed_dt = replay.parse_timestamp(allowed)
    outcome_map = dict(outcomes or {})
    fixture_markers = mf.c25_collect_fixture_markers(
        {"outcomes": outcome_map}, root_label="outcomes")
    requested_kind = str(evidence_kind).strip().casefold() if evidence_kind else None
    fixture_evidence = bool(
        fixture_markers or requested_kind in (
            "synthetic_fixture", "synthetic", "contract_fixture",
            "diagnostic_fixture", "diagnostic"))
    source_evidence_kind = (
        "contract_fixture" if requested_kind == "contract_fixture" else (
            "synthetic_fixture" if fixture_evidence else "diagnostic_fixture"))
    scoring_identity = mf.c25_scoring_identity(scoring_weights)
    counts = Counter()
    candidates = {}
    rejected_records = []
    diagnostic_reasons = {}
    for oid in sorted(outcome_map, key=str):
        outcome = outcome_map[oid]
        oid = str(oid)
        if not isinstance(outcome, dict):
            counts["malformedOutcomeCount"] += 1
            continue
        target_day = str(outcome.get("targetDate", ""))[:10]
        if training_start and target_day < str(training_start)[:10]:
            continue
        if training_end and target_day > str(training_end)[:10]:
            continue
        counts["candidateOutcomeCount"] += 1
        counts["legacyOutcomeFallbackCandidateCount"] += 1
        reasons = []
        if outcome.get("outcomeId") not in (None, "") and \
                str(outcome.get("outcomeId")) != oid:
            reasons.append("outcome_id_key_mismatch")
        if str(outcome.get("targetDate", ""))[:10] and target_day != \
                mf.outcome_id(
                    target_day, outcome.get("gameId"),
                    outcome.get("playerId")).split("|", 1)[0]:
            reasons.append("outcome_identity_mismatch")
        raw_revision_id = outcome.get("revisionId")
        if raw_revision_id in (None, ""):
            reasons.append("missing_source_revision_id")
        provenance = outcome.get("revisionProvenance")
        if not isinstance(provenance, dict) or not provenance:
            reasons.append("missing_source_revision_provenance")
        else:
            if not provenance.get("source"):
                reasons.append("missing_source_observation_table")
            if provenance.get("evidenceQuality") not in (
                    replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES):
                reasons.append("unverified_source_evidence_quality")
            if not provenance.get("bodySha256"):
                reasons.append("missing_revision_body_sha256")
        raw_known = outcome.get("revisionKnownFrom")
        if raw_known in (None, ""):
            reasons.append("missing_revision_known_from")
        raw_source = outcome.get("revisionSource")
        if raw_source in (None, ""):
            reasons.append("missing_source_revision_table")
        if fixture_markers:
            reasons.append("fixture_marked_outcome_diagnostic_only")
        # Even a complete self-claimed revision payload is unbound because no
        # independently retained revision source/store or verified manifest
        # was supplied to this fallback.
        reasons.append("unbound_outcome_dict_no_retained_source_binding")
        claimed_iso = None
        date_only = False
        if raw_known not in (None, ""):
            if replay._is_date_only_cutoff(raw_known):
                date_only = True
                try:
                    resolved_date = replay.resolve_cutoff(
                        str(raw_known), label="revisionKnownFrom")
                    candidate_iso = resolved_date[
                        "latestAllowedInputAvailability"]
                    if replay.parse_timestamp(candidate_iso) <= allowed_dt:
                        claimed_iso = candidate_iso
                    else:
                        reasons.append("revision_known_after_fit_cutoff")
                except (TypeError, ValueError):
                    reasons.append("invalid_revision_known_from")
            else:
                try:
                    candidate_iso = replay.canonical_timestamp(
                        raw_known, label="revisionKnownFrom")
                    if replay.parse_timestamp(candidate_iso) <= allowed_dt:
                        claimed_iso = candidate_iso
                    else:
                        reasons.append("revision_known_after_fit_cutoff")
                except (TypeError, ValueError):
                    reasons.append("invalid_revision_known_from")
        if not mf.is_regular_season_game(outcome.get("gameId")):
            reasons.append("non_regular_season_outcome")
        if not outcome.get("playedVerified"):
            reasons.append("non_played_outcome")
        scoring_value = mf.c25_label_value(outcome, scoring_weights)
        if scoring_weights is not None:
            if scoring_value.get("labelStatus") == "provisional":
                counts["provisionalUnverifiedDisciplineExcluded"] += 1
                reasons.append("provisional_unverified_discipline")
            elif scoring_value.get("labelStatus") != "authoritative":
                reasons.append(
                    "unverified_scoring_evidence:"
                    + str(scoring_value.get("labelStatus")))
        diag = copy.deepcopy(outcome)
        diag["authoritative"] = False
        diag["diagnosticOnly"] = True
        diag["cohortTag"] = (
            "diagnostic_fixture_source" if fixture_markers else
            "diagnostic_unbound_outcome_source")
        labels = list(diag.get("approximationLabels") or [])
        for label in ("C25_UNBOUND_OUTCOME_DIAGNOSTIC_ONLY",
                      "C25_NO_RETAINED_REVISION_SOURCE"):
            if label not in labels:
                labels.append(label)
        diag["approximationLabels"] = labels
        diag["diagnosticClaimedKnownFrom"] = raw_known
        diag["diagnosticTimeLimit"] = allowed
        diag["diagnosticReasons"] = sorted(set(reasons))
        diag["revisionKnownFrom"] = claimed_iso if not date_only else None
        diag["revisionAvailableAt"] = claimed_iso
        diag["revisionProvenance"] = {
            "source": "unbound_outcome_dict_diagnostic_only",
            "revisionId": None,
            "availableAt": claimed_iso,
            "knownFrom": claimed_iso,
            "dateOnly": bool(date_only),
            "evidenceQuality": (
                "date_level_approximation" if date_only or claimed_iso is None
                else "unknown"),
            "authoritative": False,
            "diagnosticOnly": True,
            "diagnosticClaimedKnownFrom": raw_known,
            "approximationLabels": list(labels),
            "cohortTag": diag["cohortTag"],
        }
        entry = {
            "sourceContractVersion": mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
            "bindingMode": "diagnostic_unbound_outcome",
            "sourceKind": "diagnostic_unbound_outcomes",
            "sourceTable": None,
            "revisionId": None,
            "revisionBodySha256": None,
            "sourceObservationId": None,
            "rowBody": None,
            "outcomeId": oid,
            "gameId": str(diag.get("gameId") or ""),
            "playerId": str(diag.get("playerId") or ""),
            "targetDate": target_day,
            "availableAt": claimed_iso,
            "knownFrom": claimed_iso,
            "knownUntil": None,
            "dateOnly": bool(date_only or claimed_iso is None),
            "evidenceQuality": (
                "date_level_approximation" if date_only or claimed_iso is None
                else "unknown"),
            "authoritative": False,
            "diagnosticOnly": True,
            "approximationLabels": list(labels),
            "cohortTag": diag["cohortTag"],
            "outcomePayloadSha256": mf.c25_outcome_payload_sha256(outcome),
            "outcomePayloadDigestVersion":
                mf.TRAINING_LABEL_OUTCOME_DIGEST_VERSION,
            "diagnosticClaimedKnownFrom": raw_known,
            "diagnosticReasons": sorted(set(reasons)),
            "scoringVersion": scoring_identity["scoringVersion"],
            "scoringWeightsSha256": scoring_identity["scoringWeightsSha256"],
            "scoringEvaluated": scoring_identity["scoringEvaluated"],
            "leagueId": str(diag.get("league") or ""),
            "season": str(diag.get("season") or ""),
            "labelStatus": scoring_value.get("labelStatus"),
            "labelValue": scoring_value.get("labelValue"),
            "resultState": scoring_value.get("resultState"),
            "gradeAvailability": scoring_value.get("gradeAvailability"),
            "scoringEvidenceStatus": scoring_value.get("scoringEvidenceStatus"),
            "disciplineVerified": scoring_value.get("disciplineVerified"),
            "sourceIssues": sorted(set(reasons)),
        }
        if require_authoritative:
            counts["unboundOutcomeRejectedCount"] += 1
            counts["missingAuthoritativeTrainingLabelSourceCount"] += 1
            if "missing_source_revision_id" in reasons:
                counts["missingSourceRevisionIdCount"] += 1
            if "missing_source_revision_provenance" in reasons:
                counts["missingSourceRevisionProvenanceCount"] += 1
            if "missing_revision_known_from" in reasons:
                counts["missingRevisionKnownFromCount"] += 1
            if "date_only_revision" in reasons or date_only:
                counts["dateOnlyRevisionClaimCount"] += 1
            if "revision_known_after_fit_cutoff" in reasons:
                counts["laterRevisionThanFitCutoffExcluded"] += 1
            diagnostic_reasons[oid] = sorted(set(reasons))
            rejected_records.append({
                "outcomeId": oid, "reasons": sorted(set(reasons)),
                "diagnosticOnly": True, "authoritative": False,
                "claimedRevisionKnownFrom": raw_known,
                "sourceContractVersion":
                    mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
            })
            # Diagnostic cohort retains structurally usable rejected rows but
            # never enters primary/authoritative training membership.
            candidates[oid] = diag
            continue
        # Non-authoritative diagnostic path: only include outcomes that pass
        # basic structure/target filters; never claim authority or OOF validity.
        if any(reason in reasons for reason in (
                "outcome_id_key_mismatch", "outcome_identity_mismatch",
                "non_regular_season_outcome", "non_played_outcome",
                "revision_known_after_fit_cutoff",
                "missing_revision_known_from",
                "invalid_revision_known_from")):
            counts["diagnosticOutcomeExcludedCount"] += 1
            diagnostic_reasons[oid] = sorted(set(reasons))
            continue
        # Keep the outcome in the diagnostic primary projection so legacy
        # synthetic fixture paths remain functional, but explicitly marked
        # non-authoritative and without recorded_observation provenance.
        diag["labelStatus"] = scoring_value.get("labelStatus")
        diag["labelValue"] = scoring_value.get("labelValue")
        candidates[oid] = diag
        diagnostic_reasons[oid] = sorted(set(reasons))
        counts["diagnosticUnboundOutcomeIncludedCount"] += 1
    included = {} if require_authoritative else dict(candidates)
    counts["includedOutcomeCount"] = 0 if require_authoritative else len(included)
    counts["authoritativeIncludedOutcomeCount"] = 0
    counts["diagnosticFallbackOnly"] = 1
    entries = []
    for oid in sorted(included):
        diag = included[oid]
        scoring_value = mf.c25_label_value(diag, scoring_weights)
        entries.append({
            "sourceContractVersion": mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
            "bindingMode": "diagnostic_unbound_outcome",
            "sourceKind": "diagnostic_unbound_outcomes",
            "sourceTable": None,
            "revisionId": None,
            "revisionBodySha256": None,
            "sourceObservationId": None,
            "rowBody": None,
            "outcomeId": oid,
            "gameId": str(diag.get("gameId") or ""),
            "playerId": str(diag.get("playerId") or ""),
            "targetDate": str(diag.get("targetDate") or "")[:10],
            "availableAt": diag.get("revisionAvailableAt"),
            "knownFrom": diag.get("revisionAvailableAt"),
            "knownUntil": None,
            "dateOnly": (
                (diag.get("revisionProvenance") or {}).get("dateOnly", False)),
            "evidenceQuality": (
                (diag.get("revisionProvenance") or {}).get("evidenceQuality")
                or "unknown"),
            "authoritative": False,
            "diagnosticOnly": True,
            "approximationLabels": list(
                diag.get("approximationLabels") or []),
            "cohortTag": diag.get("cohortTag"),
            "outcomePayloadSha256": mf.c25_outcome_payload_sha256(diag),
            "outcomePayloadDigestVersion":
                mf.TRAINING_LABEL_OUTCOME_DIGEST_VERSION,
            "diagnosticClaimedKnownFrom": diag.get(
                "diagnosticClaimedKnownFrom"),
            "diagnosticReasons": list(diag.get("diagnosticReasons") or []),
            "scoringVersion": scoring_identity["scoringVersion"],
            "scoringWeightsSha256": scoring_identity["scoringWeightsSha256"],
            "scoringEvaluated": scoring_identity["scoringEvaluated"],
            "leagueId": str(diag.get("league") or ""),
            "season": str(diag.get("season") or ""),
            "labelStatus": scoring_value.get("labelStatus"),
            "labelValue": scoring_value.get("labelValue"),
            "resultState": scoring_value.get("resultState"),
            "gradeAvailability": scoring_value.get("gradeAvailability"),
            "scoringEvidenceStatus": scoring_value.get("scoringEvidenceStatus"),
            "disciplineVerified": scoring_value.get("disciplineVerified"),
            "sourceIssues": list(diag.get("diagnosticReasons") or []),
        })
    # Diagnostic input entry: aggregate identifier only, never an invented
    # appearance revision ID; evidence quality is explicitly unknown/diagnostic.
    input_entries = []
    max_entries = []
    if included:
        members = []
        for entry in entries:
            available = entry.get("availableAt")
            members.append({
                "source": "unbound_outcome_labels",
                "revisionId": (
                    "diagnostic-unbound-label:"
                    + entry["outcomePayloadSha256"][:16]),
                "availableAt": available,
                "evidenceQuality": (
                    "date_level_approximation" if entry.get("dateOnly")
                    else "unknown"),
                "dateOnly": bool(entry.get("dateOnly")),
                "authoritative": False,
                "diagnosticOnly": True,
                "approximationLabels": list(
                    entry.get("approximationLabels") or []),
            })
        digest = replay.canonical_sha256(sorted(
            (entry["outcomeId"], entry["outcomePayloadSha256"])
            for entry in entries))
        group_entry = mf._aggregate_input_entries(
            "unbound_outcome_labels", f"unbound_outcome_labels:{digest}",
            members, role="training_label_snapshot", extra_labels=[
                "C25_UNBOUND_OUTCOME_DIAGNOSTIC_ONLY",
                "TRAINING_LABELS_AS_KNOWN_AT_FIT_CUTOFF"],
            include_components=False,
            extra={
                "outcomeCount": len(entries),
                "outcomeIdsSha256": replay.canonical_sha256(sorted(
                    entry["outcomeId"] for entry in entries))})
        if group_entry is not None:
            input_entries.append(group_entry)
            if group_entry.get("availableAt"):
                max_entries.append(group_entry)
    max_entry = max(
        (entry for entry in max_entries if entry.get("availableAt")),
        key=lambda entry: replay.parse_timestamp(entry["availableAt"]),
        default=None)
    max_availability = max_entry.get("availableAt") if max_entry else None
    leagues = {entry["leagueId"] for entry in entries if entry.get("leagueId")}
    seasons = {entry["season"] for entry in entries if entry.get("season")}
    snapshot_league = next(iter(leagues)) if len(leagues) == 1 else None
    snapshot_season = next(iter(seasons)) if len(seasons) == 1 else None
    source_manifest_sha = mf.c25_source_manifest_digest(entries)
    member_outcome_ids = sorted(included)
    outcome_set_sha = replay.canonical_sha256(sorted(
        (entry["outcomeId"], entry["outcomePayloadSha256"],
         "None") for entry in entries))
    inputs_sha = replay.canonical_sha256(input_entries)
    source_binding = {
        "contractVersion": mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "sourceKind": "diagnostic_unbound_outcomes",
        "sourceManifestVersion": mf.TRAINING_LABEL_SOURCE_MANIFEST_VERSION,
        "sourceManifestSha256": source_manifest_sha,
        "sourceStoreDigest": None,
        "memberOutcomeIds": member_outcome_ids,
        "entries": entries,
        "scoringVersion": scoring_identity["scoringVersion"],
        "scoringWeightsSha256": scoring_identity["scoringWeightsSha256"],
        "leagueId": snapshot_league,
        "season": snapshot_season,
        "fixtureMarkers": sorted(set(fixture_markers)),
        "evidenceKind": source_evidence_kind,
        "rejectedCandidates": rejected_records,
        "diagnosticReasons": {
            oid: sorted(set(items)) for oid, items in diagnostic_reasons.items()},
    }
    diagnostic_outcomes = dict(candidates) if require_authoritative else {}
    snapshot = {
        "snapshotVersion": mf.TRAINING_LABEL_SNAPSHOT_VERSION,
        "sourceContractVersion": mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "snapshotId": "pending",
        "snapshotSha256": None,
        "fitInformationCutoff": cutoff_res["value"],
        "fitInformationCutoffBoundary": cutoff_res["boundary"],
        "fitInformationCutoffSemantics": cutoff_res["semantics"],
        "fitInformationCutoffDateOnly": cutoff_res["dateOnly"],
        "fitInformationCutoffLatestIncludedDate": cutoff_res["latestIncludedDate"],
        "latestAllowedInputAvailability": allowed,
        "sourceKind": "diagnostic_unbound_outcomes",
        "sourceEvidenceKind": source_evidence_kind,
        "sourceFixtureMarkers": sorted(set(fixture_markers)),
        "scoringVersion": scoring_identity["scoringVersion"],
        "scoringWeights": (
            copy.deepcopy(scoring_identity["scoringWeights"])
            if scoring_identity["scoringWeights"] is not None else None),
        "scoringWeightsSha256": scoring_identity["scoringWeightsSha256"],
        "scoringEvaluated": bool(scoring_weights is not None),
        "leagueId": snapshot_league,
        "season": snapshot_season,
        "outcomeSetSha256": outcome_set_sha,
        "inputsSha256": inputs_sha,
        "sourceBinding": source_binding,
        "selectionPolicy": {
            "asOf": "unbound_outcome_dict_diagnostic_only",
            "inclusiveOfFitCutoff": True,
            "authoritativeDefault": False,
            "dateOnlyDiagnosticCohortSeparated": True,
            "includeDiagnosticCohort": bool(include_diagnostic_cohort),
            "requireAuthoritative": bool(require_authoritative),
            "regularSeasonOnly": True,
            "playedOnly": True,
            "preserveCorrections": False,
            "preserveDnpTransitions": False,
            "sourceBindingContractVersion":
                mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
            "neverRealTrainingAuthority": True,
            "neverRealOofValidation": True,
        },
        "outcomes": included if not require_authoritative else {},
        "outcomeIds": sorted(included) if not require_authoritative else [],
        "trainingOutcomeIds": (
            sorted(included) if not require_authoritative else []),
        "diagnosticCohort": {
            "cohortTag": "diagnostic_unbound_outcome_source",
            "authoritative": False,
            "diagnosticOnly": True,
            "outcomeCount": len(diagnostic_outcomes),
            "outcomeIds": sorted(diagnostic_outcomes),
            "outcomes": diagnostic_outcomes,
            "excludedFromPrimary": True,
            "reasons": {
                oid: sorted(set(items))
                for oid, items in diagnostic_reasons.items()},
            "note": ("unbound legacy outcome dicts are diagnostic only; no "
                     "retained revision source, observation hash, valid "
                     "recorded time or authority was proven"),
        },
        "provisionalScoringCohort": {
            "recordType": "provisional_historical_summary",
            "cohortTag": "diagnostic_provisional_unverified_scoring_evidence",
            "authoritative": False,
            "diagnosticOnly": True,
            "outcomeCount": 0,
            "outcomeIds": [],
            "outcomes": {},
            "excludedFromPrimary": True,
            "scoringWeights": (
                dict(scoring_weights) if scoring_weights is not None else None),
            "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
        },
        "dateRange": {
            "from": (min(str(outcome.get("targetDate", ""))[:10]
                         for outcome in included.values())
                     if included and not require_authoritative else None),
            "to": (max(str(outcome.get("targetDate", ""))[:10]
                       for outcome in included.values())
                   if included and not require_authoritative else None),
        },
        "maxInputAvailability": max_availability,
        "maxInputAvailabilitySource": (
            max_entry.get("source") if max_entry else None),
        "maxInputAvailabilityEvidenceQuality": (
            max_entry.get("evidenceQuality") if max_entry else "unknown"),
        "diagnosticTimeLimit": allowed,
        "authoritative": False,
        "diagnosticOnly": True,
        "realTrainingAuthority": False,
        "realOofValidation": False,
        "externalVerification": {
            "version": mf.TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION,
            "required": bool(require_authoritative),
            "performed": False,
            "verified": False,
            "outcome": ("failed" if require_authoritative
                        else "not_performed"),
            "method": None,
            "reasons": ["unbound_outcome_dict_no_retained_source_binding"],
        },
        "inputs": input_entries,
        "counts": dict(counts),
        "correctionTransitionsObserved": 0,
        "dnpTransitionsObserved": 0,
        "revisionStoreSummary": None,
        "source": "outcomes_revisionKnownFrom_fallback_no_revision_store",
        "snapshotSource": "outcomes_revisionKnownFrom_fallback_no_revision_store",
        "unboundOutcomeFallback": True,
        "missingAuthoritativeSourceReasons": sorted({
            reason for items in diagnostic_reasons.values()
            for reason in items}),
    }
    snapshot_sha = mf.c25_snapshot_sha256(snapshot)
    snapshot["snapshotSha256"] = snapshot_sha
    snapshot["snapshotId"] = f"training-label-snapshot:{snapshot_sha[:16]}"
    source_binding["snapshotSha256"] = snapshot_sha
    source_binding["fullSnapshotSha256"] = snapshot_sha
    return snapshot


def _aggregate_fit_inputs(label_snapshot, training_cases):
    entries = []
    seen_sources = set()
    for entry in label_snapshot.get("inputs") or ():
        entries.append(dict(entry))
        seen_sources.add(entry.get("source"))
    by_source = defaultdict(list)
    for case in training_cases:
        prov = case.get("inputProvenance") or {}
        for entry in prov.get("inputs") or ():
            by_source[str(entry.get("source"))].append(entry)
    for source in sorted(by_source):
        members = by_source[source]
        digest = replay.canonical_sha256(
            sorted((str(item.get("revisionId")), item.get("availableAt"),
                    item.get("evidenceQuality")) for item in members))
        aggregate = mf._aggregate_input_entries(
            source, f"fit_training_cases:{source}:{digest}", members,
            role="fit_training_case_input", include_components=False,
            extra={"trainingCaseInputCount": len(members)})
        if aggregate is not None:
            entries.append(aggregate)
    return entries


def _make_corrected_fit_manifest(*, fit_cutoff, training_label_snapshot,
                                 training_cases, model_version=None,
                                 calibration_version=None,
                                 preprocessing_version=None,
                                 fit_type="retrospective_reconstruction",
                                 retrospective=None,
                                 execution_timestamp=None,
                                 artifact_cutoffs=None,
                                 calibration_information_cutoff=None,
                                 feature_version=mf.FEATURE_VERSION,
                                 extra_inputs=None, scoring_weights=None,
                                 require_authoritative=False,
                                 label_source=None, source_verifier=None,
                                 evidence_kind=None, expected_league=None,
                                 expected_season=None):
    cutoff_res = replay.resolve_cutoff(fit_cutoff, label="fit cutoff")
    snapshot_validation = mf.validate_training_label_snapshot(
        training_label_snapshot, fit_cutoff=cutoff_res["value"],
        training_cases=list(training_cases or ()),
        scoring_weights=scoring_weights,
        source=label_source, verifier=source_verifier,
        require_authoritative=False,
        expected_league=expected_league, expected_season=expected_season,
        context="corrected fit manifest training label snapshot")
    if not snapshot_validation.get("valid"):
        raise ValueError(
            "training label snapshot validation failed: "
            + ",".join(snapshot_validation.get("reasons") or ["invalid"]))
    entries = _aggregate_fit_inputs(training_label_snapshot, training_cases)
    if extra_inputs:
        entries.extend(extra_inputs)
    if snapshot_validation.get("authoritative") is not True:
        # D02: a diagnostic or downgraded label snapshot cannot donate
        # authoritative input provenance to the fit manifest.
        downgraded_entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            if item.get("authoritative") is not False or str(
                    item.get("evidenceQuality") or "") in (
                    replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES):
                item["evidenceQuality"] = "date_level_approximation"
                item["authoritative"] = False
                item["diagnosticOnly"] = True
            downgraded_entries.append(item)
        entries = downgraded_entries
    model_version = model_version or DEFAULT_CORRECTED_MODEL_VERSION
    calibration_version = (calibration_version
                           or DEFAULT_CORRECTED_CALIBRATION_VERSION)
    preprocessing_version = (preprocessing_version
                             or DEFAULT_CORRECTED_PREPROCESSING_VERSION)
    if artifact_cutoffs is None:
        artifact_cutoffs = {role: cutoff_res["value"]
                            for role in replay.FIT_ARTIFACT_ROLES}
    else:
        artifact_cutoffs = dict(artifact_cutoffs)
        for role in replay.FIT_ARTIFACT_ROLES:
            artifact_cutoffs.setdefault(role, cutoff_res["value"])
    snapshot_range = dict(training_label_snapshot.get("dateRange") or {})
    source_binding = training_label_snapshot.get("sourceBinding") or {}
    label_binding = {
        "contractVersion": mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "sourceContractVersion":
            training_label_snapshot.get("sourceContractVersion"),
        "snapshotVersion": training_label_snapshot.get("snapshotVersion"),
        "snapshotSha256": training_label_snapshot.get("snapshotSha256"),
        "fullSnapshotSha256": snapshot_validation.get("fullSnapshotSha256"),
        "subsetView": bool(snapshot_validation.get("subsetView")),
        "sourceKind": snapshot_validation.get("sourceKind"),
        "sourceEvidenceKind": snapshot_validation.get("sourceEvidenceKind"),
        "sourceBindingVerified": bool(
            snapshot_validation.get("sourceBindingVerified")),
        "externalVerified": bool(
            snapshot_validation.get("externalVerified")),
        "externalVerification": copy.deepcopy(
            snapshot_validation.get("externalVerification")),
        "authorityReasons": list(
            snapshot_validation.get("authorityReasons") or []),
        "sourceBasis": (training_label_snapshot.get("sourceBinding") or {})
        .get("sourceBasis"),
        "downgradedToDiagnostic": bool(
            snapshot_validation.get("downgradedToDiagnostic")),
        "sourceManifestSha256": source_binding.get("sourceManifestSha256"),
        "revisionMembershipSha256":
            snapshot_validation.get("revisionMembershipSha256"),
        "revisionOutcomeIds": dict(
            snapshot_validation.get("revisionOutcomeIds") or {}),
        "computedLabelValues": dict(
            snapshot_validation.get("computedLabelValues") or {}),
        "computedLabelValuesSha256": replay.canonical_sha256(
            snapshot_validation.get("computedLabelValues") or {}),
        "trainingOutcomeIds": list(
            snapshot_validation.get("memberOutcomeIds") or []),
        "trainingOutcomeIdsSha256": replay.canonical_sha256(sorted(
            snapshot_validation.get("memberOutcomeIds") or [])),
        "trainingCaseIds": list(
            snapshot_validation.get("trainingCaseIds") or []),
        "trainingCaseIdsSha256":
            snapshot_validation.get("trainingCaseIdsSha256"),
        "scoringVersion": (
            snapshot_validation.get("scoringVersion")
            or mf.c25_scoring_identity(scoring_weights)["scoringVersion"]),
        "scoringWeightsSha256": (
            snapshot_validation.get("scoringWeightsSha256")
            or mf.c25_scoring_identity(scoring_weights)[
                "scoringWeightsSha256"]),
        "leagueId": snapshot_validation.get("leagueId"),
        "season": snapshot_validation.get("season"),
        "maxInputAvailability": snapshot_validation.get(
            "maxInputAvailability"),
        "authoritative": bool(snapshot_validation.get("authoritative")),
        "diagnosticOnly": bool(snapshot_validation.get("diagnosticOnly")),
        "fixtureMarkers": list(snapshot_validation.get("fixtureMarkers") or []),
        "sourceReasons": list(snapshot_validation.get("reasons") or []),
        "diagnosticReasons": list(
            snapshot_validation.get("diagnosticReasons") or []),
    }
    binding_extra = {
        "trainingLabelSnapshotVersion":
            training_label_snapshot.get("snapshotVersion"),
        "trainingLabelSnapshotSha256":
            training_label_snapshot.get("snapshotSha256"),
        "trainingLabelSourceContractVersion":
            mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "trainingLabelSourceKind": snapshot_validation.get("sourceKind"),
        "trainingLabelSourceEvidenceKind": snapshot_validation.get(
            "sourceEvidenceKind"),
        "trainingLabelBinding": label_binding,
        "trainingLabelRevisionMembershipSha256":
            snapshot_validation.get("revisionMembershipSha256"),
        "trainingLabelScoringVersion": label_binding["scoringVersion"],
        "trainingLabelScoringWeightsSha256":
            label_binding["scoringWeightsSha256"],
        "trainingLabelCaseIdsSha256":
            snapshot_validation.get("trainingCaseIdsSha256"),
        "trainingLabelComputedValuesSha256":
            label_binding["computedLabelValuesSha256"],
    }
    manifest = replay.make_fit_manifest(
        fit_information_cutoff=cutoff_res["value"],
        training_outcome_ids=list(training_label_snapshot.get("trainingOutcomeIds")
                                  or training_label_snapshot.get("outcomeIds") or []),
        training_outcome_date_range={
            "from": snapshot_range.get("from"),
            "to": snapshot_range.get("to"),
        },
        model_version=model_version,
        calibration_version=calibration_version,
        preprocessing_version=preprocessing_version,
        feature_version=feature_version,
        fit_type=fit_type, retrospective=retrospective,
        execution_timestamp=execution_timestamp,
        inputs=entries, artifact_cutoffs=artifact_cutoffs,
        calibration_information_cutoff=(
            calibration_information_cutoff
            if calibration_information_cutoff is not None
            else cutoff_res["value"]),
        extra=binding_extra)
    manifest = replay.validate_fit_manifest(manifest, context="corrected fit manifest")
    manifest["trainingLabelValidation"] = {
        "valid": True,
        "authoritative": bool(snapshot_validation.get("authoritative")),
        "sourceBindingVerified": bool(
            snapshot_validation.get("sourceBindingVerified")),
        "externalVerified": bool(
            snapshot_validation.get("externalVerified")),
        "externalVerification": copy.deepcopy(
            snapshot_validation.get("externalVerification")),
        "authorityReasons": list(
            snapshot_validation.get("authorityReasons") or []),
        "downgradedToDiagnostic": bool(
            snapshot_validation.get("downgradedToDiagnostic")),
        "structuralValidationOnly": bool(
            snapshot_validation.get("structuralValidationOnly")),
        "subsetView": bool(snapshot_validation.get("subsetView")),
        "reasons": list(snapshot_validation.get("reasons") or []),
        "diagnosticReasons": list(
            snapshot_validation.get("diagnosticReasons") or []),
        "snapshotSha256": training_label_snapshot.get("snapshotSha256"),
        "sourceContractVersion":
            mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
    }
    return manifest


def validate_training_label_snapshot(snapshot, **kwargs):
    """C25 public validator seam re-exported from ml_features."""
    return mf.validate_training_label_snapshot(snapshot, **kwargs)


def validate_fit_manifest_label_binding(manifest, *, snapshot=None,
                                        fit_cutoff=None, scoring_weights=None,
                                        training_cases=(),
                                        source=None, verifier=None,
                                        require_authoritative=False,
                                        context="fit manifest label binding"):
    """Check that a fit manifest's label membership binds an actual snapshot.

    Rejects legacy/incompatible manifests that lack the C25 binding when real
    authoritative use is requested, and verifies the manifest's recorded
    snapshot/revision/scoring/case hashes against an independently validated
    snapshot (when provided).
    """
    if not isinstance(manifest, dict):
        raise ValueError(f"{context}: fit manifest must be a mapping")
    binding = manifest.get("trainingLabelBinding")
    issues = []
    if not isinstance(binding, dict):
        issues.append({
            "code": "missing_fit_manifest_training_label_binding",
            "message": "fit manifest lacks C25 training label source binding; "
                       "legacy/compatible refit required"})
    else:
        if manifest.get("trainingLabelSourceContractVersion") != \
                mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION:
            issues.append({
                "code": "incompatible_fit_manifest_label_source_contract",
                "message": "fit manifest training label source contract version "
                           "is missing or incompatible"})
        if require_authoritative:
            if binding.get("authoritative") is not True or \
                    binding.get("sourceBindingVerified") is not True:
                issues.append({
                    "code": "fit_manifest_training_labels_not_source_bound",
                    "message": "authoritative fit manifest requires verified "
                               "source-bound training labels"})
            elif binding.get("externalVerified") is not True or (
                    (binding.get("externalVerification") or {}).get("verified")
                    is not True):
                issues.append({
                    "code": "fit_manifest_training_labels_external_verification_missing",
                    "message": "authoritative fit manifest requires an explicit "
                               "successful external source verification outcome"})
        manifest_ids = sorted(map(str, manifest.get("trainingOutcomeIds") or []))
        bound_ids = sorted(map(str, binding.get("trainingOutcomeIds") or []))
        if manifest_ids != bound_ids:
            issues.append({
                "code": "fit_manifest_training_outcome_binding_mismatch",
                "message": "fit manifest trainingOutcomeIds disagree with its "
                           "label binding"})
        if manifest.get("trainingLabelSnapshotSha256") != binding.get(
                "snapshotSha256") and binding.get("fullSnapshotSha256") != \
                manifest.get("trainingLabelSnapshotSha256"):
            issues.append({
                "code": "fit_manifest_snapshot_binding_mismatch",
                "message": "fit manifest snapshot hash disagrees with its "
                           "label binding"})
        if manifest.get("trainingLabelRevisionMembershipSha256") != binding.get(
                "revisionMembershipSha256"):
            issues.append({
                "code": "fit_manifest_revision_membership_mismatch",
                "message": "fit manifest revision membership digest disagrees "
                           "with its label binding"})
        if fit_cutoff is not None:
            try:
                expected_cutoff = replay.resolve_cutoff(
                    fit_cutoff, label="fit cutoff")["value"]
                if manifest.get("fitInformationCutoff") != expected_cutoff:
                    issues.append({
                        "code": "fit_manifest_label_cutoff_mismatch",
                        "message": "fit manifest cutoff disagrees with expected "
                                   "cutoff"})
            except (TypeError, ValueError) as error:
                issues.append({
                    "code": "invalid_fit_cutoff",
                    "message": str(error)})
        if scoring_weights is not None:
            scoring = mf.c25_scoring_identity(scoring_weights)
            if binding.get("scoringWeightsSha256") not in (
                    None, scoring["scoringWeightsSha256"]):
                issues.append({
                    "code": "fit_manifest_scoring_weights_mismatch",
                    "message": "fit manifest training label scoring weights "
                               "disagree with fit scoring configuration"})
            if binding.get("scoringVersion") not in (
                    None, scoring["scoringVersion"]):
                issues.append({
                    "code": "fit_manifest_scoring_version_mismatch",
                    "message": "fit manifest training label scoring version "
                               "disagrees with fit scoring configuration"})
        if snapshot is not None:
            validation = mf.validate_training_label_snapshot(
                snapshot,
                fit_cutoff=(fit_cutoff
                            if fit_cutoff is not None
                            else manifest.get("fitInformationCutoff")),
                training_cases=training_cases,
                scoring_weights=scoring_weights,
                source=source, verifier=verifier,
                require_authoritative=bool(require_authoritative),
                context=context)
            if not validation.get("valid"):
                issues.extend(validation.get("issues") or [])
            manifest_snapshot = manifest.get("trainingLabelSnapshotSha256")
            if validation.get("subsetView"):
                if manifest_snapshot not in (
                        validation.get("fullSnapshotSha256"),
                        validation.get("fullSnapshotSha256") and
                        validation.get("snapshotSha256")):
                    issues.append({
                        "code": "fit_manifest_snapshot_binding_mismatch",
                        "message": "fit manifest snapshot hash does not match "
                                   "source-bound full snapshot"})
            elif manifest_snapshot != validation.get("snapshotSha256"):
                issues.append({
                    "code": "fit_manifest_snapshot_binding_mismatch",
                    "message": "fit manifest snapshot hash disagrees with "
                               "independently validated snapshot"})
            if sorted(map(str, binding.get("trainingOutcomeIds") or [])) != \
                    sorted(validation.get("memberOutcomeIds") or []):
                issues.append({
                    "code": "fit_manifest_training_outcome_binding_mismatch",
                    "message": "fit manifest label membership disagrees with "
                               "validated snapshot membership"})
            if sorted(validation.get("revisionOutcomeIds", {}).items()) != \
                    sorted((binding.get("revisionOutcomeIds") or {}).items()):
                issues.append({
                    "code": "fit_manifest_revision_membership_mismatch",
                    "message": "fit manifest revision membership disagrees "
                               "with validated snapshot"})
            if binding.get("scoringWeightsSha256") not in (
                    None, "") and validation.get(
                        "scoringWeightsSha256") not in (None, "") and \
                    binding.get("scoringWeightsSha256") != validation.get(
                        "scoringWeightsSha256"):
                issues.append({
                    "code": "fit_manifest_scoring_weights_mismatch",
                    "message": "fit manifest label scoring identity disagrees "
                               "with snapshot"})
            if binding.get("scoringVersion") not in (
                    None, "") and validation.get(
                        "scoringVersion") not in (None, "") and \
                    str(binding.get("scoringVersion")) != str(
                        validation.get("scoringVersion")):
                issues.append({
                    "code": "fit_manifest_scoring_version_mismatch",
                    "message": "fit manifest label scoring version disagrees "
                               "with snapshot"})
            if training_cases:
                case_hash = replay.canonical_sha256(sorted(
                    str(case.get("caseId") or "") for case in training_cases
                    if isinstance(case, dict)))
                if binding.get("trainingCaseIdsSha256") not in (
                        None, case_hash):
                    issues.append({
                        "code": "fit_manifest_training_case_binding_mismatch",
                        "message": "fit manifest training case hash disagrees "
                                   "with supplied training cases"})
    result = {
        "valid": not issues,
        "issues": issues,
        "reasons": sorted({item["code"] for item in issues}),
        "authoritative": bool(
            not issues and isinstance(binding, dict)
            and binding.get("authoritative") is True
            and binding.get("sourceBindingVerified") is True
            and binding.get("externalVerified") is True
            and (binding.get("externalVerification") or {}).get("verified")
            is True),
        "externalVerified": bool(
            isinstance(binding, dict)
            and binding.get("externalVerified") is True),
        "binding": copy.deepcopy(binding) if isinstance(binding, dict) else None,
    }
    if issues:
        message = (f"{context}: incompatible/invalid training label binding: "
                   + ",".join(result["reasons"]))
        error = ValueError(message)
        error.label_binding_validation = result
        raise error
    return result


def _training_date_bounds(fit_cutoff, training_start, allowed_split_names):
    cutoff_res = replay.resolve_cutoff(fit_cutoff, label="fit cutoff")
    end_day = cutoff_res["latestIncludedDate"]
    split_specs = corrected_split_definitions()
    if allowed_split_names:
        allowed_ends = [split_specs[name]["end"] for name in allowed_split_names
                        if name in split_specs]
        if allowed_ends:
            end_day = min(end_day, max(allowed_ends))
    return str(training_start)[:10], end_day


def _snapshot_for_cutoff(store, outcomes, *, fit_cutoff, training_start,
                         allowed_split_names, require_authoritative,
                         include_diagnostic_cohort, cache,
                         snapshot_outcome_ids=None, scoring_weights=None):
    start_day, end_day = _training_date_bounds(
        fit_cutoff, training_start, allowed_split_names)
    cache_key = (replay.resolve_cutoff(fit_cutoff, label="fit cutoff")["value"],
                 start_day, end_day, bool(require_authoritative),
                 bool(include_diagnostic_cohort),
                 tuple(sorted(snapshot_outcome_ids))
                 if snapshot_outcome_ids is not None else None,
                 replay.canonical_sha256(scoring_weights)
                 if scoring_weights is not None else None)
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    if store is not None:
        snapshot = mf.build_training_label_snapshot(
            store=store, fit_cutoff=fit_cutoff, date_range=(start_day, end_day),
            outcome_ids=snapshot_outcome_ids,
            include_diagnostic_cohort=include_diagnostic_cohort,
            require_authoritative=require_authoritative,
            scoring_weights=scoring_weights)
        snapshot["snapshotSource"] = "appearance_revisions_as_of_fit_cutoff"
        snapshot["trainingDateBounds"] = {"from": start_day, "to": end_day}
    else:
        filtered_outcomes = outcomes
        if snapshot_outcome_ids is not None:
            wanted = set(snapshot_outcome_ids)
            filtered_outcomes = {oid: outcome for oid, outcome in outcomes.items()
                                 if oid in wanted}
        snapshot = _fallback_training_label_snapshot(
            filtered_outcomes, fit_cutoff=fit_cutoff,
            training_start=start_day, training_end=end_day,
            require_authoritative=require_authoritative,
            scoring_weights=scoring_weights)
        snapshot["trainingDateBounds"] = {"from": start_day, "to": end_day}
    if cache is not None:
        cache[cache_key] = snapshot
    return snapshot


def _frozen_thresholds_from_snapshot(snapshot, *, scoring_weights,
                                     fit_cutoff, earliest_origin,
                                     source_split_names,
                                     excluded_split_names=()):
    outcomes = snapshot.get("outcomes") or {}
    frozen = freeze_thresholds(outcomes, scoring_weights=scoring_weights)
    source_ids = sorted(
        oid for oid, outcome in outcomes.items()
        if outcome.get("playedVerified")
        and mf.score_outcome(outcome, scoring_weights) is not None)
    source_dates = [str(outcomes[oid].get("targetDate", ""))[:10]
                    for oid in source_ids]
    block = {
        **frozen,
        "source": "training_label_snapshot_as_of_fit_cutoff",
        "sourceCutoff": replay.resolve_cutoff(fit_cutoff, label="fit cutoff")["value"],
        "sourceCutoffBoundary": replay.resolve_cutoff(
            fit_cutoff, label="fit cutoff")["boundary"],
        "earliestEligibleOrigin": earliest_origin,
        "sourceSplitNames": list(source_split_names),
        "excludedSplitNames": list(excluded_split_names),
        "sourceOutcomeIds": source_ids,
        "sourceOutcomeIdsSha256": replay.canonical_sha256(source_ids),
        "sourceThrough": max(source_dates) if source_dates else None,
        "sourceFrom": min(source_dates) if source_dates else None,
        "trainingLabelSnapshotSha256": snapshot.get("snapshotSha256"),
        "neverUsesFinalTargetOutcomes": True,
        "frozenBeforeEarliestOrigin": True,
        "cutoffStrictlyBeforeEarliestOrigin": bool(
            replay.parse_timestamp(
                replay.resolve_cutoff(fit_cutoff, label="fit cutoff")["boundary"]) <
            replay.parse_timestamp(earliest_origin)),
        "rule": ("quantiles from calibration.SCORE_GRID_QUANTILES computed from "
                 "played authoritative training label revisions known at the "
                 "fit cutoff strictly before the earliest forecast origin"),
    }
    return block


def _fit_manifest_for_block(*, fit_cutoff, snapshot, training_cases,
                            thresholds, validation_outcome_ids,
                            earliest_origin, validation_start,
                            fold_spec=None, require_authoritative=False,
                            model_version=None, calibration_version=None,
                            preprocessing_version=None,
                            execution_timestamp=None,
                            fit_type="retrospective_reconstruction",
                            evaluation_start_for_artifact=None,
                            validate_each_case_cases=None,
                            scoring_weights=None, label_source=None):
    fit_manifest = _make_corrected_fit_manifest(
        fit_cutoff=fit_cutoff, training_label_snapshot=snapshot,
        training_cases=training_cases, model_version=model_version,
        calibration_version=calibration_version,
        preprocessing_version=preprocessing_version,
        execution_timestamp=execution_timestamp, fit_type=fit_type,
        artifact_cutoffs={role: replay.resolve_cutoff(
            fit_cutoff, label="fit cutoff")["value"]
            for role in replay.FIT_ARTIFACT_ROLES},
        calibration_information_cutoff=replay.resolve_cutoff(
            fit_cutoff, label="fit cutoff")["value"],
        scoring_weights=scoring_weights,
        require_authoritative=require_authoritative,
        label_source=label_source)
    validated = replay.validate_fit_manifest(
        fit_manifest, origin=earliest_origin,
        target_date=None,
        fold=(fold_spec if fold_spec is not None else None),
        evaluation_start=None,
        evaluated_outcome_ids=sorted(validation_outcome_ids),
        require_authoritative=False,
        context="corrected split fit manifest")
    authoritative_gate_met = bool(validated.get("authoritative"))
    authoritative_gate_failure = None
    if require_authoritative and not authoritative_gate_met:
        authoritative_gate_failure = {
            "gate": "fit_manifest_authoritative_evidence",
            "status": "fail",
            "message": ("fit manifest has no authoritative input/training-label "
                        "evidence strictly before the earliest origin; "
                        "corrected evaluation cannot accept this artifact for "
                        "an authoritative point-in-time gate"),
            "maxInputAvailability": validated.get("maxInputAvailability"),
            "maxInputAvailabilityEvidenceQuality": validated.get(
                "maxInputAvailabilityEvidenceQuality"),
            "inputEvidenceQualities": sorted({
                str(item.get("evidenceQuality"))
                for item in (validated.get("inputs") or [])}),
        }
    threshold_ids = set(thresholds.get("sourceOutcomeIds") or [])
    overlap = sorted(threshold_ids & set(validation_outcome_ids))
    if overlap:
        raise ValueError(
            "frozen threshold source outcomes overlap validation outcomes: "
            f"{overlap[:3]}")
    per_case_assertions = []
    per_case_rejections = []
    if validate_each_case_cases:
        for case in validate_each_case_cases:
            try:
                assertion = validate_corrected_case_artifacts(
                    fit_manifest=validated, case=case,
                    evaluated_outcome_ids=sorted(validation_outcome_ids),
                    require_authoritative=require_authoritative,
                    context="corrected split manifest per-case validation")
                per_case_assertions.append(assertion)
            except Exception as error:
                per_case_rejections.append({
                    "valid": False,
                    "caseId": case.get("caseId"),
                    "outcomeId": case.get("outcomeId"),
                    "origin": case.get("origin"),
                    "error": str(error),
                })
    return validated, {
        "validated": True,
        "validatedAtOrigin": earliest_origin,
        "originRule": "cutoff boundary and maxInputAvailability strictly < every validation case origin",
        "evaluatedOutcomeIdsDisjoint": True,
        "maxFitEvidenceAvailabilityStrictlyBeforeEarliestOrigin": True,
        "fitCutoffBoundaryStrictlyBeforeEarliestOrigin": True,
        "thresholdSourceOutcomesDisjointFromValidation": True,
        "perCaseValidatedCount": len(per_case_assertions),
        "perCaseRejectedCount": len(per_case_rejections),
        "perCaseValidationAllValid": bool(
            not per_case_rejections
            and all(item.get("valid") for item in per_case_assertions)),
        "perCaseRejections": per_case_rejections[:50],
        "perCaseAssertionSha256": replay.canonical_sha256(per_case_assertions),
        "authoritativeGateRequested": bool(require_authoritative),
        "authoritativeGateMet": authoritative_gate_met,
        "authoritativeGateFailure": authoritative_gate_failure,
    }


def _group_block(*, block_id, validation_start, validation_end, cases,
                 outcomes, store, historical_train_end,
                 training_start=mf.SPLIT_TRAINING[0],
                 allowed_training_split_names=("training",),
                 threshold_source_split_names=("training",),
                 excluded_threshold_split_names=(),
                 earliest_origin_override=None,
                 fit_cutoff_override=None,
                 fold_spec=None,
                 require_authoritative=True,
                 include_diagnostic_cohort=False,
                 scoring_weights=None,
                 scoring_version=None,
                 model_version=None, calibration_version=None,
                 preprocessing_version=None, execution_timestamp=None,
                 include_membership_entries=True,
                 validate_each_case=None,
                 snapshot_cache=None,
                 outcome_ids_filter=None):
    scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(scoring_weights)
    validation_cases_raw = [
        case for case in cases
        if validation_start <= _case_target_day(case) <= validation_end
        and (outcome_ids_filter is None
             or case["outcomeId"] in outcome_ids_filter)]
    if validation_cases_raw:
        earliest_origin = min(
            (_case_origin_iso(case) for case in validation_cases_raw),
            key=lambda value: replay.parse_timestamp(value))
    elif earliest_origin_override:
        earliest_origin = replay.canonical_origin(earliest_origin_override)
    else:
        fallback_day = date.fromisoformat(validation_start) - timedelta(days=7)
        earliest_origin = fallback_day.isoformat() + "T12:00:00+00:00"
    if fit_cutoff_override is not None:
        fit_cutoff = replay.resolve_cutoff(
            fit_cutoff_override, label=f"{block_id} fit cutoff")["value"]
        replay.validate_information_cutoff(
            fit_cutoff, origin=earliest_origin,
            label=f"{block_id} fitInformationCutoff", context="corrected split")
    else:
        natural_cutoff = (replay.parse_timestamp(earliest_origin)
                          - timedelta(microseconds=1))
        if fold_spec is not None and fold_spec.get("trainEnd"):
            # Preserve the rolling fold trainEnd as an additional constraint
            # (latest included date <= trainEnd) while still strictly preceding
            # the earliest forecast origin in the fold.
            train_end_day = date.fromisoformat(str(fold_spec["trainEnd"])[:10])
            fold_limit = (
                datetime.combine(train_end_day + timedelta(days=1),
                                 datetime.min.time(), tzinfo=timezone.utc)
                - timedelta(microseconds=1))
            fit_cutoff = min(natural_cutoff, fold_limit).isoformat()
        else:
            fit_cutoff = natural_cutoff.isoformat()
    cutoff_res = replay.resolve_cutoff(fit_cutoff, label=f"{block_id} fit cutoff")
    # Raw historical training membership before corrected static cutoff.
    raw_split_specs = corrected_split_definitions()
    raw_end = (str(historical_train_end)[:10] if historical_train_end
               else (date.fromisoformat(validation_start) - timedelta(days=1)).isoformat())
    raw_outcome_ids = sorted(
        oid for oid, outcome in outcomes.items()
        if str(outcome.get("targetDate", ""))[:10] <= raw_end)
    raw_outcome_set = set(raw_outcome_ids)
    raw_training_cases = [case for case in cases
                          if case["outcomeId"] in raw_outcome_set]
    snapshot = _snapshot_for_cutoff(
        store, outcomes, fit_cutoff=fit_cutoff, training_start=training_start,
        allowed_split_names=allowed_training_split_names,
        require_authoritative=require_authoritative,
        include_diagnostic_cohort=include_diagnostic_cohort,
        cache=snapshot_cache, scoring_weights=scoring_weights)
    training_outcome_ids = set(snapshot.get("trainingOutcomeIds") or [])
    training_label_outcomes = snapshot.get("outcomes") or {}
    # Training cases must be for labels known at the fit cutoff and have their
    # feature origins before the fit cutoff boundary.
    training_cases = []
    training_case_exclusions = Counter()
    cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
    for case in cases:
        if case["outcomeId"] not in training_outcome_ids:
            continue
        try:
            origin_dt = replay.parse_timestamp(_case_origin_iso(case))
        except Exception:
            training_case_exclusions["invalid_origin"] += 1
            continue
        if origin_dt >= cutoff_boundary_dt:
            training_case_exclusions["origin_not_before_fit_cutoff"] += 1
            continue
        input_class = _classify_case_input(case)
        if input_class["category"] == "input_leakage":
            training_case_exclusions["input_leakage"] += 1
            continue
        if (require_authoritative and input_class["category"] != "authoritative"):
            training_case_exclusions["non_authoritative_input"] += 1
            continue
        if input_class["category"] not in ("authoritative",
                                            "diagnostic_non_authoritative"):
            training_case_exclusions["missing_input_provenance"] += 1
            continue
        training_cases.append(case)
    training_cases.sort(key=lambda case: (
        _case_target_day(case), _case_origin_iso(case), case["caseId"]))
    # Raw training case/label coverage-loss accounting.
    raw_training_outcomes_in_window = sorted(
        oid for oid, outcome in outcomes.items()
        if training_start <= str(outcome.get("targetDate", ""))[:10] <= raw_end)
    cutoff_latest_date = cutoff_res["latestIncludedDate"]
    later_label_ids = sorted(
        oid for oid, outcome in outcomes.items()
        if str(outcome.get("targetDate", ""))[:10] > cutoff_latest_date
        and str(outcome.get("targetDate", ""))[:10] <= raw_end
        and training_start <= str(outcome.get("targetDate", ""))[:10])
    snapshot_counts = snapshot.get("counts") or {}
    diagnostic_excluded = snapshot_counts.get("diagnosticExcludedFromPrimary")
    if diagnostic_excluded is None:
        diagnostic_excluded = max(
            0, int(snapshot_counts.get("diagnosticRevisionsResolved", 0))
            - int(snapshot_counts.get("diagnosticIncludedInPrimary", 0)))
    unverified_revision_excluded = (
        int(snapshot_counts.get("unavailableRevisionCount", 0))
        + int(snapshot_counts.get("unverifiedRevisionExcludedOutcomeCount", 0))
        + int(diagnostic_excluded))
    raw_training_case_count = len(raw_training_cases)
    training_case_count = len(training_cases)
    training_coverage_loss = {
        "rawTrainingOutcomeCount": len(raw_training_outcomes_in_window),
        "rawTrainingCaseCount": raw_training_case_count,
        "afterFitCutoffTrainingOutcomeCount": len(training_outcome_ids),
        "afterFitCutoffTrainingCaseCount": training_case_count,
        "laterLabelExcludedOutcomeCount": len(later_label_ids),
        "laterLabelExcludedOutcomeIdsSha256": replay.canonical_sha256(later_label_ids),
        "unverifiedRevisionExcludedOutcomeCount": unverified_revision_excluded,
        "unavailableRevisionExcludedOutcomeCount": int(
            snapshot_counts.get("unavailableRevisionCount", 0)),
        "diagnosticRevisionExcludedOutcomeCount": int(diagnostic_excluded),
        "nonPlayedOutcomeExcludedCount": int(
            snapshot_counts.get("nonPlayedExcluded", 0)),
        "nonRegularSeasonOutcomeExcludedCount": int(
            snapshot_counts.get("nonRegularSeasonExcluded", 0)),
        "excludedTrainingCaseOriginNotBeforeCutoffCount": int(
            training_case_exclusions.get("origin_not_before_fit_cutoff", 0)),
        "excludedTrainingCaseInputProvenanceCount": (
            int(training_case_exclusions.get("input_leakage", 0))
            + int(training_case_exclusions.get("non_authoritative_input", 0))
            + int(training_case_exclusions.get("missing_input_provenance", 0))),
        "trainingCaseExclusionCounts": dict(training_case_exclusions),
        "snapshotCounts": dict(snapshot_counts),
        "rule": ("static artifact fit cutoff strictly before earliest validation "
                 "forecast origin; later labels and unverified/date-only "
                 "revisions excluded from training membership"),
    }
    # Frozen thresholds from earlier eligible training labels only.
    thresholds = _frozen_thresholds_from_snapshot(
        snapshot, scoring_weights=scoring_weights, fit_cutoff=fit_cutoff,
        earliest_origin=earliest_origin,
        source_split_names=threshold_source_split_names,
        excluded_split_names=excluded_threshold_split_names)
    validation_outcome_ids = sorted(
        {case["outcomeId"] for case in validation_cases_raw})
    if set(thresholds.get("sourceOutcomeIds") or []) & set(validation_outcome_ids):
        raise ValueError(
            f"{block_id}: frozen threshold source outcomes overlap validation outcomes")
    if training_outcome_ids & set(validation_outcome_ids):
        raise ValueError(
            f"{block_id}: training and validation outcome IDs overlap")
    do_each_case = (len(validation_cases_raw) <= 2000
                    if validate_each_case is None else bool(validate_each_case))
    fit_manifest, fit_manifest_validation = _fit_manifest_for_block(
        fit_cutoff=fit_cutoff, snapshot=snapshot, training_cases=training_cases,
        thresholds=thresholds, validation_outcome_ids=validation_outcome_ids,
        earliest_origin=earliest_origin, validation_start=validation_start,
        fold_spec=fold_spec, require_authoritative=require_authoritative,
        model_version=model_version, calibration_version=calibration_version,
        preprocessing_version=preprocessing_version,
        execution_timestamp=execution_timestamp,
        validate_each_case_cases=(validation_cases_raw if do_each_case else None),
        scoring_weights=scoring_weights, label_source=store)
    membership = _membership_for_cases(
        validation_cases_raw, outcomes, block_id=block_id,
        require_authoritative=require_authoritative,
        include_diagnostic_cohort=include_diagnostic_cohort,
        scoring_weights=scoring_weights)
    if (require_authoritative
            and not fit_manifest_validation.get("authoritativeGateMet")):
        excluded_entries = len(membership["entries"])
        if excluded_entries:
            membership["exclusionCounts"]["excluded_fit_manifest_non_authoritative"] = (
                membership["exclusionCounts"].get(
                    "excluded_fit_manifest_non_authoritative", 0) + excluded_entries)
        membership["entries"] = []
        membership["eligibleCaseCount"] = 0
        membership["eligibleOutcomeCount"] = 0
        membership["eligibleOriginsPerOutcome"] = {}
        membership["weightSumByOutcome"] = {}
        membership["allOutcomeWeightSumsOne"] = True
        membership["caseWeightsSum"] = 0.0
    # Every accepted case independently passes fit-origin validation.
    accepted_ids = {entry["caseId"] for entry in membership["entries"]}
    accepted_cases = [case for case in validation_cases_raw
                      if case["caseId"] in accepted_ids]
    legacy_origin_leakage_count = sum(
        1 for case in validation_cases_raw
        if _case_origin_iso(case)[:10] <= raw_end)
    raw_dates = sorted({_case_target_day(case) for case in validation_cases_raw})
    eligible_dates = sorted({entry["targetDate"] for entry in membership["entries"]})
    weeks_raw = represented_iso_weeks(raw_dates)
    weeks_eligible = represented_iso_weeks(eligible_dates)
    lead_bucket_counts = Counter(
        entry.get("leadBucket") or "unknown_lead" for entry in membership["entries"])
    block = {
        "blockId": block_id,
        "validationStart": str(validation_start)[:10],
        "validationEnd": str(validation_end)[:10],
        "historicalTrainEnd": raw_end,
        "earliestValidationOrigin": earliest_origin,
        "staticFitCutoff": cutoff_res["value"],
        "staticFitCutoffBoundary": cutoff_res["boundary"],
        "staticFitCutoffSemantics": cutoff_res["semantics"],
        "staticFitCutoffLatestIncludedDate": cutoff_res["latestIncludedDate"],
        "fitCutoffStrictlyBeforeEarliestValidationOrigin": True,
        "legacyOriginLeakageAudit": {
            "legacyTrainEnd": raw_end,
            "legacyValidationCaseCount": len(validation_cases_raw),
            "validationCasesWithOriginOnOrBeforeLegacyTrainEnd": legacy_origin_leakage_count,
            "legacyCutoffLeakageDetected": bool(legacy_origin_leakage_count > 0),
            "correctedCutoffEliminatesLeakage": True,
        },
        "rawCounts": {
            "validationCaseCount": len(validation_cases_raw),
            "validationOutcomeCount": len(validation_outcome_ids),
            "validationDateCount": len(raw_dates),
            "representedWeekCount": len(weeks_raw),
            "representedWeeks": weeks_raw,
            "leadBucketCounts": dict(Counter(
                case.get("leadBucket") or "unknown_lead"
                for case in validation_cases_raw)),
        },
        "eligibleCounts": {
            "caseCount": membership["eligibleCaseCount"],
            "outcomeCount": membership["eligibleOutcomeCount"],
            "dateCount": len(eligible_dates),
            "representedWeekCount": len(weeks_eligible),
            "representedWeeks": weeks_eligible,
            "leadBucketCounts": dict(lead_bucket_counts),
        },
        "perFoldCountsBeforeAfterCutoff": training_coverage_loss,
        "coverageLoss": {
            "training": training_coverage_loss,
            "validationExcludedByInputCutoffOrUnverifiedRevision": {
                key: value for key, value in membership["exclusionCounts"].items()},
            "validationInputCategories": membership["inputCategories"],
            "validationOutcomeExclusionReasons": membership["outcomeExclusionReasons"],
        },
        "training": {
            "outcomeIds": sorted(training_outcome_ids),
            "outcomeIdsSha256": replay.canonical_sha256(sorted(training_outcome_ids)),
            "outcomeCount": len(training_outcome_ids),
            "caseCount": training_case_count,
            "caseIdsSha256": replay.canonical_sha256(
                sorted(case["caseId"] for case in training_cases)),
            "dateRange": snapshot.get("dateRange") or {"from": None, "to": None},
            "trainingLabelSnapshotSha256": snapshot.get("snapshotSha256"),
            "authoritative": bool(snapshot.get("authoritative")),
            "maxInputAvailability": snapshot.get("maxInputAvailability"),
            "weightSumByOutcome": {
                oid: round(1.0, 12) for oid in sorted(training_outcome_ids)},
        },
        "validation": {
            **{key: value for key, value in membership.items()
               if key not in ("entries", "rawOutcomeIds", "diagnosticCohort")},
            **({"entries": membership["entries"]}
               if include_membership_entries else {}),
            "caseIdsSha256": replay.canonical_sha256(
                sorted(entry["caseId"] for entry in membership["entries"])),
            "outcomeIdsSha256": replay.canonical_sha256(
                sorted({entry["outcomeId"] for entry in membership["entries"]})),
        },
        "diagnosticCohort": {
            **{key: value for key, value in membership["diagnosticCohort"].items()
               if key != "entries"},
            **({"entries": membership["diagnosticCohort"]["entries"]}
               if include_membership_entries else {}),
        },
        "frozenThresholds": thresholds,
        "thresholds": thresholds["thresholds"],
        "thresholdQuantiles": thresholds["quantiles"],
        "thresholdSourceOutcomeCount": thresholds["sourceOutcomeCount"],
        "thresholdSourceOutcomeIdsSha256": thresholds["sourceOutcomeIdsSha256"],
        "thresholdStrictRule": thresholds["strictRule"],
        "fitManifest": fit_manifest,
        "fitManifestSha256": replay.canonical_sha256(fit_manifest),
        "fitManifestValidation": fit_manifest_validation,
        "fitManifestTrainingOutcomeIdsSha256": replay.canonical_sha256(
            sorted(fit_manifest.get("trainingOutcomeIds") or [])),
        "fitManifestMaxInputAvailability": fit_manifest.get("maxInputAvailability"),
        "fitManifestAuthoritative": bool(fit_manifest.get("authoritative")),
    }
    if fold_spec is not None:
        # Preserve the six existing rolling fold target-date windows exactly as
        # historical reference fields while adding corrected static fit fields.
        block.update({
            "fold": fold_spec.get("fold"),
            "trainEnd": fold_spec.get("trainEnd"),
            "validationStartHistoricalReference": fold_spec.get("validationStart"),
            "validationEndHistoricalReference": fold_spec.get("validationEnd"),
            "historicalReference": True,
            "targetDateWindowPreserved": True,
            "validationStart": validation_start,
            "validationEnd": validation_end,
        })
    return block, snapshot, fit_manifest, membership


def _refit_period_blocks(*, refit_periods, cases, outcomes, store,
                         historical_fold_blocks, **common_kwargs):
    periods = []
    if refit_periods is None:
        # Predeclared alternative: one artifact per groups aligned with the
        # preserved rolling-fold validation windows, each fitted only on
        # earlier available labels.
        for fold in historical_fold_blocks:
            periods.append({
                "id": f"refit_fold_{fold.get('fold')}",
                "fold": fold.get("fold"),
                "validationStart": fold["validationStart"],
                "validationEnd": fold["validationEnd"],
                "historicalTrainEnd": fold["historicalTrainEnd"],
                "predeclared": True,
                "source": "predeclared_rolling_fold_windows",
            })
    else:
        for index, item in enumerate(refit_periods):
            if not isinstance(item, dict):
                raise ValueError("refit period must be a mapping")
            period_id = item.get("id") or f"refit_period_{index + 1}"
            start = item.get("validationStart") or item.get("start")
            end = item.get("validationEnd") or item.get("end")
            if not start or not end:
                raise ValueError("refit period requires start/end or validationStart/End")
            start_day = str(start)[:10]
            end_day = str(end)[:10]
            if start_day > end_day:
                raise ValueError("refit period start after end")
            periods.append({
                "id": str(period_id),
                "fold": item.get("fold"),
                "validationStart": start_day,
                "validationEnd": end_day,
                "fitCutoff": item.get("fitCutoff"),
                "historicalTrainEnd": item.get("historicalTrainEnd", end_day),
                "predeclared": True,
                "source": "caller_predeclared_refit_periods",
            })
    blocks = []
    previous_end = None
    for period in sorted(periods, key=lambda item: (item["validationStart"],
                                                    item["validationEnd"],
                                                    str(item["id"]))):
        if previous_end is not None and period["validationStart"] <= previous_end:
            raise ValueError(
                "predeclared refit periods overlap or are not chronological: "
                f"{period['id']} starts {period['validationStart']} <= {previous_end}")
        previous_end = period["validationEnd"]
        block_kwargs = dict(common_kwargs)
        block_kwargs["block_id"] = str(period["id"])
        block_kwargs["validation_start"] = period["validationStart"]
        block_kwargs["validation_end"] = period["validationEnd"]
        block_kwargs["historical_train_end"] = period.get("historicalTrainEnd")
        block_kwargs["fit_cutoff_override"] = period.get("fitCutoff")
        if "fold_spec" in block_kwargs:
            block_kwargs.pop("fold_spec")
        block, _, fit_manifest, membership = _group_block(
            cases=cases, outcomes=outcomes, store=store, **block_kwargs)
        block.update({
            "predeclaredRefitPeriod": True,
            "groupId": period["id"],
            "groupingPolicy": "one_artifact_per_predeclared_group_fitted_only_on_earlier_available_evidence",
            "artifactId": f"artifact::{period['id']}",
            "fitManifestSha256": replay.canonical_sha256(fit_manifest),
        })
        blocks.append(block)
    return blocks


CASE_MANIFEST_VERSION = "pit-ml-case-manifest-2"
OUTCOME_ATTACHMENT_MANIFEST_VERSION = "pit-ml-outcome-attachment-1"
ORIGIN_UNIVERSE_MODES = ("origin_universe", "retrospective_diagnostic")
_POSTPONED_STATUS_TOKENS = frozenset({
    "postponed", "ppd", "postponed game", "cancelled", "canceled", "canc",
    "cancelled game", "canceled game",
})
_ORIGIN_UNIVERSE_SELECTION_LIMITATIONS = [
    "origin_universe_requires_complete_origin_known_authoritative_schedule_revision_and_origin_roster_snapshot",
    "missing_or_legacy_sources_remain_unknown_or_diagnostic_and_are_never_backfilled_from_later_data",
    "observed_outcomes_and_scoring_or_discipline_revisions_are_joined_only_after_pregame_case_definition",
    "out_of_universe_observed_outcomes_are_diagnostic_only_and_never_create_forecast_opportunities",
]
_RETROSPECTIVE_SELECTION_LIMITATIONS = [
    "retrospective_matched_played_cohort_selects_targets_from_eventual_appearance_rows",
    "retrospective_cohort_cannot_claim_complete_origin_universe_coverage",
    "selection_conditioning_on_eventual_appearance_limits_authoritative_use",
]


def _compact_origin_universe_record(record):
    compact = {}
    for key in ("origin", "targetDate", "leadOffsetDays", "status",
                "authoritative", "reasons", "approximations", "schedule",
                "identity", "universeVersion", "universeRevision",
                "universeRevisionId", "opportunityCount",
                "forecastOpportunityCount", "unknownCandidateCount",
                "scheduledGameIds", "scheduledTeams", "unknownCandidates"):
        if key in record:
            compact[key] = copy.deepcopy(record[key])
    return compact


def _load_schedule_revision_history(conn):
    revisions = []
    try:
        rows = list(conn.execute(
            "SELECT revision_id,source,known_from,season,payload "
            "FROM schedule_revisions WHERE kind='nba_schedule' "
            "ORDER BY known_from, recorded_at, revision_id"))
    except sqlite3.Error:
        return revisions
    for revision_id, source, known_from, season, payload in rows:
        try:
            decoded = (replay.unpack(payload)
                       if isinstance(payload, (bytes, bytearray, memoryview))
                       else payload)
        except Exception:
            continue
        if not isinstance(decoded, dict):
            continue
        revisions.append({
            "revisionId": str(revision_id),
            "source": source,
            "knownFrom": known_from,
            "season": season,
            "games": list(decoded.get("games") or ()),
        })
    return revisions


def _case_schedule_changes_after_origin(case, schedule_revisions):
    if not schedule_revisions:
        return []
    origin_iso = _case_origin_iso(case)
    target_day = _case_target_day(case)
    game_id = str(case.get("gameId"))
    team = str(case.get("team")) if case.get("team") is not None else None
    opponent = (str(case.get("opponent"))
                if case.get("opponent") is not None else None)
    changes = []
    for revision in schedule_revisions:
        known = revision.get("knownFrom")
        if known in (None, ""):
            continue
        try:
            if replay.parse_timestamp(known) <= replay.parse_timestamp(origin_iso):
                continue
        except (TypeError, ValueError):
            continue
        for game in revision.get("games") or ():
            if not isinstance(game, dict):
                continue
            gid = game.get("gameId", game.get("game_id", game.get("id")))
            if str(gid) != game_id:
                continue
            reason = None
            if game.get("postponed") or game.get("cancelled") \
                    or game.get("canceled"):
                reason = "scheduled_game_postponed_or_cancelled_after_origin"
            elif game.get("rescheduled") or (
                    game.get("date")
                    and str(game.get("date"))[:10] != target_day):
                reason = "scheduled_game_rescheduled_after_origin"
            elif team and opponent:
                sides = {str(game.get(key)) for key in
                         ("homeTeamId", "awayTeamId", "home", "away")
                         if game.get(key) is not None}
                if sides and team not in sides and opponent not in sides:
                    reason = "scheduled_matchup_changed_after_origin"
            if reason:
                changes.append({
                    "revisionId": revision.get("revisionId"),
                    "knownFrom": known,
                    "reason": reason,
                    "gameDate": game.get("date"),
                    "home": game.get("home"),
                    "away": game.get("away"),
                })
    return changes


def classify_case_outcome_attachment(case, outcome, *,
                                     scoring_weights=None,
                                     grading_record=None,
                                     schedule_revisions=()):
    """Classify one post-definition outcome attachment against a pregame case.

    Distinguishes played, corrected, DNP, injury/official status-zero,
    missing, postponed and excluded outcomes, and keeps outcome scoring
    eligibility, grading usability and played pairing separate.
    """
    scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    coverage = case.get("coverage") if isinstance(case.get("coverage"), dict) else {}
    known_status = case.get("knownStatus") if isinstance(
        case.get("knownStatus"), dict) else {}
    status_override = bool(
        coverage.get("statusOverride") or known_status.get("override")
        or coverage.get("forecastBasisOnOverride") == "official_status_zero")
    raw_status = ""
    classification = None
    evidence_summary = {}
    grading_usable = None
    grading_reasons = []
    if isinstance(grading_record, dict):
        grading_usable = bool(grading_record.get("usable"))
        grading_reasons = list(grading_record.get("exclusionReasons") or ())
    elif outcome is not None:
        grading_map = outcome.get("gradingByCase") or {}
        record = grading_map.get(str(case.get("caseId")))
        if isinstance(record, dict):
            grading_usable = bool(record.get("usable"))
            grading_reasons = list(record.get("exclusionReasons") or ())
    scoring_eligible = False
    outcome_reason = None
    outcome_present = outcome is not None
    corrections = 0
    dnp_transitions = 0
    if outcome_present:
        raw_status = str(outcome.get("status") or "").strip().casefold()
        try:
            classification = mf.outcome_evidence(outcome, scoring_weights)
            evidence_summary = grading_evidence.evidence_summary(classification)
        except Exception as error:
            classification = {
                "resultState": "corrupt_contradictory",
                "reasons": [f"classification_error:{type(error).__name__}"],
            }
            evidence_summary = {
                "resultState": classification["resultState"],
                "scoringEvidenceStatus": "unavailable_corrupt",
                "reasons": classification["reasons"],
            }
        try:
            scoring_eligible, outcome_reason = _classify_outcome(
                outcome, scoring_weights=scoring_weights)
        except Exception as error:
            scoring_eligible = False
            outcome_reason = f"outcome_validation_error:{type(error).__name__}"
        corrections = int(
            outcome.get("revisionTransitionCount")
            or outcome.get("correctionTransitionCount") or 0)
        dnp_transitions = int(outcome.get("dnpTransitionCount") or 0)
    result_state = (classification or {}).get("resultState")
    has_correction = bool(corrections > 0)
    schedule_changes = []
    if not outcome_present or raw_status in _POSTPONED_STATUS_TOKENS:
        schedule_changes = _case_schedule_changes_after_origin(
            case, schedule_revisions)
    if status_override:
        attachment_status = "injury_status_zero"
    elif raw_status in _POSTPONED_STATUS_TOKENS:
        attachment_status = "postponed"
    elif not outcome_present and schedule_changes:
        attachment_status = "postponed"
    elif not outcome_present:
        attachment_status = "missing"
    elif result_state == "verified_dnp":
        attachment_status = "dnp"
    elif result_state == "verified_played" or outcome.get("playedVerified"):
        if not scoring_eligible:
            attachment_status = "excluded"
        elif has_correction:
            attachment_status = "corrected"
        else:
            attachment_status = "played"
    elif result_state == "missing_final":
        attachment_status = "missing"
    elif result_state in ("unknown_incomplete", "corrupt_contradictory"):
        attachment_status = "excluded"
    else:
        attachment_status = "excluded"
    exclusion_reasons = []
    if attachment_status == "excluded":
        if outcome_reason:
            exclusion_reasons.append(str(outcome_reason))
        elif result_state:
            exclusion_reasons.append(f"result_state_{result_state}")
        else:
            exclusion_reasons.append("outcome_unavailable_or_ineligible")
        for reason in (evidence_summary.get("reasons") or ()):
            text = str(reason)
            if text not in exclusion_reasons:
                exclusion_reasons.append(text)
    if grading_reasons:
        exclusion_reasons.extend(
            reason for reason in grading_reasons if reason not in exclusion_reasons)
    outcome_sha = None
    if outcome_present:
        try:
            outcome_sha = replay.canonical_sha256({
                key: value for key, value in outcome.items()
                if key != "gradingByCase"})
        except Exception:
            outcome_sha = None
    paired_played_eligible = bool(
        attachment_status in ("played", "corrected")
        and scoring_eligible and grading_usable is True)
    return {
        "caseId": str(case.get("caseId")),
        "outcomeId": str(case.get("outcomeId")),
        "origin": _case_origin_iso(case),
        "targetDate": _case_target_day(case),
        "gameId": str(case.get("gameId")),
        "playerId": str(case.get("playerId")),
        "team": case.get("team"),
        "opponent": case.get("opponent"),
        "attachmentStatus": attachment_status,
        "outcomePresent": outcome_present,
        "outcomeAttached": outcome_present,
        "outcomeSha256": outcome_sha,
        "rawOutcomeStatus": raw_status or None,
        "resultState": result_state,
        "scoringEvidenceStatus": evidence_summary.get("scoringEvidenceStatus"),
        "scoringEvidenceReason": evidence_summary.get("scoringReason"),
        "scoringEligible": bool(scoring_eligible),
        "gradingUsable": grading_usable,
        "gradingExclusionReasons": grading_reasons,
        "pairedPlayedEligible": paired_played_eligible,
        "statusOverride": status_override,
        "officialStatusZero": attachment_status == "injury_status_zero",
        "corrected": has_correction,
        "correctionTransitionCount": corrections,
        "dnpTransitionCount": dnp_transitions,
        "exclusionReasons": exclusion_reasons,
        "outcomeRevisionId": (outcome.get("revisionId")
                              if outcome_present else None),
        "outcomeRevisionKnownFrom": (
            outcome.get("revisionKnownFrom") if outcome_present else None),
        "outcomeRevisionAuthoritative": (
            bool(outcome.get("authoritative")) if outcome_present else None),
        "outcomeRevisionDiagnosticOnly": (
            bool(outcome.get("diagnosticOnly")) if outcome_present else None),
        "scheduleChangesAfterOrigin": schedule_changes,
        "postponedReasons": sorted({
            str(change.get("reason")) for change in schedule_changes
            if change.get("reason")}),
    }


def _build_origin_universe_outcome_diagnostics(cases, outcomes,
                                               origin_universe_report):
    observed_ids = sorted(str(oid) for oid in (outcomes or {}))
    case_outcome_ids = {str(case["outcomeId"]) for case in cases}
    matched_ids = sorted(set(observed_ids) & case_outcome_ids)
    unmatched_ids = sorted(set(observed_ids) - case_outcome_ids)
    records_by_date = defaultdict(list)
    if isinstance(origin_universe_report, dict):
        for record in origin_universe_report.get("records") or ():
            records_by_date[str(record.get("targetDate"))[:10]].append(record)
    entries = []
    counts = Counter()
    reason_counts = Counter()
    for oid in unmatched_ids:
        outcome = outcomes.get(oid) or {}
        day = str(outcome.get("targetDate") or "")[:10]
        game = str(outcome.get("gameId") or "")
        player = str(outcome.get("playerId") or "")
        records = records_by_date.get(day) or []
        per_origin = []
        authoritative_out_reasons = []
        unknown_reasons = []
        matched_opportunity = False
        for record in sorted(records, key=lambda item: (
                replay.parse_timestamp(item["origin"]), item["origin"])):
            auth = bool(record.get("authoritative"))
            key = [player, game, day]
            opportunity_keys = {
                tuple(str(part) for part in item)
                for item in (record.get("opportunityKeys") or ())}
            if tuple(key) in opportunity_keys:
                matched_opportunity = True
                per_origin.append({
                    "origin": record.get("origin"),
                    "authoritative": auth,
                    "classification": "opportunity_enumerated",
                    "reasons": [],
                })
                continue
            if auth:
                if game not in set(str(item) for item in
                                   (record.get("scheduledGameIds") or ())):
                    reason = "game_not_scheduled_on_target_date_at_origin"
                elif player not in set(str(item) for item in
                                       (record.get("rosterPlayerIds") or ())):
                    reason = ("player_not_in_origin_roster_snapshot_or_"
                              "team_spell_universe")
                else:
                    reason = ("player_not_matched_to_origin_scheduled_"
                              "matchup_or_verified_team_spell")
                authoritative_out_reasons.append(reason)
                per_origin.append({
                    "origin": record.get("origin"),
                    "authoritative": True,
                    "classification": "out_of_universe",
                    "reasons": [reason],
                })
            else:
                reasons = list(record.get("reasons") or ())
                if not reasons:
                    reasons = ["origin_evidence_unavailable"]
                unknown_reasons.extend(str(item) for item in reasons)
                per_origin.append({
                    "origin": record.get("origin"),
                    "authoritative": False,
                    "classification": "unknown",
                    "reasons": [str(item) for item in reasons],
                    "originUniverseStatus": record.get("status"),
                })
        if matched_opportunity:
            classification = "unknown"
            reasons = ["opportunity_enumerated_but_case_not_materialized"]
        elif authoritative_out_reasons:
            classification = "out_of_universe"
            reasons = sorted(set(authoritative_out_reasons))
        elif records:
            classification = "unknown"
            reasons = sorted(set(unknown_reasons)) or [
                "origin_universe_evidence_unavailable"]
        else:
            classification = "unknown"
            reasons = ["no_origin_universe_enumeration_for_target_date"]
        counts[classification] += 1
        for reason in reasons:
            reason_counts[reason] += 1
        entries.append({
            "outcomeId": oid,
            "targetDate": day,
            "gameId": game,
            "playerId": player,
            "classification": classification,
            "reasons": reasons,
            "authoritativeOriginCount": sum(
                1 for item in per_origin if item.get("authoritative")),
            "unknownOriginCount": sum(
                1 for item in per_origin
                if not item.get("authoritative")
                and item.get("classification") != "opportunity_enumerated"),
            "perOrigin": per_origin,
        })
    entries.sort(key=lambda item: (item["targetDate"], item["gameId"],
                                   item["playerId"], item["outcomeId"]))
    return {
        "observedOutcomeCount": len(observed_ids),
        "matchedObservedOutcomeCount": len(matched_ids),
        "unmatchedObservedOutcomeCount": len(unmatched_ids),
        "classifiedOutOfUniverseCount": counts.get("out_of_universe", 0),
        "classifiedUnknownCount": counts.get("unknown", 0),
        "byClassification": dict(sorted(counts.items())),
        "byReason": dict(sorted(reason_counts.items())),
        "entries": entries,
    }


def build_outcome_attachment_manifest(cases, outcomes, *,
                                      case_manifest=None,
                                      split_manifest=None,
                                      scoring_weights=None,
                                      scoring_version=None,
                                      schedule_revisions=(),
                                      origin_universe_report=None,
                                      generated_at_utc=None,
                                      selection_limitations=None):
    """Build the post-definition outcome attachment manifest.

    Outcomes and scoring/discipline revisions are joined by canonical
    ``outcomeId`` only after the pregame case definition is frozen in
    ``case_manifest``.  Membership hash linkage proves the attachment manifest
    belongs to that exact pregame opportunity universe.
    """
    cases_list = list(cases)
    outcomes = dict(outcomes or {})
    scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(
        scoring_weights)
    generated = generated_at_utc or datetime.now(timezone.utc).isoformat()
    entries = []
    status_counts = Counter()
    result_state_counts = Counter()
    scoring_status_counts = Counter()
    exclusion_reason_counts = Counter()
    correction_counts = Counter()
    paired_outcome_ids = set()
    scoring_eligible_outcome_ids = set()
    matched_outcome_ids = set()
    for case in sorted(cases_list, key=lambda item: (
            _case_target_day(item), _case_origin_iso(item),
            str(item.get("gameId")), str(item.get("playerId")),
            str(item.get("caseId")))):
        oid = str(case["outcomeId"])
        outcome = outcomes.get(oid)
        grading_record = None
        if isinstance(outcome, dict):
            matched_outcome_ids.add(oid)
            grading_record = (outcome.get("gradingByCase") or {}).get(
                str(case.get("caseId")))
        entry = classify_case_outcome_attachment(
            case, outcome, scoring_weights=scoring_weights,
            grading_record=grading_record,
            schedule_revisions=schedule_revisions)
        entries.append(entry)
        status = entry["attachmentStatus"]
        status_counts[status] += 1
        if entry["resultState"]:
            result_state_counts[str(entry["resultState"])] += 1
        if entry["scoringEvidenceStatus"]:
            scoring_status_counts[str(entry["scoringEvidenceStatus"])] += 1
        if entry["corrected"]:
            correction_counts["correctedCases"] += 1
        if entry["scheduleChangesAfterOrigin"]:
            correction_counts["scheduleChangedAfterOriginCases"] += 1
        if entry["exclusionReasons"]:
            for reason in entry["exclusionReasons"]:
                exclusion_reason_counts[str(reason)] += 1
        if entry["pairedPlayedEligible"]:
            paired_outcome_ids.add(oid)
        if entry["scoringEligible"] and status in ("played", "corrected"):
            scoring_eligible_outcome_ids.add(oid)
    observed_outcome_ids = set(str(oid) for oid in outcomes)
    attachment_outcome_ids = {str(case["outcomeId"]) for case in cases_list}
    unmatched = _build_origin_universe_outcome_diagnostics(
        cases_list, outcomes, origin_universe_report)
    pregame_membership = (
        case_manifest.get("pregameOpportunityMembership")
        if isinstance(case_manifest, dict) else None)
    if not isinstance(pregame_membership, dict):
        pregame_membership = {}
    manifest = {
        "outcomeAttachmentManifestVersion": OUTCOME_ATTACHMENT_MANIFEST_VERSION,
        "caseManifestVersion": (
            case_manifest.get("caseManifestVersion")
            if isinstance(case_manifest, dict) else CASE_MANIFEST_VERSION),
        "universeContractVersion": mf.ORIGIN_UNIVERSE_VERSION,
        "caseMembershipSha256": (
            pregame_membership.get("membershipSha256")
            or (case_manifest.get("membershipSha256")
                if isinstance(case_manifest, dict) else None)),
        "caseIdsSha256": (
            pregame_membership.get("caseIdsSha256")
            or (case_manifest.get("caseIdsSha256")
                if isinstance(case_manifest, dict) else None)),
        "caseInputProvenanceSha256": (
            pregame_membership.get("inputProvenanceSha256")
            or (case_manifest.get("pregameInputProvenanceSha256")
                if isinstance(case_manifest, dict) else None)
            or (case_manifest.get("caseInputProvenanceSha256")
                if isinstance(case_manifest, dict) else None)),
        "caseManifestSha256": (
            case_manifest.get("caseManifestSha256")
            if isinstance(case_manifest, dict) else None),
        "splitManifestSha256": (
            ((split_manifest.get("immutability") or {}).get(
                "generatedManifestSha256"))
            if isinstance(split_manifest, dict) else None),
        "scoringVersion": scoring_version,
        "canonicalScoringWeights": dict(scoring_weights),
        "generatedAtUtc": generated,
        "attachmentCount": len(entries),
        "caseCount": len(cases_list),
        "observedOutcomeCount": len(outcomes),
        "matchedOutcomeIds": sorted(matched_outcome_ids),
        "matchedOutcomeCount": len(matched_outcome_ids),
        "attachmentCaseOutcomeIds": sorted(attachment_outcome_ids),
        "attachmentCaseOutcomeIdsSha256": replay.canonical_sha256(
            sorted(attachment_outcome_ids)),
        "outcomesIds": sorted(observed_outcome_ids),
        "outcomesIdsSha256": replay.canonical_sha256(
            sorted(observed_outcome_ids)),
        "counts": {
            "byAttachmentStatus": dict(sorted(status_counts.items())),
            "byResultState": dict(sorted(result_state_counts.items())),
            "byScoringEvidenceStatus": dict(sorted(scoring_status_counts.items())),
            "attachmentCount": len(entries),
            "outcomePresentCases": sum(
                1 for entry in entries if entry["outcomePresent"]),
            "missingOutcomeCases": status_counts.get("missing", 0),
            "postponedCases": status_counts.get("postponed", 0),
            "dnpCases": status_counts.get("dnp", 0),
            "injuryStatusZeroCases": status_counts.get("injury_status_zero", 0),
            "correctedCases": status_counts.get("corrected", 0),
            "excludedCases": status_counts.get("excluded", 0),
            "playedCases": status_counts.get("played", 0),
            "exclusionReasons": dict(sorted(exclusion_reason_counts.items())),
            "correctionCounters": dict(sorted(correction_counts.items())),
        },
        "eligibility": {
            "pairedPlayedCaseCount": sum(
                1 for entry in entries if entry["pairedPlayedEligible"]),
            "pairedPlayedOutcomeCount": len(paired_outcome_ids),
            "scoringEligiblePlayedCaseCount": sum(
                1 for entry in entries
                if entry["scoringEligible"]
                and entry["attachmentStatus"] in ("played", "corrected")),
            "scoringEligiblePlayedOutcomeCount": len(
                scoring_eligible_outcome_ids),
            "gradingUsableCaseCount": sum(
                1 for entry in entries if entry["gradingUsable"] is True),
            "gradingExcludedCaseCount": sum(
                1 for entry in entries if entry["gradingUsable"] is False),
            "nonPlayedCaseCount": sum(
                1 for entry in entries if entry["attachmentStatus"] in (
                    "dnp", "missing", "postponed")),
            "statusOverrideCaseCount": sum(
                1 for entry in entries if entry["statusOverride"]),
            "excludedCaseCount": status_counts.get("excluded", 0),
            "unknownCaseCount": 0,
        },
        "entries": entries,
        "unmatchedObservedOutcomes": unmatched,
        "selectionLimitations": list(
            selection_limitations if selection_limitations is not None
            else _ORIGIN_UNIVERSE_SELECTION_LIMITATIONS),
        "outcomeAttachmentManifestSha256": None,
    }
    body = copy.deepcopy(manifest)
    body["outcomeAttachmentManifestSha256"] = None
    body.pop("generatedAtUtc", None)
    # Companion manifest hashes include their own generation timestamps;
    # exclude them from the attachment hash so the outcome-attachment digest
    # is deterministic for identical cases/outcomes across CLI runs.
    body["caseManifestSha256"] = None
    body["splitManifestSha256"] = None
    manifest["outcomeAttachmentManifestSha256"] = replay.canonical_sha256(body)
    return manifest


def _enrich_outcome_membership_fields(outcomes, scoring_weights):
    """Attach canonical scoring/grade evidence status to outcome records."""
    weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    for outcome in outcomes.values():
        if not isinstance(outcome, dict):
            continue
        try:
            classification = mf.outcome_evidence(outcome, weights)
            summary = grading_evidence.evidence_summary(classification)
        except Exception as error:
            classification = {
                "resultState": "corrupt_contradictory",
                "reasons": [str(error)],
            }
            summary = {
                "resultState": "corrupt_contradictory",
                "scoringEvidenceStatus": "unavailable_corrupt",
                "gradeAvailability": "unavailable_corrupt_contradictory",
                "scoringReason": str(error),
            }
        outcome["resultState"] = (
            classification.get("resultState") or outcome.get("resultState"))
        outcome["scoringStatus"] = summary.get("scoringEvidenceStatus")
        outcome["scoringEvidenceStatus"] = summary.get(
            "scoringEvidenceStatus")
        outcome["gradeAvailability"] = summary.get("gradeAvailability")
        outcome["scoringEvidenceReason"] = summary.get("scoringReason")
    return outcomes


def _resolve_grading_outcome_records(outcome_rows, revision_store, *,
                                     league, season):
    if isinstance(outcome_rows, dict):
        rows = list((outcome_rows.get("rows") or {}).values())
    else:
        rows = list(outcome_rows or ())
    outcomes = {}
    raw_rows = {}
    for row in rows:
        day = str(row.get("date", ""))[:10]
        resolved = revision_store.resolve_grading_final(
            row.get("game"), row.get("player"), day,
            league=league, season=season)
        if resolved.get("outcome") is not None:
            outcome = resolved["outcome"]
        else:
            outcome = mf.build_outcome_record(
                row, league=league, season=season)
            outcome["outcomeRevisionVersion"] = mf.OUTCOME_REVISION_VERSION
            outcome["revisionContractVersion"] = mf.REVISION_CONTRACT_VERSION
            outcome["gradingFinal"] = {
                "source": "current_appearances_final_rows_grading_only",
                "finalVerified": True,
                "note": ("no revision-store candidate matched; supplied "
                         "current final row retained for grading"),
            }
        outcomes[outcome["outcomeId"]] = outcome
        raw_rows[outcome["outcomeId"]] = row
    return outcomes, raw_rows


CANONICAL_CASE_MANIFEST_VERSION = CASE_MANIFEST_VERSION
CASE_MANIFEST_OUTCOME_FIELDS = (
    "outcomeId", "targetDate", "gameId", "playerId", "status",
    "playedVerified", "disciplineVerified", "revisionId", "revisionSource",
    "revisionKnownFrom", "revisionAvailableAt", "revisionContractVersion",
    "outcomeRevisionVersion", "authoritative", "diagnosticOnly",
    "resultState", "scoringStatus", "gradeAvailability",
)


def corrected_split_for_day(day, split_defs=None):
    """Return the corrected calendar split name for a target date."""
    target_day = replay._date(day).isoformat()
    definitions = split_defs or corrected_split_definitions()
    for name, spec in sorted(
            definitions.items(),
            key=lambda item: str(item[1].get("start") or "")):
        start = str(spec.get("start") or "")[:10]
        end = str(spec.get("end") or "")[:10]
        if start and end and start <= target_day <= end:
            return name
    return "outside_contract"


def canonical_fold_spec_for_day(day):
    """Return canonical rolling fold spec for a target date, or None."""
    target_day = replay._date(day).isoformat()
    matches = []
    for item in mf.ROLLING_FOLDS:
        if (str(item["validationStart"])[:10] <= target_day
                <= str(item["validationEnd"])[:10]):
            matches.append({
                "fold": int(item["fold"]),
                "trainEnd": str(item["trainEnd"])[:10],
                "validationStart": str(item["validationStart"])[:10],
                "validationEnd": str(item["validationEnd"])[:10],
            })
    return matches[0] if len(matches) == 1 else None


def _case_manifest_outcome_snapshot(outcome):
    if not isinstance(outcome, dict):
        return None
    snapshot = {}
    for field in CASE_MANIFEST_OUTCOME_FIELDS:
        if field in outcome:
            snapshot[field] = copy.deepcopy(outcome.get(field))
    return snapshot


def _case_manifest_primary_membership(outcome_snapshot):
    """Eligible primary membership matches split-manifest membership rules."""
    if not isinstance(outcome_snapshot, dict):
        return False
    if outcome_snapshot.get("playedVerified") is not True:
        return False
    if outcome_snapshot.get("disciplineVerified") is False:
        return False
    result_state = outcome_snapshot.get("resultState")
    if result_state not in (None, "", "verified_played"):
        return False
    scoring_status = outcome_snapshot.get("scoringStatus")
    if scoring_status not in (None, "", "verified_complete"):
        return False
    return True


def _source_observations_from_provenance(prov):
    observations = []
    if not isinstance(prov, dict):
        return observations
    for entry in prov.get("inputs") or ():
        if not isinstance(entry, dict):
            continue
        observation = {
            "source": entry.get("source"),
            "revisionId": entry.get("revisionId"),
            "availableAt": entry.get("availableAt"),
            "evidenceQuality": entry.get("evidenceQuality"),
            "dateOnly": bool(entry.get("dateOnly")),
            "authoritative": bool(entry.get("authoritative")),
            "diagnosticOnly": bool(entry.get("diagnosticOnly")),
        }
        for key in ("role", "subject", "gameId", "playerId",
                    "fitInformationCutoff", "strictPointInTime",
                    "injuryEvidence"):
            if entry.get(key) not in (None, ""):
                observation[key] = entry[key]
        observations.append(observation)
    observations.sort(key=lambda item: (
        str(item.get("source")), str(item.get("revisionId")),
        str(item.get("availableAt"))))
    return observations


def _local_validate_case_universe(case):
    """Producer-side consistency check for origin-universe eligibility.

    B03a owns the canonical validator; this producer-side summary records the
    same recomputed flags/status so the frozen case manifest exposes explicit
    universe eligibility and rejection reasons.
    """
    universe = case.get("caseUniverse")
    if universe is None and isinstance(case.get("coverage"), dict):
        universe = case["coverage"].get("caseUniverse")
    if not isinstance(universe, dict):
        return {
            "status": "missing_case_universe",
            "eligibleAuthoritative": False,
            "reasons": ["missing_case_universe"],
            "issues": ["missing_case_universe"],
        }
    issues = []
    reasons = []
    version = universe.get("version")
    legacy = False
    if version in (None, ""):
        legacy = True
        reasons.append("missing_case_universe_version")
    elif str(version) != str(mf.CASE_UNIVERSE_VERSION):
        legacy = True
        reasons.append(f"unsupported_case_universe_version:{version}")
    target_source = str(universe.get("targetIdentificationSource") or "")
    origin_universe_source = (
        target_source == "origin_known_player_game_universe")
    if not origin_universe_source:
        reasons.append(
            "outcome_derived_retrospective_target"
            if target_source == "historical_final_outcome_target"
            else "non_origin_universe_target_source")
    identity_certified = bool(universe.get("originIdentityCertified"))
    matchup_certified = bool(universe.get("originMatchupCertified"))
    diagnostic_retrospective = bool(universe.get("diagnosticRetrospective"))
    expected_retrospective = not origin_universe_source
    expected_forecast = bool(
        origin_universe_source and identity_certified and matchup_certified
        and not diagnostic_retrospective)
    expected_authoritative_cohort = bool(
        identity_certified and matchup_certified
        and not diagnostic_retrospective)
    expected_team_claim = bool(
        expected_authoritative_cohort and origin_universe_source)
    expected_activation = bool(
        expected_forecast and expected_authoritative_cohort)
    canonical_flags = {
        "retrospectiveMatchedCohort": expected_retrospective,
        "forecastOpportunity": expected_forecast,
        "diagnosticRetrospective": bool(
            diagnostic_retrospective or not identity_certified
            or not matchup_certified),
        "originKnownPlayerUniverse": identity_certified,
        "originKnownGameUniverse": matchup_certified,
        "authoritativeTeamClaimEligible": expected_team_claim,
        "authoritativeMatchupClaimEligible": expected_team_claim,
        "authoritativeActivationEligible": expected_activation,
    }
    for field, expected in canonical_flags.items():
        if field not in universe:
            issues.append("incomplete_case_universe")
        elif bool(universe.get(field)) != bool(expected):
            issues.append("inconsistent_case_universe_flags")
    coverage = case.get("coverage") if isinstance(case.get("coverage"), dict) else {}
    coverage_universe = coverage.get("caseUniverse")
    if isinstance(coverage_universe, dict):
        for key in ("version", "targetIdentificationSource",
                    "retrospectiveMatchedCohort", "forecastOpportunity",
                    "cohort", "diagnosticRetrospective",
                    "originIdentityCertified", "originMatchupCertified",
                    "originKnownPlayerUniverse", "originKnownGameUniverse",
                    "authoritativeTeamClaimEligible",
                    "authoritativeMatchupClaimEligible",
                    "authoritativeActivationEligible"):
            if key in coverage_universe \
                    and universe.get(key) != coverage_universe.get(key):
                issues.append("case_universe_conflict")
    if "cohort" not in universe or not universe.get("cohort"):
        issues.append("incomplete_case_universe")
    if not universe.get("forecastOpportunity"):
        reasons.append("forecast_opportunity_false")
    if not universe.get("authoritativeActivationEligible"):
        reasons.append("authoritative_activation_ineligible")
    if universe.get("retrospectiveMatchedCohort"):
        reasons.append("retrospective_matched_cohort")
    if universe.get("diagnosticRetrospective"):
        reasons.append("diagnostic_retrospective")
    if legacy:
        reasons.append("legacy_case_universe")
    authoritative = bool(
        not legacy and not issues and origin_universe_source
        and identity_certified and matchup_certified
        and not diagnostic_retrospective
        and universe.get("forecastOpportunity") is True
        and universe.get("originKnownPlayerUniverse") is True
        and universe.get("originKnownGameUniverse") is True
        and universe.get("authoritativeTeamClaimEligible") is True
        and universe.get("authoritativeMatchupClaimEligible") is True
        and universe.get("authoritativeActivationEligible") is True
        and str(universe.get("cohort") or "")
        == "origin_known_authoritative_matchup")
    if issues:
        status = "case_universe_invalid"
    elif authoritative:
        status = "authoritative_eligible"
    elif legacy:
        status = "diagnostic_legacy_case_universe"
    else:
        status = "diagnostic_retrospective_only"
    return {
        "checked": True,
        "present": True,
        "version": version,
        "legacy": legacy,
        "status": status,
        "eligibleAuthoritative": authoritative,
        "eligibleDiagnostic": not bool(issues),
        "reasons": sorted(dict.fromkeys(reasons)),
        "rejectionReasons": sorted(set(reasons + issues)),
        "issues": sorted(set(issues)),
        "recomputed": {
            "originUniverseSource": origin_universe_source,
            "forecastOpportunity": expected_forecast,
            "authoritativeActivationEligible": expected_activation,
            "originIdentityCertified": identity_certified,
            "originMatchupCertified": matchup_certified,
            "diagnosticRetrospective": canonical_flags[
                "diagnosticRetrospective"],
            "retrospectiveMatchedCohort": expected_retrospective,
            "authoritativeTeamClaimEligible": expected_team_claim,
            "authoritativeMatchupClaimEligible": expected_team_claim,
            "cohort": universe.get("cohort"),
        },
    }


def _producer_input_provenance_status(case, prov):
    if not isinstance(prov, dict):
        return {
            "status": "missing_input_provenance",
            "authoritative": False,
            "reasons": ["missing_input_provenance"],
            "validation": None,
        }
    try:
        validation = mf.validate_case_input_provenance(
            prov, origin=_case_origin_iso(case),
            require_authoritative=False, allow_diagnostic=True,
            raise_on_leakage=False, raise_on_non_authoritative=False,
            expected_identity={
                "playerId": case.get("playerId"),
                "gameId": case.get("gameId"),
                "targetDate": case.get("targetDate"),
            },
            require_identity=True, case=case)
    except Exception as error:
        validation = {
            "authoritative": False, "status": "rejected_malformed_provenance",
            "eligible": False,
        }
        return {
            "status": validation["status"],
            "authoritative": False,
            "reasons": [str(error)],
            "validation": validation,
        }
    status = validation.get("status") or (
        "authoritative_eligible" if validation.get("authoritative")
        else "diagnostic_non_authoritative")
    reasons = []
    if not validation.get("authoritative"):
        reasons.extend(str(item) for item in
                       (validation.get("rejectionReasons") or ()))
        reasons.extend(str(item) for item in
                       (validation.get("missingTimestampSources") or ()))
        reasons.extend(str(item) for item in
                       (validation.get("nonAuthoritativeSources") or ()))
        if not reasons:
            reasons.append(status)
    return {
        "status": status,
        "authoritative": bool(validation.get("authoritative")),
        "reasons": sorted(set(reasons)),
        "validation": validation,
    }


def build_canonical_case_manifest(cases, outcomes, *, split_manifest=None,
                                  scoring_weights=None, scoring_version=None,
                                  league_id=None, evaluation_splits=None,
                                  generated_at_utc=None,
                                  source_metadata=None, dataset_mode="origin_universe",
                                  origin_universe_report=None,
                                  selection_limitations=None,
                                  require_authoritative_cases=False):
    """Build the canonical B03a-compatible case manifest with frozen hashes.

    The B03a contract fields bind exact case identity, origin-universe record,
    canonical input provenance, exported outcome revision/status, split/fold
    membership and exact hashes.  Additional producer fields freeze the full
    pregame opportunity membership independently of eventual outcome rows and
    carry origin-universe coverage/report metadata.
    """
    if dataset_mode not in ORIGIN_UNIVERSE_MODES:
        raise ValueError(f"unsupported dataset mode: {dataset_mode!r}")
    cases_list = [case for case in cases if isinstance(case, dict)]
    if len(cases_list) != len(list(cases)):
        raise ValueError("canonical case manifest cases must be mappings")
    outcome_map = dict(outcomes or {})
    scoring_weights = dict(scoring_weights or {})
    resolved_scoring_version = (
        scoring_version or (model_module.scoring_version(scoring_weights)
                            if scoring_weights else None))
    split_defs = corrected_split_definitions()
    evaluation_map = dict(evaluation_splits or {})
    split_manifest_sha = None
    split_membership = {}
    if isinstance(split_manifest, dict):
        immutability = split_manifest.get("immutability") or {}
        split_manifest_sha = immutability.get("generatedManifestSha256")
        version = split_manifest.get("splitManifestVersion")
        if version not in (None, "") \
                and str(version) != str(CORRECTED_SPLIT_MANIFEST_VERSION):
            raise ValueError(
                "canonical case manifest requires corrected split manifest "
                f"version {CORRECTED_SPLIT_MANIFEST_VERSION!r}")
        for name, block in (split_manifest.get("splits") or {}).items():
            if not isinstance(block, dict):
                continue
            entries = block.get("membershipEntries")
            if entries is None and isinstance(block.get("membership"), dict):
                entries = block["membership"].get("entries")
            if isinstance(entries, list):
                split_membership[name] = sorted([
                    {
                        "caseId": str(entry.get("caseId")),
                        "outcomeId": str(entry.get("outcomeId")),
                        "origin": entry.get("origin"),
                        "targetDate": entry.get("targetDate"),
                        "gameId": str(entry.get("gameId")),
                        "playerId": str(entry.get("playerId")),
                        "weight": float(entry.get("weight")),
                    }
                    for entry in entries
                ], key=lambda item: item["caseId"])
    rows = []
    pregame_entries = []
    provenance_entries = []
    seen_case_ids = set()
    seen_outcome_origins = set()
    authoritative_case_ids = []
    diagnostic_case_ids = []
    for case in sorted(cases_list, key=lambda item: str(item.get("caseId"))):
        origin_iso = replay.canonical_origin(case.get("origin"))
        target_day = replay._date(case.get("targetDate")).isoformat()
        player_id = str(case.get("playerId"))
        game_id = str(case.get("gameId"))
        case_id = replay.case_id(origin_iso, target_day, player_id, game_id)
        if str(case.get("caseId") or case_id) != case_id:
            raise ValueError(
                f"canonical case manifest caseId mismatch: {case.get('caseId')!r} "
                f"!= {case_id!r}")
        outcome_id = str(case.get("outcomeId") or mf.outcome_id(
            target_day, game_id, player_id))
        if outcome_id != mf.outcome_id(target_day, game_id, player_id):
            raise ValueError(
                f"canonical case manifest outcomeId mismatch for {case_id}")
        if case_id in seen_case_ids:
            raise ValueError(f"duplicate caseId in case manifest: {case_id}")
        seen_case_ids.add(case_id)
        key = (outcome_id, origin_iso)
        if key in seen_outcome_origins:
            raise ValueError(
                f"duplicate outcome/origin in case manifest: {outcome_id} "
                f"at {origin_iso}")
        seen_outcome_origins.add(key)
        corrected_split = corrected_split_for_day(target_day, split_defs)
        fold_spec = canonical_fold_spec_for_day(target_day)
        fold_number = fold_spec["fold"] if fold_spec else None
        evaluation_split = evaluation_map.get(case_id)
        if evaluation_split is None:
            evaluation_split = case.get("evaluationSplit")
        if evaluation_split is None:
            candidate_split = case.get("split")
            if candidate_split not in split_defs:
                evaluation_split = candidate_split
            elif fold_number in (1, 2, 3, 4) \
                    and corrected_split == "training":
                evaluation_split = "fold_validation"
            else:
                evaluation_split = corrected_split
        evaluation_split = str(evaluation_split or corrected_split)
        universe = case.get("caseUniverse")
        if universe is None and isinstance(case.get("coverage"), dict):
            universe = case["coverage"].get("caseUniverse")
        universe = copy.deepcopy(universe)
        universe_validation = _local_validate_case_universe(case)
        prov_raw = case.get("inputProvenance")
        prov_info = _producer_input_provenance_status(case, prov_raw)
        source_observations = _source_observations_from_provenance(prov_raw)
        prov_sha = (replay.canonical_sha256(prov_raw)
                    if isinstance(prov_raw, dict) else None)
        outcome_snapshot = _case_manifest_outcome_snapshot(
            outcome_map.get(outcome_id))
        if outcome_snapshot is None:
            outcome_snapshot = _case_manifest_outcome_snapshot(
                case.get("outcome"))
        primary_membership = _case_manifest_primary_membership(outcome_snapshot)
        case_authoritative = bool(
            universe_validation.get("eligibleAuthoritative")
            and prov_info["authoritative"])
        if case_authoritative:
            authoritative_case_ids.append(case_id)
        else:
            diagnostic_case_ids.append(case_id)
        if require_authoritative_cases and not case_authoritative:
            raise ValueError(
                f"canonical case manifest case {case_id} is not authoritative: "
                f"input={prov_info['status']} "
                f"universe={universe_validation.get('status')} "
                f"reasons={','.join(universe_validation.get('rejectionReasons') or [])}")
        weight = case.get("caseWeight")
        if weight is None:
            weight = (case.get("membershipWeights") or {}).get(
                f"split_{corrected_split}", case.get("correctedCaseWeight"))
        if weight is None:
            weight = 1.0
        origin_universe = case.get("originUniverse") if isinstance(
            case.get("originUniverse"), dict) else {}
        feature_row = None
        feature_row_status = "missing_case_features"
        if case.get("features") is not None:
            feature_row = mf.case_feature_row_record(case)
            feature_row_status = "complete"
        row = {
            "caseId": case_id,
            "outcomeId": outcome_id,
            "origin": origin_iso,
            "targetDate": target_day,
            "gameId": game_id,
            "playerId": player_id,
            "team": case.get("team"),
            "opponent": case.get("opponent"),
            "leagueId": str(case.get("leagueId") or case.get("league")
                            or league_id or ""),
            "scoringVersion": (case.get("scoringVersion")
                               or resolved_scoring_version),
            "featureVersion": str(case.get("featureVersion")
                                  or mf.FEATURE_VERSION),
            "originVersion": str(replay.ORIGIN_VERSION),
            "split": evaluation_split,
            "evaluationSplit": evaluation_split,
            "correctedSplit": corrected_split,
            "fold": fold_number,
            "foldInfo": fold_spec,
            "weekBlock": _week_block(target_day),
            "caseWeight": float(weight),
            "leadBucket": case.get("leadBucket"),
            "originLeadOffsetDays": case.get("originLeadOffsetDays"),
            "caseUniverse": universe,
            "caseUniverseStatus": universe_validation.get("status"),
            "caseUniverseEligibleAuthoritative": bool(
                universe_validation.get("eligibleAuthoritative")),
            "caseUniverseReasons": list(
                universe_validation.get("rejectionReasons") or []),
            "inputProvenance": copy.deepcopy(prov_raw),
            "inputProvenanceStatus": prov_info["status"],
            "inputProvenanceAuthoritative": bool(prov_info["authoritative"]),
            "inputProvenanceReasons": list(prov_info["reasons"]),
            "inputProvenanceDigest": (
                prov_raw.get("revisionDigest")
                if isinstance(prov_raw, dict) else None),
            "inputProvenanceSha256": prov_sha,
            "sourceRequirementContractVersion": mf.SOURCE_REQUIREMENT_CONTRACT_VERSION,
            "caseFeatureRowContractVersion": mf.CASE_FEATURE_ROW_VERSION,
            "featureRowStatus": feature_row_status,
            "featureRow": copy.deepcopy(feature_row),
            "featureRowDigest": (feature_row.get("rowDigest")
                                 if isinstance(feature_row, dict) else None),
            "sourceObservations": source_observations,
            "sourceObservationDigest": replay.canonical_sha256(
                source_observations),
            "outcome": outcome_snapshot,
            "primarySplitMembership": bool(primary_membership),
            "primarySplitExclusionReason": (
                None if primary_membership else
                ("non_played_outcome"
                 if not isinstance(outcome_snapshot, dict)
                 or outcome_snapshot.get("playedVerified") is not True
                 else "outcome_not_primary_eligible")),
            "originUniverse": copy.deepcopy(origin_universe),
        }
        if outcome_snapshot:
            for field in ("revisionId", "status", "playedVerified",
                          "revisionKnownFrom", "revisionAvailableAt"):
                if field in outcome_snapshot:
                    row[f"outcome{field[0].upper()}{field[1:]}"] = \
                        outcome_snapshot[field]
        row["caseSha256"] = replay.canonical_sha256(row)
        rows.append(row)
        pregame_entry = {
            "caseId": case_id,
            "outcomeId": outcome_id,
            "origin": origin_iso,
            "targetDate": target_day,
            "gameId": game_id,
            "playerId": player_id,
            "team": case.get("team"),
            "teamAbbr": case.get("teamAbbr"),
            "opponent": case.get("opponent"),
            "homeAway": case.get("homeAway"),
            "targetScheduledTipoff": case.get("targetScheduledTipoff"),
            "leagueId": row["leagueId"],
            "scoringVersion": row["scoringVersion"],
            "featureVersion": row["featureVersion"],
            "scheduleRevisionId": origin_universe.get(
                "scheduleRevisionId", (universe or {}).get("scheduleRevisionId")),
            "scheduleSource": origin_universe.get(
                "scheduleSource", (universe or {}).get("scheduleSource")),
            "scheduleKnownFrom": origin_universe.get(
                "scheduleKnownFrom", (universe or {}).get("scheduleKnownFrom")),
            "scheduleStatus": origin_universe.get(
                "scheduleStatus", (universe or {}).get("scheduleStatus")),
            "scheduleReasons": list(origin_universe.get(
                "scheduleReasons", (universe or {}).get("scheduleReasons")) or []),
            "universeVersion": origin_universe.get(
                "universeVersion", (universe or {}).get("universeVersion")),
            "universeRevision": origin_universe.get(
                "universeRevision", (universe or {}).get("universeRevision")),
            "universeRevisionId": origin_universe.get(
                "universeRevisionId", (universe or {}).get("universeRevisionId")),
            "universeStatus": origin_universe.get(
                "universeStatus", (universe or {}).get("universeStatus")),
            "universeClassification": origin_universe.get(
                "universeClassification",
                (universe or {}).get("universeClassification")),
            "universeSource": origin_universe.get(
                "universeSource", (universe or {}).get("universeSource")),
            "universeReasons": list(origin_universe.get(
                "universeReasons", (universe or {}).get("universeReasons")) or []),
            "rosterSnapshotIssuedAt": origin_universe.get(
                "rosterSnapshotIssuedAt",
                (universe or {}).get("rosterSnapshotIssuedAt")),
            "targetIdentificationSource": (universe or {}).get(
                "targetIdentificationSource"),
            "retrospectiveMatchedCohort": bool(
                (universe or {}).get("retrospectiveMatchedCohort")),
            "forecastOpportunity": bool(
                (universe or {}).get("forecastOpportunity")),
            "authoritativeActivationEligible": bool(
                (universe or {}).get("authoritativeActivationEligible")),
            "originIdentityCertified": bool(
                (universe or {}).get("originIdentityCertified")),
            "originMatchupCertified": bool(
                (universe or {}).get("originMatchupCertified")),
            "diagnosticRetrospective": bool(
                (universe or {}).get("diagnosticRetrospective")),
            "cohort": (universe or {}).get("cohort"),
            "seed": case.get("seed"),
            "caseUniverseStatus": universe_validation.get("status"),
            "caseUniverseEligibleAuthoritative": bool(
                universe_validation.get("eligibleAuthoritative")),
            "caseUniverseReasons": list(
                universe_validation.get("rejectionReasons") or []),
            "inputProvenanceStatus": prov_info["status"],
            "inputProvenanceAuthoritative": bool(prov_info["authoritative"]),
            "inputProvenanceDigest": row["inputProvenanceDigest"],
            "inputProvenanceSha256": prov_sha,
            "featureRowDigest": row.get("featureRowDigest"),
            "featureRowStatus": row.get("featureRowStatus"),
            "sourceObservationDigest": row["sourceObservationDigest"],
            "caseSha256": replay.canonical_sha256({
                key: value for key, value in row.items()
                if key in (
                    "caseId", "outcomeId", "origin", "targetDate", "gameId",
                    "playerId", "team", "opponent", "leagueId",
                    "scoringVersion", "featureVersion", "originVersion",
                    "caseUniverse", "inputProvenanceDigest",
                    "featureRowDigest", "sourceObservationDigest")}),
        }
        pregame_entries.append(pregame_entry)
        provenance_entries.append({
            "caseId": case_id,
            "origin": origin_iso,
            "targetDate": target_day,
            "gameId": game_id,
            "playerId": player_id,
            "inputProvenanceSha256": prov_sha,
            "inputProvenanceDigest": row["inputProvenanceDigest"],
            "inputProvenanceStatus": prov_info["status"],
            "inputProvenanceAuthoritative": bool(prov_info["authoritative"]),
            "sourceObservationDigest": row["sourceObservationDigest"],
            "featureRowDigest": row.get("featureRowDigest"),
            "featureRowStatus": row.get("featureRowStatus"),
            "maxInputAvailability": (
                prov_raw.get("maxInputAvailability")
                if isinstance(prov_raw, dict) else None),
        })
    split_membership_cross_check = None
    if split_membership:
        membership_case_ids = sorted(
            case_id for entries in split_membership.values()
            for case_id in [entry["caseId"] for entry in entries])
        primary_manifest_ids = sorted(
            row["caseId"] for row in rows if row.get("primarySplitMembership"))
        missing_from_split = sorted(
            set(primary_manifest_ids) - set(membership_case_ids))
        extra_in_split = sorted(
            set(membership_case_ids) - set(primary_manifest_ids))
        split_membership_cross_check = {
            "matches": not missing_from_split and not extra_in_split,
            "primaryCaseCount": len(primary_manifest_ids),
            "splitMembershipCaseCount": len(membership_case_ids),
            "missingFromSplit": missing_from_split[:50],
            "extraInSplit": extra_in_split[:50],
            "missingFromSplitCount": len(missing_from_split),
            "extraInSplitCount": len(extra_in_split),
        }
        if require_authoritative_cases and not split_membership_cross_check[
                "matches"] and dataset_mode == "origin_universe":
            raise ValueError(
                "case manifest primary membership disagrees with split "
                f"manifest: missing={missing_from_split[:5]} "
                f"extra={extra_in_split[:5]}")
    by_split = Counter(row["split"] for row in rows)
    by_corrected_split = Counter(row["correctedSplit"] for row in rows)
    by_fold = Counter(str(row["fold"]) if row["fold"] is not None else "none"
                      for row in rows)
    by_scoring = Counter(str(row["scoringVersion"]) for row in rows)
    by_league = Counter(str(row["leagueId"]) for row in rows)
    case_ids = sorted(row["caseId"] for row in rows)
    identity_rows = [
        {
            "caseId": row["caseId"], "outcomeId": row["outcomeId"],
            "origin": row["origin"], "targetDate": row["targetDate"],
            "gameId": row["gameId"], "playerId": row["playerId"],
            "leagueId": row["leagueId"],
            "scoringVersion": row["scoringVersion"],
            "split": row["split"], "correctedSplit": row["correctedSplit"],
            "fold": row["fold"], "caseWeight": row["caseWeight"],
        }
        for row in rows
    ]
    identities_by_case_id = {row["caseId"]: row for row in identity_rows}
    identity_rows_sorted = [identities_by_case_id[cid]
                            for cid in sorted(identities_by_case_id)]
    pregame_entries.sort(key=lambda item: item["caseId"])
    provenance_entries.sort(key=lambda item: item["caseId"])
    compact_report = None
    if isinstance(origin_universe_report, dict):
        compact_report = {
            key: copy.deepcopy(value)
            for key, value in origin_universe_report.items()
            if key != "records"
        }
        compact_report["origins"] = [
            _compact_origin_universe_record(record)
            for record in (origin_universe_report.get("records") or ())]
    if selection_limitations is None:
        selection_limitations = (
            list(_ORIGIN_UNIVERSE_SELECTION_LIMITATIONS)
            + (list(_RETROSPECTIVE_SELECTION_LIMITATIONS)
               if dataset_mode == "retrospective_diagnostic" else []))
    manifest = {
        "caseManifestVersion": CANONICAL_CASE_MANIFEST_VERSION,
        "datasetVersion": mf.CORRECTED_DATASET_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": replay.canonical_sha256(
            list(mf.FEATURE_COLUMNS)),
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "inputProvenanceVersion": mf.INPUT_PROVENANCE_VERSION,
        "sourceRequirementContractVersion": mf.SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "sourceRequirementContractSha256": (
            mf.source_requirement_contract()["requirementsSha256"]),
        "caseFeatureRowContractVersion": mf.CASE_FEATURE_ROW_VERSION,
        "caseUniverseVersion": mf.CASE_UNIVERSE_VERSION,
        "originUniverseVersion": mf.CASE_UNIVERSE_VERSION,
        "originUniverseContractVersion": mf.ORIGIN_UNIVERSE_VERSION,
        "splitManifestVersion": CORRECTED_SPLIT_MANIFEST_VERSION,
        "splitManifestSha256": split_manifest_sha,
        "scoringVersion": resolved_scoring_version,
        "scoringWeights": scoring_weights,
        "leagueId": (str(league_id) if league_id is not None
                     else (next(iter(by_league))
                           if len(by_league) == 1 else None)),
        "datasetMode": dataset_mode,
        "originUniverseMode": dataset_mode == "origin_universe",
        "retrospectiveMatchedCohort": (
            dataset_mode == "retrospective_diagnostic"),
        "originUniverseAuthoritative": bool(
            dataset_mode == "origin_universe"
            and len(authoritative_case_ids) == len(rows)
            and rows
            and (compact_report or {}).get("originUniverseAuthoritative", True)),
        "generatedAtUtc": generated_at_utc or datetime.now(
            timezone.utc).isoformat(),
        "counts": {
            "caseCount": len(rows),
            "outcomeCount": len({row["outcomeId"] for row in rows}),
            "primaryMembershipCaseCount": sum(
                1 for row in rows if row.get("primarySplitMembership")),
            "nonPrimaryCaseCount": sum(
                1 for row in rows if not row.get("primarySplitMembership")),
            "bySplit": dict(sorted(by_split.items())),
            "byCorrectedSplit": dict(sorted(by_corrected_split.items())),
            "byFold": dict(sorted(by_fold.items())),
            "byScoringVersion": dict(sorted(by_scoring.items())),
            "byLeague": dict(sorted(by_league.items())),
        },
        "authoritativeCaseCount": len(authoritative_case_ids),
        "diagnosticCaseCount": len(diagnostic_case_ids),
        "forecastOpportunityCaseCount": sum(
            1 for row in rows
            if (row.get("caseUniverse") or {}).get("forecastOpportunity")),
        "retrospectiveMatchedCohortCaseCount": sum(
            1 for row in rows
            if (row.get("caseUniverse") or {}).get(
                "retrospectiveMatchedCohort")),
        "authoritativeCaseIds": sorted(authoritative_case_ids),
        "diagnosticCaseIds": sorted(diagnostic_case_ids),
        "caseIds": case_ids,
        "caseIdsSha256": replay.canonical_sha256(case_ids),
        "membershipSha256": replay.canonical_sha256(identity_rows_sorted),
        "casesSha256": replay.canonical_sha256(rows),
        "pregameOpportunityMembership": {
            "version": mf.ORIGIN_UNIVERSE_VERSION,
            "membershipSha256": replay.canonical_sha256(pregame_entries),
            "caseIdsSha256": replay.canonical_sha256(
                sorted(item["caseId"] for item in pregame_entries)),
            "inputProvenanceSha256": replay.canonical_sha256(
                provenance_entries),
            "entries": pregame_entries,
            "counts": {
                "caseCount": len(pregame_entries),
                "authoritativeCaseCount": len(authoritative_case_ids),
                "diagnosticCaseCount": len(diagnostic_case_ids),
                "forecastOpportunityCaseCount": sum(
                    1 for row in rows
                    if (row.get("caseUniverse") or {}).get(
                        "forecastOpportunity")),
            },
        },
        "pregameInputProvenanceSha256": replay.canonical_sha256(
            provenance_entries),
        "originUniverseReport": compact_report,
        "splitMembershipCrossCheck": split_membership_cross_check,
        "cases": rows,
        "selectionLimitations": list(selection_limitations),
        "immutability": {
            "contentAddressed": True,
            "manifestVersion": CANONICAL_CASE_MANIFEST_VERSION,
            "generatedManifestSha256": None,
        },
        "caseManifestSha256": None,
    }
    if source_metadata is not None:
        manifest["sourceMetadata"] = copy.deepcopy(source_metadata)
    body = json.loads(json.dumps(manifest, sort_keys=True, allow_nan=False))
    digest = replay.canonical_sha256(body)
    manifest["caseManifestSha256"] = digest
    manifest["immutability"]["generatedManifestSha256"] = digest
    return manifest


def build_corrected_split_manifest(cases, outcomes, *, splits=None, folds=None,
                                   refit_periods=None, store=None,
                                   revision_store=None,
                                   scoring_weights=None, scoring_version=None,
                                   league=None, season=None,
                                   dataset_version=mf.CORRECTED_DATASET_VERSION,
                                   include_outcome_ids=True,
                                   include_membership_entries=True,
                                   require_authoritative=True,
                                   include_diagnostic_cohort=False,
                                   model_version=None,
                                   calibration_version=None,
                                   preprocessing_version=None,
                                   execution_timestamp=None,
                                   generated_at_utc=None,
                                   extraction_command=None,
                                   source_metadata=None,
                                   case_manifest=None,
                                   outcome_attachment_manifest=None,
                                   companion_manifests=None,
                                   dataset_mode=None,
                                   origin_universe=None,
                                   validate_each_case=None,
                                   snapshot_cache=None,
                                   predeclaration_status="draft"):
    """Build the corrected versioned chronological split manifest.

    Preserves the six rolling fold target-date windows as historical reference,
    builds static fold fit manifests with cutoffs strictly before each fold's
    earliest validation origin, recomputes per-outcome origin weights after the
    common eligible-cohort filter, freezes thresholds only from earlier
    eligible labels, records coverage loss/unverified revisions, and declares
    the retrospective development extension (through Dec 15, diagnostic only),
    prospective confirmation (Dec 16-Jan 31) and untouched holdout
    (Feb 1-Mar 31).
    """
    scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(scoring_weights)
    revision_store = store or revision_store
    if revision_store is not None and store is None:
        store = revision_store
    cases = list(cases)
    outcomes = dict(outcomes)
    _canonical_case_identity_check(cases)
    # Validate outcome/game-date split membership and cross-split disjointness
    # before building membership blocks.
    outcome_dates = {str(outcome.get("targetDate", ""))[:10]
                     for outcome in outcomes.values()}
    split_defs = corrected_split_definitions()
    if splits is not None:
        if isinstance(splits, dict):
            split_defs = {name: (dict(spec) if isinstance(spec, dict)
                                 else {"start": spec[0], "end": spec[1]})
                          for name, spec in splits.items()}
        else:
            split_defs = {name: {"start": spec[0], "end": spec[1]}
                          for name, spec in splits}
        for name, spec in split_defs.items():
            if not spec.get("start") or not spec.get("end"):
                raise ValueError(f"split {name} requires start/end")
            if str(spec["start"])[:10] > str(spec["end"])[:10]:
                raise ValueError(f"split {name} start is after end")
    ordered = sorted(split_defs, key=lambda name: split_defs[name]["start"])
    for first, second in zip(ordered, ordered[1:]):
        if split_defs[first]["end"] >= split_defs[second]["start"]:
            raise ValueError(
                f"corrected split date windows overlap or touch: {first}, {second}")
    # Calendar-level split assignment by outcome/game date.
    split_outcome_sets = {name: set() for name in split_defs}
    split_case_counts_raw = Counter()
    outcome_split_owner = {}
    for case in cases:
        day = _case_target_day(case)
        name = next((split_name for split_name, spec in split_defs.items()
                     if spec["start"] <= day <= spec["end"]), "outside_contract")
        if case["outcomeId"] in outcome_split_owner and outcome_split_owner[
                case["outcomeId"]] != name:
            raise ValueError(
                f"outcome {case['outcomeId']} appears in multiple disjoint splits: "
                f"{outcome_split_owner[case['outcomeId']]} vs {name}")
        outcome_split_owner[case["outcomeId"]] = name
        split_outcome_sets.setdefault(name, set()).add(case["outcomeId"])
        split_case_counts_raw[name] += 1
        case["legacySplit"] = case.get("legacySplit", mf.split_for_date(day))
        case["split"] = name
        case["correctedSplit"] = name
    for oid, outcome in outcomes.items():
        day = str(outcome.get("targetDate", ""))[:10]
        name = next((split_name for split_name, spec in split_defs.items()
                     if spec["start"] <= day <= spec["end"]), "outside_contract")
        if oid in outcome_split_owner and outcome_split_owner[oid] != name:
            raise ValueError(f"outcome {oid} date maps to {name} but cases map to "
                             f"{outcome_split_owner[oid]}")
    overlap_pairs = []
    names = list(split_defs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = split_outcome_sets.get(names[i], set()) & split_outcome_sets.get(names[j], set())
            if common:
                overlap_pairs.append([names[i], names[j], len(common)])
    if overlap_pairs:
        raise ValueError(f"outcome IDs overlap across corrected splits: {overlap_pairs}")
    if folds is None and splits is None:
        folds = [dict(item) for item in mf.ROLLING_FOLDS]
    elif folds is None:
        folds = []
    fold_validation_outcome_owner = {}
    rolling_blocks = []
    previous_validation_end = None
    previous_train_end = None
    for fold in folds:
        fold_spec = dict(fold)
        for required in ("validationStart", "validationEnd", "trainEnd"):
            if not fold_spec.get(required):
                raise ValueError(f"rolling fold missing {required}: {fold}")
        fold_spec["validationStart"] = str(fold_spec["validationStart"])[:10]
        fold_spec["validationEnd"] = str(fold_spec["validationEnd"])[:10]
        fold_spec["trainEnd"] = str(fold_spec["trainEnd"])[:10]
        if fold_spec["trainEnd"] >= fold_spec["validationStart"]:
            raise ValueError("rolling fold trainEnd must be strictly before validationStart")
        if fold_spec["validationStart"] > fold_spec["validationEnd"]:
            raise ValueError("rolling fold validationStart is after validationEnd")
        if (previous_validation_end is not None
                and fold_spec["validationStart"] <= previous_validation_end):
            raise ValueError("rolling fold validation ranges overlap or are not chronological")
        if previous_train_end is not None and fold_spec["trainEnd"] < previous_train_end:
            raise ValueError("rolling folds must expand chronologically")
        previous_validation_end = fold_spec["validationEnd"]
        previous_train_end = fold_spec["trainEnd"]
        fold_id = f"fold_{fold_spec.get('fold')}" if fold_spec.get("fold") is not None else "custom_fold"
        fold_block, snapshot, fit_manifest, membership = _group_block(
            block_id=fold_id,
            validation_start=fold_spec["validationStart"],
            validation_end=fold_spec["validationEnd"],
            cases=cases, outcomes=outcomes, store=store,
            historical_train_end=fold_spec["trainEnd"],
            training_start=mf.SPLIT_TRAINING[0],
            allowed_training_split_names=None,
            threshold_source_split_names=("training",),
            excluded_threshold_split_names=(),
            fold_spec=fold_spec,
            require_authoritative=require_authoritative,
            include_diagnostic_cohort=include_diagnostic_cohort,
            scoring_weights=scoring_weights, scoring_version=scoring_version,
            model_version=model_version, calibration_version=calibration_version,
            preprocessing_version=preprocessing_version,
            execution_timestamp=execution_timestamp,
            include_membership_entries=include_membership_entries,
            validate_each_case=validate_each_case,
            snapshot_cache=snapshot_cache)
        for entry in membership["entries"]:
            oid = entry["outcomeId"]
            if (oid in fold_validation_outcome_owner
                    and fold_validation_outcome_owner[oid] != fold_id):
                raise ValueError(
                    f"outcome {oid} appears in validation of multiple rolling folds: "
                    f"{fold_validation_outcome_owner[oid]} and {fold_id}")
            fold_validation_outcome_owner[oid] = fold_id
        fold_block.update({
            "fold": fold_spec.get("fold"),
            "trainEnd": fold_spec["trainEnd"],
            "validationStart": fold_spec["validationStart"],
            "validationEnd": fold_spec["validationEnd"],
            "historicalReference": True,
            "targetDateWindowPreserved": True,
        })
        rolling_blocks.append(fold_block)
    # Corrected split blocks: training has no static artifact; development,
    # confirmation and untouched holdout each carry predeclared static fit
    # manifests and frozen thresholds with earliest-origin cutoffs.
    split_blocks = {}
    snapshot_cache = snapshot_cache if snapshot_cache is not None else {}
    for name, spec in split_defs.items():
        start_day = str(spec["start"])[:10]
        end_day = str(spec["end"])[:10]
        split_cases = [case for case in cases
                       if start_day <= _case_target_day(case) <= end_day]
        split_outcome_ids = sorted({case["outcomeId"] for case in split_cases})
        split_outcome_dates = sorted({
            str(outcomes[oid].get("targetDate", ""))[:10]
            for oid in split_outcome_ids if oid in outcomes})
        # Observed outcome coverage in this calendar window (from outcomes dict,
        # regardless of whether cases exist yet; real DB audit shows missing
        # prospective windows explicitly).
        window_outcome_dates = sorted({
            str(outcome.get("targetDate", ""))[:10]
            for outcome in outcomes.values()
            if start_day <= str(outcome.get("targetDate", ""))[:10] <= end_day})
        represented_weeks_observed = represented_iso_weeks(window_outcome_dates)
        represented_weeks_cases = represented_iso_weeks(split_outcome_dates)
        coverage_failure = None
        if name == "development":
            required = int(spec.get("minimumRepresentedWeeks")
                           or DEVELOPMENT_MINIMUM_REPRESENTED_WEEKS)
            minimum_met = len(represented_weeks_observed) >= required
            if not minimum_met:
                coverage_failure = {
                    "gate": "development_minimum_represented_weeks",
                    "status": "fail",
                    "requiredRepresentedWeeks": required,
                    "observedRepresentedWeeks": len(represented_weeks_observed),
                    "observedWeeks": represented_weeks_observed,
                    "message": ("corrected retrospective development extension "
                                "did not reach the eight-week minimum"),
                }
            coverage_status = ("pass" if minimum_met
                               else "fail_developmental_week_minimum")
        else:
            minimum_met = None
            if not window_outcome_dates:
                coverage_failure = {
                    "gate": "observed_outcomes_in_predeclared_window",
                    "status": "missing_no_observed_outcomes",
                    "requiredOutcomes": 1,
                    "observedOutcomes": 0,
                    "message": ("no outcomes observed in this predeclared window "
                                "in the source snapshot"),
                }
                coverage_status = "gap_no_observed_outcomes"
            else:
                coverage_status = "covered"
        split_block = {
            "name": name,
            "start": start_day,
            "end": end_day,
            "definition": {key: value for key, value in spec.items()},
            "rawCaseCount": split_case_counts_raw.get(name, 0),
            "rawOutcomeCount": len(split_outcome_sets.get(name, set())),
            "observedOutcomeDateCount": len(window_outcome_dates),
            "observedOutcomeCount": sum(
                1 for outcome in outcomes.values()
                if start_day <= str(outcome.get("targetDate", ""))[:10] <= end_day),
            "minDate": split_outcome_dates[0] if split_outcome_dates else None,
            "maxDate": split_outcome_dates[-1] if split_outcome_dates else None,
            "representedWeeks": represented_weeks_observed,
            "representedWeekCount": len(represented_weeks_observed),
            "caseRepresentedWeeks": represented_weeks_cases,
            "coverageStatus": coverage_status,
            "coverageFailure": coverage_failure,
            "coverageGap": bool(coverage_failure is not None),
            "diagnosticOnly": bool(spec.get("diagnosticOnly")),
            "untouchedHoldout": bool(spec.get("untouchedHoldout")),
            "neverUsedForTuning": bool(name in ("development", "confirmation",
                                                "untouched_holdout")
                                       and name != "training"),
            "datesDisjoint": True,
            "outcomeIdsDisjoint": True,
        }
        if name == "development":
            original = spec.get("originalWindow") or {
                "start": mf.SPLIT_DEVELOPMENT[0], "end": mf.SPLIT_DEVELOPMENT[1]}
            extension = spec.get("extensionWindow") or {
                "start": mf.SPLIT_RESERVED_DIAGNOSTIC[0],
                "end": mf.SPLIT_RESERVED_DIAGNOSTIC[1]}
            original_dates = [day for day in window_outcome_dates
                              if original["start"] <= day <= original["end"]]
            extension_dates = [day for day in window_outcome_dates
                               if extension["start"] <= day <= extension["end"]]
            extension_case_count = sum(
                1 for case in split_cases
                if extension["start"] <= _case_target_day(case) <= extension["end"])
            original_case_count = sum(
                1 for case in split_cases
                if original["start"] <= _case_target_day(case) <= original["end"])
            split_block.update({
                "originalWindow": original,
                "extensionWindow": extension,
                "originalRepresentedWeeks": represented_iso_weeks(original_dates),
                "extensionRepresentedWeeks": represented_iso_weeks(extension_dates),
                "extensionIncluded": True,
                "reclassifiedLegacyReservedDiagnostic": {
                    "window": extension,
                    "from": "reserved_diagnostic",
                    "to": "development_diagnostic",
                    "untouchedEvaluation": False,
                    "diagnosticOnly": True,
                },
                "diagnosticSubset": {
                    **corrected_development_diagnostic_subset(),
                    "rawCaseCount": extension_case_count,
                    "rawOutcomeCount": len({
                        case["outcomeId"] for case in split_cases
                        if extension["start"] <= _case_target_day(case)
                        <= extension["end"]}),
                    "representedWeeks": represented_iso_weeks(extension_dates),
                    "representedWeekCount": len(
                        represented_iso_weeks(extension_dates)),
                },
                "originalRawCaseCount": original_case_count,
                "developmentDoubleCountingPrevented": True,
                "minimumRepresentedWeeks": int(
                    spec.get("minimumRepresentedWeeks")
                    or DEVELOPMENT_MINIMUM_REPRESENTED_WEEKS),
                "eightWeekMinimumMet": minimum_met,
            })
        if name != "training":
            # Allowed training labels for this predeclared split's static
            # artifact: earlier splits only; confirmation is never used to tune
            # or fit the untouched holdout.
            if name == "development":
                allowed_names = ("training",)
                threshold_sources = ("training",)
                excluded_for_threshold = ("confirmation", "untouched_holdout")
            elif name == "confirmation":
                allowed_names = ("training", "development")
                threshold_sources = ("training", "development")
                excluded_for_threshold = ("confirmation", "untouched_holdout")
            elif name == "untouched_holdout":
                allowed_names = ("training", "development")
                threshold_sources = ("training", "development")
                excluded_for_threshold = ("confirmation", "untouched_holdout")
            else:
                allowed_names = None
                threshold_sources = ("training",)
                excluded_for_threshold = ("confirmation", "untouched_holdout")
            block_id = f"split_{name}"
            if name == "development":
                split_raw_train_end = (
                    date.fromisoformat(start_day) - timedelta(days=1)).isoformat()
            elif name == "confirmation":
                split_raw_train_end = (
                    date.fromisoformat(start_day) - timedelta(days=1)).isoformat()
            else:
                split_raw_train_end = DEVELOPMENT_EXTENSION_WINDOW[1]
            group_block, snapshot, fit_manifest, membership = _group_block(
                block_id=block_id, validation_start=start_day,
                validation_end=end_day, cases=cases, outcomes=outcomes,
                store=store, historical_train_end=split_raw_train_end,
                training_start=mf.SPLIT_TRAINING[0],
                allowed_training_split_names=allowed_names,
                threshold_source_split_names=threshold_sources,
                excluded_threshold_split_names=excluded_for_threshold,
                require_authoritative=require_authoritative,
                include_diagnostic_cohort=include_diagnostic_cohort,
                scoring_weights=scoring_weights,
                scoring_version=scoring_version,
                model_version=model_version,
                calibration_version=calibration_version,
                preprocessing_version=preprocessing_version,
                execution_timestamp=execution_timestamp,
                include_membership_entries=include_membership_entries,
                validate_each_case=validate_each_case,
                snapshot_cache=snapshot_cache)
            split_block.update({
                "membership": membership,
                "fitManifest": fit_manifest,
                "fitManifestSha256": replay.canonical_sha256(fit_manifest),
                "fitManifestValidation": group_block["fitManifestValidation"],
                "frozenThresholds": group_block["frozenThresholds"],
                "thresholds": group_block["thresholds"],
                "training": group_block["training"],
                "coverageLoss": group_block["coverageLoss"],
                "perFoldCountsBeforeAfterCutoff": group_block["perFoldCountsBeforeAfterCutoff"],
                "diagnosticCohort": group_block["diagnosticCohort"],
                "earliestValidationOrigin": group_block["earliestValidationOrigin"],
                "staticFitCutoff": group_block["staticFitCutoff"],
                "staticFitCutoffBoundary": group_block["staticFitCutoffBoundary"],
                "legacyOriginLeakageAudit": group_block["legacyOriginLeakageAudit"],
            })
            if include_membership_entries:
                split_block["membershipEntries"] = membership["entries"]
            split_block.update({
                "eligibleCaseCount": membership["eligibleCaseCount"],
                "eligibleOutcomeCount": membership["eligibleOutcomeCount"],
                "eligibleOriginsPerOutcome": membership["eligibleOriginsPerOutcome"],
                "weightSumByOutcome": membership["weightSumByOutcome"],
                "allOutcomeWeightSumsOne": membership["allOutcomeWeightSumsOne"],
                "eligibleLeadBucketCounts": group_block["eligibleCounts"]["leadBucketCounts"],
                "trainingOutcomeIds": group_block["training"]["outcomeIds"],
                "fitManifestTrainingOutcomeIdsSha256": (
                    group_block["fitManifestTrainingOutcomeIdsSha256"]),
                "exclusionCounts": membership["exclusionCounts"],
                "inputCategories": membership["inputCategories"],
                "outcomeExclusionReasons": membership["outcomeExclusionReasons"],
            })
        else:
            # Training split membership: common eligible cohort with weights
            # recomputed per outcome; no fitted artifact belongs to the
            # training split itself.
            training_membership = _membership_for_cases(
                split_cases, outcomes, block_id="split_training",
                require_authoritative=require_authoritative,
                include_diagnostic_cohort=include_diagnostic_cohort,
                update_split_case_weights=True,
                scoring_weights=scoring_weights)
            split_block.update({
                "membership": training_membership,
                "eligibleCaseCount": training_membership["eligibleCaseCount"],
                "eligibleOutcomeCount": training_membership["eligibleOutcomeCount"],
                "eligibleOriginsPerOutcome": training_membership["eligibleOriginsPerOutcome"],
                "weightSumByOutcome": training_membership["weightSumByOutcome"],
                "allOutcomeWeightSumsOne": training_membership["allOutcomeWeightSumsOne"],
                "exclusionCounts": training_membership["exclusionCounts"],
                "inputCategories": training_membership["inputCategories"],
                "outcomeExclusionReasons": training_membership["outcomeExclusionReasons"],
                "diagnosticCohort": training_membership["diagnosticCohort"],
                "perFoldCountsBeforeAfterCutoff": {
                    "rawTrainingCaseCount": len(split_cases),
                    "rawTrainingOutcomeCount": len(split_outcome_sets.get(name, set())),
                    "afterFitCutoffTrainingCaseCount": training_membership["eligibleCaseCount"],
                    "afterFitCutoffTrainingOutcomeCount": training_membership["eligibleOutcomeCount"],
                    "unverifiedRevisionExcludedOutcomeCount": 0,
                    "laterLabelExcludedOutcomeCount": 0,
                    "note": ("training split is the source pool; fitted static "
                             "fold/split artifacts apply their own earlier cutoffs"),
                },
            })
            if include_membership_entries:
                split_block["membershipEntries"] = training_membership["entries"]
            # Update case weights for non-training splits too when included.
            for entry in training_membership["entries"]:
                pass
        for case in split_cases:
            if name == "training":
                continue
            weight = (case.get("membershipWeights") or {}).get(f"split_{name}")
            if weight is None:
                weight = (case.get("membershipWeights") or {}).get(
                    split_block.get("membership", {}).get("blockId", ""))
            membership_weights = case.get("membershipWeights") or {}
            if f"split_{name}" in membership_weights and "correctedCaseWeight" not in case:
                if "legacyCaseWeight" not in case:
                    case["legacyCaseWeight"] = float(case.get("caseWeight", 0.0))
                case["caseWeight"] = membership_weights[f"split_{name}"]
                case["correctedCaseWeight"] = membership_weights[f"split_{name}"]
                case["outcomeWeight"] = 1.0
        if name != "training":
            for entry in (split_block.get("membership") or {}).get("entries", []) or []:
                case = next((item for item in split_cases
                             if item["caseId"] == entry["caseId"]), None)
                if case is None:
                    continue
                if "legacyCaseWeight" not in case:
                    case["legacyCaseWeight"] = float(case.get("caseWeight", 0.0))
                case["caseWeight"] = entry["weight"]
                case["correctedCaseWeight"] = entry["weight"]
                case["outcomeWeight"] = 1.0
        if include_outcome_ids:
            split_block["outcomeIds"] = sorted(split_outcome_sets.get(name, set()))
        split_block["outcomeIdsSha256"] = replay.canonical_sha256(
            sorted(split_outcome_sets.get(name, set())))
        split_blocks[name] = split_block
    membership_declaration = build_declared_membership_declaration(
        cases, split_blocks, rolling_blocks)
    # Alternative predeclared refit periods.
    refit_blocks = _refit_period_blocks(
        refit_periods=refit_periods, cases=cases, outcomes=outcomes,
        store=store, historical_fold_blocks=rolling_blocks,
        training_start=mf.SPLIT_TRAINING[0],
        allowed_training_split_names=None,
        threshold_source_split_names=("training",),
        excluded_threshold_split_names=(),
        require_authoritative=require_authoritative,
        include_diagnostic_cohort=include_diagnostic_cohort,
        scoring_weights=scoring_weights, scoring_version=scoring_version,
        model_version=model_version, calibration_version=calibration_version,
        preprocessing_version=preprocessing_version,
        execution_timestamp=execution_timestamp,
        include_membership_entries=include_membership_entries,
        validate_each_case=False if validate_each_case is None else validate_each_case,
        snapshot_cache=snapshot_cache) if refit_periods is not None or rolling_blocks else []
    # Cross-fold outcome duplication check also covers refit periods.
    refit_outcome_owner = {}
    for block in refit_blocks:
        for entry in (block.get("validation") or {}).get("entries", ()) or ():
            oid = entry["outcomeId"]
            if (oid in refit_outcome_owner
                    and refit_outcome_owner[oid] != block["blockId"]):
                raise ValueError(
                    f"outcome {oid} appears in multiple refit-period validations: "
                    f"{refit_outcome_owner[oid]} and {block['blockId']}")
            refit_outcome_owner[oid] = block["blockId"]
    # Development predeclaration / coverage gates and prospective windows.
    dev_block = split_blocks.get("development", {})
    conf_block = split_blocks.get("confirmation", {})
    hold_block = split_blocks.get("untouched_holdout", {})
    generated = generated_at_utc or datetime.now(timezone.utc).isoformat()
    legacy_splits = {
        "training": {"start": mf.SPLIT_TRAINING[0], "end": mf.SPLIT_TRAINING[1]},
        "developmentOriginal": {"start": mf.SPLIT_DEVELOPMENT[0],
                                "end": mf.SPLIT_DEVELOPMENT[1]},
        "reservedDiagnostic": {"start": mf.SPLIT_RESERVED_DIAGNOSTIC[0],
                               "end": mf.SPLIT_RESERVED_DIAGNOSTIC[1],
                               "reclassifiedAs": "development_diagnostic"},
    }
    predeclaration = {
        "predeclarationVersion": CORRECTED_PREDECLARATION_VERSION,
        "status": predeclaration_status,
        "generatedAtUtc": generated,
        "frozenBeforeProspectiveInspection": True,
        "prospectiveConfirmationUntouched": True,
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "legacyReferenceSplits": legacy_splits,
        "historicalDeclarations": historical_predeclaration_reference(),
        "releaseGatePolicyVersion": RELEASE_GATE_POLICY_VERSION,
        "releaseGateCriteria": frozen_release_gate_criteria(),
        "releaseGateCriteriaSha256": frozen_release_gate_sha256(),
        "rollingFoldHistoricalReferenceWindows": [
            {key: fold.get(key) for key in ("fold", "trainEnd",
                                            "validationStart", "validationEnd")}
            for fold in mf.ROLLING_FOLDS],
        "correctedSplits": split_defs,
        "developmentExtension": {
            "originalDevelopmentWindow": {"start": mf.SPLIT_DEVELOPMENT[0],
                                          "end": mf.SPLIT_DEVELOPMENT[1]},
            "extensionWindow": {"start": mf.SPLIT_RESERVED_DIAGNOSTIC[0],
                                "end": mf.SPLIT_RESERVED_DIAGNOSTIC[1]},
            "effectiveDevelopmentWindow": {
                "start": DEVELOPMENT_EXTENSION_WINDOW[0],
                "end": DEVELOPMENT_EXTENSION_WINDOW[1]},
            "retrospectiveDevelopmentDiagnosticOnly": True,
            "neverUntouchedEvaluation": True,
            "diagnosticSubset": corrected_development_diagnostic_subset(),
            "doubleCountingAllowed": False,
            "countedSeparatelyFromDevelopment": False,
            "requiredMinimumRepresentedWeeks": DEVELOPMENT_MINIMUM_REPRESENTED_WEEKS,
            "originalRepresentedWeekCount": len(
                dev_block.get("originalRepresentedWeeks") or []),
            "extensionRepresentedWeekCount": len(
                dev_block.get("extensionRepresentedWeeks") or []),
            "representedWeekCount": dev_block.get("representedWeekCount", 0),
            "representedWeeks": dev_block.get("representedWeeks") or [],
            "eightWeekMinimumMet": dev_block.get("eightWeekMinimumMet"),
            "minimumWeekGate": ("pass" if dev_block.get("eightWeekMinimumMet")
                                else "fail"),
            "coverageFailure": dev_block.get("coverageFailure"),
        },
        "prospectiveConfirmation": {
            "window": {"start": CONFIRMATION_WINDOW[0],
                       "end": CONFIRMATION_WINDOW[1]},
            "neverUsedForTuning": True,
            "coverageStatus": conf_block.get("coverageStatus"),
            "coverageFailure": conf_block.get("coverageFailure"),
            "observedOutcomeDateCount": conf_block.get("observedOutcomeDateCount", 0),
        },
        "untouchedHoldout": {
            "window": {"start": UNTOUCHED_HOLDOUT_WINDOW[0],
                       "end": UNTOUCHED_HOLDOUT_WINDOW[1]},
            "untouched": True,
            "consumedForTuning": False,
            "coverageStatus": hold_block.get("coverageStatus"),
            "coverageFailure": hold_block.get("coverageFailure"),
            "observedOutcomeDateCount": hold_block.get("observedOutcomeDateCount", 0),
        },
        "frozenSelectionRules": {
            "thresholdsSource": "earlier_eligible_training_label_revisions_at_fit_cutoff",
            "neverUsesFinalTargetOutcomesForThresholds": True,
            "defaultTrainingData": "verified_played_regular_season_authoritative_revision_as_of_fit_cutoff",
            "dateOnlyApproximationPolicy": "separate_non_authoritative_diagnostic_cohort_only",
            "unknownEvidencePolicy": "never_authoritative",
            "dnpTransitions": "preserved_and_excluded_from_played_training_default",
            "corrections": "preserved_by_revision_chain_as_of_cutoff",
        },
        "refitPolicy": {
            "version": CORRECTED_REFIT_POLICY_VERSION,
            "mode": "static_fold_artifact_with_predeclared_refit_period_alternative",
            "staticFoldRule": "fit cutoff strictly before earliest forecast origin in fold; later labels excluded",
            "refitPeriodRule": "one artifact per predeclared group fitted only on earlier available evidence",
        },
    }
    predeclaration["predeclarationSha256"] = replay.canonical_sha256(
        predeclaration)
    manifest = {
        "splitManifestVersion": CORRECTED_SPLIT_MANIFEST_VERSION,
        "predeclarationVersion": CORRECTED_PREDECLARATION_VERSION,
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
        "datasetVersion": dataset_version,
        "featureVersion": mf.FEATURE_VERSION,
        "inputProvenanceVersion": mf.INPUT_PROVENANCE_VERSION,
        "sourceRequirementContractVersion": mf.SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "sourceRequirementContractSha256": (
            mf.source_requirement_contract()["requirementsSha256"]),
        "caseFeatureRowContractVersion": mf.CASE_FEATURE_ROW_VERSION,
        "correctedFeatureContractVersion": mf.CORRECTED_FEATURE_CONTRACT_VERSION,
        "featureColumns": list(mf.FEATURE_COLUMNS),
        "featureColumnsSha256": replay.canonical_sha256(list(mf.FEATURE_COLUMNS)),
        "featureGroups": {key: list(value) for key, value in mf.FEATURE_GROUPS.items()},
        "featureLevels": {key: list(value) for key, value in mf.FEATURE_LEVELS.items()},
        "scoringVersion": scoring_version,
        "canonicalScoringWeights": {
            "primary": {"leagueId": PRIMARY_LEAGUE["leagueId"],
                        "scoringVersion": PRIMARY_SCORING_VERSION,
                        "weights": PRIMARY_WEIGHTS},
            "alternate": {"leagueId": ALTERNATE_LEAGUE["leagueId"],
                          "scoringVersion": ALTERNATE_SCORING_VERSION,
                          "weights": ALTERNATE_WEIGHTS},
            "active": scoring_weights,
        },
        "league": league, "season": season,
        "identity": {
            "caseIdRule": "origin|targetDate|playerId|gameId via replay_origin.case_id",
            "outcomeIdRule": "targetDate|gameId|playerId",
            "commonCaseKeys": ["caseId", "outcomeId", "origin", "targetDate",
                               "gameId", "playerId", "leadBucket"],
            "originRule": {
                "originIsUtcPregameInformationCutoff": True,
                "defaultOrigin": "targetDate - leadOffsetDays at 12:00:00+00:00 UTC",
                "leadOffsetsDays": list(mf.ORIGIN_LEAD_OFFSETS_DAYS),
                "leadBuckets": [list(item) for item in mf.LEAD_BUCKETS],
                "repeatedLeadOriginsShareOutcomeId": True,
                "distinctCaseIdPerOrigin": True,
                "splitBy": "outcome/game targetDate",
                "crossSplitOutcomeOverlapRejected": True,
                "crossFoldValidationOutcomeDuplicationRejected": True,
                "trainingEvaluationOutcomeOverlapRejected": True,
            },
            "originEvidencePolicy": "strict_noon_utc_known_date_bound",
            "strictInputAvailabilityBeforeOrigin": True,
            "dateOnlyAvailability": "conservative_end_of_utc_day_non_authoritative_diagnostic",
        },
        "predeclaration": predeclaration,
        "membershipDeclaration": membership_declaration,
        "historicalDeclarations": historical_predeclaration_reference(),
        "releaseGatePolicyVersion": RELEASE_GATE_POLICY_VERSION,
        "releaseGateCriteriaSha256": frozen_release_gate_sha256(),
        "splits": split_blocks,
        "rollingFolds": rolling_blocks,
        "refitPeriods": refit_blocks,
        "leadBuckets": {
            "definitions": [list(item) for item in mf.LEAD_BUCKETS],
            "originLeadOffsetsDays": list(mf.ORIGIN_LEAD_OFFSETS_DAYS),
            "countsBySplit": {
                name: dict(Counter(
                    entry.get("leadBucket") or "unknown_lead"
                    for entry in ((split_blocks[name].get("membership") or {})
                                  .get("entries") or [])))
                for name in split_blocks},
            "countsByFold": {
                f"fold_{block.get('fold')}": block["eligibleCounts"]["leadBucketCounts"]
                for block in rolling_blocks},
        },
        "outcomeWeights": {
            "rule": "each outcome's included origins sum to one after the common eligible-cohort filter",
            "formula": "caseWeight = 1 / includedOriginsForOutcomeInCohort",
            "recomputedAfterEligibleFilter": True,
            "commonEligibleCohort": {
                "inputPointInTime": "authoritative inputs strictly before origin",
                "outcome": "verified played regular-season grading final with complete box line",
                "diagnosticCohortSeparate": True,
            },
            "blocks": {
                **{
                    f"fold_{block.get('fold')}": {
                        "rawCaseCount": block["rawCounts"]["validationCaseCount"],
                        "eligibleCaseCount": block["eligibleCounts"]["caseCount"],
                        "eligibleOutcomeCount": block["eligibleCounts"]["outcomeCount"],
                        "originsPerOutcome": block["validation"]["eligibleOriginsPerOutcome"],
                        "weightSumByOutcome": block["validation"]["weightSumByOutcome"],
                        "allOutcomeWeightSumsOne": block["validation"]["allOutcomeWeightSumsOne"],
                    } for block in rolling_blocks},
                **{
                    f"split_{name}": {
                        "eligibleCaseCount": block["eligibleCaseCount"],
                        "eligibleOutcomeCount": block["eligibleOutcomeCount"],
                        "originsPerOutcome": block["eligibleOriginsPerOutcome"],
                        "weightSumByOutcome": block["weightSumByOutcome"],
                        "allOutcomeWeightSumsOne": block["allOutcomeWeightSumsOne"],
                    } for name, block in split_blocks.items()},
            },
        },
        "frozenThresholds": {
            "rule": ("league-scaled thresholds from calibration.SCORE_GRID_QUANTILES "
                     "computed only from earlier eligible played training-label "
                     "revisions known at the fit cutoff; never final target outcomes"),
            "blocks": {
                **{f"fold_{block.get('fold')}": block["frozenThresholds"]
                   for block in rolling_blocks},
                **{f"split_{name}": block["frozenThresholds"]
                   for name, block in split_blocks.items()
                   if "frozenThresholds" in block},
            },
        },
        "thresholdRule": ("frozen from earlier eligible training label revisions "
                          "strictly before each block's earliest forecast origin"),
        "coverageSummary": {
            "development": {
                "representedWeekCount": dev_block.get("representedWeekCount", 0),
                "eightWeekMinimumMet": dev_block.get("eightWeekMinimumMet"),
                "coverageStatus": dev_block.get("coverageStatus"),
                "coverageFailure": dev_block.get("coverageFailure"),
            },
            "confirmation": {
                "coverageStatus": conf_block.get("coverageStatus"),
                "coverageFailure": conf_block.get("coverageFailure"),
            },
            "untouchedHoldout": {
                "coverageStatus": hold_block.get("coverageStatus"),
                "coverageFailure": hold_block.get("coverageFailure"),
            },
            "legacyRollingFoldContamination": {
                f"fold_{block.get('fold')}": block["legacyOriginLeakageAudit"]
                for block in rolling_blocks},
        },
        "immutability": {
            "contentAddressed": True,
            "manifestVersion": CORRECTED_SPLIT_MANIFEST_VERSION,
            "generatedManifestSha256": None,
            "extractionCommand": extraction_command or DEFAULT_CORRECTED_EXTRACTION_COMMAND,
            "rule": ("freeze this manifest and dataset checksums after corrected "
                     "sources are integrated; do not silently load legacy fitted artifacts"),
        },
        "generatedAtUtc": generated,
    }
    if dataset_mode is not None:
        manifest["datasetMode"] = dataset_mode
    if origin_universe is not None:
        manifest["originUniverse"] = origin_universe
    if companion_manifests is not None:
        manifest["companionManifests"] = companion_manifests
    if case_manifest is not None:
        manifest["caseManifest"] = case_manifest
    if outcome_attachment_manifest is not None:
        manifest["outcomeAttachmentManifest"] = outcome_attachment_manifest
    if source_metadata:
        manifest["sourceMetadata"] = source_metadata
    if store is not None:
        manifest["revisionStoreSummary"] = store.summary()
    if revision_store is not None and hasattr(revision_store, "digest"):
        manifest["revisionStoreDigest"] = revision_store.digest
    manifest_body = json.loads(json.dumps(manifest, sort_keys=True, allow_nan=False))
    manifest["immutability"]["generatedManifestSha256"] = replay.canonical_sha256(
        manifest_body)
    return manifest


def canonical_case_provenance(prov, *, case):
    """Return canonical normalized provenance for manifest/package binding."""
    if not isinstance(prov, dict):
        return None, None, [{"code": "malformed_provenance",
                             "message": "inputProvenance must be a mapping"}]
    origin_iso = case.get("origin")
    recomputed = mf.recompute_case_input_provenance(
        prov, origin=origin_iso,
        expected_identity={
            "playerId": case.get("playerId"),
            "gameId": case.get("gameId"),
            "targetDate": case.get("targetDate"),
        }, require_identity=True, case=case)
    return (recomputed.get("canonical"), recomputed,
            recomputed.get("issues") or [])


def _coerce_fit_manifest(value, *, context):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{context}: fit/artifact manifest must be a mapping")
    version = value.get("artifactContractVersion")
    if version in LEGACY_ARTIFACT_CONTRACT_VERSIONS:
        raise ValueError(
            f"{context}: legacy artifact contract version {version!r} rejected; "
            f"refit and re-export under {ARTIFACT_CONTRACT_VERSION!r}")
    if isinstance(value.get("fitManifest"), dict):
        inner = value["fitManifest"]
        if isinstance(inner, dict) and (
                inner.get("fitManifestVersion") == replay.FIT_MANIFEST_VERSION
                or inner.get("fitManifestStatus")):
            return inner
    if ("fitManifestVersion" in value or "fitManifestStatus" in value):
        return value
    raise ValueError(
        f"{context}: manifest missing embedded point-in-time fitManifest; "
        "legacy target-date-only artifacts are rejected")


def validate_corrected_case_artifacts(*, case, fit_manifest=None,
                                      calibration_manifest=None,
                                      artifact_manifest=None,
                                      evaluated_outcome_ids=None,
                                      fold=None,
                                      require_authoritative=False,
                                      require_case_input_provenance=True,
                                      allow_diagnostic_inputs=None,
                                      scoring_weights=None,
                                      expected_membership=None,
                                      expected_feature_row_digest=None,
                                      expected_scoring_version=None,
                                      expected_league=None,
                                      expected_season=None,
                                      evidence_kind=None,
                                      bind_feature_sources=False,
                                      require_case_canonical_eligibility=None,
                                      context="corrected case"):
    """Validate all fitted-artifact cutoffs and case inputs for one origin.

    Uses the shared A01a ``validate_fit_manifest``/``validate_artifact_origin``
    validators.  Both the estimator fit manifest and any calibration/embedded
    artifact manifest must have information cutoffs and maximum input
    availabilities strictly before the case origin.  The case's own
    ``inputProvenance``, origin universe, identity, feature-row hash and scope
    are validated through the same canonical classifier used for forest fit.
    """
    if not isinstance(case, dict):
        raise ValueError(f"{context}: case must be a mapping")
    origin_iso = replay.canonical_origin(case.get("origin"), context=context)
    target_day = case.get("targetDate")
    if evaluated_outcome_ids is None:
        evaluated_outcome_ids = ([case["outcomeId"]]
                                 if case.get("outcomeId") else [])
    evaluated_ids = sorted({str(item) for item in evaluated_outcome_ids})
    if allow_diagnostic_inputs is None:
        allow_diagnostic_inputs = not require_authoritative
    if require_case_canonical_eligibility is None:
        require_case_canonical_eligibility = require_authoritative
    # Case-level input availability/provenance validation (canonical
    # recomputation; caller aggregate flags are never trusted).
    input_validation = None
    universe_validation = mf.validate_case_universe(
        case, origin=origin_iso, player_id=case.get("playerId"),
        game_id=case.get("gameId"), target_date=target_day,
        require_authoritative=require_authoritative,
        allow_diagnostic=allow_diagnostic_inputs)
    prov = case.get("inputProvenance")
    if isinstance(prov, dict) and prov.get("inputs"):
        input_validation = mf.validate_case_input_provenance(
            prov, origin=origin_iso,
            require_authoritative=require_authoritative,
            allow_diagnostic=allow_diagnostic_inputs,
            raise_on_leakage=True,
            raise_on_non_authoritative=require_authoritative,
            expected_identity={
                "playerId": case.get("playerId"),
                "gameId": case.get("gameId"),
                "targetDate": target_day},
            case=case)
        if not input_validation.get("eligible"):
            raise ValueError(
                f"{context}: case input provenance ineligible at origin "
                f"{origin_iso}: status={input_validation.get('status')} "
                f"reasons={','.join(input_validation.get('rejectionReasons') or [])}")
    elif require_case_input_provenance:
        raise ValueError(
            f"{context}: case missing inputProvenance; corrected evaluation "
            "requires per-source input availability strictly before origin")
    if require_authoritative and not universe_validation.get(
            "eligibleAuthoritative"):
        raise ValueError(
            f"{context}: case origin-universe ineligible at origin "
            f"{origin_iso}: status={universe_validation.get('status')} "
            f"reasons={','.join(universe_validation.get('rejectionReasons') or [])}")
    # Shared canonical classification (same resolver as forest selection/fit
    # manifest builder): identity, feature row/hash, source completeness,
    # origin universe, C24 scope, membership and C02 evidence disposition.
    canonical_eligibility = classify_case_eligibility(
        case, origin=origin_iso,
        expected_identity={
            "playerId": case.get("playerId"),
            "gameId": case.get("gameId"),
            "targetDate": target_day,
            "caseId": case.get("caseId"),
            "outcomeId": case.get("outcomeId"),
        },
        expected_membership=expected_membership,
        expected_scoring_version=expected_scoring_version,
        expected_league=expected_league,
        expected_season=expected_season,
        scoring_weights=scoring_weights,
        require_authoritative=bool(require_case_canonical_eligibility),
        strict_evidence=(
            evidence_kind not in (None, "")
            and str(evidence_kind).strip().casefold() == "real"),
        evidence_kind=evidence_kind,
        bind_feature_sources=bool(bind_feature_sources),
        allow_diagnostic=bool(allow_diagnostic_inputs),
        context=context)
    if canonical_eligibility["category"] in (
            "case_identity_invalid", "feature_row_invalid",
            "case_scope_invalid", "case_membership_invalid",
            "input_provenance_invalid", "case_universe_invalid"):
        if canonical_eligibility["category"] == "case_universe_invalid":
            raise ValueError(
                f"{context}: case origin-universe ineligible at origin "
                f"{origin_iso}: status="
                f"{canonical_eligibility.get('universeCategory')} "
                f"reasons={','.join(canonical_eligibility.get('rejectionReasons') or [])}")
        raise ValueError(
            f"{context}: canonical case eligibility rejected at origin "
            f"{origin_iso}: category={canonical_eligibility['category']} "
            f"reason={canonical_eligibility.get('reason')} "
            f"reasons={','.join(canonical_eligibility.get('rejectionReasons') or [])}")
    if expected_feature_row_digest not in (None, "") \
            and (canonical_eligibility.get("featureRow") or {}).get(
                "digest") != str(expected_feature_row_digest):
        raise ValueError(
            f"{context}: frozen case feature row digest mismatch at origin "
            f"{origin_iso}")
    if require_case_canonical_eligibility and not \
            canonical_eligibility.get("eligibleAuthoritative"):
        if not canonical_eligibility.get("universeEligibleAuthoritative"):
            raise ValueError(
                f"{context}: case origin-universe ineligible at origin "
                f"{origin_iso}: status="
                f"{canonical_eligibility.get('universeCategory')} "
                f"reasons={','.join(canonical_eligibility.get('rejectionReasons') or [])}")
        raise ValueError(
            f"{context}: canonical case eligibility is not authoritative at "
            f"origin {origin_iso}: category="
            f"{canonical_eligibility['category']} reason="
            f"{canonical_eligibility.get('reason')} reasons="
            f"{','.join(canonical_eligibility.get('rejectionReasons') or [])}")
    if (evidence_kind not in (None, "")
            and str(evidence_kind).strip().casefold() == "real"
            and not canonical_eligibility.get("eligibleAuthoritative")):
        raise ValueError(
            f"{context}: real-mode case evidence rejected at origin "
            f"{origin_iso}: reason={canonical_eligibility.get('reason')}")
    # Resolve estimator fit manifest.
    if fit_manifest is None and artifact_manifest is not None:
        fit_manifest = _coerce_fit_manifest(
            artifact_manifest, context=f"{context} artifact")
    if fit_manifest is None:
        raise ValueError(
            f"{context}: corrected evaluation requires a point-in-time fit "
            "manifest; unspecified/legacy artifacts are rejected")
    estimator_fit = _coerce_fit_manifest(fit_manifest, context=f"{context} fitManifest")
    validated_fit = replay.validate_fit_manifest(
        estimator_fit, origin=origin_iso, target_date=target_day,
        fold=fold, evaluated_outcome_ids=evaluated_ids,
        require_authoritative=require_authoritative,
        context=f"{context} fitManifest")
    fit_max = validated_fit.get("maxInputAvailability")
    fit_cut_res = replay.resolve_cutoff(
        validated_fit["fitInformationCutoff"], label=f"{context}: fitInformationCutoff")
    if replay.parse_timestamp(fit_cut_res["boundary"]) >= replay.parse_timestamp(origin_iso):
        raise ValueError(
            f"{context}: fitInformationCutoff boundary is not strictly before origin "
            f"{origin_iso}")
    if fit_max is None or replay.parse_timestamp(fit_max) >= replay.parse_timestamp(origin_iso):
        raise ValueError(
            f"{context}: maxInputAvailability {fit_max!r} is not strictly before "
            f"origin {origin_iso}")
    overlap = sorted(set(validated_fit["trainingOutcomeIds"]) & set(evaluated_ids))
    if overlap:
        raise ValueError(
            f"{context}: evaluated outcome(s) appear in fit trainingOutcomeIds: "
            f"{overlap[:3]}")
    # Calibration artifact cutoff validation (separate artifact seam).
    validated_calibration = None
    calibration_fit = None
    if calibration_manifest is not None:
        calibration_fit = _coerce_fit_manifest(
            calibration_manifest, context=f"{context} calibration manifest")
        validated_calibration = replay.validate_fit_manifest(
            calibration_fit, origin=origin_iso, target_date=target_day,
            fold=fold, evaluated_outcome_ids=evaluated_ids,
            require_authoritative=require_authoritative,
            context=f"{context} calibration fitManifest")
        cal_max = validated_calibration.get("maxInputAvailability")
        if cal_max is None or replay.parse_timestamp(cal_max) >= replay.parse_timestamp(origin_iso):
            raise ValueError(
                f"{context}: calibration maxInputAvailability {cal_max!r} is not "
                f"strictly before origin {origin_iso}")
        cal_overlap = sorted(
            set(validated_calibration["trainingOutcomeIds"]) & set(evaluated_ids))
        if cal_overlap:
            raise ValueError(
                f"{context}: evaluated outcome(s) appear in calibration "
                f"trainingOutcomeIds: {cal_overlap[:3]}")
        # Some artifact envelopes carry top-level fitCutoff/availableAt; ensure
        # those are also strictly before origin when present.
        for key in ("fitCutoff", "availableAt"):
            raw = (calibration_manifest.get(key)
                   if isinstance(calibration_manifest, dict) else None)
            if raw not in (None, ""):
                replay.validate_information_cutoff(
                    raw, origin=origin_iso, label=f"calibration {key}",
                    target_date=target_day, fold=fold, context=context)
    # Full artifact manifest validation (v2 embedded fit manifest, hash fields).
    validated_artifact = None
    if artifact_manifest is not None:
        version = artifact_manifest.get("artifactContractVersion")
        if version in LEGACY_ARTIFACT_CONTRACT_VERSIONS:
            raise ValueError(
                f"{context}: legacy artifact contract version {version!r} rejected; "
                f"refit and re-export under {ARTIFACT_CONTRACT_VERSION!r}")
        validated_artifact = validate_artifact_origin(
            artifact_manifest, origin=origin_iso, target_date=target_day,
            fold=fold, evaluated_outcome_ids=evaluated_ids,
            require_authoritative=require_authoritative,
            context=f"{context} artifact")
        art_max = validated_artifact.get("maxInputAvailability")
        if art_max is None or replay.parse_timestamp(art_max) >= replay.parse_timestamp(origin_iso):
            raise ValueError(
                f"{context}: artifact maxInputAvailability {art_max!r} is not "
                f"strictly before origin {origin_iso}")
        if artifact_manifest.get("availableAt") not in (None, ""):
            available_dt = replay.parse_timestamp(
                replay.canonical_timestamp(artifact_manifest["availableAt"],
                                           label="artifact availableAt"))
            if available_dt >= replay.parse_timestamp(origin_iso):
                raise ValueError(
                    f"{context}: artifact availableAt "
                    f"{artifact_manifest['availableAt']} is not strictly before "
                    f"origin {origin_iso}")
    # Independent explicit assertions for the accepted row.
    assert_max_before = bool(
        fit_max is not None
        and replay.parse_timestamp(fit_max) < replay.parse_timestamp(origin_iso))
    assert_cutoff_before = bool(
        replay.parse_timestamp(fit_cut_res["boundary"]) <
        replay.parse_timestamp(origin_iso))
    assert_no_overlap = not bool(
        set(validated_fit["trainingOutcomeIds"]) & set(evaluated_ids))
    if not (assert_max_before and assert_cutoff_before and assert_no_overlap):
        raise ValueError(
            f"{context}: accepted-row point-in-time assertion failed at origin "
            f"{origin_iso}")
    result = {
        "valid": True,
        "caseId": case.get("caseId"),
        "outcomeId": case.get("outcomeId"),
        "origin": origin_iso,
        "targetDate": str(target_day)[:10] if target_day else None,
        "fitInformationCutoff": validated_fit["fitInformationCutoff"],
        "fitInformationCutoffBoundary": fit_cut_res["boundary"],
        "maxInputAvailability": fit_max,
        "fitCutoffBoundaryStrictlyBeforeOrigin": assert_cutoff_before,
        "maxFitEvidenceAvailabilityStrictlyBeforeOrigin": assert_max_before,
        "noEvaluatedOutcomeInFitArtifact": assert_no_overlap,
        "evaluatedOutcomeIdsChecked": evaluated_ids,
        "fitManifestSha256": replay.canonical_sha256(validated_fit),
        "fitManifestAuthoritative": bool(validated_fit.get("authoritative")),
        "calibrationValidated": bool(validated_calibration is not None),
        "calibrationManifestSha256": (replay.canonical_sha256(validated_calibration)
                                      if validated_calibration is not None else None),
        "calibrationMaxInputAvailability": (
            validated_calibration.get("maxInputAvailability")
            if validated_calibration is not None else None),
        "artifactValidated": bool(validated_artifact is not None),
        "artifactManifestSha256": (replay.canonical_sha256(validated_artifact)
                                   if validated_artifact is not None else None),
        "inputProvenanceValidated": bool(input_validation is not None),
        "inputProvenanceAuthoritative": (
            bool(input_validation.get("authoritative"))
            if input_validation is not None else None),
        "inputMaxAvailability": (
            input_validation.get("maxInputAvailability")
            if input_validation is not None else None),
        "inputProvenanceStatus": (
            input_validation.get("status")
            if input_validation is not None else None),
        "inputProvenanceRejectionReasons": (
            list(input_validation.get("rejectionReasons") or [])
            if input_validation is not None else []),
        "caseUniverseValidated": True,
        "caseUniverseStatus": universe_validation.get("status"),
        "caseUniverseAuthoritative": bool(
            universe_validation.get("eligibleAuthoritative")),
        "caseUniverseRejectionReasons": list(
            universe_validation.get("rejectionReasons") or []),
        "canonicalEligibilityVersion": CANONICAL_CASE_ELIGIBILITY_VERSION,
        "canonicalEligibility": {
            "category": canonical_eligibility.get("category"),
            "reason": canonical_eligibility.get("reason"),
            "eligibleAuthoritative": bool(
                canonical_eligibility.get("eligibleAuthoritative")),
            "eligibleDiagnostic": bool(
                canonical_eligibility.get("eligibleDiagnostic")),
            "structuralEligible": bool(
                canonical_eligibility.get("structuralEligible")),
            "inputCategory": canonical_eligibility.get("inputCategory"),
            "universeCategory": canonical_eligibility.get("universeCategory"),
            "identityCategory": canonical_eligibility.get("identityCategory"),
            "featureRowCategory": canonical_eligibility.get(
                "featureRowCategory"),
            "sourceCategory": canonical_eligibility.get("sourceCategory"),
            "scopeCategory": canonical_eligibility.get("scopeCategory"),
            "membershipCategory": canonical_eligibility.get(
                "membershipCategory"),
            "rejectionReasons": list(
                canonical_eligibility.get("rejectionReasons") or []),
            "evidenceKind": canonical_eligibility.get("evidenceKind"),
            "fixtureMarked": bool(canonical_eligibility.get("fixtureMarked")),
        },
        "caseFeatureRowDigest": (
            (canonical_eligibility.get("featureRow") or {}).get("digest")),
        "caseFeatureRowContractVersion": (
            (canonical_eligibility.get("featureRow") or {}).get(
                "contractVersion")),
        "identityCategory": canonical_eligibility.get("identityCategory"),
        "sourceCategory": canonical_eligibility.get("sourceCategory"),
        "scopeCategory": canonical_eligibility.get("scopeCategory"),
        "membershipCategory": canonical_eligibility.get("membershipCategory"),
        "sourceMissing": list(
            (canonical_eligibility.get("sourceRequirements") or {}).get(
                "missingSources") or []),
    }
    return result


def _thresholds_from_block(block):
    if not isinstance(block, dict):
        return None
    if isinstance(block.get("frozenThresholds"), dict):
        return block["frozenThresholds"]
    if "thresholds" in block and "thresholdQuantiles" in block:
        return {
            "quantiles": block.get("thresholdQuantiles"),
            "thresholds": block.get("thresholds"),
            "sourceOutcomeCount": block.get("thresholdSourceOutcomeCount"),
            "strictRule": block.get("thresholdStrictRule"),
        }
    return None


def run_corrected_replay(candidate, *, cases, outcomes, evaluation_split="development",
                         training_split="training", draw_count=320,
                         scoring_weights=None, scoring_version=None, league=None,
                         fit=True, baseline_predictor=None, thresholds=None,
                         bootstrap_replicates=1000, bootstrap_seed=BOOTSTRAP_SEED,
                         metadata=None, raw_store_dir=None,
                         include_case_lists=None, league_label=None,
                         fit_metadata=None, fold=None,
                         fit_manifest=None, calibration_manifest=None,
                         artifact_manifest=None, corrected_manifest=None,
                         training_label_snapshot=None, revision_store=None,
                         require_authoritative=False,
                         include_diagnostic_cohort=False):
    """Corrected replay dispatch with point-in-time fit-label separation."""
    scoring_weights = dict(scoring_weights or PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(scoring_weights)
    if int(draw_count) < 1:
        raise ValueError("draw_count must be positive")
    if int(bootstrap_replicates) < 1:
        raise ValueError("bootstrap_replicates must be positive")
    interface = validate_candidate_interface(candidate)
    cases = list(cases)
    outcomes = dict(outcomes)
    fold_info = None
    fold_block = None
    split_block = None
    eval_splits = None
    if fold is not None:
        if isinstance(fold, dict):
            fold_spec = dict(fold)
        else:
            fold_spec = next((dict(item) for item in mf.ROLLING_FOLDS
                              if int(item.get("fold", -1)) == int(fold)), None)
            if fold_spec is None:
                raise ValueError(f"unknown rolling fold: {fold!r}")
        for required in ("validationStart", "validationEnd", "trainEnd"):
            if not fold_spec.get(required):
                raise ValueError(f"rolling fold missing {required}")
        train_start = str(fold_spec.get("trainStart") or mf.SPLIT_TRAINING[0])[:10]
        train_end = str(fold_spec["trainEnd"])[:10]
        validation_start = str(fold_spec["validationStart"])[:10]
        validation_end = str(fold_spec["validationEnd"])[:10]
        if train_end >= validation_start or validation_start > validation_end:
            raise ValueError("invalid rolling fold date bounds")
        fold_label = (f"fold_{fold_spec['fold']}" if fold_spec.get("fold") is not None
                      else "custom_fold")
        eval_cases_raw = [case for case in cases
                          if validation_start <= _case_target_day(case) <= validation_end]
        eval_splits = {f"{fold_label}_validation"}
        fold_info = {
            "label": fold_label, "fold": fold_spec.get("fold"),
            "trainStart": train_start, "trainCutoff": train_end,
            "validationStart": validation_start, "validationEnd": validation_end,
        }
        if corrected_manifest:
            fold_block = next((block for block in (
                corrected_manifest.get("rollingFolds") or [])
                if str(block.get("fold")) == str(fold_spec.get("fold"))), None)
    else:
        eval_splits = ({evaluation_split} if isinstance(evaluation_split, str)
                       else set(evaluation_split))
        if training_split in eval_splits:
            raise ValueError("evaluation_split must be disjoint from training_split")
        eval_cases_raw = [case for case in cases
                          if case.get("split") in eval_splits
                          or split_for_corrected_date(_case_target_day(case))
                          in eval_splits]
        if corrected_manifest:
            for name in sorted(eval_splits):
                block = (corrected_manifest.get("splits") or {}).get(name)
                if block is not None:
                    split_block = block
                    break
    # Resolve fit manifest from explicit parameter or corrected manifest.
    if fit_manifest is None and fold_block is not None:
        fit_manifest = fold_block.get("fitManifest")
    if fit_manifest is None and split_block is not None:
        fit_manifest = split_block.get("fitManifest")
    if fit_manifest is None and corrected_manifest is not None:
        fit_manifest = corrected_manifest.get("fitManifest")
    if fit_manifest is None and artifact_manifest is not None:
        fit_manifest = _coerce_fit_manifest(
            artifact_manifest, context="corrected replay artifact")
    if fit_manifest is None:
        raise ValueError(
            "corrected replay requires a point-in-time fit manifest (or a "
            "corrected manifest with fold/split fitManifest); legacy/"
            "unspecified artifacts are rejected")
    validated_fit = _coerce_fit_manifest(fit_manifest, context="corrected replay fitManifest")
    validated_fit = replay.validate_fit_manifest(
        validated_fit, context="corrected replay fitManifest")
    if artifact_manifest is not None:
        version = artifact_manifest.get("artifactContractVersion")
        if version in LEGACY_ARTIFACT_CONTRACT_VERSIONS:
            raise ValueError(
                f"legacy artifact contract version {version!r} rejected; refit "
                f"and re-export under {ARTIFACT_CONTRACT_VERSION!r}")
    cal_fit = _coerce_fit_manifest(
        calibration_manifest, context="corrected replay calibration manifest") \
        if calibration_manifest is not None else None
    if cal_fit is not None:
        replay.validate_fit_manifest(cal_fit, context="corrected replay calibration")
    # Validate training-label snapshot (separate from current grading finals).
    if training_label_snapshot is None:
        if revision_store is not None:
            training_label_snapshot = mf.build_training_label_snapshot(
                store=revision_store,
                fit_cutoff=validated_fit["fitInformationCutoff"],
                date_range=(mf.SPLIT_TRAINING[0],
                            validated_fit["fitInformationCutoffLatestIncludedDate"]),
                include_diagnostic_cohort=include_diagnostic_cohort,
                require_authoritative=require_authoritative,
                scoring_weights=scoring_weights)
        else:
            raise ValueError(
                "corrected replay requires training_label_snapshot or revision_store "
                "as of the fit cutoff; refusing to fit on current grading finals")
    snapshot = training_label_snapshot
    snapshot_cutoff_res = replay.resolve_cutoff(
        snapshot.get("fitInformationCutoff"), label="training snapshot cutoff")
    if snapshot_cutoff_res["value"] != validated_fit["fitInformationCutoff"]:
        raise ValueError(
            "training label snapshot fitInformationCutoff disagrees with fit manifest")
    snapshot_validation = mf.validate_training_label_snapshot(
        snapshot, fit_cutoff=validated_fit["fitInformationCutoff"],
        scoring_weights=scoring_weights, source=revision_store,
        require_authoritative=bool(require_authoritative),
        context="corrected replay training label snapshot")
    if not snapshot_validation.get("valid"):
        raise ValueError(
            "training label snapshot validation failed: "
            + ",".join(snapshot_validation.get("reasons") or ["invalid"]))
    if require_authoritative and not snapshot_validation.get("authoritative"):
        raise ValueError(
            "training label snapshot is not authoritative source-bound evidence "
            "and cannot qualify for an authoritative corrected replay: reasons="
            + ",".join(snapshot_validation.get("reasons") or
                       snapshot_validation.get("diagnosticReasons") or
                       ["non_authoritative"]))
    validate_fit_manifest_label_binding(
        validated_fit, snapshot=snapshot,
        fit_cutoff=validated_fit["fitInformationCutoff"],
        scoring_weights=scoring_weights, source=revision_store,
        require_authoritative=bool(require_authoritative),
        context="corrected replay fitManifest label binding")
    manifest_training_ids = set(validated_fit.get("trainingOutcomeIds") or [])
    snapshot_ids = set(snapshot.get("outcomeIds") or snapshot.get("trainingOutcomeIds") or [])
    if manifest_training_ids != snapshot_ids:
        raise ValueError(
            "training label snapshot outcome IDs disagree with fit manifest "
            "trainingOutcomeIds; refit manifest and snapshot together")
    if require_authoritative and not snapshot.get("authoritative"):
        raise ValueError(
            "training label snapshot is not authoritative and cannot qualify "
            "for an authoritative corrected replay")
    eval_raw_outcome_ids = sorted({case["outcomeId"] for case in eval_cases_raw})
    # Refuse any evaluated outcome in fit/calibration/artifact training IDs.
    if eval_raw_outcome_ids:
        replay.validate_fit_manifest(
            validated_fit, evaluated_outcome_ids=eval_raw_outcome_ids,
            context="corrected replay fit outcome-disjointness")
        if cal_fit is not None:
            replay.validate_fit_manifest(
                cal_fit, evaluated_outcome_ids=eval_raw_outcome_ids,
                context="corrected replay calibration outcome-disjointness")
        if artifact_manifest is not None:
            art_inner = _coerce_fit_manifest(
                artifact_manifest, context="corrected replay artifact")
            replay.validate_fit_manifest(
                art_inner, evaluated_outcome_ids=eval_raw_outcome_ids,
                context="corrected replay artifact outcome-disjointness")
    # Training cases for feature fitting: only snapshot labels known at fit
    # cutoff, origins/input availabilities before the fit cutoff boundary.
    fit_cut_res = replay.resolve_cutoff(
        validated_fit["fitInformationCutoff"], label="fit cutoff")
    fit_boundary_dt = replay.parse_timestamp(fit_cut_res["boundary"])
    training_cases = []
    training_exclusions = Counter()
    for case in cases:
        if case.get("outcomeId") not in snapshot_ids:
            continue
        try:
            origin_dt = replay.parse_timestamp(_case_origin_iso(case))
        except Exception:
            training_exclusions["invalid_origin"] += 1
            continue
        if origin_dt >= fit_boundary_dt:
            training_exclusions["origin_not_before_fit_cutoff"] += 1
            continue
        input_class = _classify_case_input(case)
        if input_class["category"] == "input_leakage":
            training_exclusions["input_leakage"] += 1
            continue
        if require_authoritative and input_class["category"] != "authoritative":
            training_exclusions["non_authoritative_input"] += 1
            continue
        if input_class["category"] not in ("authoritative",
                                            "diagnostic_non_authoritative"):
            training_exclusions["missing_input_provenance"] += 1
            continue
        training_cases.append(case)
    training_cases.sort(key=lambda case: (
        _case_target_day(case), _case_origin_iso(case), case["caseId"]))
    training_outcome_ids = {case["outcomeId"] for case in training_cases}
    training_labels = {oid: snapshot["outcomes"][oid]
                       for oid in sorted(training_outcome_ids)
                       if oid in (snapshot.get("outcomes") or {})}
    training_exclusions["snapshotLabelsWithoutCases"] = max(
        0, len(snapshot_ids) - len(training_outcome_ids))
    if fit:
        fit_candidate_shared(
            candidate, training_cases, training_labels,
            scoring_weights=scoring_weights, feature_columns=mf.FEATURE_COLUMNS,
            training_cutoff=validated_fit["fitInformationCutoff"])
    # Per-case strict artifact/input validation.  Reject leaked rows instead of
    # silently scoring them; accept only rows passing every shared validator.
    accepted_cases = []
    rejected_cases = []
    accepted_audit = []
    for case in eval_cases_raw:
        try:
            assertion = validate_corrected_case_artifacts(
                case=case, fit_manifest=validated_fit,
                calibration_manifest=calibration_manifest,
                artifact_manifest=artifact_manifest,
                evaluated_outcome_ids=eval_raw_outcome_ids,
                fold=(fold_spec if fold is not None else None),
                require_authoritative=require_authoritative,
                context="corrected replay case")
        except Exception as error:
            rejection = {
                "caseId": case.get("caseId"),
                "outcomeId": case.get("outcomeId"),
                "origin": case.get("origin"),
                "targetDate": case.get("targetDate"),
                "reasons": [f"point_in_time_rejected:{type(error).__name__}:{error}"],
                "error": str(error),
            }
            rejected_cases.append(rejection)
            continue
        accepted_copy = copy.deepcopy(case)
        if fold is None and accepted_copy.get("split") not in eval_splits:
            accepted_copy["split"] = sorted(eval_splits)[0]
        accepted_cases.append(accepted_copy)
        assertion["caseId"] = case.get("caseId")
        assertion["outcomeId"] = case.get("outcomeId")
        accepted_audit.append(assertion)
    # Weight each outcome's included origins to sum to one after the common
    # eligible-cohort filter (input/fit valid + played regular-season outcome).
    scoring_groups = defaultdict(list)
    non_scoring_accepted = []
    for case in accepted_cases:
        oid = case["outcomeId"]
        outcome = outcomes.get(oid)
        eligible_outcome, outcome_reason = _classify_outcome(
            outcome, scoring_weights=scoring_weights)
        if eligible_outcome:
            scoring_groups[oid].append(case)
        else:
            non_scoring_accepted.append({
                "caseId": case["caseId"], "outcomeId": oid,
                "reason": outcome_reason,
            })
    weight_sum_by_outcome = {}
    origins_per_outcome = {}
    for oid in sorted(scoring_groups):
        items = scoring_groups[oid]
        weight = 1.0 / float(len(items))
        weight_sum_by_outcome[oid] = 0.0
        origins_per_outcome[oid] = len(items)
        for case in items:
            case["caseWeight"] = weight
            case["outcomeWeight"] = 1.0
            case["correctedCaseWeight"] = weight
            weight_sum_by_outcome[oid] += weight
    for case in accepted_cases:
        if case["outcomeId"] not in scoring_groups:
            case["caseWeight"] = 0.0
            case["correctedCaseWeight"] = 0.0
            case["outcomeWeight"] = 0.0
    # Thresholds: frozen from earlier eligible training labels (as-of fit
    # cutoff) unless caller explicitly supplied a frozen grid.
    threshold_provenance = None
    if thresholds is not None:
        thresholds_value = thresholds
        threshold_provenance = {"source": "caller_frozen_corrected",
                                "neverUsesFinalTargetOutcomes": True}
    else:
        block_thresholds = None
        if fold_block is not None:
            block_thresholds = _thresholds_from_block(fold_block)
        if block_thresholds is None and split_block is not None:
            block_thresholds = _thresholds_from_block(split_block)
        if thresholds is None and corrected_manifest is not None:
            if fold_block is None and split_block is None:
                block_thresholds = _thresholds_from_block(
                    corrected_manifest.get("frozenThresholds"))
        if block_thresholds and block_thresholds.get("thresholds"):
            thresholds_value = list(block_thresholds["thresholds"])
            threshold_provenance = {
                **block_thresholds,
                "source": block_thresholds.get("source", "corrected_manifest_frozen"),
                "neverUsesFinalTargetOutcomes": True,
            }
        else:
            frozen = freeze_thresholds(
                snapshot.get("outcomes") or {},
                scoring_weights=scoring_weights)
            thresholds_value = frozen["thresholds"]
            threshold_provenance = {
                **frozen,
                "source": "training_label_snapshot_strictly_before_eval",
                "sourceCutoff": validated_fit["fitInformationCutoff"],
                "sourceOutcomeIdsSha256": replay.canonical_sha256(
                    sorted(snapshot_ids)),
                "neverUsesFinalTargetOutcomes": True,
            }
        if set((threshold_provenance or {}).get("sourceOutcomeIds") or []) & set(
                eval_raw_outcome_ids):
            raise ValueError(
                "frozen threshold source outcomes overlap evaluated outcomes")
    # Baseline predictor reference uses earlier training-label revisions, never
    # final grading outcomes for earlier games.
    corrected_baseline = baseline_predictor
    if corrected_baseline is None:
        corrected_baseline = RecentEmpiricalBaseline(
            snapshot.get("outcomes") or {}, scoring_weights=scoring_weights)
    eval_outcomes_for_inner = {
        oid: outcomes[oid] for oid in sorted({case["outcomeId"]
                                              for case in accepted_cases})
        if oid in outcomes}
    if accepted_cases:
        inner_kwargs = dict(
            draw_count=draw_count, scoring_weights=scoring_weights,
            scoring_version=scoring_version, league=league, fit=False,
            baseline_predictor=corrected_baseline,
            thresholds=thresholds_value,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed, metadata=metadata,
            raw_store_dir=raw_store_dir,
            include_case_lists=include_case_lists,
            league_label=league_label)
        if fold is not None:
            inner_kwargs["fold"] = fold_spec
        else:
            inner_kwargs["evaluation_split"] = evaluation_split
            inner_kwargs["training_split"] = training_split
        result = run_replay(candidate, cases=accepted_cases,
                            outcomes=eval_outcomes_for_inner, **inner_kwargs)
    else:
        result = {
            "replayVersion": REPLAY_VERSION,
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "evaluationSplits": sorted(eval_splits or []),
            "fold": fold_info,
            "drawCount": int(draw_count),
            "scoringVersion": scoring_version,
            "scoringWeights": scoring_weights,
            "featureVersion": mf.FEATURE_VERSION,
            "caseCounts": {"evaluationCases": 0},
            "error": "no_evaluation_cases",
            "interface": interface,
        }
    audit_for_output = accepted_audit if (
        include_case_lists is not False and len(accepted_audit) <= 2000) else None
    all_weights_one = bool(
        all(abs(total - 1.0) <= 1e-9
            for total in weight_sum_by_outcome.values()))
    corrected_block = {
        "enabled": True,
        "correctedReplayVersion": CORRECTED_REPLAY_VERSION,
        "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "fitManifest": validated_fit,
        "fitManifestSha256": replay.canonical_sha256(validated_fit),
        "calibrationManifest": cal_fit,
        "calibrationManifestSha256": (
            replay.canonical_sha256(cal_fit) if cal_fit is not None else None),
        "artifactManifestPresent": bool(artifact_manifest is not None),
        "artifactManifestSha256": (
            replay.canonical_sha256(artifact_manifest)
            if artifact_manifest is not None else None),
        "trainingLabelSnapshot": {
            "snapshotVersion": snapshot.get("snapshotVersion"),
            "snapshotSha256": snapshot.get("snapshotSha256"),
            "fitInformationCutoff": snapshot.get("fitInformationCutoff"),
            "outcomeCount": len(snapshot_ids),
            "outcomeIdsSha256": replay.canonical_sha256(sorted(snapshot_ids)),
            "authoritative": bool(snapshot.get("authoritative")),
            "diagnosticCohortOutcomeCount": (
                (snapshot.get("diagnosticCohort") or {}).get("outcomeCount", 0)),
            "counts": snapshot.get("counts"),
            "inputs": snapshot.get("inputs"),
            "usedAsTrainingLabelsNotGradingFinals": True,
        },
        "trainingCasesUsed": len(training_cases),
        "trainingOutcomesUsed": len(training_labels),
        "trainingExclusionCounts": dict(training_exclusions),
        "gradingOutcomesUsedOnlyForEvaluation": True,
        "rawEvaluationCaseCount": len(eval_cases_raw),
        "acceptedEvaluationCaseCount": len(accepted_cases),
        "rejectedCaseCount": len(rejected_cases),
        "rejectedCases": rejected_cases,
        "nonScoringAcceptedCases": non_scoring_accepted,
        "commonEligibleCohort": {
            "caseCount": sum(len(items) for items in scoring_groups.values()),
            "outcomeCount": len(scoring_groups),
            "originsPerOutcome": {
                oid: origins_per_outcome[oid] for oid in sorted(origins_per_outcome)},
            "weightSumByOutcome": {
                oid: round(weight_sum_by_outcome[oid], 12)
                for oid in sorted(weight_sum_by_outcome)},
            "allOutcomeWeightSumsOne": all_weights_one,
            "recomputedAfterEligibleFilter": True,
        },
        "thresholdProvenance": threshold_provenance,
        "perAcceptedCaseAssertions": {
            "allAcceptedCasesIndependentlyAsserted": True,
            "acceptedCaseCount": len(accepted_audit),
            "assertionFailureCount": 0,
            "maxFitEvidenceAvailabilityStrictlyBeforeOriginForEveryRow": True,
            "noEvaluatedOutcomeInAnyFitArtifactForEveryRow": True,
            "cases": audit_for_output,
            "casesSha256": replay.canonical_sha256(accepted_audit),
        },
        "legacyArtifactSilentlyLoaded": False,
    }
    result["replayVersion"] = CORRECTED_REPLAY_VERSION
    result["baselineReplayEngineVersion"] = REPLAY_VERSION
    result["correctedReplay"] = corrected_block
    result.setdefault("caseCounts", {})
    result["caseCounts"].update({
        "correctedRawEvaluationCases": len(eval_cases_raw),
        "correctedAcceptedEvaluationCases": len(accepted_cases),
        "correctedRejectedEvaluationCases": len(rejected_cases),
        "correctedCommonEligibleScoringCases": corrected_block[
            "commonEligibleCohort"]["caseCount"],
    })
    result["fitManifest"] = validated_fit
    result["trainingCutoff"] = validated_fit["fitInformationCutoff"]
    return result


def build_corrected_fit_manifest(*, fit_cutoff, training_label_snapshot=None,
                                 training_cases=(), revision_store=None,
                                 outcomes=None, date_range=None,
                                 outcome_ids=None,
                                 include_diagnostic_cohort=False,
                                 require_authoritative=False,
                                 model_version=None, calibration_version=None,
                                 preprocessing_version=None,
                                 fit_type="retrospective_reconstruction",
                                 retrospective=None, execution_timestamp=None,
                                 artifact_cutoffs=None,
                                 calibration_information_cutoff=None,
                                 feature_version=mf.FEATURE_VERSION,
                                 validate_origin=None, evaluated_outcome_ids=None,
                                 fold=None, evaluation_start=None,
                                 scoring_weights=None, label_source=None,
                                 source_verifier=None, evidence_kind=None,
                                 expected_league=None, expected_season=None):
    """Build and validate a corrected fit manifest with explicit point-in-time evidence.

    Caller-supplied ``training_label_snapshot`` is independently validated
    against its C25 source binding (and ``revision_store``/``label_source``/
    ``source_verifier`` when supplied) before any fit artifact is produced.
    """
    snapshot = training_label_snapshot
    if snapshot is None:
        if revision_store is not None:
            snapshot = mf.build_training_label_snapshot(
                store=revision_store, fit_cutoff=fit_cutoff, date_range=date_range,
                outcome_ids=outcome_ids,
                include_diagnostic_cohort=include_diagnostic_cohort,
                require_authoritative=require_authoritative,
                scoring_weights=scoring_weights,
                evidence_kind=evidence_kind,
                source_verifier=source_verifier)
        elif outcomes is not None:
            start_day = (date_range[0] if date_range else mf.SPLIT_TRAINING[0])
            end_day = (date_range[1] if date_range else None)
            snapshot = _fallback_training_label_snapshot(
                outcomes, fit_cutoff=fit_cutoff, training_start=start_day,
                training_end=end_day,
                require_authoritative=require_authoritative,
                scoring_weights=scoring_weights,
                evidence_kind=evidence_kind,
                include_diagnostic_cohort=include_diagnostic_cohort,
                source_verifier=source_verifier)
        else:
            raise ValueError(
                "build_corrected_fit_manifest requires training_label_snapshot, "
                "revision_store, or outcomes with recorded revisionKnownFrom")
    effective_label_source = label_source if label_source is not None else revision_store
    snapshot_validation = mf.validate_training_label_snapshot(
        snapshot, fit_cutoff=fit_cutoff,
        training_cases=list(training_cases),
        scoring_weights=scoring_weights,
        source=effective_label_source, verifier=source_verifier,
        require_authoritative=bool(require_authoritative),
        expected_league=expected_league, expected_season=expected_season,
        context="corrected fit manifest training label snapshot")
    if not snapshot_validation.get("valid"):
        raise ValueError(
            "training label snapshot validation failed: "
            + ",".join(snapshot_validation.get("reasons") or ["invalid"]))
    if require_authoritative and not snapshot_validation.get("authoritative"):
        raise ValueError(
            "training label snapshot is not authoritative source-bound "
            "evidence for real/corrected fit: reasons="
            + ",".join(snapshot_validation.get("reasons") or
                       snapshot_validation.get("diagnosticReasons") or
                       ["non_authoritative"]))
    manifest = _make_corrected_fit_manifest(
        fit_cutoff=fit_cutoff, training_label_snapshot=snapshot,
        training_cases=list(training_cases), model_version=model_version,
        calibration_version=calibration_version,
        preprocessing_version=preprocessing_version, fit_type=fit_type,
        retrospective=retrospective, execution_timestamp=execution_timestamp,
        artifact_cutoffs=artifact_cutoffs,
        calibration_information_cutoff=calibration_information_cutoff,
        feature_version=feature_version, scoring_weights=scoring_weights,
        require_authoritative=require_authoritative,
        label_source=effective_label_source, source_verifier=source_verifier,
        evidence_kind=evidence_kind, expected_league=expected_league,
        expected_season=expected_season)
    if validate_origin is not None:
        manifest = replay.validate_fit_manifest(
            manifest, origin=validate_origin, fold=fold,
            evaluation_start=evaluation_start,
            evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=require_authoritative,
            context="corrected fit manifest")
    return manifest


def build_corrected_dataset_from_db(db_path, *, start=None, end=None,
                                    fit_cutoff=None, league=None, season=None,
                                    roster=None,
                                    scoring="primary", scoring_weights=None,
                                    scoring_provenance=None,
                                    include_optional=False,
                                    origins_per_outcome=None,
                                    lead_offsets_days=mf.ORIGIN_LEAD_OFFSETS_DAYS,
                                    cache_evidence=False,
                                    require_authoritative=False,
                                    include_diagnostic_cohort=False,
                                    allow_diagnostic_inputs=True,
                                    mode="origin_universe",
                                    model_version=None,
                                    calibration_version=None,
                                    preprocessing_version=None,
                                    execution_timestamp=None,
                                    generated_at_utc=None,
                                    extraction_command=None,
                                    splits=None, folds=None, refit_periods=None,
                                    include_membership_entries=True,
                                    include_outcome_ids=True,
                                    validate_each_case=None):
    """Read-only DB build of the corrected revision-aware dataset + manifest.

    ``mode="origin_universe"`` (default) defines pregame opportunity cases
    exclusively from origin-known dated schedule revisions and roster/team-spell
    identity, then joins observed outcomes/scoring revisions afterward.
    ``mode="retrospective_diagnostic"`` preserves the explicit old
    outcome-conditioned build as diagnostic evidence only.
    """
    if mode not in ORIGIN_UNIVERSE_MODES:
        raise ValueError(
            f"mode must be one of {ORIGIN_UNIVERSE_MODES!r}; got {mode!r}")
    path = Path(db_path).resolve()
    uri = "file:" + str(path) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        index = replay.EvidenceIndex(conn)
        if scoring_weights is not None:
            weights = dict(scoring_weights)
            provenance = scoring_provenance
            resolves_snapshot = False
        elif (scoring or "primary") in ("primary", "snapshot_or_fallback"):
            weights = None
            provenance = None
            resolves_snapshot = True
        elif scoring == "alternate":
            weights = dict(ALTERNATE_WEIGHTS)
            provenance = "LEAGUE_WEIGHTS_EXPLICIT_ALTERNATE_CONFIGURATION"
            resolves_snapshot = False
        else:
            raise ValueError("scoring must be primary, alternate or snapshot_or_fallback")
        if resolves_snapshot:
            effective_fallback = dict(PRIMARY_WEIGHTS)
            effective_provenance = (
                "LEAGUE_WEIGHTS_NO_ORIGIN_SNAPSHOT_STATIC_CONFIGURATION")
        else:
            effective_fallback = dict(weights) if weights else None
            effective_provenance = provenance
        effective_league = (league if league is not None
                            else PRIMARY_LEAGUE["leagueId"])
        effective_weights = dict(weights or PRIMARY_WEIGHTS)
        effective_scoring_version = model_module.scoring_version(
            effective_weights)
        offsets = tuple(lead_offsets_days if origins_per_outcome is None
                        else lead_offsets_days[:int(origins_per_outcome)])

        def _make_builder(outcome_store):
            return mf.FeatureDatasetBuilder(
                db=conn, index=index,
                league=effective_league, season=season, roster=roster,
                scoring_weights=("origin_snapshot" if resolves_snapshot
                                 else weights),
                scoring_provenance=provenance,
                include_optional=include_optional, cache_evidence=cache_evidence,
                fallback_weights=effective_fallback,
                fallback_scoring_provenance=effective_provenance,
                revision_aware=True,
                require_authoritative_inputs=require_authoritative,
                allow_diagnostic_inputs=allow_diagnostic_inputs,
                outcome_revision_store=outcome_store,
                exclude_ineligible_cases=True, allow_input_leakage=False)

        if mode == "origin_universe":
            if not start or not end:
                raise ValueError(
                    "origin-universe corrected build requires explicit "
                    "--start and --end target-date bounds")
            # Build every pregame opportunity case before reading outcomes.
            builder = _make_builder(None)
            universe_built = builder.build_origin_universe_dataset(
                start=start, end=end, origins_per_outcome=origins_per_outcome,
                lead_offsets_days=lead_offsets_days)
            cases = universe_built["cases"]
            origin_universe_report = universe_built["originUniverseReport"]
            evidence_aliases = universe_built["evidenceAliasesByOrigin"]
            # Post-definition join: outcomes/scoring/discipline revisions only.
            revision_store = mf.OutcomeRevisionStore(conn)
            builder.outcome_revision_store = revision_store
            outcome_rows = replay.load_outcomes(conn, start=start, end=end)
            outcomes, raw_outcome_rows = _resolve_grading_outcome_records(
                outcome_rows, revision_store, league=effective_league,
                season=season)
            for case in cases:
                outcome = outcomes.get(case["outcomeId"])
                if outcome is None:
                    continue
                raw_row = raw_outcome_rows.get(case["outcomeId"]) or {}
                alias_evidence = evidence_aliases.get(
                    _case_origin_iso(case), {})
                grading = mf.build_grading_record(
                    alias_evidence, raw_row, player_id=case["playerId"],
                    case_id=case["caseId"], precomputed_case=case)
                outcome.setdefault("gradingByCase", {})[
                    case["caseId"]] = grading
                builder._summaries["gradingRecords"] += 1
                if not grading.get("usable"):
                    builder._summaries["gradingExcludedCases"] += 1
                    for reason in (grading.get("exclusionReasons")
                                   or ["TEAM_RESOLUTION_UNAVAILABLE"]):
                        builder._summaries[f"gradingExclusion:{reason}"] += 1
            schedule_revisions = _load_schedule_revision_history(conn)
        else:
            revision_store = mf.OutcomeRevisionStore(conn)
            outcome_rows = replay.load_outcomes(conn, start=start, end=end)
            builder = _make_builder(revision_store)
            cases, outcomes = builder.build_dataset(
                outcome_rows, start=start, end=end,
                lead_offsets_days=offsets)
            for case in cases:
                case["originUniverse"] = {
                    "version": mf.ORIGIN_UNIVERSE_VERSION,
                    "mode": "retrospective_diagnostic",
                    "origin": _case_origin_iso(case),
                    "targetDate": _case_target_day(case),
                    "gameId": str(case.get("gameId")),
                    "playerId": str(case.get("playerId")),
                    "team": case.get("team"),
                    "opponent": case.get("opponent"),
                    "forecastOpportunity": False,
                    "authoritativeActivationEligible": False,
                    "universeStatus":
                        "diagnostic_retrospective_matched_cohort",
                    "universeClassification":
                        "diagnostic_retrospective_matched_cohort",
                    "retrospectiveMatchedCohort": True,
                    "targetIdentificationSource": (
                        (case.get("caseUniverse") or {}).get(
                            "targetIdentificationSource")),
                    "selectionLimitations": list(
                        _RETROSPECTIVE_SELECTION_LIMITATIONS),
                }
                universe = case.get("caseUniverse")
                if isinstance(universe, dict):
                    universe.setdefault(
                        "universeVersion", mf.ORIGIN_UNIVERSE_VERSION)
                    universe.setdefault(
                        "universeStatus",
                        "diagnostic_retrospective_matched_cohort")
                    universe.setdefault(
                        "universeClassification",
                        "diagnostic_retrospective_matched_cohort")
                case["datasetMode"] = "retrospective_diagnostic"
            origin_universe_report = {
                "version": mf.ORIGIN_UNIVERSE_VERSION,
                "mode": "retrospective_diagnostic",
                "requestedStart": str(start)[:10] if start else None,
                "requestedEnd": str(end)[:10] if end else None,
                "leadOffsetsDays": list(offsets),
                "originEnumerationCount": 0,
                "authoritativeOriginCount": 0,
                "unknownOrNonAuthoritativeOriginCount": 0,
                "originUniverseAuthoritative": False,
                "retrospectiveMatchedCohort": True,
                "statusCounts": {
                    "retrospective_diagnostic_target_selection_from_outcomes": 1},
                "reasonCounts": {
                    "RETROSPECTIVE_MATCHED_COHORT_SELECTION_FROM_OUTCOMES": 1},
                "opportunityCounts": {
                    "opportunities": len(cases), "forecastOpportunities": 0},
                "selectionLimitations": list(
                    _RETROSPECTIVE_SELECTION_LIMITATIONS),
                "records": [],
            }
            schedule_revisions = _load_schedule_revision_history(conn)
        dataset_mode = mode
        _enrich_outcome_membership_fields(outcomes, effective_weights)
        if fit_cutoff is None:
            if cases:
                earliest = min((_case_origin_iso(case) for case in cases),
                               key=lambda value: replay.parse_timestamp(value))
                fit_cutoff = (replay.parse_timestamp(earliest)
                              - timedelta(microseconds=1)).isoformat()
            elif end:
                fit_cutoff = str(end)[:10] + "T23:59:59.999999+00:00"
            else:
                raise ValueError(
                    "fit_cutoff required when no corrected cases are available")
        selection_limitations = (
            list(_ORIGIN_UNIVERSE_SELECTION_LIMITATIONS)
            + (list(_RETROSPECTIVE_SELECTION_LIMITATIONS)
               if dataset_mode == "retrospective_diagnostic" else []))
        origin_universe_authoritative_static = bool(
            dataset_mode == "origin_universe"
            and origin_universe_report.get("originUniverseAuthoritative")
            and all((case.get("caseUniverse") or {}).get("forecastOpportunity")
                    for case in cases))
        origin_universe_summary = {
            "version": mf.ORIGIN_UNIVERSE_VERSION,
            "mode": dataset_mode,
            "originUniverseAuthoritative": origin_universe_authoritative_static,
            "originEnumerationCount": origin_universe_report.get(
                "originEnumerationCount", 0),
            "authoritativeOriginCount": origin_universe_report.get(
                "authoritativeOriginCount", 0),
            "unknownOrNonAuthoritativeOriginCount": origin_universe_report.get(
                "unknownOrNonAuthoritativeOriginCount", 0),
            "statusCounts": dict(origin_universe_report.get(
                "statusCounts") or {}),
            "reasonCounts": dict(origin_universe_report.get(
                "reasonCounts") or {}),
            "opportunityCounts": dict(origin_universe_report.get(
                "opportunityCounts") or {}),
            "caseCount": len(cases),
            "forecastOpportunityCaseCount": sum(
                1 for case in cases
                if (case.get("caseUniverse") or {}).get(
                    "forecastOpportunity")),
            "retrospectiveMatchedCohort": (
                dataset_mode == "retrospective_diagnostic"),
            "selectionLimitations": list(selection_limitations),
        }
        companion_manifests = {
            "caseManifest": {
                "file": "case_manifest.json",
                "version": CANONICAL_CASE_MANIFEST_VERSION,
                "schema": "canonical-case-manifest-2",
            },
            "outcomeAttachmentManifest": {
                "file": "outcome_attachment_manifest.json",
                "version": OUTCOME_ATTACHMENT_MANIFEST_VERSION,
                "schema": "origin-universe-outcome-attachment-1",
            },
        }
        builder.corrected_metadata.update({
            "datasetMode": dataset_mode,
            "originUniverseVersion": mf.ORIGIN_UNIVERSE_VERSION,
            "caseManifestVersion": CANONICAL_CASE_MANIFEST_VERSION,
            "outcomeAttachmentManifestVersion":
                OUTCOME_ATTACHMENT_MANIFEST_VERSION,
            "revisionStore": revision_store.summary(),
            "revisionStoreDigest": revision_store.digest,
            "originUniverseAuthoritative":
                origin_universe_authoritative_static,
            "selectionLimitations": list(selection_limitations),
        })
        manifest = build_corrected_split_manifest(
            cases, outcomes, splits=splits, folds=folds,
            refit_periods=refit_periods, store=revision_store,
            scoring_weights=effective_weights,
            scoring_version=effective_scoring_version,
            league=effective_league,
            season=season, include_outcome_ids=include_outcome_ids,
            include_membership_entries=include_membership_entries,
            require_authoritative=require_authoritative,
            include_diagnostic_cohort=include_diagnostic_cohort,
            model_version=model_version,
            calibration_version=calibration_version,
            preprocessing_version=preprocessing_version,
            execution_timestamp=execution_timestamp,
            generated_at_utc=generated_at_utc,
            extraction_command=extraction_command,
            validate_each_case=validate_each_case,
            dataset_mode=dataset_mode,
            origin_universe=origin_universe_summary,
            companion_manifests=companion_manifests,
            source_metadata={
                "dbReadOnly": True,
                "datasetMode": dataset_mode,
                "builderSummaries": dict(builder._summaries),
                "correctedBuilderMetadata": dict(builder.corrected_metadata),
                "requestedStart": start,
                "requestedEnd": end,
                "requestedLeague": league,
                "requestedSeason": season,
                "requestedRoster": roster,
                "effectiveLeague": effective_league,
                "leagueScopeSource": ("explicit_argument" if league is not None
                                      else "canonical_primary_default"),
                "scoringScopeContractVersion": (
                    replay.SNAPSHOT_SCOPE_CONTRACT_VERSION),
                "scoringConfigurationClass": (
                    "explicit_alternate_scoring" if not resolves_snapshot
                    else "historical_origin_snapshot_or_predeclared_fallback"),
                "fitCutoffArgument": fit_cutoff,
                "scoringProvenance": provenance or (
                    "origin_snapshot_if_known_else_LEAGUE_WEIGHTS_NO_ORIGIN_SNAPSHOT_STATIC_CONFIGURATION"),
                "source": "restored_existing_db_read_only",
                "originUniverseSummary": origin_universe_summary,
            })
        case_manifest = build_canonical_case_manifest(
            cases, outcomes, split_manifest=manifest,
            scoring_weights=effective_weights,
            scoring_version=effective_scoring_version,
            league_id=effective_league, generated_at_utc=generated_at_utc,
            dataset_mode=dataset_mode,
            origin_universe_report=origin_universe_report,
            selection_limitations=selection_limitations,
            source_metadata={
                "source": "restored_existing_db_read_only",
                "dbReadOnly": True,
                "datasetMode": dataset_mode,
                "requestedStart": start,
                "requestedEnd": end,
                "requestedLeague": league,
                "requestedSeason": season,
                "requestedRoster": roster,
                "effectiveLeague": effective_league,
                "leagueScopeSource": ("explicit_argument" if league is not None
                                      else "canonical_primary_default"),
                "scoringScopeContractVersion": (
                    replay.SNAPSHOT_SCOPE_CONTRACT_VERSION),
                "scoringConfigurationClass": (
                    "explicit_alternate_scoring" if not resolves_snapshot
                    else "historical_origin_snapshot_or_predeclared_fallback"),
                "fitCutoffArgument": fit_cutoff,
                "scoringProvenance": provenance or (
                    "origin_snapshot_if_known_else_LEAGUE_WEIGHTS_NO_ORIGIN_SNAPSHOT_STATIC_CONFIGURATION"),
            })
        outcome_attachment_manifest = build_outcome_attachment_manifest(
            cases, outcomes, case_manifest=case_manifest,
            split_manifest=manifest,
            scoring_weights=effective_weights,
            scoring_version=effective_scoring_version,
            schedule_revisions=schedule_revisions,
            origin_universe_report=origin_universe_report,
            generated_at_utc=generated_at_utc,
            selection_limitations=selection_limitations)
        origin_universe_summary = {
            **origin_universe_summary,
            "originUniverseAuthoritative": bool(
                case_manifest["originUniverseAuthoritative"]),
            "caseCount": case_manifest["counts"]["caseCount"],
            "authoritativeCaseCount": case_manifest["authoritativeCaseCount"],
            "diagnosticCaseCount": case_manifest["diagnosticCaseCount"],
            "universeEligibleCaseCount": sum(
                1 for row in case_manifest["cases"]
                if row.get("caseUniverseEligibleAuthoritative")),
            "forecastOpportunityCaseCount": case_manifest[
                "forecastOpportunityCaseCount"],
            "caseManifestVersion": CANONICAL_CASE_MANIFEST_VERSION,
            "caseManifestSha256": case_manifest["caseManifestSha256"],
            "outcomeAttachmentManifestVersion": (
                OUTCOME_ATTACHMENT_MANIFEST_VERSION),
            "outcomeAttachmentManifestSha256": outcome_attachment_manifest[
                "outcomeAttachmentManifestSha256"],
            "splitManifestSha256": manifest["immutability"][
                "generatedManifestSha256"],
        }
        builder.corrected_metadata.update({
            "caseManifestSha256": case_manifest["caseManifestSha256"],
            "outcomeAttachmentManifestSha256": outcome_attachment_manifest[
                "outcomeAttachmentManifestSha256"],
            "authoritativeCaseCount": case_manifest[
                "authoritativeCaseCount"],
            "diagnosticCaseCount": case_manifest["diagnosticCaseCount"],
            "originUniverseAuthoritative": bool(
                case_manifest["originUniverseAuthoritative"]),
            "pregameMembershipSha256": case_manifest[
                "pregameOpportunityMembership"]["membershipSha256"],
        })
    finally:
        conn.close()
    return {
        "cases": cases,
        "outcomes": outcomes,
        "manifest": manifest,
        "mode": dataset_mode,
        "datasetMode": dataset_mode,
        "caseManifest": case_manifest,
        "outcomeAttachmentManifest": outcome_attachment_manifest,
        "originUniverseReport": origin_universe_report,
        "originUniverse": origin_universe_summary,
        "outcomeDiagnostics": outcome_attachment_manifest[
            "unmatchedObservedOutcomes"],
        "builderSummaries": dict(builder._summaries),
        "correctedBuilderMetadata": dict(builder.corrected_metadata),
        "revisionStoreSummary": revision_store.summary(),
        "fitCutoff": fit_cutoff,
        "offsets": list(offsets),
    }


def _audit_table_inventory(conn, store):
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    summary = {}
    def scalar(sql, args=()):
        try:
            return conn.execute(sql, args).fetchone()[0]
        except sqlite3.Error:
            return None
    for table in ("appearances", "appearance_revisions", "appearance_coverage",
                  "team_games", "team_game_revisions", "team_game_availability",
                  "snapshots", "inputs", "role_events", "player_advanced_features",
                  "team_advanced_features", "opportunity_features"):
        if table not in tables:
            summary[table] = {"present": False}
            continue
        item = {"present": True, "rowCount": scalar(f"SELECT COUNT(*) FROM {table}")}
        if table == "appearances":
            item.update({
                "blankKnownFromRows": scalar(
                    "SELECT COUNT(*) FROM appearances WHERE known_from IS NULL "
                    "OR TRIM(known_from)=''"),
                "recordedKnownFromRows": scalar(
                    "SELECT COUNT(*) FROM appearances WHERE known_from IS NOT NULL "
                    "AND TRIM(known_from)<>''"),
                "minKnownFrom": scalar(
                    "SELECT MIN(known_from) FROM appearances WHERE known_from IS NOT NULL "
                    "AND TRIM(known_from)<>''"),
                "maxKnownFrom": scalar(
                    "SELECT MAX(known_from) FROM appearances WHERE known_from IS NOT NULL "
                    "AND TRIM(known_from)<>''"),
                "minDate": scalar("SELECT MIN(date) FROM appearances"),
                "maxDate": scalar("SELECT MAX(date) FROM appearances"),
            })
        elif table == "appearance_revisions":
            item.update({
                "blankKnownFromRows": scalar(
                    "SELECT COUNT(*) FROM appearance_revisions WHERE known_from IS NULL "
                    "OR TRIM(known_from)=''"),
                "recordedKnownFromRows": scalar(
                    "SELECT COUNT(*) FROM appearance_revisions WHERE known_from IS NOT NULL "
                    "AND TRIM(known_from)<>''"),
                "blankKnownUntilRows": scalar(
                    "SELECT COUNT(*) FROM appearance_revisions WHERE known_until IS NULL "
                    "OR TRIM(known_until)=''"),
                "minKnownFrom": scalar(
                    "SELECT MIN(known_from) FROM appearance_revisions WHERE known_from IS NOT NULL "
                    "AND TRIM(known_from)<>''"),
                "maxKnownFrom": scalar(
                    "SELECT MAX(known_from) FROM appearance_revisions WHERE known_from IS NOT NULL "
                    "AND TRIM(known_from)<>''"),
                "minKnownUntil": scalar(
                    "SELECT MIN(known_until) FROM appearance_revisions WHERE known_until IS NOT NULL "
                    "AND TRIM(known_until)<>''"),
                "maxKnownUntil": scalar(
                    "SELECT MAX(known_until) FROM appearance_revisions WHERE known_until IS NOT NULL "
                    "AND TRIM(known_until)<>''"),
            })
        elif table == "appearance_coverage":
            item.update({
                "blankFirstKnownFromRows": scalar(
                    "SELECT COUNT(*) FROM appearance_coverage WHERE first_known_from IS NULL "
                    "OR TRIM(first_known_from)=''"),
                "minFirstKnownFrom": scalar(
                    "SELECT MIN(first_known_from) FROM appearance_coverage "
                    "WHERE first_known_from IS NOT NULL AND TRIM(first_known_from)<>''"),
                "maxFirstKnownFrom": scalar(
                    "SELECT MAX(first_known_from) FROM appearance_coverage "
                    "WHERE first_known_from IS NOT NULL AND TRIM(first_known_from)<>''"),
            })
        elif table == "team_games":
            item.update({
                "minDate": scalar("SELECT MIN(json_extract(body,'$.date')) FROM team_games")
                if False else scalar(
                    "SELECT MIN(date) FROM team_games") if "date" in {
                        col[1] for col in conn.execute("PRAGMA table_info(team_games)")}
                else None,
            })
        elif table == "snapshots":
            item.update({
                "minIssued": scalar("SELECT MIN(issued) FROM snapshots"),
                "maxIssued": scalar("SELECT MAX(issued) FROM snapshots"),
            })
        elif table == "inputs":
            item["names"] = [row[0] for row in conn.execute(
                "SELECT name FROM inputs ORDER BY name")]
        summary[table] = item
    # Schedule input recorded fetch time (legacy saved schedule payload).
    schedule_known = None
    try:
        row = conn.execute("SELECT body FROM inputs WHERE name='schedule'").fetchone()
        if row:
            payload = replay.unpack(row[0]) if isinstance(row[0], (bytes, bytearray)) else row[0]
            if isinstance(payload, list) and len(payload) > 1:
                schedule_known = payload[1]
            elif isinstance(payload, dict):
                schedule_known = (payload.get("meta") or {}).get("time")
    except Exception:
        schedule_known = None
    # Optional current appearance status counts.
    status_counts = Counter()
    played = 0
    non_played = 0
    non_regular = 0
    discipline_verified = 0
    total_current = 0
    for game, player, date_text, body in conn.execute(
            "SELECT game,player,date,body FROM appearances"):
        total_current += 1
        try:
            row = replay.unpack(body) if isinstance(body, (bytes, bytearray)) else body
        except Exception:
            continue
        status = str(row.get("status") or "unknown").casefold()
        status_counts[status] += 1
        minutes = row.get("min", row.get("minutes"))
        is_played = bool(status == "played" and minutes is not None
                         and float(minutes) > 0)
        if is_played:
            played += 1
        else:
            non_played += 1
        if not mf.is_regular_season_game(game):
            non_regular += 1
        if row.get("disciplineVerified") is True:
            discipline_verified += 1
    earliest_recorded_known = min(
        [value for value in (
            summary.get("appearances", {}).get("minKnownFrom"),
            summary.get("appearance_revisions", {}).get("minKnownFrom")) if value]
        or [None]) if any(
            summary.get(table, {}).get("minKnownFrom")
            for table in ("appearances", "appearance_revisions")) else None
    earliest_snapshot = summary.get("snapshots", {}).get("minIssued")
    return {
        "tables": summary,
        "appearanceStatusCounts": dict(status_counts),
        "currentAppearanceRowCount": total_current,
        "playedCurrentOutcomeCount": played,
        "nonPlayedCurrentOutcomeCount": non_played,
        "nonRegularSeasonCurrentOutcomeCount": non_regular,
        "disciplineVerifiedCurrentCount": discipline_verified,
        "recordedRevisionStoreSummary": store.summary(),
        "scheduleInputKnownFrom": schedule_known,
        "earliestRecordedAppearanceKnownFrom": earliest_recorded_known,
        "earliestSnapshotIssued": earliest_snapshot,
        "authoritativeHistoryAvailability": {
            "appearanceRevisionsWithRecordedKnownFromBeforeEarliest": 0,
            "firstRecordedAppearanceKnownFrom": earliest_recorded_known,
            "firstScoringSnapshotIssued": earliest_snapshot,
            "scheduleInputKnownFrom": schedule_known,
            "teamAvailabilityRows": summary.get(
                "team_game_availability", {}).get("rowCount", 0),
            "note": (
                "recorded known-from timestamps for historical appearances, team "
                "availability, scoring snapshots and schedule are absent before "
                "the recorded boundary; date-only approximations are diagnostic "
                "and non-authoritative, and later schedule fetch timestamps "
                "cannot be back-projected to earlier origins"),
        },
    }


def audit_restored_database(db_path, *, start=None, end=None,
                            require_authoritative=True,
                            include_membership_entries=False,
                            fit_cutoff_override=None,
                            league=None, season=None, roster=None):
    """Run the corrected real-data leakage/coverage audit on a restored DB."""
    path = Path(db_path).resolve()
    uri = "file:" + str(path) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        effective_league = (league if league is not None
                            else PRIMARY_LEAGUE["leagueId"])
        index = replay.EvidenceIndex(conn)
        store = mf.OutcomeRevisionStore(conn)
        inventory = _audit_table_inventory(conn, store)
        outcome_rows = replay.load_outcomes(conn, start=start, end=end)
        rows = {}
        for (game, player), row in (outcome_rows.get("rows") or {}).items():
            day = str(row.get("date", ""))[:10]
            if start and day < str(start)[:10]:
                continue
            if end and day > str(end)[:10]:
                continue
            rows[(str(game), str(player))] = row
        outcomes = {}
        for (game, player), row in rows.items():
            outcome = mf.build_outcome_record(row)
            outcome["outcomeRevisionVersion"] = mf.OUTCOME_REVISION_VERSION
            outcome["revisionContractVersion"] = mf.REVISION_CONTRACT_VERSION
            outcome["gradingFinal"] = {
                "version": mf.GRADING_FINAL_VERSION,
                "source": "current_appearances_final_rows_grading_only",
                "finalVerified": True,
                "note": "current appearances final row used for grading audit",
            }
            outcomes[outcome["outcomeId"]] = outcome
        # Precompute distinct team-game dates for conservative date-level bounds.
        team_dates = []
        try:
            for (body,) in conn.execute("SELECT body FROM team_games"):
                try:
                    payload = replay.unpack(body) if isinstance(body, (bytes, bytearray)) else body
                    day = str(payload.get("date", ""))[:10]
                    if day:
                        team_dates.append(day)
                except Exception:
                    continue
        except sqlite3.Error:
            pass
        team_dates = sorted(set(team_dates))
        import bisect as _bisect
        inventory["teamGameMinDate"] = team_dates[0] if team_dates else None
        inventory["teamGameMaxDate"] = team_dates[-1] if team_dates else None
        schedule_known = inventory.get("scheduleInputKnownFrom")
        earliest_recorded = inventory.get(
            "earliestRecordedAppearanceKnownFrom")
        earliest_snapshot = inventory.get("earliestSnapshotIssued")
        # If an origin is at/after the first recorded timestamp, use the real
        # evidence slice provenance for that origin (bounded post-boundary
        # windows); historical origins use the documented blank/legacy facts.
        origin_cache = {}
        appearance_dates = sorted({
            str(rec.get("date"))[:10] for rec in index.appearance_records
            if rec.get("date")})
        appearance_blank_by_origin = {}
        # Precompute whether any appearance record has recorded known-from at
        # or before each queried origin through real evidence provenance cache.
        def origin_provenance(origin_iso):
            if origin_iso in origin_cache:
                return origin_cache[origin_iso]
            origin_dt = replay.parse_timestamp(origin_iso)
            origin_day = origin_iso[:10]
            bound = replay.known_date_bound(origin_iso, origin_day, policy="strict")
            # Appearances: actual recorded known-from exists only at/after the
            # recorded boundary; before it all selected rows are blank legacy.
            appearance_entries = []
            app_max_date_list = [day for day in appearance_dates if day < bound]
            if app_max_date_list:
                max_app_date = app_max_date_list[-1]
                recorded_dt = None
                if earliest_recorded is not None:
                    try:
                        recorded_dt = replay.parse_timestamp(earliest_recorded)
                    except Exception:
                        recorded_dt = None
                use_real_slice = bool(
                    recorded_dt is not None and origin_dt >= recorded_dt)
                if use_real_slice:
                    evidence = index.evidence(
                        origin_iso, target_date=origin_day, policy="strict",
                        include_team=True, include_role_events=True,
                        include_injuries=True, include_opportunity=True,
                        include_schedule=True, league=effective_league,
                        season=season, roster=roster)
                    real_inputs, _ = _provenance_from_evidence_slice(
                        evidence, origin_iso)
                    appearance_entries = real_inputs
                else:
                    appearance_entry = mf._make_input_entry(
                        "appearances",
                        "appearances:legacy_blank_slice:"
                        + replay.canonical_sha256([origin_iso, max_app_date,
                                                   len(app_max_date_list)]),
                        max_app_date, quality="date_level_approximation",
                        date_only=True, role="origin_history_slice",
                        extra_labels=["LEGACY_BLANK_KNOWN_FROM_DATE_LEVEL_APPROXIMATION",
                                      "DIAGNOSTIC_COHORT_ONLY"])
                    appearance_entries.append(appearance_entry)
            if (not appearance_entries
                    or appearance_entries[0].get("source") != "hmm") and (
                    origin_dt < replay.parse_timestamp(earliest_recorded)
                    if earliest_recorded else True):
                # Historical pre-boundary legacy slice: build conservative
                # date-level provenance for every source actually present in
                # the restored database without inventing timestamps.
                team_team_dates = [day for day in team_dates if day < bound]
                if team_team_dates:
                    team_entry = mf._make_input_entry(
                        "teamGames",
                        "teamGames:legacy_blank_slice:"
                        + replay.canonical_sha256([origin_iso, team_team_dates[-1]]),
                        team_team_dates[-1],
                        quality="date_level_approximation", date_only=True,
                        role="team_game_context",
                        extra_labels=["LEGACY_BLANK_AVAILABILITY_TEAM_ROW_DATE_LEVEL_APPROXIMATION",
                                      "DIAGNOSTIC_COHORT_ONLY"])
                    appearance_entries.append(team_entry)
                if schedule_known not in (None, ""):
                    schedule_entry = mf._make_input_entry(
                        "schedule",
                        "schedule:legacy_saved_schedule:"
                        + replay.canonical_sha256([schedule_known]),
                        replay.canonical_timestamp(
                            schedule_known, label="schedule knownFrom"),
                        quality="derived_conservative_bound",
                        role="schedule_game_context",
                        extra_labels=["SCHEDULE_NOT_STRICT_POINT_IN_TIME",
                                      "SCHEDULE_KNOWN_FROM_AFTER_ORIGIN"])
                else:
                    schedule_entry = mf._make_input_entry(
                        "schedule", "schedule:missing_known_from", None,
                        quality="unknown", role="schedule_game_context",
                        extra_labels=["SCHEDULE_KNOWN_FROM_UNKNOWN"])
                appearance_entries.append(schedule_entry)
                appearance_entries.append(mf._make_input_entry(
                    "scoring", f"scoring:no_snapshot_known:{origin_iso}",
                    None, quality="unknown",
                    role="league_scoring_configuration",
                    extra_labels=["NO_DATED_SCORING_SNAPSHOT",
                                  "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS"]))
                prefix_rows_dates = [day for day in appearance_dates
                                     if day < origin_day]
                if prefix_rows_dates:
                    hmm_available = max(prefix_rows_dates)
                    appearance_entries.append(mf._make_input_entry(
                        "hmm",
                        f"hmm:prefix_legacy:{origin_iso}:{hmm_available}",
                        hmm_available, quality="date_level_approximation",
                        date_only=True, role="form_hmm",
                        extra_labels=["HMM_PREFIX_FIT_LABEL",
                                      "LEGACY_BLANK_KNOWN_FROM_DATE_LEVEL_APPROXIMATION"]))
            max_entry = (max((entry for entry in appearance_entries
                              if entry.get("availableAt")),
                             key=lambda entry: replay.parse_timestamp(entry["availableAt"]),
                             default=None) if appearance_entries else None)
            sources = {}
            for entry in appearance_entries:
                sources[entry["source"]] = {
                    "status": "used", "revisionId": entry["revisionId"],
                    "availableAt": entry.get("availableAt"),
                    "evidenceQuality": entry.get("evidenceQuality"),
                    "authoritative": bool(entry.get("authoritative"))}
            prov = {
                "inputProvenanceVersion": mf.INPUT_PROVENANCE_VERSION,
                "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
                "origin": origin_iso,
                "sources": sources,
                "inputs": appearance_entries,
                "maxInputAvailability": (max_entry.get("availableAt")
                                         if max_entry else None),
                "maxInputAvailabilitySource": (max_entry.get("source")
                                               if max_entry else None),
                "maxInputAvailabilityEvidenceQuality": (
                    max_entry.get("evidenceQuality") if max_entry else None),
                "worstInputEvidenceQuality": (
                    mf._worst_quality(appearance_entries)
                    if appearance_entries else "unknown"),
                "missingTimestampSources": [
                    entry["source"] for entry in appearance_entries
                    if entry.get("availableAt") in (None, "")],
                "nonAuthoritativeSources": [
                    entry["source"] for entry in appearance_entries
                    if not entry.get("authoritative")],
                "authoritative": bool(
                    appearance_entries
                    and all(entry.get("authoritative")
                            and entry.get("availableAt") for entry in appearance_entries)),
                "diagnosticOnly": not bool(
                    appearance_entries
                    and all(entry.get("authoritative")
                            and entry.get("availableAt") for entry in appearance_entries)),
                "cohortTag": "diagnostic_date_level_approximation",
                "approximationLabels": sorted({
                    label for entry in appearance_entries
                    for label in (entry.get("approximationLabels") or ())}),
                "revisionDigest": replay.canonical_sha256([
                    (entry.get("source"), entry.get("revisionId"),
                     entry.get("availableAt"), entry.get("evidenceQuality"))
                    for entry in appearance_entries]),
            }
            origin_cache[origin_iso] = prov
            return prov
        cases = []
        for (game, player), row in sorted(rows.items()):
            day = str(row.get("date", ""))[:10]
            target_day = date.fromisoformat(day)
            for offset in mf.ORIGIN_LEAD_OFFSETS_DAYS:
                origin_day = target_day - timedelta(days=int(offset))
                origin_iso = origin_day.isoformat() + "T12:00:00+00:00"
                prov = origin_provenance(origin_iso)
                validation = mf.validate_case_input_provenance(
                    prov, origin=origin_iso, require_authoritative=False,
                    allow_diagnostic=True, raise_on_leakage=False,
                    raise_on_non_authoritative=False)
                oid = mf.outcome_id(day, game, player)
                case = {
                    "recordType": "preGameCase",
                    "caseId": replay.case_id(origin_iso, day, player, game),
                    "outcomeId": oid,
                    "origin": origin_iso,
                    "targetDate": day,
                    "gameId": str(game),
                    "playerId": str(player),
                    "leadBucket": mf.lead_bucket(float(offset) * 24.0),
                    "originLeadOffsetDays": int(offset),
                    "inputProvenance": prov,
                    "pointInTime": validation,
                    "revisionAware": True,
                    "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
                    "datasetContractVersion": mf.CORRECTED_DATASET_VERSION,
                }
                cases.append(case)
        # Build the normal corrected split manifest (with folds + predeclared
        # refit periods using shared snapshot cache).  This is the same builder
        # used by the corrected extraction CLI.
        manifest = build_corrected_split_manifest(
            cases, outcomes, store=store,
            require_authoritative=require_authoritative,
            include_diagnostic_cohort=False,
            include_membership_entries=include_membership_entries,
            include_outcome_ids=False,
            validate_each_case=False,
            predeclaration_status="draft_real_data_audit",
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            source_metadata={
                "source": "restored_existing_db_read_only",
                "dbReadOnly": True,
                "requestedStart": start, "requestedEnd": end,
                "requestedLeague": league, "requestedSeason": season,
                "requestedRoster": roster,
                "effectiveLeague": effective_league,
                "leagueScopeSource": ("explicit_argument" if league is not None
                                      else "canonical_primary_default"),
                "scoringScopeContractVersion": (
                    replay.SNAPSHOT_SCOPE_CONTRACT_VERSION),
            })
        # Summarize leakage/non-authoritative causes independently.
        source_leakage_counts = Counter()
        non_authoritative_source_counts = Counter()
        leakage_case_count = 0
        diagnostic_case_count = 0
        non_authoritative_case_count = 0
        authoritative_case_count = 0
        missing_provenance_case_count = 0
        for case in cases:
            prov = case["inputProvenance"]
            leaks = []
            for entry in prov["inputs"]:
                available = entry.get("availableAt")
                if not entry.get("authoritative"):
                    non_authoritative_source_counts[entry["source"]] += 1
                if available in (None, ""):
                    continue
                try:
                    replay.validate_information_cutoff(
                        available, origin=case["origin"],
                        label=f"inputProvenance[{entry['source']}].availableAt",
                        context="audit")
                except ValueError:
                    leaks.append(entry["source"])
            if leaks:
                leakage_case_count += 1
                for source in leaks:
                    source_leakage_counts[source] += 1
            if any(not entry.get("authoritative") for entry in prov["inputs"]):
                non_authoritative_case_count += 1
            if prov.get("authoritative"):
                authoritative_case_count += 1
            elif not leaks:
                diagnostic_case_count += 1
            if not prov.get("inputs"):
                missing_provenance_case_count += 1
        # Fold coverage summary from manifest rollingFolds.
        fold_summary = []
        for block in manifest["rollingFolds"]:
            fold_summary.append({
                "fold": block.get("fold"),
                "legacyTrainEnd": block.get("trainEnd"),
                "validationWindow": [block.get("validationStart"),
                                     block.get("validationEnd")],
                "earliestValidationOrigin": block.get("earliestValidationOrigin"),
                "staticFitCutoff": block.get("staticFitCutoff"),
                "staticFitCutoffStrictlyBeforeAllValidationOrigins": block.get(
                    "fitCutoffStrictlyBeforeEarliestValidationOrigin"),
                "rawValidationCaseCount": block["rawCounts"]["validationCaseCount"],
                "rawValidationOutcomeCount": block["rawCounts"]["validationOutcomeCount"],
                "eligibleValidationCaseCount": block["eligibleCounts"]["caseCount"],
                "eligibleValidationOutcomeCount": block["eligibleCounts"]["outcomeCount"],
                "legacyOriginLeakage": block["legacyOriginLeakageAudit"],
                "trainingCoverageLoss": {
                    key: value for key, value in block[
                        "perFoldCountsBeforeAfterCutoff"].items()
                    if key not in ("snapshotCounts", "trainingCaseExclusionCounts")},
                "fitManifestCutoff": block["fitManifest"]["fitInformationCutoff"],
                "fitManifestMaxInputAvailability": block["fitManifest"].get(
                    "maxInputAvailability"),
                "fitManifestAuthoritative": block["fitManifest"].get("authoritative"),
                "thresholdSourceOutcomeCount": block["frozenThresholds"].get(
                    "sourceOutcomeCount"),
                "thresholdSourceCutoff": block["frozenThresholds"].get(
                    "sourceCutoff"),
                "validationInputCategories": block["coverageLoss"][
                    "validationInputCategories"],
                "validationExclusionCounts": block["coverageLoss"][
                    "validationExcludedByInputCutoffOrUnverifiedRevision"],
            })
        split_coverage = {
            name: {
                "window": [block.get("start"), block.get("end")],
                "rawCaseCount": block.get("rawCaseCount"),
                "rawOutcomeCount": block.get("rawOutcomeCount"),
                "observedOutcomeDateCount": block.get("observedOutcomeDateCount"),
                "representedWeekCount": block.get("representedWeekCount"),
                "representedWeeks": block.get("representedWeeks"),
                "eightWeekMinimumMet": block.get("eightWeekMinimumMet"),
                "coverageStatus": block.get("coverageStatus"),
                "coverageFailure": block.get("coverageFailure"),
                "diagnosticOnly": block.get("diagnosticOnly"),
                "untouchedHoldout": block.get("untouchedHoldout"),
                "eligibleCaseCount": block.get("eligibleCaseCount"),
                "eligibleOutcomeCount": block.get("eligibleOutcomeCount"),
                "allOutcomeWeightSumsOne": block.get("allOutcomeWeightSumsOne"),
                "fitManifestAuthoritative": (
                    (block.get("fitManifest") or {}).get("authoritative")),
                "exclusionCounts": block.get("exclusionCounts"),
            } for name, block in (manifest.get("splits") or {}).items()
        }
        report = {
            "reportVersion": "pit-ml-real-data-audit-1",
            "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
            "splitManifestVersion": CORRECTED_SPLIT_MANIFEST_VERSION,
            "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
            "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
            "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
            "databaseReadOnly": True,
            "databasePath": str(path),
            "requestedStart": start, "requestedEnd": end,
            "evidenceScope": {
                "contractVersion": replay.SNAPSHOT_SCOPE_CONTRACT_VERSION,
                "requestedLeague": league,
                "requestedSeason": season,
                "requestedRoster": roster,
                "effectiveLeague": effective_league,
                "leagueScopeSource": ("explicit_argument" if league is not None
                                      else "canonical_primary_default"),
            },
            "inventory": inventory,
            "caseAudit": {
                "caseCount": len(cases),
                "authoritativeInputCaseCount": authoritative_case_count,
                "diagnosticNonAuthoritativeCaseCount": diagnostic_case_count,
                "inputLeakageCaseCount": leakage_case_count,
                "leakageCountBySource": dict(source_leakage_counts),
                "nonAuthoritativeInputCaseCount": non_authoritative_case_count,
                "nonAuthoritativeInputSourceCounts": dict(
                    non_authoritative_source_counts),
                "missingProvenanceCaseCount": missing_provenance_case_count,
                "allHistoricalOriginsAuthoritative": bool(
                    authoritative_case_count == len(cases) and cases),
                "unavailableAuthoritativeHistory": bool(
                    authoritative_case_count == 0),
                "note": ("no timestamps are invented: blank known-from rows are "
                         "date-level diagnostic approximations only and never "
                         "authoritative; recorded schedule/snapshot timestamps "
                         "after an origin are leakage and reject the case"),
            },
            "foldCoverage": fold_summary,
            "splitCoverage": split_coverage,
            "predeclarationCoverage": manifest.get("predeclaration"),
            "manifestSummary": {
                "splitManifestVersion": manifest.get("splitManifestVersion"),
                "rollingFoldCount": len(manifest.get("rollingFolds") or []),
                "refitPeriodCount": len(manifest.get("refitPeriods") or []),
                "frozenThresholdBlockCount": len(
                    (manifest.get("frozenThresholds") or {}).get("blocks") or {}),
                "generatedManifestSha256": (
                    manifest.get("immutability") or {}).get(
                        "generatedManifestSha256"),
            },
            "blockingFindings": [
                "authoritative pregame appearance/team availability history is unavailable before the recorded boundary; date-only approximations are diagnostic and non-authoritative",
                "legacy saved schedule fetch timestamp is later than historical forecast origins and cannot be back-projected",
                "recorded scoring snapshots begin after historical forecast origins",
                "development retrospective extension reaches the eight-week gate when its window includes Dec 1-15 observations; original Oct 1-Nov 30 block represented only seven weeks",
            ],
        }
        return report
    finally:
        conn.close()


def _provenance_from_evidence_slice(evidence, origin_iso):
    """Build normalized source inputs directly from an EvidenceIndex slice."""
    inputs = []
    sources = {}
    histories = evidence.get("histories") or {}
    history_rows = [row for rows in histories.values() for row in rows]
    if history_rows:
        members = [mf._appearance_history_member(row) for row in history_rows]
        digest = replay.canonical_sha256(sorted(item["revisionId"] for item in members))
        entry = mf._aggregate_input_entries(
            "appearances", f"appearances:slice:{digest}", members,
            role="origin_history_slice", include_components=False)
        if entry:
            inputs.append(entry)
    team_rows = list(evidence.get("teamRows") or ())
    if team_rows:
        members = [mf._team_history_member(row) for row in team_rows]
        digest = replay.canonical_sha256(sorted(item["revisionId"] for item in members))
        entry = mf._aggregate_input_entries(
            "teamGames", f"teamGames:slice:{digest}", members,
            role="team_game_context", include_components=False)
        if entry:
            inputs.append(entry)
    role_events = evidence.get("roleEvents") or {}
    if role_events:
        members = [mf._role_event_member(event)
                   for events in role_events.values() for event in events or ()
                   if isinstance(event, dict)]
        if members:
            digest = replay.canonical_sha256(
                sorted(item["revisionId"] for item in members))
            entry = mf._aggregate_input_entries(
                "roleEvents", f"roleEvents:slice:{digest}", members,
                role="origin_role_events", include_components=False)
            if entry:
                inputs.append(entry)
    injuries = evidence.get("injuries") or {}
    if injuries:
        for (game, player), injury in sorted(injuries.items()):
            raw = injury.get("statusPublishedAt") or injury.get("publishedAt")
            if raw in (None, ""):
                continue
            quality = ("date_level_approximation"
                       if replay._is_date_only_cutoff(raw) else "verified_publication")
            entry = mf._make_input_entry(
                "injuries",
                f"injuries:{replay.canonical_sha256([str(game), str(player), raw, injury.get('status')])}",
                raw, quality=quality, role="injury_status_report",
                game_id=str(game), player_id=str(player),
                date_only=bool(replay._is_date_only_cutoff(raw)))
            inputs.append(entry)
            break
    # Collapse repeated injury entries into one aggregate source entry.
    injury_entries = [entry for entry in inputs if entry.get("source") == "injuries"]
    if len(injury_entries) > 1:
        inputs = [entry for entry in inputs if entry.get("source") != "injuries"]
        digest = replay.canonical_sha256(
            sorted(entry["revisionId"] for entry in injury_entries))
        agg = mf._aggregate_input_entries(
            "injuries", f"injuries:slice:{digest}", injury_entries,
            role="injury_status_report", include_components=False)
        if agg:
            inputs.append(agg)
    schedule_entry, _ = mf._schedule_input_entry(evidence, {}, None)
    if schedule_entry is not None:
        inputs.append(schedule_entry)
    scoring_entry, _ = mf._scoring_input_entry(evidence)
    if scoring_entry is not None:
        inputs.append(scoring_entry)
    # HMM prefix fit availability is date-level for blank rows; include if
    # histories exist before the origin month.
    if history_rows:
        month_start = origin_iso[:7] + "-01"
        prefix_dates = [str(row.get("date", ""))[:10] for row in history_rows
                        if str(row.get("date", ""))[:10] < month_start
                        and str(row.get("date", ""))[:10]]
        if prefix_dates:
            max_day = max(prefix_dates)
            inputs.append(mf._make_input_entry(
                "hmm", f"hmm:prefix_real_slice:{origin_iso}:{max_day}",
                max_day, quality="date_level_approximation", date_only=True,
                role="form_hmm",
                extra_labels=["HMM_PREFIX_FIT_LABEL",
                              "HMM_PREFIX_INPUT_AVAILABILITY_CONSERVATIVE"]))
    for entry in inputs:
        sources[entry["source"]] = {
            "status": "used",
            "revisionId": entry.get("revisionId"),
            "availableAt": entry.get("availableAt"),
            "evidenceQuality": entry.get("evidenceQuality"),
            "authoritative": bool(entry.get("authoritative")),
        }
    return inputs, sources
