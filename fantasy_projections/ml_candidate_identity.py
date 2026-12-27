"""D04c — canonical candidate identity reference shape and weekly binding.

The weekly Lock-In release gate and the game-level ensemble activation gate
must qualify the *same* candidate.  Human-readable labels such as
``candidateId`` / ``candidateVersion`` are not sufficient: two fits, arms,
scoring configurations or calibration configurations can share those labels.

This module is dependency-light (standard library + the shared UTC cutoff
primitives in ``replay_origin``) and defines the canonical reference shape
used by:

* ``ml_ensemble_a10b`` (A10b fit pipeline and activation gate),
* ``ml_ensemble`` (legacy activation gate and metadata persistence),
* weekly reference manifests / candidate forecast exports produced by the
  same fit (consumed fresh through the weekly resolver, never copied from
  caller-supplied summary labels).

Reference shape (``a10b-candidate-identity-1``)
------------------------------------------------
Every candidate identity is a JSON-safe mapping with these canonical fields:

``identityVersion``
    Always ``a10b-candidate-identity-1``.
``modelArm``
    Stable arm string derived from ensemble kind/versions, baseline component
    and sorted fit component ids.
``candidateId`` / ``candidateVersion``
    Human-readable labels from the trusted predeclared run.
``ensembleKind`` / ``ensembleVersion`` / ``pipelineVersion`` / ``leagueId``
``pathModelVersion``
    Weekly/comparator path semantics bound into the identity.
``baselineComponentId`` / ``componentIds``
    Sorted fit component ids (simple reference components are reported
    separately and are not fitted).
``componentManifests`` / ``componentManifestsSha256``
    Exact per-component manifest metadata: component id/version/role, output
    kinds, training cutoff, sorted fit-manifest hashes and source versions.
``weights`` / ``weightsSha256``
    Exact learned mixture weights and their canonical digest.
``calibrationConfiguration`` / ``calibrationSha256``
    Calibration mode/version, thresholds by block, threshold provenance,
    distribution transform, calibration identity/cutoff/ledger/manifest hashes.
``scoringVersion`` / ``scoringWeights`` / ``scoringWeightsSha256`` /
``scoringIdentitySha256``
    Exact scoring identity preserved for comparator/path/scoring checks.
``fitInformationCutoff``
    Canonical fit cutoff (date-only inclusive values remain date-only).
``fitIdentitySha256`` / ``fitLedgerSha256`` / ``fitLedgerInputDigest`` /
``fitCaseMembershipSha256`` / ``fitOutcomeIdsSha256`` /
``fitManifestSha256``
    Exact producing-fit identity from the weight fit artifact.
``artifactSha256``
    Deterministic digest of the complete fit-producing candidate bundle
    (derived from the canonical fields above, never an independent label).
``candidateIdentitySha256``
    Digest of the full canonical identity mapping.

Prospective weekly evidence produced for a *prior frozen fit* (or an
alternate arm, calibration, scoring configuration or component manifest set)
is explicitly ineligible for a newly fitted candidate: the binding check
classifies the mismatch (``prior_frozen_fit_ineligible``,
``different_fit_ineligible``, ``alternate_arm_ineligible``,
``scoring_mismatch_ineligible``, ...) and never lets it satisfy the release
gate or authorize activation/metadata persistence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from datetime import date, datetime, timezone

CANDIDATE_IDENTITY_VERSION = "a10b-candidate-identity-1"
CANDIDATE_BINDING_CONTRACT_VERSION = "weekly-candidate-binding-1"
CANDIDATE_IDENTITY_DIGEST_FIELD = "candidateIdentitySha256"
DEFAULT_WEEKLY_PATH_MODEL_VERSION = "weekly-lockin-independent-2"
WEEKLY_IDENTITY_ANNOTATION_KEYS = frozenset({
    "candidateIdentityBinding",
    "candidateIdentityEligibleForRelease",
    "candidateIdentityStatus",
    "candidateIdentityMatched",
    "candidateIdentityMismatchFields",
    "candidateIdentityBlockers",
    "candidateIdentityFitRelation",
    "candidateIdentityPriorFrozenFit",
    "candidateIdentityReleaseBlocked",
    "releaseEligible",
})

CANONICAL_IDENTITY_FIELDS = (
    "identityVersion",
    "modelArm",
    "candidateId",
    "candidateVersion",
    "ensembleKind",
    "ensembleVersion",
    "pipelineVersion",
    "leagueId",
    "pathModelVersion",
    "baselineComponentId",
    "componentIds",
    "componentManifests",
    "componentManifestsSha256",
    "weights",
    "weightsSha256",
    "calibrationConfiguration",
    "calibrationSha256",
    "scoringVersion",
    "scoringWeights",
    "scoringWeightsSha256",
    "scoringIdentitySha256",
    "fitInformationCutoff",
    "fitIdentitySha256",
    "fitLedgerSha256",
    "fitLedgerInputDigest",
    "fitCaseMembershipSha256",
    "fitOutcomeIdsSha256",
    "fitManifestSha256",
    "artifactSha256",
    CANDIDATE_IDENTITY_DIGEST_FIELD,
)

_SEMANTIC_FIT_FIELDS = frozenset({
    "fitIdentitySha256", "fitLedgerSha256", "fitLedgerInputDigest",
    "fitCaseMembershipSha256", "fitOutcomeIdsSha256", "fitManifestSha256",
    "fitInformationCutoff",
})
_SEMANTIC_ARM_FIELDS = frozenset({
    "modelArm", "ensembleKind", "ensembleVersion", "pipelineVersion",
    "baselineComponentId", "componentIds", "componentManifests",
    "componentManifestsSha256", "weights", "weightsSha256",
    "pathModelVersion",
})
_SEMANTIC_CALIBRATION_FIELDS = frozenset({
    "calibrationConfiguration", "calibrationSha256",
})
_SEMANTIC_SCORING_FIELDS = frozenset({
    "scoringVersion", "scoringWeights", "scoringWeightsSha256",
    "scoringIdentitySha256",
})
_SEMANTIC_LABEL_FIELDS = frozenset({"candidateId", "candidateVersion"})

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


# ---------------------------------------------------------------------------
# Canonical JSON / hashing / normalization helpers

def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def sha256_canonical(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _json_safe(value, label="value"):
    try:
        return json.loads(canonical_json(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a JSON-safe canonical value: {error}") from error


def _text(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _hex64(value, label, *, required=False):
    if value in (None, ""):
        if required:
            raise ValueError(f"{label} must be a 64-hex SHA-256 digest")
        return None
    text = str(value).strip().lower()
    if not _HEX64_RE.fullmatch(text):
        raise ValueError(f"{label} must be a 64-hex SHA-256 digest")
    return text


def _is_date_only(value):
    if isinstance(value, (date, datetime)):
        return False
    text = str(value).strip() if value is not None else ""
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def normalize_cutoff_value(value, *, label="fitInformationCutoff"):
    """Normalize a fit cutoff preserving date-only inclusive semantics."""
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{label} is required")
    text = value.isoformat() if isinstance(value, (date, datetime)) else str(value).strip()
    if _is_date_only(text):
        date.fromisoformat(text)
        return text
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00").replace("z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO date or timestamp: {value!r}") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-qualified: {value!r}")
    return parsed.astimezone(timezone.utc).isoformat()


def normalize_weights(weights, component_ids):
    """Return canonical sorted mixture weights keyed by exact component id."""
    ids = sorted({str(cid) for cid in component_ids})
    if not ids:
        raise ValueError("candidate identity requires nonempty component_ids")
    if not isinstance(weights, Mapping):
        raise ValueError("candidate identity weights must be a mapping")
    normalized = {}
    for key, value in weights.items():
        if isinstance(value, bool):
            raise ValueError(f"candidate weight for {key!r} must be numeric")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"candidate weight for {key!r} must be numeric") from error
        if not math.isfinite(number):
            raise ValueError(f"candidate weight for {key!r} must be finite")
        if number < -1e-12:
            raise ValueError(f"candidate weight for {key!r} must be nonnegative")
        normalized[str(key)] = 0.0 if abs(number) <= 1e-12 else number
    if sorted(normalized) != ids:
        raise ValueError(
            "candidate identity weights keys must match component_ids "
            f"(weights={sorted(normalized)}, components={ids})")
    total = sum(normalized.values())
    if abs(total - 1.0) > 1e-5:
        raise ValueError(
            f"candidate identity weights must sum to 1 (got {total})")
    return {key: normalized[key] for key in sorted(normalized)}


def normalize_scoring_weights(scoring_weights):
    if not isinstance(scoring_weights, Mapping) or not scoring_weights:
        raise ValueError("candidate identity requires nonempty scoringWeights")
    normalized = {}
    for key, value in scoring_weights.items():
        if isinstance(value, bool):
            raise ValueError(f"scoring weight for {key!r} must be numeric")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"scoring weight for {key!r} must be numeric") from error
        if not math.isfinite(number):
            raise ValueError(f"scoring weight for {key!r} must be finite")
        normalized[str(key)] = number
    return {key: normalized[key] for key in sorted(normalized)}


def _normalize_output_kinds(value):
    if value in (None, ""):
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        raise ValueError("component outputKinds must be a string or list")
    result = sorted({str(item) for item in values if str(item).strip()})
    return result


def normalize_component_manifest_entry(entry):
    if not isinstance(entry, Mapping):
        raise ValueError("component manifest entry must be a mapping")
    component_id = _text(entry.get("componentId"))
    component_version = _text(entry.get("componentVersion")
                              or entry.get("version"))
    if not component_id:
        raise ValueError("component manifest entry requires componentId")
    if not component_version:
        raise ValueError(
            f"component manifest {component_id!r} requires componentVersion")
    role = _text(entry.get("componentRole"))
    cutoff = entry.get("trainingCutoff")
    normalized_cutoff = (
        normalize_cutoff_value(cutoff, label=f"component {component_id} trainingCutoff")
        if cutoff not in (None, "") else None)
    hashes_raw = entry.get("fitManifestHashes") or []
    if isinstance(hashes_raw, str):
        hashes_raw = [hashes_raw]
    if not isinstance(hashes_raw, (list, tuple, set)):
        raise ValueError(
            f"component {component_id!r} fitManifestHashes must be a list")
    hashes = sorted({
        _hex64(item, f"component {component_id} fitManifestHash", required=True)
        for item in hashes_raw})
    source_versions = entry.get("sourceVersions")
    if source_versions is None:
        source_versions = {}
    if not isinstance(source_versions, Mapping):
        raise ValueError(
            f"component {component_id!r} sourceVersions must be a mapping")
    source_versions = _json_safe(dict(source_versions),
                                 f"component {component_id} sourceVersions")
    return {
        "componentId": component_id,
        "componentVersion": component_version,
        "componentRole": role,
        "outputKinds": _normalize_output_kinds(
            entry.get("outputKinds", entry.get("outputKind"))),
        "trainingCutoff": normalized_cutoff,
        "fitManifestHashes": hashes,
        "sourceVersions": source_versions,
    }


def normalize_component_manifests(manifests, component_ids=None):
    if isinstance(manifests, Mapping):
        items = []
        for key, value in manifests.items():
            entry = dict(value) if isinstance(value, Mapping) else {}
            if "componentId" not in entry:
                entry["componentId"] = key
            items.append(entry)
    elif isinstance(manifests, (list, tuple)):
        items = list(manifests)
    else:
        raise ValueError("componentManifests must be a mapping or list")
    normalized = [normalize_component_manifest_entry(item) for item in items]
    normalized.sort(key=lambda item: item["componentId"])
    ids = [item["componentId"] for item in normalized]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate componentId in componentManifests")
    if component_ids is not None:
        expected = sorted({str(cid) for cid in component_ids})
        if ids != expected:
            raise ValueError(
                "componentManifests component ids must match componentIds "
                f"(manifests={ids}, componentIds={expected})")
    return normalized


def component_manifests_from_validated(validated, component_ids):
    """Extract canonical stable component manifests from validated package."""
    if not isinstance(validated, Mapping):
        raise ValueError("validated package must be a mapping")
    components = validated.get("components")
    if not isinstance(components, Mapping):
        raise ValueError(
            "validated ensemble package missing component manifest metadata")
    entries = []
    for cid in sorted({str(item) for item in component_ids}):
        meta = components.get(cid)
        if not isinstance(meta, Mapping):
            raise ValueError(
                f"validated ensemble package missing component metadata for {cid!r}")
        entries.append({
            "componentId": cid,
            "componentVersion": meta.get("componentVersion"),
            "componentRole": meta.get("componentRole"),
            "outputKinds": meta.get("outputKinds", meta.get("outputKind")),
            "trainingCutoff": meta.get("trainingCutoff"),
            "fitManifestHashes": meta.get("fitManifestHashes") or [],
            "sourceVersions": meta.get("sourceVersions") or {},
        })
    return normalize_component_manifests(entries, component_ids)


def component_manifests_from_cohort(cohort, component_ids):
    """Extract canonical component manifests from the legacy cohort summary."""
    if not isinstance(cohort, Mapping):
        raise ValueError("cohort must be a mapping")
    components = cohort.get("components")
    if not isinstance(components, Mapping):
        raise ValueError("legacy cohort missing component metadata")
    entries = []
    for cid in sorted({str(item) for item in component_ids}):
        meta = components.get(cid)
        if not isinstance(meta, Mapping):
            raise ValueError(f"legacy cohort missing component metadata for {cid!r}")
        entries.append({
            "componentId": cid,
            "componentVersion": meta.get("componentVersion"),
            "componentRole": meta.get("componentRole"),
            "outputKinds": meta.get("outputKinds", meta.get("outputKind")),
            "trainingCutoff": meta.get("trainingCutoff"),
            "fitManifestHashes": meta.get("fitManifestHashes") or [],
            "sourceVersions": meta.get("sourceVersions") or {},
        })
    return normalize_component_manifests(entries, component_ids)


def _thresholds_by_block_from_mapping(config, label="calibration"):
    raw = config.get("thresholdsByBlock")
    if isinstance(raw, Mapping):
        source = raw
    else:
        raw = config.get("thresholds")
        if isinstance(raw, Mapping):
            if "byBlock" in raw and isinstance(raw.get("byBlock"), Mapping):
                source = raw["byBlock"]
            elif "grid" in raw and isinstance(raw.get("grid"), (list, tuple)):
                source = {"development": list(raw["grid"])}
            elif raw and all(isinstance(v, (list, tuple)) for v in raw.values()):
                source = raw
            else:
                source = {}
        elif isinstance(raw, (list, tuple)):
            source = {"development": list(raw)}
        elif isinstance(config.get("thresholdGrid"), (list, tuple)):
            source = {"development": list(config["thresholdGrid"])}
        else:
            source = {}
    normalized = {}
    for block, values in source.items():
        if not isinstance(values, (list, tuple)):
            raise ValueError(
                f"{label} thresholds for block {block!r} must be a list")
        normalized[str(block)] = [float(value) for value in values]
    return {key: normalized[key] for key in sorted(normalized)}


def _provenance_by_block_from_mapping(config):
    for key in ("thresholdProvenanceByBlock",):
        value = config.get(key)
        if isinstance(value, Mapping):
            return _json_safe(dict(value), "thresholdProvenanceByBlock")
    thresholds = config.get("thresholds")
    if isinstance(thresholds, Mapping):
        value = thresholds.get("provenanceByBlock")
        if isinstance(value, Mapping):
            return _json_safe(dict(value), "thresholdProvenanceByBlock")
    dependencies = config.get("calibrationDependencies")
    if isinstance(dependencies, Mapping):
        value = dependencies.get("thresholdProvenanceByBlock")
        if isinstance(value, Mapping):
            return _json_safe(dict(value), "thresholdProvenanceByBlock")
    return {}


def calibration_configuration_from_mapping(config, *,
                                           calibration_metadata_version=None):
    """Build canonical calibration configuration from artifact/metadata block."""
    if not isinstance(config, Mapping):
        config = {}
    dependencies = (config.get("calibrationDependencies")
                    if isinstance(config.get("calibrationDependencies"), Mapping)
                    else {})
    thresholds_by_block = _thresholds_by_block_from_mapping(config)
    provenance_by_block = _provenance_by_block_from_mapping(config)
    calibration_mode = _text(config.get("calibrationMode")
                             or dependencies.get("calibrationMode")
                             or config.get("calibrationFitMode"))
    if calibration_mode is None and (thresholds_by_block or provenance_by_block):
        calibration_mode = "predeclared_fixed_thresholds_identity_distribution"
    metadata_version = _text(config.get("calibrationMetadataVersion")
                             or calibration_metadata_version)
    transform = config.get("distributionTransform")
    if transform is not None:
        transform = _json_safe(transform, "calibration distributionTransform")
    fit_identity = (config.get("fitIdentity")
                    if isinstance(config.get("fitIdentity"), Mapping) else {})
    calibration_identity_sha = _hex64(
        config.get("calibrationIdentitySha256")
        or fit_identity.get("calibrationIdentitySha256"),
        "calibrationIdentitySha256")
    fit_cutoff = config.get("fitInformationCutoff")
    if fit_cutoff in (None, "") and isinstance(config.get("fitManifest"), Mapping):
        fit_cutoff = config["fitManifest"].get("fitInformationCutoff")
    if fit_cutoff in (None, ""):
        fit_cutoff = config.get("calibrationFitInformationCutoff")
    normalized_cutoff = (
        normalize_cutoff_value(fit_cutoff, label="calibration fitInformationCutoff")
        if fit_cutoff not in (None, "") else None)
    fit_ledger_sha = _hex64(
        config.get("fitLedgerSha256")
        or config.get("calibrationFitLedgerSha256")
        or dependencies.get("fitLedgerSha256"),
        "calibrationFitLedgerSha256")
    fit_manifest = config.get("fitManifest")
    if isinstance(fit_manifest, Mapping):
        fit_manifest_sha = sha256_canonical(fit_manifest)
    else:
        fit_manifest_sha = _hex64(config.get("calibrationFitManifestSha256"),
                                  "calibrationFitManifestSha256")
    return {
        "calibrationMode": calibration_mode,
        "calibrationMetadataVersion": metadata_version,
        "thresholdsByBlock": thresholds_by_block,
        "thresholdsByBlockSha256": sha256_canonical(thresholds_by_block),
        "thresholdProvenanceByBlock": provenance_by_block,
        "thresholdProvenanceByBlockSha256": sha256_canonical(
            provenance_by_block),
        "distributionTransform": transform,
        "calibrationIdentitySha256": calibration_identity_sha,
        "calibrationFitInformationCutoff": normalized_cutoff,
        "calibrationFitLedgerSha256": fit_ledger_sha,
        "calibrationFitManifestSha256": fit_manifest_sha,
    }


def normalize_calibration_configuration(config, *,
                                        calibration_metadata_version=None):
    if not isinstance(config, Mapping):
        raise ValueError(
            "candidate identity calibrationConfiguration must be a mapping")
    # Round-trip through the canonical builder so derived hashes are checked
    # and no extra unbound fields survive.
    normalized = calibration_configuration_from_mapping(
        config, calibration_metadata_version=calibration_metadata_version)
    # If the supplied configuration already declares digest helper fields or
    # provenance, ensure they agree with recomputation.
    for field in ("thresholdsByBlockSha256",
                  "thresholdProvenanceByBlockSha256"):
        supplied = config.get(field)
        if supplied not in (None, "") and str(supplied).lower() != normalized[field]:
            raise ValueError(
                f"calibrationConfiguration {field} disagrees with its content")
    supplied_profile = _hex64(config.get("calibrationIdentitySha256"),
                              "calibrationIdentitySha256")
    if supplied_profile not in (None, "") and \
            supplied_profile != normalized["calibrationIdentitySha256"]:
        raise ValueError(
            "calibrationConfiguration calibrationIdentitySha256 disagrees "
            "with its content")
    return normalized


# ---------------------------------------------------------------------------
# Candidate identity builder / validator

def model_arm_id(*, ensemble_kind, ensemble_version, pipeline_version,
                 baseline_component_id, component_ids):
    ids = sorted({str(cid) for cid in component_ids})
    return (
        f"ensemble:{ensemble_kind}:{ensemble_version}:{pipeline_version}:"
        f"{baseline_component_id}:{'+'.join(ids)}")


def _derived_artifact_sha256(identity_core):
    core = {
        key: identity_core[key]
        for key in (
            "identityVersion", "modelArm", "candidateId", "candidateVersion",
            "ensembleKind", "ensembleVersion", "pipelineVersion", "leagueId",
            "pathModelVersion", "baselineComponentId", "componentIds",
            "componentManifestsSha256", "weightsSha256", "calibrationSha256",
            "scoringVersion", "scoringWeightsSha256", "scoringIdentitySha256",
            "fitInformationCutoff", "fitIdentitySha256", "fitLedgerSha256",
            "fitLedgerInputDigest", "fitCaseMembershipSha256",
            "fitOutcomeIdsSha256", "fitManifestSha256",
        )
    }
    return sha256_canonical(core)


def build_candidate_identity(
    *, candidate_id, candidate_version, ensemble_kind, ensemble_version,
    pipeline_version, league_id, baseline_component_id, component_ids,
    component_manifests, weights, calibration_configuration,
    scoring_version, scoring_weights, fit_information_cutoff,
    path_model_version=DEFAULT_WEEKLY_PATH_MODEL_VERSION,
    fit_identity_sha256=None, fit_ledger_sha256=None,
    fit_ledger_input_digest=None, fit_case_membership_sha256=None,
    fit_outcome_ids_sha256=None, fit_manifest_sha256=None,
):
    """Build the canonical ``a10b-candidate-identity-1`` mapping."""
    candidate_id = _text(candidate_id)
    candidate_version = _text(candidate_version)
    if not candidate_id:
        raise ValueError("candidate identity requires candidate_id")
    if not candidate_version:
        raise ValueError("candidate identity requires candidate_version")
    ensemble_kind = _text(ensemble_kind)
    ensemble_version = _text(ensemble_version)
    pipeline_version = _text(pipeline_version)
    league_id = _text(league_id) or ""
    baseline_component_id = _text(baseline_component_id)
    if not ensemble_kind:
        raise ValueError("candidate identity requires ensemble_kind")
    if not ensemble_version:
        raise ValueError("candidate identity requires ensemble_version")
    if not pipeline_version:
        raise ValueError("candidate identity requires pipeline_version")
    if not baseline_component_id:
        raise ValueError("candidate identity requires baseline_component_id")
    ids = sorted({str(cid) for cid in component_ids})
    if baseline_component_id not in ids:
        raise ValueError(
            "candidate identity baseline_component_id must be in component_ids")
    manifests = normalize_component_manifests(component_manifests,
                                              component_ids=ids)
    normalized_weights = normalize_weights(weights, ids)
    normalized_calibration = normalize_calibration_configuration(
        calibration_configuration)
    scoring_version = _text(scoring_version)
    if not scoring_version:
        raise ValueError("candidate identity requires scoring_version")
    normalized_scoring = normalize_scoring_weights(scoring_weights)
    scoring_weights_sha = sha256_canonical(normalized_scoring)
    scoring_identity_sha = sha256_canonical({
        "scoringVersion": scoring_version,
        "scoringWeightsSha256": scoring_weights_sha,
    })
    cutoff = normalize_cutoff_value(fit_information_cutoff)
    path_model_version = _text(path_model_version) or DEFAULT_WEEKLY_PATH_MODEL_VERSION
    identity = {
        "identityVersion": CANDIDATE_IDENTITY_VERSION,
        "modelArm": model_arm_id(
            ensemble_kind=ensemble_kind, ensemble_version=ensemble_version,
            pipeline_version=pipeline_version,
            baseline_component_id=baseline_component_id,
            component_ids=ids),
        "candidateId": candidate_id,
        "candidateVersion": candidate_version,
        "ensembleKind": ensemble_kind,
        "ensembleVersion": ensemble_version,
        "pipelineVersion": pipeline_version,
        "leagueId": league_id,
        "pathModelVersion": path_model_version,
        "baselineComponentId": baseline_component_id,
        "componentIds": ids,
        "componentManifests": manifests,
        "componentManifestsSha256": sha256_canonical(manifests),
        "weights": normalized_weights,
        "weightsSha256": sha256_canonical(normalized_weights),
        "calibrationConfiguration": normalized_calibration,
        "calibrationSha256": sha256_canonical(normalized_calibration),
        "scoringVersion": scoring_version,
        "scoringWeights": normalized_scoring,
        "scoringWeightsSha256": scoring_weights_sha,
        "scoringIdentitySha256": scoring_identity_sha,
        "fitInformationCutoff": cutoff,
        "fitIdentitySha256": _hex64(fit_identity_sha256,
                                    "fitIdentitySha256"),
        "fitLedgerSha256": _hex64(fit_ledger_sha256, "fitLedgerSha256"),
        "fitLedgerInputDigest": _hex64(fit_ledger_input_digest,
                                       "fitLedgerInputDigest"),
        "fitCaseMembershipSha256": _hex64(fit_case_membership_sha256,
                                          "fitCaseMembershipSha256"),
        "fitOutcomeIdsSha256": _hex64(fit_outcome_ids_sha256,
                                      "fitOutcomeIdsSha256"),
        "fitManifestSha256": _hex64(fit_manifest_sha256,
                                    "fitManifestSha256"),
    }
    identity["artifactSha256"] = _derived_artifact_sha256(identity)
    identity[CANDIDATE_IDENTITY_DIGEST_FIELD] = sha256_canonical(identity)
    return identity


def normalize_candidate_identity(identity, *, require_digest=True,
                                 label="candidate identity"):
    """Validate a candidate identity mapping and recompute its canonical form."""
    if not isinstance(identity, Mapping):
        raise ValueError(f"{label} must be a mapping")
    if _text(identity.get("identityVersion")) != CANDIDATE_IDENTITY_VERSION:
        raise ValueError(
            f"{label} requires identityVersion {CANDIDATE_IDENTITY_VERSION!r}")
    calibration = identity.get("calibrationConfiguration")
    rebuilt = build_candidate_identity(
        candidate_id=identity.get("candidateId"),
        candidate_version=identity.get("candidateVersion"),
        ensemble_kind=identity.get("ensembleKind"),
        ensemble_version=identity.get("ensembleVersion"),
        pipeline_version=identity.get("pipelineVersion"),
        league_id=identity.get("leagueId"),
        baseline_component_id=identity.get("baselineComponentId"),
        component_ids=identity.get("componentIds") or [],
        component_manifests=identity.get("componentManifests") or [],
        weights=identity.get("weights"),
        calibration_configuration=calibration if isinstance(calibration, Mapping) else {},
        scoring_version=identity.get("scoringVersion"),
        scoring_weights=identity.get("scoringWeights"),
        fit_information_cutoff=identity.get("fitInformationCutoff"),
        path_model_version=identity.get("pathModelVersion")
        or DEFAULT_WEEKLY_PATH_MODEL_VERSION,
        fit_identity_sha256=identity.get("fitIdentitySha256"),
        fit_ledger_sha256=identity.get("fitLedgerSha256"),
        fit_ledger_input_digest=identity.get("fitLedgerInputDigest"),
        fit_case_membership_sha256=identity.get("fitCaseMembershipSha256"),
        fit_outcome_ids_sha256=identity.get("fitOutcomeIdsSha256"),
        fit_manifest_sha256=identity.get("fitManifestSha256"),
    )
    for field in CANONICAL_IDENTITY_FIELDS:
        if field == CANDIDATE_IDENTITY_DIGEST_FIELD:
            continue
        if field not in identity:
            raise ValueError(f"{label} missing required field {field!r}")
        try:
            same = canonical_json(identity.get(field)) == canonical_json(
                rebuilt[field])
        except (TypeError, ValueError):
            same = False
        if not same:
            raise ValueError(
                f"{label} field {field!r} disagrees with canonical derivation")
    supplied_digest = identity.get(CANDIDATE_IDENTITY_DIGEST_FIELD)
    if supplied_digest in (None, ""):
        if require_digest:
            raise ValueError(
                f"{label} missing {CANDIDATE_IDENTITY_DIGEST_FIELD}")
    else:
        supplied_digest = _hex64(supplied_digest,
                                 CANDIDATE_IDENTITY_DIGEST_FIELD,
                                 required=True)
        if supplied_digest != rebuilt[CANDIDATE_IDENTITY_DIGEST_FIELD]:
            raise ValueError(
                f"{label} {CANDIDATE_IDENTITY_DIGEST_FIELD} disagrees with "
                "its canonical content")
    # Reject unknown caller fields (they cannot participate in the digest).
    extras = sorted(set(identity) - set(CANONICAL_IDENTITY_FIELDS))
    if extras:
        raise ValueError(f"{label} carries unsupported fields: {extras}")
    return rebuilt


def candidate_identity_digest(identity):
    normalized = normalize_candidate_identity(identity)
    return normalized[CANDIDATE_IDENTITY_DIGEST_FIELD]


def compare_candidate_identities(expected_identity, resolved_identity):
    """Compare expected game-level and fresh-resolved weekly identities."""
    try:
        expected = normalize_candidate_identity(
            expected_identity, label="expected candidate identity")
    except ValueError as error:
        return {
            "matched": False,
            "identityStatus": "expected_identity_invalid",
            "expectedSha256": None,
            "resolvedSha256": None,
            "mismatchFields": [],
            "ineligibilityClasses": ["expected_identity_invalid"],
            "fitRelation": "expected_identity_invalid",
            "priorFrozenFit": False,
            "blockers": ["weekly_expected_candidate_identity_invalid"],
            "reasons": [str(error)],
        }
    if resolved_identity is None:
        return {
            "matched": False,
            "identityStatus": "unresolved_weekly_identity",
            "expectedSha256": expected[CANDIDATE_IDENTITY_DIGEST_FIELD],
            "resolvedSha256": None,
            "mismatchFields": [],
            "ineligibilityClasses": ["weekly_identity_unresolved"],
            "fitRelation": "weekly_identity_unresolved",
            "priorFrozenFit": False,
            "blockers": ["weekly_candidate_identity_unresolved"],
            "reasons": [
                "weekly evidence has no fresh independently resolved "
                "candidate identity"],
        }
    try:
        resolved = normalize_candidate_identity(
            resolved_identity, label="resolved weekly candidate identity")
    except ValueError as error:
        return {
            "matched": False,
            "identityStatus": "resolved_identity_invalid",
            "expectedSha256": expected[CANDIDATE_IDENTITY_DIGEST_FIELD],
            "resolvedSha256": None,
            "mismatchFields": [],
            "ineligibilityClasses": ["resolved_identity_invalid"],
            "fitRelation": "resolved_identity_invalid",
            "priorFrozenFit": False,
            "blockers": ["weekly_candidate_identity_invalid"],
            "reasons": [str(error)],
        }
    mismatch_fields = []
    for field in CANONICAL_IDENTITY_FIELDS:
        if canonical_json(expected[field]) != canonical_json(resolved[field]):
            mismatch_fields.append(field)
    mismatch_fields = sorted(mismatch_fields)
    if not mismatch_fields:
        return {
            "matched": True,
            "identityStatus": "matched",
            "expectedSha256": expected[CANDIDATE_IDENTITY_DIGEST_FIELD],
            "resolvedSha256": resolved[CANDIDATE_IDENTITY_DIGEST_FIELD],
            "mismatchFields": [],
            "ineligibilityClasses": [],
            "fitRelation": "same_fit_exact_identity",
            "priorFrozenFit": False,
            "blockers": [],
            "reasons": [],
        }
    classes = []
    class_priority = (
        ("alternate_arm_or_configuration", _SEMANTIC_ARM_FIELDS),
        ("calibration_configuration_mismatch", _SEMANTIC_CALIBRATION_FIELDS),
        ("fit_mismatch", _SEMANTIC_FIT_FIELDS),
        ("scoring_mismatch", _SEMANTIC_SCORING_FIELDS),
        ("candidate_label_mismatch", _SEMANTIC_LABEL_FIELDS),
    )
    mismatch_set = set(mismatch_fields)
    for label, fields in class_priority:
        if mismatch_set & fields:
            if label == "fit_mismatch":
                expected_cut = expected.get("fitInformationCutoff")
                resolved_cut = resolved.get("fitInformationCutoff")
                prior = False
                try:
                    if expected_cut and resolved_cut and not _is_date_only(
                            expected_cut) and not _is_date_only(resolved_cut):
                        prior = (
                            datetime.fromisoformat(resolved_cut)
                            < datetime.fromisoformat(expected_cut))
                except ValueError:
                    prior = False
                classes.append("prior_frozen_fit" if prior else "different_fit")
            else:
                classes.append(label)
    if not classes:
        classes.append("identity_mismatch")
    if "prior_frozen_fit" in classes:
        fit_relation = "prior_frozen_fit_ineligible"
    elif "different_fit" in classes:
        fit_relation = "different_fit_ineligible"
    elif "alternate_arm_or_configuration" in classes or \
            "calibration_configuration_mismatch" in classes:
        fit_relation = "alternate_arm_ineligible"
    elif "scoring_mismatch" in classes:
        fit_relation = "scoring_mismatch_ineligible"
    elif "candidate_label_mismatch" in classes:
        fit_relation = "candidate_label_mismatch_ineligible"
    else:
        fit_relation = "identity_mismatch_ineligible"
    blockers = ["weekly_candidate_identity_mismatch"]
    blockers.extend(f"weekly_candidate_identity_mismatch:{field}"
                    for field in mismatch_fields)
    return {
        "matched": False,
        "identityStatus": "mismatch",
        "expectedSha256": expected[CANDIDATE_IDENTITY_DIGEST_FIELD],
        "resolvedSha256": resolved[CANDIDATE_IDENTITY_DIGEST_FIELD],
        "mismatchFields": mismatch_fields,
        "ineligibilityClasses": sorted(set(classes)),
        "fitRelation": fit_relation,
        "priorFrozenFit": fit_relation == "prior_frozen_fit_ineligible",
        "blockers": blockers,
        "reasons": [
            "weekly evidence candidate identity does not match the expected "
            f"game-level candidate ({fit_relation}; mismatched fields="
            f"{mismatch_fields})"],
    }


# ---------------------------------------------------------------------------
# Builders from trusted game-level fit artifacts

def candidate_identity_from_a10b_artifacts(
    validated, weights_artifact, calibration_artifact, *,
    candidate_id, candidate_version, component_ids, baseline_component_id,
    ensemble_kind, league_id, scoring_version, scoring_weights,
    ensemble_version, pipeline_version, calibration_metadata_version,
    fit_information_cutoff=None,
    path_model_version=DEFAULT_WEEKLY_PATH_MODEL_VERSION,
):
    ids = sorted({str(cid) for cid in component_ids})
    manifests = component_manifests_from_validated(validated, ids)
    weights = (weights_artifact.get("weights")
               if isinstance(weights_artifact, Mapping)
               and isinstance(weights_artifact.get("weights"), Mapping)
               else weights_artifact)
    fit_identity = (weights_artifact.get("fitIdentity")
                    if isinstance(weights_artifact, Mapping)
                    and isinstance(weights_artifact.get("fitIdentity"), Mapping)
                    else {})
    fit_manifest = (weights_artifact.get("fitManifest")
                    if isinstance(weights_artifact, Mapping) else None)
    fit_cutoff = fit_information_cutoff
    if fit_cutoff in (None, ""):
        fit_cutoff = (weights_artifact.get("fitInformationCutoff")
                      if isinstance(weights_artifact, Mapping) else None)
    if fit_cutoff in (None, ""):
        fit_cutoff = fit_identity.get("fitInformationCutoff")
    fit_manifest_sha = (sha256_canonical(fit_manifest)
                        if isinstance(fit_manifest, Mapping) else None)
    return build_candidate_identity(
        candidate_id=candidate_id,
        candidate_version=candidate_version,
        ensemble_kind=ensemble_kind,
        ensemble_version=ensemble_version,
        pipeline_version=pipeline_version,
        league_id=league_id,
        baseline_component_id=baseline_component_id,
        component_ids=ids,
        component_manifests=manifests,
        weights=weights,
        calibration_configuration=calibration_configuration_from_mapping(
            calibration_artifact,
            calibration_metadata_version=calibration_metadata_version),
        scoring_version=scoring_version,
        scoring_weights=scoring_weights,
        fit_information_cutoff=fit_cutoff,
        path_model_version=path_model_version,
        fit_identity_sha256=fit_identity.get("fitIdentitySha256"),
        fit_ledger_sha256=(weights_artifact.get("fitLedgerSha256")
                           if isinstance(weights_artifact, Mapping) else None),
        fit_ledger_input_digest=(weights_artifact.get("fitLedgerInputDigest")
                                 if isinstance(weights_artifact, Mapping) else None),
        fit_case_membership_sha256=(
            weights_artifact.get("fitLedgerCaseMembershipSha256")
            if isinstance(weights_artifact, Mapping) else None),
        fit_outcome_ids_sha256=(
            weights_artifact.get("fitLedgerOutcomeIdsSha256")
            if isinstance(weights_artifact, Mapping) else None),
        fit_manifest_sha256=fit_manifest_sha,
    )


def _legacy_fit_identity_hashes(fit):
    if not isinstance(fit, Mapping):
        return {}
    fit_identity = fit.get("fitIdentity")
    fit_identity = fit_identity if isinstance(fit_identity, Mapping) else {}
    fit_manifest = fit.get("fitManifest")
    fit_manifest_sha = (sha256_canonical(fit_manifest)
                        if isinstance(fit_manifest, Mapping) else None)
    weights = fit.get("weights")
    final_fit = fit.get("finalFit")
    final_fit = final_fit if isinstance(final_fit, Mapping) else {}
    penalty = fit.get("penalty")
    penalty = penalty if isinstance(penalty, Mapping) else {}
    deterministic_fit_payload = {
        "fitManifest": fit_manifest,
        "weights": normalize_weights(weights, sorted(weights))
        if isinstance(weights, Mapping) and weights else None,
        "penaltySelection": penalty.get("selection"),
        "selectedLambda": final_fit.get("lambda"),
        "fitOutcomeIds": fit.get("trainingOutcomeIds"),
    }
    computed_fit_identity = sha256_canonical(deterministic_fit_payload)
    return {
        "fit_identity_sha256": (
            fit_identity.get("fitIdentitySha256")
            or fit.get("fitIdentitySha256")
            or computed_fit_identity),
        "fit_ledger_sha256": (
            fit.get("fitLedgerSha256")
            or fit_identity.get("fitLedgerSha256")),
        "fit_ledger_input_digest": (
            fit.get("fitLedgerInputDigest")
            or fit_identity.get("fitLedgerInputDigest")),
        "fit_case_membership_sha256": (
            fit.get("fitLedgerCaseMembershipSha256")
            or fit_identity.get("caseMembershipSha256")),
        "fit_outcome_ids_sha256": (
            fit.get("fitLedgerOutcomeIdsSha256")
            or fit_identity.get("fitOutcomeIdsSha256")),
        "fit_manifest_sha256": (
            fit_identity.get("fitManifestSha256") or fit_manifest_sha),
    }


def candidate_identity_from_legacy_fit(
    cohort, fit, calibration_payload, *,
    candidate_id, candidate_version, component_ids, baseline_component_id,
    ensemble_kind, league_id, scoring_version, scoring_weights,
    fit_information_cutoff, ensemble_version, pipeline_version,
    calibration_metadata_version,
    path_model_version=DEFAULT_WEEKLY_PATH_MODEL_VERSION,
):
    ids = sorted({str(cid) for cid in component_ids})
    manifests = component_manifests_from_cohort(cohort, ids)
    weights = (fit.get("weights")
               if isinstance(fit, Mapping)
               and isinstance(fit.get("weights"), Mapping)
               else fit)
    fit_hashes = _legacy_fit_identity_hashes(fit)
    return build_candidate_identity(
        candidate_id=candidate_id,
        candidate_version=candidate_version,
        ensemble_kind=ensemble_kind,
        ensemble_version=ensemble_version,
        pipeline_version=pipeline_version,
        league_id=league_id,
        baseline_component_id=baseline_component_id,
        component_ids=ids,
        component_manifests=manifests,
        weights=weights,
        calibration_configuration=calibration_configuration_from_mapping(
            calibration_payload if isinstance(calibration_payload, Mapping)
            else {},
            calibration_metadata_version=calibration_metadata_version),
        scoring_version=scoring_version,
        scoring_weights=scoring_weights,
        fit_information_cutoff=fit_information_cutoff,
        path_model_version=path_model_version,
        **fit_hashes,
    )


# ---------------------------------------------------------------------------
# Metadata payload candidate identity validation

def _metadata_weights(payload, weights_artifact):
    if isinstance(weights_artifact, Mapping):
        raw = weights_artifact.get("weights")
        if isinstance(raw, Mapping):
            return raw
    raw = payload.get("weights")
    if isinstance(raw, Mapping) and raw and all(
            not isinstance(v, Mapping) for v in raw.values()):
        return raw
    return None


def compact_candidate_identity_reference(identity):
    """Return a compact metadata reference to the canonical identity digest.

    The full canonical identity is deterministically reconstructible from the
    persisted weights/calibration/validation component/fit fields; storing only
    the digest and core labels avoids duplicating multi-kilobyte fit metadata
    in compact metadata artifacts.
    """
    normalized = normalize_candidate_identity(identity)
    reference = {
        "compactReference": True,
        "identityVersion": normalized["identityVersion"],
        "candidateIdentitySha256": normalized[
            CANDIDATE_IDENTITY_DIGEST_FIELD],
        "candidateId": normalized["candidateId"],
        "candidateVersion": normalized["candidateVersion"],
    }
    if normalized["pathModelVersion"] != DEFAULT_WEEKLY_PATH_MODEL_VERSION:
        reference["pathModelVersion"] = normalized["pathModelVersion"]
    return reference


def compact_binding_metadata_record(binding):
    """Compact metadata-only weekly candidate binding summary (no identities)."""
    if not isinstance(binding, Mapping):
        binding = {}
    record = {
        "identityStatus": binding.get("identityStatus"),
        "candidateIdentityMatched": binding.get("candidateIdentityMatched"),
        "identityEligibleForRelease": bool(
            binding.get("identityEligibleForRelease")),
        "fitRelation": binding.get("fitRelation"),
    }
    if binding.get("priorFrozenFit"):
        record["priorFrozenFit"] = True
    for key in ("expectedCandidateIdentitySha256",
                "resolvedCandidateIdentitySha256",
                "resolvedCandidateIdentitySource"):
        value = binding.get(key)
        if value not in (None, ""):
            record[key] = value
    for key in ("mismatchFields", "blockers"):
        values = list(binding.get(key) or [])
        if values:
            record[key] = values
    return record


def _reconstruct_identity_from_compact_reference(
        payload, reference, *, scoring_version=None, scoring_weights=None,
        component_ids=None, training_cutoff=None):
    errors = []
    weights_artifact = (payload.get("weights")
                        if isinstance(payload.get("weights"), Mapping) else {})
    validation = (payload.get("validation")
                  if isinstance(payload.get("validation"), Mapping) else {})
    raw_weights = _metadata_weights(payload, weights_artifact)
    ids = None
    for source in (reference.get("componentIds"),
                   payload.get("componentIds"),
                   weights_artifact.get("componentIds")):
        if source:
            ids = sorted({str(cid) for cid in source})
            break
    if ids is None and isinstance(raw_weights, Mapping):
        ids = sorted({str(cid) for cid in raw_weights})
    if not ids:
        return None, ["metadata_component_ids_missing_for_identity_reconstruction"]
    if not isinstance(raw_weights, Mapping):
        return None, ["metadata_weights_missing_for_identity_reconstruction"]
    try:
        normalized_weights = normalize_weights(raw_weights, ids)
    except ValueError as error:
        return None, [f"metadata_weights_identity_mismatch:{error}"]
    components_meta = validation.get("components")
    try:
        if isinstance(components_meta, Mapping) and components_meta:
            manifests = component_manifests_from_validated(
                {"components": components_meta}, ids)
        elif isinstance(payload.get("componentManifests"), (Mapping, list)):
            manifests = normalize_component_manifests(
                payload["componentManifests"], component_ids=ids)
        else:
            return None, [
                "metadata_component_manifests_missing_for_identity_reconstruction"]
    except ValueError as error:
        return None, [f"metadata_component_manifests_invalid:{error}"]
    calibration_block = payload.get("calibration")
    if not isinstance(calibration_block, Mapping):
        return None, ["metadata_calibration_missing_for_identity_reconstruction"]
    cal_config = calibration_configuration_from_mapping(calibration_block)
    if not (cal_config.get("thresholdsByBlock")
            or cal_config.get("calibrationIdentitySha256")
            or cal_config.get("calibrationFitManifestSha256")
            or cal_config.get("calibrationFitLedgerSha256")):
        return None, ["metadata_calibration_missing_for_identity_reconstruction"]
    candidate_id = (_text(reference.get("candidateId"))
                    or _text(payload.get("candidateId"))
                    or _text(weights_artifact.get("candidateId")))
    candidate_version = (_text(reference.get("candidateVersion"))
                         or _text(payload.get("candidateVersion"))
                         or _text(weights_artifact.get("candidateVersion")))
    ensemble_kind = (_text(reference.get("ensembleKind"))
                     or _text(weights_artifact.get("ensembleKind"))
                     or _text(validation.get("ensembleKind")))
    ensemble_version = (_text(payload.get("ensembleVersion"))
                        or _text(weights_artifact.get("ensembleVersion")))
    pipeline_version = (_text(payload.get("pipelineVersion"))
                        or _text(weights_artifact.get("pipelineVersion")))
    league_id = (_text(payload.get("leagueId"))
                 or _text(weights_artifact.get("leagueId"))
                 or _text(validation.get("leagueId")))
    baseline_component_id = (
        _text(reference.get("baselineComponentId"))
        or _text(payload.get("baselineComponentId"))
        or _text(weights_artifact.get("baselineComponentId"))
        or _text(validation.get("baselineComponentId")))
    if not candidate_id or not candidate_version or not ensemble_kind \
            or not ensemble_version or not pipeline_version \
            or not baseline_component_id:
        return None, ["metadata_identity_core_fields_missing"]
    resolved_scoring_version = (
        _text(reference.get("scoringVersion"))
        or _text(payload.get("scoringVersion"))
        or _text(weights_artifact.get("scoringVersion"))
        or _text(scoring_version))
    raw_scoring_weights = (
        payload.get("scoringWeights")
        or weights_artifact.get("scoringWeights")
        or scoring_weights)
    if not resolved_scoring_version or not isinstance(raw_scoring_weights, Mapping):
        return None, ["metadata_scoring_missing_for_identity_reconstruction"]
    try:
        normalized_scoring = normalize_scoring_weights(raw_scoring_weights)
    except ValueError as error:
        return None, [f"metadata_scoring_weights_invalid:{error}"]
    cutoff_values = []
    for value in (
        reference.get("fitInformationCutoff"),
        training_cutoff,
        payload.get("trainingCutoff"),
        (payload.get("fitManifest") or {}).get("fitInformationCutoff")
        if isinstance(payload.get("fitManifest"), Mapping) else None,
        weights_artifact.get("fitInformationCutoff"),
        (weights_artifact.get("fitManifest") or {}).get("fitInformationCutoff")
        if isinstance(weights_artifact.get("fitManifest"), Mapping) else None,
    ):
        if value in (None, ""):
            continue
        try:
            normalized = normalize_cutoff_value(
                value, label="metadata fitInformationCutoff")
        except ValueError as error:
            return None, [f"metadata_fit_cutoff_invalid:{error}"]
        if normalized not in cutoff_values:
            cutoff_values.append(normalized)
    if len(cutoff_values) != 1:
        return None, ["metadata_fit_cutoff_conflict_or_missing"]
    fit_identity = (weights_artifact.get("fitIdentity")
                    if isinstance(weights_artifact.get("fitIdentity"), Mapping)
                    else {})
    fit_manifest = weights_artifact.get("fitManifest")
    fit_manifest_sha = (sha256_canonical(fit_manifest)
                        if isinstance(fit_manifest, Mapping) else None)
    fit_identity_sha = fit_identity.get("fitIdentitySha256")
    fit_ledger_sha = (weights_artifact.get("fitLedgerSha256")
                      or fit_identity.get("fitLedgerSha256"))
    fit_ledger_input = (weights_artifact.get("fitLedgerInputDigest")
                        or fit_identity.get("fitLedgerInputDigest"))
    fit_case = (weights_artifact.get("fitLedgerCaseMembershipSha256")
                or fit_identity.get("caseMembershipSha256"))
    fit_outcome = (weights_artifact.get("fitLedgerOutcomeIdsSha256")
                   or fit_identity.get("fitOutcomeIdsSha256"))
    if fit_identity_sha is None and not fit_identity:
        legacy = _legacy_fit_identity_hashes(weights_artifact)
        fit_identity_sha = legacy.get("fit_identity_sha256")
        fit_manifest_sha = legacy.get("fit_manifest_sha256") or fit_manifest_sha
        fit_ledger_sha = legacy.get("fit_ledger_sha256")
        fit_ledger_input = legacy.get("fit_ledger_input_digest")
        fit_case = legacy.get("fit_case_membership_sha256")
        fit_outcome = legacy.get("fit_outcome_ids_sha256")
    try:
        built = build_candidate_identity(
            candidate_id=candidate_id,
            candidate_version=candidate_version,
            ensemble_kind=ensemble_kind,
            ensemble_version=ensemble_version,
            pipeline_version=pipeline_version,
            league_id=league_id or "",
            baseline_component_id=baseline_component_id,
            component_ids=ids,
            component_manifests=manifests,
            weights=normalized_weights,
            calibration_configuration=cal_config,
            scoring_version=resolved_scoring_version,
            scoring_weights=normalized_scoring,
            fit_information_cutoff=cutoff_values[0],
            path_model_version=reference.get("pathModelVersion")
            or DEFAULT_WEEKLY_PATH_MODEL_VERSION,
            fit_identity_sha256=fit_identity_sha,
            fit_ledger_sha256=fit_ledger_sha,
            fit_ledger_input_digest=fit_ledger_input,
            fit_case_membership_sha256=fit_case,
            fit_outcome_ids_sha256=fit_outcome,
            fit_manifest_sha256=fit_manifest_sha,
        )
    except ValueError as error:
        return None, [f"metadata_candidate_identity_reconstruction_failed:{error}"]
    stored_digest = (reference.get("candidateIdentitySha256")
                     if reference.get("candidateIdentitySha256") not in (None, "")
                     else payload.get("candidateIdentitySha256"))
    if stored_digest in (None, "") or not _HEX64_RE.fullmatch(
            str(stored_digest).strip().lower()):
        return None, ["metadata_candidate_identity_digest_missing"]
    if str(stored_digest).strip().lower() != built[
            CANDIDATE_IDENTITY_DIGEST_FIELD]:
        return None, ["metadata_candidate_identity_sha_mismatch"]
    for field in (
            "identityVersion", "candidateId", "candidateVersion",
            "ensembleKind", "pathModelVersion", "fitInformationCutoff",
            "scoringVersion", "componentIds", "baselineComponentId",
            "artifactSha256"):
        if field in reference and reference.get(field) not in (None, ""):
            if field == "componentIds":
                same = sorted(str(c) for c in reference[field]) == built[field]
            elif field == "artifactSha256":
                same = str(reference[field]).lower() == built[field]
            else:
                try:
                    same = canonical_json(reference[field]) == canonical_json(
                        built[field])
                except (TypeError, ValueError):
                    same = False
            if not same:
                errors.append(
                    f"metadata_candidate_identity_compact_{field}_mismatch")
    if errors:
        return None, errors
    return built, []


def candidate_identity_from_metadata_payload(
    payload, *, scoring_version=None, scoring_weights=None,
    component_ids=None, training_cutoff=None,
):
    """Validate/deduce the expected candidate identity stored in metadata.

    Returns ``(identity_or_None, errors)``.  Structural fit identity is only
    accepted when explicitly carried as ``candidateIdentity`` and it agrees
    with the payload's own weights/calibration/scoring/fit fields.  Compact
    digest references are reconstructed from those persisted fields.  Older
    artifacts without that explicit identity remain readable as unbound
    diagnostic metadata (identity ``None``) unless they claim authority.
    """
    if not isinstance(payload, Mapping):
        return None, ["metadata payload must be a mapping"]
    explicit = payload.get("candidateIdentity")
    if explicit is None:
        return None, []
    if not isinstance(explicit, Mapping):
        return None, ["metadata_candidate_identity_invalid:not a mapping"]
    is_compact = bool(
        explicit.get("compactReference") is True
        or "componentManifests" not in explicit
        or "calibrationConfiguration" not in explicit)
    if is_compact:
        identity, reconstruct_errors = _reconstruct_identity_from_compact_reference(
            payload, explicit, scoring_version=scoring_version,
            scoring_weights=scoring_weights, component_ids=component_ids,
            training_cutoff=training_cutoff)
        if reconstruct_errors:
            return None, reconstruct_errors
    else:
        try:
            identity = normalize_candidate_identity(
                explicit, label="metadata candidateIdentity")
        except ValueError as error:
            return None, [f"metadata_candidate_identity_invalid:{error}"]
    errors = []
    weights_artifact = (payload.get("weights")
                        if isinstance(payload.get("weights"), Mapping) else {})
    raw_weights = _metadata_weights(payload, weights_artifact)
    if isinstance(raw_weights, Mapping):
        try:
            normalized_weights = normalize_weights(raw_weights,
                                                   identity["componentIds"])
        except ValueError as error:
            errors.append(f"metadata_weights_identity_mismatch:{error}")
        else:
            if canonical_json(normalized_weights) != canonical_json(
                    identity["weights"]):
                errors.append("metadata_weights_identity_mismatch")
    payload_component_ids = payload.get("componentIds") or \
        weights_artifact.get("componentIds")
    if payload_component_ids is not None:
        if sorted({str(cid) for cid in payload_component_ids}) != \
                identity["componentIds"]:
            errors.append("metadata_component_ids_identity_mismatch")
    if component_ids is not None:
        if sorted({str(cid) for cid in component_ids}) != \
                identity["componentIds"]:
            errors.append("metadata_component_ids_identity_mismatch")
    payload_scoring_version = (
        payload.get("scoringVersion")
        or weights_artifact.get("scoringVersion")
        or scoring_version)
    if payload_scoring_version not in (None, "") and \
            str(payload_scoring_version) != identity["scoringVersion"]:
        errors.append("metadata_scoring_version_identity_mismatch")
    payload_scoring_weights = (
        payload.get("scoringWeights")
        or weights_artifact.get("scoringWeights")
        or scoring_weights)
    if isinstance(payload_scoring_weights, Mapping) and payload_scoring_weights:
        try:
            normalized_scoring = normalize_scoring_weights(payload_scoring_weights)
        except ValueError as error:
            errors.append(f"metadata_scoring_weights_invalid:{error}")
        else:
            if canonical_json(normalized_scoring) != canonical_json(
                    identity["scoringWeights"]):
                errors.append("metadata_scoring_weights_identity_mismatch")
    cutoff_candidates = []
    for value in (
        training_cutoff,
        payload.get("trainingCutoff"),
        (payload.get("fitManifest") or {}).get("fitInformationCutoff")
        if isinstance(payload.get("fitManifest"), Mapping) else None,
        weights_artifact.get("fitInformationCutoff"),
        (weights_artifact.get("fitManifest") or {}).get("fitInformationCutoff")
        if isinstance(weights_artifact.get("fitManifest"), Mapping) else None,
    ):
        if value in (None, ""):
            continue
        try:
            normalized = normalize_cutoff_value(value, label="metadata fit cutoff")
        except ValueError as error:
            errors.append(f"metadata_fit_cutoff_invalid:{error}")
            continue
        if normalized not in cutoff_candidates:
            cutoff_candidates.append(normalized)
    if len(cutoff_candidates) > 1:
        errors.append("metadata_fit_cutoff_conflict")
    elif cutoff_candidates and cutoff_candidates[0] != \
            identity["fitInformationCutoff"]:
        errors.append("metadata_fit_cutoff_identity_mismatch")
    calibration = payload.get("calibration")
    if isinstance(calibration, Mapping):
        derived_calibration = calibration_configuration_from_mapping(calibration)
        if canonical_json(derived_calibration) != canonical_json(
                identity["calibrationConfiguration"]):
            # Older/minimal calibration summaries may omit the fit artifact
            # fields; only reject when the block carries substantive fit
            # calibration data that disagrees.
            substantive = bool(
                derived_calibration.get("thresholdsByBlock")
                or derived_calibration.get("calibrationIdentitySha256")
                or derived_calibration.get("calibrationFitManifestSha256"))
            if substantive:
                errors.append("metadata_calibration_identity_mismatch")
    fit_identity = (weights_artifact.get("fitIdentity")
                    if isinstance(weights_artifact.get("fitIdentity"), Mapping)
                    else {})
    fit_identity_sha = fit_identity.get("fitIdentitySha256")
    if fit_identity_sha not in (None, "") and \
            str(fit_identity_sha).lower() != identity["fitIdentitySha256"]:
        errors.append("metadata_fit_identity_sha_mismatch")
    fit_ledger_sha = (weights_artifact.get("fitLedgerSha256")
                      or fit_identity.get("fitLedgerSha256"))
    if fit_ledger_sha not in (None, "") and \
            str(fit_ledger_sha).lower() != identity["fitLedgerSha256"]:
        errors.append("metadata_fit_ledger_sha_mismatch")
    fit_manifest = weights_artifact.get("fitManifest")
    if isinstance(fit_manifest, Mapping):
        if sha256_canonical(fit_manifest) != identity["fitManifestSha256"]:
            errors.append("metadata_fit_manifest_sha_mismatch")
    validation_components = (
        (payload.get("validation") or {}).get("components")
        if isinstance(payload.get("validation"), Mapping) else None)
    if isinstance(validation_components, Mapping) and validation_components:
        try:
            manifests = component_manifests_from_validated(
                {"components": validation_components},
                identity["componentIds"])
        except ValueError as error:
            errors.append(f"metadata_component_manifests_invalid:{error}")
        else:
            if canonical_json(manifests) != canonical_json(
                    identity["componentManifests"]):
                errors.append("metadata_component_manifests_identity_mismatch")
    return identity, sorted(set(errors))


# ---------------------------------------------------------------------------
# Fresh weekly resolution / binding evaluation

def _extract_validator_identity(validation_result):
    if not isinstance(validation_result, Mapping):
        return None, None, None
    for key in ("resolvedCandidateIdentity", "freshCandidateIdentity",
                "resolvedWeeklyCandidateIdentity"):
        candidate = validation_result.get(key)
        if isinstance(candidate, Mapping):
            try:
                identity = normalize_candidate_identity(
                    candidate, label=f"weekly validator {key}")
            except ValueError as error:
                return None, f"weekly_gate.validate_weekly_gate_summary.{key}", str(error)
            declared_sha = validation_result.get(
                "resolvedCandidateIdentitySha256")
            if declared_sha not in (None, "") and \
                    str(declared_sha).lower() != identity[
                        CANDIDATE_IDENTITY_DIGEST_FIELD]:
                return (None,
                        f"weekly_gate.validate_weekly_gate_summary.{key}",
                        "resolvedCandidateIdentitySha256 disagrees with fresh identity")
            return identity, f"weekly_gate.validate_weekly_gate_summary.{key}", None
    return None, None, None


def _load_manifest_candidate_export(manifest, manifest_base_dir):
    candidate = manifest.get("candidate") if isinstance(manifest, Mapping) else None
    if not isinstance(candidate, Mapping):
        return None, None, ["weekly_manifest_candidate_missing"]
    export_ref = (candidate.get("forecastExport")
                  or candidate.get("forecastExportPath")
                  or candidate.get("candidateForecastExport"))
    export_sha = (candidate.get("forecastExportSha256")
                  or candidate.get("candidateForecastExportSha256"))
    if isinstance(export_ref, Mapping):
        export = dict(export_ref)
        actual_sha = sha256_canonical(export)
    elif isinstance(export_ref, (str, Path)):
        path = Path(str(export_ref))
        if not path.is_absolute() and manifest_base_dir:
            path = Path(manifest_base_dir) / path
        if not path.is_file():
            return None, None, ["weekly_candidate_export_missing"]
        raw = path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        try:
            export = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, None, ["weekly_candidate_export_invalid_json"]
    else:
        return None, None, ["weekly_candidate_export_missing"]
    if not isinstance(export, Mapping):
        return None, None, ["weekly_candidate_export_invalid"]
    blockers = []
    if export_sha not in (None, ""):
        if not _HEX64_RE.fullmatch(str(export_sha)):
            blockers.append("weekly_candidate_export_sha_invalid")
        elif str(export_sha).lower() != actual_sha:
            blockers.append("weekly_candidate_export_sha_mismatch")
    return dict(export), actual_sha, blockers


def _identity_field_matches(identity, field, value):
    if value in (None, ""):
        return True
    if field == "fitInformationCutoff":
        try:
            return normalize_cutoff_value(
                value, label="candidate fitInformationCutoff") == \
                identity["fitInformationCutoff"]
        except ValueError:
            return False
    if field == "scoringWeights":
        try:
            return canonical_json(normalize_scoring_weights(value)) == \
                canonical_json(identity["scoringWeights"])
        except ValueError:
            return False
    if field in ("candidateIdentitySha256",):
        return _HEX64_RE.fullmatch(str(value)) is not None and \
            str(value).lower() == identity[CANDIDATE_IDENTITY_DIGEST_FIELD]
    if field in ("weightsSha256", "calibrationSha256", "fitIdentitySha256",
                 "fitLedgerSha256", "componentManifestsSha256"):
        return _HEX64_RE.fullmatch(str(value)) is not None and \
            str(value).lower() == identity.get(field)
    return str(value) == str(identity.get(field))


def _verify_manifest_export_identity(manifest, manifest_base_dir, identity):
    """Prove the weekly manifest/export/rows were produced by this fit."""
    blockers = []
    candidate = manifest.get("candidate") if isinstance(manifest, Mapping) else None
    if not isinstance(candidate, Mapping):
        return ["weekly_manifest_candidate_missing"]
    top_fields = (
        "candidateId", "candidateVersion", "artifactSha256",
        "fitInformationCutoff", "scoringVersion", "scoringWeights",
        "pathModelVersion",
    )
    for field in top_fields:
        value = candidate.get(field)
        if value in (None, ""):
            if field in ("pathModelVersion", "scoringWeights"):
                continue
            continue
        if field == "artifactSha256":
            if not _identity_field_matches(identity, "artifactSha256", value):
                blockers.append("weekly_manifest_identity_artifact_mismatch")
            continue
        if not _identity_field_matches(identity, field, value):
            blockers.append(f"weekly_manifest_identity_{field}_mismatch")
    export, _actual_sha, export_blockers = _load_manifest_candidate_export(
        manifest, manifest_base_dir)
    blockers.extend(export_blockers)
    if export is None:
        return sorted(set(blockers))
    export_identity = export.get("candidateIdentity")
    export_bound = False
    if export_identity is not None:
        try:
            normalized_export_identity = normalize_candidate_identity(
                export_identity, label="weekly export candidateIdentity")
        except ValueError as error:
            blockers.append(f"weekly_export_candidate_identity_invalid:{error}")
        else:
            if canonical_json(normalized_export_identity) != canonical_json(
                    identity):
                blockers.append("weekly_export_candidate_identity_mismatch")
            else:
                export_bound = True
    if export.get("candidateIdentitySha256") not in (None, ""):
        if _identity_field_matches(identity, "candidateIdentitySha256",
                                   export.get("candidateIdentitySha256")):
            export_bound = True
        else:
            blockers.append("weekly_export_candidate_identity_sha_mismatch")
    for field in (
            "candidateId", "candidateVersion", "artifactSha256",
            "fitInformationCutoff", "scoringVersion", "scoringWeights",
            "weightsSha256", "calibrationSha256", "fitIdentitySha256",
            "fitLedgerSha256", "componentManifestsSha256",
            "candidateIdentitySha256", "pathModelVersion"):
        value = export.get(field)
        if value in (None, ""):
            continue
        if field in ("weightsSha256", "calibrationSha256", "fitIdentitySha256",
                     "fitLedgerSha256", "componentManifestsSha256",
                     "candidateIdentitySha256"):
            export_bound = True
        if not _identity_field_matches(identity, field, value):
            blockers.append(f"weekly_export_identity_{field}_mismatch")
    rows = export.get("rows")
    if rows is None and isinstance(export.get("forecasts"), list):
        rows = export.get("forecasts")
    if not isinstance(rows, list):
        blockers.append("weekly_export_rows_missing")
        return sorted(set(blockers))
    # A non-empty rows list alone does not prove the export was produced by
    # this fit: at least one row (or the export header) must carry a strong
    # identity/hash binding field that matches the expected identity.
    row_bound = False
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            blockers.append(f"weekly_export_row_{index}_invalid")
            continue
        row_identity = row.get("candidateIdentity")
        if row_identity is not None:
            try:
                normalized_row = normalize_candidate_identity(
                    row_identity, label=f"weekly export row #{index} identity")
            except ValueError as error:
                blockers.append(
                    f"weekly_export_row_identity_invalid:{index}:{error}")
            else:
                if canonical_json(normalized_row) != canonical_json(identity):
                    blockers.append(
                        f"weekly_export_row_identity_mismatch:{index}")
                else:
                    row_bound = True
        for field in (
                "candidateId", "candidateVersion", "artifactSha256",
                "fitInformationCutoff", "scoringVersion", "scoringWeights",
                "weightsSha256", "calibrationSha256", "fitIdentitySha256",
                "fitLedgerSha256", "componentManifestsSha256",
                "candidateIdentitySha256", "pathModelVersion"):
            value = row.get(field)
            if value in (None, ""):
                continue
            if field in ("weightsSha256", "calibrationSha256",
                         "fitIdentitySha256", "fitLedgerSha256",
                         "componentManifestsSha256",
                         "candidateIdentitySha256"):
                row_bound = True
            if not _identity_field_matches(identity, field, value):
                blockers.append(f"weekly_export_row_identity_{field}_mismatch:{index}")
    if not export_bound and not row_bound:
        blockers.append("weekly_export_not_bound_to_candidate_identity")
    return sorted(set(blockers))


def _fresh_identity_from_resolution(resolution, manifest):
    """Extract freshly resolved candidate identity from a resolver result."""
    if not isinstance(resolution, Mapping):
        return None, None, ["weekly_resolution_invalid"]
    for key in ("resolvedCandidateIdentity", "freshCandidateIdentity",
                "candidateIdentity"):
        candidate_identity = resolution.get(key)
        if isinstance(candidate_identity, Mapping):
            try:
                identity = normalize_candidate_identity(
                    candidate_identity, label=f"weekly resolution {key}")
            except ValueError as error:
                return None, None, [f"weekly_resolved_identity_invalid:{error}"]
            manifest_candidate = (manifest.get("candidate")
                                  if isinstance(manifest, Mapping) else None)
            manifest_base = (
                (resolution.get("manifestSource") or {}).get("baseDir")
                if isinstance(resolution.get("manifestSource"), Mapping) else None)
            blockers = _verify_manifest_export_identity(
                manifest, manifest_base, identity)
            if blockers:
                return None, None, blockers
            return identity, f"weekly_gate.resolve_reference_manifest.{key}", []
    manifest_candidate = (manifest.get("candidate")
                          if isinstance(manifest, Mapping) else None)
    if not isinstance(manifest_candidate, Mapping):
        return None, None, ["weekly_manifest_candidate_missing"]
    raw_identity = manifest_candidate.get("candidateIdentity")
    if not isinstance(raw_identity, Mapping):
        return None, None, ["weekly_manifest_candidate_identity_missing"]
    try:
        identity = normalize_candidate_identity(
            raw_identity, label="weekly manifest candidateIdentity")
    except ValueError as error:
        return None, None, [f"weekly_manifest_candidate_identity_invalid:{error}"]
    declared_digest = manifest_candidate.get("candidateIdentitySha256")
    if declared_digest not in (None, ""):
        if str(declared_digest).lower() != identity[
                CANDIDATE_IDENTITY_DIGEST_FIELD]:
            return None, None, [
                "weekly_manifest_candidate_identity_sha_mismatch"]
    manifest_base = (
        (resolution.get("manifestSource") or {}).get("baseDir")
        if isinstance(resolution.get("manifestSource"), Mapping) else None)
    blockers = _verify_manifest_export_identity(manifest, manifest_base, identity)
    if blockers:
        return None, None, blockers
    return (identity, "weekly_gate.resolve_reference_manifest.referenceManifest",
            [])


def resolve_fresh_weekly_candidate_identity(
    summary, *, evidence_kind=None, base_dir=None,
    validation_result=None, summary_validation=None,
):
    """Return fresh weekly candidate identity and resolution provenance.

    Uses the fresh identity returned by D04b's ``validate_weekly_gate_summary``
    when available.  Otherwise independently re-resolves the canonical
    reference manifest embedded in the summary binding (never trusting caller
    labels or a digest copied from the summary itself).
    """
    validation = validation_result
    if validation is None:
        validation = summary_validation
    identity, source, error = _extract_validator_identity(validation)
    if identity is not None:
        return {
            "identity": identity,
            "source": source,
            "freshResolution": True,
            "errors": [],
        }
    if error is not None:
        return {
            "identity": None,
            "source": source,
            "freshResolution": True,
            "errors": [f"weekly_validator_identity_invalid:{error}"],
        }
    if not isinstance(summary, Mapping):
        return {
            "identity": None,
            "source": None,
            "freshResolution": False,
            "errors": ["weekly_summary_not_mapping"],
        }
    binding = summary.get("binding") or summary.get("canonicalSummaryBinding")
    if not isinstance(binding, Mapping):
        return {
            "identity": None,
            "source": None,
            "freshResolution": False,
            "errors": ["weekly_candidate_identity_unbound_no_canonical_binding"],
        }
    manifest = binding.get("referenceManifest")
    manifest_base = base_dir or binding.get("baseDir")
    if not isinstance(manifest, Mapping):
        manifest_path = binding.get("manifestPath")
        if manifest_path in (None, ""):
            return {
                "identity": None,
                "source": None,
                "freshResolution": False,
                "errors": ["weekly_binding_missing_reference_manifest"],
            }
        path = Path(str(manifest_path))
        if not path.is_absolute() and manifest_base:
            path = Path(str(manifest_base)) / path
        if not path.is_file():
            return {
                "identity": None,
                "source": None,
                "freshResolution": False,
                "errors": ["weekly_reference_manifest_missing"],
            }
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            return {
                "identity": None,
                "source": None,
                "freshResolution": False,
                "errors": [f"weekly_reference_manifest_unreadable:{error}"],
            }
        if manifest_base in (None, ""):
            manifest_base = str(path.resolve().parent)
    expected_manifest_sha = (
        binding.get("manifestCanonicalSha256") or binding.get("manifestSha256"))
    if expected_manifest_sha not in (None, ""):
        if str(expected_manifest_sha).lower() != sha256_canonical(manifest):
            return {
                "identity": None,
                "source": None,
                "freshResolution": False,
                "errors": ["weekly_summary_manifest_digest_mismatch"],
            }
    from . import weekly_gate as wg
    effective_kind = (
        evidence_kind or summary.get("evidenceKind")
        or manifest.get("evidenceKind") or "synthetic_fixture")
    try:
        resolution = wg.resolve_reference_manifest(
            manifest, base_dir=manifest_base, validation_mode="production",
            evidence_kind=effective_kind)
    except Exception as error:
        return {
            "identity": None,
            "source": "weekly_gate.resolve_reference_manifest",
            "freshResolution": False,
            "errors": [f"weekly_fresh_resolution_failed:{error}"],
        }
    identity, source, errors = _fresh_identity_from_resolution(
        resolution, manifest)
    return {
        "identity": identity,
        "source": source,
        "freshResolution": errors == [],
        "errors": errors,
    }


def evaluate_weekly_candidate_binding(
    summary, *, expected_candidate_identity=None, evidence_kind=None,
    base_dir=None, summary_validation=None,
):
    """Validate that fresh weekly evidence belongs to the expected candidate."""
    expected = expected_candidate_identity
    normalized_expected = None
    expected_error = None
    if expected is not None:
        try:
            normalized_expected = normalize_candidate_identity(
                expected, label="expected candidate identity")
        except ValueError as error:
            expected_error = str(error)
    fresh = resolve_fresh_weekly_candidate_identity(
        summary, evidence_kind=evidence_kind, base_dir=base_dir,
        summary_validation=summary_validation)
    resolved = fresh.get("identity")
    if normalized_expected is None:
        status = ("expected_identity_invalid" if expected_error is not None
                  else "missing_expected_identity")
        blockers = ["weekly_expected_candidate_identity_invalid"
                    if expected_error is not None
                    else "weekly_expected_candidate_identity_missing"]
        reasons = [
            expected_error if expected_error is not None else
            "trusted game-level workflow did not supply expected candidate "
            "identity; weekly evidence cannot qualify this release"
        ]
        if fresh.get("errors"):
            reasons.extend(str(item) for item in fresh["errors"])
        result = {
            "bindingVersion": CANDIDATE_BINDING_CONTRACT_VERSION,
            "identityVersion": CANDIDATE_IDENTITY_VERSION,
            "expectedCandidateIdentity": None,
            "expectedCandidateIdentitySha256": None,
            "resolvedCandidateIdentity": copy.deepcopy(resolved),
            "resolvedCandidateIdentitySha256": (
                resolved[CANDIDATE_IDENTITY_DIGEST_FIELD]
                if isinstance(resolved, Mapping) else None),
            "resolvedCandidateIdentitySource": fresh.get("source"),
            "resolvedCandidateIdentityFreshResolution": bool(
                fresh.get("freshResolution")),
            "resolvedCandidateIdentityErrors": list(fresh.get("errors") or []),
            "candidateIdentityMatched": False if expected_error else None,
            "identityStatus": status,
            "mismatchFields": [],
            "ineligibilityClasses": [status],
            "fitRelation": status,
            "priorFrozenFit": False,
            "identityEligibleForRelease": False,
            "releaseEligible": False,
            "blockers": blockers,
            "reasons": reasons,
        }
        return result
    if resolved is None:
        comparison = compare_candidate_identities(normalized_expected, None)
        blockers = list(comparison.get("blockers") or [])
        reasons = list(comparison.get("reasons") or [])
        reasons.extend(str(item) for item in (fresh.get("errors") or []))
        result = {
            "bindingVersion": CANDIDATE_BINDING_CONTRACT_VERSION,
            "identityVersion": CANDIDATE_IDENTITY_VERSION,
            "expectedCandidateIdentity": copy.deepcopy(normalized_expected),
            "expectedCandidateIdentitySha256": normalized_expected[
                CANDIDATE_IDENTITY_DIGEST_FIELD],
            "resolvedCandidateIdentity": None,
            "resolvedCandidateIdentitySha256": None,
            "resolvedCandidateIdentitySource": fresh.get("source"),
            "resolvedCandidateIdentityFreshResolution": bool(
                fresh.get("freshResolution")),
            "resolvedCandidateIdentityErrors": list(fresh.get("errors") or []),
            "candidateIdentityMatched": False,
            "identityStatus": comparison["identityStatus"],
            "mismatchFields": [],
            "ineligibilityClasses": comparison["ineligibilityClasses"],
            "fitRelation": comparison["fitRelation"],
            "priorFrozenFit": False,
            "identityEligibleForRelease": False,
            "releaseEligible": False,
            "blockers": blockers,
            "reasons": reasons,
        }
        return result
    comparison = compare_candidate_identities(normalized_expected, resolved)
    matched = bool(comparison.get("matched"))
    blockers = list(comparison.get("blockers") or [])
    if not matched and fresh.get("errors"):
        blockers.extend(str(item) for item in fresh["errors"])
    reasons = list(comparison.get("reasons") or [])
    if not matched and fresh.get("errors"):
        reasons.extend(str(item) for item in fresh["errors"])
    eligible = bool(matched and comparison.get("identityStatus") == "matched")
    return {
        "bindingVersion": CANDIDATE_BINDING_CONTRACT_VERSION,
        "identityVersion": CANDIDATE_IDENTITY_VERSION,
        "expectedCandidateIdentity": copy.deepcopy(normalized_expected),
        "expectedCandidateIdentitySha256": normalized_expected[
            CANDIDATE_IDENTITY_DIGEST_FIELD],
        "resolvedCandidateIdentity": copy.deepcopy(resolved),
        "resolvedCandidateIdentitySha256": resolved[
            CANDIDATE_IDENTITY_DIGEST_FIELD],
        "resolvedCandidateIdentitySource": fresh.get("source"),
        "resolvedCandidateIdentityFreshResolution": bool(
            fresh.get("freshResolution")),
        "resolvedCandidateIdentityErrors": list(fresh.get("errors") or []),
        "candidateIdentityMatched": matched,
        "identityStatus": comparison.get("identityStatus"),
        "mismatchFields": list(comparison.get("mismatchFields") or []),
        "ineligibilityClasses": list(
            comparison.get("ineligibilityClasses") or []),
        "fitRelation": comparison.get("fitRelation"),
        "priorFrozenFit": bool(comparison.get("priorFrozenFit")),
        "identityEligibleForRelease": eligible,
        "releaseEligible": eligible,
        "blockers": sorted(set(str(item) for item in blockers)),
        "reasons": list(dict.fromkeys(str(item) for item in reasons)),
    }


def compact_binding_fields(binding):
    """Return compact additive result fields for activation/metadata consumers."""
    if not isinstance(binding, Mapping):
        binding = {}
    return {
        "weeklyCandidateIdentityBinding": copy.deepcopy(binding),
        "weeklyCandidateIdentityMatched": binding.get("candidateIdentityMatched"),
        "weeklyCandidateIdentityStatus": binding.get("identityStatus"),
        "weeklyCandidateIdentityEligibleForRelease": bool(
            binding.get("identityEligibleForRelease")),
        "weeklyCandidateIdentityMismatchFields": list(
            binding.get("mismatchFields") or []),
        "weeklyCandidateIdentityBlockers": list(
            binding.get("blockers") or []),
        "weeklyCandidateIdentityFitRelation": binding.get("fitRelation"),
        "weeklyCandidateIdentityPriorFrozenFit": bool(
            binding.get("priorFrozenFit")),
    }


def strip_weekly_identity_annotations(summary):
    """Return a copy of a weekly result without D04c annotation fields."""
    if not isinstance(summary, Mapping):
        return copy.deepcopy(summary)
    return {
        key: copy.deepcopy(value)
        for key, value in summary.items()
        if key not in WEEKLY_IDENTITY_ANNOTATION_KEYS
    }


def expected_identity_from_weekly_manifest(manifest):
    """Return canonical identity declared in a reference manifest candidate."""
    if not isinstance(manifest, Mapping):
        return None
    candidate = manifest.get("candidate")
    if not isinstance(candidate, Mapping):
        return None
    raw = candidate.get("candidateIdentity")
    if not isinstance(raw, Mapping):
        return None
    return normalize_candidate_identity(
        raw, label="weekly manifest candidateIdentity")
