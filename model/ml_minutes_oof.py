"""Corrective A09a: fold-specific minutes/overtime OOF artifacts and exposure.

This module owns the corrected, earlier-only fold fitting/export path for the
boosted regulation/overtime minutes head (Part II task 4 design), plus the
shared deterministic exposure fixture contract consumed by downstream shooting
(A09b), non-shooting count (A09c) and composer (A09d) heads.

Design boundaries
-----------------
* The legacy ``ml_minutes`` head, CLI commands, candidate versions and
  artifact writer remain unchanged.  This module wraps them with corrected
  point-in-time fold membership from the A01b corrected split manifest,
  earlier-only tuning, A01c artifact/evidence validation, A05 physical
  exposure invariants, A16a/b canonical minutes scoring contract, A17a/b
  shared evidence classification, A06a/b portable hash-listed artifacts and
  A10a artifact cutoff/cutoff-role semantics.
* Nothing here activates a candidate or modifies the ordinary forecast,
  scoring, constraints, refresh or retention paths.  Artifacts are read-only
  inference inputs.
* When no genuine authorized corrected dataset is available, a complete
  working bundle can be generated from deterministic synthetic records.  Such
  bundles carry explicit ``syntheticOnly=true``, ``notRealEvidence=true`` and
  ``evidenceKind="synthetic_fixture_not_real_oof"`` labels and are rejected by
  the production loader unless fixture consumption is explicitly requested.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import checksums
from . import grading_evidence
from . import ml_features as mf
from . import ml_minutes as mm
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import replay_origin as replay
from . import scoring_line as sl

OOF_MODULE_VERSION = "pit-minutes-oof-1"
OOF_ARTIFACT_VERSION = "pit-minutes-oof-artifact-1"
OOF_BUNDLE_VERSION = "pit-minutes-oof-bundle-1"
OOF_TUNING_VERSION = "pit-minutes-oof-tuning-1"
OOF_FIXTURE_VERSION = "pit-minutes-oof-exposure-1"
OOF_EXPOSURE_RNG_STREAM = "pit-minutes-oof-exposure-1"
OOF_BUNDLE_MANIFEST_NAME = "minutes-oof-manifest.json"
OOF_SHA256SUMS_NAME = "SHA256SUMS"
OOF_CANDIDATE_VERSION = "pit-minutes-oof-1"
OOF_CALIBRATION_VERSION = "minutes-uncalibrated-identity-1"
OOF_PREPROCESSING_VERSION = "pit-minutes-preprocessing-1"
OOF_ARTIFACT_KIND = "minutes-oof-fold"
OOF_EVIDENCE_REAL = "real_oof"
OOF_EVIDENCE_SYNTHETIC = "synthetic_fixture_not_real_oof"
OOF_FOLD_SEED_BASE = 20261220
OOF_DEFAULT_DRAW_COUNT = 16
OOF_DEFAULT_MODEL_DRAW_COUNT = 320
OOF_FIXTURE_TIMESTAMP = "2026-12-22T13:27:41+00:00"

OOF_REQUIRED_ARTIFACT_CUTOFF_ROLES = ("component", "calibration_transform",
                                      "donor_reference", "preprocessing")
OOF_SYNTHETIC_BLOCKERS = (
    "synthetic_fixture_only_not_real_oof",
    "checkpoint3_authoritative_frozen_corrected_dataset_absent",
    "no_authoritative_historical_origin_roster_or_schedule_revisions",
    "real_exports_require_authorized_frozen_evidence",
)
OOF_ACTIONS = frozenset({
    "minutes-oof-fit",
    "minutes-oof-export-fixtures",
    "minutes-oof-verify",
    "minutes-oof-build-synthetic-fixture",
})


class MinutesOOFError(ValueError):
    """Base error for corrected minutes OOF artifact operations."""


class MinutesOOFVersionError(MinutesOOFError):
    """Raised when an artifact/fixture fails version or contract validation."""


class MinutesOOFCutoffError(MinutesOOFError):
    """Raised when a fit/cutoff/evidence boundary would leak later data."""


# ---------------------------------------------------------------------------
# Small JSON / hashing helpers
def _canonical_sha256(value):
    return replay.canonical_sha256(value)


def _sha256_file(path):
    return checksums.raw_file_sha256(Path(path))


def _json_safe(value):
    return mm._json_safe(value)


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), ensure_ascii=False, indent=2,
                      sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _file_record(path):
    path = Path(path)
    return {"bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path)}


def _parse_csv(value):
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple)):
        items = value
    else:
        items = str(value).split(",")
    return [str(item).strip() for item in items if str(item).strip()]


def _scoring_config(scoring):
    scoring = str(scoring or "primary")
    if scoring == "alternate":
        return {"option": "alternate", "weights": dict(mr.ALTERNATE_WEIGHTS),
                "scoringVersion": mr.ALTERNATE_SCORING_VERSION}
    if scoring in ("minute", "minute_weighted"):
        return {"option": "minute_weighted",
                "weights": dict(mr.MINUTE_WEIGHTS),
                "scoringVersion": mr.MINUTE_SCORING_VERSION}
    if scoring == "primary":
        return {"option": "primary", "weights": dict(mr.PRIMARY_WEIGHTS),
                "scoringVersion": mr.PRIMARY_SCORING_VERSION}
    raise ValueError(f"unsupported scoring option: {scoring!r}")


# ---------------------------------------------------------------------------
# Shared A17a/A17b outcome evidence classification for minutes training
def _outcome_known_timestamp(outcome):
    """Return the recorded UTC availability timestamp of an outcome revision."""
    if not isinstance(outcome, dict):
        return None
    for key in ("revisionAvailableAt", "revisionKnownFrom"):
        raw = outcome.get(key)
        if raw in (None, ""):
            continue
        try:
            if replay._is_date_only_cutoff(raw):
                return replay.resolve_cutoff(
                    raw, label=key)["latestAllowedInputAvailability"]
            return replay.canonical_timestamp(raw, label=key)
        except ValueError:
            return None
    prov = outcome.get("revisionProvenance")
    if isinstance(prov, dict):
        for key in ("availableAt", "knownFrom"):
            raw = prov.get(key)
            if raw in (None, ""):
                continue
            try:
                if replay._is_date_only_cutoff(raw):
                    return replay.resolve_cutoff(
                        raw, label=f"revisionProvenance.{key}")[
                            "latestAllowedInputAvailability"]
                return replay.canonical_timestamp(
                    raw, label=f"revisionProvenance.{key}")
            except ValueError:
                return None
    return None


def _target_known_timestamp(target):
    if not isinstance(target, dict):
        return None
    for key in ("knownFrom", "availableAt", "revisionKnownFrom"):
        raw = target.get(key)
        if raw in (None, ""):
            continue
        try:
            if replay._is_date_only_cutoff(raw):
                return replay.resolve_cutoff(
                    raw, label=f"minutesTarget.{key}")[
                        "latestAllowedInputAvailability"]
            return replay.canonical_timestamp(raw, label=f"minutesTarget.{key}")
        except ValueError:
            return None
    return None


def classify_minutes_training_outcomes(outcomes, *, scoring_weights=None,
                                       require_authoritative=True,
                                       allowed_outcome_ids=None):
    """Classify outcomes through A17a/b for minutes-head training labels.

    Minutes labels only require verified appearance/played evidence plus the
    corrected authoritative scoring evidence policy: non-played, unknown,
    corrupt, incomplete-line and (under the active discipline weights)
    provisional-unverified-discipline outcomes are excluded from authoritative
    training membership and counted with structured reasons.
    """
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    allowed = (None if allowed_outcome_ids is None
               else {str(item) for item in allowed_outcome_ids})
    eligible = {}
    excluded = {}
    counts = Counter()
    for oid in sorted(outcomes):
        oid = str(oid)
        if allowed is not None and oid not in allowed:
            continue
        outcome = outcomes[oid]
        if not isinstance(outcome, dict):
            excluded[oid] = {"reason": "outcome_not_mapping"}
            counts["excluded:outcome_not_mapping"] += 1
            continue
        classification = grading_evidence.ml_outcome_classification(
            outcome, weights)
        evidence = grading_evidence.evidence_summary(classification)
        result_state = classification.get("resultState")
        if not mf.is_regular_season_game(outcome.get("gameId")):
            excluded[oid] = {
                "reason": "non_regular_season",
                "resultState": result_state,
                "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
            }
            counts["excluded:non_regular_season"] += 1
            continue
        if result_state != "verified_played":
            reason = f"result_state_{result_state or 'unknown'}"
            excluded[oid] = {
                "reason": reason,
                "resultState": result_state,
                "gradeAvailability": evidence.get("gradeAvailability"),
                "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
                "reasons": list(evidence.get("reasons") or []),
            }
            counts[f"excluded:{reason}"] += 1
            continue
        minutes = mm._finite_number(outcome.get("minutes"))
        if minutes is None or minutes <= 0.0:
            reason = "nonpositive_or_missing_minutes"
            excluded[oid] = {"reason": reason, "resultState": result_state}
            counts[f"excluded:{reason}"] += 1
            continue
        authoritative = grading_evidence.is_authoritative_played(classification)
        provisional = grading_evidence.is_provisional_played(classification)
        if require_authoritative and not authoritative:
            reason = ("provisional_unverified_discipline" if provisional
                      else "scoring_evidence_unavailable_or_unverified")
            excluded[oid] = {
                "reason": reason,
                "resultState": result_state,
                "gradeAvailability": evidence.get("gradeAvailability"),
                "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
                "scoringReason": evidence.get("scoringReason"),
                "disciplineVerified": evidence.get("disciplineVerified"),
                "authoritativeEligible": bool(evidence.get("authoritativeEligible")),
            }
            counts[f"excluded:{reason}"] += 1
            continue
        eligible[oid] = copy.deepcopy(outcome)
        counts["eligible_verified_played"] += 1
        if authoritative:
            counts["eligible_authoritative"] += 1
        elif provisional:
            counts["eligible_provisional_diagnostic"] += 1
        else:
            counts["eligible_diagnostic_non_authoritative"] += 1
    counts["totalCandidateOutcomes"] = len(eligible) + len(excluded)
    counts["eligibleOutcomes"] = len(eligible)
    counts["excludedOutcomes"] = len(excluded)
    return {
        "eligible": eligible,
        "excluded": excluded,
        "counts": dict(counts),
        "scoringWeights": weights,
        "requireAuthoritative": bool(require_authoritative),
        "classifierVersion": grading_evidence.result_evidence.CLASSIFIER_VERSION,
    }


# ---------------------------------------------------------------------------
# Corrected manifest/block selection and earlier-only membership extraction
def load_corrected_manifest(manifest=None, *, path=None):
    if path is not None:
        manifest = _read_json(path)
    if not isinstance(manifest, dict):
        raise MinutesOOFError(
            "corrected split manifest is required (mapping or --manifest path)")
    version = manifest.get("splitManifestVersion")
    if version != mr.CORRECTED_SPLIT_MANIFEST_VERSION:
        raise MinutesOOFVersionError(
            f"corrected split manifest version {version!r} is incompatible "
            f"with {mr.CORRECTED_SPLIT_MANIFEST_VERSION!r}; old corrected/"
            "legacy artifacts rejected (historical Oct 1-Nov 30 declaration "
            "preserved for old reports only)")
    try:
        mr.validate_corrected_split_manifest(
            manifest, require_membership=True,
            context="corrected minutes OOF manifest")
    except ValueError as error:
        raise MinutesOOFVersionError(str(error)) from error
    feature_version = manifest.get("featureVersion")
    if feature_version not in (None, "") and \
            str(feature_version) != mf.FEATURE_VERSION:
        raise MinutesOOFVersionError(
            f"corrected manifest featureVersion {feature_version!r} does not "
            f"match {mf.FEATURE_VERSION!r}")
    columns = manifest.get("featureColumns")
    if columns is not None:
        if list(columns) != list(mf.FEATURE_COLUMNS):
            raise MinutesOOFVersionError(
                "corrected manifest featureColumns disagree with current schema")
    expected_columns_sha = replay.canonical_sha256(list(mf.FEATURE_COLUMNS))
    recorded_sha = manifest.get("featureColumnsSha256")
    if recorded_sha not in (None, "") and recorded_sha != expected_columns_sha:
        raise MinutesOOFVersionError(
            "corrected manifest featureColumnsSha256 disagrees with current schema")
    return manifest


def _check_manifest_evidence_label(manifest, *, evidence_kind, synthetic_only):
    synthetic_source = bool(
        (manifest.get("sourceMetadata") or {}).get("syntheticFixtureOnly"))
    if synthetic_source and evidence_kind != OOF_EVIDENCE_SYNTHETIC:
        raise MinutesOOFVersionError(
            "corrected manifest is labelled syntheticFixtureOnly; real_oof "
            "artifacts cannot be produced from synthetic fixture records")
    return True


def _validation_block_dict(block):
    if isinstance(block.get("validation"), dict):
        return block["validation"]
    if isinstance(block.get("membership"), dict):
        return block["membership"]
    return {}


def _block_validation_entries(block):
    validation = _validation_block_dict(block)
    entries = validation.get("entries")
    return list(entries) if isinstance(entries, list) else []


def _block_validation_outcome_ids(block, *, cases=None):
    entries = _block_validation_entries(block)
    if entries:
        return {str(entry["outcomeId"]) for entry in entries if entry.get("outcomeId")}
    validation = _validation_block_dict(block)
    if isinstance(validation.get("outcomeIds"), list):
        return {str(item) for item in validation["outcomeIds"]}
    if isinstance(block.get("outcomeIds"), list):
        return {str(item) for item in block["outcomeIds"]}
    if cases is not None:
        start = str(block.get("validationStart")
                    or block.get("start") or "")[:10]
        end = str(block.get("validationEnd")
                  or block.get("end") or "")[:10]
        if start and end:
            return {str(case["outcomeId"]) for case in cases
                    if start <= str(case.get("targetDate", ""))[:10] <= end}
    return set()


def _block_earliest_validation_origin(block, *, cases=None):
    value = block.get("earliestValidationOrigin")
    if value not in (None, ""):
        return replay.canonical_origin(value)
    origins = []
    for entry in _block_validation_entries(block):
        if entry.get("origin") not in (None, ""):
            origins.append(replay.canonical_origin(entry["origin"]))
    if not origins and cases is not None:
        start = str(block.get("validationStart")
                    or block.get("start") or "")[:10]
        end = str(block.get("validationEnd")
                  or block.get("end") or "")[:10]
        for case in cases:
            day = str(case.get("targetDate", ""))[:10]
            if start <= day <= end and case.get("origin"):
                origins.append(replay.canonical_origin(case["origin"]))
    if not origins:
        return None
    return min(origins, key=replay.parse_timestamp)


def _fold_spec_from_block(block):
    if block.get("fold") is None:
        return None
    required = ("trainEnd", "validationStart", "validationEnd")
    if not all(block.get(key) not in (None, "") for key in required):
        return None
    return {
        "fold": int(block["fold"]),
        "trainEnd": str(block["trainEnd"])[:10],
        "validationStart": str(block["validationStart"])[:10],
        "validationEnd": str(block["validationEnd"])[:10],
    }


def resolve_artifact_blocks(manifest, *, folds=None, include_splits=(),
                            include_refit_periods=False):
    """Resolve corrected manifest blocks that receive fold-specific artifacts."""
    rolling = list(manifest.get("rollingFolds") or [])
    by_fold = {}
    for block in rolling:
        if block.get("fold") is None:
            continue
        by_fold[int(block["fold"])] = block
    if folds in (None, ""):
        selected_folds = sorted(by_fold)
    else:
        selected_folds = []
        for raw in (folds if isinstance(folds, (list, tuple, set))
                    else _parse_csv(folds)):
            text = str(raw).strip()
            if text.lower().startswith("fold_"):
                text = text[5:]
            try:
                number = int(text)
            except ValueError as error:
                raise MinutesOOFError(f"invalid fold selector: {raw!r}") from error
            if number not in by_fold:
                raise MinutesOOFError(
                    f"requested fold {number} is not present in corrected manifest")
            if number not in selected_folds:
                selected_folds.append(number)
        selected_folds.sort()
    descriptors = []
    for number in selected_folds:
        block = copy.deepcopy(by_fold[number])
        descriptor = {
            "blockId": f"fold_{number}",
            "foldLabel": f"fold_{number}",
            "fold": number,
            "kind": "rolling_fold",
            "block": block,
            "fitManifest": block.get("fitManifest"),
            "validationStart": str(block.get("validationStart"))[:10],
            "validationEnd": str(block.get("validationEnd"))[:10],
            "trainEnd": str(block.get("trainEnd"))[:10] if block.get("trainEnd") else None,
            "fitCutoffHint": block.get("staticFitCutoff"),
        }
        if not isinstance(descriptor["fitManifest"], dict):
            raise MinutesOOFError(
                f"fold_{number} corrected manifest block has no fitManifest")
        descriptors.append(descriptor)
    splits = manifest.get("splits") or {}
    for name in include_splits or ():
        name = str(name).strip()
        if not name or name == "training":
            continue
        block = splits.get(name)
        if not isinstance(block, dict):
            raise MinutesOOFError(
                f"requested split {name!r} is not present in corrected manifest")
        fit_manifest = block.get("fitManifest")
        if not isinstance(fit_manifest, dict):
            raise MinutesOOFError(
                f"split {name!r} has no corrected fitManifest (prospective "
                "training split is not a fitted artifact block)")
        descriptors.append({
            "blockId": f"split_{name}",
            "foldLabel": f"split_{name}",
            "fold": None,
            "kind": "split",
            "splitName": name,
            "block": copy.deepcopy(block),
            "fitManifest": copy.deepcopy(fit_manifest),
            "validationStart": str(block.get("start"))[:10],
            "validationEnd": str(block.get("end"))[:10],
            "trainEnd": None,
            "fitCutoffHint": block.get("staticFitCutoff"),
        })
    if include_refit_periods:
        for index, block in enumerate(manifest.get("refitPeriods") or []):
            if not isinstance(block.get("fitManifest"), dict):
                continue
            group_id = block.get("groupId") or block.get("blockId") or f"refit_{index + 1}"
            descriptors.append({
                "blockId": f"refit_{group_id}",
                "foldLabel": f"refit_{group_id}",
                "fold": block.get("fold"),
                "kind": "refit_period",
                "block": copy.deepcopy(block),
                "fitManifest": copy.deepcopy(block["fitManifest"]),
                "validationStart": str(block.get("validationStart"))[:10],
                "validationEnd": str(block.get("validationEnd"))[:10],
                "trainEnd": (str(block.get("trainEnd"))[:10]
                             if block.get("trainEnd") else None),
                "fitCutoffHint": block.get("staticFitCutoff"),
            })
    seen = set()
    for descriptor in descriptors:
        if descriptor["blockId"] in seen:
            raise MinutesOOFError(
                f"duplicate artifact block {descriptor['blockId']!r}")
        seen.add(descriptor["blockId"])
    descriptors.sort(key=lambda item: (
        item["validationStart"], item["validationEnd"], item["blockId"]))
    return descriptors


def _validate_block_fit_manifest(block, *, require_authoritative=True,
                                 earliest_origin=None, fold_spec=None,
                                 context="fold fit"):
    fit_manifest = block.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        raise MinutesOOFCutoffError(f"{context}: fitManifest is required")
    if fit_manifest.get("fitManifestStatus") == replay.FIT_MANIFEST_PLACEHOLDER_STATUS:
        raise MinutesOOFVersionError(f"{context}: placeholder fitManifest rejected")
    try:
        validated = replay.validate_fit_manifest(
            fit_manifest, context=f"{context} fitManifest",
            require_authoritative=bool(require_authoritative))
    except ValueError as error:
        message = str(error)
        if ("fit cutoff leakage" in message or "origin" in message
                or "not strictly before" in message or "authoritative" in message):
            raise MinutesOOFCutoffError(message) from error
        raise MinutesOOFVersionError(message) from error
    cutoff_value = validated["fitInformationCutoff"]
    cutoff_res = replay.resolve_cutoff(cutoff_value, label="fitInformationCutoff")
    if earliest_origin is None:
        earliest_origin = _block_earliest_validation_origin(block)
    if earliest_origin is not None:
        try:
            replay.validate_fit_manifest(
                fit_manifest, origin=earliest_origin, fold=fold_spec,
                require_authoritative=bool(require_authoritative),
                context=f"{context} fitManifest origin")
        except ValueError as error:
            raise MinutesOOFCutoffError(str(error)) from error
        try:
            replay.validate_information_cutoff(
                cutoff_value, origin=earliest_origin,
                label="fitInformationCutoff", fold=fold_spec,
                context=context)
        except ValueError as error:
            raise MinutesOOFCutoffError(str(error)) from error
    max_input = validated.get("maxInputAvailability")
    if max_input not in (None, "") and \
            replay.parse_timestamp(max_input) > replay.parse_timestamp(
                cutoff_res["latestAllowedInputAvailability"]):
        raise MinutesOOFCutoffError(
            f"{context}: maxInputAvailability {max_input} exceeds fit cutoff")
    return validated, cutoff_res


def _outcome_target_day(outcome):
    return str(outcome.get("targetDate", ""))[:10] if isinstance(outcome, dict) else ""


def _check_known_before_cutoff(outcome, *, cutoff_res, context):
    known = _outcome_known_timestamp(outcome)
    if known is None:
        return
    allowed = replay.parse_timestamp(cutoff_res["latestAllowedInputAvailability"])
    if replay.parse_timestamp(known) > allowed:
        raise MinutesOOFCutoffError(
            f"{context}: outcome {outcome.get('outcomeId')} revision available "
            f"{known} after fit cutoff {cutoff_res['value']}")
    target = outcome.get("minutesTarget")
    if isinstance(target, dict):
        target_known = _target_known_timestamp(target)
        if target_known is not None and \
                replay.parse_timestamp(target_known) > allowed:
            raise MinutesOOFCutoffError(
                f"{context}: minutesTarget for {outcome.get('outcomeId')} "
                f"available {target_known} after fit cutoff "
                f"{cutoff_res['value']}")


def _attach_targets_strict(outcome, targets, *, cutoff_res, context):
    outcome = copy.deepcopy(outcome)
    oid = str(outcome.get("outcomeId") or "")
    target = None
    if targets and oid in targets:
        target = targets[oid]
        if not isinstance(target, dict):
            raise MinutesOOFVersionError(
                f"{context}: target for {oid} must be a mapping")
        target_known = _target_known_timestamp(target)
        if target_known is not None:
            allowed = replay.parse_timestamp(
                cutoff_res["latestAllowedInputAvailability"])
            if replay.parse_timestamp(target_known) > allowed:
                raise MinutesOOFCutoffError(
                    f"{context}: minutesTarget for {oid} available "
                    f"{target_known} after fit cutoff {cutoff_res['value']}")
        outcome["minutesTarget"] = copy.deepcopy(target)
    if isinstance(outcome.get("minutesTarget"), dict):
        target_known = _target_known_timestamp(outcome["minutesTarget"])
        if target_known is not None:
            allowed = replay.parse_timestamp(
                cutoff_res["latestAllowedInputAvailability"])
            if replay.parse_timestamp(target_known) > allowed:
                raise MinutesOOFCutoffError(
                    f"{context}: minutesTarget for {oid} available "
                    f"{target_known} after fit cutoff {cutoff_res['value']}")
    return outcome


def extract_fold_training_membership(block_descriptor, *, cases, outcomes,
                                     revision_store=None,
                                     training_label_snapshot=None,
                                     targets=None, scoring_weights=None,
                                     require_authoritative=True,
                                     allow_diagnostic_fallback=False,
                                     context=None):
    """Resolve earlier-only training rows/labels for one corrected block."""
    block = block_descriptor["block"]
    context = context or block_descriptor["blockId"]
    fold_spec = _fold_spec_from_block(block)
    earliest_origin = _block_earliest_validation_origin(block, cases=cases)
    validated_fit, cutoff_res = _validate_block_fit_manifest(
        block, require_authoritative=require_authoritative,
        earliest_origin=earliest_origin, fold_spec=fold_spec, context=context)
    cutoff_value = validated_fit["fitInformationCutoff"]
    cutoff_boundary = replay.parse_timestamp(cutoff_res["boundary"])
    latest_date = cutoff_res["latestIncludedDate"]
    training_ids = sorted({str(item) for item in
                           (validated_fit.get("trainingOutcomeIds") or [])})
    if not training_ids:
        raise MinutesOOFError(f"{context}: fit manifest has no training outcomes")
    validation_ids = _block_validation_outcome_ids(block, cases=cases)
    overlap = sorted(set(training_ids) & validation_ids)
    if overlap:
        raise MinutesOOFCutoffError(
            f"{context}: same-block fit: training and validation outcomes "
            f"overlap: {overlap[:5]}")
    snapshot = None
    snapshot_source = None
    if training_label_snapshot is not None:
        if not isinstance(training_label_snapshot, dict):
            raise MinutesOOFError(f"{context}: training_label_snapshot must be a mapping")
        snapshot = training_label_snapshot
        snapshot_source = "caller_training_label_snapshot"
    elif revision_store is not None:
        snapshot = mf.build_training_label_snapshot(
            store=revision_store, fit_cutoff=cutoff_value,
            date_range=(mf.SPLIT_TRAINING[0], latest_date),
            include_diagnostic_cohort=False,
            require_authoritative=bool(require_authoritative),
            scoring_weights=scoring_weights)
        snapshot_source = "revision_store_as_of_fit_cutoff"
    snapshot_meta = None
    if snapshot is not None:
        try:
            snapshot_validation = mf.validate_training_label_snapshot(
                snapshot, fit_cutoff=cutoff_value,
                scoring_weights=scoring_weights,
                source=revision_store,
                require_authoritative=bool(require_authoritative),
                context=f"{context} minutes training label snapshot")
        except ValueError as error:
            raise MinutesOOFError(str(error)) from error
        if not snapshot_validation.get("valid"):
            raise MinutesOOFError(
                f"{context}: training label snapshot invalid: "
                + ",".join(snapshot_validation.get("reasons") or ["invalid"]))
        snapshot_cutoff = snapshot.get("fitInformationCutoff")
        if snapshot_cutoff in (None, ""):
            raise MinutesOOFError(
                f"{context}: training label snapshot missing fitInformationCutoff")
        try:
            resolved_snapshot = replay.resolve_cutoff(
                snapshot_cutoff, label="snapshot fitInformationCutoff")["value"]
        except ValueError as error:
            raise MinutesOOFCutoffError(str(error)) from error
        if resolved_snapshot != cutoff_value:
            raise MinutesOOFCutoffError(
                f"{context}: training label snapshot cutoff {resolved_snapshot!r} "
                f"disagrees with fit manifest cutoff {cutoff_value!r}")
        snapshot_ids = sorted({str(item) for item in (
            snapshot.get("outcomeIds") or snapshot.get("trainingOutcomeIds") or [])})
        if set(snapshot_ids) != set(training_ids):
            only_manifest = sorted(set(training_ids) - set(snapshot_ids))
            only_snapshot = sorted(set(snapshot_ids) - set(training_ids))
            raise MinutesOOFCutoffError(
                f"{context}: training snapshot outcome IDs disagree with fit "
                f"manifest (manifestOnly={only_manifest[:3]}, "
                f"snapshotOnly={only_snapshot[:3]})")
        snapshot_meta = {
            "source": snapshot_source,
            "snapshotSha256": snapshot.get("snapshotSha256"),
            "fitInformationCutoff": snapshot_cutoff,
            "outcomeCount": len(snapshot_ids),
            "authoritative": bool(snapshot.get("authoritative")),
            "counts": dict(snapshot.get("counts") or {}),
        }
    # Select outcomes strictly as of the fold cutoff.
    selected_outcomes = {}
    missing_outcomes = []
    if snapshot is not None:
        source_outcomes = snapshot.get("outcomes") or {}
        for oid in training_ids:
            outcome = source_outcomes.get(oid)
            if not isinstance(outcome, dict):
                missing_outcomes.append(oid)
                continue
            outcome = _attach_targets_strict(
                outcome, targets, cutoff_res=cutoff_res, context=context)
            _check_known_before_cutoff(
                outcome, cutoff_res=cutoff_res, context=context)
            day = _outcome_target_day(outcome)
            if not day or day > latest_date:
                raise MinutesOOFCutoffError(
                    f"{context}: training outcome {oid} targetDate {day!r} "
                    f"exceeds fit cutoff {cutoff_value!r}")
            selected_outcomes[oid] = outcome
    else:
        source_outcomes = outcomes or {}
        for oid in training_ids:
            outcome = source_outcomes.get(oid)
            if not isinstance(outcome, dict):
                missing_outcomes.append(oid)
                continue
            outcome = _attach_targets_strict(
                outcome, targets, cutoff_res=cutoff_res, context=context)
            _check_known_before_cutoff(
                outcome, cutoff_res=cutoff_res, context=context)
            day = _outcome_target_day(outcome)
            if not day or day > latest_date:
                raise MinutesOOFCutoffError(
                    f"{context}: training outcome {oid} targetDate {day!r} "
                    f"exceeds fit cutoff {cutoff_value!r}")
            selected_outcomes[oid] = outcome
        if require_authoritative and snapshot is None and not \
                allow_diagnostic_fallback:
            raise MinutesOOFError(
                f"{context}: authoritative minutes fit requires a source-bound "
                "training_label_snapshot or retained revision_store; unbound "
                "outcome dicts cannot qualify (C25 "
                "training_label_snapshot_source_binding_required)")
    classification = classify_minutes_training_outcomes(
        selected_outcomes, scoring_weights=scoring_weights,
        require_authoritative=require_authoritative,
        allowed_outcome_ids=training_ids)
    eligible_outcomes = classification["eligible"]
    # Select training cases strictly before cutoff with valid input evidence.
    cases_by_outcome = defaultdict(list)
    case_exclusions = Counter()
    for case in cases or ():
        oid = str(case.get("outcomeId") or "")
        if oid not in eligible_outcomes:
            continue
        try:
            origin_iso = replay.canonical_origin(case.get("origin"))
        except ValueError:
            case_exclusions["invalid_origin"] += 1
            continue
        if replay.parse_timestamp(origin_iso) >= cutoff_boundary:
            case_exclusions["origin_not_before_fit_cutoff"] += 1
            continue
        day = str(case.get("targetDate", ""))[:10]
        if not day or day > latest_date:
            case_exclusions["target_date_after_fit_cutoff"] += 1
            continue
        input_class = mr._classify_case_input(case)
        if input_class["category"] == "input_leakage":
            case_exclusions["input_leakage"] += 1
            continue
        if require_authoritative and input_class["category"] != "authoritative":
            case_exclusions["non_authoritative_input"] += 1
            continue
        if input_class["category"] not in ("authoritative",
                                            "diagnostic_non_authoritative"):
            case_exclusions["missing_input_provenance"] += 1
            continue
        cases_by_outcome[oid].append(case)
    used_outcomes = {}
    training_cases = []
    training_weights = []
    outcomes_without_cases = []
    for oid in sorted(eligible_outcomes):
        outcome_cases = cases_by_outcome.get(oid) or []
        if not outcome_cases:
            outcomes_without_cases.append(oid)
            continue
        outcome_cases = sorted(
            outcome_cases, key=lambda item: (replay.canonical_origin(item["origin"]),
                                             str(item.get("caseId"))))
        weight = 1.0 / float(len(outcome_cases))
        used_outcomes[oid] = eligible_outcomes[oid]
        for case in outcome_cases:
            case_copy = copy.deepcopy(case)
            case_copy["caseWeight"] = weight
            case_copy["outcomeWeight"] = 1.0
            case_copy["correctedCaseWeight"] = weight
            training_cases.append(case_copy)
            training_weights.append(weight)
    if not training_cases:
        raise MinutesOOFError(
            f"{context}: no eligible earlier-only training rows "
            f"(eligibleOutcomes={len(eligible_outcomes)}, "
            f"exclusions={dict(case_exclusions)})")
    counts = {
        "manifestTrainingOutcomeCount": len(training_ids),
        "missingOutcomeCount": len(missing_outcomes),
        "eligibleOutcomeCount": len(eligible_outcomes),
        "usedOutcomeCount": len(used_outcomes),
        "outcomesWithoutCases": len(outcomes_without_cases),
        "trainingCaseCount": len(training_cases),
        "trainingWeightSum": float(sum(training_weights)),
        "caseExclusionCounts": dict(case_exclusions),
        "evidenceClassifierCounts": dict(classification["counts"]),
        "evidenceExcludedOutcomeCount": len(classification["excluded"]),
        "evidenceExcludedOutcomes": classification["excluded"],
        "validationOutcomeCount": len(validation_ids),
        "trainingValidationOverlap": 0,
        "cutoff": {
            "fitInformationCutoff": cutoff_value,
            "fitInformationCutoffBoundary": cutoff_res["boundary"],
            "latestIncludedDate": latest_date,
            "latestAllowedInputAvailability": cutoff_res[
                "latestAllowedInputAvailability"],
            "maxInputAvailability": validated_fit.get("maxInputAvailability"),
        },
    }
    return {
        "blockId": block_descriptor["blockId"],
        "fold": block_descriptor.get("fold"),
        "fitManifest": validated_fit,
        "cutoffRes": cutoff_res,
        "trainingCases": training_cases,
        "trainingWeights": training_weights,
        "usedOutcomes": used_outcomes,
        "eligibleOutcomes": eligible_outcomes,
        "evidenceExcluded": classification["excluded"],
        "validationOutcomeIds": validation_ids,
        "trainingOutcomeIds": training_ids,
        "snapshotMeta": snapshot_meta,
        "counts": counts,
        "earliestValidationOrigin": earliest_origin,
        "foldSpec": fold_spec,
    }


def _artifact_inputs_for_membership(membership, block):
    """Collect point-in-time input provenance entries for a new fit manifest."""
    fit_manifest = membership["fitManifest"]
    inputs = fit_manifest.get("inputs")
    if isinstance(inputs, list) and inputs:
        return copy.deepcopy(inputs)
    snapshot_meta = membership.get("snapshotMeta") or {}
    # Fall back to the block's own manifest inputs if validation removed them.
    raw_block_inputs = (block.get("fitManifest") or {}).get("inputs")
    if isinstance(raw_block_inputs, list) and raw_block_inputs:
        return copy.deepcopy(raw_block_inputs)
    return []


def tune_minutes_head_earlier(block_descriptor, manifest, *, membership,
                              cases, outcomes, revision_store=None,
                              training_label_snapshots=None, targets=None,
                              scoring_weights=None, require_authoritative=True,
                              allow_diagnostic_fallback=False,
                              target_mode="verified_regulation_minutes",
                              feature_columns=None, configs=mm.TUNING_CONFIGS,
                              tuning_quantiles=mm.TUNING_QUANTILES,
                              base_hgb_settings=None,
                              cache=None):
    """Tune leaf/min-leaf using only strictly earlier corrected folds.

    For each earlier rolling fold, training rows use only labels known at that
    fold's static fit cutoff, and validation rows only use outcomes already
    available at the current artifact's fit cutoff.  The current fold and any
    later/undisclosed fold are never used; when no earlier fold qualifies the
    original base HGB settings are retained with an explicit reason.
    """
    started = time.perf_counter()
    base_hgb_settings = dict(base_hgb_settings or mm.HGB_BASE_SETTINGS)
    feature_columns = tuple(feature_columns or mm.DEFAULT_FEATURE_COLUMNS)
    target_mode = str(target_mode)
    if target_mode not in ("verified_regulation_minutes",
                           "whole_game_minutes_fallback"):
        raise ValueError(f"unsupported tuning target mode: {target_mode}")
    configs = tuple((int(leaves), int(min_leaf)) for leaves, min_leaf in configs)
    tuning_quantiles = tuple(float(q) for q in tuning_quantiles)
    artifact_block = block_descriptor["block"]
    artifact_cutoff_res = membership["cutoffRes"]
    artifact_cutoff_dt = replay.parse_timestamp(
        artifact_cutoff_res["latestAllowedInputAvailability"])
    artifact_start = block_descriptor["validationStart"]
    current_fold = block_descriptor.get("fold")
    rolling = sorted(
        (block for block in manifest.get("rollingFolds") or []
         if block.get("fold") is not None),
        key=lambda item: (str(item.get("validationStart"))[:10],
                          int(item.get("fold"))))
    candidate_blocks = []
    excluded_blocks = []
    for raw_block in rolling:
        number = int(raw_block["fold"])
        if current_fold is not None and number == int(current_fold):
            excluded_blocks.append({
                "fold": number, "reason": "same_block_fold_excluded"})
            continue
        vstart = str(raw_block.get("validationStart", ""))[:10]
        vend = str(raw_block.get("validationEnd", ""))[:10]
        if not vstart or vstart >= artifact_start or vend >= artifact_start:
            excluded_blocks.append({
                "fold": number, "reason": "current_or_later_fold_excluded",
                "validationStart": vstart, "validationEnd": vend})
            continue
        fold_descriptor = {
            "blockId": f"fold_{number}", "foldLabel": f"fold_{number}",
            "fold": number, "kind": "rolling_fold",
            "block": copy.deepcopy(raw_block),
            "fitManifest": copy.deepcopy(raw_block.get("fitManifest")),
            "validationStart": vstart, "validationEnd": vend,
            "trainEnd": str(raw_block.get("trainEnd", ""))[:10] or None,
        }
        candidate_blocks.append(fold_descriptor)
    # Build artifact-cutoff snapshot/labels for validation targets when possible.
    artifact_labels = None
    artifact_snapshot_meta = None
    if revision_store is not None:
        try:
            artifact_snapshot = mf.build_training_label_snapshot(
                store=revision_store,
                fit_cutoff=artifact_cutoff_res["value"],
                date_range=(mf.SPLIT_TRAINING[0],
                            artifact_cutoff_res["latestIncludedDate"]),
                include_diagnostic_cohort=False,
                require_authoritative=bool(require_authoritative),
                scoring_weights=scoring_weights)
            artifact_labels = artifact_snapshot.get("outcomes") or {}
            artifact_snapshot_meta = {
                "source": "revision_store_as_of_artifact_cutoff",
                "snapshotSha256": artifact_snapshot.get("snapshotSha256"),
                "outcomeCount": len(artifact_labels),
            }
        except Exception as error:  # pragma: no cover - defensive
            artifact_snapshot_meta = {"error": str(error)}
    fold_data = []
    used_blocks = []
    cache = cache if isinstance(cache, dict) else {}
    for descriptor in candidate_blocks:
        number = descriptor["fold"]
        snapshot = None
        if training_label_snapshots and descriptor["blockId"] in training_label_snapshots:
            snapshot = training_label_snapshots[descriptor["blockId"]]
        elif training_label_snapshots and str(number) in training_label_snapshots:
            snapshot = training_label_snapshots[str(number)]
        try:
            tuning_membership = extract_fold_training_membership(
                descriptor, cases=cases, outcomes=outcomes,
                revision_store=revision_store,
                training_label_snapshot=snapshot, targets=targets,
                scoring_weights=scoring_weights,
                require_authoritative=require_authoritative,
                allow_diagnostic_fallback=allow_diagnostic_fallback,
                context=f"tuning fold_{number}")
        except (MinutesOOFError, ValueError) as error:
            excluded_blocks.append({
                "fold": number, "reason": "tuning_training_membership_invalid",
                "error": str(error)})
            continue
        collected = mm._collect_training_rows(
            tuning_membership["trainingCases"],
            tuning_membership["usedOutcomes"],
            feature_columns,
            case_weights=tuning_membership["trainingWeights"],
            coverage_threshold=0.0, minimum_rows=0,
            target_mode=target_mode)
        if not len(collected["rowTargets"]):
            excluded_blocks.append({
                "fold": number, "reason": "no_eligible_tuning_training_rows"})
            continue
        validation = _tuning_validation_rows(
            descriptor, cases=cases, outcomes=outcomes,
            artifact_cutoff_res=artifact_cutoff_res,
            artifact_labels=artifact_labels, targets=targets,
            scoring_weights=scoring_weights,
            require_authoritative=require_authoritative,
            target_mode=target_mode)
        if len(validation["rowTargets"]) == 0:
            excluded_blocks.append({
                "fold": number,
                "reason": "no_validation_labels_known_at_artifact_cutoff",
                "counts": validation["counts"]})
            continue
        fold_data.append({
            "fold": number,
            "definition": {
                "fold": number,
                "trainEnd": descriptor["trainEnd"],
                "validationStart": descriptor["validationStart"],
                "validationEnd": descriptor["validationEnd"],
                "fitCutoff": tuning_membership["cutoffRes"]["value"],
            },
            "X_train": mm._build_case_feature_matrix(
                collected["rowCases"], feature_columns),
            "y_train": collected["rowTargets"],
            "w_train": collected["rowWeights"],
            "X_val": mm._build_case_feature_matrix(
                validation["cases"], feature_columns),
            "y_val": validation["rowTargets"],
            "w_val": validation["weights"],
            "trainCases": len(collected["rowCases"]),
            "trainOutcomes": len(collected["outcomeInfo"]),
            "valCases": len(validation["cases"]),
            "valOutcomes": len(validation["outcomes"]),
            "trainWeightSum": float(collected["rowWeights"].sum()),
            "valWeightSum": float(validation["weights"].sum()),
            "trainingEvidenceCounts": dict(
                tuning_membership["counts"]["evidenceClassifierCounts"]),
            "validationCounts": dict(validation["counts"]),
        })
        used_blocks.append({
            "fold": number,
            "fitCutoff": tuning_membership["cutoffRes"]["value"],
            "validationStart": descriptor["validationStart"],
            "validationEnd": descriptor["validationEnd"],
            "trainCases": len(collected["rowCases"]),
            "trainOutcomes": len(collected["outcomeInfo"]),
            "valCases": len(validation["cases"]),
            "valOutcomes": len(validation["outcomes"]),
            "validationLabelsKnownByArtifactCutoff": True,
        })
    if not fold_data:
        reason = ("default_base_settings_no_earlier_tuning_blocks"
                  if not candidate_blocks
                  else "default_base_settings_insufficient_earlier_tuning_rows")
        result = {
            "tuningVersion": OOF_TUNING_VERSION,
            "sourceProtocolVersion": "part2-task4-minutes-tuning-1",
            "moduleVersion": OOF_MODULE_VERSION,
            "candidateId": mm.CANDIDATE_ID,
            "tuningStatus": reason,
            "earlierOnly": True,
            "sameBlockExcluded": True,
            "artifactCutoff": artifact_cutoff_res["value"],
            "artifactValidationStart": artifact_start,
            "targetMode": target_mode,
            "tuningQuantiles": [float(q) for q in tuning_quantiles],
            "configGrid": {
                "maxLeafNodes": sorted({int(x[0]) for x in configs}),
                "minSamplesLeaf": sorted({int(x[1]) for x in configs}),
                "maxIter": int(base_hgb_settings.get("max_iter", 200)),
            },
            "baseSettings": dict(base_hgb_settings),
            "protocol": (
                "HGB quantile loss using the original task-4 grid and subset "
                "quantiles; only strictly earlier corrected rolling folds "
                "whose validation outcomes were available at this artifact's "
                "static fit cutoff are used; no current/later fold or "
                "development/holdout outcome is consulted. Without earlier "
                "eligible folds the original task-2 base settings are kept."),
            "tuningBlocks": used_blocks,
            "excludedTuningBlocks": excluded_blocks,
            "artifactLabelsSnapshot": artifact_snapshot_meta,
            "configs": [],
            "selected": {
                "maxLeafNodes": int(base_hgb_settings.get("max_leaf_nodes", 15)),
                "minSamplesLeaf": int(base_hgb_settings.get("min_samples_leaf", 40)),
                "selectionMetric": None,
                "selectionMetricValue": None,
            },
            "selectedConfig": {
                "max_leaf_nodes": int(base_hgb_settings.get("max_leaf_nodes", 15)),
                "min_samples_leaf": int(base_hgb_settings.get("min_samples_leaf", 40)),
            },
            "elapsedSeconds": float(time.perf_counter() - started),
        }
        return result
    config_results = []
    HGB = mm._import_hgb()
    upper_minutes = (mm.REGULATION_MAX_MINUTES
                     if target_mode == "verified_regulation_minutes"
                     else mm.MAX_WHOLE_GAME_FALLBACK_MINUTES)
    for max_leaf_nodes, min_samples_leaf in configs:
        settings = dict(base_hgb_settings)
        settings["max_leaf_nodes"] = int(max_leaf_nodes)
        settings["min_samples_leaf"] = int(min_samples_leaf)
        fold_results = []
        for fold in fold_data:
            fold_start = time.perf_counter()
            predictions = []
            for q in tuning_quantiles:
                estimator = HGB(
                    loss="quantile", quantile=float(q),
                    learning_rate=float(settings["learning_rate"]),
                    max_iter=int(settings["max_iter"]),
                    max_leaf_nodes=int(settings["max_leaf_nodes"]),
                    min_samples_leaf=int(settings["min_samples_leaf"]),
                    l2_regularization=float(settings["l2_regularization"]),
                    early_stopping=bool(settings["early_stopping"]),
                    random_state=int(settings["random_state"]),
                )
                estimator.fit(fold["X_train"], fold["y_train"],
                              sample_weight=fold["w_train"])
                predictions.append(estimator.predict(fold["X_val"]))
            raw = np.column_stack(predictions)
            crossings = mm.quantile_crossing_count(raw)
            monotone = np.sort(raw, axis=1)
            monotone = np.clip(monotone, mm.MIN_POSITIVE_MINUTES,
                               upper_minutes)
            pinball_weighted = {}
            pinball_unweighted = {}
            for index, q in enumerate(tuning_quantiles):
                weighted = mm._weighted_pinball(
                    monotone[:, index], fold["y_val"], fold["w_val"], q)
                unweighted = mm._weighted_pinball(
                    monotone[:, index], fold["y_val"],
                    np.ones(len(fold["y_val"]), dtype=float), q)
                pinball_weighted[str(float(q))] = float(weighted)
                pinball_unweighted[str(float(q))] = float(unweighted)
            fold_mean_weighted = float(np.mean(
                list(pinball_weighted.values())))
            fold_mean_unweighted = float(np.mean(
                list(pinball_unweighted.values())))
            fold_results.append({
                "fold": fold["fold"],
                "trainEnd": fold["definition"]["trainEnd"],
                "fitCutoff": fold["definition"]["fitCutoff"],
                "validationStart": fold["definition"]["validationStart"],
                "validationEnd": fold["definition"]["validationEnd"],
                "trainCases": fold["trainCases"],
                "trainOutcomes": fold["trainOutcomes"],
                "trainWeightSum": fold["trainWeightSum"],
                "valCases": fold["valCases"],
                "valOutcomes": fold["valOutcomes"],
                "valWeightSum": fold["valWeightSum"],
                "pinballWeightedByQuantile": pinball_weighted,
                "pinballUnweightedByQuantile": pinball_unweighted,
                "meanPinballWeighted": fold_mean_weighted,
                "meanPinballUnweighted": fold_mean_unweighted,
                "rawQuantileCrossingsTotal": int(crossings.sum()),
                "rawCrossingRows": int((crossings > 0).sum()),
                "rawCrossingRowFraction": float(np.mean(crossings > 0)),
                "fitPredictSeconds": float(time.perf_counter() - fold_start),
            })
        mean_by_fold = float(np.mean([item["meanPinballWeighted"]
                                      for item in fold_results]))
        mean_unweighted = float(np.mean([item["meanPinballUnweighted"]
                                         for item in fold_results]))
        sum_weights = sum(item["valWeightSum"] for item in fold_results)
        mean_by_rows = (float(sum(item["meanPinballWeighted"]
                                  * item["valWeightSum"]
                                  for item in fold_results) / sum_weights)
                        if sum_weights > 0 else mean_by_fold)
        mean_pinball_by_quantile = {}
        for q in tuning_quantiles:
            key = str(float(q))
            mean_pinball_by_quantile[key] = float(np.mean(
                [item["pinballWeightedByQuantile"][key]
                 for item in fold_results]))
        config_results.append({
            "maxLeafNodes": int(max_leaf_nodes),
            "minSamplesLeaf": int(min_samples_leaf),
            "settings": dict(settings),
            "folds": fold_results,
            "meanPinballLossByFold": mean_by_fold,
            "meanPinballLossByRows": mean_by_rows,
            "meanPinballLossUnweighted": mean_unweighted,
            "meanPinballByQuantile": mean_pinball_by_quantile,
            "selectionMetricValue": mean_by_fold,
        })
    best = min(config_results, key=lambda item: (
        item["meanPinballLossByFold"], item["maxLeafNodes"],
        item["minSamplesLeaf"]))
    return {
        "tuningVersion": OOF_TUNING_VERSION,
        "sourceProtocolVersion": "part2-task4-minutes-tuning-1",
        "moduleVersion": OOF_MODULE_VERSION,
        "candidateId": mm.CANDIDATE_ID,
        "tuningStatus": "selected_on_earlier_folds",
        "earlierOnly": True,
        "sameBlockExcluded": True,
        "artifactCutoff": artifact_cutoff_res["value"],
        "artifactValidationStart": artifact_start,
        "targetMode": target_mode,
        "tuningQuantiles": [float(q) for q in tuning_quantiles],
        "configGrid": {
            "maxLeafNodes": sorted({int(x[0]) for x in configs}),
            "minSamplesLeaf": sorted({int(x[1]) for x in configs}),
            "maxIter": int(base_hgb_settings.get("max_iter", 200)),
        },
        "baseSettings": dict(base_hgb_settings),
        "protocol": (
            "HGB quantile loss using the original task-4 grid and subset "
            "quantiles; only strictly earlier corrected rolling folds whose "
            "validation outcomes were available at this artifact's static fit "
            "cutoff are used; no current/later fold or development/holdout "
            "outcome is consulted; selection is equal-fold mean weighted "
            "pinball loss with deterministic tie-break"),
        "tuningBlocks": used_blocks,
        "excludedTuningBlocks": excluded_blocks,
        "artifactLabelsSnapshot": artifact_snapshot_meta,
        "folds": used_blocks,
        "configs": config_results,
        "selected": {
            "maxLeafNodes": int(best["maxLeafNodes"]),
            "minSamplesLeaf": int(best["minSamplesLeaf"]),
            "selectionMetric": "meanPinballLossByFold",
            "selectionMetricValue": float(best["meanPinballLossByFold"]),
            "meanPinballLossByRows": float(best["meanPinballLossByRows"]),
        },
        "selectedConfig": {
            "max_leaf_nodes": int(best["maxLeafNodes"]),
            "min_samples_leaf": int(best["minSamplesLeaf"]),
        },
        "elapsedSeconds": float(time.perf_counter() - started),
    }


def _tuning_validation_rows(descriptor, *, cases, outcomes,
                            artifact_cutoff_res, artifact_labels, targets,
                            scoring_weights, require_authoritative,
                            target_mode):
    """Return validation rows for an earlier tuning block known at cutoff."""
    block = descriptor["block"]
    entries = _block_validation_entries(block)
    cases_by_id = {str(case.get("caseId")): case for case in cases or ()}
    counts = Counter()
    selected_cases = []
    selected_outcomes = {}
    row_targets = []
    weights = []
    labels = artifact_labels if artifact_labels is not None else outcomes
    if not entries:
        # Derive validation cases from the block's target-date window if no
        # membership entries were embedded.
        start = descriptor["validationStart"]
        end = descriptor["validationEnd"]
        entries = []
        for case in cases or ():
            day = str(case.get("targetDate", ""))[:10]
            if start <= day <= end:
                entries.append({
                    "caseId": case.get("caseId"),
                    "outcomeId": case.get("outcomeId"),
                    "origin": case.get("origin"),
                    "targetDate": day,
                    "weight": float(case.get("caseWeight", 1.0) or 1.0),
                })
        if entries:
            counts["validationEntriesDerivedFromWindow"] = len(entries)
    allowed_dt = replay.parse_timestamp(
        artifact_cutoff_res["latestAllowedInputAvailability"])
    latest_date = artifact_cutoff_res["latestIncludedDate"]
    for entry in entries:
        case = cases_by_id.get(str(entry.get("caseId")))
        if case is None:
            counts["excluded_missing_case"] += 1
            continue
        oid = str(entry.get("outcomeId") or case.get("outcomeId") or "")
        outcome = labels.get(oid) if isinstance(labels, dict) else None
        if not isinstance(outcome, dict):
            counts["excluded_missing_outcome"] += 1
            continue
        # Labels must have been available at the artifact fit cutoff.
        known = _outcome_known_timestamp(outcome)
        if known is not None:
            if replay.parse_timestamp(known) > allowed_dt:
                counts["excluded_label_available_after_artifact_cutoff"] += 1
                continue
        else:
            day = _outcome_target_day(outcome)
            if not day or day >= latest_date:
                counts["excluded_label_availability_unknown_or_after_cutoff"] += 1
                continue
        try:
            outcome = _attach_targets_strict(
                outcome, targets, cutoff_res=artifact_cutoff_res,
                context=f"tuning validation {descriptor['blockId']}")
        except MinutesOOFCutoffError:
            counts["excluded_target_available_after_artifact_cutoff"] += 1
            continue
        classification = classify_minutes_training_outcomes(
            {oid: outcome}, scoring_weights=scoring_weights,
            require_authoritative=require_authoritative,
            allowed_outcome_ids=[oid])
        if oid not in classification["eligible"]:
            counts["excluded_evidence"] += 1
            reason = (classification["excluded"].get(oid) or {}).get("reason")
            if reason:
                counts[f"excluded_evidence:{reason}"] += 1
            continue
        outcome = classification["eligible"][oid]
        target = mm._minutes_target_from_outcome(outcome, target_mode)
        if target is None:
            counts["excluded_target_missing_for_mode"] += 1
            continue
        weight = mm._finite_number(entry.get("weight"))
        if weight is None or weight <= 0:
            weight = mm._finite_number(case.get("caseWeight"))
        if weight is None or weight <= 0:
            weight = 1.0
        case_copy = copy.deepcopy(case)
        case_copy["caseWeight"] = float(weight)
        selected_cases.append(case_copy)
        selected_outcomes[oid] = outcome
        row_targets.append(float(target["targetMinutes"]))
        weights.append(float(weight))
        counts["includedRows"] += 1
    counts["includedOutcomes"] = len(selected_outcomes)
    return {
        "cases": selected_cases,
        "outcomes": selected_outcomes,
        "rowTargets": np.asarray(row_targets, dtype=float),
        "weights": np.asarray(weights, dtype=float),
        "counts": dict(counts),
    }


# ---------------------------------------------------------------------------
# Fold artifact fit / save / load
def _candidate_version_for(block_id):
    return f"{OOF_CANDIDATE_VERSION}-{str(block_id).replace('_', '-')}"


def _strip_timing(value):
    """Remove wall-clock timing fields from persisted reproducibility records."""
    if isinstance(value, dict):
        return {key: _strip_timing(item) for key, item in value.items()
                if key not in ("elapsedSeconds", "fitPredictSeconds")}
    if isinstance(value, list):
        return [_strip_timing(item) for item in value]
    return value


def _shape_provenance(candidate):
    shapes = candidate.period_shapes if isinstance(candidate.period_shapes, dict) else {}
    by_stratum = shapes.get("byStratum") if isinstance(shapes.get("byStratum"), dict) else {}
    pooled = shapes.get("pooled")
    return {
        "periodShapeVersion": "pit-minutes-shape-provenance-1",
        "source": shapes.get("source"),
        "assumption": shapes.get("assumption"),
        "pooled": [float(x) for x in pooled] if isinstance(pooled, (list, tuple)) else None,
        "pooledRows": int(shapes.get("pooledRows", 0) or 0),
        "stratumRowCounts": {
            str(key): int(value)
            for key, value in (shapes.get("stratumRowCounts") or {}).items()
        },
        "stratumShapeCount": len(by_stratum),
        "byStratum": {str(key): [float(x) for x in value]
                      for key, value in sorted(by_stratum.items())},
        "periodOrder": ["q1Minutes", "q2Minutes", "q3Minutes",
                        "q4Minutes", "overtimeMinutes"],
        "periodMaxMinutes": mm.PERIOD_MAX_MINUTES,
        "fallbackPolicy": (
            "missing/malformed/nonfinite/negative/zero-sum quarter shapes "
            "normalize to equal quarters with explicit provenance; valid "
            "multiple-zero shapes retain zero-weight periods and use capped "
            "bounded water-fill"),
    }


def _training_validation_coverage(candidate, block_descriptor, *, cases,
                                  validation_ids):
    """Report validation evidence/prediction coverage without using labels."""
    block = block_descriptor["block"]
    entries = _block_validation_entries(block)
    if entries:
        validation_cases = []
        by_case_id = {str(case.get("caseId")): case for case in cases or ()}
        for entry in entries:
            case = by_case_id.get(str(entry.get("caseId")))
            if case is not None:
                validation_cases.append(case)
    else:
        start = str(block.get("validationStart")
                    or block.get("start") or "")[:10]
        end = str(block.get("validationEnd")
                  or block.get("end") or "")[:10]
        validation_cases = [
            case for case in cases or ()
            if start <= str(case.get("targetDate", ""))[:10] <= end]
    reasons = Counter()
    usable = 0
    fallback = 0
    excluded = 0
    for case in validation_cases:
        if mm.is_status_override_case(case):
            reasons["status_override_official_zero_outside_exposure"] += 1
            excluded += 1
            continue
        try:
            candidate._validate_prediction_evidence(case)
        except mr.ConsumerEvidenceError as error:
            reasons[f"evidence:{error.reason}"] += 1
            excluded += 1
            continue
        try:
            selected = candidate._predict_quantiles(case)
            if bool(selected.get("fallback")):
                fallback += 1
                reasons[f"fallback:{selected.get('fallbackReason')}"] += 1
            else:
                usable += 1
        except Exception as error:  # pragma: no cover - defensive reporting
            reasons[f"predict_error:{type(error).__name__}"] += 1
            excluded += 1
    return {
        "validationCaseCount": len(validation_cases),
        "validationOutcomeCount": len(validation_ids),
        "evidenceAcceptedCases": usable + fallback,
        "usableCases": usable,
        "fallbackCases": fallback,
        "excludedCases": excluded,
        "reasons": dict(reasons),
        "usedForFit": False,
    }


def _build_corrected_artifact_fit_manifest(membership, block_descriptor, *,
                                           candidate_version, execution_timestamp,
                                           evidence_kind, synthetic_only,
                                           extra=None):
    validated_block = membership["fitManifest"]
    cutoff_value = membership["cutoffRes"]["value"]
    used_outcomes = membership["usedOutcomes"]
    dates = sorted(_outcome_target_day(outcome)
                   for outcome in used_outcomes.values()
                   if _outcome_target_day(outcome))
    inputs = _artifact_inputs_for_membership(
        membership, block_descriptor["block"])
    max_input = validated_block.get("maxInputAvailability")
    max_quality = validated_block.get("maxInputAvailabilityEvidenceQuality")
    max_source = validated_block.get("maxInputAvailabilitySource")
    artifact_cutoffs = {
        "component": cutoff_value,
        "calibration_transform": cutoff_value,
        "donor_reference": cutoff_value,
        "preprocessing": cutoff_value,
    }
    manifest_extra = {
        "minutesOOFVersion": OOF_MODULE_VERSION,
        "minutesOOFArtifactVersion": OOF_ARTIFACT_VERSION,
        "artifactKind": OOF_ARTIFACT_KIND,
        "blockId": block_descriptor["blockId"],
        "fold": block_descriptor.get("fold"),
        "foldLabel": block_descriptor["foldLabel"],
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
    }
    if isinstance(extra, dict):
        manifest_extra.update(extra)
    fit_manifest = replay.make_fit_manifest(
        fit_information_cutoff=cutoff_value,
        max_input_availability=max_input,
        max_input_availability_quality=max_quality,
        max_input_availability_source=max_source,
        training_outcome_ids=sorted(used_outcomes),
        training_outcome_date_range={
            "from": dates[0] if dates else None,
            "to": dates[-1] if dates else None,
        },
        model_version=candidate_version,
        calibration_version=OOF_CALIBRATION_VERSION,
        preprocessing_version=OOF_PREPROCESSING_VERSION,
        feature_version=mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        retrospective=True,
        execution_timestamp=execution_timestamp,
        inputs=inputs,
        artifact_cutoffs=artifact_cutoffs,
        calibration_information_cutoff=cutoff_value,
        extra=manifest_extra,
    )
    try:
        return replay.validate_fit_manifest(
            fit_manifest, context=f"{block_descriptor['blockId']} artifact fitManifest")
    except ValueError as error:
        raise MinutesOOFCutoffError(str(error)) from error


def fit_minutes_fold_artifact(
        block_descriptor, *, manifest, cases, outcomes, artifact_dir,
        revision_store=None, training_label_snapshot=None,
        training_label_snapshots=None, targets=None,
        scoring_weights=None, scoring_version=None,
        feature_columns=None, quantiles=mm.DEFAULT_QUANTILES,
        coverage_threshold=mm.REGULATION_COVERAGE_THRESHOLD,
        minimum_rows=mm.MIN_REGULATION_ROWS,
        tuning_configs=mm.TUNING_CONFIGS,
        tuning_quantiles=mm.TUNING_QUANTILES,
        base_hgb_settings=None,
        execution_timestamp=None,
        evidence_kind=OOF_EVIDENCE_REAL,
        synthetic_only=False,
        default_draw_count=OOF_DEFAULT_MODEL_DRAW_COUNT,
        require_authoritative=True,
        source_metadata=None,
        tuning_cache=None):
    """Fit and save one corrected earlier-only minutes/OT fold artifact.

    This function never fits on the fold's validation block, later folds,
    development outcomes after the fit cutoff, or unfrozen data outside the
    supplied corrected manifest membership.
    """
    if not require_authoritative and evidence_kind == OOF_EVIDENCE_REAL:
        raise MinutesOOFError(
            "real_oof artifacts require authoritative evidence "
            "(require_authoritative=True)")
    if synthetic_only and evidence_kind != OOF_EVIDENCE_SYNTHETIC:
        raise MinutesOOFError(
            "synthetic artifacts must carry evidenceKind=synthetic_fixture_not_real_oof")
    if evidence_kind == OOF_EVIDENCE_SYNTHETIC and not synthetic_only:
        synthetic_only = True
    if evidence_kind not in (OOF_EVIDENCE_REAL, OOF_EVIDENCE_SYNTHETIC):
        raise MinutesOOFError(f"unsupported evidence kind: {evidence_kind!r}")
    _check_manifest_evidence_label(
        manifest, evidence_kind=evidence_kind, synthetic_only=synthetic_only)
    scoring = _scoring_config(scoring_version or "primary") \
        if isinstance(scoring_version, str) and scoring_version in (
            "primary", "alternate", "minute", "minute_weighted") else None
    if scoring is not None:
        scoring_weights = scoring["weights"]
        scoring_version = scoring["scoringVersion"]
    else:
        scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        scoring_version = scoring_version or mr.PRIMARY_SCORING_VERSION
    feature_columns = tuple(feature_columns or mm.DEFAULT_FEATURE_COLUMNS)
    base_hgb_settings = dict(base_hgb_settings or mm.HGB_BASE_SETTINGS)
    quantiles = tuple(float(q) for q in quantiles)
    execution_timestamp = (replay.canonical_timestamp(
        execution_timestamp, label="execution_timestamp")
        if execution_timestamp not in (None, "")
        else datetime.now(timezone.utc).isoformat())
    if training_label_snapshot is None and isinstance(training_label_snapshots, dict):
        training_label_snapshot = (
            training_label_snapshots.get(block_descriptor["blockId"])
            or training_label_snapshots.get(str(block_descriptor.get("fold")))
            or training_label_snapshots.get(block_descriptor["foldLabel"]))
    diagnostic_fixture_fallback = bool(
        (evidence_kind != OOF_EVIDENCE_REAL or synthetic_only)
        and revision_store is None and training_label_snapshot is None)
    membership = extract_fold_training_membership(
        block_descriptor, cases=cases, outcomes=outcomes,
        revision_store=revision_store,
        training_label_snapshot=training_label_snapshot, targets=targets,
        scoring_weights=scoring_weights,
        require_authoritative=require_authoritative,
        allow_diagnostic_fallback=diagnostic_fixture_fallback,
        context=block_descriptor["blockId"])
    # Determine target mode from corrected training labels using original
    # coverage/minimum-row design (unless caller supplies fixture overrides).
    pre_collected = mm._collect_training_rows(
        membership["trainingCases"], membership["usedOutcomes"],
        feature_columns,
        case_weights=membership["trainingWeights"],
        coverage_threshold=coverage_threshold,
        minimum_rows=minimum_rows)
    target_mode = pre_collected["targetMode"]
    fallback_reason = pre_collected["fallbackReason"]
    # Keep only outcomes that have a target in the selected mode.
    fit_outcomes = {}
    for oid, outcome in membership["usedOutcomes"].items():
        if mm._minutes_target_from_outcome(outcome, target_mode) is not None:
            fit_outcomes[oid] = outcome
    if not fit_outcomes:
        raise MinutesOOFError(
            f"{block_descriptor['blockId']}: no training outcomes have a target "
            f"for targetMode={target_mode}")
    fit_cases = []
    fit_weights = []
    cases_by_outcome = defaultdict(list)
    for case in membership["trainingCases"]:
        if case.get("outcomeId") in fit_outcomes:
            cases_by_outcome[str(case["outcomeId"])].append(case)
    for oid in sorted(fit_outcomes):
        items = sorted(cases_by_outcome.get(oid) or [],
                       key=lambda item: (replay.canonical_origin(item["origin"]),
                                         str(item.get("caseId"))))
        if not items:
            continue
        weight = 1.0 / float(len(items))
        for case in items:
            copy_case = copy.deepcopy(case)
            copy_case["caseWeight"] = weight
            copy_case["outcomeWeight"] = 1.0
            copy_case["correctedCaseWeight"] = weight
            fit_cases.append(copy_case)
            fit_weights.append(weight)
    if not fit_cases:
        raise MinutesOOFError(
            f"{block_descriptor['blockId']}: no training cases for selected target mode")
    tuning = _strip_timing(tune_minutes_head_earlier(
        block_descriptor, manifest, membership=membership, cases=cases,
        outcomes=outcomes, revision_store=revision_store,
        training_label_snapshots=training_label_snapshots, targets=targets,
        scoring_weights=scoring_weights,
        require_authoritative=require_authoritative,
        allow_diagnostic_fallback=diagnostic_fixture_fallback,
        target_mode=target_mode, feature_columns=feature_columns,
        configs=tuning_configs, tuning_quantiles=tuning_quantiles,
        base_hgb_settings=base_hgb_settings, cache=tuning_cache))
    selected = tuning.get("selectedConfig") or {}
    settings = dict(base_hgb_settings)
    if "max_leaf_nodes" in selected:
        settings["max_leaf_nodes"] = int(selected["max_leaf_nodes"])
    if "min_samples_leaf" in selected:
        settings["min_samples_leaf"] = int(selected["min_samples_leaf"])
    candidate_version = _candidate_version_for(block_descriptor["blockId"])
    candidate = mm.MinutesBoostedCandidate(
        quantiles=quantiles,
        feature_columns=feature_columns,
        hgb_settings=settings,
        coverage_threshold=coverage_threshold,
        minimum_rows=minimum_rows,
        target_mode=target_mode,
        fallback_reason=fallback_reason)
    metadata = {
        "targetSummary": pre_collected["summary"],
        "scoringVersion": scoring_version,
        "scoringSource": "corrected_fold_membership",
        "featureLevel": mm.FEATURE_LEVEL,
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "minutesOOFVersion": OOF_MODULE_VERSION,
        "fold": block_descriptor.get("fold"),
        "foldLabel": block_descriptor["foldLabel"],
        "blockId": block_descriptor["blockId"],
        "tuning": {
            "source": "earlier_only_corrected_folds",
            "tuningVersion": tuning.get("tuningVersion"),
            "tuningStatus": tuning.get("tuningStatus"),
            "selected": tuning.get("selected"),
            "selectedConfig": selected,
            "tuningTargetMode": target_mode,
            "tuningBlocks": tuning.get("tuningBlocks"),
            "excludedTuningBlocks": tuning.get("excludedTuningBlocks"),
            "selectionProtocol": tuning.get("protocol"),
        },
        "featureGapNotes": {
            "shortGameAndTeammates": mm.SHORT_GAME_FEATURE_NOTE,
            "capsAndRestrictions": (
                "documented origin-valid caps are applied post-head to "
                "exposure draws with provenance; frozen schema has only "
                "aggregate role_event_* columns, not cap/restriction inputs"),
        },
        "inputsNeverUsed": [
            "target_game_actual_minutes", "target_game_actual_starter",
            "target_game_margin", "future_injury_or_availability",
            "outcome_box_score",
        ],
    }
    candidate.fit(
        fit_cases, fit_outcomes, case_weights=fit_weights,
        feature_columns=feature_columns, scoring_weights=scoring_weights,
        training_cutoff=membership["cutoffRes"]["value"], metadata=metadata)
    distinct_used = int(candidate.training_summary.get("distinctOutcomesUsed", 0))
    if distinct_used != len(fit_outcomes):
        raise MinutesOOFError(
            f"{block_descriptor['blockId']}: candidate used {distinct_used} "
            f"outcomes but {len(fit_outcomes)} were selected")
    candidate.candidateVersion = candidate_version
    candidate.feature_version = mf.FEATURE_VERSION
    candidate.calibration_version = OOF_CALIBRATION_VERSION
    candidate.preprocessing_version = OOF_PREPROCESSING_VERSION
    candidate.evidence_kind = evidence_kind
    candidate.synthetic_only = bool(synthetic_only)
    candidate.fold = block_descriptor.get("fold")
    candidate.fold_label = block_descriptor["foldLabel"]
    candidate.block_id = block_descriptor["blockId"]
    fit_manifest = _build_corrected_artifact_fit_manifest(
        membership, block_descriptor, candidate_version=candidate_version,
        execution_timestamp=execution_timestamp, evidence_kind=evidence_kind,
        synthetic_only=synthetic_only)
    candidate.fit_manifest = fit_manifest
    candidate.training_cutoff = fit_manifest["fitInformationCutoff"]
    candidate.tuning_info = tuning
    shape_provenance = _shape_provenance(candidate)
    validation_coverage = _training_validation_coverage(
        candidate, block_descriptor, cases=cases,
        validation_ids=membership["validationOutcomeIds"])
    source_versions = {
        "moduleVersion": OOF_MODULE_VERSION,
        "legacyMinutesModuleVersion": mm.MODULE_VERSION,
        "candidateVersion": candidate_version,
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "targetContractVersion": mm.TARGET_CONTRACT_VERSION,
        "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "exposureFixtureVersion": OOF_FIXTURE_VERSION,
        "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
        "oofVersion": OOF_MODULE_VERSION,
    }
    payload, arrays = mm.serialize_minutes_head(candidate)
    payload = _json_safe(payload)
    payload.update({
        "minutesOOFVersion": OOF_MODULE_VERSION,
        "minutesOOFArtifactVersion": OOF_ARTIFACT_VERSION,
        "artifactKind": OOF_ARTIFACT_KIND,
        "blockId": block_descriptor["blockId"],
        "fold": block_descriptor.get("fold"),
        "foldLabel": block_descriptor["foldLabel"],
        "foldInfo": {
            "blockId": block_descriptor["blockId"],
            "fold": block_descriptor.get("fold"),
            "kind": block_descriptor.get("kind"),
            "splitName": block_descriptor.get("splitName"),
            "validationStart": block_descriptor["validationStart"],
            "validationEnd": block_descriptor["validationEnd"],
            "trainEnd": block_descriptor.get("trainEnd"),
        },
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(synthetic_only),
        "candidateVersion": candidate_version,
        "modelVersion": candidate_version,
        "calibrationVersion": OOF_CALIBRATION_VERSION,
        "preprocessingVersion": OOF_PREPROCESSING_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "fitCutoffs": {
            "fitInformationCutoff": fit_manifest["fitInformationCutoff"],
            "fitInformationCutoffBoundary": fit_manifest[
                "fitInformationCutoffBoundary"],
            "latestIncludedDate": fit_manifest[
                "fitInformationCutoffLatestIncludedDate"],
            "maxInputAvailability": fit_manifest["maxInputAvailability"],
            "maxInputAvailabilitySource": fit_manifest[
                "maxInputAvailabilitySource"],
            "maxInputAvailabilityEvidenceQuality": fit_manifest[
                "maxInputAvailabilityEvidenceQuality"],
            "featureInformationCutoff": fit_manifest[
                "fitInformationCutoff"],
            "artifactCutoffs": dict(fit_manifest.get("artifactCutoffs") or {}),
            "calibrationInformationCutoff": fit_manifest.get(
                "calibrationInformationCutoff"),
        },
        "seed": int(mm.HGB_SEED),
        "hgbSeed": int(mm.HGB_SEED),
        "defaultDrawCount": int(default_draw_count),
        "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "exposureFixtureVersion": OOF_FIXTURE_VERSION,
        "exposureSampling": {
            "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "rngStream": mm.EXPOSURE_RNG_STREAM,
            "algorithm": "numpy.random.Generator(PCG64)",
            "seedPolicy": (
                "prediction seed from case seed or explicit shared seed; "
                "sequential inverse-CDF regulation/whole, OT indicator, OT "
                "pool and compatible-OT draws"),
            "scenarioIdRule": "{caseId}::draw::{index:04d}",
            "scenarioIdLength": 4,
            "defaultDrawCount": int(default_draw_count),
        },
        "shapeProvenance": shape_provenance,
        "trainingMembership": {
            "manifestTrainingOutcomeCount": membership["counts"][
                "manifestTrainingOutcomeCount"],
            "usedOutcomeCount": len(fit_outcomes),
            "usedOutcomeIdsSha256": replay.canonical_sha256(
                sorted(fit_outcomes)),
            "usedOutcomeDateRange": {
                "from": min(_outcome_target_day(o)
                            for o in fit_outcomes.values()),
                "to": max(_outcome_target_day(o)
                          for o in fit_outcomes.values()),
            },
            "trainingCaseCount": len(fit_cases),
            "trainingWeightSum": float(sum(fit_weights)),
            "evidenceClassifierCounts": membership["counts"][
                "evidenceClassifierCounts"],
            "evidenceExcludedOutcomes": membership["counts"][
                "evidenceExcludedOutcomes"],
            "caseExclusionCounts": membership["counts"]["caseExclusionCounts"],
            "cutoff": membership["counts"]["cutoff"],
            "sameBlockValidationExcluded": True,
        },
        "tuning": tuning,
        "tuningStatus": tuning.get("tuningStatus"),
        "validationCoverage": validation_coverage,
        "oofProvenance": {
            "moduleVersion": OOF_MODULE_VERSION,
            "artifactVersion": OOF_ARTIFACT_VERSION,
            "bundleVersion": OOF_BUNDLE_VERSION,
            "splitManifestVersion": manifest.get("splitManifestVersion"),
            "splitManifestSha256": replay.canonical_sha256(manifest),
            "featureVersion": mf.FEATURE_VERSION,
            "featureColumnsSha256": replay.canonical_sha256(
                list(feature_columns)),
            "correctedMembershipSource": (
                "predeclared corrected split manifest fitManifest + "
                "A01b/A01c as-of-cutoff evidence"),
            "earlierOnlyTuning": True,
            "noSameBlockFit": True,
            "sourceMetadata": copy.deepcopy(source_metadata or {}),
        },
    })
    if synthetic_only:
        payload["syntheticSource"] = (
            "deterministic synthetic fixture dataset for contract/tests only; "
            "not real player/game evidence and not real OOF")
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    saved = mr.save_artifact(
        artifact_dir, payload,
        candidate_id=mm.CANDIDATE_ID,
        candidate_version=candidate_version,
        training_cutoff=fit_manifest["fitInformationCutoff"],
        scoring_version=scoring_version,
        source_versions=source_versions,
        arrays=arrays,
        fit_manifest=fit_manifest,
        model_version=candidate_version)
    # Add A09a top-level manifest provenance and recompute self-hash.
    manifest_path = artifact_dir / "artifact_manifest.json"
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_payload.update({
        "artifactKind": OOF_ARTIFACT_KIND,
        "minutesOOFVersion": OOF_MODULE_VERSION,
        "minutesOOFArtifactVersion": OOF_ARTIFACT_VERSION,
        "blockId": block_descriptor["blockId"],
        "fold": block_descriptor.get("fold"),
        "foldLabel": block_descriptor["foldLabel"],
        "foldInfo": {
            "blockId": block_descriptor["blockId"],
            "fold": block_descriptor.get("fold"),
            "kind": block_descriptor.get("kind"),
            "splitName": block_descriptor.get("splitName"),
            "validationStart": block_descriptor["validationStart"],
            "validationEnd": block_descriptor["validationEnd"],
            "trainEnd": block_descriptor.get("trainEnd"),
        },
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(synthetic_only),
        "featureCutoff": fit_manifest["fitInformationCutoff"],
        "availabilityCutoff": fit_manifest["maxInputAvailability"],
        "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "exposureFixtureVersion": OOF_FIXTURE_VERSION,
        "shapeProvenanceVersion": "pit-minutes-shape-provenance-1",
        "tuningVersion": tuning.get("tuningVersion"),
        "tuningStatus": tuning.get("tuningStatus"),
        "seed": int(mm.HGB_SEED),
        "defaultDrawCount": int(default_draw_count),
        "syntheticSource": payload.get("syntheticSource") if synthetic_only else None,
    })
    unsigned = {key: value for key, value in manifest_payload.items()
                if key != "manifestSha256"}
    manifest_payload["manifestSha256"] = replay.canonical_sha256(unsigned)
    _write_json(manifest_path, manifest_payload)
    candidate.artifact_manifest = manifest_payload
    files = {}
    for name in ("artifact_manifest.json", "payload.json", "arrays.npz"):
        item = artifact_dir / name
        if item.exists():
            files[name] = _file_record(item)
    record = {
        "status": "fitted",
        "blockId": block_descriptor["blockId"],
        "fold": block_descriptor.get("fold"),
        "foldLabel": block_descriptor["foldLabel"],
        "kind": block_descriptor.get("kind"),
        "artifactDir": str(artifact_dir),
        "artifactManifestSha256": manifest_payload["manifestSha256"],
        "artifactFiles": files,
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate_version,
        "trainingCutoff": fit_manifest["fitInformationCutoff"],
        "fitCutoffs": payload["fitCutoffs"],
        "targetMode": target_mode,
        "datasetFallback": bool(candidate.dataset_fallback),
        "fallbackReason": fallback_reason,
        "quantiles": [float(q) for q in quantiles],
        "hgbSettings": settings,
        "seed": int(mm.HGB_SEED),
        "defaultDrawCount": int(default_draw_count),
        "shapeProvenance": {
            "source": shape_provenance["source"],
            "assumption": shape_provenance["assumption"],
            "pooledRows": shape_provenance["pooledRows"],
            "stratumShapeCount": shape_provenance["stratumShapeCount"],
        },
        "trainingSummary": _json_safe(candidate.training_summary),
        "trainingMembership": payload["trainingMembership"],
        "tuning": tuning,
        "tuningStatus": tuning.get("tuningStatus"),
        "tuningSelected": tuning.get("selected"),
        "tuningBlocksUsed": tuning.get("tuningBlocks"),
        "tuningBlocksExcluded": tuning.get("excludedTuningBlocks"),
        "validationCoverage": validation_coverage,
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(synthetic_only),
        "blockers": ([] if not synthetic_only else list(OOF_SYNTHETIC_BLOCKERS)),
    }
    return {"record": record, "candidate": candidate, "manifest": manifest_payload,
            "payload": payload, "arrays": arrays, "membership": membership,
            "fitManifest": fit_manifest, "tuning": tuning,
            "validationCoverage": validation_coverage,
            "shapeProvenance": shape_provenance}


def _artifact_summary(manifest, payload=None):
    fit = manifest.get("fitManifest") if isinstance(manifest, dict) else None
    fit = fit if isinstance(fit, dict) else {}
    return {
        "artifactKind": manifest.get("artifactKind"),
        "minutesOOFVersion": manifest.get("minutesOOFVersion"),
        "minutesOOFArtifactVersion": manifest.get("minutesOOFArtifactVersion"),
        "blockId": manifest.get("blockId"),
        "fold": manifest.get("fold"),
        "foldLabel": manifest.get("foldLabel"),
        "evidenceKind": manifest.get("evidenceKind"),
        "syntheticOnly": bool(manifest.get("syntheticOnly")),
        "notRealEvidence": bool(manifest.get("notRealEvidence")),
        "fitInformationCutoff": fit.get("fitInformationCutoff"),
        "maxInputAvailability": fit.get("maxInputAvailability"),
        "artifactCutoffs": fit.get("artifactCutoffs"),
        "modelVersion": fit.get("modelVersion"),
        "calibrationVersion": fit.get("calibrationVersion"),
        "preprocessingVersion": fit.get("preprocessingVersion"),
        "featureVersion": fit.get("featureVersion"),
        "trainingOutcomeCount": len(fit.get("trainingOutcomeIds") or []),
    }


class MinutesOOFHead:
    """Read-only production inference adapter for a corrected fold artifact.

    Exposes the candidate interface consumed by A09d (``predict_exposure`` and
    ``predict``) with explicit shared exposure validation and canonical
    prediction-status/evidence reporting.  The artifact is never written.
    """

    def __init__(self, model, manifest, payload, arrays):
        self.model = model
        self.artifact_manifest = manifest
        self.manifest = manifest
        self.payload = payload
        self.arrays = arrays
        self.candidateId = manifest["candidateId"]
        self.candidateVersion = manifest["candidateVersion"]
        self.training_cutoff = manifest.get("trainingCutoff")
        self.fit_manifest = copy.deepcopy(manifest.get("fitManifest"))
        self.fitManifest = self.fit_manifest
        self.fold = manifest.get("fold")
        self.fold_label = manifest.get("foldLabel")
        self.block_id = manifest.get("blockId")
        self.foldInfo = manifest.get("foldInfo")
        self.evidence_kind = manifest.get("evidenceKind")
        self.evidenceKind = self.evidence_kind
        self.synthetic_only = bool(manifest.get("syntheticOnly"))
        self.syntheticOnly = self.synthetic_only
        self.not_real_evidence = bool(manifest.get("notRealEvidence"))
        self.notRealEvidence = self.not_real_evidence
        self.calibration_version = (self.fit_manifest or {}).get(
            "calibrationVersion")
        self.preprocessing_version = (self.fit_manifest or {}).get(
            "preprocessingVersion")
        self.feature_version = (self.fit_manifest or {}).get(
            "featureVersion") or mf.FEATURE_VERSION
        self.quantiles = tuple(model.quantiles)
        self.feature_columns = tuple(model.feature_columns)
        self.source_version = self.candidateVersion
        self.artifact_summary = _artifact_summary(manifest, payload)

    def __getattr__(self, name):
        # Delegate feature/shape/donor attributes to the underlying candidate.
        return getattr(self.model, name)

    def fit(self, *args, **kwargs):
        raise RuntimeError(
            "loaded corrected minutes fold artifact is read-only; refit "
            "through the earlier-only fold runner against a frozen dataset")

    def predict_exposure(self, case, draw_count=320, seed=None, *,
                         cap_events=None, known_caps=None,
                         include_period_profiles=True, metadata=None):
        exposure = self.model.predict_exposure(
            case, draw_count=int(draw_count), seed=seed, cap_events=cap_events,
            known_caps=known_caps,
            include_period_profiles=bool(include_period_profiles),
            metadata=metadata)
        if isinstance(exposure, dict) and "exposure" in exposure and \
                "contractVersion" not in exposure:
            exposure = exposure["exposure"]
        expected_identity = {}
        if isinstance(case, dict):
            for field in ("caseId", "outcomeId", "playerId", "gameId", "origin"):
                if case.get(field) not in (None, ""):
                    expected_identity[field] = case.get(field)
        mm.validate_minutes_exposure(
            exposure, expected_draw_count=int(draw_count),
            expected_identity=expected_identity or None)
        if seed is not None and int(exposure.get("seed", -1)) != int(seed):
            raise ValueError("exposure seed does not equal requested shared seed")
        return exposure

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        n = int(draw_count)
        output = self.model.predict(
            case, draw_count=n, seed=seed, scoring_weights=scoring_weights,
            metadata=metadata)
        if not isinstance(output, dict):
            raise MinutesOOFError("minutes model returned no output mapping")
        # Ensure shared prediction-outcome status contract is present and
        # valid for usable/fallback/excluded outputs.
        coverage = output.get("coverage") if isinstance(output.get("coverage"), dict) else {}
        raw_status = str(coverage.get("status") or "").casefold()
        if output.get("excluded") is True or raw_status == "excluded" or \
                output.get("available") is False:
            canonical_status = mpc.STATUS_EXCLUDED
        elif bool(output.get("fallback")) or raw_status == "fallback":
            canonical_status = mpc.STATUS_FALLBACK
        else:
            canonical_status = mpc.STATUS_USABLE
        if not isinstance(output.get("predictionOutcome"), dict):
            if canonical_status == mpc.STATUS_FALLBACK and \
                    not isinstance(output.get("fallbackMetadata"), dict):
                output["fallbackMetadata"] = mpc.build_fallback_metadata(
                    source=self.candidateId,
                    version=self.candidateVersion,
                    reason=(coverage.get("fallbackReason")
                            or "minutes_candidate_fallback"),
                    usable_draw_count=max(1, n),
                    scoring_version=(output.get("scoringVersion")
                                     or mr.PRIMARY_SCORING_VERSION),
                    scoring_weights=scoring_weights,
                    delegated_to_released=False)
            outcome = mpc.build_prediction_outcome(
                output, status=canonical_status,
                scoring_weights=scoring_weights,
                provenance={
                    "source": self.candidateId,
                    "candidateVersion": self.candidateVersion,
                    "fold": self.fold,
                    "evidenceKind": self.evidence_kind,
                    "syntheticOnly": self.synthetic_only,
                })
            output["predictionOutcome"] = outcome
        mpc.validate_prediction_outcome(
            output["predictionOutcome"], output=output,
            expected_draw_count=n)
        output["predictionStatus"] = canonical_status
        output["minutesEvidenceKind"] = self.evidence_kind
        output["syntheticOnly"] = self.synthetic_only
        output["notRealEvidence"] = self.not_real_evidence
        output["fold"] = self.fold
        output["artifactManifestSha256"] = self.manifest.get("manifestSha256")
        output["evidenceStatus"] = {
            "status": ("excluded" if canonical_status == mpc.STATUS_EXCLUDED
                       else "point_in_time_valid"),
            "fitInformationCutoff": self.training_cutoff,
            "maxInputAvailability": (self.fit_manifest or {}).get(
                "maxInputAvailability"),
            "fold": self.fold,
            "evidenceKind": self.evidence_kind,
            "syntheticOnly": self.synthetic_only,
            "notRealEvidence": self.not_real_evidence,
        }
        report = mm.validate_minutes_output(
            output, case, expected_draw_count=n)
        output["minutesValidation"] = {
            "valid": bool(report.get("valid")),
            "excluded": bool(report.get("excluded")),
            "fallback": bool(report.get("fallback")),
            "coverageStatus": report.get("coverageStatus"),
        }
        return output

    def validate_output(self, output, case, *, expected_draw_count=None):
        report = mm.validate_minutes_output(
            output, case, expected_draw_count=expected_draw_count)
        if isinstance(output.get("predictionOutcome"), dict):
            mpc.validate_prediction_outcome(
                output["predictionOutcome"], output=output,
                expected_draw_count=expected_draw_count)
        return report


def load_minutes_fold_artifact(
        path, *, allow_synthetic_fixture=False, origin=None, target_date=None,
        fold=None, evaluation_start=None, evaluated_outcome_ids=None,
        require_authoritative=False):
    """Load, hash-verify and validate one corrected fold minutes artifact.

    Production inference defaults to rejecting synthetic fixture artifacts and
    any legacy/placeholder/wrong-version artifact.  Pass
    ``allow_synthetic_fixture=True`` only for explicitly non-real fixture
    consumption/tests.
    """
    path = Path(path)
    try:
        loaded = mr.load_artifact(
            path, read_only=True, origin=origin, target_date=target_date,
            fold=fold, evaluation_start=evaluation_start,
            evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=require_authoritative)
    except mr.ConsumerEvidenceError:
        raise
    except ValueError as error:
        message = str(error)
        if "legacy artifact" in message or "unsupported artifact contract" in message:
            raise MinutesOOFVersionError(message) from error
        raise
    manifest = loaded["manifest"]
    payload = loaded["payload"]
    arrays = loaded["arrays"] or {}
    if manifest.get("artifactContractVersion") != mr.ARTIFACT_CONTRACT_VERSION:
        raise MinutesOOFVersionError(
            f"unsupported minutes OOF artifact contract version "
            f"{manifest.get('artifactContractVersion')!r}")
    if manifest.get("artifactKind") != OOF_ARTIFACT_KIND or \
            payload.get("artifactKind") != OOF_ARTIFACT_KIND:
        raise MinutesOOFVersionError(
            "artifact is not a corrected minutes OOF fold artifact "
            "(missing/wrong artifactKind)")
    if manifest.get("minutesOOFVersion") != OOF_MODULE_VERSION or \
            payload.get("minutesOOFVersion") != OOF_MODULE_VERSION:
        raise MinutesOOFVersionError(
            "unsupported minutes OOF module version")
    if manifest.get("minutesOOFArtifactVersion") != OOF_ARTIFACT_VERSION or \
            payload.get("minutesOOFArtifactVersion") != OOF_ARTIFACT_VERSION:
        raise MinutesOOFVersionError(
            "unsupported minutes OOF artifact version; refit and re-export "
            f"under {OOF_ARTIFACT_VERSION!r}")
    if manifest.get("candidateId") != mm.CANDIDATE_ID or \
            payload.get("candidateId") != mm.CANDIDATE_ID:
        raise MinutesOOFVersionError(
            "artifact candidateId is not the boosted minutes distribution head")
    if manifest.get("candidateVersion") != payload.get("candidateVersion"):
        raise MinutesOOFVersionError(
            "payload candidateVersion disagrees with artifact manifest")
    if str(manifest.get("fold")) != str(payload.get("fold")):
        raise MinutesOOFVersionError("payload fold disagrees with artifact manifest")
    if fold is not None:
        requested = fold
        if isinstance(fold, dict):
            requested = fold.get("fold")
        label = str(requested)
        if label.startswith("fold_"):
            label = label[5:]
        if requested is not None and str(manifest.get("fold")) != str(
                int(label) if label.isdigit() else requested) and \
                str(manifest.get("foldLabel")) != str(requested):
            raise MinutesOOFVersionError(
                f"artifact fold {manifest.get('fold')!r} disagrees with "
                f"requested fold {requested!r}")
    evidence_kind = manifest.get("evidenceKind")
    if evidence_kind not in (OOF_EVIDENCE_REAL, OOF_EVIDENCE_SYNTHETIC):
        raise MinutesOOFVersionError(
            f"unsupported artifact evidenceKind: {evidence_kind!r}")
    synthetic_only = bool(manifest.get("syntheticOnly"))
    if bool(payload.get("syntheticOnly")) != synthetic_only or \
            bool(manifest.get("notRealEvidence")) != synthetic_only or \
            bool(payload.get("notRealEvidence")) != synthetic_only:
        raise MinutesOOFVersionError(
            "artifact syntheticOnly/notRealEvidence labels are inconsistent")
    if synthetic_only != (evidence_kind == OOF_EVIDENCE_SYNTHETIC):
        raise MinutesOOFVersionError(
            "artifact evidenceKind disagrees with syntheticOnly flag")
    if synthetic_only and not allow_synthetic_fixture:
        raise MinutesOOFVersionError(
            "synthetic fixture artifact is clearly non-real and rejected for "
            "production consumption; pass allow_synthetic_fixture=True for "
            "fixture-only tests or rebuild from an authorized frozen corrected "
            "dataset")
    if payload.get("exposureContractVersion") != mr.EXPOSURE_CONTRACT_VERSION or \
            manifest.get("exposureContractVersion") != mr.EXPOSURE_CONTRACT_VERSION:
        raise MinutesOOFVersionError("unsupported exposure contract version")
    if payload.get("exposureFixtureVersion") != OOF_FIXTURE_VERSION:
        raise MinutesOOFVersionError("unsupported exposure fixture version")
    fit_manifest = manifest.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        raise MinutesOOFVersionError("artifact manifest missing fitManifest")
    cutoffs = fit_manifest.get("artifactCutoffs")
    if not isinstance(cutoffs, dict):
        raise MinutesOOFVersionError(
            "artifact fitManifest missing artifactCutoffs roles")
    missing_roles = [role for role in OOF_REQUIRED_ARTIFACT_CUTOFF_ROLES
                     if role not in cutoffs]
    if missing_roles:
        raise MinutesOOFVersionError(
            f"artifact fitManifest missing required artifactCutoffs roles "
            f"{missing_roles}")
    if not str(fit_manifest.get("calibrationVersion") or "").strip():
        raise MinutesOOFVersionError(
            "artifact fitManifest missing calibrationVersion")
    shape_provenance = payload.get("shapeProvenance")
    if not isinstance(shape_provenance, dict) or \
            not shape_provenance.get("periodShapeVersion"):
        raise MinutesOOFVersionError(
            "artifact payload missing shape provenance")
    mf.validate_feature_artifact_contract(
        manifest, payload, allow_subset_columns=True,
        context="minutes OOF artifact")
    try:
        model = mm._candidate_from_payload(payload, arrays, manifest=manifest)
    except mr.ConsumerEvidenceError as error:
        if error.reason in ("placeholder_artifact", "legacy_artifact"):
            raise MinutesOOFVersionError(str(error)) from error
        raise
    model.candidateId = manifest["candidateId"]
    model.candidateVersion = manifest["candidateVersion"]
    model.training_cutoff = manifest["trainingCutoff"]
    model.calibration_version = fit_manifest.get("calibrationVersion")
    model.preprocessing_version = fit_manifest.get("preprocessingVersion")
    model.feature_version = (fit_manifest.get("featureVersion")
                             or mf.FEATURE_VERSION)
    model.artifact_manifest = manifest
    model.evidence_kind = evidence_kind
    model.synthetic_only = synthetic_only
    model.fold = manifest.get("fold")
    model.fold_label = manifest.get("foldLabel")
    model.block_id = manifest.get("blockId")
    model.oof_metadata = _artifact_summary(manifest, payload)
    return MinutesOOFHead(model, manifest, payload, arrays)


# ---------------------------------------------------------------------------
# Deterministic synthetic corrected dataset (contract/test fixture only)
def _coherent_counts(pts):
    pts = int(max(0, pts))
    ftm = min(2, pts)
    rem = pts - ftm
    fg3m = 2 if rem >= 3 else 0
    if fg3m > rem or (rem - fg3m) % 2:
        fg3m = 0 if rem % 2 == 0 else 1
    if fg3m > rem:
        fg3m = 0
        ftm = pts % 2
        rem = pts - ftm
        if rem % 2:
            fg3m = 1
    fgm = (rem - fg3m) // 2
    fga = max(16, fgm + 8)
    fg3a = max(5, fg3m + 3)
    fta = max(2, ftm + 1)
    return fgm, fga, fg3m, fg3a, ftm, fta


def _minutes_target(day, game, pid, regulation, overtime, *, starter=True,
                    known_from=None):
    whole = float(regulation) + float(overtime)
    q = float(regulation) / 4.0
    quarters = [q, q, q, float(regulation) - 3.0 * q]
    seconds = [x * 60.0 for x in quarters] + [float(overtime) * 60.0]
    return {
        "targetSchemaVersion": mm.TARGET_CONTRACT_VERSION,
        "targetType": "verified_regulation_minutes",
        "verificationStatus": "verified_regulation",
        "fallbackReason": None,
        "regulationMinutes": float(regulation),
        "overtimeMinutes": float(overtime),
        "gameMinutes": whole,
        "wholeGameMinutes": whole,
        "quarterMinutes": quarters + [float(overtime)],
        "quarterSeconds": seconds,
        "reconciliationDiff": 0.0,
        "starter": bool(starter),
        "reason": None,
        "knownFrom": known_from or day,
        "playedVerified": True,
        "outcomeId": mf.outcome_id(day, game, pid),
        "gameId": game,
        "playerId": pid,
        "targetDate": day,
        "status": "played",
    }


def _synthetic_played_row(player, day, game, *, pts, minutes, known_from,
                          starter=True):
    fgm, fga, fg3m, fg3a, ftm, fta = _coherent_counts(pts)
    return {
        "player": player, "game": game, "date": day,
        "team": "1610612738", "opponent": "1610612747",
        "status": "played", "min": float(minutes),
        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta, "pts": int(pts),
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 1,
        "pf": 2, "tf": 0, "ff": 0, "starter": bool(starter),
        "disciplineVerified": True, "current": True,
        "known_from": known_from,
    }


def _synthetic_template_cases():
    fixture_path = (Path(__file__).resolve().parent / "fixtures" /
                    "part2_task1" / "feature_fixture.json")
    package = mf.load_fixture_package(fixture_path)
    dataset = mf.build_fixture_dataset(
        package, "fixture_primary", revision_aware=True)
    templates = {}
    for case in dataset["cases"]:
        pid = str(case.get("playerId"))
        if pid not in templates:
            templates[pid] = copy.deepcopy(case)
    preferred = ["900001", "900002", "900003", "900004"]
    ordered = [templates[pid] for pid in preferred if pid in templates]
    if not ordered:
        raise MinutesOOFError("fixture package has no usable template cases")
    return ordered[:4]


def _synthetic_fixture_input_provenance(origin_iso, oid, *, player_id=None,
                                        game_id=None, target_date=None,
                                        case=None):
    available = (replay.parse_timestamp(origin_iso)
                 - timedelta(hours=1)).isoformat()
    fallback_status = {
        "appearances_history": "empty_no_history_rows",
        "team_game_context": "empty_or_unavailable",
        "role_events": "no_events_known_at_origin",
        "hmm_role_model": "no_hmm_params_used",
        "schedule_game_state": "unavailable_no_schedule",
        "origin_identity": "unavailable_no_origin_snapshot",
        "team_identity_history": "unavailable_no_origin_snapshot",
        "injury_report": "no_report_for_target",
        "quarter_evidence": (
            "empty_or_unavailable_no_quarter_history"),
        "closing_evidence": (
            "empty_or_unavailable_no_closing_history"),
        "advanced_stats": "disabled_not_requested",
        "opportunity_features": "disabled_not_requested",
    }
    if not isinstance(case, dict):
        entries = [{
            "source": "appearances",
            "revisionId": f"synthetic-fixture-revision:{oid}:{origin_iso}",
            "availableAt": available,
            "evidenceQuality": "recorded_observation",
        }]
        return mf.make_case_input_provenance(
            entries, origin=origin_iso, player_id=player_id, game_id=game_id,
            target_date=target_date)
    derived = mf.derive_case_source_requirements(case)
    entries = []
    source_map = {}
    for source, requirement in sorted(
            (derived.get("requiredSourceMap") or {}).items()):
        if requirement.get("requirement") != "input_entry":
            continue
        revision_id = (
            f"synthetic-fixture-{source}:{oid}:{origin_iso}")
        count = max(1, int(requirement.get("requiredCount") or 0))
        entry = {
            "source": source,
            "revisionId": revision_id,
            "availableAt": available,
            "evidenceQuality": "recorded_observation",
        }
        if source in (
                "appearances", "teamGames", "roleEvents",
                "quarterEvidence", "closingEvidence"):
            entry["componentCount"] = count
            entry["componentRevisionIdsSha256"] = replay.canonical_sha256([
                f"{revision_id}:member:{index}" for index in range(count)])
        if source == "scoring" and case.get("scoringVersion") not in (
                None, ""):
            entry["scoringVersion"] = str(case.get("scoringVersion"))
        entries.append(entry)
    for source, specs in sorted(
            (derived.get("fallbackProofMap") or {}).items()):
        if any(entry["source"] == source for entry in entries):
            continue
        family = specs[0].get("family")
        status = fallback_status.get(family, "empty_or_unavailable")
        record = {"status": status, "explicitFallback": True}
        if source == "appearances":
            record.update({
                "rowCount": 0, "eligibleRowCount": 0,
                "emptyHistoryVerified": True,
                "emptyHistoryProof": {
                    "origin": origin_iso, "targetDate": target_date,
                    "lookupUpperBound": target_date,
                    "sourceTable": "appearances",
                    "observedRowCount": 0,
                    "eligiblePlayedRowCount": 0, "verified": True}})
        source_map[source] = record
    return mf.make_case_input_provenance(
        entries, origin=origin_iso, player_id=player_id, game_id=game_id,
        target_date=target_date, sources=source_map,
        features=case.get("features"), missingness=case.get("missingness"),
        missingness_flags=case.get("missingnessFlags"),
        case_universe=case.get("caseUniverse"),
        coverage=case.get("coverage"),
        scoring_version=case.get("scoringVersion"))


def build_synthetic_minutes_corrected_fixture():
    """Build a deterministic synthetic corrected dataset + revision store.

    SYNTHETIC ONLY: all players/games/rows are invented contract fixtures and
    never count as real evidence, authoritative coverage or release-gate data.
    """
    templates = _synthetic_template_cases()
    player_ids = [str(template["playerId"]) for template in templates]
    fold_dates = {
        1: ["2026-01-08", "2026-01-22"],
        2: ["2026-02-05", "2026-02-19"],
        3: ["2026-03-05", "2026-03-19"],
        4: ["2026-04-02", "2026-04-16", "2026-04-30"],
        5: ["2026-10-08", "2026-10-22"],
        6: ["2026-11-05", "2026-11-19", "2026-11-26"],
    }
    dates = (
        ["2025-11-05", "2025-11-19", "2025-12-03", "2025-12-17"]
        + fold_dates[1] + fold_dates[2] + fold_dates[3] + fold_dates[4]
        + ["2026-05-14", "2026-06-11", "2026-07-09", "2026-08-06",
           "2026-09-03", "2026-09-24"]
        + fold_dates[5] + fold_dates[6]
        + ["2026-12-03", "2026-12-10", "2026-12-15"]
    )
    regulation_by_player = {
        0: [14.0, 22.0, 31.0, 38.0],
        1: [26.0, 34.0, 33.0, 40.0],
        2: [9.0, 15.0, 19.0, 24.0],
        3: [29.0, 36.0, 32.0, 42.0],
    }
    rows = []
    outcomes = {}
    cases = []
    for date_index, day in enumerate(dates):
        day_date = date.fromisoformat(day)
        known = (day_date + timedelta(days=1)).isoformat() + "T12:00:00+00:00"
        season = "2026" if day < "2026-07-01" else "2027"
        game = f"00226{date_index:05d}"
        for player_index, template in enumerate(templates):
            pid = player_ids[player_index]
            regulation = regulation_by_player[player_index][
                (date_index + player_index) % 4]
            overtime = 0.0
            if (date_index + 2 * player_index) % 7 == 0:
                overtime = 5.0
            if (date_index + player_index) % 13 == 0:
                overtime = 10.0
            whole = regulation + overtime
            pts = 8 + ((date_index * 3 + player_index * 5) % 25)
            row = _synthetic_played_row(
                pid, day, game, pts=pts, minutes=whole,
                known_from=known, starter=(player_index in (1, 3)))
            rows.append(row)
            outcome = mf.build_outcome_record(
                row, league="fixture-league-primary", season=season)
            outcome["outcomeId"] = mf.outcome_id(day, game, pid)
            outcome["minutesTarget"] = _minutes_target(
                day, game, pid, regulation, overtime,
                starter=(player_index in (1, 3)), known_from=known)
            outcome["minutes"] = whole
            outcome["targetDate"] = day
            outcome["gameId"] = game
            outcome["playerId"] = pid
            outcomes[outcome["outcomeId"]] = outcome
            for offset in mf.ORIGIN_LEAD_OFFSETS_DAYS:
                origin_day = day_date - timedelta(days=offset)
                origin_iso = (origin_day.isoformat()
                              + "T12:00:00+00:00")
                case = copy.deepcopy(template)
                oid = outcome["outcomeId"]
                case["origin"] = origin_iso
                case["informationCutoff"] = origin_iso
                case["knownDateBound"] = origin_iso
                case["targetDate"] = day
                case["gameId"] = game
                case["playerId"] = pid
                case["outcomeId"] = oid
                case["caseId"] = replay.case_id(origin_iso, day, pid, game)
                case["league"] = "fixture-league-primary"
                case["season"] = season
                case["featureVersion"] = mf.FEATURE_VERSION
                case["split"] = "training" if day <= mf.SPLIT_TRAINING[1] else "development"
                case["legacySplit"] = mf.split_for_date(day)
                case["originLeadOffsetDays"] = int(offset)
                case["leadBucket"] = mf.lead_bucket(float(offset) * 24.0)
                case["forecastLeadHours"] = float(offset) * 24.0
                case["caseWeight"] = 1.0 / float(
                    len(mf.ORIGIN_LEAD_OFFSETS_DAYS))
                case["seed"] = 5000 + date_index * 10 + player_index
                # Synthetic fixture contract: exercise authoritative
                # origin-universe eligibility alongside canonical provenance.
                universe = mf.make_origin_universe_record()
                team = case.get("team") or "1610612738"
                opponent = case.get("opponent") or "1610612747"
                case["team"] = team
                case["opponent"] = opponent
                case["caseUniverse"] = universe
                coverage = dict(case.get("coverage") or {})
                coverage.update(mf.make_origin_universe_coverage(
                    universe, team=team, opponent=opponent))
                case["coverage"] = coverage
                case["inputProvenance"] = _synthetic_fixture_input_provenance(
                    origin_iso, oid, player_id=pid, game_id=game,
                    target_date=day, case=case)
                case["caseKey"] = {
                    "gameId": game, "playerId": pid, "origin": origin_iso,
                    "targetDate": day,
                    "scoringVersion": case.get("scoringVersion"),
                }
                cases.append(case)
    store = mf._c25_engineering_sqlite_fixture_store(rows)
    manifest = mr.build_corrected_split_manifest(
        cases, outcomes, store=store,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        scoring_version=mr.PRIMARY_SCORING_VERSION,
        league="fixture-league-primary", season="2027",
        require_authoritative=True, include_diagnostic_cohort=False,
        include_membership_entries=True, include_outcome_ids=True,
        execution_timestamp=OOF_FIXTURE_TIMESTAMP,
        generated_at_utc="2026-12-22T13:27:41Z",
        validate_each_case=False,
        source_metadata={
            "syntheticFixtureOnly": True,
            "notRealEvidence": True,
            "evidenceKind": OOF_EVIDENCE_SYNTHETIC,
            "note": ("deterministic synthetic contract fixture; never real "
                     "player/game evidence or real OOF"),
        })
    return {
        "cases": cases,
        "outcomes": outcomes,
        "rows": rows,
        "store": store,
        "manifest": manifest,
        "metadata": {
            "syntheticOnly": True, "notRealEvidence": True,
            "evidenceKind": OOF_EVIDENCE_SYNTHETIC,
            "dateCount": len(dates), "caseCount": len(cases),
            "outcomeCount": len(outcomes),
        },
    }


# ---------------------------------------------------------------------------
# Deterministic shared seeded exposure fixtures for each corrected fold
def _fixture_identity_from_case(case, label=None):
    identity = mm._fixture_case_identity(case, label=label)
    return identity


def _scenario_case_copy(base_case, label):
    copied = copy.deepcopy(base_case)
    identity = _fixture_identity_from_case(base_case, label=label)
    copied["caseId"] = identity["caseId"]
    copied["outcomeId"] = identity["outcomeId"]
    copied["seed"] = int(base_case.get("seed", 0) or 0)
    return copied


def _set_feature(case, column, value):
    index = mf.FEATURE_INDEX.get(column)
    if index is None:
        return
    features = list(case.get("features") or [])
    if len(features) <= index:
        features.extend([None] * (index + 1 - len(features)))
    features[index] = float(value)
    case["features"] = features
    missingness = list(case.get("missingness") or [])
    if len(missingness) > index:
        missingness[index] = 0
        case["missingness"] = missingness


def _zero_history_features(case):
    zero_columns = (
        "hist_minutes_mean_l3", "hist_minutes_std_l3", "hist_minutes_total_l3",
        "hist_minutes_mean_l8", "hist_minutes_std_l8", "hist_minutes_total_l8",
        "hist_minutes_mean_l20", "hist_minutes_std_l20", "hist_minutes_total_l20",
        "ew_minutes_mean", "ew_minutes", "trend_minutes_l3_minus_l8",
        "trend_minutes_l8_minus_l20", "history_played_count",
        "history_played_count_log1p", "history_sparse_lt3", "history_sparse_lt8",
        "history_sparse_lt20", "current_team_minutes_mean",
        "prior_team_minutes_mean", "prior_team_share_of_history",
        "has_prior_team_history", "hmm_expected_minutes", "hmm_predictive_p50",
        "closing_minutes_mean", "quarter_q4_minutes_mean",
        "quarter_q4_minutes_share_mean",
    )
    features = list(case.get("features") or [])
    for column in zero_columns:
        index = mf.FEATURE_INDEX.get(column)
        if index is not None and index < len(features):
            features[index] = 0.0
    for flag in ("history_zero", "history_sparse_lt3", "history_sparse_lt8",
                 "history_sparse_lt20"):
        index = mf.FEATURE_INDEX.get(flag)
        if index is not None and index < len(features):
            features[index] = 1.0
    case["features"] = features
    case["strata"] = {**dict(case.get("strata") or {}),
                      "historyBucket": "zero"}
    case["coverage"] = {**dict(case.get("coverage") or {}),
                        "historyGames": 0, "status": "fallback"}
    case["missingnessFlags"] = {**dict(case.get("missingnessFlags") or {}),
                                "zero_history": True}
    return case


def _manual_scenario_exposure(
        base_case, *, fold_label, label, scenario_kind, regulation, overtime,
        seed, profiles=None, fallback_flags=None, source_flags=None,
        candidate_version, artifact_manifest_sha256, provenance_extra=None,
        target_mode="verified_regulation_minutes", forecast_basis="verified_regulation"):
    identity = _fixture_identity_from_case(
        base_case, label=f"{fold_label}_{label}")
    reg = np.asarray(regulation, dtype=float)
    ot = np.asarray(overtime, dtype=float)
    game = reg + ot
    n = int(len(reg))
    if profiles is None:
        profiles = mm.MinutesDistributionCandidate._quarter_profiles(reg, ot, mm.EQUAL_QUARTER_SHAPE)
    profiles = [[float(x) for x in row] for row in np.asarray(profiles, dtype=float)]
    if fallback_flags is None:
        fallback_flags = [scenario_kind in ("whole_game_49_truncated_fallback",
                                            "no_earlier_donor_truncated_49")] * n
    if source_flags is None:
        source_flags = [f"deterministic_{scenario_kind}_scenario"] * n
    provenance = {
        "source": "pit_minutes_oof_deterministic_synthetic_scenario_fixture",
        "moduleVersion": OOF_MODULE_VERSION,
        "candidateId": mm.CANDIDATE_ID,
        "candidateVersion": str(candidate_version or OOF_CANDIDATE_VERSION),
        "targetMode": target_mode,
        "datasetFallback": bool(target_mode != "verified_regulation_minutes"),
        "fallbackUsed": any(bool(item) for item in fallback_flags),
        "fallbackReason": (scenario_kind if any(bool(item) for item in fallback_flags)
                           else None),
        "forecastBasis": forecast_basis,
        "fold": fold_label,
        "foldLabel": fold_label,
        "fixtureScenarioLabel": label,
        "fixtureScenarioKind": scenario_kind,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "playConditionedPositiveAppearance": True,
        "assumption": (
            "deterministic synthetic shared-exposure contract scenario; not a "
            "fitted-model claim and never real player/game evidence"),
        "originContext": {"origin": identity["origin"],
                          "targetDate": identity["targetDate"]},
        "bounds": {
            "minPositiveMinutes": mm.MIN_POSITIVE_MINUTES,
            "regulationMaxMinutes": mm.REGULATION_MAX_MINUTES,
            "wholeGameFallbackMaxMinutes": mm.MAX_WHOLE_GAME_FALLBACK_MINUTES,
            "periodMaxMinutes": mm.PERIOD_MAX_MINUTES,
        },
        "oofArtifactManifestSha256": artifact_manifest_sha256,
    }
    if provenance_extra:
        provenance.update(copy.deepcopy(provenance_extra))
    exposure = {
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "fixtureVersion": OOF_FIXTURE_VERSION,
        "caseId": identity["caseId"],
        "outcomeId": identity["outcomeId"],
        "playerId": identity["playerId"],
        "gameId": identity["gameId"],
        "origin": identity["origin"],
        "seed": int(seed),
        "drawCount": n,
        "gameMinutes": [float(x) for x in game],
        "regulationMinutes": [float(x) for x in reg],
        "overtimeMinutes": [float(x) for x in ot],
        "scenarioIds": [f"{identity['caseId']}::draw::{i:04d}" for i in range(n)],
        "fallbackFlags": [bool(x) for x in fallback_flags],
        "sourceFlags": [str(x) for x in source_flags],
        "periodProfiles": profiles,
        "rng": {
            "algorithm": "numpy.random.Generator(PCG64)",
            "seed": int(seed),
            "stream": OOF_EXPOSURE_RNG_STREAM,
            "deterministic": True,
        },
        "provenance": _json_safe(provenance),
    }
    mm.validate_minutes_exposure(exposure, expected_draw_count=n)
    return exposure


def _exposure_alignment_summary(exposure, label=None):
    n = int(exposure["drawCount"])
    game = np.asarray(exposure["gameMinutes"], dtype=float)
    reg = np.asarray(exposure["regulationMinutes"], dtype=float)
    ot = np.asarray(exposure["overtimeMinutes"], dtype=float)
    profiles = exposure.get("periodProfiles")
    lengths = {
        "gameMinutes": len(exposure["gameMinutes"]),
        "regulationMinutes": len(exposure["regulationMinutes"]),
        "overtimeMinutes": len(exposure["overtimeMinutes"]),
        "scenarioIds": len(exposure["scenarioIds"]),
        "fallbackFlags": len(exposure["fallbackFlags"]),
        "sourceFlags": len(exposure["sourceFlags"]),
        "periodProfiles": (len(profiles) if isinstance(profiles, list) else None),
    }
    aligned = all(value == n for value in (
        lengths["gameMinutes"], lengths["regulationMinutes"],
        lengths["overtimeMinutes"], lengths["scenarioIds"],
        lengths["fallbackFlags"], lengths["sourceFlags"]))
    if isinstance(profiles, list):
        aligned = aligned and len(profiles) == n
    validation = mm.validate_minutes_exposure(exposure, expected_draw_count=n)
    max_total_diff = float(np.max(np.abs(game - (reg + ot)))) if n else 0.0
    profile_reg_diff = None
    profile_ot_diff = None
    if isinstance(profiles, list) and n:
        arr = np.asarray(profiles, dtype=float)
        profile_reg_diff = float(np.max(np.abs(arr[:, :4].sum(axis=1) - reg)))
        profile_ot_diff = float(np.max(np.abs(arr[:, 4] - ot)))
    return {
        "label": label,
        "aligned": bool(aligned),
        "lengths": lengths,
        "uniqueScenarioIds": len(set(exposure["scenarioIds"])) == n,
        "maxTotalIdentityDiff": max_total_diff,
        "maxProfileRegulationDiff": profile_reg_diff,
        "maxProfileOvertimeDiff": profile_ot_diff,
        "physicalBoundsValid": bool(validation.get("physicalBoundsValid")),
        "maxGameMinutes": float(game.max()) if n else None,
        "maxOvertimeMinutes": float(ot.max()) if n else None,
        "minRegulationMinutes": float(reg.min()) if n else None,
        "hasPositiveMinutes": bool(np.all(reg > 0.0)),
        "hasPeriodProfiles": isinstance(profiles, list),
        "isSyntheticScenario": bool(
            (exposure.get("provenance") or {}).get("syntheticOnly", False)),
    }


def _add_candidate_scenario(scenarios, label, kind, description, case_obj,
                            candidate, *, draw_count, seed, known_caps=None,
                            extra_provenance=None):
    exposure = candidate.predict_exposure(
        case_obj, draw_count=int(draw_count), seed=int(seed),
        known_caps=known_caps, include_period_profiles=True)
    if isinstance(exposure, dict) and "exposure" in exposure and \
            "contractVersion" not in exposure:
        exposure = exposure["exposure"]
    exposure = copy.deepcopy(exposure)
    prov = dict(exposure.get("provenance") or {})
    prov.update({
        "fixtureScenarioLabel": label,
        "fixtureScenarioKind": kind,
        "syntheticOnly": bool(getattr(candidate, "synthetic_only", False)),
        "notRealEvidence": bool(getattr(candidate, "synthetic_only", False)),
        "foldLabel": getattr(candidate, "fold_label", None),
    })
    if extra_provenance:
        prov.update(copy.deepcopy(extra_provenance))
    exposure["provenance"] = _json_safe(prov)
    mm.validate_minutes_exposure(exposure, expected_draw_count=int(draw_count))
    identity = _fixture_identity_from_case(case_obj)
    scenarios.append({
        "label": label,
        "kind": kind,
        "description": description,
        "caseIdentity": {**identity, "seed": int(seed),
                         "drawCount": int(draw_count)},
        "exposure": exposure,
        "alignment": _exposure_alignment_summary(exposure, label=label),
    })
    return exposure


def _add_manual_scenario(scenarios, base_case, *, fold_label, label, kind,
                         description, regulation, overtime, seed, candidate_version,
                         artifact_manifest_sha256, profiles=None,
                         fallback_flags=None, source_flags=None,
                         provenance_extra=None, target_mode="verified_regulation_minutes",
                         forecast_basis="verified_regulation"):
    exposure = _manual_scenario_exposure(
        base_case, fold_label=fold_label, label=label, scenario_kind=kind,
        regulation=regulation, overtime=overtime, seed=seed,
        profiles=profiles, fallback_flags=fallback_flags,
        source_flags=source_flags,
        candidate_version=candidate_version,
        artifact_manifest_sha256=artifact_manifest_sha256,
        provenance_extra=provenance_extra, target_mode=target_mode,
        forecast_basis=forecast_basis)
    identity = _fixture_identity_from_case(
        base_case, label=f"{fold_label}_{label}")
    scenarios.append({
        "label": label,
        "kind": kind,
        "description": description,
        "caseIdentity": {**identity, "seed": int(seed),
                         "drawCount": int(exposure["drawCount"])},
        "exposure": exposure,
        "alignment": _exposure_alignment_summary(exposure, label=label),
    })
    return exposure


def build_fold_exposure_fixtures(candidate, *, cases, block_descriptor,
                                 artifact_manifest, draw_count=16,
                                 seed_base=OOF_FOLD_SEED_BASE, fold_index=None,
                                 include_synthetic=True):
    """Build deterministic shared seeded exposure fixtures for one fold.

    Covers normal fold validation cases, sparse-player/short-game cases,
    documented cap/tiny-cap, all-missing-feature fallback, and explicitly
    synthetic hard scenarios (multi-OT 55, exact 48, whole-game 49 truncation,
    very short appearance, partial shape fallback, multiple zero-weight shape
    and no-earlier-donor prior fallback).
    """
    n = int(draw_count)
    if n <= 0:
        raise ValueError("draw_count must be positive")
    block = block_descriptor["block"]
    entries = _block_validation_entries(block)
    cases_by_id = {str(case.get("caseId")): case for case in cases or ()}
    base_cases = []
    for entry in entries:
        case = cases_by_id.get(str(entry.get("caseId")))
        if case is not None and not mm.is_status_override_case(case):
            base_cases.append(case)
        if len(base_cases) >= 2:
            break
    if not base_cases:
        for case in cases or ():
            if not mm.is_status_override_case(case):
                base_cases.append(case)
                break
    if not base_cases:
        raise MinutesOOFError(
            f"{block_descriptor['blockId']}: no non-override case available "
            "for exposure fixture generation")
    base_case = base_cases[0]
    fold_label = block_descriptor["foldLabel"]
    if fold_index is None:
        fold_index = (int(block_descriptor["fold"])
                      if block_descriptor.get("fold") is not None
                      else 100)
    fold_seed = int(seed_base) + int(fold_index) * 1000
    candidate_version = getattr(candidate, "candidateVersion", None) or OOF_CANDIDATE_VERSION
    manifest_sha = ((artifact_manifest or {}).get("manifestSha256")
                    if isinstance(artifact_manifest, dict) else None)
    scenarios = []
    # 1-2: deterministic candidate predicted exposures on fold validation cases.
    for idx, case in enumerate(base_cases[:2]):
        label = f"fold_validation_case_{idx + 1}"
        _add_candidate_scenario(
            scenarios, label, "candidate_predicted_exposure",
            "deterministic exposure from the fitted fold candidate on a "
            "validation-window case using the fold's shared seed",
            case, candidate, draw_count=n, seed=fold_seed + idx + 1)
    # 3: sparse player / zero history.
    sparse_case = _scenario_case_copy(base_case, "sparse_player")
    _zero_history_features(sparse_case)
    _add_candidate_scenario(
        scenarios, "sparse_player", "sparse_player",
        "sparse-player/zero-history case copy with zeroed history/minute "
        "features and historyBucket=zero",
        sparse_case, candidate, draw_count=n, seed=fold_seed + 3)
    # 4: short-game proxy.
    short_case = _scenario_case_copy(base_case, "short_game_proxy")
    _set_feature(short_case, "trend_minutes_l3_minus_l8", -6.0)
    short_case["strata"] = {**dict(short_case.get("strata") or {}),
                            "shortGameProxy": "short_game_proxy"}
    _add_candidate_scenario(
        scenarios, "short_game_proxy", "short_game_proxy",
        "short-game/workload-drop proxy case copy with "
        "trend_minutes_l3_minus_l8=-6",
        short_case, candidate, draw_count=n, seed=fold_seed + 4)
    # 5-6: documented caps (18 and tiny 0.5).
    for offset, label, cap in ((5, "documented_cap_18", 18.0),
                               (6, "documented_tiny_cap_0_5", 0.5)):
        cap_case = _scenario_case_copy(base_case, label)
        key = f"{cap_case.get('gameId')}:{cap_case.get('playerId')}"
        exposure = _add_candidate_scenario(
            scenarios, label, "documented_cap",
            f"caller-supplied origin-valid documented minutes cap {cap:g} "
            "scenario with cap provenance",
            cap_case, candidate, draw_count=n, seed=fold_seed + offset,
            known_caps={key: cap})
        if max(exposure["gameMinutes"]) > cap + 1e-6:
            raise MinutesOOFError(
                f"{label}: exposure exceeded documented cap {cap}")
    # 7: all-missing-feature fallback.
    missing_case = _scenario_case_copy(base_case, "all_missing_features_fallback")
    missing_case["features"] = [None] * len(missing_case.get("features") or [])
    missing_case["missingness"] = [1] * len(missing_case.get("features") or [])
    _add_candidate_scenario(
        scenarios, "all_missing_features_fallback", "explicit_fallback",
        "all-missing-feature pooled-quantile fallback exposure",
        missing_case, candidate, draw_count=n, seed=fold_seed + 7)
    if include_synthetic:
        # 8: multi-OT 55 / 58 compatible exposures.
        reg = np.asarray([45.0, 48.0, 42.0, 46.0] + [40.0] * max(0, n - 4),
                         dtype=float)[:n]
        ot = np.asarray([10.0, 10.0, 6.0, 5.0] + [0.0] * max(0, n - 4),
                        dtype=float)[:n]
        profiles = mm.MinutesDistributionCandidate._quarter_profiles(reg, ot, mm.EQUAL_QUARTER_SHAPE)
        _add_manual_scenario(
            scenarios, base_case, fold_label=fold_label,
            label="multi_overtime_55", kind="multi_overtime",
            description=("deterministic multi-overtime compatibility scenario: "
                         "55=45+10 and 58=48+10 with observed OT support"),
            regulation=reg, overtime=ot, seed=fold_seed + 8,
            candidate_version=candidate_version,
            artifact_manifest_sha256=manifest_sha, profiles=profiles,
            source_flags=["deterministic_multi_overtime|observed_ot_support"] * n,
            provenance_extra={
                "otDonor": {"status": "stratum_pregame_earlier",
                            "observedSupport": True, "credibleSupport": True,
                            "poolSource": "stratum_earlier_positive_ot_minutes",
                            "supportPool": [5.0, 6.0, 10.0]},
                "periodShape": {"source": "equal_quarter_shape",
                                "fallbackApplied": False,
                                "zeroWeightPeriods": []},
            })
        # 9: exact 48-minute regulation.
        reg48 = np.asarray([48.0, 36.0, 24.0, 12.0] + [30.0] * max(0, n - 4),
                           dtype=float)[:n]
        ot0 = np.zeros(n, dtype=float)
        profiles48 = mm.MinutesDistributionCandidate._quarter_profiles(reg48, ot0, mm.EQUAL_QUARTER_SHAPE)
        _add_manual_scenario(
            scenarios, base_case, fold_label=fold_label,
            label="regulation_48_exact", kind="exact_48",
            description="deterministic exact 48 regulation-minute scenario",
            regulation=reg48, overtime=ot0, seed=fold_seed + 9,
            candidate_version=candidate_version,
            artifact_manifest_sha256=manifest_sha, profiles=profiles48,
            source_flags=["deterministic_48_minute_scenario"] * n,
            provenance_extra={"periodShape": {
                "source": "equal_quarter_shape", "fallbackApplied": False,
                "zeroWeightPeriods": []}})
        # 10: whole-game 49 with zero OT truncated to 48 regulation fallback.
        reg49 = np.full(n, 48.0, dtype=float)
        ot49 = np.zeros(n, dtype=float)
        profiles49 = mm.MinutesDistributionCandidate._quarter_profiles(reg49, ot49, mm.EQUAL_QUARTER_SHAPE)
        wg_extra = {
            "wholeGameFallback": {
                "applied": True,
                "rawDrawsAbove48": n,
                "truncatedDraws": n,
                "truncatedDrawIndices": list(range(n)),
                "truncatedFromMinutes": [49.0] * n,
                "regulationLimitedFallbackApplied": True,
                "fallbackGameMinutes": 48.0,
                "fallbackOvertimeMinutes": 0.0,
                "overtimeSupportAvailable": False,
                "observedSupport": False,
                "credibleSupport": False,
                "supportPoolSize": 0,
                "pooledSupportPoolSize": 0,
                "truncationRule": (
                    "whole_game_draw_above_48_without_compatible_observed_"
                    "or_credible_overtime_support_truncated_to_48_regulation_"
                    "limited_fallback"),
            },
            "periodShape": {"source": "equal_quarter_shape",
                            "fallbackApplied": False, "zeroWeightPeriods": []},
        }
        _add_manual_scenario(
            scenarios, base_case, fold_label=fold_label,
            label="whole_game_49_truncated_fallback",
            kind="whole_game_49_truncated_fallback",
            description=("whole-game 49-minute draws with zero compatible OT "
                         "truncated to 48 regulation + 0 overtime with fallback "
                         "flags and provenance"),
            regulation=reg49, overtime=ot49, seed=fold_seed + 10,
            candidate_version=candidate_version,
            artifact_manifest_sha256=manifest_sha, profiles=profiles49,
            fallback_flags=[True] * n,
            source_flags=[(
                "whole_game_minutes_fallback|"
                "whole_game_truncated_to_48_regulation_fallback")] * n,
            provenance_extra=wg_extra,
            target_mode="whole_game_minutes_fallback",
            forecast_basis="whole_game_limit")
        # 11: very short appearance near positive floor.
        reg_short = np.asarray([0.001, 0.001, 2.0, 4.0] + [8.0] * max(0, n - 4),
                               dtype=float)[:n]
        ot_short = np.zeros(n, dtype=float)
        profiles_short = mm.MinutesDistributionCandidate._quarter_profiles(
            reg_short, ot_short, mm.EQUAL_QUARTER_SHAPE)
        _add_manual_scenario(
            scenarios, base_case, fold_label=fold_label,
            label="very_short_appearance", kind="very_short_appearance",
            description="positive very short appearance at 0.001 minutes",
            regulation=reg_short, overtime=ot_short, seed=fold_seed + 11,
            candidate_version=candidate_version,
            artifact_manifest_sha256=manifest_sha, profiles=profiles_short,
            source_flags=["deterministic_very_short_appearance"] * n,
            provenance_extra={"periodShape": {
                "source": "equal_quarter_shape", "fallbackApplied": False,
                "zeroWeightPeriods": []}})
        # 12: partial/missing shape explicit equal-quarter fallback.
        reg_partial = np.asarray([24.0, 30.0, 36.0, 42.0] + [20.0] * max(0, n - 4),
                                 dtype=float)[:n]
        ot_partial = np.asarray([0.0, 5.0, 0.0, 0.0] + [0.0] * max(0, n - 4),
                                dtype=float)[:n]
        profiles_partial = mm.MinutesDistributionCandidate._quarter_profiles(
            reg_partial, ot_partial, mm.EQUAL_QUARTER_SHAPE)
        _add_manual_scenario(
            scenarios, base_case, fold_label=fold_label,
            label="partial_shape_fallback", kind="partial_shape_fallback",
            description="optional/missing quarter shape normalized to equal quarters with explicit provenance",
            regulation=reg_partial, overtime=ot_partial, seed=fold_seed + 12,
            candidate_version=candidate_version,
            artifact_manifest_sha256=manifest_sha,
            profiles=profiles_partial,
            source_flags=["equal_quarter_shape_fallback"] * n,
            provenance_extra={"periodShape": {
                "source": "equal_quarter_shape_default_no_verified_quarter_shapes",
                "assumption": "equal_quarter_shape_default_no_verified_quarter_shapes",
                "fallbackApplied": True,
                "fallbackReason": "shape_absent_or_no_verified_shape_rows",
                "zeroWeightPeriods": []}})
        # 13: valid multiple-zero-weight shape retained with capped water-fill.
        # Keep regulation <= capacity of the two positive-weight quarters so
        # zero-weight periods remain exactly zero in this contract fixture.
        reg_zero = np.asarray([24.0, 18.0, 12.0, 20.0] + [16.0] * max(0, n - 4),
                              dtype=float)[:n]
        ot_zero = np.asarray([0.0, 0.0, 0.0, 0.0] + [0.0] * max(0, n - 4),
                             dtype=float)[:n]
        zero_shape = (0.6, 0.0, 0.4, 0.0)
        quarters_zero = mm.rescale_regulation_quarters_batch(reg_zero, zero_shape)
        profiles_zero = np.column_stack([quarters_zero, ot_zero])
        _add_manual_scenario(
            scenarios, base_case, fold_label=fold_label,
            label="multiple_zero_weight_shape",
            kind="multiple_zero_weight_shape",
            description=("valid quarter shape with multiple zero weights "
                         "[0.6,0,0.4,0] retaining zeroWeightPeriods and "
                         "bounded quarter allocation"),
            regulation=reg_zero, overtime=ot_zero, seed=fold_seed + 13,
            candidate_version=candidate_version,
            artifact_manifest_sha256=manifest_sha, profiles=profiles_zero,
            source_flags=["zero_weight_shape_retained|capped_waterfill"] * n,
            provenance_extra={"periodShape": {
                "source": "stratum_verified_quarter_minutes_zero_weights_retained",
                "shape": list(zero_shape), "fallbackApplied": False,
                "zeroWeightPeriods": [1, 3]}})
        # 14: no earlier donor context: >48 whole-game draw truncates to 48.
        no_donor_extra = copy.deepcopy(wg_extra)
        no_donor_extra["otDonor"] = {
            "status": "no_verified_ot_donor",
            "reason": "no verified earlier-origin OT donor evidence",
            "observedSupport": False,
            "credibleSupport": False,
            "poolSource": "static_prior_fallback_pool",
            "supportPoolSource": "static_prior_fallback_pool",
            "originFallback": True,
        }
        _add_manual_scenario(
            scenarios, base_case, fold_label=fold_label,
            label="no_earlier_donor_truncated_49",
            kind="no_earlier_donor_truncated_49",
            description=("no earlier OT donor context: 49-minute whole-game "
                         "draws use labelled 48+0 regulation-limited fallback"),
            regulation=reg49, overtime=ot49, seed=fold_seed + 14,
            candidate_version=candidate_version,
            artifact_manifest_sha256=manifest_sha, profiles=profiles49,
            fallback_flags=[True] * n,
            source_flags=[
                "whole_game_minutes_fallback|"
                "whole_game_truncated_to_48_regulation_fallback|"
                "ot_donor_prior_fallback"] * n,
            provenance_extra=no_donor_extra,
            target_mode="whole_game_minutes_fallback",
            forecast_basis="whole_game_limit")
    package = {
        "fixtureVersion": OOF_FIXTURE_VERSION,
        "fixtureKind": "minutes-oof-fold-exposure-fixtures",
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "moduleVersion": OOF_MODULE_VERSION,
        "artifactKind": OOF_ARTIFACT_KIND,
        "artifactManifestSha256": manifest_sha,
        "candidateId": getattr(candidate, "candidateId", mm.CANDIDATE_ID),
        "candidateVersion": candidate_version,
        "trainingCutoff": getattr(candidate, "training_cutoff", None),
        "fold": block_descriptor.get("fold"),
        "foldLabel": fold_label,
        "blockId": block_descriptor["blockId"],
        "evidenceKind": getattr(candidate, "evidence_kind", OOF_EVIDENCE_REAL),
        "syntheticOnly": bool(getattr(candidate, "synthetic_only", False)),
        "notRealEvidence": bool(getattr(candidate, "synthetic_only", False)),
        "containsSyntheticHardScenarios": bool(include_synthetic),
        "foldSeed": int(fold_seed),
        "seedPolicy": (
            "deterministic shared seeds = foldSeedBase + foldIndex*1000 + "
            "scenarioOffset; case seed recorded per scenario; sequential "
            "PCG64 numpy Generator stream"),
        "seedBase": int(seed_base),
        "drawCount": n,
        "scenarioCount": len(scenarios),
        "exposureLabels": [item["label"] for item in scenarios],
        "requiredScenarioCoverage": [
            "fold_validation_case_1", "sparse_player", "short_game_proxy",
            "documented_cap_18", "documented_tiny_cap_0_5",
            "all_missing_features_fallback", "multi_overtime_55",
            "regulation_48_exact", "whole_game_49_truncated_fallback",
            "very_short_appearance", "partial_shape_fallback",
            "multiple_zero_weight_shape", "no_earlier_donor_truncated_49",
        ],
        "scenarios": scenarios,
        "exposures": [item["exposure"] for item in scenarios],
    }
    for exposure in package["exposures"]:
        mm.validate_minutes_exposure(exposure, expected_draw_count=n)
    package["allValid"] = True
    return package


def summarize_fold_exposure_fixtures(package):
    scenarios = package.get("scenarios") or []
    summaries = []
    for scenario in scenarios:
        exposure = scenario.get("exposure") or {}
        prov = exposure.get("provenance") or {}
        validation = mm.validate_minutes_exposure(exposure)
        alignment = scenario.get("alignment") or _exposure_alignment_summary(
            exposure, label=scenario.get("label"))
        summaries.append({
            "label": scenario.get("label"),
            "kind": scenario.get("kind"),
            "seed": exposure.get("seed"),
            "drawCount": exposure.get("drawCount"),
            "fallback": bool(validation.get("hasFallbackDraws")),
            "physicalBoundsValid": bool(validation.get("physicalBoundsValid")),
            "maxGameMinutes": validation.get("maxGameMinutes"),
            "maxOvertimeMinutes": validation.get("maxOvertimeMinutes"),
            "minRegulationMinutes": min(
                exposure.get("regulationMinutes") or [0.0]),
            "hasPeriodProfiles": bool(validation.get("hasPeriodProfiles")),
            "capAppliedToDraws": ((prov.get("documentedCap") or {})
                                  .get("capAppliedToDraws")),
            "syntheticScenario": bool(alignment.get("isSyntheticScenario")),
            "aligned": bool(alignment.get("aligned")),
            "uniqueScenarioIds": bool(alignment.get("uniqueScenarioIds")),
            "maxTotalIdentityDiff": alignment.get("maxTotalIdentityDiff"),
            "maxProfileRegulationDiff": alignment.get(
                "maxProfileRegulationDiff"),
            "maxProfileOvertimeDiff": alignment.get("maxProfileOvertimeDiff"),
        })
    return {
        "fixtureVersion": package.get("fixtureVersion"),
        "contractVersion": package.get("contractVersion"),
        "foldLabel": package.get("foldLabel"),
        "scenarioCount": len(scenarios),
        "scenarios": summaries,
        "allValid": bool(package.get("allValid", False)),
        "syntheticOnly": bool(package.get("syntheticOnly", False)),
        "notRealEvidence": bool(package.get("notRealEvidence", False)),
        "rawArraysRetainedInSummary": False,
    }


# ---------------------------------------------------------------------------
# Bundle export / verify / synthetic fixture bundle builder
def _compact_tuning(tuning):
    if not isinstance(tuning, dict):
        return None
    blocks = []
    for item in tuning.get("tuningBlocks") or []:
        blocks.append({
            "fold": item.get("fold"),
            "fitCutoff": item.get("fitCutoff"),
            "validationStart": item.get("validationStart"),
            "validationEnd": item.get("validationEnd"),
            "trainCases": item.get("trainCases"),
            "trainOutcomes": item.get("trainOutcomes"),
            "valCases": item.get("valCases"),
            "valOutcomes": item.get("valOutcomes"),
        })
    config_summary = []
    for item in tuning.get("configs") or []:
        config_summary.append({
            "maxLeafNodes": item.get("maxLeafNodes"),
            "minSamplesLeaf": item.get("minSamplesLeaf"),
            "meanPinballLossByFold": item.get("meanPinballLossByFold"),
            "meanPinballLossByRows": item.get("meanPinballLossByRows"),
            "meanPinballLossUnweighted": item.get("meanPinballLossUnweighted"),
        })
    return {
        "tuningVersion": tuning.get("tuningVersion"),
        "sourceProtocolVersion": tuning.get("sourceProtocolVersion"),
        "tuningStatus": tuning.get("tuningStatus"),
        "earlierOnly": bool(tuning.get("earlierOnly")),
        "sameBlockExcluded": bool(tuning.get("sameBlockExcluded")),
        "artifactCutoff": tuning.get("artifactCutoff"),
        "artifactValidationStart": tuning.get("artifactValidationStart"),
        "targetMode": tuning.get("targetMode"),
        "tuningQuantiles": tuning.get("tuningQuantiles"),
        "configGrid": tuning.get("configGrid"),
        "baseSettings": tuning.get("baseSettings"),
        "selected": tuning.get("selected"),
        "selectedConfig": tuning.get("selectedConfig"),
        "tuningBlocks": blocks,
        "excludedTuningBlocks": list(tuning.get("excludedTuningBlocks") or []),
        "artifactLabelsSnapshot": tuning.get("artifactLabelsSnapshot"),
        "configSummary": config_summary,
        "elapsedSeconds": tuning.get("elapsedSeconds"),
    }


def _sha256sums_lines(root):
    root = Path(root)
    lines = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name == OOF_SHA256SUMS_NAME and path.parent == root:
            continue
        relative = path.relative_to(root).as_posix()
        lines.append(f"{_sha256_file(path)}  {relative}")
    return lines


def write_sha256sums(root):
    root = Path(root)
    path = root / OOF_SHA256SUMS_NAME
    text = "\n".join(_sha256sums_lines(root)) + ("\n" if _sha256sums_lines(root) else "")
    path.write_text(text, encoding="utf-8")
    return path


def parse_sha256sums(path):
    recorded = {}
    for number, line in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        if "  " not in line:
            raise MinutesOOFVersionError(
                f"SHA256SUMS line {number} is not in 'sha256  path' form")
        digest, relative = line.split("  ", 1)
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise MinutesOOFVersionError(
                f"SHA256SUMS line {number} has invalid digest")
        recorded[relative.strip()] = digest
    return recorded


def _verify_sha256sums(root):
    root = Path(root)
    path = root / OOF_SHA256SUMS_NAME
    if not path.exists():
        raise MinutesOOFVersionError(
            f"portable bundle missing {OOF_SHA256SUMS_NAME}")
    recorded = parse_sha256sums(path)
    actual_files = {
        item.relative_to(root).as_posix()
        for item in root.rglob("*") if item.is_file()
        and not (item.name == OOF_SHA256SUMS_NAME and item.parent == root)
    }
    if set(recorded) != actual_files:
        missing = sorted(actual_files - set(recorded))
        extra = sorted(set(recorded) - actual_files)
        raise MinutesOOFVersionError(
            f"SHA256SUMS file list disagrees with bundle contents "
            f"(unlisted={missing[:5]}, missing={extra[:5]})")
    for relative, expected in sorted(recorded.items()):
        target = root / relative
        if _sha256_file(target) != expected:
            raise MinutesOOFVersionError(
                f"SHA256SUMS mismatch for {relative}")
    return {"verifiedFileCount": len(recorded), "sha256sumsSha256": _sha256_file(path)}


def _resolve_below(root, relative, *, label):
    root = Path(root).resolve()
    target = (root / str(relative)).resolve()
    try:
        target.relative_to(root)
    except ValueError as error:
        raise MinutesOOFVersionError(
            f"{label} path escapes bundle root: {relative!r}") from error
    return target


def fit_minutes_oof_bundle(
        cases, outcomes, manifest, *, artifact_root, folds=None,
        include_splits=(), include_refit_periods=False,
        revision_store=None, training_label_snapshots=None, targets=None,
        scoring_weights=None, scoring_version=None,
        evidence_kind=OOF_EVIDENCE_REAL, synthetic_only=False,
        export_fixtures=True, fixture_draw_count=OOF_DEFAULT_DRAW_COUNT,
        default_draw_count=OOF_DEFAULT_MODEL_DRAW_COUNT,
        execution_timestamp=None, coverage_threshold=mm.REGULATION_COVERAGE_THRESHOLD,
        minimum_rows=mm.MIN_REGULATION_ROWS,
        tuning_configs=mm.TUNING_CONFIGS,
        tuning_quantiles=mm.TUNING_QUANTILES,
        base_hgb_settings=None, quantiles=mm.DEFAULT_QUANTILES,
        feature_columns=None, seed_base=OOF_FOLD_SEED_BASE,
        require_authoritative=True, fail_fast=False,
        source_layout=None, source_metadata=None, overwrite=False):
    """Fit/export corrected fold-specific minutes artifacts and fixtures."""
    manifest = load_corrected_manifest(manifest)
    if evidence_kind == OOF_EVIDENCE_SYNTHETIC and not synthetic_only:
        synthetic_only = True
    _check_manifest_evidence_label(
        manifest, evidence_kind=evidence_kind, synthetic_only=synthetic_only)
    if synthetic_only and evidence_kind != OOF_EVIDENCE_SYNTHETIC:
        raise MinutesOOFError(
            "syntheticOnly requires evidenceKind=synthetic_fixture_not_real_oof")
    if evidence_kind not in (OOF_EVIDENCE_REAL, OOF_EVIDENCE_SYNTHETIC):
        raise MinutesOOFError(f"unsupported evidence kind: {evidence_kind!r}")
    if evidence_kind == OOF_EVIDENCE_REAL and synthetic_only:
        raise MinutesOOFError("real evidenceKind cannot be syntheticOnly")
    if not require_authoritative and evidence_kind == OOF_EVIDENCE_REAL:
        raise MinutesOOFError(
            "real_oof export requires authoritative corrected membership")
    root = Path(artifact_root)
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise MinutesOOFError(
            f"artifact root {root} is not empty; choose a fresh directory or "
            "pass overwrite=True explicitly")
    root.mkdir(parents=True, exist_ok=True)
    bundle_timestamp = (replay.canonical_timestamp(
        execution_timestamp, label="execution_timestamp")
        if execution_timestamp not in (None, "")
        else datetime.now(timezone.utc).isoformat())
    descriptors = resolve_artifact_blocks(
        manifest, folds=folds, include_splits=include_splits,
        include_refit_periods=include_refit_periods)
    if not descriptors:
        raise MinutesOOFError("no corrected artifact blocks selected")
    scoring = _scoring_config(scoring_version or "primary") \
        if isinstance(scoring_version, str) and scoring_version in (
            "primary", "alternate", "minute", "minute_weighted") else None
    if scoring is not None:
        scoring_weights = scoring["weights"]
        scoring_version = scoring["scoringVersion"]
    else:
        scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        scoring_version = scoring_version or mr.PRIMARY_SCORING_VERSION
    split_index_map = {"split_development": 7, "split_confirmation": 8,
                       "split_untouched_holdout": 9}
    entries = {}
    tuning_cache = {}
    total_training_outcomes = 0
    total_training_cases = 0
    total_validation_cases = 0
    total_validation_outcomes = 0
    total_validation_accepted = 0
    fitted_count = 0
    blocked_count = 0
    aggregated_blockers = []
    standard_synthetic_blockers = (
        list(OOF_SYNTHETIC_BLOCKERS) if synthetic_only else [])
    for index, descriptor in enumerate(descriptors):
        block_id = descriptor["blockId"]
        artifact_dir = root / "artifacts" / block_id
        fixture_rel = f"fixtures/{block_id}_exposures.json"
        fixture_path = root / fixture_rel
        fold_index = (int(descriptor["fold"])
                      if descriptor.get("fold") is not None
                      else split_index_map.get(block_id, 100 + index))
        entry = {
            "blockId": block_id,
            "fold": descriptor.get("fold"),
            "foldLabel": descriptor["foldLabel"],
            "kind": descriptor.get("kind"),
            "splitName": descriptor.get("splitName"),
            "validationStart": descriptor["validationStart"],
            "validationEnd": descriptor["validationEnd"],
            "trainEnd": descriptor.get("trainEnd"),
            "fitCutoffHint": descriptor.get("fitCutoffHint"),
            "evidenceKind": evidence_kind,
            "syntheticOnly": bool(synthetic_only),
            "notRealEvidence": bool(synthetic_only),
        }
        try:
            result = fit_minutes_fold_artifact(
                descriptor, manifest=manifest, cases=cases, outcomes=outcomes,
                artifact_dir=artifact_dir, revision_store=revision_store,
                training_label_snapshots=training_label_snapshots,
                targets=targets, scoring_weights=scoring_weights,
                scoring_version=scoring_version,
                feature_columns=feature_columns, quantiles=quantiles,
                coverage_threshold=coverage_threshold,
                minimum_rows=minimum_rows, tuning_configs=tuning_configs,
                tuning_quantiles=tuning_quantiles,
                base_hgb_settings=base_hgb_settings,
                execution_timestamp=bundle_timestamp,
                evidence_kind=evidence_kind, synthetic_only=synthetic_only,
                default_draw_count=default_draw_count,
                require_authoritative=require_authoritative,
                source_metadata={
                    **dict(source_metadata or {}),
                    "splitManifestSha256": replay.canonical_sha256(manifest),
                },
                tuning_cache=tuning_cache)
        except Exception as error:
            if fail_fast:
                raise
            blocked_count += 1
            reason = f"{type(error).__name__}: {error}"
            entry.update({
                "status": "blocked",
                "reason": reason,
                "blockers": [reason],
                "artifactDir": None,
                "fixturePath": None,
            })
            entries[block_id] = entry
            aggregated_blockers.append(f"{block_id}: {reason}")
            continue
        record = result["record"]
        fitted_count += 1
        total_training_outcomes += int(record["trainingMembership"][
            "usedOutcomeCount"])
        total_training_cases += int(record["trainingMembership"][
            "trainingCaseCount"])
        total_validation_cases += int(record["validationCoverage"][
            "validationCaseCount"])
        total_validation_outcomes += int(record["validationCoverage"][
            "validationOutcomeCount"])
        total_validation_accepted += int(record["validationCoverage"][
            "evidenceAcceptedCases"])
        artifact_rel = f"artifacts/{block_id}"
        entry.update({
            "status": "fitted",
            "artifactDir": artifact_rel,
            "artifactManifestSha256": record["artifactManifestSha256"],
            "artifactFiles": record["artifactFiles"],
            "candidateId": record["candidateId"],
            "candidateVersion": record["candidateVersion"],
            "trainingCutoff": record["trainingCutoff"],
            "fitCutoffs": record["fitCutoffs"],
            "targetMode": record["targetMode"],
            "datasetFallback": record["datasetFallback"],
            "fallbackReason": record["fallbackReason"],
            "quantiles": record["quantiles"],
            "hgbSettings": record["hgbSettings"],
            "seed": record["seed"],
            "defaultDrawCount": record["defaultDrawCount"],
            "shapeProvenance": record["shapeProvenance"],
            "trainingSummary": record["trainingSummary"],
            "trainingMembership": {
                key: value for key, value in record["trainingMembership"].items()
                if key not in ("evidenceExcludedOutcomes",)
            },
            "trainingEvidenceExcludedOutcomes": record["trainingMembership"][
                "evidenceExcludedOutcomes"],
            "tuningStatus": record["tuningStatus"],
            "tuningSelected": record["tuningSelected"],
            "tuningCompact": _compact_tuning(record["tuning"]),
            "validationCoverage": record["validationCoverage"],
            "blockers": list(record.get("blockers") or []),
        })
        for item in (record.get("blockers") or []):
            if item not in standard_synthetic_blockers:
                aggregated_blockers.append(f"{block_id}: {item}")
        if export_fixtures:
            try:
                package = build_fold_exposure_fixtures(
                    result["candidate"], cases=cases,
                    block_descriptor=descriptor,
                    artifact_manifest=result["manifest"],
                    draw_count=fixture_draw_count, seed_base=seed_base,
                    fold_index=fold_index)
                _write_json(fixture_path, package)
                fixture_summary = summarize_fold_exposure_fixtures(package)
                entry.update({
                    "fixturePath": fixture_rel,
                    "fixtureSha256": _sha256_file(fixture_path),
                    "fixtureBytes": int(fixture_path.stat().st_size),
                    "fixtureScenarioCount": package["scenarioCount"],
                    "fixtureDrawCount": package["drawCount"],
                    "fixtureExposureLabels": package["exposureLabels"],
                    "fixtureSummary": {
                        "scenarioCount": fixture_summary["scenarioCount"],
                        "allValid": fixture_summary["allValid"],
                        "syntheticOnly": fixture_summary["syntheticOnly"],
                        "notRealEvidence": fixture_summary["notRealEvidence"],
                        "scenarios": fixture_summary["scenarios"],
                    },
                })
            except Exception as error:
                if fail_fast:
                    raise
                entry.update({
                    "fixturePath": None,
                    "fixtureError": f"{type(error).__name__}: {error}",
                })
                entry.setdefault("blockers", []).append(
                    f"fixture_export_failed:{type(error).__name__}:{error}")
                aggregated_blockers.append(
                    f"{block_id}: fixture_export_failed:{error}")
        else:
            entry["fixturePath"] = None
        entries[block_id] = entry
    # Optional source layout records relative files inside the bundle.
    source_layout_payload = None
    if isinstance(source_layout, dict):
        source_layout_payload = {}
        for key, value in source_layout.items():
            if isinstance(value, dict):
                item = copy.deepcopy(value)
                relative = item.get("path")
                if relative:
                    target = _resolve_below(root, relative, label=f"sourceLayout.{key}")
                    if target.is_file():
                        item["sha256"] = _sha256_file(target)
                        item["bytes"] = int(target.stat().st_size)
                    elif target.is_dir():
                        item["files"] = {
                            path.relative_to(root).as_posix(): _file_record(path)
                            for path in sorted(target.rglob("*")) if path.is_file()
                        }
                source_layout_payload[key] = item
            else:
                target = _resolve_below(root, value, label=f"sourceLayout.{key}")
                record = {"path": str(value)}
                if target.is_file():
                    record["sha256"] = _sha256_file(target)
                    record["bytes"] = int(target.stat().st_size)
                elif target.is_dir():
                    record["files"] = {
                        path.relative_to(root).as_posix(): _file_record(path)
                        for path in sorted(target.rglob("*")) if path.is_file()
                    }
                source_layout_payload[key] = record
    if evidence_kind == OOF_EVIDENCE_REAL and not descriptors:
        standard_synthetic_blockers = ["no_artifact_blocks_selected"]
    blockers = []
    for item in standard_synthetic_blockers + aggregated_blockers:
        if item not in blockers:
            blockers.append(item)
    bundle_manifest = {
        "manifestVersion": OOF_BUNDLE_VERSION,
        "oofModuleVersion": OOF_MODULE_VERSION,
        "minutesOOFArtifactVersion": OOF_ARTIFACT_VERSION,
        "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": replay.canonical_sha256(list(mf.FEATURE_COLUMNS)),
        "datasetVersion": manifest.get("datasetVersion"),
        "splitManifestVersion": manifest.get("splitManifestVersion"),
        "splitManifestSha256": replay.canonical_sha256(manifest),
        "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "exposureFixtureVersion": OOF_FIXTURE_VERSION,
        "scoringVersion": scoring_version,
        "scoringWeights": scoring_weights,
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(synthetic_only),
        "executionTimestamp": bundle_timestamp,
        "selectedFolds": [item.get("fold") for item in descriptors
                          if item.get("kind") == "rolling_fold"],
        "selectedSplits": [item.get("splitName") for item in descriptors
                           if item.get("kind") == "split"],
        "includeRefitPeriods": bool(include_refit_periods),
        "blockOrder": [item["blockId"] for item in descriptors],
        "foldCount": len(descriptors),
        "fittedCount": fitted_count,
        "blockedCount": blocked_count,
        "folds": entries,
        "sourceLayout": source_layout_payload,
        "sourceMetadata": copy.deepcopy(source_metadata or {}),
        "datasetSummary": {
            "caseCount": len(list(cases or ())),
            "outcomeCount": len(outcomes or {}),
            "manifestSplitManifestVersion": manifest.get("splitManifestVersion"),
            "manifestFeatureVersion": manifest.get("featureVersion"),
        },
        "coverage": {
            "fittedFoldCount": fitted_count,
            "blockedFoldCount": blocked_count,
            "trainingOutcomesTotal": total_training_outcomes,
            "trainingCasesTotal": total_training_cases,
            "validationCasesTotal": total_validation_cases,
            "validationOutcomesTotal": total_validation_outcomes,
            "validationEvidenceAcceptedTotal": total_validation_accepted,
            "syntheticOnly": bool(synthetic_only),
            "notRealEvidence": bool(synthetic_only),
            "evidenceKind": evidence_kind,
            "realAuthoritativeOOFProduced": bool(
                not synthetic_only and evidence_kind == OOF_EVIDENCE_REAL
                and fitted_count > 0),
        },
        "blockers": blockers,
        "fixturePolicy": {
            "fixtureVersion": OOF_FIXTURE_VERSION,
            "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "deterministicSeeds": True,
            "requiredScenarioCoverage": [
                "fold_validation_case_1", "sparse_player", "short_game_proxy",
                "documented_cap_18", "documented_tiny_cap_0_5",
                "all_missing_features_fallback", "multi_overtime_55",
                "regulation_48_exact", "whole_game_49_truncated_fallback",
                "very_short_appearance", "partial_shape_fallback",
                "multiple_zero_weight_shape", "no_earlier_donor_truncated_49",
            ],
            "perDrawAlignment": ("gameMinutes/regulationMinutes/overtimeMinutes/"
                                 "scenarioIds/fallbackFlags/sourceFlags/"
                                 "periodProfiles lengths equal drawCount"),
        },
    }
    manifest_path = _write_json(root / OOF_BUNDLE_MANIFEST_NAME, bundle_manifest)
    write_sha256sums(root)
    summary = {
        "status": ("synthetic_fixture_bundle"
                   if synthetic_only else "corrected_oof_bundle"),
        "artifactRoot": str(root),
        "manifestPath": str(manifest_path),
        "manifestSha256": _canonical_sha256(bundle_manifest),
        "manifestFileSha256": _sha256_file(manifest_path),
        "sha256sumsPath": str(root / OOF_SHA256SUMS_NAME),
        "sha256sumsSha256": _sha256_file(root / OOF_SHA256SUMS_NAME),
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(synthetic_only),
        "foldCount": len(descriptors),
        "fittedCount": fitted_count,
        "blockedCount": blocked_count,
        "folds": {
            block_id: {
                "status": entry.get("status"),
                "fold": entry.get("fold"),
                "artifactDir": entry.get("artifactDir"),
                "artifactManifestSha256": entry.get("artifactManifestSha256"),
                "fixturePath": entry.get("fixturePath"),
                "fixtureSha256": entry.get("fixtureSha256"),
                "trainingOutcomeCount": (entry.get("trainingMembership") or {}
                                         ).get("usedOutcomeCount"),
                "trainingCaseCount": (entry.get("trainingMembership") or {}
                                      ).get("trainingCaseCount"),
                "validationCaseCount": (entry.get("validationCoverage") or {}
                                        ).get("validationCaseCount"),
                "validationEvidenceAcceptedCases": (
                    (entry.get("validationCoverage") or {}).get(
                        "evidenceAcceptedCases")),
                "tuningStatus": entry.get("tuningStatus"),
                "targetMode": entry.get("targetMode"),
                "reason": entry.get("reason"),
            } for block_id, entry in entries.items()
        },
        "blockers": blockers,
    }
    return {
        "summary": summary,
        "manifest": bundle_manifest,
        "manifestPath": manifest_path,
        "root": root,
    }


def verify_minutes_oof_bundle(root_or_manifest, *, require_real=False,
                              expected_draw_count=None):
    """Verify a corrected minutes OOF bundle, artifacts and exposure fixtures."""
    path = Path(root_or_manifest)
    if path.is_dir():
        root = path
        manifest_path = root / OOF_BUNDLE_MANIFEST_NAME
    else:
        manifest_path = path
        root = path.parent
    if not manifest_path.exists():
        raise MinutesOOFVersionError(
            f"bundle manifest not found: {manifest_path}")
    manifest = _read_json(manifest_path)
    if manifest.get("manifestVersion") != OOF_BUNDLE_VERSION:
        raise MinutesOOFVersionError(
            f"unsupported bundle manifest version "
            f"{manifest.get('manifestVersion')!r}")
    if manifest.get("minutesOOFArtifactVersion") != OOF_ARTIFACT_VERSION or \
            manifest.get("oofModuleVersion") != OOF_MODULE_VERSION:
        raise MinutesOOFVersionError("bundle OOF module/artifact version mismatch")
    evidence_kind = manifest.get("evidenceKind")
    synthetic_only = bool(manifest.get("syntheticOnly"))
    if evidence_kind not in (OOF_EVIDENCE_REAL, OOF_EVIDENCE_SYNTHETIC):
        raise MinutesOOFVersionError(
            f"unsupported bundle evidenceKind: {evidence_kind!r}")
    if synthetic_only != (evidence_kind == OOF_EVIDENCE_SYNTHETIC):
        raise MinutesOOFVersionError(
            "bundle evidenceKind disagrees with syntheticOnly flag")
    if bool(manifest.get("notRealEvidence")) != synthetic_only:
        raise MinutesOOFVersionError(
            "bundle notRealEvidence disagrees with syntheticOnly flag")
    if require_real and synthetic_only:
        raise MinutesOOFVersionError(
            "synthetic fixture bundle rejected by require_real verification")
    if manifest.get("featureVersion") != mf.FEATURE_VERSION:
        raise MinutesOOFVersionError(
            f"bundle featureVersion {manifest.get('featureVersion')!r} does "
            f"not match current {mf.FEATURE_VERSION!r}")
    if manifest.get("exposureContractVersion") != mr.EXPOSURE_CONTRACT_VERSION:
        raise MinutesOOFVersionError("bundle exposure contract version mismatch")
    if manifest.get("exposureFixtureVersion") != OOF_FIXTURE_VERSION:
        raise MinutesOOFVersionError("bundle exposure fixture version mismatch")
    sums_report = _verify_sha256sums(root)
    folds = manifest.get("folds")
    if not isinstance(folds, dict) or not folds:
        raise MinutesOOFVersionError("bundle manifest has no folds")
    artifact_count = 0
    fixture_count = 0
    exposures_validated = 0
    fitted = 0
    blocked = 0
    fold_summaries = {}
    required_labels = set(
        (manifest.get("fixturePolicy") or {}).get("requiredScenarioCoverage")
        or [])
    for block_id, entry in sorted(folds.items()):
        if entry.get("status") == "blocked":
            blocked += 1
            if not entry.get("reason"):
                raise MinutesOOFVersionError(
                    f"{block_id}: blocked entry missing reason")
            fold_summaries[block_id] = {
                "status": "blocked", "reason": entry.get("reason")}
            continue
        if entry.get("status") != "fitted":
            raise MinutesOOFVersionError(
                f"{block_id}: unsupported fold status {entry.get('status')!r}")
        fitted += 1
        artifact_rel = entry.get("artifactDir")
        if not artifact_rel:
            raise MinutesOOFVersionError(
                f"{block_id}: fitted entry missing artifactDir")
        artifact_dir = _resolve_below(
            root, artifact_rel, label=f"{block_id}.artifactDir")
        head = load_minutes_fold_artifact(
            artifact_dir, allow_synthetic_fixture=not require_real)
        if head.artifact_manifest.get("manifestSha256") != entry.get(
                "artifactManifestSha256"):
            raise MinutesOOFVersionError(
                f"{block_id}: artifact manifest hash disagrees with bundle")
        if head.candidateVersion != entry.get("candidateVersion"):
            raise MinutesOOFVersionError(
                f"{block_id}: artifact candidate version disagrees with bundle")
        if str(head.fold) != str(entry.get("fold")):
            raise MinutesOOFVersionError(
                f"{block_id}: artifact fold disagrees with bundle")
        if bool(head.synthetic_only) != synthetic_only:
            raise MinutesOOFVersionError(
                f"{block_id}: artifact syntheticOnly disagrees with bundle")
        if head.training_cutoff != entry.get("trainingCutoff"):
            raise MinutesOOFVersionError(
                f"{block_id}: artifact fit cutoff disagrees with bundle")
        artifact_count += 1
        fixture_info = {"artifactManifestSha256": entry.get(
            "artifactManifestSha256")}
        fixture_rel = entry.get("fixturePath")
        if fixture_rel:
            fixture_path = _resolve_below(
                root, fixture_rel, label=f"{block_id}.fixturePath")
            if not fixture_path.exists():
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture file not found: {fixture_rel}")
            if _sha256_file(fixture_path) != entry.get("fixtureSha256"):
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture SHA-256 disagrees with bundle")
            package = _read_json(fixture_path)
            if package.get("fixtureVersion") != OOF_FIXTURE_VERSION:
                raise MinutesOOFVersionError(
                    f"{block_id}: unsupported fixture version")
            if package.get("contractVersion") != mr.EXPOSURE_CONTRACT_VERSION:
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture exposure contract mismatch")
            if str(package.get("blockId")) != str(block_id):
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture blockId mismatch")
            if str(package.get("foldLabel")) != str(entry.get("foldLabel")):
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture foldLabel mismatch")
            if package.get("artifactManifestSha256") != entry.get(
                    "artifactManifestSha256"):
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture artifact manifest hash mismatch")
            if bool(package.get("syntheticOnly")) != synthetic_only:
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture syntheticOnly disagrees with bundle")
            if package.get("evidenceKind") != evidence_kind:
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture evidenceKind disagrees with bundle")
            scenarios = package.get("scenarios") or []
            exposures = package.get("exposures") or []
            if len(scenarios) != len(exposures) or \
                    len(scenarios) != int(package.get("scenarioCount", -1)):
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture scenario/exposure counts disagree")
            labels = {item.get("label") for item in scenarios}
            if package.get("containsSyntheticHardScenarios", True) and \
                    not required_labels.issubset(labels):
                missing = sorted(required_labels - labels)
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture missing required scenarios {missing}")
            n = int(package.get("drawCount"))
            if expected_draw_count is not None and n != int(expected_draw_count):
                raise MinutesOOFVersionError(
                    f"{block_id}: fixture drawCount {n} disagrees with expected "
                    f"{expected_draw_count}")
            for scenario, exposure in zip(scenarios, exposures):
                if scenario.get("label") != (exposure.get("provenance") or {}).get(
                        "fixtureScenarioLabel") and \
                        synthetic_only:
                    raise MinutesOOFVersionError(
                        f"{block_id}: scenario label provenance mismatch for "
                        f"{scenario.get('label')}")
                mm.validate_minutes_exposure(
                    exposure, expected_draw_count=n)
                identity = scenario.get("caseIdentity") or {}
                if int(identity.get("seed", -1)) != int(exposure.get("seed", -2)):
                    raise MinutesOOFVersionError(
                        f"{block_id}: scenario seed disagrees with exposure")
                alignment = scenario.get("alignment") or {}
                if not alignment.get("aligned") or \
                        not alignment.get("uniqueScenarioIds"):
                    raise MinutesOOFVersionError(
                        f"{block_id}: scenario {scenario.get('label')} fails "
                        "per-draw alignment")
                if not bool(alignment.get("physicalBoundsValid")):
                    raise MinutesOOFVersionError(
                        f"{block_id}: scenario {scenario.get('label')} fails "
                        "physical bounds")
                exposures_validated += 1
            fixture_count += 1
            fixture_info = {
                "artifactManifestSha256": entry.get("artifactManifestSha256"),
                "fixtureSha256": entry.get("fixtureSha256"),
                "scenarioCount": len(scenarios),
                "drawCount": n,
                "exposuresValidated": len(scenarios),
            }
        fold_summaries[block_id] = {
            "status": "fitted",
            "artifactManifestSha256": entry.get("artifactManifestSha256"),
            "fixture": fixture_info,
        }
    return {
        "valid": True,
        "bundleManifestVersion": manifest.get("manifestVersion"),
        "bundleManifestSha256": _canonical_sha256(manifest),
        "bundleManifestFileSha256": _sha256_file(manifest_path),
        "sha256sums": sums_report,
        "requireReal": bool(require_real),
        "evidenceKind": evidence_kind,
        "syntheticOnly": synthetic_only,
        "notRealEvidence": bool(manifest.get("notRealEvidence")),
        "foldCount": len(folds),
        "fittedCount": fitted,
        "blockedCount": blocked,
        "artifactCount": artifact_count,
        "fixtureCount": fixture_count,
        "exposuresValidated": exposures_validated,
        "folds": fold_summaries,
    }


def export_fixtures_for_bundle(root_or_manifest, *, cases,
                               corrected_manifest,
                               folds=None, include_splits=(),
                               draw_count=OOF_DEFAULT_DRAW_COUNT,
                               seed_base=OOF_FOLD_SEED_BASE,
                               allow_synthetic_fixture=False):
    """Re-export deterministic exposure fixtures for an existing bundle."""
    path = Path(root_or_manifest)
    root = path if path.is_dir() else path.parent
    manifest_path = root / OOF_BUNDLE_MANIFEST_NAME
    manifest = _read_json(manifest_path)
    if manifest.get("evidenceKind") == OOF_EVIDENCE_SYNTHETIC and \
            not allow_synthetic_fixture:
        raise MinutesOOFVersionError(
            "synthetic fixture bundle re-export requires "
            "allow_synthetic_fixture=True")
    corrected_manifest = load_corrected_manifest(corrected_manifest)
    descriptors = {item["blockId"]: item for item in resolve_artifact_blocks(
        corrected_manifest, folds=folds, include_splits=include_splits)}
    split_index_map = {"split_development": 7, "split_confirmation": 8,
                       "split_untouched_holdout": 9}
    updated = []
    for index, (block_id, entry) in enumerate(
            sorted((manifest.get("folds") or {}).items())):
        if entry.get("status") != "fitted":
            continue
        descriptor = descriptors.get(block_id)
        if descriptor is None:
            continue
        artifact_dir = _resolve_below(
            root, entry["artifactDir"], label=f"{block_id}.artifactDir")
        head = load_minutes_fold_artifact(
            artifact_dir, allow_synthetic_fixture=allow_synthetic_fixture)
        fold_index = (int(descriptor["fold"])
                      if descriptor.get("fold") is not None
                      else split_index_map.get(block_id, 100 + index))
        package = build_fold_exposure_fixtures(
            head, cases=cases, block_descriptor=descriptor,
            artifact_manifest=head.artifact_manifest,
            draw_count=int(draw_count), seed_base=seed_base,
            fold_index=fold_index)
        fixture_rel = entry.get("fixturePath") or f"fixtures/{block_id}_exposures.json"
        fixture_path = root / fixture_rel
        _write_json(fixture_path, package)
        summary = summarize_fold_exposure_fixtures(package)
        entry.update({
            "fixturePath": fixture_rel,
            "fixtureSha256": _sha256_file(fixture_path),
            "fixtureBytes": int(fixture_path.stat().st_size),
            "fixtureScenarioCount": package["scenarioCount"],
            "fixtureDrawCount": package["drawCount"],
            "fixtureExposureLabels": package["exposureLabels"],
            "fixtureSummary": {
                "scenarioCount": summary["scenarioCount"],
                "allValid": summary["allValid"],
                "syntheticOnly": summary["syntheticOnly"],
                "notRealEvidence": summary["notRealEvidence"],
                "scenarios": summary["scenarios"],
            },
        })
        updated.append({
            "blockId": block_id,
            "fixturePath": fixture_rel,
            "fixtureSha256": entry["fixtureSha256"],
            "scenarioCount": package["scenarioCount"],
        })
    if not updated:
        raise MinutesOOFError("no fitted bundle folds matched export selection")
    # Recompute bundle manifest hash after modifying fold entries.
    manifest.pop("manifestSha256", None)
    _write_json(manifest_path, manifest)
    write_sha256sums(root)
    return {
        "status": "fixtures_exported",
        "bundleRoot": str(root),
        "manifestPath": str(manifest_path),
        "manifestFileSha256": _sha256_file(manifest_path),
        "sha256sumsSha256": _sha256_file(root / OOF_SHA256SUMS_NAME),
        "updated": updated,
    }


def write_synthetic_minutes_oof_fixture_bundle(
        output_root, *, draw_count=OOF_DEFAULT_DRAW_COUNT,
        execution_timestamp=OOF_FIXTURE_TIMESTAMP,
        tuning_configs=mm.TUNING_CONFIGS,
        tuning_quantiles=mm.TUNING_QUANTILES,
        base_hgb_settings=None, minimum_rows=1,
        coverage_threshold=0.80, include_splits=("development",),
        folds=None, include_refit_periods=False, overwrite=False):
    """Build the clearly labeled synthetic-only fixture artifact bundle."""
    root = Path(output_root)
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise MinutesOOFError(
            f"fixture bundle output root {root} is not empty; choose a fresh "
            "directory or pass overwrite=True explicitly")
    root.mkdir(parents=True, exist_ok=True)
    fixture = build_synthetic_minutes_corrected_fixture()
    manifest = fixture["manifest"]
    dataset_dir = root / "dataset"
    mf.write_feature_dataset(
        dataset_dir, fixture["cases"], fixture["outcomes"], manifest=manifest)
    corrected_manifest_path = _write_json(
        root / "corrected_manifest.json", manifest)
    targets = {
        oid: copy.deepcopy(outcome["minutesTarget"])
        for oid, outcome in fixture["outcomes"].items()
        if isinstance(outcome.get("minutesTarget"), dict)
    }
    built = fit_minutes_oof_bundle(
        fixture["cases"], fixture["outcomes"], manifest,
        artifact_root=root, folds=folds, include_splits=include_splits,
        include_refit_periods=include_refit_periods,
        revision_store=fixture["store"], targets=targets,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        scoring_version=mr.PRIMARY_SCORING_VERSION,
        evidence_kind=OOF_EVIDENCE_SYNTHETIC, synthetic_only=True,
        export_fixtures=True, fixture_draw_count=draw_count,
        default_draw_count=OOF_DEFAULT_MODEL_DRAW_COUNT,
        execution_timestamp=execution_timestamp,
        coverage_threshold=coverage_threshold, minimum_rows=minimum_rows,
        tuning_configs=tuning_configs, tuning_quantiles=tuning_quantiles,
        base_hgb_settings=base_hgb_settings,
        require_authoritative=True, fail_fast=False,
        source_layout={
            "dataset": {"path": "dataset"},
            "correctedManifest": {"path": "corrected_manifest.json"},
        },
        source_metadata={
            "syntheticFixtureOnly": True,
            "notRealEvidence": True,
            "evidenceKind": OOF_EVIDENCE_SYNTHETIC,
            "note": ("deterministic synthetic fixture bundle for contract and "
                     "integration tests; never real player/game evidence and "
                     "never real OOF"),
        },
        overwrite=True)
    readme = root / "README.md"
    readme.write_text(
        "# A09a corrected minutes OOF synthetic fixture bundle\n\n"
        "**SYNTHETIC FIXTURE ONLY — NOT REAL OOF / NOT REAL EVIDENCE.**\n\n"
        "This bundle is generated from deterministic synthetic records to\n"
        "exercise the corrected fold-specific minutes/OT artifact contract and\n"
        "the shared seeded exposure fixtures. All artifacts and fixtures carry\n"
        "`syntheticOnly=true`, `notRealEvidence=true` and\n"
        "`evidenceKind=synthetic_fixture_not_real_oof`; the production loader\n"
        "rejects them unless `allow_synthetic_fixture=True` is explicitly set.\n\n"
        "It does not contain authoritative historical origin/schedule evidence\n"
        "and does not constitute real fold OOF, calibration, evaluation or\n"
        "release-gate evidence. Rebuild from an authorized frozen corrected\n"
        "dataset once available using the commands in the A09a report.\n",
        encoding="utf-8")
    write_sha256sums(root)
    summary = dict(built["summary"])
    summary["sha256sumsSha256"] = _sha256_file(root / OOF_SHA256SUMS_NAME)
    summary["manifestFileSha256"] = _sha256_file(
        root / OOF_BUNDLE_MANIFEST_NAME)
    summary["readmePath"] = str(readme)
    summary["readmeSha256"] = _sha256_file(readme)
    summary["datasetPath"] = str(dataset_dir)
    summary["correctedManifestPath"] = str(corrected_manifest_path)
    summary["correctedManifestFileSha256"] = _sha256_file(corrected_manifest_path)
    return summary


# ---------------------------------------------------------------------------
# Normal CLI entry point for additive minutes-oof-* commands
def _parse_tuning_configs(value):
    if value in (None, ""):
        return mm.TUNING_CONFIGS
    configs = []
    for item in str(value).split(","):
        text = item.strip()
        if not text:
            continue
        if ":" not in text:
            raise ValueError(
                "tuning configs must be 'maxLeafNodes:minSamplesLeaf' pairs")
        leaves, min_leaf = text.split(":", 1)
        configs.append((int(leaves), int(min_leaf)))
    return tuple(configs)


def cli_command(options):
    action = getattr(options, "ml_action", None)
    if action not in OOF_ACTIONS:
        raise ValueError(f"unknown minutes OOF subcommand: {action!r}")

    def _load_dataset_input():
        dataset = mf.read_feature_dataset(options.input)
        return dataset["cases"], dataset["outcomes"], dataset.get("manifest")

    if action == "minutes-oof-fit":
        cases, outcomes, dataset_manifest = _load_dataset_input()
        manifest_path = getattr(options, "manifest", None)
        manifest = load_corrected_manifest(
            path=manifest_path) if manifest_path else load_corrected_manifest(
                dataset_manifest)
        synthetic_source = bool(
            (manifest.get("sourceMetadata") or {}).get("syntheticFixtureOnly"))
        synthetic_flag = bool(getattr(options, "synthetic_fixture", False))
        if synthetic_source and not synthetic_flag:
            raise MinutesOOFVersionError(
                "corrected manifest labels this as a synthetic fixture dataset; "
                "pass --synthetic-fixture to keep synthetic-only labels")
        evidence_kind = (OOF_EVIDENCE_SYNTHETIC if synthetic_flag
                         else OOF_EVIDENCE_REAL)
        targets = None
        if getattr(options, "targets", None):
            targets = mm._load_targets_file(options.targets)
        # Only open a revision DB when explicitly provided for this command;
        # the ordinary global --db default is not touched by OOF fitting.
        db_value = getattr(options, "minutes_db", None)
        conn = None
        store = None
        if db_value not in (None, ""):
            db_path = Path(db_value).resolve()
            conn = sqlite3.connect(
                "file:" + str(db_path) + "?mode=ro", uri=True)
            store = mf.OutcomeRevisionStore(conn)
        try:
            built = fit_minutes_oof_bundle(
                cases, outcomes, manifest,
                artifact_root=options.artifact_root,
                folds=_parse_csv(getattr(options, "folds", None)) or None,
                include_splits=_parse_csv(getattr(options, "include_splits", "")),
                include_refit_periods=bool(
                    getattr(options, "include_refit_periods", False)),
                revision_store=store, targets=targets,
                scoring_weights=None,
                scoring_version=str(getattr(options, "scoring", "primary")
                                    or "primary"),
                evidence_kind=evidence_kind, synthetic_only=synthetic_flag,
                export_fixtures=not bool(
                    getattr(options, "skip_fixtures", False)),
                fixture_draw_count=int(
                    getattr(options, "fixture_draw_count",
                            OOF_DEFAULT_DRAW_COUNT) or OOF_DEFAULT_DRAW_COUNT),
                default_draw_count=int(
                    getattr(options, "default_draw_count",
                            OOF_DEFAULT_MODEL_DRAW_COUNT)
                    or OOF_DEFAULT_MODEL_DRAW_COUNT),
                execution_timestamp=getattr(options, "execution_timestamp", None),
                coverage_threshold=float(getattr(
                    options, "coverage_threshold",
                    mm.REGULATION_COVERAGE_THRESHOLD)),
                minimum_rows=int(getattr(options, "minimum_rows",
                                         mm.MIN_REGULATION_ROWS)),
                tuning_configs=_parse_tuning_configs(
                    getattr(options, "tuning_configs", None)),
                tuning_quantiles=tuple(
                    float(x) for x in _parse_csv(
                        getattr(options, "tuning_quantiles", None)))
                if _parse_csv(getattr(options, "tuning_quantiles", None))
                else mm.TUNING_QUANTILES,
                base_hgb_settings=(
                    {**mm.HGB_BASE_SETTINGS,
                     "max_iter": int(options.tuning_max_iter)}
                    if getattr(options, "tuning_max_iter", None) else None),
                require_authoritative=not bool(
                    getattr(options, "allow_non_authoritative", False)),
                fail_fast=bool(getattr(options, "fail_fast", False)),
                source_metadata={
                    "command": action,
                    "input": str(options.input),
                    "manifest": str(manifest_path) if manifest_path else None,
                })
        finally:
            if conn is not None:
                conn.close()
        output_path = _write_json(getattr(options, "output", None),
                                  built["summary"]) \
            if getattr(options, "output", None) else None
        result = dict(built["summary"])
        result["command"] = action
        result["output"] = str(output_path) if output_path else None
        return result

    if action == "minutes-oof-export-fixtures":
        cases, outcomes, dataset_manifest = _load_dataset_input()
        root = Path(options.artifact_root)
        manifest_path = getattr(options, "manifest", None)
        if manifest_path in (None, ""):
            candidate_path = root / "corrected_manifest.json"
            if candidate_path.exists():
                manifest_path = candidate_path
        if manifest_path in (None, ""):
            raise MinutesOOFError(
                "minutes-oof-export-fixtures requires --manifest or an existing "
                "corrected_manifest.json in the bundle root")
        corrected_manifest = load_corrected_manifest(path=manifest_path)
        result = export_fixtures_for_bundle(
            root, cases=cases, corrected_manifest=corrected_manifest,
            folds=_parse_csv(getattr(options, "folds", None)) or None,
            include_splits=_parse_csv(getattr(options, "include_splits", "")),
            draw_count=int(getattr(options, "fixture_draw_count",
                                   OOF_DEFAULT_DRAW_COUNT)),
            allow_synthetic_fixture=bool(
                getattr(options, "allow_synthetic_fixture", False)))
        result["command"] = action
        output_path = _write_json(getattr(options, "output", None), result) \
            if getattr(options, "output", None) else None
        result["output"] = str(output_path) if output_path else None
        return result

    if action == "minutes-oof-verify":
        result = verify_minutes_oof_bundle(
            options.artifact_root,
            require_real=bool(getattr(options, "require_real", False)))
        result["command"] = action
        output_path = _write_json(getattr(options, "output", None), result) \
            if getattr(options, "output", None) else None
        result["output"] = str(output_path) if output_path else None
        return result

    if action == "minutes-oof-build-synthetic-fixture":
        base_settings = dict(mm.HGB_BASE_SETTINGS)
        if getattr(options, "tuning_max_iter", None):
            base_settings["max_iter"] = int(options.tuning_max_iter)
        summary = write_synthetic_minutes_oof_fixture_bundle(
            options.output, draw_count=int(
                getattr(options, "fixture_draw_count",
                        OOF_DEFAULT_DRAW_COUNT)),
            execution_timestamp=str(getattr(
                options, "execution_timestamp", OOF_FIXTURE_TIMESTAMP)
                or OOF_FIXTURE_TIMESTAMP),
            tuning_configs=_parse_tuning_configs(
                getattr(options, "tuning_configs", None)),
            tuning_quantiles=tuple(
                float(x) for x in _parse_csv(
                    getattr(options, "tuning_quantiles", None)))
            if _parse_csv(getattr(options, "tuning_quantiles", None))
            else mm.TUNING_QUANTILES,
            base_hgb_settings=base_settings,
            minimum_rows=int(getattr(options, "minimum_rows", 1)),
            coverage_threshold=float(getattr(
                options, "coverage_threshold", 0.80)),
            include_splits=tuple(_parse_csv(
                getattr(options, "include_splits", "development"))),
            folds=_parse_csv(getattr(options, "folds", None)) or None)
        result = dict(summary)
        result["command"] = action
        result["outputRoot"] = str(options.output)
        return result
    raise ValueError(f"unknown minutes OOF subcommand: {action!r}")
