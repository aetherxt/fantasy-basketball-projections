"""A07 corrected fold-specific direct-score OOF fitting and export.

This module owns the corrected direct-score out-of-fold (OOF) runner used by
the corrective goal.  It consumes the integrated A01a/A01b/A01c cutoff,
training-label snapshot and corrected split-manifest contracts, the A04a
prediction/fallback contract, A16a canonical scoring line/minutes, A17b shared
outcome evidence and the A06/A01a artifact contract.

Key correctness properties:

* Each exported block (earlier rolling folds 1-4 and the corrected
  development/diagnostic blocks) has its own fitted HGB quantile model trained
  only on labels known at a cutoff strictly before the earliest forecast
  origin in that block.
* Hyperparameters are selected only from earlier eligible cases whose target
  dates are strictly before the earliest origin of the exported block.  The
  initial fold uses a predeclared default configuration instead of tuning on
  the same folds it is evaluated on.
* PIT calibration maps are fitted only on OOF predictions from strictly
  earlier disjoint cases whose target dates precede the block's earliest
  origin.  Fold 1 is exported uncalibrated; folds 2-4 use maps fitted on
  earlier folds only; development/diagnostic blocks use maps fitted on folds
  1-4.  A map learned on folds 1-4 is never applied to folds 1-4 themselves.
* Full score-only distributions are exported as compact score-cents arrays
  with deterministic draws (minimum 320), sorted quantiles, crossing
  diagnostics, per-case membership codes, training/calibration cutoffs,
  fit manifests and exact membership/hash sidecars.  No box lines or minutes
  are ever emitted and excluded cases never receive fabricated zero draws.
* The runner fails closed for real evidence: synthetic or non-authoritative
  manifests cannot be relabelled real, and real grading requires an actual
  released comparator export that passes the shared comparator gate.

All exported artifacts are experimental and inactive.  No production default,
scoring rule, threshold or constraint is changed.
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

from . import grading_evidence
from . import ml_direct as md
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

DIRECT_OOF_PACKAGE_VERSION = "a07-direct-oof-package-1"
DIRECT_OOF_EXPORT_VERSION = "part2-task2-corrected-oof-score-draws-1"
DIRECT_OOF_SCHEMA_VERSION = "part2-task2-corrected-oof-score-draws-1"
DIRECT_OOF_MANIFEST_VERSION = "a07-direct-oof-run-manifest-1"
DIRECT_OOF_MEMBERSHIP_VERSION = "a07-direct-oof-membership-1"
DIRECT_OOF_GRADE_VERSION = "a07-direct-oof-grade-1"
DIRECT_OOF_FIXTURE_VERSION = "a07-direct-oof-synthetic-fixture-1"
DIRECT_OOF_SIDECAR_OUTCOMES = "outcomes.jsonl.gz"
DIRECT_OOF_SIDECAR_MEMBERSHIP = "membership.json.gz"
DIRECT_OOF_RUN_MANIFEST = "direct-oof-run-manifest.json"
DIRECT_OOF_GRADE_SEMANTICS = "a07-corrected-oof-export-1"
MIN_DRAW_COUNT = 320
EARLIER_FOLDS = (1, 2, 3, 4)
SYNTHETIC_EVIDENCE_KINDS = frozenset({"synthetic_fixture", "synthetic"})
REAL_EVIDENCE_KINDS = frozenset({"real", "authoritative_real", "frozen_real"})
SYNTHETIC_MANIFEST_MARKERS = (
    "syntheticOnly",
    "notRealEvidence",
    "syntheticRecordsOnly",
)
DEFAULT_PREPROCESSING_VERSION = "direct_gbdt_quantile_preprocessing_1"
PREDICTION_STATUS_NAMES = {
    1: "usable",
    2: "fallback",
    3: "excluded",
    4: "official_status_zero",
}
DEFAULT_PREDECLARED_CONFIG = {
    "max_leaf_nodes": md.DEFAULT_MAX_LEAF_NODES,
    "min_samples_leaf": md.DEFAULT_MIN_SAMPLES_LEAF,
    "max_iter": md.DEFAULT_MAX_ITER,
    "learning_rate": md.DEFAULT_LEARNING_RATE,
    "l2_regularization": md.DEFAULT_L2_REGULARIZATION,
    "early_stopping": False,
    "random_state": md.FIT_RANDOM_SEED,
}
EARLIER_LABEL_CUTOFF_CONTRACT_VERSION = "c21a-earlier-label-cutoff-1"
TUNING_EVIDENCE_VERSION = "c21a-tuning-label-evidence-1"
PREDICTION_BASIS_RECONSTRUCTED = (
    "retrospective_earlier_fold_oof_reconstruction_not_issued_historical_forecast")
PRODUCING_FIT_EVIDENCE_VERSION = md.PRODUCING_FIT_EVIDENCE_VERSION
DIRECT_TUNING_PREDICTION_VERSION = "d19-direct-tuning-prediction-1"
DIRECT_OOF_CALIBRATION_PREDICTION_VERSION = (
    "d19-direct-oof-calibration-prediction-1")


class DirectOOFError(ValueError):
    """Typed corrected direct OOF blocker/failure."""

    def __init__(self, code, message, **details):
        super().__init__(f"{code}: {message}")
        self.code = str(code)
        self.message = str(message)
        self.details = details

    def to_dict(self):
        payload = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = copy.deepcopy(self.details)
        return payload


def _assert_json_finite(value, label="payload"):
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} contains non-finite or non-JSON values") from error
    return value


def _sha256_json(value):
    return replay.canonical_sha256(value)


def _raw_file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path):
    path = Path(path)
    if not path.is_file():
        return {"exists": False, "bytes": None, "sha256": None}
    return {
        "exists": True,
        "bytes": int(path.stat().st_size),
        "sha256": _raw_file_sha256(path),
    }


def _write_json(path, value):
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _write_gzip_json(path, value):
    """Deterministically write gzip-compressed canonical JSON (mtime=0)."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    buffer = bytearray()
    import io
    bio = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=bio, mtime=0) as handle:
        handle.write(raw)
    buffer.extend(bio.getvalue())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(buffer))
    return {"rawSha256": hashlib.sha256(bytes(buffer)).hexdigest(),
            "bytes": len(buffer),
            "canonicalJsonSha256": replay.canonical_sha256(value)}


def _write_gzip_jsonl(path, records):
    lines = [json.dumps(record, sort_keys=True, separators=(",", ":"),
                        allow_nan=False) for record in records]
    raw = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    import io
    bio = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=bio, mtime=0) as handle:
        handle.write(raw)
    data = bio.getvalue()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"rawSha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


# ---------------------------------------------------------------------------
# Scoring / evidence helpers
def scoring_weights_for_label(label):
    if label in (None, "", "primary"):
        return dict(mr.PRIMARY_WEIGHTS)
    if label == "alternate":
        return dict(mr.ALTERNATE_WEIGHTS)
    if label in ("minute", "minute_weighted"):
        return dict(mr.MINUTE_WEIGHTS)
    raise ValueError("scoring must be primary, alternate, minute or minute_weighted")


def _scoring_version(weights):
    return model_module.scoring_version(dict(weights))


def _normalize_evidence_kind(value):
    text = str(value or "").strip().casefold()
    if text in SYNTHETIC_EVIDENCE_KINDS:
        return "synthetic_fixture"
    if text in REAL_EVIDENCE_KINDS:
        return "real"
    raise DirectOOFError(
        "invalid_evidence_kind",
        f"evidence_kind must be real or synthetic_fixture, got {value!r}")


def _canonical_fold_spec(fold_number):
    for spec in mf.ROLLING_FOLDS:
        if int(spec.get("fold", -1)) == int(fold_number):
            return {
                "fold": int(spec["fold"]),
                "trainEnd": str(spec["trainEnd"])[:10],
                "validationStart": str(spec["validationStart"])[:10],
                "validationEnd": str(spec["validationEnd"])[:10],
            }
    return None


def _fold_spec_from_manifest(manifest, fold_number):
    for item in manifest.get("rollingFolds") or []:
        if int(item.get("fold", -1)) == int(fold_number):
            return {
                "fold": int(item["fold"]),
                "trainEnd": str(item["trainEnd"])[:10],
                "validationStart": str(item["validationStart"])[:10],
                "validationEnd": str(item["validationEnd"])[:10],
            }
    return None


def _is_synthetic_manifest(manifest, *, extra=None):
    from . import ml_evidence_kind as _mek
    if _mek.collect_evidence_markers(
            {"manifest": manifest, "extra": extra}, root_label="manifest"):
        return True
    for source in (manifest, extra):
        if not isinstance(source, dict):
            continue
        if any(source.get(key) is True for key in SYNTHETIC_MANIFEST_MARKERS):
            return True
        if source.get("fixture") not in (None, "", False, {}):
            return True
        if str(source.get("evidenceKind") or "").casefold() in SYNTHETIC_EVIDENCE_KINDS:
            return True
    return False


def _is_real_manifest(manifest):
    if not isinstance(manifest, dict):
        return False
    if _is_synthetic_manifest(manifest):
        return False
    kind = str(manifest.get("evidenceKind") or "").casefold()
    if kind in REAL_EVIDENCE_KINDS:
        return True
    if manifest.get("frozenAuthorized") is True:
        return True
    if manifest.get("frozenAtUtc") not in (None, "") and \
            manifest.get("authoritative") is True:
        return True
    return False


def _validate_manifest_contract(corrected_manifest, *, weights):
    if not isinstance(corrected_manifest, dict):
        raise DirectOOFError("missing_corrected_manifest",
                             "a corrected split manifest is required")
    version = corrected_manifest.get("splitManifestVersion")
    if version != mr.CORRECTED_SPLIT_MANIFEST_VERSION:
        raise DirectOOFError(
            "stale_or_legacy_manifest",
            f"corrected split manifest version {version!r} is incompatible "
            f"with {mr.CORRECTED_SPLIT_MANIFEST_VERSION!r}; old corrected/"
            "legacy artifacts rejected (historical Oct 1-Nov 30 declaration "
            "preserved for old reports only); rebuild with A01b")
    try:
        mr.validate_corrected_split_manifest(
            corrected_manifest, require_membership=True,
            context="corrected direct OOF manifest")
    except ValueError as error:
        raise DirectOOFError(
            "stale_or_legacy_manifest"
            if "incompatible" in str(error).casefold()
            or "version" in str(error).casefold()
            else "invalid_manifest_membership",
            str(error)) from error
    if str(corrected_manifest.get("featureVersion") or "") != mf.FEATURE_VERSION:
        raise DirectOOFError(
            "stale_feature_manifest",
            f"manifest featureVersion {corrected_manifest.get('featureVersion')!r} "
            f"does not match {mf.FEATURE_VERSION!r}")
    declared_columns = corrected_manifest.get("featureColumnsSha256")
    expected_columns = mf.feature_columns_sha256()
    if declared_columns not in (None, "") and str(declared_columns) != expected_columns:
        raise DirectOOFError(
            "feature_columns_mismatch",
            "manifest featureColumnsSha256 disagrees with the current schema")
    scoring_version = _scoring_version(weights)
    declared_scoring = corrected_manifest.get("scoringVersion")
    if declared_scoring not in (None, "") and \
            str(declared_scoring) != scoring_version:
        raise DirectOOFError(
            "scoring_version_mismatch",
            f"manifest scoringVersion {declared_scoring!r} does not match "
            f"requested weights {scoring_version!r}")
    declared_weights = corrected_manifest.get("canonicalScoringWeights")
    if isinstance(declared_weights, dict):
        active = declared_weights.get("active")
        if not isinstance(active, dict):
            active = declared_weights if all(
                isinstance(value, (int, float))
                for value in declared_weights.values()) else None
        if isinstance(active, dict) and active:
            if model_module.scoring_version(dict(active)) != scoring_version:
                raise DirectOOFError(
                    "scoring_weights_mismatch",
                    "manifest canonicalScoringWeights disagree with requested weights")
    return {
        "splitManifestVersion": version,
        "manifestSha256": replay.canonical_sha256(corrected_manifest),
        "immutabilitySha256": (
            (corrected_manifest.get("immutability") or {}).get(
                "generatedManifestSha256")),
    }


# ---------------------------------------------------------------------------
# Block construction from the corrected split manifest
def _block_lockup(block_manifest, *, fold=None):
    fit_manifest = block_manifest.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        raise DirectOOFError(
            "missing_block_fit_manifest",
            f"corrected manifest block {block_manifest.get('blockId')!r} "
            "has no fitManifest")
    cutoff = block_manifest.get("staticFitCutoff") or \
        fit_manifest.get("fitInformationCutoff")
    if cutoff in (None, ""):
        raise DirectOOFError(
            "missing_static_fit_cutoff",
            f"corrected manifest block {block_manifest.get('blockId')!r} "
            "has no static fit cutoff")
    if fold is not None:
        fold_spec = _fold_spec_from_manifest(
            {"rollingFolds": [block_manifest]}, fold)
        if fold_spec is None:
            fold_spec = _canonical_fold_spec(fold)
    else:
        fold_spec = None
    return {
        "fitManifest": fit_manifest,
        "fitCutoff": replay.resolve_cutoff(cutoff, label="block fit cutoff")["value"],
        "foldInfo": fold_spec,
        "rawBlock": block_manifest,
    }


def _entries_from_block(block_manifest):
    entries = None
    if isinstance(block_manifest.get("validation"), dict):
        entries = block_manifest["validation"].get("entries")
    if entries is None and isinstance(block_manifest.get("membership"), dict):
        entries = block_manifest["membership"].get("entries")
    if entries is None:
        entries = block_manifest.get("membershipEntries")
    if not isinstance(entries, list):
        raise DirectOOFError(
            "missing_membership_entries",
            f"corrected manifest block {block_manifest.get('blockId')!r} "
            "has no membership entries; rebuild manifest with entries")
    return list(entries)


def _case_in_window(case, start_day, end_day):
    day = str(case.get("targetDate", ""))[:10]
    return start_day <= day <= end_day


def _collect_corrected_blocks(cases, outcomes, corrected_manifest, *,
                              include_development=True,
                              include_diagnostic_extension=True):
    cases_by_id = {}
    for case in cases:
        case_id = str(case.get("caseId"))
        if case_id in cases_by_id:
            raise DirectOOFError("duplicate_case_id",
                                 f"duplicate canonical caseId {case_id!r}")
        cases_by_id[case_id] = case
    rolling = corrected_manifest.get("rollingFolds")
    if not isinstance(rolling, list) or not rolling:
        raise DirectOOFError("missing_rolling_folds",
                             "corrected manifest has no rolling folds")
    rolling_by_fold = {}
    for block in rolling:
        if not isinstance(block, dict) or block.get("fold") is None:
            continue
        rolling_by_fold[int(block["fold"])] = block
    split_blocks = corrected_manifest.get("splits")
    if not isinstance(split_blocks, dict):
        raise DirectOOFError("missing_splits", "corrected manifest has no splits")
    development_block = split_blocks.get("development")
    if not isinstance(development_block, dict):
        raise DirectOOFError(
            "missing_development_block",
            "corrected manifest has no development/diagnostic split block")

    blocks = []
    blockers = []

    def make_case_cohort(block_id, entries, start_day, end_day, *, split_name,
                         fold_info, fold_number, block_kind):
        cohort_entries = []
        seen_outcome_origins = set()
        for entry in entries:
            target_day = str(entry.get("targetDate", ""))[:10]
            if not (start_day <= target_day <= end_day):
                continue
            case_id = str(entry.get("caseId"))
            case = cases_by_id.get(case_id)
            if case is None:
                raise DirectOOFError(
                    "missing_case_for_membership_entry",
                    f"block {block_id} membership entry {case_id!r} not in dataset")
            identity = replay.canonical_identity(
                origin=case.get("origin"),
                target_date=case.get("targetDate"),
                game_id=str(case.get("gameId")),
                player_id=str(case.get("playerId")))
            if identity["caseId"] != case_id or \
                    str(case.get("outcomeId")) != str(entry.get("outcomeId")):
                raise DirectOOFError(
                    "canonical_identity_mismatch",
                    f"block {block_id} case {case_id!r} disagrees with canonical "
                    "identity/outcome")
            outcome_id = str(case.get("outcomeId"))
            pair = (outcome_id, replay.canonical_origin(case.get("origin")))
            if pair in seen_outcome_origins:
                raise DirectOOFError(
                    "duplicate_outcome_origin",
                    f"block {block_id} has duplicate outcome/origin {pair}")
            seen_outcome_origins.add(pair)
            if str(case.get("featureVersion") or "") != mf.FEATURE_VERSION:
                raise DirectOOFError(
                    "stale_feature_version",
                    f"case {case_id} featureVersion disagrees with {mf.FEATURE_VERSION}")
            case_copy = copy.deepcopy(case)
            case_copy["caseWeight"] = float(entry.get("weight", case.get("caseWeight", 1.0)))
            if case_copy["caseWeight"] <= 0:
                raise DirectOOFError(
                    "invalid_case_weight",
                    f"case {case_id} has non-positive weight")
            cohort_entries.append({
                "case": case_copy,
                "weight": case_copy["caseWeight"],
                "manifestEntry": copy.deepcopy(entry),
            })
        cohort_entries.sort(key=lambda item: (
            str(item["case"].get("targetDate"))[:10],
            replay.canonical_origin(item["case"].get("origin")),
            str(item["case"].get("gameId")), str(item["case"].get("playerId")),
            str(item["case"].get("caseId"))))
        # Verify per-outcome origin weights sum to one after cohort filter.
        weight_by_outcome = defaultdict(float)
        origin_counts = Counter()
        for item in cohort_entries:
            oid = str(item["case"]["outcomeId"])
            weight_by_outcome[oid] += float(item["weight"])
            origin_counts[oid] += 1
        bad_weights = {
            oid: round(total, 9) for oid, total in weight_by_outcome.items()
            if abs(total - 1.0) > 1e-6}
        if bad_weights:
            raise DirectOOFError(
                "outcome_weight_not_one",
                f"block {block_id} outcome origin weights do not sum to one",
                badWeights=dict(sorted(bad_weights.items())[:10]))
        raw_cases_window = [case for case in cases
                            if _case_in_window(case, start_day, end_day)]
        cohort_ids = {str(item["case"]["caseId"]) for item in cohort_entries}
        missing_case_ids = []
        for case in raw_cases_window:
            if str(case.get("caseId")) not in cohort_ids:
                missing_case_ids.append(str(case.get("caseId")))
        raw_case_ids = sorted(str(case["caseId"]) for case in raw_cases_window)
        missing_outcomes = sorted({
            str(case.get("outcomeId")) for case in raw_cases_window
            if case.get("outcomeId") not in outcomes})
        return {
            "cohortEntries": cohort_entries,
            "cohortCases": [item["case"] for item in cohort_entries],
            "cohortCaseIdsSha256": replay.canonical_sha256(
                sorted(cohort_ids)),
            "cohortOutcomeIdsSha256": replay.canonical_sha256(
                sorted(weight_by_outcome)),
            "rawWindowCaseCount": len(raw_cases_window),
            "rawWindowCaseIdsSha256": replay.canonical_sha256(raw_case_ids),
            "rawWindowOutcomeCount": len({
                str(case.get("outcomeId")) for case in raw_cases_window}),
            "eligibleCohortCaseCount": len(cohort_entries),
            "eligibleCohortOutcomeCount": len(weight_by_outcome),
            "missingOutcomeCaseCount": len(missing_outcomes),
            "missingOutcomeIds": missing_outcomes[:100],
            "notInCanonicalCohortCaseCount": len(missing_case_ids),
            "notInCanonicalCohortCaseIdsSha256": replay.canonical_sha256(
                sorted(missing_case_ids)),
            "rawOutcomeCount": len({
                str(case.get("outcomeId")) for case in raw_cases_window}),
            "split": split_name,
            "fold": fold_number,
            "foldInfo": fold_info,
            "blockKind": block_kind,
        }

    for fold_number in EARLIER_FOLDS:
        block_manifest = rolling_by_fold.get(fold_number)
        if block_manifest is None:
            blockers.append({
                "code": "missing_earlier_fold_block",
                "fold": fold_number,
                "message": f"corrected manifest has no rolling fold {fold_number}",
            })
            continue
        locked = _block_lockup(block_manifest, fold=fold_number)
        fold_spec = locked["foldInfo"]
        entries = _entries_from_block(block_manifest)
        start_day = fold_spec["validationStart"]
        end_day = fold_spec["validationEnd"]
        cohort = make_case_cohort(
            f"fold_{fold_number}", entries, start_day, end_day,
            split_name="fold_validation", fold_info=fold_spec,
            fold_number=fold_number, block_kind="earlier_fold")
        validation_outcome_ids = sorted({
            str(item["case"]["outcomeId"])
            for item in cohort["cohortEntries"]})
        if not cohort["cohortEntries"]:
            blockers.append({
                "code": "empty_earlier_fold",
                "fold": fold_number,
                "message": (
                    f"fold {fold_number} contains no valid canonical cohort "
                    "cases; this is an explicit ensemble blocker and later "
                    "folds are never substituted"),
                "rawWindowCaseCount": cohort["rawWindowCaseCount"],
                "missingOutcomeCaseCount": cohort["missingOutcomeCaseCount"],
            })
            continue
        blocks.append({
            "blockId": f"fold_{fold_number}",
            "blockKind": "earlier_fold",
            "fold": fold_number,
            "foldInfo": fold_spec,
            "split": "fold_validation",
            "startDay": start_day,
            "endDay": end_day,
            "fitCutoff": locked["fitCutoff"],
            "baseFitManifest": locked["fitManifest"],
            "rawBlockManifest": block_manifest,
            "trainingSplitNames": None,
            "trainingCaseHashExpected": (
                (block_manifest.get("training") or {}).get("caseIdsSha256")),
            "trainingOutcomeIdsExpected": sorted(
                set(locked["fitManifest"].get("trainingOutcomeIds") or [])),
            "validationOutcomeIds": validation_outcome_ids,
            **cohort,
        })

    if include_development:
        # Development split (2026-10-01..2026-12-15 diagnostic extension).
        # Sub-blocks preserve canonical rolling fold 5/6 metadata so A10a fold
        # validation passes, while diagnostic dates outside the rolling windows
        # are exported without a pseudo fold label.
        dev_start = str(development_block.get("start"))[:10]
        dev_end = str(development_block.get("end"))[:10]
        dev_entries = _entries_from_block(development_block)
        dev_fit_manifest = development_block.get("fitManifest")
        dev_cutoff = development_block.get("staticFitCutoff") or (
            dev_fit_manifest or {}).get("fitInformationCutoff")
        if not isinstance(dev_fit_manifest, dict) or not dev_cutoff:
            raise DirectOOFError(
                "missing_development_fit_manifest",
                "corrected development split block lacks fitManifest/staticFitCutoff")
        development_specs = []
        for fold_number in (5, 6):
            rolling_block = rolling_by_fold.get(fold_number)
            if rolling_block is None:
                continue
            fold_spec = _fold_spec_from_manifest(
                {"rollingFolds": [rolling_block]}, fold_number) or \
                _canonical_fold_spec(fold_number)
            start_day = fold_spec["validationStart"]
            end_day = fold_spec["validationEnd"]
            if end_day > dev_end or start_day < dev_start:
                start_day = max(start_day, dev_start)
                end_day = min(end_day, dev_end)
            development_specs.append({
                "blockId": f"fold_{fold_number}",
                "blockKind": "development_fold",
                "fold": fold_number,
                "foldInfo": fold_spec,
                "startDay": start_day,
                "endDay": end_day,
                "fitCutoff": replay.resolve_cutoff(
                    rolling_block.get("staticFitCutoff")
                    or (rolling_block.get("fitManifest") or {}).get(
                        "fitInformationCutoff"),
                    label=f"fold {fold_number} static cutoff")["value"],
                "baseFitManifest": rolling_block.get("fitManifest"),
                "rawBlockManifest": rolling_block,
                # Development-era models are restricted to training-split
                # labels (<= 2026-09-30) known at the fit cutoff.  This is a
                # conservative subset of the corrected split block and keeps
                # every development-split evaluation outcome out of every
                # development/diagnostic fit (A10a split-level disjointness).
                "trainingSplitNames": ("training",),
                "trainingCaseHashExpected": None,
                "baseTrainingCaseIdsSha256": (
                    (rolling_block.get("training") or {}).get("caseIdsSha256")),
                "baseTrainingOutcomeIds": sorted(set(
                    (rolling_block.get("fitManifest") or {}).get(
                        "trainingOutcomeIds") or [])),
                "validationOutcomeIds": [],
                "developmentBlock": development_block,
                "cohortEntries": [], "cohortCases": [],
                "rawWindowCaseCount": 0,
            })
        # Diagnostic extension: dates in the corrected development split that
        # fall outside the preserved rolling fold windows (e.g. 2026-12-01..15).
        covered_ranges = [(spec["startDay"], spec["endDay"])
                          for spec in development_specs]
        extension_entries = []
        for entry in dev_entries:
            day = str(entry.get("targetDate", ""))[:10]
            if not (dev_start <= day <= dev_end):
                continue
            if any(start <= day <= end for start, end in covered_ranges):
                continue
            extension_entries.append(entry)
        development_specs.append({
            "blockId": "diagnostic_extension",
            "blockKind": "development_diagnostic_extension",
            "fold": None,
            "foldInfo": None,
            "startDay": dev_start,
            "endDay": dev_end,
            "fitCutoff": replay.resolve_cutoff(
                dev_cutoff, label="development split static cutoff")["value"],
            "baseFitManifest": dev_fit_manifest,
            "rawBlockManifest": development_block,
            "trainingSplitNames": ("training",),
            "trainingCaseHashExpected": (
                (development_block.get("training") or {}).get("caseIdsSha256")),
            "trainingOutcomeIdsExpected": sorted(set(
                dev_fit_manifest.get("trainingOutcomeIds") or [])),
            "validationOutcomeIds": [],
            "developmentBlock": development_block,
            "diagnosticOnly": True,
            "entriesOverride": extension_entries,
            "cohortEntries": [], "cohortCases": [],
            "rawWindowCaseCount": 0,
        })
        for spec in development_specs:
            entries = spec.pop("entriesOverride", dev_entries)
            if spec["blockId"] == "diagnostic_extension":
                # Restrict raw-window accounting to dates outside rolling folds.
                start_day, end_day = dev_start, dev_end
                entries = [entry for entry in entries
                           if not any(a <= str(entry.get("targetDate", ""))[:10]
                                      <= b for a, b in covered_ranges)]
                # For raw counts we want only dates outside rolling folds.
                outside_cases = [
                    case for case in cases
                    if dev_start <= str(case.get("targetDate", ""))[:10]
                    <= dev_end
                    and not any(a <= str(case.get("targetDate", ""))[:10] <= b
                                for a, b in covered_ranges)]
                cohort = make_case_cohort(
                    spec["blockId"], entries, start_day, end_day,
                    split_name="development", fold_info=None, fold_number=None,
                    block_kind=spec["blockKind"])
                # Override raw-window counts to the specific extension dates.
                cohort["rawWindowCaseCount"] = len(outside_cases)
                outside_ids = sorted(str(case["caseId"]) for case in outside_cases)
                cohort["rawWindowCaseIdsSha256"] = replay.canonical_sha256(
                    outside_ids)
                cohort["rawWindowOutcomeCount"] = len({
                    str(case.get("outcomeId")) for case in outside_cases})
                outside_cohort_ids = {
                    str(item["case"]["caseId"]) for item in cohort["cohortEntries"]}
                outside_missing = [
                    case for case in outside_cases
                    if str(case["caseId"]) not in outside_cohort_ids]
                cohort["notInCanonicalCohortCaseCount"] = len(outside_missing)
                cohort["notInCanonicalCohortCaseIdsSha256"] = \
                    replay.canonical_sha256(sorted(
                        str(case["caseId"]) for case in outside_missing))
                outside_missing_outcomes = sorted({
                    str(case.get("outcomeId")) for case in outside_cases
                    if case.get("outcomeId") not in outcomes})
                cohort["missingOutcomeCaseCount"] = len(outside_missing_outcomes)
                cohort["missingOutcomeIds"] = outside_missing_outcomes[:100]
            else:
                cohort = make_case_cohort(
                    spec["blockId"], entries, spec["startDay"], spec["endDay"],
                    split_name="development", fold_info=spec["foldInfo"],
                    fold_number=spec["fold"], block_kind=spec["blockKind"])
            validation_ids = sorted({
                str(item["case"]["outcomeId"])
                for item in cohort["cohortEntries"]})
            spec.update(cohort)
            spec["validationOutcomeIds"] = validation_ids
            if not cohort["cohortEntries"]:
                if spec["blockId"] == "diagnostic_extension":
                    # Absence of diagnostic extension cases is recorded but
                    # does not block earlier fold / development export.
                    blockers.append({
                        "code": "diagnostic_extension_unavailable",
                        "message": (
                            "corrected development diagnostic extension "
                            "(outside rolling folds) has no eligible cases"),
                        "rawWindowCaseCount": cohort["rawWindowCaseCount"],
                    })
                    continue
                blockers.append({
                    "code": "empty_development_block",
                    "blockId": spec["blockId"],
                    "message": (
                        f"{spec['blockId']} contains no eligible canonical "
                        "cohort cases"),
                    "rawWindowCaseCount": cohort["rawWindowCaseCount"],
                })
                continue
            blocks.append(spec)
    # Check duplicate case IDs and duplicate (outcome, origin) across blocks.
    seen_cases = {}
    seen_outcome_origin = {}
    seen_outcome_fold = {}
    for block in blocks:
        for item in block.get("cohortEntries") or []:
            case = item["case"]
            case_id = str(case["caseId"])
            if case_id in seen_cases:
                raise DirectOOFError(
                    "duplicate_case_across_blocks",
                    f"case {case_id!r} appears in both {seen_cases[case_id]} "
                    f"and {block['blockId']}")
            seen_cases[case_id] = block["blockId"]
            key = (str(case["outcomeId"]), replay.canonical_origin(case["origin"]))
            if key in seen_outcome_origin:
                raise DirectOOFError(
                    "duplicate_outcome_origin_across_blocks",
                    f"outcome/origin {key} appears in both "
                    f"{seen_outcome_origin[key]} and {block['blockId']}")
            seen_outcome_origin[key] = block["blockId"]
            block_key = block["blockId"]
            if str(case["outcomeId"]) in seen_outcome_fold and \
                    seen_outcome_fold[str(case["outcomeId"])] != block_key:
                raise DirectOOFError(
                    "duplicate_outcome_across_blocks",
                    f"outcome {case['outcomeId']!r} appears in both "
                    f"{seen_outcome_fold[str(case['outcomeId'])]} and {block_key}")
            seen_outcome_fold[str(case["outcomeId"])] = block_key
    return blocks, blockers


# ---------------------------------------------------------------------------
# Training snapshots and corrected fit manifests
def _snapshot_for_block(block, *, outcomes, revision_store, weights,
                        require_authoritative, include_diagnostic_cohort=False):
    cutoff = block["fitCutoff"]
    cutoff_res = replay.resolve_cutoff(cutoff, label="block fit cutoff")
    start_day = str(mf.SPLIT_TRAINING[0])[:10]
    end_day = cutoff_res["latestIncludedDate"]
    allowed = block.get("trainingSplitNames")
    if allowed:
        split_defs = mr.corrected_split_definitions()
        ends = [str(split_defs[name]["end"])[:10] for name in allowed
                if name in split_defs]
        if ends:
            end_day = min(end_day, max(ends))
    if revision_store is not None:
        snapshot = mf.build_training_label_snapshot(
            store=revision_store, fit_cutoff=cutoff,
            date_range=(start_day, end_day),
            include_diagnostic_cohort=bool(include_diagnostic_cohort),
            require_authoritative=bool(require_authoritative),
            scoring_weights=dict(weights))
    else:
        snapshot = mr._fallback_training_label_snapshot(
            outcomes, fit_cutoff=cutoff, training_start=start_day,
            training_end=end_day,
            require_authoritative=bool(require_authoritative),
            scoring_weights=dict(weights))
    return snapshot


def _derive_training_cases(cases, snapshot_outcome_ids, cutoff, *,
                           require_authoritative):
    boundary_dt = replay.parse_timestamp(
        replay.resolve_cutoff(cutoff, label="fit cutoff")["boundary"])
    wanted = {str(oid) for oid in snapshot_outcome_ids}
    selected = []
    excluded = Counter()
    for case in cases:
        oid = str(case.get("outcomeId"))
        if oid not in wanted:
            continue
        origin_iso = replay.canonical_origin(case.get("origin"))
        if replay.parse_timestamp(origin_iso) >= boundary_dt:
            excluded["origin_not_before_fit_cutoff"] += 1
            continue
        category = mr._classify_case_input(case)["category"]
        if category == "input_leakage":
            excluded["input_leakage"] += 1
            continue
        if category not in ("authoritative", "diagnostic_non_authoritative"):
            excluded["missing_input_provenance"] += 1
            continue
        if require_authoritative and category != "authoritative":
            excluded["non_authoritative_input"] += 1
            continue
        selected.append(case)
    selected.sort(key=lambda case: (
        str(case.get("targetDate", ""))[:10],
        replay.canonical_origin(case.get("origin")),
        str(case.get("caseId"))))
    return selected, dict(sorted(excluded.items()))


def _aggregate_fit_inputs(snapshot, training_cases):
    entries = []
    for entry in snapshot.get("inputs") or ():
        entries.append(copy.deepcopy(dict(entry)))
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


def _build_corrected_fit_manifest(
        *, block, snapshot, training_cases, eligible_outcome_ids,
        eligible_date_range, calibration_block, model_config,
        execution_timestamp, weights, require_authoritative,
        tuning_selection=None, calibration_summary=None,
        context="direct OOF"):
    cutoff = block["fitCutoff"]
    cutoff_res = replay.resolve_cutoff(cutoff, label="fit cutoff")
    if not eligible_outcome_ids:
        raise DirectOOFError(
            "empty_training_rows",
            f"{context}: block {block['blockId']} has no eligible training rows")
    calibrated = (calibration_block or {}).get("mode") == md.CALIBRATION_MODE_PIT
    cal_cutoff = None
    cal_version = None
    if calibrated:
        cal_cutoff = calibration_block.get("calibrationInformationCutoff")
        cal_version = calibration_block.get("calibrationVersion",
                                            "direct-pit-calibration-1")
        if cal_cutoff in (None, ""):
            raise DirectOOFError(
                "missing_calibration_cutoff",
                f"{context}: calibrated block {block['blockId']} lacks cutoff")
    inputs = _aggregate_fit_inputs(snapshot, training_cases)
    artifact_cutoffs = {
        role: cutoff_res["value"]
        for role in replay.FIT_ARTIFACT_ROLES
        if role != "calibration_transform"
    }
    if calibrated:
        artifact_cutoffs["calibration_transform"] = replay.resolve_cutoff(
            cal_cutoff, label="calibration cutoff")["value"]
    date_range = {"from": None, "to": None}
    if eligible_date_range and len(eligible_date_range) == 2:
        date_range = {"from": eligible_date_range[0], "to": eligible_date_range[1]}
    earliest_origin = min(
        (replay.canonical_origin(item["case"]["origin"])
         for item in block["cohortEntries"]),
        key=replay.parse_timestamp)
    tuning_evidence = None
    if isinstance(tuning_selection, dict):
        tuning_evidence = {
            "selectionId": tuning_selection.get("selectionId"),
            "selectionMode": tuning_selection.get("selectionMode"),
            "evidenceContractVersion": tuning_selection.get(
                "evidenceContractVersion"),
            "informationCutoff": tuning_selection.get(
                "sourceInformationCutoff"),
            "informationCutoffBoundary": tuning_selection.get(
                "sourceInformationCutoffBoundary"),
            "informationCutoffSemantics": tuning_selection.get(
                "sourceInformationCutoffSemantics"),
            "sourceThroughDate": tuning_selection.get("sourceThroughDate"),
            "sourceFolds": list(tuning_selection.get("sourceFolds") or []),
            "sourceCaseIdsSha256": tuning_selection.get(
                "sourceCaseIdsSha256"),
            "sourceOutcomeIdsSha256": tuning_selection.get(
                "sourceOutcomeIdsSha256"),
            "sourceLabelEvidenceSha256": tuning_selection.get(
                "sourceLabelEvidenceSha256"),
            "predictionEvidenceSha256": tuning_selection.get(
                "predictionEvidenceSha256"),
            "maxConsumedLabelAvailableAt": tuning_selection.get(
                "maxConsumedLabelAvailableAt"),
            "sourceLabelEvidence": copy.deepcopy(
                tuning_selection.get("sourceLabelEvidence") or []),
            "sourceLabelRevisionIds": list(
                tuning_selection.get("sourceLabelRevisionIds") or []),
            "predictionEvidence": copy.deepcopy(
                tuning_selection.get("predictionEvidence") or {}),
            "authoritativeTuningEvidence": tuning_selection.get(
                "authoritativeTuningEvidence"),
            "evidenceKind": tuning_selection.get("evidenceKind"),
            "diagnosticOnly": tuning_selection.get("diagnosticOnly"),
            "syntheticOnly": tuning_selection.get("syntheticOnly"),
            "notRealEvidence": tuning_selection.get("notRealEvidence"),
        }
    calibration_evidence = None
    if calibrated:
        cal_evidence_source = calibration_summary or calibration_block
        calibration_evidence = {
            "calibrationId": cal_evidence_source.get("calibrationId"),
            "mode": cal_evidence_source.get("mode"),
            "calibrationVersion": calibration_block.get(
                "calibrationVersion", md.CALIBRATION_VERSION),
            "evidenceContractVersion": calibration_block.get(
                "evidenceContractVersion"),
            "informationCutoff": calibration_block.get(
                "calibrationInformationCutoff"),
            "informationCutoffBoundary": calibration_block.get(
                "calibrationInformationCutoffBoundary"),
            "informationCutoffSemantics": calibration_block.get(
                "calibrationInformationCutoffSemantics"),
            "informationCutoffSource": calibration_block.get(
                "calibrationInformationCutoffSource"),
            "labelResolutionInformationCutoff": calibration_block.get(
                "labelResolutionInformationCutoff"),
            "labelResolutionInformationCutoffBoundary": calibration_block.get(
                "labelResolutionInformationCutoffBoundary"),
            "labelResolutionInformationCutoffSemantics": calibration_block.get(
                "labelResolutionInformationCutoffSemantics"),
            "labelResolutionInformationCutoffSource": calibration_block.get(
                "labelResolutionInformationCutoffSource"),
            "labelResolutionInformationCutoffAuthoritative":
                calibration_block.get(
                    "labelResolutionInformationCutoffAuthoritative"),
            "calibrationArtifactSha256": calibration_block.get(
                "calibrationArtifactSha256"),
            "maxConsumedLabelAvailableAt": calibration_block.get(
                "maxConsumedLabelAvailableAt"),
            "labelEvidence": copy.deepcopy(
                calibration_block.get("labelEvidence") or {}),
            "labelEvidenceSha256": calibration_block.get(
                "labelEvidenceSha256"),
            "predictionEvidence": copy.deepcopy(
                calibration_block.get("predictionEvidence") or {}),
            "predictionEvidenceSha256": calibration_block.get(
                "predictionEvidenceSha256"),
            "authoritativeFitEligible": calibration_block.get(
                "authoritativeFitEligible"),
            "diagnosticOnly": calibration_block.get("diagnosticOnly"),
            "syntheticOnly": calibration_block.get("syntheticOnly"),
            "notRealEvidence": calibration_block.get("notRealEvidence"),
            "evidenceKind": str((calibration_block.get("fitMetadata") or {}).get(
                "evidenceKind") or "real"),
        }
    consumed_label_times = []
    for source in (tuning_selection or {}, calibration_block or {}):
        value = source.get("maxConsumedLabelAvailableAt")
        if value not in (None, ""):
            consumed_label_times.append(value)
        elif source is calibration_block and source.get("mode") == md.CALIBRATION_MODE_PIT:
            value = source.get("maxConsumedLabelAvailableAt")
            if value not in (None, ""):
                consumed_label_times.append(value)
    max_consumed_label = (
        max(consumed_label_times, key=replay.parse_timestamp)
        if consumed_label_times else None)
    if max_consumed_label is not None and \
            replay.parse_timestamp(max_consumed_label) >= \
            replay.parse_timestamp(earliest_origin):
        raise DirectOOFError(
            "fit_manifest_label_cutoff_leakage",
            f"{context}: consumed earlier-label availability {max_consumed_label} "
            f"is not strictly before block earliest origin {earliest_origin}")
    prediction_availability = {
        "predictionBasis": PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "reconstructionExecutionTimestamp": replay.canonical_timestamp(
            execution_timestamp, label="reconstructionExecutionTimestamp"),
        "reconstructionTimeSemantics": (
            "replay reconstruction execution instant; never source information "
            "availability and never backdated"),
        "tuningPredictionEvidenceSha256": (
            (tuning_selection or {}).get("predictionEvidenceSha256")),
        "calibrationPredictionEvidenceSha256": (
            calibration_block.get("predictionEvidenceSha256")
            if calibrated else None),
    }
    extra_evidence = {
        "directOOFBlock": block["blockId"],
        "directOOFModelConfigSha256": replay.canonical_sha256(model_config),
        "tuningSelectionId": (
            tuning_selection.get("selectionId")
            if isinstance(tuning_selection, dict) else None),
        "tuningInformationCutoff": (
            tuning_selection.get("sourceInformationCutoff")
            if isinstance(tuning_selection, dict) else None),
        "tuningSourceThroughDate": (
            tuning_selection.get("sourceThroughDate")
            if isinstance(tuning_selection, dict) else None),
        "tuningMaxConsumedLabelAvailableAt": (
            tuning_selection.get("maxConsumedLabelAvailableAt")
            if isinstance(tuning_selection, dict) else None),
        "tuningSourceLabelEvidenceSha256": (
            tuning_selection.get("sourceLabelEvidenceSha256")
            if isinstance(tuning_selection, dict) else None),
        "tuningPredictionEvidenceSha256": (
            tuning_selection.get("predictionEvidenceSha256")
            if isinstance(tuning_selection, dict) else None),
        "tuningEvidence": copy.deepcopy(tuning_evidence),
        "calibrationEvidence": copy.deepcopy(calibration_evidence),
        "calibrationId": (
            calibration_block.get("calibrationId")
            if calibrated else None),
        "calibrationArtifactSha256": (
            calibration_block.get("calibrationArtifactSha256")
            if calibrated else None),
        "calibrationMaxConsumedLabelAvailableAt": (
            calibration_block.get("maxConsumedLabelAvailableAt")
            if calibrated else None),
        "calibrationLabelResolutionInformationCutoff": (
            calibration_block.get("labelResolutionInformationCutoff")
            if calibrated else None),
        "calibrationLabelResolutionInformationCutoffBoundary": (
            calibration_block.get("labelResolutionInformationCutoffBoundary")
            if calibrated else None),
        "calibrationLabelResolutionInformationCutoffSemantics": (
            calibration_block.get("labelResolutionInformationCutoffSemantics")
            if calibrated else None),
        "calibrationLabelResolutionInformationCutoffSource": (
            calibration_block.get("labelResolutionInformationCutoffSource")
            if calibrated else None),
        "calibrationLabelResolutionInformationCutoffAuthoritative": (
            calibration_block.get(
                "labelResolutionInformationCutoffAuthoritative")
            if calibrated else None),
        "calibrationSourceLabelEvidenceSha256": (
            calibration_block.get("labelEvidenceSha256")
            if calibrated else None),
        "calibrationPredictionEvidenceSha256": (
            calibration_block.get("predictionEvidenceSha256")
            if calibrated else None),
        "maxConsumedLabelAvailableAt": max_consumed_label,
        "maxConsumedLabelAvailableAtSource": (
            "max_observed_consumed_earlier_label_revision_availability"
            if max_consumed_label is not None
            else "no_earlier_tuning_or_calibration_labels_consumed"),
        "predictionAvailability": prediction_availability,
    }
    manifest = replay.make_fit_manifest(
        fit_information_cutoff=cutoff_res["value"],
        training_outcome_ids=sorted(str(item) for item in eligible_outcome_ids),
        training_outcome_date_range=date_range,
        model_version=md.CANDIDATE_VERSION,
        calibration_version=cal_version,
        preprocessing_version=DEFAULT_PREPROCESSING_VERSION,
        feature_version=mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        retrospective=True,
        execution_timestamp=execution_timestamp,
        inputs=inputs,
        artifact_cutoffs=artifact_cutoffs,
        calibration_information_cutoff=(
            replay.resolve_cutoff(cal_cutoff, label="calibration cutoff")["value"]
            if calibrated else None),
        extra=extra_evidence)
    if not calibrated:
        # make_fit_manifest may carry no calibration fields; ensure explicit.
        manifest["calibrationVersion"] = None
        manifest["calibrationInformationCutoff"] = None
    earliest_origin = min(
        (replay.canonical_origin(item["case"]["origin"])
         for item in block["cohortEntries"]),
        key=replay.parse_timestamp)
    overlap = sorted(set(manifest["trainingOutcomeIds"]) &
                     set(block["validationOutcomeIds"]))
    if overlap:
        raise DirectOOFError(
            "target_leakage",
            f"{context}: block {block['blockId']} training outcomes overlap "
            f"validation outcomes {overlap[:5]}")
    try:
        # Calibration labels come from strictly earlier evaluation folds and
        # may be observed after this fold's training cut while remaining
        # strictly before the evaluated origin.  Validate the training cutoff
        # against the fold window separately so the calibration transform
        # cutoff is bounded by the evaluated origin/target rather than the
        # training trainEnd.
        validated = replay.validate_fit_manifest(
            manifest, origin=earliest_origin,
            target_date=None,
            fold=None if calibrated else block.get("foldInfo"),
            evaluated_outcome_ids=block["validationOutcomeIds"],
            require_authoritative=bool(require_authoritative),
            context=f"{context} {block['blockId']} fitManifest")
        if calibrated and block.get("foldInfo") is not None:
            replay.validate_information_cutoff(
                manifest["fitInformationCutoff"], origin=earliest_origin,
                target_date=None, fold=block.get("foldInfo"),
                label="fitInformationCutoff",
                context=f"{context} {block['blockId']} fitManifest")
    except ValueError as error:
        message = str(error)
        lowered = message.casefold()
        if "evaluated outcome" in lowered:
            raise DirectOOFError(
                "target_leakage", f"{context}: {message}") from error
        if "authoritative" in lowered:
            raise DirectOOFError(
                "non_authoritative_fit_evidence", f"{context}: {message}") from error
        if ("not strictly before origin" in lowered
                or "fit cutoff" in lowered or "maxinputavailability" in lowered
                or "exceeds fold" in lowered or "validationstart" in lowered):
            raise DirectOOFError(
                "fit_cutoff_leakage", f"{context}: {message}") from error
        raise DirectOOFError(
            "invalid_fit_manifest", f"{context}: {message}") from error
    return validated


# ---------------------------------------------------------------------------
# Tuning cache and earlier-only selection
def _validation_arrays(cases_list, outcomes, x_rows, weights, scoring_version):
    return md._validation_dataset(
        cases_list, outcomes, list(range(len(cases_list))), x_rows,
        weights, scoring_version)


def _prepare_block_training(block, *, cases, outcomes, revision_store, weights,
                            feature_matrix, require_authoritative,
                            include_diagnostic_cohort):
    snapshot = _snapshot_for_block(
        block, outcomes=outcomes, revision_store=revision_store,
        weights=weights, require_authoritative=require_authoritative,
        include_diagnostic_cohort=include_diagnostic_cohort)
    snapshot_ids = set(str(item) for item in
                       (snapshot.get("trainingOutcomeIds")
                        or snapshot.get("outcomeIds") or []))
    expected_ids = set(str(item) for item in
                       block.get("trainingOutcomeIdsExpected") or [])
    if expected_ids:
        if snapshot_ids != expected_ids:
            missing = sorted(expected_ids - snapshot_ids)
            extra = sorted(snapshot_ids - expected_ids)
            raise DirectOOFError(
                "training_label_snapshot_mismatch",
                f"block {block['blockId']} snapshot membership disagrees with "
                "corrected fit manifest",
                missingOutcomeIds=missing[:10], extraOutcomeIds=extra[:10],
                snapshotSha256=snapshot.get("snapshotSha256"))
    base_ids = set(str(item) for item in
                   block.get("baseTrainingOutcomeIds") or [])
    if base_ids and not snapshot_ids.issubset(base_ids):
        raise DirectOOFError(
            "training_membership_expansion",
            f"block {block['blockId']} restricted snapshot adds outcomes not in "
            "the corrected split block")
    training_cases, excluded = _derive_training_cases(
        cases, snapshot_ids, block["fitCutoff"],
        require_authoritative=require_authoritative)
    case_hash = replay.canonical_sha256(sorted(
        str(case["caseId"]) for case in training_cases))
    expected_case_hash = block.get("trainingCaseHashExpected")
    if expected_case_hash and case_hash != expected_case_hash and \
            not block.get("trainingSplitNames"):
        raise DirectOOFError(
            "training_case_membership_mismatch",
            f"block {block['blockId']} derived training case membership "
            "disagrees with corrected manifest",
            expected=expected_case_hash, got=case_hash)
    outcome_lookup = snapshot.get("outcomes") or {}
    missing_outcomes = sorted(
        snapshot_ids - set(str(oid) for oid in outcome_lookup))
    if missing_outcomes:
        # Fall back to outcomes dict only when the snapshot is the fallback
        # outcome-based snapshot; otherwise fail closed.
        if snapshot.get("source") == (
                "outcomes_revisionKnownFrom_fallback_no_revision_store"):
            outcome_lookup = {
                str(oid): outcomes[oid] for oid in snapshot_ids
                if oid in outcomes}
            missing_outcomes = sorted(
                snapshot_ids - set(str(oid) for oid in outcome_lookup))
        if missing_outcomes:
            raise DirectOOFError(
                "missing_training_label_outcomes",
                f"block {block['blockId']} snapshot lacks outcome bodies for "
                "training labels",
                missingOutcomeIds=missing_outcomes[:10])
    # Normalize keys as strings.
    training_outcomes = {str(oid): outcome
                         for oid, outcome in outcome_lookup.items()
                         if str(oid) in snapshot_ids}
    x_selected = md._select_feature_matrix(cases, feature_matrix)
    case_index = {str(case["caseId"]): idx for idx, case in enumerate(cases)}
    train_slice = np.asarray(
        [x_selected[case_index[str(case["caseId"])]] for case in training_cases],
        dtype=np.float32) if training_cases else np.empty(
            (0, len(md.FEATURE_INDICES)), dtype=np.float32)
    return {
        "snapshot": snapshot,
        "snapshotIds": snapshot_ids,
        "trainingCases": training_cases,
        "trainingOutcomes": training_outcomes,
        "trainingCaseIdsSha256": case_hash,
        "trainingExclusionCounts": excluded,
        "xSelected": x_selected,
        "caseIndex": case_index,
        "trainingFeatureMatrix": train_slice,
    }


def latest_information_cutoff_before_origin(origin, *, label="information cutoff"):
    """Latest resolved information cutoff strictly before an evaluated origin.

    The exact cutoff is the final microsecond before the canonical UTC origin
    and is resolved through the shared ``replay.resolve_cutoff`` contract so
    label availability at exact equality with the origin is never eligible.
    """
    origin_iso = replay.canonical_origin(origin)
    origin_dt = replay.parse_timestamp(origin_iso)
    cutoff_dt = origin_dt - timedelta(microseconds=1)
    resolved = replay.resolve_cutoff(cutoff_dt.isoformat(), label=label)
    if replay.parse_timestamp(resolved["boundary"]) >= origin_dt:
        raise DirectOOFError(
            "invalid_information_cutoff",
            f"{label} could not be resolved strictly before origin {origin_iso}")
    return {
        "value": resolved["value"],
        "boundary": resolved["boundary"],
        "semantics": resolved["semantics"],
        "dateOnly": bool(resolved["dateOnly"]),
        "latestIncludedDate": resolved["latestIncludedDate"],
        "latestAllowedInputAvailability":
            resolved["latestAllowedInputAvailability"],
        "source": "latest_allowable_information_cutoff_before_earliest_origin",
        "evaluatedOrigin": origin_iso,
        "strictlyBeforeOrigin": True,
    }


def _normalize_completion_check(raw, *, as_of=None, source=None):
    base = {
        "checked": False,
        "present": False,
        "verifiedFinal": None,
        "blocksScoring": False,
        "reason": None,
        "finalKnownFrom": None,
        "finalSource": None,
        "finalRevision": None,
        "coverageStatus": None,
        "playerCoverage": None,
        "legacy": None,
        "knownAtCutoff": None,
        "futureKnown": None,
        "completionSource": source,
        "asOf": as_of,
    }
    if raw is None:
        return base
    if isinstance(raw, bool):
        base.update({
            "checked": True,
            "present": True,
            "verifiedFinal": bool(raw),
            "blocksScoring": not bool(raw),
            "reason": None if raw else "FINAL_COMPLETION_NOT_VERIFIED",
        })
        return base
    if isinstance(raw, dict):
        result = dict(base)
        result.update(copy.deepcopy(raw))
        blocks = bool(result.get("blocksScoring"))
        checked = bool(result.get("checked", True))
        present = bool(result.get("present", True))
        verified = result.get("verifiedFinal")
        legacy = result.get("legacy")
        if (not blocks and checked and present
                and verified is False and not legacy):
            blocks = True
        result["checked"] = checked
        result["present"] = present
        result["blocksScoring"] = blocks
        if result.get("reason") is None and blocks:
            result["reason"] = "FINAL_COMPLETION_NOT_VERIFIED"
        result["completionSource"] = result.get("completionSource") or source
        result["asOf"] = result.get("asOf") or as_of
        return result
    base.update({
        "checked": False,
        "reason": "INVALID_COMPLETION_CHECK_RESULT",
        "completionSource": source,
    })
    return base


def _run_completion_check(completion_check, game_id, player_id, as_of):
    if completion_check is None:
        return _normalize_completion_check(
            None, as_of=as_of, source="no_completion_check_supplied")
    if not callable(completion_check):
        return _normalize_completion_check(
            None, as_of=as_of, source="invalid_completion_check")
    try:
        try:
            raw = completion_check(game_id, player_id, as_of)
        except TypeError:
            raw = completion_check(game_id, player_id)
    except Exception as error:  # pragma: no cover - defensive
        return _normalize_completion_check(
            {"checked": False,
             "reason": f"COMPLETION_CHECK_ERROR:{type(error).__name__}"},
            as_of=as_of, source="supplied_completion_check")
    return _normalize_completion_check(
        raw, as_of=as_of, source="supplied_completion_check")


def _label_resolution_result(record, *, cutoff_meta, **overrides):
    result = {
        "labelContractVersion": EARLIER_LABEL_CUTOFF_CONTRACT_VERSION,
        "eligible": False,
        "reason": None,
        "reasonDetail": None,
        "caseId": str(record.get("caseId") or ""),
        "outcomeId": str(record.get("outcomeId") or ""),
        "gameId": str(record.get("gameId") or ""),
        "playerId": str(record.get("playerId") or ""),
        "targetDate": str(record.get("targetDate") or "")[:10],
        "origin": (replay.canonical_origin(record.get("origin"))
                   if record.get("origin") not in (None, "") else None),
        "scoringVersion": record.get("scoringVersion"),
        "informationCutoff": cutoff_meta["value"],
        "informationCutoffBoundary": cutoff_meta["boundary"],
        "informationCutoffSemantics": cutoff_meta["semantics"],
        "informationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
        "informationCutoffSource": cutoff_meta.get("source"),
        "latestAllowedInputAvailability":
            cutoff_meta["latestAllowedInputAvailability"],
        "labelStatus": "unavailable",
        "labelEligibility": "unavailable",
        "labelAuthority": "unavailable",
        "authoritative": False,
        "diagnosticOnly": True,
        "labelRevisionId": None,
        "labelRevisionHash": None,
        "labelRevisionSource": None,
        "labelAvailableAt": None,
        "labelKnownUntil": None,
        "labelValue": None,
        "resultState": None,
        "gradeAvailability": None,
        "scoringEvidenceStatus": None,
        "scoringReason": None,
        "reasons": [],
        "completionCheck": _normalize_completion_check(
            None, as_of=cutoff_meta["latestAllowedInputAvailability"],
            source="not_run"),
        "revisionResolution": {
            "status": "missing_final",
            "selectedRevisionId": None,
            "selectedRevisionHash": None,
            "selectionBasis": "none",
            "labelAvailableAt": None,
            "labelKnownUntil": None,
            "candidateCount": 0,
            "eligibleRevisionIds": [],
            "excludedFutureRevisionIds": [],
            "excludedSupersededRevisionIds": [],
            "excludedNonAuthoritativeRevisionIds": [],
            "diagnosticCandidateRevisionIds": [],
            "laterCorrectionExcluded": False,
            "preservesEarlierRevision": False,
            "cutoff": cutoff_meta["value"],
            "cutoffBoundary": cutoff_meta["boundary"],
            "cutoffSemantics": cutoff_meta["semantics"],
        },
        "revisionResolutionStatus": "missing_final",
        "laterCorrectionExcluded": False,
        "preservesEarlierRevision": False,
        "excludedFutureRevisionIds": [],
        "excludedSupersededRevisionIds": [],
    }
    result.update(overrides)
    return result


def resolve_earlier_label_for_cutoff(
        record, *, cutoff, revision_store, scoring_weights,
        completion_check=None, evaluated_origin=None, league=None,
        season=None):
    """Resolve the actual earlier outcome revision known by ``cutoff``.

    Uses the frozen frozen ``OutcomeRevisionStore`` as-of resolver and the
    shared A17b/C09/C10a scoring-evidence classifier.  A later correction that
    was unknown at the cutoff never substitutes its score; a retained earlier
    revision is used when eligible, otherwise the label is explicitly
    unavailable with its reason.  Current outcome maps are never consulted.
    """
    if not isinstance(record, dict):
        raise ValueError("label resolution record must be a dict")
    cutoff_meta = replay.resolve_cutoff(cutoff, label="information cutoff")
    cutoff_meta = {
        "value": cutoff_meta["value"],
        "boundary": cutoff_meta["boundary"],
        "semantics": cutoff_meta["semantics"],
        "dateOnly": bool(cutoff_meta["dateOnly"]),
        "latestIncludedDate": cutoff_meta["latestIncludedDate"],
        "latestAllowedInputAvailability":
            cutoff_meta["latestAllowedInputAvailability"],
        "source": "caller_supplied_information_cutoff",
    }
    if evaluated_origin not in (None, ""):
        origin_iso = replay.canonical_origin(evaluated_origin)
        if replay.parse_timestamp(cutoff_meta["boundary"]) >= \
                replay.parse_timestamp(origin_iso):
            raise DirectOOFError(
                "information_cutoff_not_before_origin",
                f"information cutoff {cutoff_meta['value']} is not strictly "
                f"before evaluated origin {origin_iso}")
        cutoff_meta["evaluatedOrigin"] = origin_iso
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = _scoring_version(weights)
    case_id = str(record.get("caseId") or "").strip()
    outcome_id = str(record.get("outcomeId") or "").strip()
    target_day = str(record.get("targetDate") or "")[:10]
    game_id = str(record.get("gameId") or "").strip()
    player_id = str(record.get("playerId") or "").strip()
    if "|" in outcome_id and (not game_id or not player_id or not target_day):
        parts = outcome_id.split("|")
        if len(parts) == 3:
            target_day = target_day or parts[0][:10]
            game_id = game_id or parts[1]
            player_id = player_id or parts[2]
    base_record = {
        "caseId": case_id,
        "outcomeId": outcome_id,
        "gameId": game_id,
        "playerId": player_id,
        "targetDate": target_day,
        "origin": record.get("origin"),
        "scoringVersion": record.get("scoringVersion") or scoring_version,
    }
    if not (case_id and outcome_id and target_day and game_id and player_id):
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="incomplete_case_identity",
            labelEligibility="unavailable_missing_identity")
    origin_raw = record.get("origin")
    if origin_raw in (None, ""):
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="missing_prediction_origin",
            labelEligibility="unavailable_missing_identity")
    try:
        origin_iso = replay.canonical_origin(origin_raw)
        identity = replay.canonical_identity(
            origin=origin_iso, target_date=target_day,
            game_id=game_id, player_id=player_id)
    except (TypeError, ValueError) as error:
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="invalid_case_identity",
            reasonDetail=str(error),
            labelEligibility="unavailable_missing_identity")
    if identity["caseId"] != case_id or identity["outcomeId"] != outcome_id:
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="canonical_case_identity_mismatch",
            labelEligibility="unavailable_missing_identity")
    base_record.update({
        "origin": origin_iso,
        "scoringVersion": scoring_version,
        "scoringWeights": weights,
    })
    if revision_store is None or not hasattr(revision_store, "resolve_as_of"):
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="missing_frozen_revision_store",
            reasonDetail=(
                "current outcome map cannot establish earlier label revision "
                "availability"),
            labelEligibility="unavailable_missing_revision_store")
    try:
        resolved = revision_store.resolve_as_of(
            game_id, player_id, target_day, cutoff_meta["value"],
            league=league if league is not None else record.get("league"),
            season=season if season is not None else record.get("season"),
            require_authoritative=True, include_diagnostic=False)
    except TypeError:
        try:
            resolved = revision_store.resolve_as_of(
                game_id, player_id, target_day, cutoff_meta["value"],
                require_authoritative=True, include_diagnostic=False)
        except TypeError:
            resolved = revision_store.resolve_as_of(
                game_id, player_id, target_day, cutoff_meta["value"])
    if not isinstance(resolved, dict):
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="invalid_revision_resolution",
            labelEligibility="unavailable_invalid_resolution")
    future_ids = sorted({str(item) for item in (
        resolved.get("excludedFutureRevisionIds") or []) if item is not None})
    superseded_ids = sorted({str(item) for item in (
        resolved.get("excludedSupersededRevisionIds") or []) if item is not None})
    non_authoritative_ids = sorted({str(item) for item in (
        resolved.get("excludedNonAuthoritativeRevisionIds") or []) if item is not None})
    diagnostic_ids = sorted({str(item) for item in (
        resolved.get("diagnosticCandidateRevisionIds") or []) if item is not None})
    later_correction_excluded = bool(resolved.get("laterCorrectionExcluded"))
    revision_resolution = {
        "status": resolved.get("status"),
        "selectedRevisionId": None,
        "selectedRevisionHash": None,
        "selectedRevisionSource": None,
        "selectionBasis": resolved.get("selectionBasis") or "none",
        "labelAvailableAt": None,
        "labelKnownUntil": None,
        "candidateCount": int(resolved.get("candidateCount") or 0),
        "eligibleRevisionIds": sorted({str(item) for item in (
            resolved.get("eligibleRevisionIds") or []) if item is not None}),
        "excludedFutureRevisionIds": future_ids,
        "excludedSupersededRevisionIds": superseded_ids,
        "excludedNonAuthoritativeRevisionIds": non_authoritative_ids,
        "diagnosticCandidateRevisionIds": diagnostic_ids,
        "laterCorrectionExcluded": later_correction_excluded,
        "preservesEarlierRevision": False,
        "cutoff": cutoff_meta["value"],
        "cutoffBoundary": cutoff_meta["boundary"],
        "cutoffSemantics": cutoff_meta["semantics"],
    }
    completion = _run_completion_check(
        completion_check, game_id, player_id,
        cutoff_meta["latestAllowedInputAvailability"])
    if resolved.get("status") != "resolved" or not resolved.get("outcome"):
        if future_ids and not superseded_ids:
            reason = "label_known_after_information_cutoff"
            eligibility = "future_after_fit_cutoff"
            resolution_status = "future_unknown"
        elif superseded_ids or later_correction_excluded:
            reason = "earlier_revision_expired_unavailable"
            eligibility = "unavailable_expired_revision"
            resolution_status = "expired_unavailable"
        elif non_authoritative_ids or diagnostic_ids or \
                resolved.get("status") == "no_authoritative_revision_known_at_cutoff":
            reason = "missing_label_timestamp_or_source_proof"
            eligibility = "unavailable_legacy_blank"
            resolution_status = "legacy_blank_not_eligible"
        else:
            reason = "missing_outcome_revision_at_cutoff"
            eligibility = "unavailable_missing_final"
            resolution_status = "missing_final"
        revision_resolution["status"] = resolution_status
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason=reason,
            labelStatus="unavailable",
            labelEligibility=eligibility,
            labelAuthority="unavailable",
            completionCheck=completion,
            revisionResolution=revision_resolution,
            revisionResolutionStatus=resolution_status,
            laterCorrectionExcluded=later_correction_excluded,
            preservesEarlierRevision=False,
            excludedFutureRevisionIds=future_ids,
            excludedSupersededRevisionIds=superseded_ids,
            labelRevisionId=(
                (resolved.get("selectedRevision") or {}).get("revisionId")),
            labelAvailableAt=(
                (resolved.get("selectedRevision") or {}).get("availableAt")))
    outcome = resolved["outcome"]
    selected_summary = resolved.get("selectedRevision") or {}
    provenance = outcome.get("revisionProvenance") or {}
    revision_id = outcome.get("revisionId") or selected_summary.get("revisionId")
    revision_hash = provenance.get("bodySha256") or selected_summary.get("bodySha256")
    revision_source = (outcome.get("revisionSource")
                       or selected_summary.get("source")
                       or provenance.get("source"))
    available_raw = (outcome.get("revisionAvailableAt")
                     or provenance.get("availableAt")
                     or selected_summary.get("availableAt"))
    available_date_only = bool(provenance.get("dateOnly")) or (
        available_raw not in (None, "")
        and replay._is_date_only_cutoff(available_raw))
    evidence_quality = provenance.get("evidenceQuality")
    authoritative_outcome = bool(
        outcome.get("authoritative") is True
        and resolved.get("authoritative") is True
        and outcome.get("diagnosticOnly") is not True
        and resolved.get("diagnosticOnly") is not True
        and outcome.get("revisionKnownFrom") not in (None, ""))
    recorded_observation = bool(
        not available_date_only and evidence_quality == "recorded_observation"
        and available_raw not in (None, ""))
    known_until_raw = selected_summary.get("knownUntil") or outcome.get("revisionKnownUntil")
    revision_resolution.update({
        "selectedRevisionId": revision_id,
        "selectedRevisionHash": revision_hash,
        "selectedRevisionSource": revision_source,
        "selectionBasis": resolved.get("selectionBasis") or "none",
        "labelAvailableAt": available_raw,
        "labelKnownUntil": known_until_raw,
    })
    if not (revision_id and revision_hash and revision_source
            and available_raw not in (None, "") and recorded_observation
            and authoritative_outcome):
        revision_resolution["status"] = "legacy_blank_not_eligible"
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="missing_label_timestamp_or_source_proof",
            reasonDetail=(
                "label revision lacks recorded observation timestamp/source "
                "or is diagnostic/date-only"),
            labelStatus="unavailable",
            labelEligibility="unavailable_legacy_blank",
            labelAuthority="unavailable_legacy",
            completionCheck=completion,
            revisionResolution=revision_resolution,
            revisionResolutionStatus="legacy_blank_not_eligible",
            laterCorrectionExcluded=later_correction_excluded,
            preservesEarlierRevision=False,
            excludedFutureRevisionIds=future_ids,
            excludedSupersededRevisionIds=superseded_ids)
    available_iso = replay.canonical_timestamp(
        available_raw, label="labelAvailableAt")
    allowed_dt = replay.parse_timestamp(
        cutoff_meta["latestAllowedInputAvailability"])
    if replay.parse_timestamp(available_iso) > allowed_dt:
        revision_resolution["status"] = "future_unknown"
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="label_available_after_information_cutoff",
            labelEligibility="future_after_fit_cutoff",
            labelStatus="unavailable",
            labelAuthority="unavailable_future",
            completionCheck=completion,
            revisionResolution=revision_resolution,
            revisionResolutionStatus="future_unknown",
            laterCorrectionExcluded=True,
            preservesEarlierRevision=False,
            excludedFutureRevisionIds=sorted(set(future_ids) | {str(revision_id)}),
            excludedSupersededRevisionIds=superseded_ids)
    if cutoff_meta.get("evaluatedOrigin") not in (None, ""):
        if replay.parse_timestamp(available_iso) >= replay.parse_timestamp(
                cutoff_meta["evaluatedOrigin"]):
            return _label_resolution_result(
                base_record, cutoff_meta=cutoff_meta,
                reason="label_available_at_or_after_evaluated_origin",
                labelEligibility="future_after_fit_cutoff",
                labelStatus="unavailable",
                labelAuthority="unavailable_future",
                completionCheck=completion,
                revisionResolution=revision_resolution,
                revisionResolutionStatus="future_unknown",
                laterCorrectionExcluded=True,
                preservesEarlierRevision=False,
                excludedFutureRevisionIds=sorted(set(future_ids) | {str(revision_id)}),
                excludedSupersededRevisionIds=superseded_ids)
    known_until_iso = None
    if known_until_raw not in (None, ""):
        known_until_iso = replay.canonical_timestamp(
            known_until_raw, label="labelKnownUntil")
        if replay.parse_timestamp(known_until_iso) <= allowed_dt:
            return _label_resolution_result(
                base_record, cutoff_meta=cutoff_meta,
                reason="selected_revision_superseded_at_cutoff",
                labelEligibility="unavailable_expired_revision",
                labelStatus="unavailable",
                labelAuthority="unavailable_expired",
                completionCheck=completion,
                revisionResolution=revision_resolution,
                revisionResolutionStatus="expired_unavailable",
                laterCorrectionExcluded=later_correction_excluded,
                preservesEarlierRevision=False,
                excludedFutureRevisionIds=future_ids,
                excludedSupersededRevisionIds=superseded_ids)
    classification = grading_evidence.ml_outcome_classification(outcome, weights)
    summary = grading_evidence.evidence_summary(classification)
    result_state = summary.get("resultState")
    scoring_status = summary.get("scoringEvidenceStatus")
    provisional = bool(
        grading_evidence.is_provisional_played(classification)
        or scoring_status == "provisional_unverified_discipline")
    authoritative_played = grading_evidence.is_authoritative_played(classification)
    common = {
        "labelRevisionId": revision_id,
        "labelRevisionHash": revision_hash,
        "labelRevisionSource": revision_source,
        "labelAvailableAt": available_iso,
        "labelKnownUntil": known_until_iso,
        "resultState": result_state,
        "gradeAvailability": summary.get("gradeAvailability"),
        "scoringEvidenceStatus": scoring_status,
        "scoringReason": summary.get("scoringReason"),
        "reasons": list(summary.get("reasons") or []),
        "completionCheck": completion,
        "revisionResolution": revision_resolution,
        "revisionResolutionStatus": "resolved",
        "laterCorrectionExcluded": later_correction_excluded,
        "preservesEarlierRevision": bool(
            later_correction_excluded and revision_id not in future_ids),
        "excludedFutureRevisionIds": future_ids,
        "excludedSupersededRevisionIds": superseded_ids,
    }
    if completion.get("blocksScoring"):
        reason = completion.get("reason") or "FINAL_COMPLETION_PENDING"
        revision_resolution["preservesEarlierRevision"] = bool(
            later_correction_excluded)
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason=reason,
            labelStatus="pending",
            labelEligibility="pending_final_completion",
            labelAuthority="pending",
            **common)
    if result_state == "verified_dnp":
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="EXCLUDED_NONAPPEARANCE",
            labelStatus="excluded_nonappearance",
            labelEligibility="excluded_nonappearance",
            labelAuthority="excluded",
            **common)
    if provisional:
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason=summary.get("scoringReason")
            or "PROVISIONAL_UNVERIFIED_DISCIPLINE_SCORING",
            labelStatus="provisional",
            labelEligibility="provisional_diagnostic",
            labelAuthority="provisional_diagnostic_only",
            **common)
    if not authoritative_played:
        reason = (summary.get("scoringReason")
                  or (summary.get("reasons") or ["SCORING_EVIDENCE_UNAVAILABLE"])[0])
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason=reason,
            labelStatus="unavailable",
            labelEligibility="unavailable_scoring_evidence",
            labelAuthority="unavailable_scoring",
            **common)
    value = summary.get("authoritativeFpts")
    if value is None or not math.isfinite(float(value)):
        return _label_resolution_result(
            base_record, cutoff_meta=cutoff_meta,
            reason="AUTHORITATIVE_FPTS_UNAVAILABLE",
            labelStatus="unavailable",
            labelEligibility="unavailable_scoring_evidence",
            labelAuthority="unavailable",
            **common)
    revision_resolution["preservesEarlierRevision"] = bool(
        later_correction_excluded)
    return _label_resolution_result(
        base_record, cutoff_meta=cutoff_meta,
        eligible=True,
        reason=None,
        labelStatus="authoritative",
        labelEligibility="authoritative",
        labelAuthority="authoritative",
        authoritative=True,
        diagnosticOnly=False,
        labelValue=float(value),
        **common)


def _block_cutoff_metadata(block):
    cohort = block["cohortEntries"]
    earliest_origin = min(
        (replay.canonical_origin(item["case"]["origin"]) for item in cohort),
        key=replay.parse_timestamp)
    earliest_day = date.fromisoformat(str(earliest_origin)[:10])
    allowed_days = earliest_day - timedelta(days=1)
    origin_dt = replay.parse_timestamp(earliest_origin)
    while True:
        boundary = replay.resolve_cutoff(
            allowed_days.isoformat(), label="earlier block allowed date")["boundary"]
        if replay.parse_timestamp(boundary) < origin_dt:
            break
        allowed_days -= timedelta(days=1)
    cutoff_meta = latest_information_cutoff_before_origin(
        earliest_origin, label="earlier block information cutoff")
    return {
        "earliestOrigin": earliest_origin,
        "earliestDay": earliest_day.isoformat(),
        "allowedThroughDate": allowed_days.isoformat(),
        "cutoff": cutoff_meta,
    }


def _compact_excluded_label_record(record, resolution):
    return {
        "fold": int(record.get("fold", -1) or -1),
        "caseId": str(record.get("caseId", "")),
        "outcomeId": str(record.get("outcomeId", "")),
        "targetDate": str(record.get("targetDate", ""))[:10],
        "origin": record.get("origin"),
        "reason": resolution.get("reason"),
        "labelStatus": resolution.get("labelStatus"),
        "labelEligibility": resolution.get("labelEligibility"),
        "labelRevisionId": resolution.get("labelRevisionId"),
        "labelAvailableAt": resolution.get("labelAvailableAt"),
        "revisionResolutionStatus": resolution.get("revisionResolutionStatus"),
        "laterCorrectionExcluded": bool(
            resolution.get("laterCorrectionExcluded")),
        "preservesEarlierRevision": bool(
            resolution.get("preservesEarlierRevision")),
        "excludedFutureRevisionIds": list(
            resolution.get("excludedFutureRevisionIds") or []),
        "excludedSupersededRevisionIds": list(
            resolution.get("excludedSupersededRevisionIds") or []),
    }


def _excluded_label_summary(excluded_records):
    counts = Counter()
    for item in excluded_records:
        counts[str(item.get("reason") or "unknown")] += 1
    return dict(sorted(counts.items()))


def _normalize_prediction_weights(records):
    procedures = []
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[str(record["outcomeId"])].append(index)
    normalized_outcome_count = 0
    for outcome_id in sorted(groups):
        indices = groups[outcome_id]
        total = float(sum(float(records[i]["weight"]) for i in indices))
        if not math.isfinite(total) or total <= 0.0:
            raise DirectOOFError(
                "invalid_normalized_weight_sum",
                f"outcome {outcome_id!r} has nonpositive weight sum {total}")
        for i in indices:
            original = float(records[i]["weight"])
            records[i]["weight"] = original / total
            records[i]["weightNormalizedFrom"] = original
        if len(indices) > 1:
            normalized_outcome_count += 1
        procedures.append({
            "outcomeId": outcome_id,
            "recordCount": len(indices),
            "originalWeightSum": total,
            "normalizedWeightSum": 1.0,
        })
    return {
        "rule": "per_outcome_repeated_origin_weights_normalized_after_label_filtering",
        "groupCount": len(groups),
        "repeatedOriginOutcomeCount": normalized_outcome_count,
        "groups": procedures,
    }


def _compact_label_evidence(record, resolution):
    return {
        "caseId": str(record["caseId"]),
        "outcomeId": str(record["outcomeId"]),
        "gameId": str(record.get("gameId", "")),
        "playerId": str(record.get("playerId", "")),
        "fold": int(record["fold"]),
        "targetDate": str(record["targetDate"])[:10],
        "origin": replay.canonical_origin(record["origin"]),
        "weight": float(record["weight"]),
        "labelValue": float(resolution["labelValue"]),
        "labelRevisionId": resolution["labelRevisionId"],
        "labelRevisionHash": resolution["labelRevisionHash"],
        "labelRevisionSource": resolution["labelRevisionSource"],
        "labelAvailableAt": resolution["labelAvailableAt"],
        "labelKnownUntil": resolution.get("labelKnownUntil"),
        "labelStatus": resolution["labelStatus"],
        "labelEligibility": resolution["labelEligibility"],
        "labelAuthority": resolution["labelAuthority"],
        "labelResolutionCutoff": resolution["informationCutoff"],
        "selectionBasis": (resolution.get("revisionResolution") or {}).get(
            "selectionBasis"),
        "laterCorrectionExcluded": bool(
            resolution.get("laterCorrectionExcluded")),
        "preservesEarlierRevision": bool(
            resolution.get("preservesEarlierRevision")),
        "excludedFutureRevisionIds": list(
            resolution.get("excludedFutureRevisionIds") or []),
        "excludedSupersededRevisionIds": list(
            resolution.get("excludedSupersededRevisionIds") or []),
    }


def _tuning_predictions_hash(prediction_records, quantile_predictions,
                             tuning_quantiles):
    rows = []
    quantile_labels = [str(float(q)) for q in tuning_quantiles]
    for index, record in enumerate(prediction_records):
        rows.append({
            "caseId": str(record["caseId"]),
            "outcomeId": str(record["outcomeId"]),
            "fold": int(record["fold"]),
            "origin": replay.canonical_origin(record["origin"]),
            "rawQuantiles": [
                float(np.asarray(quantile_predictions[label])[index])
                for label in quantile_labels],
        })
    return replay.canonical_sha256({
        "quantileGrid": [float(q) for q in tuning_quantiles],
        "predictions": rows,
    })


def _tuning_config_list(base_overrides, tuning_grid):
    configs = []
    seen = set()
    for item in tuning_grid:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("tuning grid entries must be (leaves, min_samples_leaf)")
        leaves, min_leaf = int(item[0]), int(item[1])
        if (leaves, min_leaf) in seen:
            raise ValueError("duplicate tuning config")
        seen.add((leaves, min_leaf))
        overrides = {
            "learning_rate": md.DEFAULT_LEARNING_RATE,
            "max_iter": md.DEFAULT_MAX_ITER,
            "l2_regularization": md.DEFAULT_L2_REGULARIZATION,
            "early_stopping": False,
            "random_state": md.FIT_RANDOM_SEED,
        }
        overrides.update(dict(base_overrides or {}))
        overrides["max_leaf_nodes"] = leaves
        overrides["min_samples_leaf"] = min_leaf
        configs.append(md.normalize_model_config(overrides))
    return configs


def _tuning_prediction_dataset(block, prepared, weights, scoring_version):
    """Select prediction-eligible cases without consulting any label/outcome."""
    counts = Counter()
    selected_cases = []
    rows = []
    case_weights = []
    x_selected = prepared["xSelected"]
    case_index = prepared["caseIndex"]
    for item in block["cohortEntries"]:
        case = item["case"]
        counts["inputCases"] += 1
        if md._is_status_override(case):
            counts["status_override"] += 1
            continue
        case_scoring_version = case.get("scoringVersion")
        if case_scoring_version not in (None, "") and \
                str(case_scoring_version) != scoring_version:
            counts["scoring_version_mismatch"] += 1
            continue
        case_feature_version = case.get("featureVersion")
        if case_feature_version not in (None, "") and \
                str(case_feature_version) != mf.FEATURE_VERSION:
            counts["feature_version_mismatch"] += 1
            continue
        case_id = str(case["caseId"])
        x_row = x_selected[case_index[case_id]]
        row, info = md._row_from_selected_matrix(case, x_row)
        if row is None:
            counts[str(info)] += 1
            continue
        weight = md._finite_float(case.get("caseWeight", 1.0))
        if weight is None or weight < 0.0:
            raise ValueError("validation caseWeight must be finite and nonnegative")
        if weight == 0.0:
            counts["zero_case_weight"] += 1
            continue
        selected_cases.append(case)
        rows.append(row)
        case_weights.append(float(weight))
    if rows:
        x_matrix = np.asarray(rows, dtype=np.float32)
        w_case = np.asarray(case_weights, dtype=np.float64)
    else:
        x_matrix = np.empty((0, len(md.FEATURE_INDICES)), dtype=np.float32)
        w_case = np.empty(0, dtype=np.float64)
    prediction_records = [{
        "fold": int(block["fold"]),
        "caseId": str(case["caseId"]),
        "outcomeId": str(case["outcomeId"]),
        "gameId": str(case.get("gameId")),
        "playerId": str(case.get("playerId")),
        "targetDate": str(case.get("targetDate"))[:10],
        "origin": replay.canonical_origin(case.get("origin")),
        "weight": float(case_weights[index]),
    } for index, case in enumerate(selected_cases)]
    return {
        "cases": selected_cases,
        "x": x_matrix,
        "weights": w_case,
        "predictionRecords": prediction_records,
        "counts": {
            **dict(sorted(counts.items())),
            "predictionEligibleCases": len(selected_cases),
            "distinctPredictionOutcomes": len({
                record["outcomeId"] for record in prediction_records}),
            "weightSum": float(w_case.sum()) if len(w_case) else 0.0,
        },
    }


def _build_producing_fit_identity(
        manifest, *, model_config, weights, scoring_version, evidence_kind,
        fold, block_id, prediction_records, predictions_content_sha256,
        prediction_set_id, prediction_contract_version, tuning_quantiles=None,
        training_membership=None, model_state_sha256=None, native_artifact=(
            "in_process_direct_fold_model_not_saved_artifact")):
    """Attach exact producing fit evidence to one prediction set (D19)."""
    if not isinstance(manifest, dict):
        raise DirectOOFError(
            "missing_producing_fit_manifest",
            "producing fit manifest is required for prediction evidence")
    if not isinstance(model_config, dict):
        raise DirectOOFError(
            "missing_producing_fit_config",
            "producing fit model configuration is required for prediction evidence")
    weights_sha = md.canonical_scoring_weights_sha256(dict(weights))
    manifest_sha = replay.canonical_sha256(manifest)
    training_ids = sorted(str(item) for item in (
        manifest.get("trainingOutcomeIds") or []))
    producer = {
        "producerFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
        "fitManifestVersion": manifest.get("fitManifestVersion"),
        "fitInformationCutoff": manifest.get("fitInformationCutoff"),
        "fitInformationCutoffBoundary": manifest.get(
            "fitInformationCutoffBoundary"),
        "fitInformationCutoffSemantics": manifest.get(
            "fitInformationCutoffSemantics"),
        "fitInformationCutoffDateOnly": bool(
            manifest.get("fitInformationCutoffDateOnly")),
        "fitInformationCutoffLatestIncludedDate": manifest.get(
            "fitInformationCutoffLatestIncludedDate"),
        "maxInputAvailability": manifest.get("maxInputAvailability"),
        "maxInputAvailabilitySource": manifest.get(
            "maxInputAvailabilitySource"),
        "maxInputAvailabilityEvidenceQuality": manifest.get(
            "maxInputAvailabilityEvidenceQuality"),
        "trainingOutcomeIdsSha256": replay.canonical_sha256(training_ids),
        "trainingOutcomeCount": len(training_ids),
        "trainingOutcomeDateRange": copy.deepcopy(
            manifest.get("trainingOutcomeDateRange") or
            {"from": None, "to": None}),
        "inputsSha256": replay.canonical_sha256(
            manifest.get("inputs") or []),
        "executionTimestamp": manifest.get("executionTimestamp"),
        "fitType": manifest.get("fitType"),
        "retrospective": manifest.get("retrospective"),
        "authoritative": bool(manifest.get("authoritative")),
        "candidateId": md.CANDIDATE_ID,
        "candidateVersion": md.CANDIDATE_VERSION,
        "modelVersion": manifest.get("modelVersion"),
        "preprocessingVersion": manifest.get("preprocessingVersion"),
        "featureVersion": (manifest.get("featureVersion")
                           or mf.FEATURE_VERSION),
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": md.EXPECTED_FEATURE_COLUMNS_SHA256,
        "scoringVersion": str(scoring_version),
        "scoringWeightsSha256": weights_sha,
        "modelConfigSha256": replay.canonical_sha256(model_config),
        "evidenceKind": str(evidence_kind),
        "fold": int(fold) if fold is not None else None,
        "blockId": block_id,
    }
    if model_state_sha256 not in (None, ""):
        producer["modelStateSha256"] = str(model_state_sha256)
    if isinstance(training_membership, dict):
        for key in ("trainingCaseIdsSha256", "trainingCaseCount",
                    "snapshotSha256", "snapshotOutcomeIdsSha256",
                    "snapshotOutcomeCount"):
            if training_membership.get(key) is not None:
                producer[key] = copy.deepcopy(training_membership[key])
    producer_sha = replay.canonical_sha256(producer)
    records = list(prediction_records or [])
    case_ids_sha = replay.canonical_sha256(
        sorted(str(record["caseId"]) for record in records))
    outcome_ids_sha = replay.canonical_sha256(sorted({
        str(record["outcomeId"]) for record in records}))
    record_identity_sha = md.prediction_records_sha256(records)
    identity = {
        "producerFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
        "predictionContractVersion": prediction_contract_version,
        "predictionBasis": PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "candidateId": md.CANDIDATE_ID,
        "candidateVersion": md.CANDIDATE_VERSION,
        "directOOFPackageVersion": DIRECT_OOF_PACKAGE_VERSION,
        "nativeArtifact": native_artifact,
        "fold": int(fold) if fold is not None else None,
        "blockId": block_id,
        "producerFitId": f"direct-producing-fit:{producer_sha[:16]}",
        "fitId": f"direct-producing-fit:{producer_sha[:16]}",
        "producerFitManifestSha256": manifest_sha,
        "fitManifestSha256": manifest_sha,
        "producerFit": producer,
        "producerFitSha256": producer_sha,
        "fitManifestAuthoritative": bool(manifest.get("authoritative")),
        "fitAuthoritative": bool(manifest.get("authoritative")),
        "trainingCutoff": manifest.get("fitInformationCutoff"),
        "trainingCutoffBoundary": manifest.get(
            "fitInformationCutoffBoundary"),
        "trainingCutoffSemantics": manifest.get(
            "fitInformationCutoffSemantics"),
        "fitInformationCutoff": manifest.get("fitInformationCutoff"),
        "fitMaxInputAvailability": manifest.get("maxInputAvailability"),
        "fitExecutionTimestamp": manifest.get("executionTimestamp"),
        "fitFreezeTimestamp": manifest.get("executionTimestamp"),
        "config": copy.deepcopy(model_config),
        "modelConfig": copy.deepcopy(model_config),
        "modelConfigSha256": producer["modelConfigSha256"],
        "configKey": [
            int(model_config.get("max_leaf_nodes",
                                 md.DEFAULT_MAX_LEAF_NODES)),
            int(model_config.get("min_samples_leaf",
                                 md.DEFAULT_MIN_SAMPLES_LEAF)),
        ],
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": md.EXPECTED_FEATURE_COLUMNS_SHA256,
        "scoringVersion": str(scoring_version),
        "scoringWeightsSha256": weights_sha,
        "predictionCount": len(records),
        "caseIdsSha256": case_ids_sha,
        "outcomeIdsSha256": outcome_ids_sha,
        "predictionRecordsSha256": record_identity_sha,
        "predictionsContentSha256": predictions_content_sha256,
        "predictionDigest": predictions_content_sha256,
        "predictionSetSha256": predictions_content_sha256,
        "predictionSetId": prediction_set_id,
        "reconstructionExecutionTimestamp": manifest.get("executionTimestamp"),
        "trainingCaseIdsSha256": producer.get("trainingCaseIdsSha256"),
        "trainingOutcomeIdsSha256": producer["trainingOutcomeIdsSha256"],
        "snapshotSha256": producer.get("snapshotSha256"),
        "snapshotOutcomeIdsSha256": producer.get("snapshotOutcomeIdsSha256"),
    }
    if model_state_sha256 not in (None, ""):
        identity["modelStateSha256"] = str(model_state_sha256)
    if tuning_quantiles is not None:
        identity["tuningQuantiles"] = [float(q) for q in tuning_quantiles]
        identity["quantileLabels"] = [
            str(float(q)) for q in tuning_quantiles]
    return identity


def _training_membership_from_prep(prep, training_summary=None):
    snapshot = prep.get("snapshot") if isinstance(prep, dict) else {}
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    snapshot_ids = sorted(str(item) for item in (
        prep.get("snapshotIds") or [])) if isinstance(prep, dict) else []
    membership = {
        "trainingCaseIdsSha256": (
            prep.get("trainingCaseIdsSha256") if isinstance(prep, dict) else None),
        "trainingCaseCount": (
            len(prep.get("trainingCases") or [])
            if isinstance(prep, dict) else None),
        "snapshotSha256": snapshot.get("snapshotSha256"),
        "snapshotOutcomeIdsSha256": replay.canonical_sha256(snapshot_ids),
        "snapshotOutcomeCount": len(snapshot_ids),
    }
    if isinstance(training_summary, dict):
        membership["eligibleFitOutcomeIdsSha256"] = replay.canonical_sha256(
            sorted(str(item) for item in (
                training_summary.get("eligibleOutcomeIds") or [])))
    return membership


def _build_tuning_cache(blocks_earlier, prepared, outcomes, weights,
                        tuning_grid, tuning_quantiles, base_overrides,
                        progress_callback=None, evidence_kind="real",
                        require_authoritative=False,
                        execution_timestamp=None):
    """Fit each earlier fold / config / tuning quantile exactly once.

    The cache contains prediction vectors only (no actual labels or target
    outcomes).  Later blocks resolve labels at their own information cutoff.
    D19 attaches the exact producing fold/config fit evidence to every cached
    prediction set.
    """
    scoring_version = _scoring_version(weights)
    configs = _tuning_config_list(base_overrides, tuning_grid)
    if execution_timestamp in (None, ""):
        execution_timestamp = datetime.now(timezone.utc).isoformat()
    else:
        execution_timestamp = replay.canonical_timestamp(
            execution_timestamp, label="reconstructionExecutionTimestamp")
    cache = {}
    for block in blocks_earlier:
        fold = int(block["fold"])
        prep = prepared[block["blockId"]]
        training_cases = prep["trainingCases"]
        training_outcomes = prep["trainingOutcomes"]
        x_train = prep["trainingFeatureMatrix"]
        prediction_data = _tuning_prediction_dataset(
            block, prep, weights, scoring_version)
        prediction_records = prediction_data["predictionRecords"]
        prediction_counts = prediction_data["counts"]
        x_val = prediction_data["x"]
        if not prediction_records or not training_cases:
            cache[fold] = {
                "fold": fold,
                "configs": {},
                "configList": copy.deepcopy(configs),
                "predictionRecords": prediction_records,
                "predictionCounts": prediction_counts,
                "validationCounts": prediction_counts,
                "trainingReady": bool(len(training_cases)),
                "scoringVersion": scoring_version,
                "featureVersion": mf.FEATURE_VERSION,
            }
            continue
        from .ml_direct import _collect_training_arrays, _fit_one_quantile
        x_train_arr, y_train_arr, w_train_arr, training_summary = \
            _collect_training_arrays(
                training_cases, training_outcomes, scoring_weights=weights,
                feature_version=mf.FEATURE_VERSION,
                feature_matrix=x_train)
        if len(y_train_arr) == 0:
            cache[fold] = {
                "fold": fold,
                "configs": {},
                "configList": copy.deepcopy(configs),
                "predictionRecords": prediction_records,
                "predictionCounts": prediction_counts,
                "validationCounts": prediction_counts,
                "trainingReady": False,
                "trainingSummary": training_summary,
                "scoringVersion": scoring_version,
                "featureVersion": mf.FEATURE_VERSION,
            }
            continue
        training_outcome_ids_sha = replay.canonical_sha256(
            sorted(str(oid) for oid in prep["snapshotIds"]))
        eligible_training_ids = sorted(str(item) for item in (
            training_summary.get("eligibleOutcomeIds") or []))
        eligible_training_ids_sha = replay.canonical_sha256(
            eligible_training_ids)
        snapshot_sha = (prep["snapshot"].get("snapshotSha256")
                        if isinstance(prep.get("snapshot"), dict) else None)
        membership = _training_membership_from_prep(prep, training_summary)
        cutoff_meta = replay.resolve_cutoff(
            block["fitCutoff"], label=f"fold {fold} tuning producing fit cutoff")
        prediction_origin_set = {
            replay.canonical_origin(record["origin"])
            for record in prediction_records}
        earliest_prediction_origin = min(
            prediction_origin_set, key=replay.parse_timestamp)
        prediction_outcome_ids = {
            str(record["outcomeId"]) for record in prediction_records}
        if prediction_outcome_ids & set(eligible_training_ids):
            overlap = sorted(prediction_outcome_ids & set(eligible_training_ids))
            raise DirectOOFError(
                "tuning_training_outcome_overlap",
                f"fold {fold} producing fit training outcomes overlap its own "
                f"tuning predictions {overlap[:3]}")
        block_validation_outcomes = {
            str(item["case"]["outcomeId"])
            for item in block.get("cohortEntries") or []}
        if block_validation_outcomes & set(eligible_training_ids):
            overlap = sorted(
                block_validation_outcomes & set(eligible_training_ids))
            raise DirectOOFError(
                "tuning_training_outcome_overlap",
                f"fold {fold} producing fit training outcomes overlap block "
                f"validation outcomes {overlap[:3]}")
        inputs = _aggregate_fit_inputs(prep["snapshot"], training_cases)
        eligible_date_range = training_summary.get("eligibleDateRange")
        training_range = {
            "from": eligible_date_range[0] if eligible_date_range else None,
            "to": eligible_date_range[1] if eligible_date_range else None,
        }
        config_entries = {}
        for config in configs:
            key = (int(config["max_leaf_nodes"]),
                   int(config["min_samples_leaf"]))
            quantile_predictions = {}
            for quantile in tuning_quantiles:
                model = _fit_one_quantile(
                    x_train_arr, y_train_arr, w_train_arr,
                    quantile=float(quantile),
                    learning_rate=config["learning_rate"],
                    max_iter=config["max_iter"],
                    max_leaf_nodes=config["max_leaf_nodes"],
                    min_samples_leaf=config["min_samples_leaf"],
                    l2_regularization=config["l2_regularization"],
                    random_state=config["random_state"])
                prediction = np.asarray(model.predict(x_val), dtype=np.float64)
                if prediction.shape != (len(prediction_records),):
                    raise DirectOOFError(
                        "tuning_prediction_shape_mismatch",
                        f"fold {fold} config {key} prediction length mismatch")
                if not np.all(np.isfinite(prediction)):
                    raise DirectOOFError(
                        "nonfinite_tuning_prediction",
                        f"fold {fold} config {key} produced non-finite tuning "
                        "predictions")
                quantile_predictions[str(float(quantile))] = prediction
                if progress_callback is not None:
                    progress_callback({
                        "phase": "tuning", "fold": fold,
                        "maxLeafNodes": key[0],
                        "minSamplesLeaf": key[1],
                        "quantile": float(quantile),
                    })
            predictions_hash = _tuning_predictions_hash(
                prediction_records, quantile_predictions, tuning_quantiles)
            prediction_set_id = (
                f"tuningpred:{fold}:{key[0]}x{key[1]}:{predictions_hash[:16]}")
            try:
                producing_manifest = replay.make_fit_manifest(
                    fit_information_cutoff=cutoff_meta["value"],
                    training_outcome_ids=eligible_training_ids,
                    training_outcome_date_range=training_range,
                    model_version=md.CANDIDATE_VERSION,
                    calibration_version=None,
                    preprocessing_version=DEFAULT_PREPROCESSING_VERSION,
                    feature_version=mf.FEATURE_VERSION,
                    fit_type="retrospective_reconstruction",
                    retrospective=True,
                    execution_timestamp=execution_timestamp,
                    inputs=inputs,
                    extra={
                        "directOOFBlock": block["blockId"],
                        "directOOFModelConfigSha256":
                            replay.canonical_sha256(config),
                        "producerRole": "tuning_prediction_fold_model",
                        "tuningQuantiles": [
                            float(q) for q in tuning_quantiles],
                    })
                replay.validate_fit_manifest(
                    producing_manifest, origin=earliest_prediction_origin,
                    fold=block.get("foldInfo"),
                    evaluated_outcome_ids=sorted(prediction_outcome_ids),
                    require_authoritative=bool(require_authoritative),
                    context=f"fold {fold} tuning producing fit {key}")
            except ValueError as error:
                message = str(error)
                lowered = message.casefold()
                if "evaluated outcome" in lowered:
                    raise DirectOOFError(
                        "tuning_training_outcome_overlap",
                        f"fold {fold} config {key} producing fit overlap: {message}"
                    ) from error
                if ("authoritative" in lowered):
                    raise DirectOOFError(
                        "non_authoritative_fit_evidence",
                        f"fold {fold} config {key} producing fit: {message}"
                    ) from error
                if ("not strictly before origin" in lowered
                        or "fit cutoff" in lowered
                        or "maxinputavailability" in lowered
                        or "exceeds fold" in lowered):
                    raise DirectOOFError(
                        "fit_cutoff_leakage",
                        f"fold {fold} config {key} producing fit: {message}"
                    ) from error
                raise DirectOOFError(
                    "invalid_tuning_producing_fit",
                    f"fold {fold} config {key} producing fit: {message}"
                ) from error
            fit_identity = _build_producing_fit_identity(
                producing_manifest, model_config=config, weights=weights,
                scoring_version=scoring_version, evidence_kind=evidence_kind,
                fold=fold, block_id=block["blockId"],
                prediction_records=prediction_records,
                predictions_content_sha256=predictions_hash,
                prediction_set_id=prediction_set_id,
                prediction_contract_version=DIRECT_TUNING_PREDICTION_VERSION,
                tuning_quantiles=tuning_quantiles,
                training_membership=membership,
                native_artifact=(
                    "in_process_tuning_fold_model_not_saved_artifact"))
            fit_identity_sha = replay.canonical_sha256(fit_identity)
            config_entries[key] = {
                "config": copy.deepcopy(config),
                "predictions": quantile_predictions,
                "predictionsContentSha256": predictions_hash,
                "predictionSetId": prediction_set_id,
                "fitIdentitySha256": fit_identity_sha,
                "predictionArtifactIdentity": fit_identity,
            }
        cache[fold] = {
            "fold": fold,
            "blockId": block["blockId"],
            "configs": config_entries,
            "configList": copy.deepcopy(configs),
            "predictionRecords": prediction_records,
            "predictionCounts": prediction_counts,
            "validationCounts": prediction_counts,
            "trainingReady": True,
            "trainingSummary": training_summary,
            "trainingCaseIdsSha256": prep["trainingCaseIdsSha256"],
            "trainingOutcomeIdsSha256": training_outcome_ids_sha,
            "eligibleTrainingOutcomeIdsSha256": eligible_training_ids_sha,
            "snapshotOutcomeIdsSha256": membership.get(
                "snapshotOutcomeIdsSha256"),
            "snapshotOutcomeCount": membership.get("snapshotOutcomeCount"),
            "snapshotSha256": snapshot_sha,
            "scoringVersion": scoring_version,
            "featureVersion": mf.FEATURE_VERSION,
        }
    return cache


def _select_tuning_for_block(block, earlier_folds, tuning_cache,
                             tuning_quantiles, base_overrides, tuning_grid, *,
                             revision_store=None, weights=None,
                             completion_check=None, evidence_kind="real",
                             execution_timestamp=None):
    cutoff_info = _block_cutoff_metadata(block)
    earliest_origin = cutoff_info["earliestOrigin"]
    earliest_day = date.fromisoformat(cutoff_info["earliestDay"])
    through_date = cutoff_info["allowedThroughDate"]
    cutoff_meta = cutoff_info["cutoff"]
    scoring_weights = dict(weights or mr.PRIMARY_WEIGHTS)
    scoring_version = _scoring_version(scoring_weights)
    is_real_kind = str(evidence_kind).casefold() in {
        "real", "authoritative_real", "frozen_real"}
    synthetic_only = not is_real_kind
    diagnostic_only = synthetic_only
    allowed_folds = [int(fold) for fold in earlier_folds
                     if fold in tuning_cache]
    block_outcome_ids = set(str(item) for item in (
        block.get("validationOutcomeIds") or []))
    block_case_ids = {str(item["case"]["caseId"])
                      for item in block.get("cohortEntries") or []}
    fold_entries = []
    source_case_ids = set()
    source_outcome_ids = set()
    source_dates = []
    source_label_evidence = []
    excluded_label_records = []
    excluded_after = 0
    excluded_label_counts = Counter()
    fit_evidence_validation = {}
    for fold in allowed_folds:
        if block.get("blockKind") == "earlier_fold" and \
                block.get("fold") is not None and fold >= int(block["fold"]):
            raise DirectOOFError(
                "tuning_fold_leakage",
                f"tuning source fold {fold} is not strictly earlier than "
                f"block fold {block['fold']}")
        fold_cache = tuning_cache.get(fold) or {}
        if int(fold_cache.get("fold", -1)) != int(fold):
            raise DirectOOFError(
                "tuning_cache_fold_mismatch",
                f"tuning cache fold identity mismatch for fold {fold}")
        records = fold_cache.get("predictionRecords") or []
        if not records:
            continue
        # Cache predictions independently of outcomes; verify content hashes.
        if fold_cache.get("scoringVersion") not in (None, "") and \
                str(fold_cache["scoringVersion"]) != scoring_version:
            raise DirectOOFError(
                "tuning_cache_scoring_mismatch",
                f"tuning cache scoringVersion mismatch for fold {fold}")
        config_entries = fold_cache.get("configs") or {}
        config_validation = {}
        expected_training_membership = {}
        if fold_cache.get("trainingCaseIdsSha256") not in (None, ""):
            expected_training_membership["trainingCaseIdsSha256"] = \
                fold_cache["trainingCaseIdsSha256"]
        if fold_cache.get("snapshotSha256") not in (None, ""):
            expected_training_membership["snapshotSha256"] = \
                fold_cache["snapshotSha256"]
        if fold_cache.get("eligibleTrainingOutcomeIdsSha256") not in (None, ""):
            expected_training_membership["trainingOutcomeIdsSha256"] = \
                fold_cache["eligibleTrainingOutcomeIdsSha256"]
        if fold_cache.get("snapshotOutcomeIdsSha256") not in (None, ""):
            expected_training_membership["snapshotOutcomeIdsSha256"] = \
                fold_cache["snapshotOutcomeIdsSha256"]
        record_origins = [
            replay.canonical_origin(record["origin"]) for record in records]
        record_case_ids_sha = replay.canonical_sha256(sorted(
            str(record["caseId"]) for record in records))
        record_outcome_ids_sha = replay.canonical_sha256(sorted({
            str(record["outcomeId"]) for record in records}))
        record_identity_sha = md.prediction_records_sha256(records)
        for key, entry in sorted(config_entries.items()):
            expected_hash = entry.get("predictionsContentSha256")
            actual_hash = _tuning_predictions_hash(
                records, entry.get("predictions") or {}, tuning_quantiles)
            if expected_hash != actual_hash:
                raise DirectOOFError(
                    "tuning_prediction_hash_mismatch",
                    f"fold {fold} config {key} cached prediction hash mismatch")
            identity = entry.get("predictionArtifactIdentity")
            legacy_identity_fields = {
                "candidateId", "candidateVersion", "fold", "modelConfigSha256",
                "tuningQuantiles"}
            identity_keys = set(identity) if isinstance(identity, dict) else set()
            is_legacy_missing = bool(
                not isinstance(identity, dict) or (
                    not identity_keys & {
                        "producerFitEvidenceVersion", "producerFit",
                        "predictionContractVersion", "producerFitManifestSha256",
                        "fitMaxInputAvailability", "trainingCutoff",
                        "trainingCaseIdsSha256", "trainingOutcomeIdsSha256",
                        "snapshotSha256", "directOOFPackageVersion",
                        "nativeArtifact", "featureVersion", "scoringVersion"}
                    and identity_keys.issubset(legacy_identity_fields)))
            if is_legacy_missing:
                if is_real_kind:
                    raise DirectOOFError(
                        "tuning_fit_evidence_missing",
                        f"fold {fold} config {key} cached prediction set lacks "
                        "producing fit evidence")
                config_validation[key] = {
                    "valid": False,
                    "legacyDiagnostic": True,
                    "status": "legacy_diagnostic_missing_producing_fit_evidence",
                    "reason": "legacy_diagnostic_missing_producing_fit_evidence",
                }
                continue
            try:
                summary = md.validate_producing_fit_identity(
                    identity,
                    context=f"tuning fold {fold} config {key}",
                    expected_identity_sha=entry.get("fitIdentitySha256"),
                    expected_fold=fold,
                    expected_block_id=fold_cache.get("blockId"),
                    expected_config=entry.get("config"),
                    expected_tuning_quantiles=tuning_quantiles,
                    expected_scoring_version=scoring_version,
                    expected_scoring_weights=scoring_weights,
                    expected_prediction_digest=expected_hash,
                    expected_prediction_set_id=entry.get("predictionSetId"),
                    expected_prediction_count=len(records),
                    expected_case_ids_sha256=record_case_ids_sha,
                    expected_outcome_ids_sha256=record_outcome_ids_sha,
                    expected_prediction_records_sha256=record_identity_sha,
                    expected_training_membership=expected_training_membership,
                    prediction_origins=record_origins,
                    selecting_origin=earliest_origin,
                    selecting_cutoff=cutoff_meta["value"],
                    require_authoritative=False)
                expected_set_id = (
                    f"tuningpred:{fold}:{int(key[0])}x{int(key[1])}:"
                    f"{expected_hash[:16]}")
                if str(entry.get("predictionSetId")) != expected_set_id:
                    raise ValueError(
                        "predictionSetId disagrees with fold/config/prediction "
                        "digest")
                config_validation[key] = {
                    "valid": True,
                    "legacyDiagnostic": False,
                    "status": "validated",
                    "summary": summary,
                }
            except ValueError as error:
                message = str(error)
                lowered = message.casefold()
                if "leakage" in lowered or "not strictly before" in lowered:
                    code = "tuning_fit_cutoff_leakage"
                elif "hash mismatch" in lowered:
                    code = "tuning_fit_identity_hash_mismatch"
                elif "non-authoritative" in lowered:
                    code = "non_authoritative_fit_evidence"
                elif "missing" in lowered:
                    code = "tuning_fit_evidence_missing"
                else:
                    code = "tuning_fit_identity_mismatch"
                raise DirectOOFError(
                    code,
                    f"fold {fold} config {key}: {message}") from error
        fit_evidence_validation[fold] = copy.deepcopy(config_validation)
        kept_indices = []
        kept_records = []
        fold_case_ids = set()
        fold_outcome_ids = set()
        fold_dates = []
        for idx, record in enumerate(records):
            if int(record.get("fold", -1)) != fold:
                raise DirectOOFError(
                    "tuning_cache_fold_mismatch",
                    f"cached prediction record fold disagrees with cache fold {fold}")
            if str(record["targetDate"])[:10] > through_date:
                excluded_after += 1
                reason = "target_date_not_strictly_before_evaluated_block"
                excluded_label_counts[reason] += 1
                excluded_label_records.append({
                    "fold": fold, "caseId": record["caseId"],
                    "outcomeId": record["outcomeId"],
                    "targetDate": record["targetDate"],
                    "origin": record["origin"], "reason": reason})
                continue
            outcome_id = str(record["outcomeId"])
            case_id = str(record["caseId"])
            if outcome_id in block_outcome_ids or case_id in block_case_ids:
                raise DirectOOFError(
                    "tuning_outcome_overlap",
                    f"tuning source outcome {outcome_id!r} overlaps block "
                    f"{block['blockId']} validation outcomes")
            resolution = resolve_earlier_label_for_cutoff(
                record, cutoff=cutoff_meta["value"],
                revision_store=revision_store,
                scoring_weights=scoring_weights,
                completion_check=completion_check,
                evaluated_origin=earliest_origin)
            if not resolution.get("eligible"):
                reason = str(resolution.get("reason") or "unknown")
                excluded_label_counts[reason] += 1
                excluded_label_records.append(
                    _compact_excluded_label_record(record, resolution))
                continue
            kept_actual = float(resolution["labelValue"])
            kept = dict(record)
            kept.update({
                "fold": fold,
                "targetDate": str(record["targetDate"])[:10],
                "origin": replay.canonical_origin(record["origin"]),
                "scoringVersion": scoring_version,
                "actual": kept_actual,
                "labelResolution": resolution,
            })
            kept_indices.append(idx)
            kept_records.append(kept)
            fold_case_ids.add(case_id)
            fold_outcome_ids.add(outcome_id)
            fold_dates.append(kept["targetDate"])
        if not kept_indices or not config_entries:
            continue
        weight_norm = _normalize_prediction_weights(kept_records)
        y_val = np.asarray([r["actual"] for r in kept_records],
                           dtype=np.float64)
        w_val = np.asarray([r["weight"] for r in kept_records],
                           dtype=np.float64)
        weight_sum = float(w_val.sum())
        source_case_ids.update(fold_case_ids)
        source_outcome_ids.update(fold_outcome_ids)
        source_dates.extend(fold_dates)
        for record in kept_records:
            source_label_evidence.append(
                _compact_label_evidence(record, record["labelResolution"]))
        fold_config_metrics = {}
        for key, entry in sorted(config_entries.items()):
            quantile_entries = {}
            for quantile in tuning_quantiles:
                label = str(float(quantile))
                pred_all = entry["predictions"][label]
                pred = pred_all[np.asarray(kept_indices, dtype=np.int64)]
                error = y_val - pred
                losses = np.maximum(float(quantile) * error,
                                    (float(quantile) - 1.0) * error)
                weighted = float(np.dot(w_val, losses) / weight_sum)
                quantile_entries[label] = {
                    "weightedPinball": weighted,
                    "weightSum": weight_sum,
                }
            fold_mean = float(np.mean(
                [item["weightedPinball"] for item in quantile_entries.values()]))
            fold_config_metrics[key] = {
                "fold": int(fold),
                "validationDateFrom": min(fold_dates),
                "validationDateTo": max(fold_dates),
                "validationCaseCount": len(kept_records),
                "validationOutcomeCount": len(fold_outcome_ids),
                "weightSum": weight_sum,
                "quantiles": quantile_entries,
                "meanPinballAcrossTuningQuantiles": fold_mean,
                "sourceInformationCutoff": cutoff_meta["value"],
                "maxConsumedLabelAvailableAt": max(
                    (r["labelResolution"]["labelAvailableAt"]
                     for r in kept_records), key=replay.parse_timestamp),
                "sourceLabelEvidenceSha256": replay.canonical_sha256(
                    [{"caseId": r["caseId"], "outcomeId": r["outcomeId"],
                      "fold": r["fold"], "labelRevisionId":
                          r["labelResolution"]["labelRevisionId"],
                      "labelRevisionHash":
                          r["labelResolution"]["labelRevisionHash"],
                      "labelAvailableAt":
                          r["labelResolution"]["labelAvailableAt"]}
                     for r in kept_records]),
            }
        fold_entries.append({
            "fold": int(fold),
            "configs": fold_config_metrics,
            "keptRecords": kept_records,
            "weightNormalization": weight_norm,
        })
    config_rankings = []
    if fold_entries:
        all_configs = sorted({
            key for entry in fold_entries for key in entry["configs"]})
        for key in all_configs:
            per_fold = []
            for entry in fold_entries:
                metric = entry["configs"].get(key)
                if metric is None:
                    continue
                per_fold.append({
                    "fold": entry["fold"],
                    **metric,
                })
            if not per_fold:
                continue
            overall = float(np.mean(
                [item["meanPinballAcrossTuningQuantiles"] for item in per_fold]))
            config = tuning_cache[fold_entries[0]["fold"]]["configs"][key]["config"]
            config_rankings.append({
                "maxLeafNodes": int(key[0]),
                "minSamplesLeaf": int(key[1]),
                "modelConfig": copy.deepcopy(config),
                "folds": per_fold,
                "overallMeanPinball": overall,
            })
        config_rankings.sort(key=lambda item: (
            item["overallMeanPinball"], item["maxLeafNodes"],
            item["minSamplesLeaf"]))
        for rank, item in enumerate(config_rankings, start=1):
            item["rank"] = rank
    source_defaults = {
        "learning_rate": md.DEFAULT_LEARNING_RATE,
        "max_iter": md.DEFAULT_MAX_ITER,
        "l2_regularization": md.DEFAULT_L2_REGULARIZATION,
        "early_stopping": False,
        "random_state": md.FIT_RANDOM_SEED,
        **dict(base_overrides or {}),
        "max_leaf_nodes": md.DEFAULT_MAX_LEAF_NODES,
        "min_samples_leaf": md.DEFAULT_MIN_SAMPLES_LEAF,
    }
    default_config = md.normalize_model_config(source_defaults)
    if config_rankings:
        selected = config_rankings[0]
        selected_config = copy.deepcopy(selected["modelConfig"])
        selection_mode = "earlier_folds_pinball"
        selection_reason = None
    else:
        selected = None
        selected_config = copy.deepcopy(default_config)
        selection_mode = "predeclared_default_no_earlier_tuning_records"
        selection_reason = (
            "no eligible earlier tuning records with target dates strictly "
            "before the exported block's earliest origin and outcome revisions "
            "known at the block information cutoff")
    source_case_ids_sorted = sorted(source_case_ids)
    source_outcome_ids_sorted = sorted(source_outcome_ids)
    source_label_evidence = sorted(
        source_label_evidence, key=lambda item: (
            item["outcomeId"], item["caseId"], item["fold"], item["origin"],
            item["labelRevisionId"]))
    source_label_evidence_sha = replay.canonical_sha256(source_label_evidence)
    if source_label_evidence:
        max_consumed_label_available = max(
            (entry["labelAvailableAt"] for entry in source_label_evidence),
            key=replay.parse_timestamp)
        if replay.parse_timestamp(max_consumed_label_available) >= \
                replay.parse_timestamp(earliest_origin):
            raise DirectOOFError(
                "tuning_label_cutoff_leakage",
                f"tuning consumed label availability "
                f"{max_consumed_label_available} is not strictly before "
                f"earliest origin {earliest_origin}")
    else:
        max_consumed_label_available = None
    source_folds_kept = [entry["fold"] for entry in fold_entries]
    config_prediction_evidence = {}
    source_fit_evidence_status = {}
    for fold in source_folds_kept:
        fold_cache = tuning_cache.get(fold) or {}
        for key, entry in sorted((fold_cache.get("configs") or {}).items()):
            identity = entry.get("predictionArtifactIdentity")
            validation = (fit_evidence_validation.get(fold) or {}).get(
                key, {})
            status = validation.get(
                "status", "missing_fit_evidence_validation")
            evidence_key = f"fold{fold}:{key[0]}x{key[1]}"
            source_fit_evidence_status[evidence_key] = {
                "status": status,
                "valid": bool(validation.get("valid")),
                "legacyDiagnostic": bool(
                    validation.get("legacyDiagnostic")),
                "producerFitAuthoritative": bool(
                    (validation.get("summary") or {}).get(
                        "producerFitAuthoritative")),
            }
            config_prediction_evidence[evidence_key] = {
                "fold": int(fold),
                "maxLeafNodes": int(key[0]),
                "minSamplesLeaf": int(key[1]),
                "predictionSetId": entry.get("predictionSetId"),
                "predictionsContentSha256": entry.get(
                    "predictionsContentSha256"),
                "fitIdentitySha256": entry.get("fitIdentitySha256"),
                "predictionArtifactIdentity": copy.deepcopy(identity),
                "producerFitId": (
                    identity.get("producerFitId")
                    if isinstance(identity, dict) else None),
                "fitManifestSha256": (
                    identity.get("fitManifestSha256")
                    if isinstance(identity, dict) else None),
                "producerFitSha256": (
                    identity.get("producerFitSha256")
                    if isinstance(identity, dict) else None),
                "producerFitAuthoritative": bool(
                    (validation.get("summary") or {}).get(
                        "producerFitAuthoritative")),
                "fitEvidenceStatus": status,
                "predictionBasis": PREDICTION_BASIS_RECONSTRUCTED,
                "issuedHistoricalForecast": False,
            }
    all_producer_fits_authoritative = bool(
        source_fit_evidence_status and all(
            item["valid"] and not item["legacyDiagnostic"]
            and item["producerFitAuthoritative"]
            for item in source_fit_evidence_status.values()))
    legacy_diagnostic_fit_evidence = any(
        item["legacyDiagnostic"]
        for item in source_fit_evidence_status.values())
    if source_fit_evidence_status and not all_producer_fits_authoritative:
        # Non-authoritative or legacy producing fit proof is a labeled
        # diagnostic fallback, never silent authoritative tuning evidence.
        diagnostic_only = True
    if legacy_diagnostic_fit_evidence:
        diagnostic_fallback_reason = (
            "legacy_diagnostic_missing_producing_fit_evidence")
    elif source_fit_evidence_status and not all_producer_fits_authoritative:
        diagnostic_fallback_reason = "non_authoritative_producing_fit_evidence"
    else:
        diagnostic_fallback_reason = None
    fit_evidence_validation_payload = {
        "producingFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
        "sourceFits": source_fit_evidence_status,
        "allProducerFitsAuthoritative": all_producer_fits_authoritative,
        "legacyDiagnosticFitEvidence": legacy_diagnostic_fit_evidence,
        "selectionFitEvidenceStatus": (
            diagnostic_fallback_reason if diagnostic_fallback_reason else (
                "validated" if source_fit_evidence_status else
                "no_earlier_prediction_sets")),
    }
    prediction_evidence = {
        "evidenceContractVersion": TUNING_EVIDENCE_VERSION,
        "producingFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
        "predictionBasis": PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "reconstructionExecutionTimestamp": (
            replay.canonical_timestamp(
                execution_timestamp, label="reconstructionExecutionTimestamp")
            if execution_timestamp not in (None, "")
            else None),
        "sourceFolds": source_folds_kept,
        "configPredictions": config_prediction_evidence,
        "sourceFits": source_fit_evidence_status,
        "allProducerFitsAuthoritative": all_producer_fits_authoritative,
        "legacyDiagnosticFitEvidence": legacy_diagnostic_fit_evidence,
        "fitEvidenceValidation": copy.deepcopy(fit_evidence_validation_payload),
        "scoringVersion": scoring_version,
        "scoringWeightsSha256": md.canonical_scoring_weights_sha256(
            scoring_weights),
        "tuningQuantiles": [float(q) for q in tuning_quantiles],
        "predictionRecordsSha256": replay.canonical_sha256([
            {"fold": r["fold"], "caseId": r["caseId"],
             "outcomeId": r["outcomeId"], "origin": r["origin"],
             "weight": r["weight"]}
            for entry in fold_entries for r in entry["keptRecords"]]),
    }
    prediction_evidence_sha = replay.canonical_sha256(prediction_evidence)
    excluded_label_records_sha = replay.canonical_sha256(
        excluded_label_records)
    weight_norm = _normalize_prediction_weights([]) if not fold_entries else {
        "rule": "per_outcome_repeated_origin_weights_normalized_after_label_filtering",
        "groupCount": len({
            oid for entry in fold_entries for oid in {
                r["outcomeId"] for r in entry["keptRecords"]}}),
        "repeatedOriginOutcomeCount": sum(
            entry.get("weightNormalization", {}).get(
                "repeatedOriginOutcomeCount", 0)
            for entry in fold_entries),
        "groups": [
            group for entry in fold_entries
            for group in entry.get("weightNormalization", {}).get("groups", [])],
    }
    membership = {
        "selectionId": f"tuning_{block['blockId']}",
        "blockId": block["blockId"],
        "evidenceContractVersion": EARLIER_LABEL_CUTOFF_CONTRACT_VERSION,
        "evidenceVersion": TUNING_EVIDENCE_VERSION,
        "selectionMode": selection_mode,
        "selectionReason": selection_reason,
        "sourceFolds": source_folds_kept,
        "sourceThroughDate": through_date,
        "sourceInformationCutoff": cutoff_meta["value"],
        "sourceInformationCutoffBoundary": cutoff_meta["boundary"],
        "sourceInformationCutoffSemantics": cutoff_meta["semantics"],
        "sourceInformationCutoffDateOnly": False,
        "sourceInformationCutoffLatestIncludedDate":
            cutoff_meta["latestIncludedDate"],
        "sourceInformationCutoffSource": cutoff_meta["source"],
        "sourceDateRange": ([min(source_dates), max(source_dates)]
                            if source_dates else None),
        "sourceCaseCount": len(source_case_ids_sorted),
        "sourceOutcomeCount": len(source_outcome_ids_sorted),
        "sourceCaseIdsSha256": replay.canonical_sha256(source_case_ids_sorted),
        "sourceOutcomeIdsSha256": replay.canonical_sha256(source_outcome_ids_sorted),
        "sourceLabelEvidence": source_label_evidence,
        "sourceLabelEvidenceSha256": source_label_evidence_sha,
        "sourceLabelRevisionIds": sorted({
            entry["labelRevisionId"] for entry in source_label_evidence
            if entry.get("labelRevisionId")}),
        "sourceLabelRevisionHashesByOutcome": {
            oid: {
                "labelRevisionId": entry["labelRevisionId"],
                "labelRevisionHash": entry["labelRevisionHash"],
                "labelRevisionSource": entry["labelRevisionSource"],
                "labelAvailableAt": entry["labelAvailableAt"],
                "laterCorrectionExcluded": entry["laterCorrectionExcluded"],
                "preservesEarlierRevision": entry["preservesEarlierRevision"],
            }
            for oid in sorted({e["outcomeId"] for e in source_label_evidence})
            for entry in [next(e for e in source_label_evidence
                               if e["outcomeId"] == oid)]
        },
        "maxConsumedLabelAvailableAt": max_consumed_label_available,
        "maxConsumedLabelAvailableAtSource": (
            "max_observed_consumed_label_revision_availability"
            if max_consumed_label_available is not None
            else "no_eligible_earlier_labels"),
        "predictionEvidence": prediction_evidence,
        "predictionEvidenceSha256": prediction_evidence_sha,
        "producingFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
        "fitEvidenceValidation": copy.deepcopy(fit_evidence_validation_payload),
        "legacyDiagnosticFitEvidence": legacy_diagnostic_fit_evidence,
        "diagnosticFallbackReason": diagnostic_fallback_reason,
        "scoringVersion": scoring_version,
        "scoringWeightsSha256": prediction_evidence["scoringWeightsSha256"],
        "excludedRecordsAfterThroughDate": int(excluded_after),
        "excludedLabelCounts": dict(sorted(excluded_label_counts.items())),
        "excludedLabelRecords": excluded_label_records,
        "excludedLabelRecordsSha256": excluded_label_records_sha,
        "weightNormalization": weight_norm,
        "tuningQuantiles": [float(q) for q in tuning_quantiles],
        "tuningGrid": [[int(a), int(b)] for a, b in tuning_grid],
        "selectedConfig": {
            "maxLeafNodes": int(selected_config["max_leaf_nodes"]),
            "minSamplesLeaf": int(selected_config["min_samples_leaf"]),
        },
        "selectedModelConfig": copy.deepcopy(selected_config),
        "configs": config_rankings,
        "defaultConfig": {
            "maxLeafNodes": md.DEFAULT_MAX_LEAF_NODES,
            "minSamplesLeaf": md.DEFAULT_MIN_SAMPLES_LEAF,
            "modelConfig": copy.deepcopy(default_config),
        },
        "selectionRule": (
            "case-weight-weighted mean pinball over tuning quantiles, "
            "averaged equally over eligible earlier folds; ties prefer "
            "smaller max_leaf_nodes then smaller min_samples_leaf"),
        "developmentOutcomesUsed": False,
        "evaluationOutcomesUsed": False,
        "evaluationStartDay": earliest_day.isoformat(),
        "evidenceKind": str(evidence_kind),
        "diagnosticOnly": bool(diagnostic_only),
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(synthetic_only),
        "authoritativeTuningEvidence": bool(
            fold_entries and not diagnostic_only and source_label_evidence
            and all(entry["labelAuthority"] == "authoritative"
                    for entry in source_label_evidence)
            and all_producer_fits_authoritative
            and not legacy_diagnostic_fit_evidence),
        "sourceCaseIdsExact": source_case_ids_sorted,
        "sourceOutcomeIdsExact": source_outcome_ids_sorted,
    }
    return selected_config, membership


def _build_calibration_for_block(block, earlier_oof_records, *,
                                 source_folds, weights,
                                 revision_store=None,
                                 completion_check=None,
                                 evidence_kind="real",
                                 execution_timestamp=None):
    cutoff_info = _block_cutoff_metadata(block)
    earliest_origin = cutoff_info["earliestOrigin"]
    through_date = cutoff_info["allowedThroughDate"]
    cutoff_meta = cutoff_info["cutoff"]
    scoring_weights = dict(weights or mr.PRIMARY_WEIGHTS)
    scoring_version = _scoring_version(scoring_weights)
    is_real_kind = str(evidence_kind).casefold() in {
        "real", "authoritative_real", "frozen_real"}
    diagnostic_only = not is_real_kind
    source_fold_set = {int(fold) for fold in source_folds}
    if block.get("blockKind") == "earlier_fold" and \
            block.get("fold") is not None and any(
                fold >= int(block["fold"]) for fold in source_fold_set):
        raise DirectOOFError(
            "calibration_fold_leakage",
            f"calibration source folds {sorted(source_fold_set)} include "
            f"same/later fold for block fold {block['fold']}")
    block_outcomes = set(str(item) for item in (
        block.get("validationOutcomeIds") or []))
    block_case_ids = {str(item["case"]["caseId"])
                      for item in block.get("cohortEntries") or []}
    filtered = []
    source_case_ids = set()
    source_outcome_ids = set()
    excluded_after = 0
    excluded_other_fold = 0
    excluded_label_counts = Counter()
    excluded_label_records = []
    for record in earlier_oof_records:
        if not isinstance(record, dict):
            raise DirectOOFError(
                "invalid_calibration_record",
                "calibration source records must be dicts")
        fold = int(record.get("fold", -1) or -1)
        if block.get("blockKind") == "earlier_fold" and \
                block.get("fold") is not None and \
                fold >= int(block["fold"]):
            raise DirectOOFError(
                "calibration_fold_leakage",
                f"calibration source record fold {fold} overlaps block fold "
                f"{block['fold']}")
        if fold not in source_fold_set:
            excluded_other_fold += 1
            continue
        day = str(record.get("targetDate", ""))[:10]
        if day > through_date:
            excluded_after += 1
            reason = "target_date_not_strictly_before_evaluated_block"
            excluded_label_counts[reason] += 1
            excluded_label_records.append({
                "fold": fold, "caseId": record.get("caseId"),
                "outcomeId": record.get("outcomeId"),
                "targetDate": day, "origin": record.get("origin"),
                "reason": reason})
            continue
        oid = str(record.get("outcomeId"))
        case_id = str(record.get("caseId"))
        if oid in block_outcomes or case_id in block_case_ids:
            raise DirectOOFError(
                "calibration_outcome_overlap",
                f"block {block['blockId']} calibration source outcome {oid!r} "
                "overlaps exported block outcomes")
        # Resolve the earlier outcome revision at the block information cutoff
        # before checking prediction binding so missing/late labels report the
        # exact label-availability reason.
        early_resolution = resolve_earlier_label_for_cutoff(
            record, cutoff=cutoff_meta["value"],
            revision_store=revision_store,
            scoring_weights=scoring_weights,
            completion_check=completion_check,
            evaluated_origin=earliest_origin)
        if not early_resolution.get("eligible"):
            reason = str(early_resolution.get("reason") or "unknown")
            excluded_label_counts[reason] += 1
            excluded_label_records.append(
                _compact_excluded_label_record(record, early_resolution))
            continue
        # Validate prediction identity independently of labels.
        prediction_set_id = str(record.get("predictionSetId") or "").strip()
        prediction_hash = str(
            record.get("predictionContentSha256") or "").strip()
        fit_manifest_sha = str(
            record.get("rawFitManifestSha256")
            or record.get("sourceFitManifestSha256")
            or record.get("fitManifestSha256") or "").strip()
        model_state_sha = str(
            record.get("modelStateSha256")
            or record.get("predictionModelStateSha256") or "").strip()
        prediction_basis = str(record.get("predictionBasis") or "").strip()
        binding_complete = bool(
            prediction_set_id and md._is_sha256_hex(prediction_hash)
            and md._is_sha256_hex(fit_manifest_sha)
            and md._is_sha256_hex(model_state_sha) and prediction_basis
            and record.get("gameId") and record.get("playerId")
            and record.get("origin") not in (None, "")
            and record.get("scoringVersion") not in (None, ""))
        if not binding_complete:
            reason = "prediction_binding_incomplete"
            excluded_label_counts[reason] += 1
            excluded_label_records.append({
                "fold": fold, "caseId": case_id, "outcomeId": oid,
                "targetDate": day, "origin": record.get("origin"),
                "reason": reason})
            continue
        if str(record.get("scoringVersion")) != scoring_version:
            reason = "prediction_scoring_version_mismatch"
            excluded_label_counts[reason] += 1
            excluded_label_records.append({
                "fold": fold, "caseId": case_id, "outcomeId": oid,
                "targetDate": day, "origin": record.get("origin"),
                "reason": reason})
            continue
        raw = np.asarray(record.get("rawQuantiles"), dtype=np.float64)
        if raw.ndim != 1 or len(raw) != len(md.QUANTILE_GRID) or \
                not np.all(np.isfinite(raw)):
            reason = "invalid_prediction_quantiles"
            excluded_label_counts[reason] += 1
            excluded_label_records.append({
                "fold": fold, "caseId": case_id, "outcomeId": oid,
                "targetDate": day, "origin": record.get("origin"),
                "reason": reason})
            continue
        expected_prediction_hash = md.prediction_content_sha256(
            case_id=case_id, outcome_id=oid,
            origin=replay.canonical_origin(record.get("origin")),
            raw_quantiles=raw, fold=fold,
            quantile_grid=md.QUANTILE_GRID)
        if expected_prediction_hash != prediction_hash:
            reason = "prediction_content_hash_mismatch"
            excluded_label_counts[reason] += 1
            excluded_label_records.append({
                "fold": fold, "caseId": case_id, "outcomeId": oid,
                "targetDate": day, "origin": record.get("origin"),
                "reason": reason})
            continue
        if record.get("issuedHistoricalForecast") is True and record.get(
                "savedForecastArtifactAvailableAt") in (None, ""):
            reason = "unverified_issued_forecast_claim"
            excluded_label_counts[reason] += 1
            excluded_label_records.append({
                "fold": fold, "caseId": case_id, "outcomeId": oid,
                "targetDate": day, "origin": record.get("origin"),
                "reason": reason})
            continue
        identity = record.get("predictionArtifactIdentity")
        producer_evidence = {}
        has_new_producer_evidence = bool(
            identity is not None
            or record.get("producerFitEvidenceVersion") not in (None, "")
            or record.get("producerFitId") not in (None, ""))
        if has_new_producer_evidence and identity is None:
            raise DirectOOFError(
                "invalid_calibration_fit_evidence",
                f"block {block['blockId']} case {case_id} carries partial "
                "producing fit evidence without predictionArtifactIdentity")
        if identity is not None:
            try:
                producer_evidence = md.validate_producing_fit_identity(
                    identity,
                    context=(f"block {block['blockId']} calibration source case "
                             f"{case_id}"),
                    expected_identity_sha=record.get(
                        "predictionArtifactIdentitySha256"),
                    expected_fold=fold,
                    expected_block_id=record.get("blockId"),
                    expected_scoring_version=scoring_version,
                    expected_scoring_weights=scoring_weights,
                    expected_prediction_digest=record.get("predictionSetSha256"),
                    expected_prediction_set_id=prediction_set_id,
                    expected_producer_fit_manifest_sha=fit_manifest_sha,
                    prediction_origins=[replay.canonical_origin(
                        record.get("origin"))],
                    selecting_origin=earliest_origin,
                    selecting_cutoff=cutoff_meta["value"],
                    require_authoritative=False)
            except ValueError as error:
                message = str(error)
                lowered = message.casefold()
                if "leakage" in lowered or "not strictly before" in lowered:
                    code = "calibration_fit_cutoff_leakage"
                elif "non-authoritative" in lowered:
                    code = "non_authoritative_fit_evidence"
                elif "hash mismatch" in lowered:
                    code = "calibration_fit_identity_mismatch"
                elif "mismatch" in lowered or "disagree" in lowered:
                    code = "calibration_fit_identity_mismatch"
                else:
                    code = "invalid_calibration_fit_evidence"
                raise DirectOOFError(
                    code, f"block {block['blockId']} case {case_id}: {message}"
                ) from error
            identity_model_state = identity.get("modelStateSha256")
            if identity_model_state not in (None, "") and \
                    model_state_sha not in (None, "") and \
                    str(identity_model_state) != str(model_state_sha):
                raise DirectOOFError(
                    "calibration_fit_identity_mismatch",
                    f"block {block['blockId']} case {case_id} producing fit "
                    "modelStateSha256 disagrees with prediction record")
            if record.get("producerFitEvidenceVersion") not in (
                    None, "", PRODUCING_FIT_EVIDENCE_VERSION):
                raise DirectOOFError(
                    "invalid_calibration_fit_evidence",
                    f"block {block['blockId']} case {case_id} producing fit "
                    "evidence version mismatch")
            expected_fields = {
                "producerFitId": producer_evidence.get("producerFitId"),
                "producerFitSha256": producer_evidence.get(
                    "producerFitSha256"),
                "producerFitManifestSha256": producer_evidence.get(
                    "producerFitManifestSha256"),
                "producingFitInformationCutoff": producer_evidence.get(
                    "fitInformationCutoff"),
                "producingFitMaxInputAvailability": producer_evidence.get(
                    "maxInputAvailability"),
            }
            for field_name, expected_value in expected_fields.items():
                if record.get(field_name) not in (None, "") and \
                        str(record.get(field_name)) != str(expected_value):
                    raise DirectOOFError(
                        "calibration_fit_identity_mismatch",
                        f"block {block['blockId']} case {case_id} {field_name} "
                        "disagrees with producing fit identity")
            producer_evidence = {
                **producer_evidence,
                "producerFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
                "producerFitEvidenceStatus": "validated",
                "producingFitInformationCutoff":
                    producer_evidence.get("fitInformationCutoff"),
                "producingFitMaxInputAvailability":
                    producer_evidence.get("maxInputAvailability"),
                "producerFitAuthoritative": bool(
                    producer_evidence.get("producerFitAuthoritative")),
            }
        elif is_real_kind:
            reason = "missing_producing_fit_evidence"
            excluded_label_counts[reason] += 1
            excluded_label_records.append({
                "fold": fold, "caseId": case_id, "outcomeId": oid,
                "targetDate": day, "origin": record.get("origin"),
                "reason": reason})
            continue
        else:
            producer_evidence = {
                "producerFitEvidenceStatus":
                    "legacy_diagnostic_missing_fit_evidence",
            }
        resolution = early_resolution
        actual = float(resolution["labelValue"])
        revision_resolution = copy.deepcopy(
            resolution.get("revisionResolution") or {})
        # Bind the per-record revision resolution to the current block cutoff.
        revision_resolution["cutoff"] = cutoff_meta["value"]
        revision_resolution["cutoffBoundary"] = cutoff_meta["boundary"]
        revision_resolution["cutoffSemantics"] = cutoff_meta["semantics"]
        clean = {
            "fold": fold,
            "caseId": case_id,
            "outcomeId": oid,
            "gameId": str(record.get("gameId")),
            "playerId": str(record.get("playerId")),
            "targetDate": day,
            "origin": replay.canonical_origin(record.get("origin")),
            "scoringVersion": scoring_version,
            "weight": float(record.get("weight", 1.0)),
            "rawQuantiles": [float(v) for v in raw],
            "actual": actual,
            "labelRevisionId": resolution["labelRevisionId"],
            "labelRevisionHash": resolution["labelRevisionHash"],
            "labelRevisionSource": resolution["labelRevisionSource"],
            "labelAvailableAt": resolution["labelAvailableAt"],
            "labelKnownUntil": resolution.get("labelKnownUntil"),
            "labelStatus": resolution["labelStatus"],
            "labelEligibility": resolution["labelEligibility"],
            "labelAuthority": resolution["labelAuthority"],
            "authoritative": True,
            "diagnosticOnly": False,
            "labelValue": actual,
            "labelResolutionCutoff": cutoff_meta["value"],
            "revisionResolution": revision_resolution,
            "laterCorrectionExcluded": bool(
                resolution.get("laterCorrectionExcluded")),
            "preservesEarlierRevision": bool(
                resolution.get("preservesEarlierRevision")),
            "predictionSetId": prediction_set_id,
            "predictionContentSha256": prediction_hash,
            "rawFitManifestSha256": fit_manifest_sha,
            "sourceFitManifestSha256": fit_manifest_sha,
            "modelStateSha256": model_state_sha,
            "predictionBasis": prediction_basis,
            "issuedHistoricalForecast": bool(
                record.get("issuedHistoricalForecast", False)),
            "blockId": record.get("blockId") or block["blockId"],
            "predictionSetSha256": record.get("predictionSetSha256"),
            "predictionArtifactIdentity": copy.deepcopy(identity),
            "predictionArtifactIdentitySha256": record.get(
                "predictionArtifactIdentitySha256"),
            "producerFitEvidenceVersion": producer_evidence.get(
                "producerFitEvidenceVersion"),
            "producerFitId": producer_evidence.get("producerFitId"),
            "producerFitSha256": producer_evidence.get("producerFitSha256"),
            "producerFitManifestSha256": producer_evidence.get(
                "producerFitManifestSha256"),
            "producerFitAuthoritative": producer_evidence.get(
                "producerFitAuthoritative"),
            "producerFitEvidenceStatus": producer_evidence.get(
                "producerFitEvidenceStatus"),
            "producingFitInformationCutoff": producer_evidence.get(
                "producingFitInformationCutoff"),
            "producingFitMaxInputAvailability": producer_evidence.get(
                "producingFitMaxInputAvailability"),
        }
        filtered.append(clean)
        source_case_ids.add(case_id)
        source_outcome_ids.add(oid)
    calibration_id = f"calib_{block['blockId']}"
    excluded_label_counts_sorted = dict(sorted(excluded_label_counts.items()))
    if not filtered:
        reason = (
            "no strictly earlier eligible OOF calibration records with target "
            "dates strictly before the earliest exported origin and label "
            "revisions known at the block information cutoff")
        return {
            "calibrationId": calibration_id,
            "mode": md.CALIBRATION_MODE_NONE,
            "evidenceContractVersion": EARLIER_LABEL_CUTOFF_CONTRACT_VERSION,
            "reason": reason,
            "blockers": ([{
                "code": "no_eligible_earlier_known_labels",
                "message": reason,
                "excludedLabelCounts": excluded_label_counts_sorted,
            }] if excluded_label_counts_sorted else []),
            "sourceFolds": [],
            "allowedThroughDate": through_date,
            "sourceInformationCutoff": cutoff_meta["value"],
            "sourceInformationCutoffBoundary": cutoff_meta["boundary"],
            "sourceInformationCutoffSemantics": cutoff_meta["semantics"],
            "sourceInformationCutoffDateOnly": False,
            "sourceInformationCutoffSource": cutoff_meta["source"],
            "sourceCaseCount": 0,
            "sourceOutcomeCount": 0,
            "sourceCaseIdsSha256": replay.canonical_sha256([]),
            "calibrationOutcomeIds": [],
            "calibrationOutcomeIdsSha256": replay.canonical_sha256([]),
            "calibrationInformationCutoff": None,
            "maxConsumedLabelAvailableAt": None,
            "excludedLabelCounts": excluded_label_counts_sorted,
            "excludedLabelRecords": excluded_label_records,
            "excludedLabelRecordsSha256": replay.canonical_sha256(
                excluded_label_records),
            "excludedAfterThroughDateRecords": int(excluded_after),
            "excludedOtherFoldRecords": int(excluded_other_fold),
            "weightNormalization": None,
            "evidenceKind": str(evidence_kind),
            "diagnosticOnly": bool(diagnostic_only),
            "syntheticOnly": bool(diagnostic_only),
            "notRealEvidence": bool(diagnostic_only),
            "authoritativeFitEligible": False,
            "producingFitEvidenceValidated": False,
            "producingFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
            "legacyDiagnosticFitEvidence": False,
            "sourceCaseIdsExact": [],
            "sourceOutcomeIdsExact": [],
            "calibrationBlock": {"mode": md.CALIBRATION_MODE_NONE},
        }, {"mode": md.CALIBRATION_MODE_NONE}
    weight_norm = _normalize_prediction_weights(filtered)
    source_case_ids_sorted = sorted(source_case_ids)
    source_outcome_ids_sorted = sorted(source_outcome_ids)
    source_dates = [record["targetDate"] for record in filtered]
    metadata = {
        "sourceFolds": sorted({int(record["fold"]) for record in filtered}),
        "sourceCaseCount": len(filtered),
        "sourceDistinctOutcomeCount": len(source_outcome_ids),
        "sourceCaseIdsSha256": replay.canonical_sha256(source_case_ids_sorted),
        "sourceOutcomeIdsSha256": replay.canonical_sha256(
            source_outcome_ids_sorted),
        "sourceTargetDateRange": [min(source_dates), max(source_dates)],
        "allowedThroughDate": through_date,
        "blockId": block["blockId"],
        "evaluationOutcomesUsed": False,
        "sourceInformationCutoff": cutoff_meta["value"],
        "sourceInformationCutoffBoundary": cutoff_meta["boundary"],
        "sourceInformationCutoffSemantics": cutoff_meta["semantics"],
        "sourceInformationCutoffDateOnly": False,
        "sourceInformationCutoffSource": cutoff_meta["source"],
        "sourceInformationCutoffLatestIncludedDate":
            cutoff_meta["latestIncludedDate"],
        "scoringVersion": scoring_version,
        "evidenceKind": str(evidence_kind),
        "syntheticOnly": bool(diagnostic_only),
        "notRealEvidence": bool(diagnostic_only),
        "executionTimestamp": execution_timestamp,
        "excludedAfterThroughDateRecords": int(excluded_after),
        "excludedOtherFoldRecords": int(excluded_other_fold),
        "excludedLabelCounts": excluded_label_counts_sorted,
        "requireProducingFitEvidence": bool(is_real_kind),
        "producingFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
    }
    cal_block = md.fit_pit_calibration(
        filtered, information_cutoff=cutoff_meta["value"],
        quantile_grid=md.QUANTILE_GRID, fit_metadata=metadata)
    cal_block["calibrationId"] = calibration_id
    cal_block["calibrationArtifactSha256"] = md._calibration_artifact_hash(
        cal_block)
    cal_block = md._validate_calibration_block(cal_block)
    if is_real_kind and not cal_block.get("authoritativeFitEligible"):
        raise DirectOOFError(
            "non_authoritative_calibration_evidence",
            f"block {block['blockId']} calibration evidence cannot qualify for "
            "authoritative real fit")
    label_evidence = cal_block.get("labelEvidence") or {}
    summary = {
        "calibrationId": calibration_id,
        "mode": cal_block.get("mode"),
        "calibrationVersion": cal_block.get("calibrationVersion"),
        "evidenceContractVersion": EARLIER_LABEL_CUTOFF_CONTRACT_VERSION,
        "calibrationInformationCutoff": cal_block.get(
            "calibrationInformationCutoff"),
        "calibrationInformationCutoffBoundary": cal_block.get(
            "calibrationInformationCutoffBoundary"),
        "calibrationInformationCutoffSemantics": cal_block.get(
            "calibrationInformationCutoffSemantics"),
        "calibrationInformationCutoffDateOnly": cal_block.get(
            "calibrationInformationCutoffDateOnly"),
        "calibrationInformationCutoffSource": cal_block.get(
            "calibrationInformationCutoffSource"),
        "calibrationInformationCutoffAuthoritative": cal_block.get(
            "calibrationInformationCutoffAuthoritative"),
        "sourceInformationCutoff": cal_block.get(
            "labelResolutionInformationCutoff"),
        "labelResolutionInformationCutoff": cal_block.get(
            "labelResolutionInformationCutoff"),
        "labelResolutionInformationCutoffBoundary": cal_block.get(
            "labelResolutionInformationCutoffBoundary"),
        "labelResolutionInformationCutoffSemantics": cal_block.get(
            "labelResolutionInformationCutoffSemantics"),
        "labelResolutionInformationCutoffDateOnly": cal_block.get(
            "labelResolutionInformationCutoffDateOnly"),
        "labelResolutionInformationCutoffSource": cal_block.get(
            "labelResolutionInformationCutoffSource"),
        "labelResolutionInformationCutoffAuthoritative": cal_block.get(
            "labelResolutionInformationCutoffAuthoritative"),
        "maxConsumedLabelAvailableAt": cal_block.get(
            "maxConsumedLabelAvailableAt"),
        "labelEvidenceSha256": cal_block.get("labelEvidenceSha256"),
        "predictionEvidenceSha256": cal_block.get(
            "predictionEvidenceSha256"),
        "calibrationArtifactSha256": cal_block.get(
            "calibrationArtifactSha256"),
        "calibrationArtifactId": cal_block.get(
            "calibrationArtifactSha256"),
        "throughDate": cal_block.get("throughDate"),
        "sourceFolds": metadata["sourceFolds"],
        "sourceDateRange": metadata["sourceTargetDateRange"],
        "sourceCaseCount": len(filtered),
        "sourceOutcomeCount": len(source_outcome_ids),
        "sourceCaseIdsSha256": metadata["sourceCaseIdsSha256"],
        "sourceOutcomeIdsSha256": metadata["sourceOutcomeIdsSha256"],
        "sourceLabelEvidenceSha256": label_evidence.get(
            "labelRevisionsSha256"),
        "sourceLabelRevisionIds": copy.deepcopy(
            label_evidence.get("labelRevisionIds") or []),
        "calibrationOutcomeIds": copy.deepcopy(
            cal_block.get("calibrationOutcomeIds") or []),
        "calibrationOutcomeIdsSha256": cal_block.get(
            "calibrationOutcomeIdsSha256"),
        "weightSum": cal_block.get("weightSum"),
        "knotsSha256": cal_block.get("knotsSha256"),
        "sampleCaseCount": cal_block.get("sampleCaseCount"),
        "distinctOutcomeCount": cal_block.get("distinctOutcomeCount"),
        "evaluationOutcomesUsed": False,
        "evidenceKind": str(evidence_kind),
        "diagnosticOnly": bool(cal_block.get("diagnosticOnly")),
        "syntheticOnly": bool(cal_block.get("syntheticOnly")),
        "notRealEvidence": bool(cal_block.get("notRealEvidence")),
        "authoritativeFitEligible": bool(
            cal_block.get("authoritativeFitEligible")),
        "excludedLabelCounts": excluded_label_counts_sorted,
        "excludedLabelRecords": excluded_label_records,
        "excludedLabelRecordsSha256": replay.canonical_sha256(
            excluded_label_records),
        "excludedAfterThroughDateRecords": int(excluded_after),
        "excludedOtherFoldRecords": int(excluded_other_fold),
        "weightNormalization": weight_norm,
        "producingFitEvidenceValidated": bool(
            cal_block.get("allProducingFitsAuthoritative") is not None
            and cal_block.get("legacyMissingProducingFitEvidenceCount", 0)
            == 0
            and cal_block.get("producingFitEvidenceEntryCount", 0) > 0),
        "producingFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
        "allProducingFitsAuthoritative": bool(
            cal_block.get("allProducingFitsAuthoritative")),
        "legacyDiagnosticFitEvidence": bool(
            cal_block.get("legacyDiagnosticProducingFitEvidence")),
        "sourceCaseIdsExact": source_case_ids_sorted,
        "sourceOutcomeIdsExact": source_outcome_ids_sorted,
        "calibrationBlock": copy.deepcopy(cal_block),
    }
    return summary, cal_block

# ---------------------------------------------------------------------------
# Prediction / export helpers
def _public_case(case):
    forbidden = ("outcome", "outcomes", "actual", "actualFpts",
                 "targetOutcome", "boxScore")
    return {key: value for key, value in case.items() if key not in forbidden}


def _canonical_case_seed(case, scoring_version, feature_version=None):
    return int(mf.case_seed(
        case["origin"], case["targetDate"], case["gameId"], case["playerId"],
        scoring_version, feature_version or case.get("featureVersion")
        or mf.FEATURE_VERSION))


def _case_reason_label(output, status):
    if status in ("usable", mpc.STATUS_OFFICIAL_ZERO):
        return None
    coverage = output.get("coverage")
    if isinstance(coverage, dict):
        reason = coverage.get("reason")
        if reason not in (None, ""):
            return str(reason)
    return str(status)


def _candidate_state_sha256(candidate):
    """Deterministic hash of fitted flat-tree state and model configuration."""
    digest = hashlib.sha256()
    header = {
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "featureColumnsSha256": md.EXPECTED_FEATURE_COLUMNS_SHA256,
        "featureLevel": md.FEATURE_LEVEL,
        "modelConfig": copy.deepcopy(candidate.model_config),
        "quantileGrid": [float(q) for q in md.QUANTILE_GRID],
        "scoringVersion": candidate.scoring_version,
    }
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":"))
                  .encode("utf-8"))
    for key in sorted(candidate.arrays or {}):
        arr = np.ascontiguousarray(np.asarray(candidate.arrays[key]))
        digest.update(key.encode("utf-8"))
        digest.update(str(arr.dtype).encode("utf-8"))
        digest.update(str(arr.shape).encode("utf-8"))
        digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()


def _clone_candidate_with_manifest(candidate, fit_manifest, calibration_block,
                                   source_versions):
    clone = copy.deepcopy(candidate)
    clone.calibration = copy.deepcopy(calibration_block) if calibration_block \
        else {"mode": md.CALIBRATION_MODE_NONE}
    clone.fit_manifest = copy.deepcopy(fit_manifest)
    clone.source_versions = copy.deepcopy(source_versions)
    clone._fit_training_outcome_ids = list(
        fit_manifest.get("trainingOutcomeIds") or [])
    date_range = fit_manifest.get("trainingOutcomeDateRange") or {}
    clone._fit_training_date_range = {
        "from": date_range.get("from"), "to": date_range.get("to")}
    clone.training_cutoff = fit_manifest.get("fitInformationCutoff")
    return clone


def _collect_block_predictions(
        block, raw_candidate, calibrated_candidate, calibration_block,
        outcomes, weights, scoring_version, draw_count, *,
        progress_callback=None, execution_timestamp=None, prep=None,
        evidence_kind="real"):
    case_ids, outcome_ids, player_ids, game_ids = [], [], [], []
    origins, target_dates = [], []
    folds, split_names = [], []
    role_buckets, history_buckets, lead_buckets = [], [], []
    case_weights, seeds, played_flags, actual_cents = [], [], [], []
    raw_draws, calibrated_draws = [], []
    raw_quantile_rows, calibrated_quantile_rows = [], []
    raw_crossings = []
    raw_status_codes, calibrated_status_codes = [], []
    raw_reason_codes, calibrated_reason_codes = [], []
    reason_labels, reason_to_code = [], {}
    raw_status_counts = Counter()
    calibrated_status_counts = Counter()
    raw_reason_counts = Counter()
    calibrated_reason_counts = Counter()
    prediction_records = []

    def reason_code(reason):
        if reason not in reason_to_code:
            reason_to_code[reason] = len(reason_labels) + 1
            reason_labels.append(str(reason))
        return reason_to_code[reason]

    for item in block["cohortEntries"]:
        case = item["case"]
        case_id = str(case["caseId"])
        seed = _canonical_case_seed(case, scoring_version)
        public_case = _public_case(case)
        raw_output = raw_candidate.predict(
            public_case, draw_count=draw_count, seed=seed,
            scoring_weights=dict(weights))
        calibrated_output = calibrated_candidate.predict(
            public_case, draw_count=draw_count, seed=seed,
            scoring_weights=dict(weights))
        # Validate both outputs against the shared A04/A16 candidate contract.
        raw_validation = mr.validate_candidate_output(
            raw_output, case, draw_count=draw_count,
            scoring_weights=weights, expected_seed=seed, allow_rescore=False)
        calibrated_validation = mr.validate_candidate_output(
            calibrated_output, case, draw_count=draw_count,
            scoring_weights=weights, expected_seed=seed, allow_rescore=False)
        raw_status = raw_validation.get(
            "contractStatus", mpc.classify_output(raw_output))
        calibrated_status = calibrated_validation.get(
            "contractStatus", mpc.classify_output(calibrated_output))
        raw_reason = _case_reason_label(raw_output, raw_status)
        calibrated_reason = _case_reason_label(
            calibrated_output, calibrated_status)
        raw_draw_values = raw_validation.get("scoreDraws")
        calibrated_draw_values = calibrated_validation.get("scoreDraws")
        if raw_draw_values is None:
            raw_codes = np.full(draw_count, md.UNAVAILABLE_DRAW_SENTINEL,
                                dtype=np.int64)
        else:
            raw_codes = md._score_cents(raw_draw_values)
        if calibrated_draw_values is None:
            calibrated_codes = np.full(
                draw_count, md.UNAVAILABLE_DRAW_SENTINEL, dtype=np.int64)
        else:
            calibrated_codes = md._score_cents(calibrated_draw_values)
        if raw_status == mpc.STATUS_USABLE:
            raw_unsorted = np.asarray(
                raw_output["diagnostics"]["rawQuantiles"], dtype=np.float64)
            if raw_unsorted.shape != (len(md.QUANTILE_GRID),):
                raise DirectOOFError(
                    "quantile_length_mismatch",
                    f"case {case_id} raw diagnostic quantile length mismatch")
            if not np.all(np.isfinite(raw_unsorted)):
                raise DirectOOFError(
                    "nonfinite_quantiles",
                    f"case {case_id} raw diagnostic quantiles contain non-finite")
            crossing_count = int(sum(
                raw_unsorted[i + 1] < raw_unsorted[i]
                for i in range(len(raw_unsorted) - 1)))
            raw_quantiles = np.sort(raw_unsorted)
            calibrated_quantiles = md.calibrated_quantile_values(
                raw_quantiles, calibration_block)
        elif raw_status == mpc.STATUS_OFFICIAL_ZERO:
            crossing_count = 0
            raw_quantiles = np.zeros(len(md.QUANTILE_GRID), dtype=np.float64)
            calibrated_quantiles = np.zeros(
                len(md.QUANTILE_GRID), dtype=np.float64)
        else:
            crossing_count = 0
            raw_quantiles = np.full(
                len(md.QUANTILE_GRID), np.nan, dtype=np.float64)
            calibrated_quantiles = np.full(
                len(md.QUANTILE_GRID), np.nan, dtype=np.float64)
        outcome = outcomes.get(str(case.get("outcomeId")))
        actual = None
        if outcome and outcome.get("playedVerified"):
            try:
                actual = mf.score_outcome(outcome, weights)
            except sl.ScoringLineError:
                actual = None
        is_played = actual is not None and math.isfinite(float(actual))
        if is_played:
            actual_code = int(md._score_cents([float(actual)])[0])
        else:
            actual_code = md.ACTUAL_SCORE_SENTINEL
        strata = case.get("strata") if isinstance(case.get("strata"), dict) else {}
        role_bucket = str(strata.get("roleBucket") or "unknown")
        history_bucket = str(strata.get("historyBucket") or "unknown")
        lead_bucket = str(strata.get("leadBucket")
                          or case.get("leadBucket") or "unknown")
        origin_iso = replay.canonical_origin(case.get("origin"))
        target_day = str(case.get("targetDate"))[:10]
        case_ids.append(case_id)
        outcome_ids.append(str(case.get("outcomeId")))
        player_ids.append(str(case.get("playerId")))
        game_ids.append(str(case.get("gameId")))
        origins.append(origin_iso)
        target_dates.append(target_day)
        folds.append(int(block["fold"]) if block.get("fold") is not None else -1)
        split_names.append(str(block["split"]))
        role_buckets.append(role_bucket)
        history_buckets.append(history_bucket)
        lead_buckets.append(lead_bucket)
        case_weights.append(float(item["weight"]))
        seeds.append(seed)
        played_flags.append(1 if is_played else 0)
        actual_cents.append(actual_code)
        raw_draws.append(raw_codes)
        calibrated_draws.append(calibrated_codes)
        raw_quantile_rows.append(raw_quantiles.astype(np.float64))
        calibrated_quantile_rows.append(
            calibrated_quantiles.astype(np.float64))
        raw_crossings.append(crossing_count)
        raw_status_codes.append(md.PREDICTION_STATUS_CODES.get(raw_status, 3))
        calibrated_status_codes.append(
            md.PREDICTION_STATUS_CODES.get(calibrated_status, 3))
        raw_reason_codes.append(reason_code(raw_reason) if raw_reason else 0)
        calibrated_reason_codes.append(
            reason_code(calibrated_reason) if calibrated_reason else 0)
        raw_status_counts[raw_status] += 1
        calibrated_status_counts[calibrated_status] += 1
        if raw_reason:
            raw_reason_counts[raw_reason] += 1
        if calibrated_reason:
            calibrated_reason_counts[calibrated_reason] += 1
        prediction_records.append({
            "caseId": case_id,
            "outcomeId": str(case.get("outcomeId")),
            "gameId": str(case.get("gameId")),
            "playerId": str(case.get("playerId")),
            "targetDate": target_day,
            "origin": origin_iso,
            "rawStatus": raw_status,
            "calibratedStatus": calibrated_status,
            "rawReason": raw_reason,
            "calibratedReason": calibrated_reason,
            "rawQuantiles": raw_quantiles.tolist(),
            "rawUnsortedQuantiles": (
                raw_unsorted.tolist()
                if raw_status == mpc.STATUS_USABLE else None),
            "actual": float(actual) if is_played else None,
            "playedVerified": bool(is_played),
            "weight": float(item["weight"]),
            "seed": int(seed),
            "crossingCount": int(crossing_count),
            "rawDrawsCents": raw_codes.astype(np.int64),
            "calibratedDrawsCents": calibrated_codes.astype(np.int64),
        })
        if progress_callback is not None:
            progress_callback({
                "phase": "predict", "blockId": block["blockId"],
                "caseId": case_id, "rawStatus": raw_status,
                "calibratedStatus": calibrated_status})
    fold_number = (int(block["fold"])
                   if block.get("fold") is not None else -1)
    raw_fit_manifest = (raw_candidate.fit_manifest
                        if isinstance(raw_candidate.fit_manifest, dict) else None)
    source_versions = (raw_candidate.source_versions
                       if isinstance(raw_candidate.source_versions, dict) else {})
    raw_fit_manifest_sha = (_sha256_json(raw_fit_manifest)
                            if raw_fit_manifest is not None else None)
    model_state_sha = source_versions.get("modelStateSha256")
    if not model_state_sha:
        try:
            model_state_sha = _candidate_state_sha256(raw_candidate)
        except Exception:
            model_state_sha = None
    reconstruction_ts_raw = (
        execution_timestamp
        or (raw_fit_manifest or {}).get("executionTimestamp")
        or getattr(raw_candidate, "_fit_execution_timestamp", None)
        or datetime.now(timezone.utc).isoformat())
    reconstruction_ts = replay.canonical_timestamp(
        reconstruction_ts_raw, label="reconstructionExecutionTimestamp")
    oof_records = []
    for rec in prediction_records:
        if rec["rawStatus"] != mpc.STATUS_USABLE:
            continue
        raw_array = np.asarray(rec["rawQuantiles"], dtype=np.float64)
        content_hash = md.prediction_content_sha256(
            case_id=rec["caseId"], outcome_id=rec["outcomeId"],
            origin=rec["origin"], raw_quantiles=raw_array,
            fold=fold_number, quantile_grid=md.QUANTILE_GRID)
        record = {
            "fold": fold_number,
            "blockId": block["blockId"],
            "caseId": rec["caseId"],
            "outcomeId": rec["outcomeId"],
            "gameId": rec["gameId"],
            "playerId": rec["playerId"],
            "targetDate": rec["targetDate"],
            "origin": rec["origin"],
            "weight": rec["weight"],
            "rawQuantiles": [float(v) for v in raw_array],
            "scoringVersion": scoring_version,
            "candidateId": md.CANDIDATE_ID,
            "candidateVersion": md.CANDIDATE_VERSION,
            "rawFitManifestSha256": raw_fit_manifest_sha,
            "sourceFitManifestSha256": raw_fit_manifest_sha,
            "modelStateSha256": model_state_sha,
            "predictionBasis": PREDICTION_BASIS_RECONSTRUCTED,
            "issuedHistoricalForecast": False,
            "reconstructionExecutionTimestamp": reconstruction_ts,
            "predictionContentSha256": content_hash,
            "rawPredictionStatusCode": md.PREDICTION_STATUS_CODES.get(
                rec["rawStatus"], 3),
            "seed": rec["seed"],
        }
        oof_records.append(record)
    prediction_identity = None
    prediction_identity_sha = None
    if oof_records:
        prediction_set_members = sorted([{
            "caseId": record["caseId"],
            "outcomeId": record["outcomeId"],
            "fold": record["fold"],
            "origin": record["origin"],
            "predictionContentSha256": record["predictionContentSha256"],
        } for record in oof_records], key=lambda item: (
            item["outcomeId"], item["caseId"], item["fold"], item["origin"]))
        prediction_set_sha = replay.canonical_sha256(prediction_set_members)
        prediction_set_id = (
            f"oofpred:{block['blockId']}:{fold_number}:{prediction_set_sha[:16]}")
        if raw_fit_manifest is not None:
            model_config = copy.deepcopy(
                getattr(raw_candidate, "model_config", None) or {})
            if not model_config:
                raise DirectOOFError(
                    "missing_producing_fit_config",
                    f"block {block['blockId']} raw candidate lacks model config "
                    "for producing fit evidence")
            membership = _training_membership_from_prep(prep) if prep else None
            prediction_identity = _build_producing_fit_identity(
                raw_fit_manifest, model_config=model_config, weights=weights,
                scoring_version=scoring_version, evidence_kind=evidence_kind,
                fold=(block.get("fold") if block.get("fold") is not None
                      else -1),
                block_id=block["blockId"], prediction_records=oof_records,
                predictions_content_sha256=prediction_set_sha,
                prediction_set_id=prediction_set_id,
                prediction_contract_version=(
                    DIRECT_OOF_CALIBRATION_PREDICTION_VERSION),
                training_membership=membership,
                model_state_sha256=model_state_sha,
                native_artifact=(
                    "in_process_direct_fold_model_not_saved_artifact"))
            prediction_identity_sha = replay.canonical_sha256(
                prediction_identity)
            try:
                md.validate_producing_fit_identity(
                    prediction_identity,
                    context=f"block {block['blockId']} calibration source "
                    "prediction set",
                    expected_identity_sha=prediction_identity_sha,
                    expected_fold=(prediction_identity.get("fold")),
                    expected_block_id=block["blockId"],
                    expected_config=model_config,
                    expected_scoring_version=scoring_version,
                    expected_scoring_weights=weights,
                    expected_prediction_digest=prediction_set_sha,
                    expected_prediction_set_id=prediction_set_id,
                    expected_prediction_count=len(oof_records),
                    expected_case_ids_sha256=prediction_identity.get(
                        "caseIdsSha256"),
                    expected_outcome_ids_sha256=prediction_identity.get(
                        "outcomeIdsSha256"),
                    expected_producer_fit_manifest_sha=raw_fit_manifest_sha,
                    prediction_origins=[
                        record["origin"] for record in oof_records],
                    require_authoritative=False)
            except ValueError as error:
                raise DirectOOFError(
                    "invalid_calibration_producing_fit",
                    f"block {block['blockId']}: {error}") from error
        for record in oof_records:
            record["predictionSetId"] = prediction_set_id
            record["predictionSetSha256"] = prediction_set_sha
            if prediction_identity is not None:
                record["predictionArtifactIdentity"] = copy.deepcopy(
                    prediction_identity)
                record["predictionArtifactIdentitySha256"] = \
                    prediction_identity_sha
                record["producerFitEvidenceVersion"] = \
                    PRODUCING_FIT_EVIDENCE_VERSION
                record["producerFitId"] = prediction_identity.get(
                    "producerFitId")
                record["producerFitSha256"] = prediction_identity.get(
                    "producerFitSha256")
                record["producerFitManifestSha256"] = prediction_identity.get(
                    "producerFitManifestSha256")
                record["producerFitAuthoritative"] = bool(
                    prediction_identity.get("fitManifestAuthoritative"))
                record["producingFitInformationCutoff"] = \
                    prediction_identity.get("fitInformationCutoff")
                record["producingFitMaxInputAvailability"] = \
                    prediction_identity.get("fitMaxInputAvailability")
    else:
        prediction_set_sha = None
        prediction_set_id = None
    prediction_metadata = {
        "blockId": block["blockId"],
        "fold": block.get("fold"),
        "predictionBasis": PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "reconstructionExecutionTimestamp": reconstruction_ts,
        "rawFitManifestSha256": raw_fit_manifest_sha,
        "modelStateSha256": model_state_sha,
        "predictionSetId": prediction_set_id,
        "predictionSetSha256": prediction_set_sha,
        "usablePredictionRecordCount": len(oof_records),
        "producingFitEvidenceVersion": PRODUCING_FIT_EVIDENCE_VERSION,
        "predictionArtifactIdentitySha256": prediction_identity_sha,
        "producerFitId": (
            prediction_identity.get("producerFitId")
            if prediction_identity else None),
        "producerFitSha256": (
            prediction_identity.get("producerFitSha256")
            if prediction_identity else None),
        "fitManifestSha256": (
            prediction_identity.get("fitManifestSha256")
            if prediction_identity else None),
        "producerFitAuthoritative": bool(
            (prediction_identity or {}).get("fitManifestAuthoritative")),
    }
    return {
        "arrays": {
            "caseIds": np.asarray(case_ids, dtype=str),
            "outcomeIds": np.asarray(outcome_ids, dtype=str),
            "playerIds": np.asarray(player_ids, dtype=str),
            "gameIds": np.asarray(game_ids, dtype=str),
            "origins": np.asarray(origins, dtype=str),
            "targetDates": np.asarray(target_dates, dtype=str),
            "foldNumbers": np.asarray(folds, dtype=np.int16),
            "splitNames": np.asarray(split_names, dtype=str),
            "roleBuckets": np.asarray(role_buckets, dtype=str),
            "historyBuckets": np.asarray(history_buckets, dtype=str),
            "leadBuckets": np.asarray(lead_buckets, dtype=str),
            "caseWeights": np.asarray(case_weights, dtype=np.float64),
            "seeds": np.asarray(seeds, dtype=np.uint64),
            "playedVerified": np.asarray(played_flags, dtype=np.uint8),
            "actualScoreCents": np.asarray(actual_cents, dtype=np.int32),
            "rawDrawsCents": np.asarray(raw_draws, dtype=np.int64),
            "calibratedDrawsCents": np.asarray(
                calibrated_draws, dtype=np.int64),
            "rawQuantiles": np.asarray(
                raw_quantile_rows, dtype=np.float64).reshape(
                    len(case_ids), len(md.QUANTILE_GRID)),
            "calibratedQuantiles": np.asarray(
                calibrated_quantile_rows, dtype=np.float64).reshape(
                    len(case_ids), len(md.QUANTILE_GRID)),
            "rawQuantileCrossingCount": np.asarray(
                raw_crossings, dtype=np.uint8),
            "rawPredictionStatusCode": np.asarray(
                raw_status_codes, dtype=np.uint8),
            "calibratedPredictionStatusCode": np.asarray(
                calibrated_status_codes, dtype=np.uint8),
            "rawFallbackReasonCode": np.asarray(
                raw_reason_codes, dtype=np.int16),
            "calibratedFallbackReasonCode": np.asarray(
                calibrated_reason_codes, dtype=np.int16),
        },
        "reasonLabels": reason_labels,
        "rawStatusCounts": dict(sorted(raw_status_counts.items())),
        "calibratedStatusCounts": dict(sorted(calibrated_status_counts.items())),
        "rawReasonCounts": dict(sorted(raw_reason_counts.items())),
        "calibratedReasonCounts": dict(sorted(calibrated_reason_counts.items())),
        "predictionRecords": prediction_records,
        "playedVerifiedCaseCount": int(sum(played_flags)),
        "distinctOutcomeCount": len(set(outcome_ids)),
        "distinctPlayedOutcomeCount": len({
            oid for oid, flag in zip(outcome_ids, played_flags) if flag}),
        "caseIdsSha256": replay.canonical_sha256(case_ids),
        "outcomeIdsSha256": replay.canonical_sha256(sorted(set(outcome_ids))),
        "predictionMetadata": prediction_metadata,
        # Earlier OOF calibration source records: prediction-only vectors
        # bound to canonical case/fold/origin/artifact identity; actual label
        # scores are never embedded here and are resolved per downstream
        # block information cutoff.
        "oofRecords": oof_records,
    }

# ---------------------------------------------------------------------------
# Main corrected fit/export entry point
def fit_and_export_corrected_oof(
        cases, outcomes, *, output_dir, feature_matrix=None,
        dataset_manifest=None, corrected_manifest=None,
        scoring_weights=None, draw_count=MIN_DRAW_COUNT,
        evidence_kind="real", revision_store=None, completion_check=None,
        require_authoritative=None, include_diagnostic_cohort=None,
        tuning_grid=None, tuning_quantiles=None,
        model_config_overrides=None, execution_timestamp=None,
        include_development=True, progress_callback=None,
        allow_empty_development=False):
    """Fit corrected fold-specific direct models and export score-only OOF.

    Returns the compact export summary (payload without raw draws).  Writes a
    portable artifact directory containing ``artifact_manifest.json``,
    ``payload.json``, ``arrays.npz``, ``membership.json.gz``,
    ``outcomes.jsonl.gz`` and ``direct-oof-run-manifest.json``.
    """
    started = time.perf_counter()
    kind = _normalize_evidence_kind(evidence_kind)
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = _scoring_version(weights)
    if int(draw_count) < MIN_DRAW_COUNT:
        raise DirectOOFError(
            "draw_count_below_minimum",
            f"corrected OOF export requires at least {MIN_DRAW_COUNT} "
            f"deterministic draws, got {draw_count}")
    draw_count = int(draw_count)
    if require_authoritative is None:
        require_authoritative = (kind == "real")
    if kind == "real" and not require_authoritative:
        raise DirectOOFError(
            "real_export_requires_authoritative_evidence",
            "real corrected OOF export requires require_authoritative=True")
    include_diagnostic = bool(include_diagnostic_cohort) if \
        include_diagnostic_cohort is not None else False
    cases = list(cases)
    outcomes = dict(outcomes or {})
    if feature_matrix is None:
        feature_matrix = np.asarray([
            [np.nan if value is None else float(value)
             for value in (case.get("features") or [])]
            for case in cases], dtype=np.float32)
    else:
        feature_matrix = np.asarray(feature_matrix)
    corrected = corrected_manifest
    if corrected is None and isinstance(dataset_manifest, dict) and \
            dataset_manifest.get("splitManifestVersion") == \
            mr.CORRECTED_SPLIT_MANIFEST_VERSION:
        corrected = dataset_manifest
    if corrected is None:
        if kind == "real":
            raise DirectOOFError(
                "missing_corrected_manifest",
                "a frozen A01b corrected split manifest is required for real "
                "export")
        league_labels = {str(case.get("league")) for case in cases
                         if case.get("league") is not None}
        season_labels = {str(case.get("season")) for case in cases
                         if case.get("season") is not None}
        corrected = mr.build_corrected_split_manifest(
            cases, outcomes, store=revision_store,
            scoring_weights=weights,
            league=next(iter(league_labels)) if len(league_labels) == 1 else None,
            season=next(iter(season_labels)) if len(season_labels) == 1 else None,
            require_authoritative=bool(require_authoritative),
            include_diagnostic_cohort=include_diagnostic, include_outcome_ids=False,
            include_membership_entries=True)
    manifest_info = _validate_manifest_contract(corrected, weights=weights)
    if kind == "real":
        if _is_synthetic_manifest(corrected, extra=dataset_manifest):
            raise DirectOOFError(
                "non_authoritative_or_unfrozen_dataset",
                "real export rejected: corrected dataset manifest carries "
                "synthetic/fixture markers or lacks frozen real authorization")
        if not _is_real_manifest(corrected) and not (
                isinstance(dataset_manifest, dict)
                and _is_real_manifest(dataset_manifest)):
            raise DirectOOFError(
                "non_authoritative_or_unfrozen_dataset",
                "real export requires a frozen corrected dataset manifest with "
                "evidenceKind='real' (or frozenAuthorized=true)")
        # Every earlier fold manifest must already carry authoritative inputs.
        for fold_block in corrected.get("rollingFolds") or []:
            if int(fold_block.get("fold", -1)) not in EARLIER_FOLDS:
                continue
            fit_manifest = fold_block.get("fitManifest") or {}
            if fit_manifest.get("authoritative") is not True:
                raise DirectOOFError(
                    "non_authoritative_or_unfrozen_dataset",
                    f"real export blocked: corrected fold {fold_block.get('fold')} "
                    "fit manifest is not authoritative (missing verified "
                    "historical input/label evidence)")
    blocks, blockers = _collect_corrected_blocks(
        cases, outcomes, corrected,
        include_development=include_development)
    earlier_blockers = [item for item in blockers
                        if item.get("code") in {
                            "empty_earlier_fold", "missing_earlier_fold_block"}]
    non_optional_blockers = [item for item in blockers
                             if item.get("code") not in {
                                 "diagnostic_extension_unavailable"}]
    if earlier_blockers or (non_optional_blockers and not allow_empty_development):
        if earlier_blockers:
            first = earlier_blockers[0]
            raise DirectOOFError(
                first["code"], first["message"], blockers=blockers)
        if allow_empty_development:
            blockers = [item for item in blockers
                        if item.get("code") in {"diagnostic_extension_unavailable"}]
        else:
            first = non_optional_blockers[0]
            raise DirectOOFError(
                first["code"], first["message"], blockers=blockers)
    if not blocks:
        raise DirectOOFError("no_exportable_blocks",
                             "no corrected blocks with eligible canonical cases",
                             blockers=blockers)
    if kind == "real" and any(
            block.get("blockKind") == "earlier_fold" and
            not (block["baseFitManifest"].get("authoritative") is True)
            for block in blocks):
        raise DirectOOFError(
            "non_authoritative_or_unfrozen_dataset",
            "real export blocked: an exported earlier fold fit manifest is not "
            "authoritative")
    tuning_grid = tuple(tuple(item) for item in (
        tuning_grid if tuning_grid is not None else md.TUNING_GRID))
    tuning_quantiles = tuple(float(q) for q in (
        tuning_quantiles if tuning_quantiles is not None
        else md.TUNING_QUANTILES))
    base_overrides = dict(model_config_overrides or {})
    if execution_timestamp in (None, ""):
        execution_timestamp = datetime.now(timezone.utc).isoformat()
    else:
        execution_timestamp = replay.canonical_timestamp(
            execution_timestamp, label="execution_timestamp")
    # Prepare training data for every block before tuning/fitting.
    prepared = {}
    for block in blocks:
        prep = _prepare_block_training(
            block, cases=cases, outcomes=outcomes,
            revision_store=revision_store, weights=weights,
            feature_matrix=feature_matrix,
            require_authoritative=bool(require_authoritative),
            include_diagnostic_cohort=include_diagnostic)
        if not prep["trainingCases"]:
            raise DirectOOFError(
                "empty_training_rows",
                f"block {block['blockId']} has no eligible earlier training "
                "cases at its cutoff",
                excludedCounts=prep["trainingExclusionCounts"])
        prepared[block["blockId"]] = prep
    earlier_blocks = [block for block in blocks
                      if block["blockKind"] == "earlier_fold"]
    tuning_cache = _build_tuning_cache(
        earlier_blocks, prepared, outcomes, weights, tuning_grid,
        tuning_quantiles, base_overrides,
        progress_callback=progress_callback, evidence_kind=kind,
        require_authoritative=bool(require_authoritative),
        execution_timestamp=execution_timestamp)

    all_arrays = {
        "caseIds": [], "outcomeIds": [], "playerIds": [], "gameIds": [],
        "origins": [], "targetDates": [], "foldNumbers": [], "splitNames": [],
        "roleBuckets": [], "historyBuckets": [], "leadBuckets": [],
        "caseWeights": [], "seeds": [], "playedVerified": [],
        "actualScoreCents": [], "rawDrawsCents": [],
        "calibratedDrawsCents": [], "rawQuantiles": [],
        "calibratedQuantiles": [], "rawQuantileCrossingCount": [],
        "rawPredictionStatusCode": [], "calibratedPredictionStatusCode": [],
        "rawFallbackReasonCode": [], "calibratedFallbackReasonCode": [],
        "fitBlockIndex": [], "tuningSelectionIndex": [],
        "calibrationMapIndex": [], "calibrationModeCode": [],
    }
    reason_labels = []
    reason_to_code = {}
    fit_block_meta = []
    tuning_selections = []
    calibration_maps = []
    membership_blocks = {}
    all_oof_records = []
    fit_manifest_by_block = {}
    raw_status_counts = Counter()
    calibrated_status_counts = Counter()
    raw_reason_counts = Counter()
    calibrated_reason_counts = Counter()
    case_status_records = []
    fitted_arrays_cache = {}

    def register_reason(reason):
        if reason not in reason_to_code:
            reason_to_code[reason] = len(reason_labels) + 1
            reason_labels.append(str(reason))
        return reason_to_code[reason]

    for block in blocks:
        block_id = block["blockId"]
        prep = prepared[block_id]
        # Earlier-only tuning selection.
        if block["blockKind"] == "earlier_fold":
            fold = int(block["fold"])
            source_folds = [f for f in EARLIER_FOLDS if f < fold]
        else:
            source_folds = list(EARLIER_FOLDS)
        selected_config, tuning_selection = _select_tuning_for_block(
            block, source_folds, tuning_cache, tuning_quantiles,
            base_overrides, tuning_grid,
            revision_store=revision_store, weights=weights,
            completion_check=completion_check, evidence_kind=kind,
            execution_timestamp=execution_timestamp)
        tuning_index = len(tuning_selections)
        tuning_selections.append(tuning_selection)
        # Earlier-only PIT calibration map (using raw OOF prediction records
        # from earlier exported folds resolved at this block's information
        # cutoff).
        calibration_summary, calibration_block = _build_calibration_for_block(
            block, all_oof_records, source_folds=source_folds, weights=weights,
            revision_store=revision_store, completion_check=completion_check,
            evidence_kind=kind, execution_timestamp=execution_timestamp)
        calibration_index = len(calibration_maps)
        calibration_maps.append(calibration_summary)
        calibration_mode_code = (
            1 if calibration_block.get("mode") == md.CALIBRATION_MODE_PIT else 0)
        # Fit raw candidate with only the block's corrected training rows.
        fit_cache_key = (
            tuning_selection["selectedConfig"]["maxLeafNodes"],
            tuning_selection["selectedConfig"]["minSamplesLeaf"],
            replay.canonical_sha256(sorted(
                prep["snapshotIds"])),
            replay.canonical_sha256(sorted(
                str(case["caseId"]) for case in prep["trainingCases"])),
            replay.canonical_sha256({
                key: value for key, value in selected_config.items()}),
            scoring_version,
        )
        cached = fitted_arrays_cache.get(fit_cache_key)
        if cached is not None:
            base_candidate = copy.deepcopy(cached)
            base_candidate.model_config = copy.deepcopy(selected_config)
        else:
            base_candidate = md.DirectQuantileCandidate(
                model_config=selected_config, calibration=None)
            try:
                base_candidate.fit(
                    prep["trainingCases"], prep["trainingOutcomes"],
                    scoring_weights=dict(weights),
                    training_cutoff=block["fitCutoff"],
                    feature_matrix=prep["trainingFeatureMatrix"],
                    source_versions={
                        "blockId": block_id,
                        "correctedSplitManifestSha256":
                            manifest_info["manifestSha256"],
                        "directOOFPackageVersion": DIRECT_OOF_PACKAGE_VERSION,
                    },
                    tuning_selection=copy.deepcopy(tuning_selection),
                    allow_empty_fit=True)
            except ValueError as error:
                raise DirectOOFError(
                    "direct_fit_failed",
                    f"block {block_id} direct fit failed: {error}") from error
            if base_candidate._empty_fit or base_candidate.arrays is None:
                raise DirectOOFError(
                    "empty_training_rows",
                    f"block {block_id} direct fit produced no eligible rows",
                    excludedCounts=base_candidate.training_summary.get(
                        "excludedCounts") if base_candidate.training_summary else None)
            fitted_arrays_cache[fit_cache_key] = copy.deepcopy(base_candidate)
        training_summary = copy.deepcopy(base_candidate.training_summary)
        training_summary["trainingCutoff"] = replay.resolve_cutoff(
            block["fitCutoff"], label="block fit cutoff")["value"]
        eligible_ids = list(training_summary.get("eligibleOutcomeIds") or [])
        eligible_date_range = training_summary.get("eligibleDateRange")
        if not eligible_ids:
            raise DirectOOFError(
                "empty_training_rows",
                f"block {block_id} direct fit has no eligible outcome labels")
        # Build corrected fit manifests (raw uncalibrated + calibrated clone).
        raw_fit_manifest = _build_corrected_fit_manifest(
            block=block, snapshot=prep["snapshot"], training_cases=prep["trainingCases"],
            eligible_outcome_ids=eligible_ids,
            eligible_date_range=eligible_date_range,
            calibration_block={"mode": md.CALIBRATION_MODE_NONE},
            model_config=selected_config, execution_timestamp=execution_timestamp,
            weights=weights, require_authoritative=bool(require_authoritative),
            tuning_selection=tuning_selection, context="direct OOF raw")
        calibrated_fit_manifest = raw_fit_manifest
        if calibration_block.get("mode") == md.CALIBRATION_MODE_PIT:
            calibrated_fit_manifest = _build_corrected_fit_manifest(
                block=block, snapshot=prep["snapshot"],
                training_cases=prep["trainingCases"],
                eligible_outcome_ids=eligible_ids,
                eligible_date_range=eligible_date_range,
                calibration_block=calibration_block,
                model_config=selected_config,
                execution_timestamp=execution_timestamp,
                weights=weights,
                require_authoritative=bool(require_authoritative),
                tuning_selection=tuning_selection,
                calibration_summary=calibration_summary,
                context="direct OOF calibrated")
        raw_manifest_sha = replay.canonical_sha256(raw_fit_manifest)
        cal_manifest_sha = replay.canonical_sha256(calibrated_fit_manifest)
        model_state_sha256 = _candidate_state_sha256(base_candidate)
        source_versions = {
            "candidateId": md.CANDIDATE_ID,
            "candidateVersion": md.CANDIDATE_VERSION,
            "exportVersion": DIRECT_OOF_EXPORT_VERSION,
            "packageVersion": DIRECT_OOF_PACKAGE_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
            "featureColumnsSha256": md.EXPECTED_FEATURE_COLUMNS_SHA256,
            "scoringVersion": scoring_version,
            "originVersion": replay.ORIGIN_VERSION,
            "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
            "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
            "replayVersion": mr.REPLAY_VERSION,
            "blockId": block_id,
            "correctedSplitManifestSha256": manifest_info["manifestSha256"],
            "correctedSplitManifestImmutabilitySha256":
                manifest_info["immutabilitySha256"],
            "rawFitManifestSha256": raw_manifest_sha,
            "calibratedFitManifestSha256": cal_manifest_sha,
            "modelStateSha256": model_state_sha256,
            "tuningSelectionId": tuning_selection["selectionId"],
            "calibrationId": calibration_summary["calibrationId"],
            "membershipVersion": DIRECT_OOF_MEMBERSHIP_VERSION,
        }
        if isinstance(dataset_manifest, dict):
            source_versions["datasetManifestSha256"] = replay.canonical_sha256(
                dataset_manifest)
        raw_candidate = _clone_candidate_with_manifest(
            base_candidate, raw_fit_manifest,
            {"mode": md.CALIBRATION_MODE_NONE}, source_versions)
        calibrated_candidate = _clone_candidate_with_manifest(
            base_candidate, calibrated_fit_manifest, calibration_block,
            {**source_versions,
             "calibrationKnotsSha256": calibration_block.get("knotsSha256")})
        # Predict and export block cohort.
        block_predictions = _collect_block_predictions(
            block, raw_candidate, calibrated_candidate, calibration_block,
            outcomes, weights, scoring_version, draw_count,
            progress_callback=progress_callback,
            execution_timestamp=execution_timestamp, prep=prep,
            evidence_kind=kind)
        block_arrays = block_predictions["arrays"]
        n_rows = len(block_predictions["predictionRecords"])
        block_index = len(fit_block_meta)
        raw_status_counts.update(block_predictions["rawStatusCounts"])
        calibrated_status_counts.update(
            block_predictions["calibratedStatusCounts"])
        raw_reason_counts.update(block_predictions["rawReasonCounts"])
        calibrated_reason_counts.update(
            block_predictions["calibratedReasonCounts"])
        # Align reason codes to the global reason label table.
        for records_key, arrays_key, reason_counts in (
                ("predictionRecords", "rawFallbackReasonCode",
                 block_predictions["rawReasonCounts"]),
                ("predictionRecords", "calibratedFallbackReasonCode",
                 block_predictions["calibratedReasonCounts"])):
            for i, rec in enumerate(block_predictions[records_key]):
                reason = (rec["rawReason"]
                          if arrays_key == "rawFallbackReasonCode"
                          else rec["calibratedReason"])
                block_arrays[arrays_key][i] = register_reason(reason) if reason else 0
        all_arrays["caseIds"].append(block_arrays["caseIds"])
        for key in ("outcomeIds", "playerIds", "gameIds", "origins",
                    "targetDates", "splitNames", "roleBuckets",
                    "historyBuckets", "leadBuckets"):
            all_arrays[key].append(block_arrays[key])
        for key in ("foldNumbers", "caseWeights", "seeds", "playedVerified",
                    "actualScoreCents", "rawDrawsCents",
                    "calibratedDrawsCents", "rawQuantiles",
                    "calibratedQuantiles", "rawQuantileCrossingCount",
                    "rawPredictionStatusCode", "calibratedPredictionStatusCode"):
            all_arrays[key].append(block_arrays[key])
        all_arrays["rawFallbackReasonCode"].append(
            block_arrays["rawFallbackReasonCode"])
        all_arrays["calibratedFallbackReasonCode"].append(
            block_arrays["calibratedFallbackReasonCode"])
        all_arrays["fitBlockIndex"].append(
            np.full(n_rows, block_index, dtype=np.uint8))
        all_arrays["tuningSelectionIndex"].append(
            np.full(n_rows, tuning_index, dtype=np.uint8))
        all_arrays["calibrationMapIndex"].append(
            np.full(n_rows, calibration_index, dtype=np.uint8))
        all_arrays["calibrationModeCode"].append(
            np.full(n_rows, calibration_mode_code, dtype=np.uint8))
        # Exact per-block membership sidecar content.
        membership_blocks[block_id] = {
            "blockId": block_id,
            "blockKind": block["blockKind"],
            "fold": block.get("fold"),
            "split": block["split"],
            "training": {
                "trainingCutoff": raw_fit_manifest.get("fitInformationCutoff"),
                "trainingCutoffBoundary": raw_fit_manifest.get(
                    "fitInformationCutoffBoundary"),
                "snapshotSha256": prep["snapshot"].get("snapshotSha256"),
                "snapshotSource": prep["snapshot"].get("source"),
                "trainingCaseIds": sorted(
                    str(case["caseId"]) for case in prep["trainingCases"]),
                "trainingCaseIdsSha256": prep["trainingCaseIdsSha256"],
                "trainingOutcomeIds": sorted(
                    str(oid) for oid in prep["snapshotIds"]),
                "trainingOutcomeIdsSha256": replay.canonical_sha256(
                    sorted(str(oid) for oid in prep["snapshotIds"])),
                "eligibleFitOutcomeIds": sorted(eligible_ids),
                "eligibleFitOutcomeIdsSha256": replay.canonical_sha256(
                    sorted(eligible_ids)),
                "eligibleCaseCount": training_summary.get("eligibleCaseCount"),
                "excludedCounts": training_summary.get("excludedCounts"),
                "fitManifestSha256": raw_manifest_sha,
                "calibratedFitManifestSha256": cal_manifest_sha,
                "modelStateSha256": model_state_sha256,
            },
            "tuning": {
                "selectionId": tuning_selection["selectionId"],
                "selectionMode": tuning_selection["selectionMode"],
                "evidenceContractVersion": tuning_selection.get(
                    "evidenceContractVersion"),
                "evidenceVersion": tuning_selection.get("evidenceVersion"),
                "sourceFolds": tuning_selection["sourceFolds"],
                "sourceThroughDate": tuning_selection["sourceThroughDate"],
                "sourceInformationCutoff": tuning_selection.get(
                    "sourceInformationCutoff"),
                "sourceInformationCutoffBoundary": tuning_selection.get(
                    "sourceInformationCutoffBoundary"),
                "sourceInformationCutoffSemantics": tuning_selection.get(
                    "sourceInformationCutoffSemantics"),
                "sourceInformationCutoffSource": tuning_selection.get(
                    "sourceInformationCutoffSource"),
                "maxConsumedLabelAvailableAt": tuning_selection.get(
                    "maxConsumedLabelAvailableAt"),
                "sourceCaseIds": tuning_selection["sourceCaseIdsExact"],
                "sourceCaseIdsSha256": tuning_selection["sourceCaseIdsSha256"],
                "sourceOutcomeIds": tuning_selection["sourceOutcomeIdsExact"],
                "sourceOutcomeIdsSha256": tuning_selection[
                    "sourceOutcomeIdsSha256"],
                "sourceLabelEvidence": copy.deepcopy(
                    tuning_selection.get("sourceLabelEvidence") or []),
                "sourceLabelEvidenceSha256": tuning_selection.get(
                    "sourceLabelEvidenceSha256"),
                "sourceLabelRevisionIds": list(
                    tuning_selection.get("sourceLabelRevisionIds") or []),
                "predictionEvidence": copy.deepcopy(
                    tuning_selection.get("predictionEvidence") or {}),
                "predictionEvidenceSha256": tuning_selection.get(
                    "predictionEvidenceSha256"),
                "excludedLabelCounts": copy.deepcopy(
                    tuning_selection.get("excludedLabelCounts") or {}),
                "excludedLabelRecords": copy.deepcopy(
                    tuning_selection.get("excludedLabelRecords") or []),
                "excludedLabelRecordsSha256": tuning_selection.get(
                    "excludedLabelRecordsSha256"),
                "weightNormalization": copy.deepcopy(
                    tuning_selection.get("weightNormalization") or {}),
                "diagnosticOnly": tuning_selection.get("diagnosticOnly"),
                "syntheticOnly": tuning_selection.get("syntheticOnly"),
                "notRealEvidence": tuning_selection.get("notRealEvidence"),
                "authoritativeTuningEvidence": tuning_selection.get(
                    "authoritativeTuningEvidence"),
                "selectedConfig": tuning_selection["selectedConfig"],
            },
            "calibration": {
                "calibrationId": calibration_summary["calibrationId"],
                "mode": calibration_summary["mode"],
                "calibrationVersion": calibration_summary.get(
                    "calibrationVersion"),
                "evidenceContractVersion": calibration_summary.get(
                    "evidenceContractVersion"),
                "calibrationInformationCutoff": calibration_summary.get(
                    "calibrationInformationCutoff"),
                "calibrationInformationCutoffBoundary": calibration_summary.get(
                    "calibrationInformationCutoffBoundary"),
                "calibrationInformationCutoffSemantics": calibration_summary.get(
                    "calibrationInformationCutoffSemantics"),
                "calibrationInformationCutoffSource": calibration_summary.get(
                    "calibrationInformationCutoffSource"),
                "calibrationInformationCutoffAuthoritative":
                    calibration_summary.get(
                        "calibrationInformationCutoffAuthoritative"),
                "labelResolutionInformationCutoff": calibration_summary.get(
                    "labelResolutionInformationCutoff"),
                "labelResolutionInformationCutoffBoundary":
                    calibration_summary.get(
                        "labelResolutionInformationCutoffBoundary"),
                "labelResolutionInformationCutoffSemantics":
                    calibration_summary.get(
                        "labelResolutionInformationCutoffSemantics"),
                "labelResolutionInformationCutoffSource":
                    calibration_summary.get(
                        "labelResolutionInformationCutoffSource"),
                "labelResolutionInformationCutoffAuthoritative":
                    calibration_summary.get(
                        "labelResolutionInformationCutoffAuthoritative"),
                "calibrationArtifactSha256": calibration_summary.get(
                    "calibrationArtifactSha256"),
                "maxConsumedLabelAvailableAt": calibration_summary.get(
                    "maxConsumedLabelAvailableAt"),
                "sourceFolds": calibration_summary["sourceFolds"],
                "sourceCaseIds": calibration_summary.get("sourceCaseIdsExact", []),
                "sourceCaseIdsSha256": calibration_summary["sourceCaseIdsSha256"],
                "sourceOutcomeIds": calibration_summary.get(
                    "sourceOutcomeIdsExact", []),
                "sourceOutcomeIdsSha256": replay.canonical_sha256(
                    calibration_summary.get("sourceOutcomeIdsExact", [])),
                "sourceLabelEvidenceSha256": calibration_summary.get(
                    "sourceLabelEvidenceSha256"),
                "sourceLabelRevisionIds": list(
                    calibration_summary.get("sourceLabelRevisionIds") or []),
                "predictionEvidenceSha256": calibration_summary.get(
                    "predictionEvidenceSha256"),
                "excludedLabelCounts": copy.deepcopy(
                    calibration_summary.get("excludedLabelCounts") or {}),
                "excludedLabelRecords": copy.deepcopy(
                    calibration_summary.get("excludedLabelRecords") or []),
                "excludedLabelRecordsSha256": calibration_summary.get(
                    "excludedLabelRecordsSha256"),
                "weightNormalization": copy.deepcopy(
                    calibration_summary.get("weightNormalization") or {}),
                "evidenceKind": calibration_summary.get("evidenceKind"),
                "diagnosticOnly": calibration_summary.get("diagnosticOnly"),
                "syntheticOnly": calibration_summary.get("syntheticOnly"),
                "notRealEvidence": calibration_summary.get("notRealEvidence"),
                "authoritativeFitEligible": calibration_summary.get(
                    "authoritativeFitEligible"),
                "calibrationOutcomeIds": calibration_block.get(
                    "calibrationOutcomeIds") or [],
                "knotsSha256": calibration_summary.get("knotsSha256"),
            },
        }
        fit_block_meta.append({
            "blockId": block_id,
            "blockKind": block["blockKind"],
            "fold": block.get("fold"),
            "foldInfo": copy.deepcopy(block.get("foldInfo")),
            "split": block["split"],
            "targetWindow": {
                "start": block["startDay"], "end": block["endDay"]},
            "diagnosticOnly": bool(block.get("diagnosticOnly")),
            "trainingCutoff": raw_fit_manifest.get("fitInformationCutoff"),
            "trainingCutoffBoundary": raw_fit_manifest.get(
                "fitInformationCutoffBoundary"),
            "trainingCutoffSemantics": raw_fit_manifest.get(
                "fitInformationCutoffSemantics"),
            "earliestValidationOrigin": min(
                (replay.canonical_origin(item["case"]["origin"])
                 for item in block["cohortEntries"]),
                key=replay.parse_timestamp),
            "fitManifest": raw_fit_manifest,
            "fitManifestSha256": raw_manifest_sha,
            "rawFitManifest": raw_fit_manifest,
            "rawFitManifestSha256": raw_manifest_sha,
            "calibratedFitManifest": calibrated_fit_manifest,
            "calibratedFitManifestSha256": cal_manifest_sha,
            "modelConfig": copy.deepcopy(selected_config),
            "modelConfigSha256": replay.canonical_sha256(selected_config),
            "modelStateSha256": model_state_sha256,
            "tuningSelectionIndex": tuning_index,
            "tuningSelectionId": tuning_selection["selectionId"],
            "calibrationMapIndex": calibration_index,
            "calibrationId": calibration_summary["calibrationId"],
            "calibrationMode": calibration_summary["mode"],
            "calibrationInformationCutoff": calibration_summary.get(
                "calibrationInformationCutoff"),
            "calibrationInformationCutoffBoundary": calibration_summary.get(
                "calibrationInformationCutoffBoundary"),
            "calibrationInformationCutoffSemantics": calibration_summary.get(
                "calibrationInformationCutoffSemantics"),
            "calibrationInformationCutoffSource": calibration_summary.get(
                "calibrationInformationCutoffSource"),
            "calibrationLabelResolutionInformationCutoff":
                calibration_summary.get(
                    "labelResolutionInformationCutoff"),
            "calibrationLabelResolutionInformationCutoffBoundary":
                calibration_summary.get(
                    "labelResolutionInformationCutoffBoundary"),
            "calibrationLabelResolutionInformationCutoffSource":
                calibration_summary.get(
                    "labelResolutionInformationCutoffSource"),
            "calibrationArtifactSha256": calibration_summary.get(
                "calibrationArtifactSha256"),
            "calibrationMaxConsumedLabelAvailableAt": calibration_summary.get(
                "maxConsumedLabelAvailableAt"),
            "calibrationLabelEvidenceSha256": calibration_summary.get(
                "labelEvidenceSha256"),
            "calibrationPredictionEvidenceSha256": calibration_summary.get(
                "predictionEvidenceSha256"),
            "calibrationAuthoritativeFitEligible": calibration_summary.get(
                "authoritativeFitEligible"),
            "calibrationDiagnosticOnly": calibration_summary.get(
                "diagnosticOnly"),
            "tuningInformationCutoff": tuning_selection.get(
                "sourceInformationCutoff"),
            "tuningMaxConsumedLabelAvailableAt": tuning_selection.get(
                "maxConsumedLabelAvailableAt"),
            "tuningSourceLabelEvidenceSha256": tuning_selection.get(
                "sourceLabelEvidenceSha256"),
            "tuningPredictionEvidenceSha256": tuning_selection.get(
                "predictionEvidenceSha256"),
            "tuningAuthoritativeEvidence": tuning_selection.get(
                "authoritativeTuningEvidence"),
            "predictionAvailability": copy.deepcopy(
                block_predictions["predictionMetadata"]),
            "trainingSummary": training_summary,
            "trainingMembership": copy.deepcopy(membership_blocks[block_id]["training"]),
            "caseCount": n_rows,
            "playedVerifiedCaseCount": block_predictions["playedVerifiedCaseCount"],
            "distinctOutcomeCount": block_predictions["distinctOutcomeCount"],
            "distinctPlayedOutcomeCount":
                block_predictions["distinctPlayedOutcomeCount"],
            "caseIdsSha256": block_predictions["caseIdsSha256"],
            "outcomeIdsSha256": block_predictions["outcomeIdsSha256"],
            "rawStatusCounts": block_predictions["rawStatusCounts"],
            "calibratedStatusCounts": block_predictions["calibratedStatusCounts"],
            "rawReasonCounts": block_predictions["rawReasonCounts"],
            "calibratedReasonCounts": block_predictions["calibratedReasonCounts"],
            "rawWindowCaseCount": block["rawWindowCaseCount"],
            "rawWindowOutcomeCount": block["rawWindowOutcomeCount"],
            "rawWindowCaseIdsSha256": block["rawWindowCaseIdsSha256"],
            "eligibleCohortCaseCount": block["eligibleCohortCaseCount"],
            "eligibleCohortOutcomeCount": block["eligibleCohortOutcomeCount"],
            "notInCanonicalCohortCaseCount":
                block["notInCanonicalCohortCaseCount"],
            "notInCanonicalCohortCaseIdsSha256":
                block["notInCanonicalCohortCaseIdsSha256"],
            "missingOutcomeCaseCount": block["missingOutcomeCaseCount"],
            "missingOutcomeIds": block["missingOutcomeIds"],
            "thresholds": copy.deepcopy(
                (block.get("rawBlockManifest") or {}).get("thresholds") or []),
            "frozenThresholds": copy.deepcopy(
                (block.get("rawBlockManifest") or {}).get("frozenThresholds")
                or {}),
            "fitCaseHashVerified": bool(
                not block.get("trainingCaseHashExpected")
                or prep["trainingCaseIdsSha256"] == block.get(
                    "trainingCaseHashExpected")),
        })
        fit_manifest_by_block[block_id] = raw_fit_manifest
        # Record status rows for summary/grading.
        for i, rec in enumerate(block_predictions["predictionRecords"]):
            case_status_records.append({
                "caseId": rec["caseId"],
                "outcomeId": rec["outcomeId"],
                "targetDate": block_predictions["arrays"]["targetDates"][i].item(),
                "origin": block_predictions["arrays"]["origins"][i].item(),
                "blockId": block_id,
                "fold": int(block_predictions["arrays"]["foldNumbers"][i]),
                "split": block_predictions["arrays"]["splitNames"][i].item(),
                "weight": rec["weight"],
                "playedVerified": rec["playedVerified"],
                "rawStatus": rec["rawStatus"],
                "calibratedStatus": rec["calibratedStatus"],
                "rawReason": rec["rawReason"],
                "calibratedReason": rec["calibratedReason"],
                "roleBucket": block_predictions["arrays"]["roleBuckets"][i].item(),
                "historyBucket": block_predictions["arrays"]["historyBuckets"][i].item(),
                "leadBucket": block_predictions["arrays"]["leadBuckets"][i].item(),
                "seed": rec["seed"],
            })
        # Only earlier-fold OOF predictions feed later calibration maps.
        if block["blockKind"] == "earlier_fold":
            all_oof_records.extend(block_predictions["oofRecords"])
        if progress_callback is not None:
            progress_callback({
                "phase": "block-complete", "blockId": block_id,
                "caseCount": n_rows,
                "tuningSelectionId": tuning_selection["selectionId"],
                "calibrationId": calibration_summary["calibrationId"]})
    # Concatenate arrays.
    arrays = {}
    string_keys = {"caseIds", "outcomeIds", "playerIds", "gameIds", "origins",
                   "targetDates", "splitNames", "roleBuckets",
                   "historyBuckets", "leadBuckets"}
    for key, chunks in all_arrays.items():
        if key in ("rawDrawsCents", "calibratedDrawsCents"):
            arrays[key] = np.concatenate(chunks, axis=0).astype(np.int64)
        elif key in ("fitBlockIndex", "tuningSelectionIndex",
                     "calibrationMapIndex", "calibrationModeCode",
                     "foldNumbers"):
            arrays[key] = np.concatenate(chunks, axis=0)
        elif key in string_keys:
            arrays[key] = np.concatenate(chunks, axis=0)
        else:
            arrays[key] = np.concatenate(chunks, axis=0)
    n_cases = int(len(arrays["caseIds"]))
    if n_cases == 0:
        raise DirectOOFError("no_exportable_cases",
                             "corrected OOF export produced no cases")
    # Encoding dtype: sentinel requires int32; otherwise int16 when it fits.
    raw_matrix = arrays["rawDrawsCents"]
    cal_matrix = arrays["calibratedDrawsCents"]
    lowest = int(min(raw_matrix.min(), cal_matrix.min()))
    highest = int(max(raw_matrix.max(), cal_matrix.max()))
    if lowest >= -32768 and highest <= 32767:
        draw_dtype = np.int16
    else:
        draw_dtype = np.int32
    arrays["rawDrawsCents"] = raw_matrix.astype(draw_dtype)
    arrays["calibratedDrawsCents"] = cal_matrix.astype(draw_dtype)
    arrays["rawQuantiles"] = np.asarray(arrays["rawQuantiles"], dtype=np.float64)
    arrays["calibratedQuantiles"] = np.asarray(
        arrays["calibratedQuantiles"], dtype=np.float64)
    # Validate exported per-case evidence and cutoffs independently.
    _validate_exported_arrays_and_membership(
        arrays, fit_block_meta, tuning_selections, calibration_maps,
        outcomes=outcomes, weights=weights, require_authoritative=bool(
            require_authoritative))
    # Sidecar outcomes (same canonical cohort, needed by A10 validation).
    outcome_records = []
    seen_oids = set()
    for oid in arrays["outcomeIds"]:
        oid_text = str(oid)
        if oid_text in seen_oids:
            continue
        seen_oids.add(oid_text)
        outcome = outcomes.get(oid_text)
        if outcome is None:
            raise DirectOOFError(
                "missing_outcome_record",
                f"exported case references missing outcome {oid_text!r}")
        outcome_records.append(copy.deepcopy(outcome))
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    outcomes_meta = _write_gzip_jsonl(
        output_path / DIRECT_OOF_SIDECAR_OUTCOMES, outcome_records)
    membership_payload = {
        "membershipVersion": DIRECT_OOF_MEMBERSHIP_VERSION,
        "exportVersion": DIRECT_OOF_EXPORT_VERSION,
        "blocks": membership_blocks,
        "perCaseMapping": {
            "arrays": {
                "fitBlockIndex": "fitBlockIndex",
                "tuningSelectionIndex": "tuningSelectionIndex",
                "calibrationMapIndex": "calibrationMapIndex",
                "calibrationModeCode": "calibrationModeCode",
            },
            "fitBlockIds": [item["blockId"] for item in fit_block_meta],
            "tuningSelectionIds": [
                item["selectionId"] for item in tuning_selections],
            "calibrationIds": [
                item["calibrationId"] for item in calibration_maps],
            "rule": (
                "each exported case row maps through its index arrays to the "
                "exact fit, tuning and calibration membership sets recorded "
                "here; fit manifests also carry exact trainingOutcomeIds"),
        },
    }
    membership_meta = _write_gzip_json(
        output_path / DIRECT_OOF_SIDECAR_MEMBERSHIP, membership_payload)
    # Global threshold metadata from corrected blocks.
    thresholds_by_block = {}
    for item in fit_block_meta:
        frozen = item.get("frozenThresholds") or {}
        thresholds_by_block[item["blockId"]] = {
            "thresholds": list(item.get("thresholds") or []),
            "frozenThresholds": copy.deepcopy(frozen),
        }
    development_thresholds = (
        (corrected.get("splits", {}).get("development", {}) or {})
        .get("thresholds") or [])
    for block_meta, tuning_selection, cal_summary in zip(
            fit_block_meta, tuning_selections, calibration_maps):
        if block_meta["blockId"] != "fold_1" and \
                not tuning_selection.get("sourceFolds") and \
                tuning_selection.get("excludedLabelCounts"):
            blockers.append({
                "code": "earlier_tuning_labels_unavailable",
                "blockId": block_meta["blockId"],
                "selectionMode": tuning_selection.get("selectionMode"),
                "excludedLabelCounts": copy.deepcopy(
                    tuning_selection.get("excludedLabelCounts") or {}),
                "message": (
                    "no eligible earlier tuning labels were available at the "
                    "block information cutoff; predeclared default config "
                    "retained"),
            })
        if block_meta["blockId"] != "fold_1" and \
                cal_summary.get("mode") == md.CALIBRATION_MODE_NONE:
            blockers.append({
                "code": "earlier_calibration_labels_unavailable",
                "blockId": block_meta["blockId"],
                "excludedLabelCounts": copy.deepcopy(
                    cal_summary.get("excludedLabelCounts") or {}),
                "reason": cal_summary.get("reason"),
                "message": (
                    "no eligible earlier calibration labels were available at "
                    "the block information cutoff; uncalibrated output retained"),
            })
    payload = {
        "schemaVersion": DIRECT_OOF_SCHEMA_VERSION,
        "exportVersion": DIRECT_OOF_EXPORT_VERSION,
        "packageVersion": DIRECT_OOF_PACKAGE_VERSION,
        "candidateId": md.CANDIDATE_ID,
        "candidateVersion": md.CANDIDATE_VERSION,
        "evidenceKind": kind,
        "syntheticOnly": bool(kind == "synthetic_fixture"),
        "notRealEvidence": bool(kind == "synthetic_fixture"),
        "authorization": {
            "experimental": True,
            "inactive": True,
            "activationAllowed": False,
            "defaultModelChanged": False,
            "mayClaimRealEvidence": bool(kind == "real"),
            "mayClaimAuthoritativePointInTime": False,
            "mayClaimReleaseGatePass": False,
        },
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "featureLevel": md.FEATURE_LEVEL,
        "featureColumnsSha256": md.EXPECTED_FEATURE_COLUMNS_SHA256,
        "scoringVersion": scoring_version,
        "scoringWeights": copy.deepcopy(weights),
        "originVersion": replay.ORIGIN_VERSION,
        "league": (corrected.get("league")
                   if corrected.get("league") not in (None, "")
                   else (cases[0].get("league") if cases else None)),
        "quantileGrid": [float(q) for q in md.QUANTILE_GRID],
        "quantileCount": len(md.QUANTILE_GRID),
        "drawCount": draw_count,
        "drawProbabilityGrid": (
            "u_i=(i+0.5)/N deterministic midpoint grid; sorted quantiles "
            "with flat .01/.99 tails"),
        "drawDtype": np.dtype(draw_dtype).name,
        "scoreEncoding": {
            "unit": "cents",
            "scale": 100,
            "decode": "score = cents / 100.0",
            "rounding": "ROUND_HALF_UP to 0.01 before encoding",
            "shortRange": "int16 when all values fit; otherwise int32",
            "actualScoreSentinel": md.ACTUAL_SCORE_SENTINEL,
            "actualScoreSentinelMeaning":
                "unplayed or unavailable verified box score",
            "unavailableDrawSentinel": md.UNAVAILABLE_DRAW_SENTINEL,
            "unavailableDrawSentinelMeaning": (
                "candidate prediction unavailable/excluded; no fabricated zero "
                "draws; forces int32 encoding"),
            "noFabricatedZeroDraws": True,
            "noRawBoxLines": True,
            "noMinutes": True,
        },
        "interpolation": {
            "method": "monotone_rearrangement_then_linear_inverse_cdf",
            "monotoneRearrangement": "sort predicted quantiles ascending",
            "tailHandling": "flat clamp at .01/.99 quantile values",
            "negativeScores": "kept; never truncated",
            "tieConvention": "strict greater-than; exact tie loses",
            "calibrationInverseMap":
                "Q_cal(u)=Q_raw(H^{-1}(u)) per exported case block",
            "calibrationFoldSeparation": (
                "fold 1 exported uncalibrated; folds 2-4 use maps fitted only "
                "on earlier-fold OOF records with target dates strictly before "
                "the exported block's earliest origin; development/diagnostic "
                "blocks use maps fitted only on folds 1-4"),
        },
        "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
        "reconstructionExecutionTimestamp": execution_timestamp,
        "historicalIssuedForecastClaim": False,
        "predictionAvailability": [
            {
                "blockId": item["blockId"],
                **copy.deepcopy(item.get("predictionAvailability") or {}),
            } for item in fit_block_meta],
        "predictionStatusCodes": dict(md.PREDICTION_STATUS_CODES),
        "predictionStatusNames": {
            str(code): name for code, name in PREDICTION_STATUS_NAMES.items()},
        "fallbackReasonLabels": list(reason_labels),
        "fallbackReasonCodeConvention": (
            "0 means no fallback/unavailable reason; code N>=1 indexes "
            "fallbackReasonLabels[N-1]; status code 3 identifies excluded/"
            "unavailable rows (sentinel draws, NaN quantiles) and code 4 "
            "identifies official_status_zero rows (valid zero draws)"),
        "folds": [
            {
                "blockId": item["blockId"],
                "blockKind": item["blockKind"],
                "fold": item["fold"],
                "foldInfo": item["foldInfo"],
                "split": item["split"],
                "targetWindow": item["targetWindow"],
                "trainCutoff": item["trainingCutoff"],
                "trainingCutoff": item["trainingCutoff"],
                "calibrationMode": item["calibrationMode"],
                "calibrationCutoff": item["calibrationInformationCutoff"],
                "caseCount": item["caseCount"],
                "playedVerifiedCaseCount": item["playedVerifiedCaseCount"],
                "distinctOutcomeCount": item["distinctOutcomeCount"],
                "distinctPlayedOutcomeCount": item[
                    "distinctPlayedOutcomeCount"],
                "rawStatusCounts": item["rawStatusCounts"],
                "calibratedStatusCounts": item["calibratedStatusCounts"],
                "rawReasonCounts": item["rawReasonCounts"],
                "calibratedReasonCounts": item["calibratedReasonCounts"],
                "rawWindowCaseCount": item["rawWindowCaseCount"],
                "eligibleCohortCaseCount": item["eligibleCohortCaseCount"],
                "notInCanonicalCohortCaseCount": item[
                    "notInCanonicalCohortCaseCount"],
                "missingOutcomeCaseCount": item["missingOutcomeCaseCount"],
                "caseIdsSha256": item["caseIdsSha256"],
                "outcomeIdsSha256": item["outcomeIdsSha256"],
                "fitManifestSha256": item["fitManifestSha256"],
                "calibratedFitManifestSha256": item[
                    "calibratedFitManifestSha256"],
                "modelStateSha256": item["modelStateSha256"],
                "modelConfig": item["modelConfig"],
                "tuningSelectionId": item["tuningSelectionId"],
                "tuningInformationCutoff": item.get("tuningInformationCutoff"),
                "tuningMaxConsumedLabelAvailableAt": item.get(
                    "tuningMaxConsumedLabelAvailableAt"),
                "tuningSourceLabelEvidenceSha256": item.get(
                    "tuningSourceLabelEvidenceSha256"),
                "tuningPredictionEvidenceSha256": item.get(
                    "tuningPredictionEvidenceSha256"),
                "calibrationId": item["calibrationId"],
                "calibrationInformationCutoffSource": item.get(
                    "calibrationInformationCutoffSource"),
                "calibrationLabelResolutionInformationCutoff": item.get(
                    "calibrationLabelResolutionInformationCutoff"),
                "calibrationLabelResolutionInformationCutoffBoundary":
                    item.get(
                        "calibrationLabelResolutionInformationCutoffBoundary"),
                "calibrationLabelResolutionInformationCutoffSource":
                    item.get(
                        "calibrationLabelResolutionInformationCutoffSource"),
                "calibrationArtifactSha256": item.get(
                    "calibrationArtifactSha256"),
                "calibrationMaxConsumedLabelAvailableAt": item.get(
                    "calibrationMaxConsumedLabelAvailableAt"),
                "calibrationLabelEvidenceSha256": item.get(
                    "calibrationLabelEvidenceSha256"),
                "calibrationPredictionEvidenceSha256": item.get(
                    "calibrationPredictionEvidenceSha256"),
                "calibrationAuthoritativeFitEligible": item.get(
                    "calibrationAuthoritativeFitEligible"),
                "calibrationDiagnosticOnly": item.get(
                    "calibrationDiagnosticOnly"),
                "predictionAvailability": copy.deepcopy(
                    item.get("predictionAvailability")),
                "thresholds": item["thresholds"],
            } for item in fit_block_meta],
        "fitBlocks": fit_block_meta,
        "tuningSelections": tuning_selections,
        "calibrationMaps": calibration_maps,
        "fitManifests": fit_manifest_by_block,
        "thresholds": {
            "byBlock": thresholds_by_block,
            "developmentThresholds": list(development_thresholds),
            "strictRule": "FPTS > threshold (ties do not beat)",
            "quantiles": [0.5, 0.75, 0.85, 0.9],
        },
        "caseCount": n_cases,
        "playedVerifiedCaseCount": int(arrays["playedVerified"].sum()),
        "distinctOutcomeCount": int(len(set(
            str(item) for item in arrays["outcomeIds"]))),
        "distinctPlayedOutcomeCount": int(len({
            str(oid) for oid, flag in zip(
                arrays["outcomeIds"], arrays["playedVerified"]) if flag})),
        "caseIdsSha256": replay.canonical_sha256(
            [str(item) for item in arrays["caseIds"]]),
        "outcomeIdsSha256": replay.canonical_sha256(
            sorted(set(str(item) for item in arrays["outcomeIds"]))),
        "rawStatusCounts": dict(sorted(raw_status_counts.items())),
        "calibratedStatusCounts": dict(sorted(calibrated_status_counts.items())),
        "rawReasonCounts": dict(sorted(raw_reason_counts.items())),
        "calibratedReasonCounts": dict(
            sorted(calibrated_reason_counts.items())),
        "collapseOrSubstitutionPolicy": {
            "emptyEarlierFoldIsBlocker": True,
            "laterFoldsNeverSubstitute": True,
            "developmentOutcomesNeverUsedForDevFittingOrCalibration": True,
            "prospectiveConfirmationOrHoldoutUsed": False,
        },
        "prospectiveBlocks": {
            "confirmation": {
                "window": [
                    (corrected.get("splits", {}).get("confirmation", {}) or {}).get("start"),
                    (corrected.get("splits", {}).get("confirmation", {}) or {}).get("end"),
                ],
                "status": "sealed_not_fitted_tuned_calibrated_or_graded",
            },
            "untouched_holdout": {
                "window": [
                    (corrected.get("splits", {}).get("untouched_holdout", {}) or {}).get("start"),
                    (corrected.get("splits", {}).get("untouched_holdout", {}) or {}).get("end"),
                ],
                "status": "sealed_not_fitted_tuned_calibrated_or_graded",
            },
            "prospectiveOutcomesEvaluated": 0,
        },
        "caseMembershipArrays": {
            "fitBlockIndex": "fitBlockIndex",
            "tuningSelectionIndex": "tuningSelectionIndex",
            "calibrationMapIndex": "calibrationMapIndex",
            "calibrationModeCode": "calibrationModeCode",
            "fitBlockIds": [item["blockId"] for item in fit_block_meta],
            "tuningSelectionIds": [
                item["selectionId"] for item in tuning_selections],
            "calibrationIds": [
                item["calibrationId"] for item in calibration_maps],
        },
        "arrayShapes": {
            key: [int(v) for v in np.asarray(value).shape]
            for key, value in arrays.items() if key != "rawDrawsCents"
            and key != "calibratedDrawsCents"},
        "drawArrayShapes": {
            "rawDrawsCents": [n_cases, draw_count],
            "calibratedDrawsCents": [n_cases, draw_count],
        },
        "quantileArrays": {
            "raw": "rawQuantiles",
            "calibrated": "calibratedQuantiles",
            "rawSemantics": (
                "per-case sorted ascending raw forest quantiles over "
                "quantileGrid; unavailable rows are NaN; official-status-zero "
                "rows are zero"),
            "calibratedSemantics": (
                "per-case Q_cal evaluated on quantileGrid using the block's "
                "earlier-only calibration map; unavailable rows NaN; official "
                "rows zero"),
            "crossingDiagnosticArray": "rawQuantileCrossingCount",
            "crossingDiagnosticMeaning": (
                "descending adjacent pairs in unsorted raw forest outputs "
                "before monotone rearrangement; 0 for unavailable/official"),
        },
        "statusArrays": {
            "raw": "rawPredictionStatusCode",
            "calibrated": "calibratedPredictionStatusCode",
            "rawReason": "rawFallbackReasonCode",
            "calibratedReason": "calibratedFallbackReasonCode",
        },
        "membershipFile": {
            "name": DIRECT_OOF_SIDECAR_MEMBERSHIP,
            **membership_meta,
        },
        "outcomesFile": {
            "name": DIRECT_OOF_SIDECAR_OUTCOMES,
            **outcomes_meta,
            "canonicalOutcomeCount": len(outcome_records),
        },
        "sourceVersions": {
            "candidateVersion": md.CANDIDATE_VERSION,
            "exportVersion": DIRECT_OOF_EXPORT_VERSION,
            "packageVersion": DIRECT_OOF_PACKAGE_VERSION,
            "schemaVersion": DIRECT_OOF_SCHEMA_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
            "featureColumnsSha256": md.EXPECTED_FEATURE_COLUMNS_SHA256,
            "scoringVersion": scoring_version,
            "originVersion": replay.ORIGIN_VERSION,
            "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
            "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
            "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
            "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
            "replayVersion": mr.REPLAY_VERSION,
            "correctedSplitManifestVersion":
                manifest_info["splitManifestVersion"],
            "correctedSplitManifestSha256": manifest_info["manifestSha256"],
            "correctedSplitManifestImmutabilitySha256":
                manifest_info["immutabilitySha256"],
            "datasetManifestSha256": (
                replay.canonical_sha256(dataset_manifest)
                if isinstance(dataset_manifest, dict) else None),
            "fitManifestSha256ByBlock": {
                item["blockId"]: item["fitManifestSha256"]
                for item in fit_block_meta},
            "calibratedFitManifestSha256ByBlock": {
                item["blockId"]: item["calibratedFitManifestSha256"]
                for item in fit_block_meta},
            "modelStateSha256ByBlock": {
                item["blockId"]: item["modelStateSha256"]
                for item in fit_block_meta},
            "tuningSelectionIds": [
                item["selectionId"] for item in tuning_selections],
            "calibrationIds": [
                item["calibrationId"] for item in calibration_maps],
            "tuningLabelEvidenceSha256ByBlock": {
                item["blockId"]: item.get("tuningSourceLabelEvidenceSha256")
                for item in fit_block_meta},
            "tuningPredictionEvidenceSha256ByBlock": {
                item["blockId"]: item.get("tuningPredictionEvidenceSha256")
                for item in fit_block_meta},
            "calibrationLabelEvidenceSha256ByBlock": {
                item["blockId"]: item.get("calibrationLabelEvidenceSha256")
                for item in fit_block_meta},
            "calibrationPredictionEvidenceSha256ByBlock": {
                item["blockId"]: item.get(
                    "calibrationPredictionEvidenceSha256")
                for item in fit_block_meta},
            "calibrationArtifactSha256ByBlock": {
                item["blockId"]: item.get("calibrationArtifactSha256")
                for item in fit_block_meta},
            "maxConsumedLabelAvailableAtByBlock": {
                item["blockId"]: max(
                    [value for value in (
                        item.get("tuningMaxConsumedLabelAvailableAt"),
                        item.get("calibrationMaxConsumedLabelAvailableAt"))
                     if value not in (None, "")],
                    key=replay.parse_timestamp, default=None)
                for item in fit_block_meta},
            "tuningGrid": [[int(a), int(b)] for a, b in tuning_grid],
            "tuningQuantiles": list(tuning_quantiles),
            "modelConfigOverrides": copy.deepcopy(base_overrides),
            "drawCount": draw_count,
            "seedRule": (
                "mf.case_seed(origin,targetDate,gameId,playerId,"
                "scoringVersion,featureVersion)"),
            "executionTimestamp": execution_timestamp,
            "membershipVersion": DIRECT_OOF_MEMBERSHIP_VERSION,
        },
        "blockers": blockers,
        "limitations": [
            "Experimental/inactive corrected direct-score OOF export; no "
            "candidate is activated and no release-gate pass is claimed.",
            "Direct component is score-only; it never emits raw box lines or "
            "minutes and cannot enter a rescoreable-box ensemble.",
            "Prospective confirmation (2026-12-16..2027-01-31) and untouched "
            "holdout (2027-02-01..2027-03-31) blocks remain sealed and were "
            "not fitted, tuned, calibrated or graded.",
        ],
        "notes": [
            "Each block uses its own corrected fit manifest and cutoff; "
            "earlier-fold models use only earlier eligible labels available "
            "at the block cutoff.",
            "Development/diagnostic fits use only training-split labels "
            "(<= 2026-09-30) known at the block cutoff and never any "
            "development-split evaluation outcome.",
            "PIT maps are fitted only on strictly earlier disjoint OOF fold "
            "records; fold 1 is uncalibrated.",
            "Excluded rows carry sentinel draws and NaN quantiles; official "
            "status-zero rows carry explicit zero draws and zero quantiles.",
        ],
    }
    if kind == "real":
        payload["blockers"].append({
            "code": "frozen_real_comparator_pending",
            "message": (
                "real export requires a genuine released comparator export "
                "passing comparator_gate_status(require_production_reference="
                "True) for grading; fitting/export itself makes no gate claim"),
        })
    payload = _assert_json_finite(payload, "direct OOF payload")
    payload["ledger"] = {
        "schemaVersion": DIRECT_OOF_EXPORT_VERSION,
        "sourceVersions": copy.deepcopy(payload["sourceVersions"]),
        "fitBlockIds": [item["blockId"] for item in fit_block_meta],
        "tuningSelectionIds": [
            item["selectionId"] for item in tuning_selections],
        "calibrationIds": [item["calibrationId"] for item in calibration_maps],
        "caseCount": n_cases,
        "drawCount": draw_count,
        "membershipFile": copy.deepcopy(payload["membershipFile"]),
        "outcomesFile": copy.deepcopy(payload["outcomesFile"]),
        "fitManifestSha256ByBlock": payload["sourceVersions"][
            "fitManifestSha256ByBlock"],
        "calibratedFitManifestSha256ByBlock": payload["sourceVersions"][
            "calibratedFitManifestSha256ByBlock"],
        "modelStateSha256ByBlock": payload["sourceVersions"][
            "modelStateSha256ByBlock"],
        "tuningLabelEvidenceSha256ByBlock": payload["sourceVersions"][
            "tuningLabelEvidenceSha256ByBlock"],
        "tuningPredictionEvidenceSha256ByBlock": payload["sourceVersions"][
            "tuningPredictionEvidenceSha256ByBlock"],
        "calibrationLabelEvidenceSha256ByBlock": payload["sourceVersions"][
            "calibrationLabelEvidenceSha256ByBlock"],
        "calibrationPredictionEvidenceSha256ByBlock": payload["sourceVersions"][
            "calibrationPredictionEvidenceSha256ByBlock"],
        "calibrationArtifactSha256ByBlock": payload["sourceVersions"][
            "calibrationArtifactSha256ByBlock"],
        "maxConsumedLabelAvailableAtByBlock": payload["sourceVersions"][
            "maxConsumedLabelAvailableAtByBlock"],
        "predictionBasis": PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "evidenceKind": kind,
        "syntheticOnly": bool(kind == "synthetic_fixture"),
        "notRealEvidence": bool(kind == "synthetic_fixture"),
        "blockers": copy.deepcopy(blockers),
    }
    payload = _assert_json_finite(payload, "direct OOF payload ledger")
    container_fit_manifest = copy.deepcopy(fit_block_meta[-1]["fitManifest"])
    manifest_written = mr.save_artifact(
        output_path, payload,
        candidate_id=md.CANDIDATE_ID,
        candidate_version=DIRECT_OOF_EXPORT_VERSION,
        training_cutoff=str(container_fit_manifest["fitInformationCutoff"]),
        scoring_version=scoring_version,
        source_versions=copy.deepcopy(payload["sourceVersions"]),
        arrays=arrays,
        fit_manifest=container_fit_manifest)
    readback = mr.load_artifact(output_path, read_only=True)
    loaded = load_corrected_oof_export(output_path)
    # Portable run manifest written relative to its own directory.
    files = {}
    for name in ("artifact_manifest.json", "payload.json", "arrays.npz",
                 DIRECT_OOF_SIDECAR_MEMBERSHIP, DIRECT_OOF_SIDECAR_OUTCOMES):
        record = _file_record(output_path / name)
        files[name] = {
            "bytes": record["bytes"],
            "rawSha256": record["sha256"],
        }
    canonical_hashes = {
        "artifact_manifest.json": replay.canonical_sha256({
            key: value for key, value in readback["manifest"].items()
            if key != "manifestSha256"}),
        "payload.json": replay.canonical_sha256(readback["payload"]),
    }
    identity_payload = {
        "exportVersion": DIRECT_OOF_EXPORT_VERSION,
        "schemaVersion": DIRECT_OOF_SCHEMA_VERSION,
        "candidateId": md.CANDIDATE_ID,
        "candidateVersion": md.CANDIDATE_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumnsSha256": md.EXPECTED_FEATURE_COLUMNS_SHA256,
        "scoringVersion": scoring_version,
        "scoringWeightsSha256": replay.canonical_sha256(weights),
        "drawCount": draw_count,
        "caseCount": n_cases,
        "caseIdsSha256": payload["caseIdsSha256"],
        "outcomeIdsSha256": payload["outcomeIdsSha256"],
        "fitManifestSha256ByBlock":
            payload["sourceVersions"]["fitManifestSha256ByBlock"],
        "calibratedFitManifestSha256ByBlock":
            payload["sourceVersions"][
                "calibratedFitManifestSha256ByBlock"],
        "modelStateSha256ByBlock":
            payload["sourceVersions"]["modelStateSha256ByBlock"],
        "tuningLabelEvidenceSha256ByBlock":
            payload["sourceVersions"]["tuningLabelEvidenceSha256ByBlock"],
        "tuningPredictionEvidenceSha256ByBlock":
            payload["sourceVersions"][
                "tuningPredictionEvidenceSha256ByBlock"],
        "calibrationLabelEvidenceSha256ByBlock":
            payload["sourceVersions"]["calibrationLabelEvidenceSha256ByBlock"],
        "calibrationPredictionEvidenceSha256ByBlock":
            payload["sourceVersions"][
                "calibrationPredictionEvidenceSha256ByBlock"],
        "calibrationArtifactSha256ByBlock":
            payload["sourceVersions"]["calibrationArtifactSha256ByBlock"],
        "maxConsumedLabelAvailableAtByBlock":
            payload["sourceVersions"]["maxConsumedLabelAvailableAtByBlock"],
        "predictionBasis": PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "correctedSplitManifestSha256":
            payload["sourceVersions"]["correctedSplitManifestSha256"],
        "membershipSha256": membership_meta["rawSha256"],
        "outcomesSha256": outcomes_meta["rawSha256"],
        "evidenceKind": kind,
    }
    run_manifest = {
        "runManifestVersion": DIRECT_OOF_MANIFEST_VERSION,
        "manifestId": f"a07-direct-oof-{payload['caseIdsSha256'][:16]}",
        "manifestKind": ("real" if kind == "real" else "synthetic-fixture"),
        "evidenceKind": kind,
        "syntheticOnly": bool(kind == "synthetic_fixture"),
        "notRealEvidence": bool(kind == "synthetic_fixture"),
        "pathBase": "manifest",
        "checksumSemantics": {
            "raw-file-sha256": [
                "files[*].rawSha256", "artifactManifestFiles[*]",
                "membershipFile.rawSha256", "outcomesFile.rawSha256",
            ],
            "canonical-json-sha256": [
                "artifact_manifest.manifestSha256", "payload.json",
                "artifact_manifest.json",
            ],
            "sidecarModeField": "files.*.rawSha256",
            "note": (
                "raw SHA-256 covers exact stored file bytes; canonical SHA-256 "
                "uses replay_origin.canonical_json/sha256, with manifestSha256 "
                "excluding the top-level manifestSha256 field"),
        },
        "paths": {
            "artifactDir": ".",
            "payload": "payload.json",
            "arrays": "arrays.npz",
            "artifactManifest": "artifact_manifest.json",
            "membership": DIRECT_OOF_SIDECAR_MEMBERSHIP,
            "outcomes": DIRECT_OOF_SIDECAR_OUTCOMES,
        },
        "files": files,
        "canonicalSha256": canonical_hashes,
        "artifactManifest": {
            "manifestSha256": readback["manifest"].get("manifestSha256"),
            "artifactContractVersion":
                readback["manifest"].get("artifactContractVersion"),
            "candidateId": readback["manifest"].get("candidateId"),
            "candidateVersion": readback["manifest"].get("candidateVersion"),
            "featureVersion": readback["manifest"].get("featureVersion"),
            "scoringVersion": readback["manifest"].get("scoringVersion"),
            "trainingCutoff": readback["manifest"].get("trainingCutoff"),
            "fitManifestSha256": replay.canonical_sha256(
                readback["manifest"].get("fitManifest")),
        },
        "identity": {
            "input": identity_payload,
            "identitySha256": replay.canonical_sha256(identity_payload),
        },
        "blockers": copy.deepcopy(payload["blockers"]),
        "sourceVersions": copy.deepcopy(payload["sourceVersions"]),
    }
    run_manifest = _assert_json_finite(run_manifest, "direct OOF run manifest")
    _write_json(output_path / DIRECT_OOF_RUN_MANIFEST, run_manifest)
    run_manifest_meta = _file_record(output_path / DIRECT_OOF_RUN_MANIFEST)
    # Comprehensive compact summary returned to callers/CLI.
    summary = {
        "packageVersion": DIRECT_OOF_PACKAGE_VERSION,
        "exportVersion": DIRECT_OOF_EXPORT_VERSION,
        "schemaVersion": DIRECT_OOF_SCHEMA_VERSION,
        "candidateId": md.CANDIDATE_ID,
        "candidateVersion": md.CANDIDATE_VERSION,
        "evidenceKind": kind,
        "syntheticOnly": bool(kind == "synthetic_fixture"),
        "notRealEvidence": bool(kind == "synthetic_fixture"),
        "outputPath": str(output_path),
        "manifestSha256": manifest_written["manifestSha256"],
        "files": copy.deepcopy(manifest_written["files"]),
        "runManifestFile": {
            "name": DIRECT_OOF_RUN_MANIFEST,
            "bytes": run_manifest_meta["bytes"],
            "rawSha256": run_manifest_meta["sha256"],
        },
        "membershipFile": copy.deepcopy(payload["membershipFile"]),
        "outcomesFile": copy.deepcopy(payload["outcomesFile"]),
        "caseCount": n_cases,
        "playedVerifiedCaseCount": payload["playedVerifiedCaseCount"],
        "distinctOutcomeCount": payload["distinctOutcomeCount"],
        "distinctPlayedOutcomeCount": payload["distinctPlayedOutcomeCount"],
        "drawCount": draw_count,
        "drawDtype": payload["drawDtype"],
        "caseIdsSha256": payload["caseIdsSha256"],
        "outcomeIdsSha256": payload["outcomeIdsSha256"],
        "rawStatusCounts": payload["rawStatusCounts"],
        "calibratedStatusCounts": payload["calibratedStatusCounts"],
        "tuningSelections": [{
            "selectionId": item["selectionId"],
            "selectionMode": item["selectionMode"],
            "sourceFolds": item["sourceFolds"],
            "sourceThroughDate": item["sourceThroughDate"],
            "sourceInformationCutoff": item.get("sourceInformationCutoff"),
            "maxConsumedLabelAvailableAt": item.get(
                "maxConsumedLabelAvailableAt"),
            "sourceCaseCount": item["sourceCaseCount"],
            "sourceOutcomeCount": item["sourceOutcomeCount"],
            "sourceLabelEvidenceSha256": item.get(
                "sourceLabelEvidenceSha256"),
            "predictionEvidenceSha256": item.get(
                "predictionEvidenceSha256"),
            "diagnosticOnly": item.get("diagnosticOnly"),
            "selectedConfig": item["selectedConfig"],
        } for item in tuning_selections],
        "calibrationMaps": [{
            "calibrationId": item["calibrationId"],
            "mode": item["mode"],
            "calibrationVersion": item.get("calibrationVersion"),
            "sourceFolds": item["sourceFolds"],
            "calibrationInformationCutoff": item.get(
                "calibrationInformationCutoff"),
            "labelResolutionInformationCutoff": item.get(
                "labelResolutionInformationCutoff"),
            "maxConsumedLabelAvailableAt": item.get(
                "maxConsumedLabelAvailableAt"),
            "calibrationArtifactSha256": item.get(
                "calibrationArtifactSha256"),
            "labelEvidenceSha256": item.get("labelEvidenceSha256"),
            "predictionEvidenceSha256": item.get(
                "predictionEvidenceSha256"),
            "authoritativeFitEligible": item.get(
                "authoritativeFitEligible"),
            "diagnosticOnly": item.get("diagnosticOnly"),
            "sampleCaseCount": item.get("sampleCaseCount"),
            "distinctOutcomeCount": item.get("distinctOutcomeCount"),
        } for item in calibration_maps],
        "folds": copy.deepcopy(payload["folds"]),
        "blockers": copy.deepcopy(payload["blockers"]),
        "sourceVersions": copy.deepcopy(payload["sourceVersions"]),
        "identity": copy.deepcopy(run_manifest["identity"]),
        "readBackVerified": True,
        "elapsedSeconds": round(time.perf_counter() - started, 6),
    }
    return _assert_json_finite(summary, "direct OOF summary")


# ---------------------------------------------------------------------------
# Independent validation, loading and reconstruction
def _validate_tuning_selection_membership(selection, block, *,
                                          require_authoritative=False,
                                          evaluated_outcome_ids=None,
                                          weights=None):
    if not isinstance(selection, dict):
        raise DirectOOFError(
            "invalid_tuning_selection", "tuning selection must be a mapping")
    earliest_origin = (block.get("earliestValidationOrigin")
                       or min((replay.canonical_origin(
                           item["case"]["origin"])
                           for item in block.get("cohortEntries") or []),
                           key=replay.parse_timestamp,
                           default=None))
    if selection.get("evidenceContractVersion") != \
            EARLIER_LABEL_CUTOFF_CONTRACT_VERSION:
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection missing earlier-label cutoff contract version")
    cutoff = selection.get("sourceInformationCutoff")
    if cutoff in (None, "") or replay.is_placeholder_cutoff(cutoff):
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection missing non-placeholder sourceInformationCutoff")
    resolved = replay.resolve_cutoff(cutoff, label="tuning sourceInformationCutoff")
    if resolved["dateOnly"]:
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection cutoff must be an exact timestamp")
    if selection.get("sourceInformationCutoffBoundary") not in (None, "") and \
            replay.parse_timestamp(
                selection["sourceInformationCutoffBoundary"]) != \
            replay.parse_timestamp(resolved["boundary"]):
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection cutoff boundary disagrees with cutoff")
    if selection.get("sourceInformationCutoffSemantics") not in (
            None, "", resolved["semantics"]):
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection cutoff semantics disagree with cutoff")
    if selection.get("sourceInformationCutoffDateOnly") is True:
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection cutoff cannot be date-only")
    if earliest_origin is not None:
        if replay.parse_timestamp(resolved["boundary"]) >= \
                replay.parse_timestamp(earliest_origin):
            raise DirectOOFError(
                "tuning_cutoff_leakage",
                "tuning selection cutoff is not strictly before block origin")
    evidence = selection.get("sourceLabelEvidence")
    if not isinstance(evidence, list):
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection missing sourceLabelEvidence")
    if selection.get("sourceLabelEvidenceSha256") != \
            replay.canonical_sha256(evidence):
        raise DirectOOFError(
            "tuning_evidence_hash_mismatch",
            "tuning sourceLabelEvidence hash mismatch")
    exact_case_ids = selection.get("sourceCaseIdsExact")
    exact_outcome_ids = selection.get("sourceOutcomeIdsExact")
    if not isinstance(exact_case_ids, list) or not isinstance(exact_outcome_ids, list):
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection missing exact source membership")
    if set(exact_case_ids) != {str(item.get("caseId")) for item in evidence}:
        raise DirectOOFError(
            "tuning_membership_mismatch",
            "tuning source case IDs disagree with source label evidence")
    if set(exact_outcome_ids) != {str(item.get("outcomeId")) for item in evidence}:
        raise DirectOOFError(
            "tuning_membership_mismatch",
            "tuning source outcome IDs disagree with source label evidence")
    if int(selection.get("sourceCaseCount", -1)) != len(set(exact_case_ids)) or \
            int(selection.get("sourceOutcomeCount", -1)) != len(set(exact_outcome_ids)):
        raise DirectOOFError(
            "tuning_membership_mismatch",
            "tuning source case/outcome counts disagree with membership")
    if selection.get("sourceCaseIdsSha256") != replay.canonical_sha256(
            sorted(exact_case_ids)):
        raise DirectOOFError(
            "tuning_membership_mismatch",
            "tuning source case IDs hash mismatch")
    if selection.get("sourceOutcomeIdsSha256") != replay.canonical_sha256(
            sorted(exact_outcome_ids)):
        raise DirectOOFError(
            "tuning_membership_mismatch",
            "tuning source outcome IDs hash mismatch")
    max_consumed = selection.get("maxConsumedLabelAvailableAt")
    if evidence:
        allowed = replay.parse_timestamp(
            resolved["latestAllowedInputAvailability"])
        computed_max = None
        for entry in evidence:
            if not isinstance(entry, dict):
                raise DirectOOFError(
                    "invalid_tuning_selection",
                    "tuning source label evidence entry must be a mapping")
            for field in ("caseId", "outcomeId", "labelRevisionId",
                          "labelRevisionSource", "labelAvailableAt",
                          "labelStatus", "labelEligibility", "labelAuthority"):
                if entry.get(field) in (None, ""):
                    raise DirectOOFError(
                        "invalid_tuning_selection",
                        f"tuning source label evidence missing {field}")
            if not md._is_sha256_hex(entry.get("labelRevisionHash")):
                raise DirectOOFError(
                    "invalid_tuning_selection",
                    "tuning source label evidence invalid revision hash")
            if entry.get("labelAvailableAt") in (None, "") or \
                    replay._is_date_only_cutoff(entry.get("labelAvailableAt")):
                raise DirectOOFError(
                    "invalid_tuning_selection",
                    "tuning source label evidence requires exact timestamp")
            available = replay.parse_timestamp(entry["labelAvailableAt"])
            if available > allowed:
                raise DirectOOFError(
                    "tuning_label_cutoff_leakage",
                    "tuning source label availability exceeds information cutoff")
            if earliest_origin is not None and available >= \
                    replay.parse_timestamp(earliest_origin):
                raise DirectOOFError(
                    "tuning_label_cutoff_leakage",
                    "tuning source label availability is not strictly before origin")
            if entry.get("labelAuthority") != "authoritative":
                raise DirectOOFError(
                    "invalid_tuning_selection",
                    "tuning source label evidence is not authoritative")
            if computed_max is None or available > replay.parse_timestamp(computed_max):
                computed_max = replay.canonical_timestamp(
                    entry["labelAvailableAt"], label="labelAvailableAt")
        if max_consumed != computed_max:
            raise DirectOOFError(
                "tuning_max_label_mismatch",
                "tuning maxConsumedLabelAvailableAt disagrees with source labels")
        if selection.get("sourceFolds") and any(
                int(fold) >= int(block.get("fold") or 10**6)
                for fold in selection["sourceFolds"]
                if block.get("fold") is not None):
            raise DirectOOFError(
                "tuning_fold_leakage",
                "tuning selection uses same/later fold")
    else:
        if max_consumed is not None and selection.get("selectionMode") == \
                "predeclared_default_no_earlier_tuning_records":
            raise DirectOOFError(
                "tuning_max_label_mismatch",
                "tuning selection has maxConsumedLabelAvailableAt without labels")
    prediction_evidence = selection.get("predictionEvidence")
    if not isinstance(prediction_evidence, dict):
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning selection missing predictionEvidence")
    if selection.get("predictionEvidenceSha256") != \
            replay.canonical_sha256(prediction_evidence):
        raise DirectOOFError(
            "tuning_evidence_hash_mismatch",
            "tuning predictionEvidence hash mismatch")
    if prediction_evidence.get("evidenceContractVersion") != TUNING_EVIDENCE_VERSION:
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning predictionEvidence contract version mismatch")
    if prediction_evidence.get("issuedHistoricalForecast") is not False:
        raise DirectOOFError(
            "invalid_tuning_selection",
            "tuning predictions cannot claim issued historical forecast status")
    # D19: verify every cached prediction set's producing fit identity,
    # feature/scoring/config identity, training membership and chronology.
    source_folds = sorted({int(item) for item in (
        selection.get("sourceFolds") or [])})
    selection_quantiles = selection.get("tuningQuantiles")
    if selection_quantiles is None:
        selection_quantiles = prediction_evidence.get("tuningQuantiles")
    config_predictions = prediction_evidence.get("configPredictions")
    if source_folds and (not isinstance(selection_quantiles, list)
                         or not selection_quantiles):
        raise DirectOOFError(
            "invalid_tuning_fit_evidence",
            "tuning selection missing tuning quantile order")
    legacy_diagnostic = bool(
        selection.get("legacyDiagnosticFitEvidence")
        or prediction_evidence.get("legacyDiagnosticFitEvidence"))
    validated_prediction_sets = 0
    all_prediction_sets_authoritative = False
    if source_folds:
        if not isinstance(config_predictions, dict) or not config_predictions:
            if require_authoritative or selection.get("selectionMode") == \
                    "earlier_folds_pinball":
                raise DirectOOFError(
                    "tuning_fit_evidence_missing",
                    "tuning selection missing per-prediction-set producing fit "
                    "evidence")
        else:
            expected_entries = 0
            authoritative_flags = []
            for key, entry in sorted(config_predictions.items()):
                if not isinstance(entry, dict):
                    raise DirectOOFError(
                        "invalid_tuning_fit_evidence",
                        f"tuning prediction evidence entry {key!r} must be a mapping")
                try:
                    fold = int(entry.get("fold", -1))
                    max_leaf = int(entry.get("maxLeafNodes", -1))
                    min_leaf = int(entry.get("minSamplesLeaf", -1))
                except (TypeError, ValueError) as error:
                    raise DirectOOFError(
                        "invalid_tuning_fit_evidence",
                        f"tuning prediction evidence entry {key!r} invalid fold/config"
                    ) from error
                if fold not in source_folds:
                    raise DirectOOFError(
                        "tuning_fit_identity_mismatch",
                        f"tuning prediction evidence fold {fold} not in "
                        f"sourceFolds {source_folds}")
                if str(key) != f"fold{fold}:{max_leaf}x{min_leaf}":
                    raise DirectOOFError(
                        "tuning_fit_identity_mismatch",
                        f"tuning prediction evidence key {key!r} disagrees with "
                        "fold/config")
                expected_entries += 1
                identity = entry.get("predictionArtifactIdentity")
                minimal_legacy_keys = {
                    "candidateId", "candidateVersion", "fold",
                    "modelConfigSha256", "tuningQuantiles"}
                identity_keys = set(identity) if isinstance(identity, dict) else set()
                is_legacy = bool(
                    not isinstance(identity, dict) or (
                        not identity_keys & {
                            "producerFitEvidenceVersion", "producerFit",
                            "predictionContractVersion",
                            "producerFitManifestSha256",
                            "fitMaxInputAvailability", "trainingCutoff",
                            "trainingCaseIdsSha256",
                            "trainingOutcomeIdsSha256", "snapshotSha256"}
                        and identity_keys.issubset(minimal_legacy_keys)))
                if is_legacy:
                    if require_authoritative:
                        raise DirectOOFError(
                            "non_authoritative_fit_evidence",
                            f"tuning prediction set {key} lacks producing fit "
                            "evidence")
                    if selection.get("authoritativeTuningEvidence") or \
                            prediction_evidence.get("allProducerFitsAuthoritative"):
                        raise DirectOOFError(
                            "tuning_fit_evidence_missing",
                            f"tuning selection claims authoritative producer fit "
                            f"evidence without proof for {key}")
                    legacy_diagnostic = True
                    authoritative_flags.append(False)
                    continue
                origins = sorted({
                    replay.canonical_origin(item.get("origin"))
                    for item in evidence
                    if int(item.get("fold", -1) or -1) == fold
                    and item.get("origin") not in (None, "")})
                if not origins:
                    raise DirectOOFError(
                        "tuning_fit_evidence_missing",
                        f"tuning prediction set {key} has no selecting source "
                        f"label evidence for fold {fold}")
                identity_config = (
                    identity.get("modelConfig")
                    if isinstance(identity, dict) else None)
                selection_config = None
                for config_item in selection.get("configs") or []:
                    if not isinstance(config_item, dict):
                        continue
                    if int(config_item.get("maxLeafNodes", -1)) == max_leaf and \
                            int(config_item.get("minSamplesLeaf", -1)) == min_leaf:
                        selection_config = config_item.get("modelConfig")
                        break
                if selection_config is None and isinstance(
                        selection.get("selectedModelConfig"), dict) and \
                        int(selection.get("selectedConfig", {}).get(
                            "maxLeafNodes", -1)) == max_leaf and \
                        int(selection.get("selectedConfig", {}).get(
                            "minSamplesLeaf", -1)) == min_leaf:
                    selection_config = selection.get("selectedModelConfig")
                expected_config = (selection_config
                                   if isinstance(selection_config, dict)
                                   else identity_config)
                if isinstance(identity, dict) and \
                        identity.get("configKey") not in (None, "") and \
                        [int(v) for v in identity.get("configKey")] != [
                            int(max_leaf), int(min_leaf)]:
                    raise ValueError(
                        "configKey disagrees with fold/config prediction evidence")
                try:
                    summary = md.validate_producing_fit_identity(
                        identity,
                        context=f"tuning selection consumer {key}",
                        expected_identity_sha=entry.get("fitIdentitySha256"),
                        expected_fold=fold,
                        expected_config=expected_config,
                        expected_tuning_quantiles=selection_quantiles,
                        expected_scoring_version=(
                            selection.get("scoringVersion")
                            or prediction_evidence.get("scoringVersion")),
                        expected_scoring_weights=weights,
                        expected_prediction_digest=entry.get(
                            "predictionsContentSha256"),
                        expected_prediction_set_id=entry.get("predictionSetId"),
                        prediction_origins=origins,
                        selecting_origin=earliest_origin,
                        selecting_cutoff=cutoff,
                        require_authoritative=bool(require_authoritative))
                    expected_set_id = (
                        f"tuningpred:{fold}:{max_leaf}x{min_leaf}:"
                        f"{str(entry.get('predictionsContentSha256'))[:16]}")
                    if str(entry.get("predictionSetId")) != expected_set_id:
                        raise ValueError(
                            "predictionSetId disagrees with fold/config/prediction "
                            "digest")
                    if entry.get("producerFitId") not in (
                            None, "", summary.get("producerFitId")):
                        raise ValueError("producerFitId disagrees with identity")
                    if entry.get("fitManifestSha256") not in (
                            None, "", summary.get("producerFitManifestSha256")):
                        raise ValueError(
                            "fitManifestSha256 disagrees with identity")
                    if entry.get("producerFitAuthoritative") is not None and \
                            bool(entry.get("producerFitAuthoritative")) != \
                            bool(summary.get("producerFitAuthoritative")):
                        raise ValueError(
                            "producerFitAuthoritative disagrees with identity")
                except ValueError as error:
                    message = str(error)
                    lowered = message.casefold()
                    if "leakage" in lowered or "not strictly before" in lowered:
                        code = "tuning_fit_cutoff_leakage"
                    elif "non-authoritative" in lowered:
                        code = "non_authoritative_fit_evidence"
                    elif "hash mismatch" in lowered:
                        code = "tuning_fit_identity_hash_mismatch"
                    elif "missing" in lowered:
                        code = "tuning_fit_evidence_missing"
                    else:
                        code = "tuning_fit_identity_mismatch"
                    raise DirectOOFError(
                        code, f"tuning prediction set {key}: {message}") from error
                validated_prediction_sets += 1
                authoritative_flags.append(bool(
                    summary.get("producerFitAuthoritative")))
            if require_authoritative and (validated_prediction_sets !=
                                          expected_entries or not all(
                                              authoritative_flags)):
                raise DirectOOFError(
                    "non_authoritative_fit_evidence",
                    "tuning predictions are not all backed by authoritative "
                    "producing fit evidence")
            all_prediction_sets_authoritative = bool(
                expected_entries and validated_prediction_sets == expected_entries
                and all(authoritative_flags))
            if selection.get("authoritativeTuningEvidence") and not \
                    all_prediction_sets_authoritative:
                raise DirectOOFError(
                    "tuning_fit_evidence_missing",
                    "tuning selection claims authoritative evidence without "
                    "validated authoritative producing fit identities")
    if selection.get("authoritativeTuningEvidence") and legacy_diagnostic:
        raise DirectOOFError(
            "tuning_fit_evidence_missing",
            "tuning selection mixes authoritative claim with legacy diagnostic "
            "producing fits")
    # Exact source outcomes disjoint from evaluated block outcomes.
    block_outcomes = {str(item) for item in (evaluated_outcome_ids or [])}
    block_outcomes |= {str(item["case"]["outcomeId"])
                       for item in block.get("cohortEntries") or []}
    overlap = sorted(set(str(item) for item in exact_outcome_ids) & block_outcomes)
    if overlap:
        raise DirectOOFError(
            "tuning_outcome_overlap",
            f"tuning source outcomes overlap block outcomes {overlap[:3]}")
    excluded_records = selection.get("excludedLabelRecords") or []
    if selection.get("excludedLabelRecordsSha256") not in (None, "") and \
            selection["excludedLabelRecordsSha256"] != \
            replay.canonical_sha256(excluded_records):
        raise DirectOOFError(
            "tuning_evidence_hash_mismatch",
            "tuning excludedLabelRecords hash mismatch")
    if selection.get("excludedLabelCounts") is not None and \
            dict(sorted(Counter(
                str(item.get("reason") or "unknown")
                for item in excluded_records).items())) != dict(
                    selection.get("excludedLabelCounts") or {}):
        # Counts can include target-date/fold exclusions encoded as records;
        # require counts to agree whenever records are retained.
        if excluded_records or selection.get("excludedLabelCounts"):
            raise DirectOOFError(
                "tuning_evidence_hash_mismatch",
                "tuning excludedLabelCounts disagree with excluded records")
    if require_authoritative:
        if selection.get("syntheticOnly") or selection.get("notRealEvidence"):
            raise DirectOOFError(
                "non_authoritative_fit_evidence",
                "synthetic tuning evidence cannot qualify for authoritative export")
        if selection.get("selectionMode") == "earlier_folds_pinball" and \
                (selection.get("diagnosticOnly") or not selection.get(
                    "authoritativeTuningEvidence")):
            raise DirectOOFError(
                "non_authoritative_fit_evidence",
                "tuning selection is not authoritative")
    return True


def _validate_calibration_membership(cal_map, block, *,
                                     require_authoritative=False):
    if not isinstance(cal_map, dict):
        raise DirectOOFError(
            "invalid_calibration_membership",
            "calibration membership must be a mapping")
    mode = cal_map.get("mode")
    if mode == md.CALIBRATION_MODE_NONE:
        if cal_map.get("calibrationInformationCutoff") is not None:
            raise DirectOOFError(
                "invalid_calibration_membership",
                "uncalibrated block carries a calibrationInformationCutoff")
        return True
    if mode != md.CALIBRATION_MODE_PIT:
        raise DirectOOFError(
            "invalid_calibration_membership",
            "unsupported calibration membership mode")
    cal_block = cal_map.get("calibrationBlock")
    try:
        validated_block = md._validate_calibration_block(
            cal_block, require_authoritative=bool(require_authoritative))
    except ValueError as error:
        message = str(error)
        raised_code = ("non_authoritative_fit_evidence"
                       if "authoritative" in message.casefold()
                       else "invalid_calibration_membership")
        raise DirectOOFError(raised_code, message) from error
    for key in ("calibrationInformationCutoff",
                "calibrationInformationCutoffBoundary",
                "calibrationInformationCutoffSource",
                "labelResolutionInformationCutoff",
                "labelResolutionInformationCutoffBoundary",
                "labelResolutionInformationCutoffSource",
                "maxConsumedLabelAvailableAt",
                "calibrationArtifactSha256",
                "labelEvidenceSha256",
                "predictionEvidenceSha256",
                "calibrationOutcomeIds",
                "knotsSha256"):
        left = cal_map.get(key)
        right = validated_block.get(key)
        if key == "calibrationOutcomeIds":
            if list(left or []) != list(right or []):
                raise DirectOOFError(
                    "invalid_calibration_membership",
                    "calibration membership outcome IDs disagree with artifact")
        elif left != right:
            raise DirectOOFError(
                "invalid_calibration_membership",
                f"calibration membership {key} disagrees with calibration artifact")
    if cal_map.get("calibrationId") not in (None, "") and \
            validated_block.get("calibrationId") not in (None, "") and \
            cal_map["calibrationId"] != validated_block["calibrationId"]:
        raise DirectOOFError(
            "invalid_calibration_membership",
            "calibration membership ID disagrees with calibration artifact")
    label_evidence = validated_block.get("labelEvidence") or {}
    revisions = label_evidence.get("labelRevisions") or []
    if validated_block.get("legacyDiagnosticRecords"):
        if cal_map.get("sourceCaseCount") not in (0, None) and not revisions:
            pass
    else:
        source_case_ids = sorted({str(item["caseId"]) for item in revisions})
        source_outcome_ids = sorted({str(item["outcomeId"]) for item in revisions})
        if sorted(cal_map.get("sourceCaseIdsExact") or []) != source_case_ids:
            raise DirectOOFError(
                "invalid_calibration_membership",
                "calibration membership case IDs disagree with label revisions")
        if sorted(cal_map.get("sourceOutcomeIdsExact") or []) != source_outcome_ids:
            raise DirectOOFError(
                "invalid_calibration_membership",
                "calibration membership outcome IDs disagree with label revisions")
        if int(cal_map.get("sourceCaseCount", -1)) != len(revisions) or \
                int(cal_map.get("sourceOutcomeCount", -1)) != len(source_outcome_ids):
            raise DirectOOFError(
                "invalid_calibration_membership",
                "calibration membership counts disagree with label revisions")
        if cal_map.get("sourceCaseIdsSha256") != replay.canonical_sha256(
                source_case_ids):
            raise DirectOOFError(
                "invalid_calibration_membership",
                "calibration membership case IDs hash mismatch")
        if cal_map.get("sourceOutcomeIdsSha256") != replay.canonical_sha256(
                source_outcome_ids):
            raise DirectOOFError(
                "invalid_calibration_membership",
                "calibration membership outcome IDs hash mismatch")
        source_folds = sorted({int(item["fold"]) for item in revisions})
        if sorted(cal_map.get("sourceFolds") or []) != source_folds:
            raise DirectOOFError(
                "invalid_calibration_membership",
                "calibration membership source folds disagree with label revisions")
    excluded_records = cal_map.get("excludedLabelRecords") or []
    if cal_map.get("excludedLabelRecordsSha256") not in (None, "") and \
            cal_map["excludedLabelRecordsSha256"] != replay.canonical_sha256(
                excluded_records):
        raise DirectOOFError(
            "invalid_calibration_membership",
            "calibration excludedLabelRecords hash mismatch")
    if require_authoritative:
        if cal_map.get("syntheticOnly") or cal_map.get("notRealEvidence") or \
                cal_map.get("diagnosticOnly") or not cal_map.get(
                    "authoritativeFitEligible"):
            raise DirectOOFError(
                "non_authoritative_fit_evidence",
                "calibration membership is not authoritative")
    return True


def _resolve_fit_membership_for_case(row_index, arrays, fit_block_meta,
                                     tuning_selections, calibration_maps,
                                     require_authoritative, weights=None):
    fit_index = int(arrays["fitBlockIndex"][row_index])
    if fit_index < 0 or fit_index >= len(fit_block_meta):
        raise DirectOOFError("invalid_fit_block_index",
                             f"row {row_index} fitBlockIndex out of range")
    block = fit_block_meta[fit_index]
    case_id = str(arrays["caseIds"][row_index])
    oid = str(arrays["outcomeIds"][row_index])
    origin = str(arrays["origins"][row_index])
    target_day = str(arrays["targetDates"][row_index])[:10]
    fold_number = int(arrays["foldNumbers"][row_index])
    fold_info = block.get("foldInfo")
    if fold_number >= 0:
        expected_fold = _canonical_fold_spec(fold_number)
        if expected_fold is None:
            raise DirectOOFError(
                "pseudo_fold_substitution",
                f"case {case_id} declares fold {fold_number} outside frozen "
                "rolling fold windows")
        if fold_info and int(fold_info.get("fold", -1)) != fold_number:
            raise DirectOOFError(
                "pseudo_fold_substitution",
                f"case {case_id} fold metadata disagrees with row fold")
        canonical = _canonical_fold_for_date(target_day)
        if canonical is None or int(canonical["fold"]) != fold_number:
            raise DirectOOFError(
                "pseudo_fold_substitution",
                f"case {case_id} targetDate {target_day} is not in canonical "
                f"fold {fold_number} validation window")
    else:
        if _canonical_fold_for_date(target_day) is not None:
            raise DirectOOFError(
                "missing_fold_metadata",
                f"case {case_id} targetDate {target_day} requires canonical "
                "rolling fold metadata")
        if fold_info is not None:
            raise DirectOOFError(
                "pseudo_fold_substitution",
                f"case {case_id} declares fold metadata outside rolling windows")
    # Validate fit manifest against this case origin/fold/outcomes.
    fit_manifest = block["rawFitManifest"]
    calibrated_manifest = block["calibratedFitManifest"]
    selected_manifest = calibrated_manifest if (
        block["calibrationMode"] == md.CALIBRATION_MODE_PIT
        and arrays["calibrationModeCode"][row_index] == 1) else fit_manifest
    if block["calibrationMode"] == md.CALIBRATION_MODE_PIT and \
            arrays["calibrationModeCode"][row_index] != 1:
        raise DirectOOFError(
            "calibration_availability_mismatch",
            f"case {case_id} row calibration code disagrees with block calibration")
    try:
        calibrated_selected = bool(
            block["calibrationMode"] == md.CALIBRATION_MODE_PIT
            and arrays["calibrationModeCode"][row_index] == 1)
        validated = replay.validate_fit_manifest(
            selected_manifest, origin=origin, target_date=target_day,
            fold=(None if calibrated_selected else
                  (fold_info if fold_number >= 0 else None)),
            evaluated_outcome_ids=[oid],
            require_authoritative=bool(require_authoritative),
            context=f"corrected OOF case {case_id}")
        if calibrated_selected and fold_number >= 0:
            replay.validate_information_cutoff(
                selected_manifest["fitInformationCutoff"], origin=origin,
                target_date=target_day,
                fold=fold_info if fold_number >= 0 else None,
                label="fitInformationCutoff",
                context=f"corrected OOF case {case_id} fitManifest")
    except ValueError as error:
        message = str(error)
        lowered = message.casefold()
        if "evaluated outcome" in lowered:
            raise DirectOOFError(
                "target_leakage", f"case {case_id}: {message}") from error
        if "authoritative" in lowered:
            raise DirectOOFError(
                "non_authoritative_fit_evidence",
                f"case {case_id}: {message}") from error
        if ("not strictly before origin" in lowered
                or "fit cutoff" in lowered or "maxinputavailability" in lowered
                or "exceeds fold" in lowered or "validationstart" in lowered):
            raise DirectOOFError(
                "fit_cutoff_leakage", f"case {case_id}: {message}") from error
        raise DirectOOFError(
            "invalid_fit_manifest", f"case {case_id}: {message}") from error
    # Validate tuning and calibration cutoff-bound evidence membership.
    tuning_index = int(arrays["tuningSelectionIndex"][row_index])
    if tuning_index < 0 or tuning_index >= len(tuning_selections):
        raise DirectOOFError("invalid_tuning_index",
                             f"row {row_index} tuningSelectionIndex out of range")
    tuning_selection_map = tuning_selections[tuning_index]
    if block.get("fold") is not None and tuning_selection_map.get("sourceFolds"):
        if any(int(src) >= int(block["fold"])
               for src in tuning_selection_map.get("sourceFolds") or []):
            raise DirectOOFError(
                "tuning_fold_leakage",
                f"case {case_id} tuning uses same/later fold "
                f"{tuning_selection_map.get('sourceFolds')} for fold {block.get('fold')}")
    _validate_tuning_selection_membership(
        tuning_selection_map, block,
        require_authoritative=bool(require_authoritative),
        evaluated_outcome_ids=[oid], weights=weights)
    # Calibration fold leakage is checked with its dedicated error code before
    # full calibration evidence validation.
    cal_index_pre = int(arrays["calibrationMapIndex"][row_index])
    if cal_index_pre < 0 or cal_index_pre >= len(calibration_maps):
        raise DirectOOFError("invalid_calibration_index",
                             f"row {row_index} calibrationMapIndex out of range")
    cal_pre = calibration_maps[cal_index_pre]
    if cal_pre.get("mode") == md.CALIBRATION_MODE_PIT:
        if block.get("fold") is not None:
            if any(int(src) >= int(block["fold"])
                   for src in cal_pre.get("sourceFolds") or []):
                raise DirectOOFError(
                    "calibration_fold_leakage",
                    f"case {case_id} calibration uses same/later fold "
                    f"{cal_pre.get('sourceFolds')} for fold {block['fold']}")
        else:
            if any(int(src) not in EARLIER_FOLDS
                   for src in cal_pre.get("sourceFolds") or []):
                raise DirectOOFError(
                    "calibration_fold_leakage",
                    f"case {case_id} development calibration uses "
                    f"unexpected source folds {cal_pre.get('sourceFolds')}")
    _validate_calibration_membership(
        cal_pre, block, require_authoritative=bool(require_authoritative))
    # Validate the case's input provenance if present (corrected contract).
    case_provenance_check = None
    if isinstance(arrays.get("_caseInputProvenance"), dict):
        case_provenance_check = arrays["_caseInputProvenance"].get(case_id)
    # Calibration cutoff check independent of fit manifest (calibrated rows).
    tuning_index = int(arrays["tuningSelectionIndex"][row_index])
    if tuning_index < 0 or tuning_index >= len(tuning_selections):
        raise DirectOOFError("invalid_tuning_index",
                             f"row {row_index} tuningSelectionIndex out of range")
    if tuning_index != int(block.get("tuningSelectionIndex", -1)):
        raise DirectOOFError(
            "tuning_membership_mismatch",
            f"case {case_id} tuning selection index disagrees with its fit block")
    cal_index = int(arrays["calibrationMapIndex"][row_index])
    if cal_index < 0 or cal_index >= len(calibration_maps):
        raise DirectOOFError("invalid_calibration_index",
                             f"row {row_index} calibrationMapIndex out of range")
    if cal_index != int(block.get("calibrationMapIndex", -1)):
        raise DirectOOFError(
            "calibration_membership_mismatch",
            f"case {case_id} calibration map index disagrees with its fit block")
    expected_mode_code = (1 if block.get("calibrationMode") ==
                          md.CALIBRATION_MODE_PIT else 0)
    if int(arrays["calibrationModeCode"][row_index]) != expected_mode_code:
        raise DirectOOFError(
            "calibration_mode_mismatch",
            f"case {case_id} calibration mode code disagrees with fit block")
    cal_map = calibration_maps[cal_index]
    if cal_map.get("mode") == md.CALIBRATION_MODE_PIT:
        cal_cutoff = cal_map.get("calibrationInformationCutoff")
        if cal_cutoff in (None, ""):
            raise DirectOOFError(
                "missing_calibration_cutoff",
                f"case {case_id} calibrated without cutoff")
        replay.validate_information_cutoff(
            cal_cutoff, origin=origin, label="calibrationInformationCutoff",
            target_date=target_day, fold=None,
            context=f"corrected OOF case {case_id}")
        cal_bounds = cal_map.get("sourceDateRange") or [None, None]
        if cal_bounds[1] is not None and \
                str(cal_bounds[1])[:10] >= target_day:
            raise DirectOOFError(
                "calibration_cutoff_leakage",
                f"case {case_id} calibration source date range is not strictly "
                "before the exported target date")
    return {
        "valid": True,
        "caseId": case_id,
        "blockId": block["blockId"],
        "fitBlockIndex": fit_index,
        "tuningSelectionIndex": int(arrays["tuningSelectionIndex"][row_index]),
        "calibrationMapIndex": cal_index,
        "fitManifestSha256": replay.canonical_sha256(selected_manifest),
        "trainingCutoff": selected_manifest["fitInformationCutoff"],
        "calibrationCutoff": cal_map.get("calibrationInformationCutoff"),
        "fitManifestValidation": validated,
    }


def _canonical_fold_for_date(target_day):
    matches = []
    for item in mf.ROLLING_FOLDS:
        if (str(item["validationStart"])[:10] <= str(target_day)[:10]
                <= str(item["validationEnd"])[:10]):
            matches.append({
                "fold": int(item["fold"]),
                "trainEnd": str(item["trainEnd"])[:10],
                "validationStart": str(item["validationStart"])[:10],
                "validationEnd": str(item["validationEnd"])[:10],
            })
    return matches[0] if len(matches) == 1 else None


def _case_seed_expected(origin, target_day, game_id, player_id,
                        scoring_version, feature_version):
    return int(mf.case_seed(origin, target_day, game_id, player_id,
                            scoring_version, feature_version))


def _validate_exported_arrays_and_membership(
        arrays, fit_block_meta, tuning_selections, calibration_maps, *,
        outcomes=None, weights=None, require_authoritative=False):
    n = int(len(arrays["caseIds"]))
    if n == 0:
        raise DirectOOFError("no_cases", "export contains no cases")
    case_ids = [str(item) for item in arrays["caseIds"]]
    if len(set(case_ids)) != n:
        raise DirectOOFError("duplicate_case_id",
                             "export contains duplicate canonical case IDs")
    pairs = [(str(arrays["outcomeIds"][i]),
              str(arrays["origins"][i])) for i in range(n)]
    if len(set(pairs)) != n:
        raise DirectOOFError("duplicate_outcome_origin",
                             "export contains duplicate outcome/origin pairs")
    if arrays["rawDrawsCents"].shape != (n, ) + (
            arrays["rawDrawsCents"].shape[1],) or \
            arrays["rawDrawsCents"].ndim != 2 or \
            arrays["rawDrawsCents"].shape[1] < MIN_DRAW_COUNT:
        raise DirectOOFError(
            "invalid_draw_shape",
            "draw arrays must be [caseCount, drawCount>=320]")
    if arrays["rawDrawsCents"].shape != arrays["calibratedDrawsCents"].shape:
        raise DirectOOFError("draw_shape_mismatch",
                             "raw and calibrated draw shapes differ")
    quantile_shape = (n, len(md.QUANTILE_GRID))
    if arrays["rawQuantiles"].shape != quantile_shape or \
            arrays["calibratedQuantiles"].shape != quantile_shape:
        raise DirectOOFError("quantile_shape_mismatch",
                             "quantile arrays do not match grid/case count")
    status_names = dict(PREDICTION_STATUS_NAMES)
    sentinel = md.UNAVAILABLE_DRAW_SENTINEL
    for i in range(n):
        case_id = case_ids[i]
        origin = str(arrays["origins"][i])
        target_day = str(arrays["targetDates"][i])[:10]
        # Canonical identity check.
        identity = replay.canonical_identity(
            origin=origin, target_date=target_day,
            game_id=str(arrays["gameIds"][i]),
            player_id=str(arrays["playerIds"][i]))
        if identity["caseId"] != case_id or \
                identity["outcomeId"] != str(arrays["outcomeIds"][i]):
            raise DirectOOFError(
                "canonical_identity_mismatch",
                f"export row {i} case/outcome identity mismatch")
        seed = int(arrays["seeds"][i])
        expected_seed = _case_seed_expected(
            origin, target_day, str(arrays["gameIds"][i]),
            str(arrays["playerIds"][i]), _scoring_version(weights),
            mf.FEATURE_VERSION)
        if seed != expected_seed:
            raise DirectOOFError(
                "seed_mismatch",
                f"case {case_id} seed {seed} disagrees with canonical seed "
                f"{expected_seed}")
        row_membership = _resolve_fit_membership_for_case(
            i, arrays, fit_block_meta, tuning_selections, calibration_maps,
            require_authoritative, weights=weights)
        raw_code = int(arrays["rawPredictionStatusCode"][i])
        cal_code = int(arrays["calibratedPredictionStatusCode"][i])
        if raw_code not in (1, 2, 3, 4) or cal_code not in (1, 2, 3, 4):
            raise DirectOOFError(
                "invalid_status_code",
                f"case {case_id} has invalid prediction status code")
        raw_unavailable = raw_code == 3
        cal_unavailable = cal_code == 3
        raw_draws = arrays["rawDrawsCents"][i]
        cal_draws = arrays["calibratedDrawsCents"][i]
        if raw_unavailable:
            if not np.all(raw_draws == sentinel):
                raise DirectOOFError(
                    "excluded_draw_encoding_mismatch",
                    f"excluded case {case_id} raw draws are not sentinel")
            if not np.all(np.isnan(arrays["rawQuantiles"][i])):
                raise DirectOOFError(
                    "excluded_quantile_encoding_mismatch",
                    f"excluded case {case_id} raw quantiles are not NaN")
        if cal_unavailable:
            if not np.all(cal_draws == sentinel):
                raise DirectOOFError(
                    "excluded_draw_encoding_mismatch",
                    f"excluded case {case_id} calibrated draws are not sentinel")
            if not np.all(np.isnan(arrays["calibratedQuantiles"][i])):
                raise DirectOOFError(
                    "excluded_quantile_encoding_mismatch",
                    f"excluded case {case_id} calibrated quantiles are not NaN")
        for arm, status_code, draws, quantiles in (
                ("raw", raw_code, raw_draws, arrays["rawQuantiles"][i]),
                ("calibrated", cal_code, cal_draws,
                 arrays["calibratedQuantiles"][i])):
            if status_code == 4:
                if not np.all(draws == 0):
                    raise DirectOOFError(
                        "official_zero_draw_invalid",
                        f"case {case_id} official zero {arm} draws are not zero")
                if not np.all(quantiles == 0.0):
                    raise DirectOOFError(
                        "official_zero_quantile_invalid",
                        f"case {case_id} official zero {arm} quantiles not zero")
            elif status_code in (1, 2):
                if np.any(draws == sentinel):
                    raise DirectOOFError(
                        "usable_draw_sentinel",
                        f"usable case {case_id} {arm} carries sentinel draws")
                if not np.all(np.isfinite(quantiles)):
                    raise DirectOOFError(
                        "nonfinite_quantiles",
                        f"usable case {case_id} {arm} has non-finite quantiles")
                if np.any(np.diff(quantiles.astype(np.float64)) < 0):
                    raise DirectOOFError(
                        "nonmonotone_quantiles",
                        f"usable case {case_id} {arm} quantiles are not sorted")
            elif status_code == 3:
                pass
        # Check raw/calibrated statuses agree on usability/availability shape.
        if raw_unavailable != cal_unavailable:
            raise DirectOOFError(
                "status_mismatch",
                f"case {case_id} raw/calibrated availability differs")
        if raw_code == 4 and cal_code != 4:
            raise DirectOOFError(
                "status_mismatch",
                f"case {case_id} official zero status differs across arms")
        # Verify case outcome identity not in training/calibration sets.
        if str(arrays["outcomeIds"][i]) in set(
                row_membership["fitManifestValidation"]["trainingOutcomeIds"]):
            raise DirectOOFError(
                "target_leakage",
                f"case {case_id} target outcome appears in its fit manifest")
        cal_map = calibration_maps[int(arrays["calibrationMapIndex"][i])]
        if str(arrays["outcomeIds"][i]) in set(
                cal_map.get("sourceOutcomeIdsExact") or []):
            raise DirectOOFError(
                "calibration_outcome_leakage",
                f"case {case_id} target outcome appears in its calibration map")
        # Calibration map must be from strictly earlier disjoint folds.
        block = fit_block_meta[row_membership["fitBlockIndex"]]
        fold = block.get("fold")
        if cal_map.get("mode") == md.CALIBRATION_MODE_PIT:
            if fold is not None:
                if any(int(src) >= int(fold)
                       for src in cal_map.get("sourceFolds") or []):
                    raise DirectOOFError(
                        "calibration_fold_leakage",
                        f"case {case_id} calibration uses same/later fold "
                        f"{cal_map.get('sourceFolds')} for fold {fold}")
            else:
                if any(int(src) not in EARLIER_FOLDS
                       for src in cal_map.get("sourceFolds") or []):
                    raise DirectOOFError(
                        "calibration_fold_leakage",
                        f"case {case_id} development calibration uses "
                        f"unexpected source folds {cal_map.get('sourceFolds')}")
        elif fold == 1 and block.get("blockKind") == "earlier_fold":
            # Fold 1 must be uncalibrated (initial fold rule).
            pass
        if fold == 1 and block.get("blockKind") == "earlier_fold" and \
                cal_map.get("mode") != md.CALIBRATION_MODE_NONE:
            raise DirectOOFError(
                "calibration_fold_leakage",
                f"fold 1 case {case_id} must be exported uncalibrated")
    return True


def load_corrected_oof_export(path, *, verify_membership=True,
                              verify_outcomes=True, verify_case_cutoffs=True,
                              require_authoritative=False):
    """Load and independently verify a corrected direct OOF export directory."""
    path = Path(path)
    loaded = mr.load_artifact(path, read_only=True)
    manifest = loaded["manifest"]
    payload = loaded["payload"]
    arrays = loaded["arrays"]
    if payload.get("schemaVersion") != DIRECT_OOF_SCHEMA_VERSION:
        raise DirectOOFError(
            "unsupported_schema",
            f"payload schemaVersion {payload.get('schemaVersion')!r} does not "
            f"match {DIRECT_OOF_SCHEMA_VERSION!r}")
    if payload.get("exportVersion") != DIRECT_OOF_EXPORT_VERSION:
        raise DirectOOFError(
            "unsupported_export_version",
            f"payload exportVersion {payload.get('exportVersion')!r} does not "
            f"match {DIRECT_OOF_EXPORT_VERSION!r}")
    if manifest.get("candidateId") != md.CANDIDATE_ID or \
            payload.get("candidateId") != md.CANDIDATE_ID:
        raise DirectOOFError("candidate_mismatch",
                             "artifact candidateId mismatch")
    if manifest.get("candidateVersion") != DIRECT_OOF_EXPORT_VERSION or \
            payload.get("exportVersion") != manifest.get("candidateVersion"):
        raise DirectOOFError(
            "export_version_mismatch",
            "artifact manifest candidateVersion disagrees with exportVersion")
    if manifest.get("featureVersion") != mf.FEATURE_VERSION or \
            payload.get("featureVersion") != mf.FEATURE_VERSION:
        raise DirectOOFError("feature_version_mismatch",
                             "artifact featureVersion mismatch")
    if payload.get("featureColumnsSha256") != md.EXPECTED_FEATURE_COLUMNS_SHA256:
        raise DirectOOFError("feature_contract_mismatch",
                             "featureColumnsSha256 mismatch")
    weights = dict(payload.get("scoringWeights") or {})
    scoring_version = _scoring_version(weights)
    if payload.get("scoringVersion") != scoring_version or \
            manifest.get("scoringVersion") != scoring_version:
        raise DirectOOFError("scoring_version_mismatch",
                             "artifact scoringVersion mismatch")
    n = int(payload.get("caseCount", -1))
    if n != len(arrays["caseIds"]):
        raise DirectOOFError("case_count_mismatch",
                             "payload caseCount disagrees with arrays")
    if payload.get("drawCount", 0) < MIN_DRAW_COUNT:
        raise DirectOOFError("draw_count_below_minimum",
                             "export drawCount is below 320")
    if require_authoritative:
        if payload.get("evidenceKind") != "real" or \
                payload.get("syntheticOnly") or payload.get("notRealEvidence"):
            raise DirectOOFError(
                "non_authoritative_fit_evidence",
                "synthetic or non-real corrected OOF export cannot qualify "
                "for authoritative consumption")
    arrays_quantiles = arrays["rawQuantiles"]
    if arrays_quantiles.shape != (n, len(md.QUANTILE_GRID)):
        raise DirectOOFError("quantile_shape_mismatch",
                             "rawQuantiles shape mismatch")
    if payload.get("quantileGrid") != [float(q) for q in md.QUANTILE_GRID]:
        raise DirectOOFError("quantile_grid_mismatch",
                             "quantileGrid mismatch")
    if [str(item) for item in arrays["caseIds"]] != sorted(
            str(item) for item in arrays["caseIds"]):
        # Rows are exported in block/date order rather than global sorted
        # order; require unique IDs and per-block canonical order, which the
        # cutoff validation verifies.  Duplicate check happens below.
        pass
    membership_meta = payload.get("membershipFile") or {}
    membership_path = path / str(
        membership_meta.get("name") or DIRECT_OOF_SIDECAR_MEMBERSHIP)
    if verify_membership:
        if not membership_path.is_file():
            raise DirectOOFError(
                "missing_membership_sidecar",
                f"missing {membership_path.name}")
        record = _file_record(membership_path)
        if membership_meta.get("rawSha256") not in (None, "") and \
                record["sha256"] != membership_meta["rawSha256"]:
            raise DirectOOFError("membership_hash_mismatch",
                                 "membership sidecar hash mismatch")
        with gzip.open(membership_path, "rt", encoding="utf-8") as handle:
            membership = json.load(handle)
        if membership.get("membershipVersion") != DIRECT_OOF_MEMBERSHIP_VERSION:
            raise DirectOOFError("membership_version_mismatch",
                                 "membership sidecar version mismatch")
    else:
        membership = None
    outcomes_meta = payload.get("outcomesFile") or {}
    outcomes_path = path / str(
        outcomes_meta.get("name") or DIRECT_OOF_SIDECAR_OUTCOMES)
    outcome_lookup = {}
    if verify_outcomes:
        if not outcomes_path.is_file():
            raise DirectOOFError(
                "missing_outcomes_sidecar", f"missing {outcomes_path.name}")
        record = _file_record(outcomes_path)
        if outcomes_meta.get("rawSha256") not in (None, "") and \
                record["sha256"] != outcomes_meta["rawSha256"]:
            raise DirectOOFError("outcomes_hash_mismatch",
                                 "outcomes sidecar hash mismatch")
        with gzip.open(outcomes_path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record_obj = json.loads(line)
                    outcome_lookup[str(record_obj["outcomeId"])] = record_obj
        expected_oids = sorted(set(
            str(item) for item in arrays["outcomeIds"]))
        if sorted(outcome_lookup) != expected_oids:
            raise DirectOOFError(
                "outcomes_sidecar_mismatch",
                "outcomes sidecar IDs disagree with exported cohort outcomes")
        if outcomes_meta.get("canonicalOutcomeCount") not in (None, ) and \
                int(outcomes_meta["canonicalOutcomeCount"]) != len(outcome_lookup):
            raise DirectOOFError("outcomes_count_mismatch",
                                 "outcomes sidecar count mismatch")
    if verify_case_cutoffs:
        _validate_exported_arrays_and_membership(
            arrays, payload["fitBlocks"], payload["tuningSelections"],
            payload["calibrationMaps"], outcomes=outcome_lookup or None,
            weights=weights, require_authoritative=require_authoritative)
    # Verify run manifest if present.
    run_manifest_path = path / DIRECT_OOF_RUN_MANIFEST
    run_manifest = None
    if run_manifest_path.is_file():
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if run_manifest.get("runManifestVersion") != DIRECT_OOF_MANIFEST_VERSION:
            raise DirectOOFError("unsupported_run_manifest",
                                 "run manifest version mismatch")
        for name, record in (run_manifest.get("files") or {}).items():
            target = path / str(name)
            actual = _file_record(target)
            if not actual["exists"] or actual["sha256"] != record.get("rawSha256"):
                raise DirectOOFError(
                    "run_manifest_file_hash_mismatch",
                    f"run manifest raw hash mismatch for {name}")
        artifact_manifest_recorded = (
            run_manifest.get("artifactManifest") or {}).get("manifestSha256")
        if artifact_manifest_recorded is not None and \
                artifact_manifest_recorded != manifest.get("manifestSha256"):
            raise DirectOOFError(
                "run_manifest_manifest_mismatch",
                "run manifest artifact manifest hash mismatch")
        identity = run_manifest.get("identity") or {}
        if identity.get("identitySha256") != replay.canonical_sha256(
                identity.get("input")):
            raise DirectOOFError("run_manifest_identity_mismatch",
                                 "run manifest identity hash mismatch")
    return {
        "path": str(path),
        "manifest": manifest,
        "payload": payload,
        "arrays": arrays,
        "membership": membership,
        "outcomes": outcome_lookup,
        "runManifest": run_manifest,
        "identitySha256": (
            (run_manifest or {}).get("identity") or {}).get("identitySha256"),
        "scoringWeights": weights,
        "scoringVersion": scoring_version,
    }


def reconstruct_draws_cents(loaded, row_index, *, arm="raw"):
    arrays = loaded["arrays"] if "arrays" in loaded else loaded
    key = ("rawDrawsCents" if arm == "raw" else "calibratedDrawsCents")
    if key not in arrays:
        raise ValueError(f"unknown draw arm: {arm}")
    row = np.asarray(arrays[key][int(row_index)], dtype=np.int64)
    if np.any(row == md.UNAVAILABLE_DRAW_SENTINEL):
        if np.all(row == md.UNAVAILABLE_DRAW_SENTINEL):
            return None
        raise DirectOOFError(
            "mixed_unavailable_sentinel",
            "draw row mixes sentinel and real score cents")
    return row


def reconstruct_score_draws(loaded, row_index, *, arm="raw"):
    """Return exact float score draws reconstructed from score cents."""
    cents = reconstruct_draws_cents(loaded, row_index, arm=arm)
    if cents is None:
        return None
    return [int(value) / 100.0 for value in cents]


def reconstruct_quantiles(loaded, row_index, *, arm="raw"):
    arrays = loaded["arrays"] if "arrays" in loaded else loaded
    key = "rawQuantiles" if arm == "raw" else "calibratedQuantiles"
    return np.asarray(arrays[key][int(row_index)], dtype=np.float64)


def export_identity(loaded):
    run_manifest = loaded.get("runManifest") if isinstance(loaded, dict) else None
    if isinstance(run_manifest, dict) and isinstance(
            run_manifest.get("identity"), dict):
        return copy.deepcopy(run_manifest["identity"])
    payload = loaded["payload"] if isinstance(loaded, dict) else loaded
    identity_input = {
        "exportVersion": payload.get("exportVersion"),
        "candidateId": payload.get("candidateId"),
        "featureVersion": payload.get("featureVersion"),
        "scoringVersion": payload.get("scoringVersion"),
        "drawCount": payload.get("drawCount"),
        "caseCount": payload.get("caseCount"),
        "caseIdsSha256": payload.get("caseIdsSha256"),
        "fitManifestSha256ByBlock": (payload.get("sourceVersions") or {}).get(
            "fitManifestSha256ByBlock"),
    }
    return {"input": identity_input,
            "identitySha256": replay.canonical_sha256(identity_input)}


# ---------------------------------------------------------------------------
# Grading against the corrected released comparator and recent reference
def _case_metrics_with_grid(draws, actual, thresholds, grid_quantiles):
    metrics = mr.case_score_metrics(
        np.asarray(draws, dtype=float), float(actual), thresholds, strict=True)
    grid_values = {
        str(float(q)): float(mr.pinball_loss(
            np.asarray(draws, dtype=float), float(actual), float(q)))
        for q in grid_quantiles
    }
    metrics["meanPinballOverQuantileGrid"] = float(np.mean(list(
        grid_values.values()))) if grid_values else None
    metrics["pinballByQuantileGrid"] = grid_values
    return metrics


def _summarize_arm(rows, *, grid_quantiles):
    records = []
    weights = []
    for row in rows:
        records.append({
            "caseWeight": float(row["weight"]),
            "actual": float(row["actual"]),
            "outcomeId": row["outcomeId"],
            "metrics": row["metrics"],
        })
        weights.append(float(row["weight"]))
    summary = mr.summarize_case_records(records, weights=weights)
    multiplied = {}
    for key in grid_quantiles:
        label = str(float(key))
        total_w = 0.0
        total = 0.0
        for row in rows:
            value = (row["metrics"].get("pinballByQuantileGrid") or {}).get(label)
            if value is None:
                continue
            total += float(row["weight"]) * float(value)
            total_w += float(row["weight"])
        multiplied[label] = total / total_w if total_w > 0 else None
    summary["pinballByQuantileGrid"] = multiplied
    finite_values = [v for v in multiplied.values() if v is not None]
    summary["meanPinballOverQuantileGrid"] = (
        float(np.mean(finite_values)) if finite_values else None)
    if not rows:
        summary["metrics"] = summary.get("metrics") or {}
    return summary


def _group_summaries(rows, *, grid_quantiles, keys):
    output = {}
    for key in keys:
        groups = defaultdict(list)
        for row in rows:
            groups[str(row.get(key) or "unknown")].append(row)
        output[key] = {
            name: _summarize_arm(group, grid_quantiles=grid_quantiles)
            for name, group in sorted(groups.items())
        }
    return output


def _coverage_summary(rows):
    by_status = Counter()
    by_block_status = defaultdict(Counter)
    by_block_reason = defaultdict(Counter)
    by_subgroup_status = defaultdict(Counter)
    for row in rows:
        status = row.get("status")
        by_status[status] += 1
        by_block_status[row.get("blockId")][status] += 1
        reason = row.get("reason")
        if reason:
            by_block_reason[row.get("blockId")][reason] += 1
        for sub_key in ("roleBucket", "historyBucket", "leadBucket"):
            by_subgroup_status[sub_key][(row.get(sub_key), status)] += 1
    subgroup_counts = {}
    for key, counter in by_subgroup_status.items():
        buckets = defaultdict(dict)
        for (bucket, status), count in counter.items():
            buckets[str(bucket)][status] = count
        subgroup_counts[key] = dict(sorted(buckets.items()))
    return {
        "evaluationCases": len(rows),
        "byStatus": dict(sorted(by_status.items())),
        "byBlockAndStatus": {
            str(block): dict(sorted(counter.items()))
            for block, counter in sorted(by_block_status.items())},
        "byBlockAndReason": {
            str(block): dict(sorted(counter.items()))
            for block, counter in sorted(by_block_reason.items())},
        "subgroupStatusCounts": subgroup_counts,
        "playedVerifiedCases": sum(1 for row in rows if row.get("playedVerified")),
    }


def _score_arm_rows(loaded, *, arm, thresholds_by_block,
                    grid_quantiles, status_key, reason_key):
    arrays = loaded["arrays"]
    rows = []
    status_names = dict(PREDICTION_STATUS_NAMES)
    for i in range(len(arrays["caseIds"])):
        case_id = str(arrays["caseIds"][i])
        block_id = str(loaded["payload"]["fitBlocks"][
            int(arrays["fitBlockIndex"][i])]["blockId"])
        status_code = int(arrays[status_key][i])
        status = status_names.get(status_code, "excluded")
        reason_code = int(arrays[reason_key][i])
        reason_labels = loaded["payload"].get("fallbackReasonLabels") or []
        reason = (reason_labels[reason_code - 1]
                  if reason_code > 0 and reason_code <= len(reason_labels)
                  else None)
        target_day = str(arrays["targetDates"][i])[:10]
        played = bool(int(arrays["playedVerified"][i]))
        actual_cents = int(arrays["actualScoreCents"][i])
        actual = (None if actual_cents == md.ACTUAL_SCORE_SENTINEL
                  else actual_cents / 100.0)
        base = {
            "caseId": case_id,
            "outcomeId": str(arrays["outcomeIds"][i]),
            "targetDate": target_day,
            "origin": str(arrays["origins"][i]),
            "blockId": block_id,
            "fold": int(arrays["foldNumbers"][i]),
            "split": str(arrays["splitNames"][i]),
            "roleBucket": str(arrays["roleBuckets"][i]),
            "historyBucket": str(arrays["historyBuckets"][i]),
            "leadBucket": str(arrays["leadBuckets"][i]),
            "weight": float(arrays["caseWeights"][i]),
            "playedVerified": played,
            "status": status,
            "reason": reason,
            "actual": actual,
        }
        draws = reconstruct_score_draws(loaded, i, arm=arm)
        if status == "usable" and played and draws is not None and \
                actual is not None:
            thresholds = thresholds_by_block.get(block_id) or []
            if not thresholds:
                raise DirectOOFError(
                    "thresholds_unavailable",
                    f"block {block_id} has no frozen grading thresholds")
            base["metrics"] = _case_metrics_with_grid(
                draws, actual, thresholds, grid_quantiles)
            base["scored"] = True
        else:
            base["metrics"] = None
            base["scored"] = False
        rows.append(base)
    return rows


def _draws_from_external(entry):
    values = entry.get("scoreDraws")
    if values is None:
        return None
    return [float(item) for item in values]


def _paired_comparison(candidate_rows, reference_rows, *, grid_quantiles,
                       bootstrap_replicates=2000,
                       bootstrap_seed=mr.BOOTSTRAP_SEED):
    cand_by_id = {row["caseId"]: row for row in candidate_rows}
    ref_by_id = {row["caseId"]: row for row in reference_rows}
    common = sorted(set(cand_by_id) & set(ref_by_id))
    pairs = []
    for case_id in common:
        c = cand_by_id[case_id]
        r = ref_by_id[case_id]
        if not c.get("scored") or not r.get("scored"):
            continue
        cm = c["metrics"]
        rm = r["metrics"]
        diffs = {}
        for key in ("crps", "strictBeatBrier", "coverage50", "coverage80",
                    "width50", "width80", "medianMae",
                    "pinballLower10", "pinballUpper90", "pinballMedian",
                    "meanPinballOverQuantileGrid"):
            cval = cm.get(key)
            rval = rm.get(key)
            if cval is None or rval is None:
                continue
            diffs[key] = float(cval) - float(rval)
        # Paired differences for strict beat Brier by threshold.
        cprobs = cm.get("strictBeatProbabilities") or {}
        rprobs = rm.get("strictBeatProbabilities") or {}
        for threshold in sorted(set(cprobs) & set(rprobs)):
            outcome = 1.0 if c["actual"] > float(threshold) else 0.0
            cb = (cprobs[threshold] - outcome) ** 2
            rb = (rprobs[threshold] - outcome) ** 2
            diffs[f"strictBeatBrier@{threshold}"] = float(cb - rb)
        pairs.append({
            "caseId": case_id,
            "targetDate": c["targetDate"],
            "weekBlock": mr._week_block(c["targetDate"]),
            "weight": float(c["weight"]),
            "diffs": diffs,
            "candidateMetrics": cm,
            "referenceMetrics": rm,
        })
    if not pairs:
        return {
            "pairedCaseCount": 0,
            "pairedDistinctOutcomeCount": 0,
            "pairedCaseIdsSha256": replay.canonical_sha256([]),
            "metricDiffs": {},
            "bootstrap": {"cases": 0, "blocks": 0, "replicates": 0,
                          "metrics": {}},
        }
    weight_sum = sum(item["weight"] for item in pairs)
    keys = sorted({key for item in pairs for key in item["diffs"]})
    diffs_summary = {}
    for key in keys:
        weighted = [
            (item["diffs"][key], item["weight"])
            for item in pairs if key in item["diffs"]]
        total_w = sum(w for _, w in weighted)
        diffs_summary[key] = (
            sum(v * w for v, w in weighted) / total_w if total_w > 0 else None)
    bootstrap = mr.paired_block_bootstrap(
        [{"date": item["targetDate"], "weekBlock": item["weekBlock"],
          "weight": item["weight"], "diffs": item["diffs"]}
         for item in pairs],
        replicates=int(bootstrap_replicates), seed=int(bootstrap_seed))
    return {
        "pairedCaseCount": len(pairs),
        "pairedDistinctOutcomeCount": len({
            cand_by_id[item["caseId"]]["outcomeId"] for item in pairs}),
        "pairedWeightSum": weight_sum,
        "pairedCaseIdsSha256": replay.canonical_sha256(
            [item["caseId"] for item in pairs]),
        "metricDiffsMeanCandidateMinusReference": diffs_summary,
        "bootstrap": bootstrap,
    }


def grade_corrected_oof_export(
        export_path, *, comparator_export=None, input_dataset=None,
        allow_diagnostic_comparator=False, allow_historical_reference=False,
        bootstrap_replicates=2000, bootstrap_seed=mr.BOOTSTRAP_SEED,
        recent_reference=True, outcome_records=None, grid_quantiles=None,
        scoring_weights=None, output_path=None):
    """Grade a corrected direct OOF export on identical cases.

    The actual released comparator is required for real grading: a comparator
    export must be supplied, its checksum/schema must validate, its case set
    must be identical to the export case set, and
    ``comparator_gate_status(require_production_reference=True)`` must pass.
    Otherwise the result is returned with explicit blockers and no fabricated
    comparator metrics.  The recent-score reference is always labelled
    separately as a diagnostic.
    """
    loaded = load_corrected_oof_export(export_path)
    payload = loaded["payload"]
    arrays = loaded["arrays"]
    if scoring_weights is not None:
        requested = dict(scoring_weights)
        if _scoring_version(requested) != loaded["scoringVersion"] or \
                replay.canonical_sha256(requested) != replay.canonical_sha256(
                    loaded["scoringWeights"]):
            raise DirectOOFError(
                "scoring_mismatch",
                "grading scoring_weights disagree with the export artifact")
    weights = loaded["scoringWeights"]
    scoring_version = loaded["scoringVersion"]
    grid_quantiles = tuple(grid_quantiles or md.QUANTILE_GRID)
    thresholds_by_block = {}
    for block in payload["fitBlocks"]:
        values = block.get("thresholds") or []
        if not values:
            frozen = (block.get("frozenThresholds") or {}).get("thresholds")
            values = frozen or []
        thresholds_by_block[block["blockId"]] = [float(item) for item in values]
    if not any(thresholds_by_block.values()):
        fallback = (payload.get("thresholds") or {}).get(
            "developmentThresholds") or []
        if fallback:
            for block_id in thresholds_by_block:
                thresholds_by_block[block_id] = [
                    float(item) for item in fallback]
    # Case-level exported outcomes for actual scoring validation.
    outcome_lookup = dict(loaded.get("outcomes") or {})
    if outcome_records:
        outcome_lookup.update({str(k): v for k, v in dict(
            outcome_records).items()})
    raw_rows = _score_arm_rows(
        loaded, arm="raw", thresholds_by_block=thresholds_by_block,
        grid_quantiles=grid_quantiles,
        status_key="rawPredictionStatusCode",
        reason_key="rawFallbackReasonCode")
    calibrated_rows = _score_arm_rows(
        loaded, arm="calibrated", thresholds_by_block=thresholds_by_block,
        grid_quantiles=grid_quantiles,
        status_key="calibratedPredictionStatusCode",
        reason_key="calibratedFallbackReasonCode")
    candidate_export_summary = {
        "raw": {
            "metrics": _summarize_arm(
                [row for row in raw_rows if row.get("scored")],
                grid_quantiles=grid_quantiles),
            "byBlock": _group_summaries(
                [row for row in raw_rows if row.get("scored")],
                grid_quantiles=grid_quantiles, keys=("blockId",)),
            "bySubgroup": _group_summaries(
                [row for row in raw_rows if row.get("scored")],
                grid_quantiles=grid_quantiles,
                keys=("roleBucket", "historyBucket", "leadBucket")),
            "coverage": _coverage_summary(raw_rows),
        },
        "calibrated": {
            "metrics": _summarize_arm(
                [row for row in calibrated_rows if row.get("scored")],
                grid_quantiles=grid_quantiles),
            "byBlock": _group_summaries(
                [row for row in calibrated_rows if row.get("scored")],
                grid_quantiles=grid_quantiles, keys=("blockId",)),
            "bySubgroup": _group_summaries(
                [row for row in calibrated_rows if row.get("scored")],
                grid_quantiles=grid_quantiles,
                keys=("roleBucket", "historyBucket", "leadBucket")),
            "coverage": _coverage_summary(calibrated_rows),
        },
    }
    result = {
        "gradeVersion": DIRECT_OOF_GRADE_VERSION,
        "exportVersion": payload.get("exportVersion"),
        "exportIdentitySha256": loaded.get("identitySha256"),
        "exportManifestSha256": loaded["manifest"].get("manifestSha256"),
        "evidenceKind": payload.get("evidenceKind"),
        "syntheticOnly": bool(payload.get("syntheticOnly")),
        "notRealEvidence": bool(payload.get("notRealEvidence")),
        "candidateId": payload.get("candidateId"),
        "candidateVersion": payload.get("candidateVersion"),
        "scoringVersion": scoring_version,
        "scoringWeights": weights,
        "drawCount": payload.get("drawCount"),
        "caseCount": payload.get("caseCount"),
        "caseIdsSha256": payload.get("caseIdsSha256"),
        "outcomeIdsSha256": payload.get("outcomeIdsSha256"),
        "thresholdsByBlock": thresholds_by_block,
        "candidate": candidate_export_summary,
        "comparator": None,
        "comparatorGate": None,
        "paired": {},
        "recentEmpiricalReference": None,
        "blockers": [],
        "limitations": [
            "No candidate is activated by grading; this is an experimental "
            "comparison record.",
            "The recent-score reference is a diagnostic reference and never "
            "the actual released comparator.",
            "Prospective confirmation and untouched holdout blocks remain "
            "sealed and are not graded here.",
        ],
    }
    # Validate optional comparator export.
    comparator_data = None
    if comparator_export is not None:
        if isinstance(comparator_export, (str, Path)):
            try:
                comparator_data = replay.load_comparator_export(
                    comparator_export, verify_checksum=True)
            except Exception as error:
                result["blockers"].append({
                    "code": "comparator_export_invalid",
                    "message": str(error),
                })
                comparator_data = None
        elif isinstance(comparator_export, dict):
            try:
                replay.validate_comparator_export(comparator_export)
                comparator_data = comparator_export
            except Exception as error:
                result["blockers"].append({
                    "code": "comparator_export_invalid",
                    "message": str(error),
                })
                comparator_data = None
        else:
            result["blockers"].append({
                "code": "comparator_export_invalid",
                "message": "comparator_export must be a path or mapping",
            })
    if comparator_data is None:
        result["blockers"].append({
            "code": "released_comparator_package_blocked",
            "message": (
                "no genuine released comparator export was supplied; zero "
                "candidate-vs-comparator metrics are reported rather than "
                "substituting the recent-score diagnostic or a fixture stub"),
        })
    else:
        source_versions = payload.get("sourceVersions") or {}
        expected_split_version = source_versions.get(
            "correctedSplitManifestVersion") or \
            mr.CORRECTED_SPLIT_MANIFEST_VERSION
        expected_split_sha = source_versions.get(
            "correctedSplitManifestSha256")
        comparator_split_version = comparator_data.get("splitManifestVersion")
        comparator_split_sha = comparator_data.get("splitManifestSha256")
        provider_kind = str(comparator_data.get("providerKind") or "").casefold()
        if comparator_split_version in mr.INCOMPATIBLE_SPLIT_MANIFEST_VERSIONS \
                or (comparator_split_version not in (None, "")
                    and str(comparator_split_version) != str(
                        mr.CORRECTED_SPLIT_MANIFEST_VERSION)):
            result["blockers"].append({
                "code": "comparator_split_manifest_incompatible",
                "message": (
                    "comparator export split manifest version "
                    f"{comparator_split_version!r} is incompatible/rejected; "
                    f"requires {mr.CORRECTED_SPLIT_MANIFEST_VERSION!r}"),
            })
        elif comparator_split_version in (None, "") and \
                provider_kind != "fixture_stub":
            result["blockers"].append({
                "code": "comparator_split_manifest_unbound",
                "message": (
                    "production comparator export must bind the corrected "
                    f"split manifest {mr.CORRECTED_SPLIT_MANIFEST_VERSION!r}"),
            })
        elif comparator_split_sha not in (None, "") and expected_split_sha \
                not in (None, "") and str(comparator_split_sha) != str(
                    expected_split_sha):
            result["blockers"].append({
                "code": "comparator_split_manifest_mismatch",
                "message": (
                    "comparator splitManifestSha256 disagrees with the "
                    "corrected direct OOF export split manifest"),
                "expected": expected_split_sha,
                "observed": comparator_split_sha,
            })
        export_case_ids = sorted(str(item) for item in arrays["caseIds"])
        comparator_case_ids = sorted(
            str(item) for item in comparator_data.get("caseSet") or [])
        if comparator_case_ids != export_case_ids:
            result["blockers"].append({
                "code": "comparator_case_set_mismatch",
                "message": (
                    "comparator export case set is not identical to the "
                    "corrected direct OOF export case set"),
                "exportCaseCount": len(export_case_ids),
                "comparatorCaseCount": len(comparator_case_ids),
                "exportCaseIdsSha256": replay.canonical_sha256(export_case_ids),
                "comparatorCaseIdsSha256": replay.canonical_sha256(
                    comparator_case_ids),
            })
        elif str(comparator_data.get("scoringVersion")) != scoring_version:
            result["blockers"].append({
                "code": "comparator_scoring_mismatch",
                "message": "comparator export scoringVersion disagrees",
            })
        else:
            gate = replay.comparator_gate_status(
                comparator_data,
                require_production_reference=True,
                allow_historical_reference=bool(allow_historical_reference),
                min_eligible_cases=1)
            result["comparatorGate"] = gate
            production_ok = bool(gate.get("pass"))
            if not production_ok and not allow_diagnostic_comparator:
                result["blockers"].append({
                    "code": "released_comparator_gate_failed",
                    "message": (
                        "comparator export does not pass the actual released "
                        "comparator gate; no production comparator metrics are "
                        "reported"),
                    "reasons": list(gate.get("reasons") or []),
                })
            else:
                entries = comparator_data.get("entries") or {}
                comparator_rows = []
                status_names = dict(PREDICTION_STATUS_NAMES)
                for i in range(len(arrays["caseIds"])):
                    case_id = str(arrays["caseIds"][i])
                    entry = entries.get(case_id) or {}
                    coverage_status = str(entry.get("coverageStatus")
                                          or (entry.get("coverage") or {}).get(
                                              "status") or "").casefold()
                    if coverage_status in ("usable", "fallback"):
                        comparator_status = coverage_status
                    elif entry.get("overrideApplied") or \
                            entry.get("externalZeroOverride"):
                        comparator_status = "official_status_zero"
                    else:
                        comparator_status = "excluded"
                    block_id = str(payload["fitBlocks"][
                        int(arrays["fitBlockIndex"][i])]["blockId"])
                    target_day = str(arrays["targetDates"][i])[:10]
                    actual_cents = int(arrays["actualScoreCents"][i])
                    actual = (None if actual_cents == md.ACTUAL_SCORE_SENTINEL
                              else actual_cents / 100.0)
                    played = bool(int(arrays["playedVerified"][i]))
                    row = {
                        "caseId": case_id,
                        "outcomeId": str(arrays["outcomeIds"][i]),
                        "targetDate": target_day,
                        "origin": str(arrays["origins"][i]),
                        "blockId": block_id,
                        "fold": int(arrays["foldNumbers"][i]),
                        "split": str(arrays["splitNames"][i]),
                        "roleBucket": str(arrays["roleBuckets"][i]),
                        "historyBucket": str(arrays["historyBuckets"][i]),
                        "leadBucket": str(arrays["leadBuckets"][i]),
                        "weight": float(arrays["caseWeights"][i]),
                        "playedVerified": played,
                        "status": comparator_status,
                        "reason": (entry.get("coverage") or {}).get("reason"),
                        "actual": actual,
                        "metrics": None,
                        "scored": False,
                    }
                    draws = _draws_from_external(entry)
                    if (comparator_status in ("usable", "fallback") and
                            played and draws is not None and actual is not None):
                        thresholds = thresholds_by_block.get(block_id) or []
                        if thresholds:
                            row["metrics"] = _case_metrics_with_grid(
                                draws, actual, thresholds, grid_quantiles)
                            row["scored"] = True
                    comparator_rows.append(row)
                comparator_summary = {
                    "gatePass": production_ok,
                    "diagnosticOnly": not production_ok,
                    "productionEvidence": production_ok,
                    "label": (
                        "released comparator export"
                        if production_ok else
                        "diagnostic non-production comparator export (fixture/"
                        "unverified; not a release comparator)"),
                    "exportChecksum": comparator_data.get("checksum"),
                    "exportCacheKey": comparator_data.get("cacheKey"),
                    "providerKind": comparator_data.get("providerKind"),
                    "providerId": comparator_data.get("providerId"),
                    "providerVersion": comparator_data.get("providerVersion"),
                    "caseSetSha256": comparator_data.get("caseSetSha256"),
                    "metrics": _summarize_arm(
                        [row for row in comparator_rows if row.get("scored")],
                        grid_quantiles=grid_quantiles),
                    "byBlock": _group_summaries(
                        [row for row in comparator_rows if row.get("scored")],
                        grid_quantiles=grid_quantiles, keys=("blockId",)),
                    "bySubgroup": _group_summaries(
                        [row for row in comparator_rows if row.get("scored")],
                        grid_quantiles=grid_quantiles,
                        keys=("roleBucket", "historyBucket", "leadBucket")),
                    "coverage": _coverage_summary(comparator_rows),
                }
                result["comparator"] = comparator_summary
                if not production_ok:
                    result["blockers"].append({
                        "code": "diagnostic_comparator_used_not_production",
                        "message": (
                            "comparator metrics computed only for synthetic "
                            "diagnostic contract testing; gate reasons: "
                            + ", ".join(gate.get("reasons") or [])),
                    })
                result["paired"]["rawVsComparator"] = _paired_comparison(
                    raw_rows, comparator_rows, grid_quantiles=grid_quantiles,
                    bootstrap_replicates=bootstrap_replicates,
                    bootstrap_seed=bootstrap_seed)
                result["paired"]["calibratedVsComparator"] = _paired_comparison(
                    calibrated_rows, comparator_rows,
                    grid_quantiles=grid_quantiles,
                    bootstrap_replicates=bootstrap_replicates,
                    bootstrap_seed=bootstrap_seed)
    # Recent-score diagnostic reference (separately labelled).
    if recent_reference:
        dataset_outcomes = {}
        if outcome_lookup:
            dataset_outcomes = outcome_lookup
        if input_dataset is not None:
            dataset = mf.read_feature_dataset(input_dataset)
            dataset_outcomes = dataset["outcomes"]
        if not dataset_outcomes:
            result["blockers"].append({
                "code": "recent_reference_unavailable",
                "message": (
                    "recent-score reference requires outcome history; supply "
                    "input_dataset or outcome_records"),
            })
        else:
            try:
                baseline = mr.RecentEmpiricalBaseline(
                    dataset_outcomes, scoring_weights=dict(weights))
                recent_rows = []
                for i in range(len(arrays["caseIds"])):
                    case = {
                        "caseId": str(arrays["caseIds"][i]),
                        "outcomeId": str(arrays["outcomeIds"][i]),
                        "playerId": str(arrays["playerIds"][i]),
                        "gameId": str(arrays["gameIds"][i]),
                        "origin": str(arrays["origins"][i]),
                        "targetDate": str(arrays["targetDates"][i])[:10],
                        "featureVersion": mf.FEATURE_VERSION,
                        "scoringVersion": scoring_version,
                    }
                    seed = int(arrays["seeds"][i])
                    try:
                        output = baseline.predict(
                            case, draw_count=int(payload["drawCount"]),
                            seed=seed, scoring_weights=dict(weights))
                        if not isinstance(output, dict):
                            status = "excluded"
                            draws = None
                        else:
                            coverage = output.get("coverage")
                            status = (
                                str(coverage.get("status") or "usable")
                                if isinstance(coverage, dict) else "usable")
                            raw_draws = output.get("scoreDraws")
                            draws = (
                                [float(item) for item in raw_draws]
                                if raw_draws is not None else None)
                    except Exception:
                        status = "excluded"
                        draws = None
                    block_id = str(payload["fitBlocks"][
                        int(arrays["fitBlockIndex"][i])]["blockId"])
                    actual_cents = int(arrays["actualScoreCents"][i])
                    actual = (None if actual_cents == md.ACTUAL_SCORE_SENTINEL
                              else actual_cents / 100.0)
                    played = bool(int(arrays["playedVerified"][i]))
                    row = {
                        "caseId": case["caseId"],
                        "outcomeId": case["outcomeId"],
                        "targetDate": case["targetDate"],
                        "blockId": block_id,
                        "weight": float(arrays["caseWeights"][i]),
                        "playedVerified": played,
                        "status": status,
                        "actual": actual,
                        "metrics": None,
                        "scored": False,
                    }
                    if status in ("usable", "fallback") and played and \
                            draws is not None and actual is not None:
                        thresholds = thresholds_by_block.get(block_id) or []
                        if thresholds:
                            row["metrics"] = _case_metrics_with_grid(
                                draws, actual, thresholds, grid_quantiles)
                            row["scored"] = True
                    recent_rows.append(row)
                result["recentEmpiricalReference"] = {
                    "label": (
                        "RecentEmpiricalBaseline diagnostic reference "
                        "(strictly earlier recent scores; never the released "
                        "comparator)"),
                    "diagnosticOnly": True,
                    "releasedComparator": False,
                    "baselineKind": mr.EMPIRICAL_BASELINE_KIND,
                    "metrics": _summarize_arm(
                        [row for row in recent_rows if row.get("scored")],
                        grid_quantiles=grid_quantiles),
                    "byBlock": _group_summaries(
                        [row for row in recent_rows if row.get("scored")],
                        grid_quantiles=grid_quantiles, keys=("blockId",)),
                    "bySubgroup": _group_summaries(
                        [row for row in recent_rows if row.get("scored")],
                        grid_quantiles=grid_quantiles,
                        keys=("roleBucket", "historyBucket", "leadBucket")),
                    "coverage": _coverage_summary(recent_rows),
                }
                result["paired"]["rawVsRecentReference"] = _paired_comparison(
                    raw_rows, recent_rows, grid_quantiles=grid_quantiles,
                    bootstrap_replicates=bootstrap_replicates,
                    bootstrap_seed=bootstrap_seed)
                result["paired"]["calibratedVsRecentReference"] = \
                    _paired_comparison(
                        calibrated_rows, recent_rows,
                        grid_quantiles=grid_quantiles,
                        bootstrap_replicates=bootstrap_replicates,
                        bootstrap_seed=bootstrap_seed)
            except Exception as error:
                result["blockers"].append({
                    "code": "recent_reference_failed",
                    "message": str(error),
                })
    # Determine overall status.
    if (payload.get("evidenceKind") == "real" and
            (result["comparator"] is None or
             not (result["comparator"] or {}).get("productionEvidence"))):
        result["status"] = "blocked_released_comparator_gate"
    elif result["comparator"] is not None and \
            result["comparator"].get("productionEvidence"):
        result["status"] = "graded_against_released_comparator"
    else:
        result["status"] = "candidate_diagnostics_only_comparator_blocked"
    result = _assert_json_finite(result, "corrected OOF grade result")
    if output_path is not None:
        _write_json(output_path, result)
    return result


# ---------------------------------------------------------------------------
# A10a transfer adapter
def build_a10_component_bundle(
        export_path, *, component_id="task2_direct_score",
        component_version=None, draws="raw", evidence_kind=None,
        include_fit_manifests=True):
    """Build an A10a component bundle mapping from a corrected OOF export.

    The returned mapping preserves score-only representation, per-case fit
    manifests/cutoffs, canonical identity/fold metadata, outcome records and
    coverage statuses for A10a validation and A10b mixture-loss computation.
    """
    if draws not in ("raw", "calibrated"):
        raise ValueError("draws must be raw or calibrated")
    loaded = load_corrected_oof_export(export_path)
    payload = loaded["payload"]
    arrays = loaded["arrays"]
    outcomes = loaded["outcomes"]
    component_version = component_version or payload["exportVersion"]
    source_evidence = payload.get("evidenceKind") or "synthetic_fixture"
    if evidence_kind is not None:
        norm = _normalize_evidence_kind(evidence_kind)
        package_kind = ("synthetic_fixture" if norm == "synthetic_fixture"
                        else "real")
    else:
        package_kind = ("synthetic_fixture"
                        if payload.get("syntheticOnly") else "real")
    status_names = dict(PREDICTION_STATUS_NAMES)
    reason_labels = payload.get("fallbackReasonLabels") or []
    records = []
    fit_manifests_by_fold = {}
    for block in payload["fitBlocks"]:
        if block.get("fold") is not None:
            fit_manifests_by_fold[str(int(block["fold"]))] = copy.deepcopy(
                block["rawFitManifest"])
    draw_count = int(payload["drawCount"])
    for i in range(len(arrays["caseIds"])):
        case_id = str(arrays["caseIds"][i])
        outcome_id = str(arrays["outcomeIds"][i])
        origin = str(arrays["origins"][i])
        target_day = str(arrays["targetDates"][i])[:10]
        fold_number = int(arrays["foldNumbers"][i])
        block = payload["fitBlocks"][int(arrays["fitBlockIndex"][i])]
        block_id = block["blockId"]
        fit_manifest = copy.deepcopy(
            block["calibratedFitManifest"]
            if draws == "calibrated" and
            block["calibrationMode"] == md.CALIBRATION_MODE_PIT
            else block["rawFitManifest"])
        status_code = int(arrays[
            ("rawPredictionStatusCode" if draws == "raw"
             else "calibratedPredictionStatusCode")][i])
        status = status_names.get(status_code, "excluded")
        reason_code = int(arrays[
            ("rawFallbackReasonCode" if draws == "raw"
             else "calibratedFallbackReasonCode")][i])
        reason = (reason_labels[reason_code - 1]
                  if reason_code > 0 and reason_code <= len(reason_labels)
                  else None)
        seed = int(arrays["seeds"][i])
        base_prediction = {
            "candidateId": component_id,
            "candidateVersion": component_version,
            "outputKind": "score_only",
            "scoringVersion": payload["scoringVersion"],
            "featureVersion": payload["featureVersion"],
            "origin": origin,
            "gameId": str(arrays["gameIds"][i]),
            "playerId": str(arrays["playerIds"][i]),
            "seed": seed,
            "trainingCutoff": fit_manifest["fitInformationCutoff"],
            "fitManifest": copy.deepcopy(fit_manifest),
            "artifactCutoffs": copy.deepcopy(
                fit_manifest.get("artifactCutoffs") or {}),
        }
        if status == "usable":
            draws_list = reconstruct_score_draws(loaded, i, arm=draws)
            if draws_list is None:
                raise DirectOOFError(
                    "usable_draw_reconstruction_failed",
                    f"case {case_id} usable status has no reconstructible draws")
            prediction = {
                **base_prediction,
                "status": "usable",
                "forecastBasis": (
                    "direct_gbdt_quantile_calibrated_inverse_cdf"
                    if draws == "calibrated" and
                    block["calibrationMode"] == md.CALIBRATION_MODE_PIT
                    else "direct_gbdt_quantile_inverse_cdf"),
                "coverage": {
                    "status": "usable",
                    "reason": "valid_features_after_training_cutoff",
                },
                "scoreDraws": draws_list,
                "drawCount": draw_count,
                "fallback": False,
            }
            if draws == "calibrated" and \
                    block["calibrationMode"] == md.CALIBRATION_MODE_PIT:
                prediction["calibrationInformationCutoff"] = block.get(
                    "calibrationInformationCutoff")
        elif status == "official_status_zero":
            prediction = {
                **base_prediction,
                "status": "official_status_zero",
                "forecastBasis": "official_status_zero",
                "overrideApplied": True,
                "coverage": {
                    "status": "official_status_zero",
                    "reason": "official_status_override",
                    "overrideApplied": True,
                },
                "scoreDraws": [0.0] * draw_count,
                "drawCount": draw_count,
                "fallback": False,
            }
        else:
            prediction = {
                **base_prediction,
                "status": "excluded",
                "excluded": True,
                "available": False,
                "reason": reason or "unavailable",
                "reasonCode": reason or "unavailable",
                "coverage": {
                    "status": "excluded",
                    "reason": reason or "unavailable",
                },
                "evidenceError": {
                    "reasonCode": reason or "unavailable",
                    "reason": reason or "unavailable",
                },
                "fallback": False,
            }
        case_strata = {
            "roleBucket": str(arrays["roleBuckets"][i]),
            "historyBucket": str(arrays["historyBuckets"][i]),
            "leadBucket": str(arrays["leadBuckets"][i]),
        }
        record = {
            "caseId": case_id,
            "outcomeId": outcome_id,
            "origin": origin,
            "targetDate": target_day,
            "gameId": str(arrays["gameIds"][i]),
            "playerId": str(arrays["playerIds"][i]),
            "featureVersion": payload["featureVersion"],
            "originVersion": payload["originVersion"],
            "leagueId": payload.get("league") or mr.PRIMARY_LEAGUE["leagueId"],
            "scoringVersion": payload["scoringVersion"],
            "caseWeight": float(arrays["caseWeights"][i]),
            "outOfFold": True,
            "fold": fold_number if fold_number >= 0 else None,
            "foldInfo": (block.get("foldInfo") if fold_number >= 0 else None),
            "split": str(arrays["splitNames"][i]),
            "evaluationSplit": str(arrays["splitNames"][i]),
            "trainingCutoff": fit_manifest["fitInformationCutoff"],
            "fitManifest": copy.deepcopy(fit_manifest),
            "artifactCutoffs": copy.deepcopy(
                fit_manifest.get("artifactCutoffs") or {}),
            "calibrationCutoff": block.get("calibrationInformationCutoff"),
            "roleBucket": case_strata["roleBucket"],
            "historyBucket": case_strata["historyBucket"],
            "leadBucket": case_strata["leadBucket"],
            "originLeadHours": None,
            "outcome": copy.deepcopy(outcomes[outcome_id]),
            "prediction": prediction,
            "blockId": block_id,
        }
        if draws == "calibrated" and \
                block["calibrationMode"] == md.CALIBRATION_MODE_PIT:
            record["calibrationMode"] = block["calibrationMode"]
        # Attach A04a prediction outcome structure for available predictions.
        if status != "excluded":
            try:
                prediction["predictionOutcome"] = mpc.build_prediction_outcome(
                    prediction,
                    scoring_weights=payload["scoringWeights"],
                    scoring_version=payload["scoringVersion"])
            except Exception:
                # A10a validates canonical semantics itself; if the shared
                # builder needs extra case context, leave it absent.
                pass
        records.append(record)
    from . import ml_ensemble as _me
    bundle = {
        "bundleVersion": _me.BUNDLE_VERSION,
        "componentId": component_id,
        "componentVersion": component_version,
        "componentRole": component_id,
        "outputKind": "score_only",
        "leagueId": payload.get("league") or mr.PRIMARY_LEAGUE["leagueId"],
        "scoringVersion": payload["scoringVersion"],
        "scoringWeights": copy.deepcopy(payload["scoringWeights"]),
        "featureVersion": payload["featureVersion"],
        "originVersion": payload["originVersion"],
        "replayVersion": mr.REPLAY_VERSION,
        "outputContractVersion": mr.OUTPUT_CONTRACT_VERSION,
        "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        "outOfFold": True,
        "trainingCutoff": None,
        "sourceVersions": copy.deepcopy(payload["sourceVersions"]),
        "provenance": {
            "source": "a07_corrected_direct_oof_export",
            "exportIdentitySha256": loaded.get("identitySha256"),
            "drawsVariant": draws,
            "syntheticOnly": bool(payload.get("syntheticOnly")),
            "notRealEvidence": bool(payload.get("notRealEvidence")),
            "evidenceKind": package_kind,
        },
        "cases": records,
    }
    if include_fit_manifests:
        bundle["fitManifests"] = fit_manifests_by_fold
    return bundle


# ---------------------------------------------------------------------------
# CLI
def _load_dataset_and_manifest(input_path, corrected_manifest_path=None):
    dataset = mf.read_feature_dataset(input_path)
    corrected = None
    manifest = dataset.get("manifest")
    if corrected_manifest_path:
        corrected = json.loads(Path(corrected_manifest_path).read_text(
            encoding="utf-8"))
    elif isinstance(manifest, dict) and manifest.get(
            "splitManifestVersion") == mr.CORRECTED_SPLIT_MANIFEST_VERSION:
        corrected = manifest
    elif isinstance(manifest, dict) and isinstance(
            manifest.get("correctedManifest"), dict):
        corrected = manifest["correctedManifest"]
    if corrected is None:
        raise DirectOOFError(
            "missing_corrected_manifest",
            "dataset manifest is not an A01b corrected split manifest; "
            "rebuild with ml build-corrected-features or pass --corrected-manifest")
    return dataset, corrected, manifest


def cli_command(options):
    action = getattr(options, "ml_action", None)
    if action == "direct-oof-export":
        dataset, corrected, manifest = _load_dataset_and_manifest(
            options.input,
            getattr(options, "corrected_manifest", None))
        weights = scoring_weights_for_label(
            getattr(options, "scoring", "primary"))
        conn = None
        store = None
        try:
            revision_db = getattr(options, "revision_db", None)
            if revision_db:
                uri = "file:" + str(Path(revision_db).resolve()) + "?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                store = mf.OutcomeRevisionStore(conn)
            overrides = {}
            if getattr(options, "max_iter", None) is not None:
                overrides["max_iter"] = int(options.max_iter)
            summary = fit_and_export_corrected_oof(
                dataset["cases"], dataset["outcomes"],
                feature_matrix=dataset.get("features"),
                dataset_manifest=manifest, corrected_manifest=corrected,
                output_dir=options.output,
                scoring_weights=weights,
                draw_count=int(getattr(options, "draw_count", 320) or 320),
                evidence_kind=getattr(options, "evidence_kind", "real"),
                revision_store=store,
                require_authoritative=(
                    True if getattr(options, "require_authoritative", False)
                    or str(getattr(options, "evidence_kind", "real")) == "real"
                    else False),
                model_config_overrides=overrides,
                execution_timestamp=getattr(options, "execution_timestamp", None))
        finally:
            if conn is not None:
                conn.close()
        if getattr(options, "output_json", None):
            _write_json(options.output_json, summary)
        return summary
    if action == "direct-oof-grade":
        result = grade_corrected_oof_export(
            options.export,
            comparator_export=getattr(options, "comparator_export", None),
            input_dataset=getattr(options, "input", None),
            allow_diagnostic_comparator=bool(
                getattr(options, "allow_diagnostic_comparator", False)),
            allow_historical_reference=bool(
                getattr(options, "allow_historical_reference", False)),
            bootstrap_replicates=int(
                getattr(options, "bootstrap_replicates", 2000) or 2000),
            bootstrap_seed=int(
                getattr(options, "bootstrap_seed", mr.BOOTSTRAP_SEED)
                or mr.BOOTSTRAP_SEED),
            recent_reference=not bool(
                getattr(options, "skip_recent_reference", False)),
            output_path=getattr(options, "output", None))
        return result
    raise ValueError(f"unknown direct OOF subcommand: {action!r}")
