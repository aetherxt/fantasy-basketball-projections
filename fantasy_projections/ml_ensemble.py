"""Experimental Part II task 8 distribution ensemble weights and samplers.

This module owns:

* validation/loading of versioned component distribution bundles for the
  unchanged released baseline plus chronological out-of-fold predictions from
  Part II tasks 2, 3 and 7,
* the simplex-constrained mean-CRPS ensemble weight optimizer with the
  predeclared penalty ``lambda * ||w - w_equal||^2`` and exact pair-expectation
  terms ``A_i = mean|X_i - y|`` and ``B_ij = mean|X_i - X_j|``,
* deterministic mixture samplers for score-only and rescoreable box-score
  ensembles (component selection by fixed weights, whole coherent box lines for
  the rescoreable ensemble, no synthetic box scores for direct score draws),
* missing-component fallback policies with recorded effective weights/coverage,
* weekly path sampling that keeps the independent played-game default and an
  explicit, gate-reopening persistence diagnostic,
* predeclared primary/secondary gate evaluation with paired week-block
  bootstrap, subgroup minima and fallback/usable accounting, and
* compact versioned weight/calibration metadata artifacts.

No production default, API, service or migration behavior is changed here.
Imports of optional numerical dependencies (SciPy) are lazy.  Raw predictive
draws are never stored in durable artifacts.
"""
from __future__ import annotations

import copy
import hashlib
import gzip
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import grading_evidence
from . import ml_candidate_identity as mci
from . import ml_evidence_kind as mek
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

# A16a compatibility bump: component bundle validation, whole-box rescoring
# and calibrated/exported draws now carry aligned fractional minutes; cached
# count-only ensemble artifacts are invalidated.
ENSEMBLE_VERSION = "part2-task8-ensemble-3"
WEIGHT_METADATA_VERSION = "part2-task8-ensemble-weights-3"
CALIBRATION_METADATA_VERSION = "part2-task8-calibration-3"
ENSEMBLE_INPUT_CONTRACT_VERSION = "part2-task8-ensemble-input-3"
METADATA_SOURCE_IDENTITY_VERSION = "ensemble-metadata-source-identity-1"
METADATA_SOURCE_IDENTITY_SCOPE = "ensemble_metadata"
METADATA_CANDIDATE_ID = "part2-task8_distribution_ensemble"
SYNTHETIC_FIXTURE_VERSION = "part2-task8-synthetic-fixture-2"
GATE_POLICY_VERSION = mr.RELEASE_GATE_POLICY_VERSION
FROZEN_GATE_CRITERIA = mr.frozen_release_gate_criteria()
FROZEN_GATE_CRITERIA_SHA256 = mr.frozen_release_gate_sha256()
BOOTSTRAP_SEED = 20261220
BOOTSTRAP_REPLICATES = 2000
LAMBDA_MULTIPLIERS = (0.0, 0.01, 0.05, 0.10)
DEVELOPMENT_THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
DEVELOPMENT_THRESHOLD_SOURCE = {
    "source": "task1_frozen_threshold_block",
    "split": "development",
    "sourceSplitNames": ["training"],
    "sourceThrough": "2026-04-12",
    "sourceOutcomeCount": 26649,
    "quantiles": [0.5, 0.75, 0.85, 0.9],
    "strictRule": "FPTS > threshold (ties do not beat)",
}
DEFAULT_COMPONENTS = {
    "baseline": "released_baseline",
    "direct": "task2_direct_score",
    "forest": "task3_forest_box",
    "boosted": "task7_boosted_coherent",
}
DEFAULT_BASELINE_COMPONENT = DEFAULT_COMPONENTS["baseline"]
FALLBACK_POLICIES = ("renormalize", "baseline_fallback")
ENSEMBLE_KINDS = ("score_only", "rescoreable_box")
REAL_EVIDENCE_KINDS = ("real", "observed_real", "genuine_real")
ACTIVATION_BLOCK_NAMES = ("development", "confirmation", "untouchedHoldout")

# Predeclared corrected chronological blocks (B05).  Corrected retrospective
# development includes the already-inspected Dec 1-15 extension as a
# diagnostic subset without double counting; it is never untouched evidence.
# Confirmation (Dec 16-Jan 31) and untouched holdout (Feb 1-Mar 31) remain
# strictly future and separate.  The historical Oct 1-Nov 30 declaration is
# preserved for old reports in historicalDeclarations.
PREDECLARED_BLOCKS = {
    "development": {
        "start": mr.DEVELOPMENT_EXTENSION_WINDOW[0],
        "end": mr.DEVELOPMENT_EXTENSION_WINDOW[1],
        "role": "retrospective_development_validation_after_earlier_fold_fit",
        "source": "corrected_chronological_predeclaration_3",
        "status": "retrospective_diagnostic_development_with_inspected_extension",
        "diagnosticOnly": True,
        "neverUntouchedEvaluation": True,
        "untouchedHoldout": False,
        "originalWindow": {
            "start": mr.HISTORICAL_DEVELOPMENT_WINDOW[0],
            "end": mr.HISTORICAL_DEVELOPMENT_WINDOW[1],
        },
        "extensionWindow": {
            "start": mr.HISTORICAL_RESERVED_DIAGNOSTIC_WINDOW[0],
            "end": mr.HISTORICAL_RESERVED_DIAGNOSTIC_WINDOW[1],
        },
        "extensionDiagnosticSubset": mr.corrected_development_diagnostic_subset(),
    },
    "earlierSelectionFolds": [dict(item) for item in mf.ROLLING_FOLDS[:4]],
    "confirmation": {
        "start": mr.CONFIRMATION_WINDOW[0],
        "end": mr.CONFIRMATION_WINDOW[1],
        "role": "new_untouched_confirmation_block",
        "status": "pending_unobserved_future_block",
        "diagnosticOnly": False,
        "untouchedHoldout": False,
        "neverUsedForTuning": True,
        "note": ("strictly after the saved 2026-12-15 database cutoff; never "
                 "inspected for task 8 selection; >=4 distinct NBA weeks and "
                 ">=200 distinct matched played outcomes required"),
    },
    "untouchedHoldout": {
        "start": mr.UNTOUCHED_HOLDOUT_WINDOW[0],
        "end": mr.UNTOUCHED_HOLDOUT_WINDOW[1],
        "role": "final_untouched_holdout_block",
        "status": "pending_unobserved_future_block",
        "diagnosticOnly": False,
        "untouchedHoldout": True,
        "neverUsedForTuning": True,
        "note": ("disjoint future block opened only after confirmation passes; "
                 "weights/thresholds/tolerances frozen before opening"),
    },
    "historicalDeclarations": mr.historical_predeclaration_reference(),
}

PREDECLARED_GATE = {
    "developmentMinDistinctOutcomes": FROZEN_GATE_CRITERIA[
        "developmentMinDistinctOutcomes"],
    "developmentMinWeeks": FROZEN_GATE_CRITERIA["developmentMinWeeks"],
    "confirmationMinDistinctOutcomes": FROZEN_GATE_CRITERIA[
        "confirmationMinDistinctOutcomes"],
    "confirmationMinWeeks": FROZEN_GATE_CRITERIA["confirmationMinWeeks"],
    "untouchedHoldoutMinDistinctOutcomes": FROZEN_GATE_CRITERIA[
        "untouchedHoldoutMinDistinctOutcomes"],
    "untouchedHoldoutMinWeeks": FROZEN_GATE_CRITERIA[
        "untouchedHoldoutMinWeeks"],
    "realEvidenceMinDrawsPerComponent": FROZEN_GATE_CRITERIA[
        "realEvidenceMinDrawsPerComponent"],
    "minCrpsImprovementRelative": FROZEN_GATE_CRITERIA[
        "minCrpsImprovementRelative"],
    "maxMeanStrictBrierDeterioration": FROZEN_GATE_CRITERIA[
        "maxMeanStrictBrierDeterioration"],
    "maxCoverageErrorWorseThanBaseline": FROZEN_GATE_CRITERIA[
        "maxCoverageErrorWorseThanBaseline"],
    "coverageNominal": copy.deepcopy(FROZEN_GATE_CRITERIA["coverageNominal"]),
    "bootstrapReplicates": FROZEN_GATE_CRITERIA["bootstrapReplicates"],
    "bootstrapSeed": FROZEN_GATE_CRITERIA["bootstrapSeed"],
    "bootstrapCrpsCiUpperMaxExclusive": FROZEN_GATE_CRITERIA[
        "bootstrapCrpsCiUpperMaxExclusive"],
    "subgroupMinDistinctOutcomes": FROZEN_GATE_CRITERIA[
        "subgroupMinDistinctOutcomes"],
    "subgroupMinWeeks": FROZEN_GATE_CRITERIA["subgroupMinWeeks"],
    "subgroupStrata": tuple(FROZEN_GATE_CRITERIA["subgroupStrata"]),
    "thresholdGrid": list(FROZEN_GATE_CRITERIA["thresholdGrid"]),
    "secondaryTolerances": copy.deepcopy(
        FROZEN_GATE_CRITERIA["secondaryTolerances"]),
    "weeklyLockInRequired": True,
    "weeklyLockInEvidenceRequirement": FROZEN_GATE_CRITERIA[
        "weeklyLockInEvidenceRequirement"],
    "fallbackPolicy": {
        "default": "renormalize",
        "options": list(FALLBACK_POLICIES),
        "rule": ("if a configured component is missing/excluded, renormalize "
                 "positive weights over available components and record the "
                 "effective weights and fallback coverage, or use the ordinary "
                 "baseline distribution under baseline_fallback; never "
                 "fabricate a missing component distribution"),
    },
    "weeklyPolicy": {
        "default": "independent_played_game_component_draws",
        "persistenceVariant": "draw component once per path across games and reopen weekly gate",
        "neverAverageDifferentGameSets": True,
    },
}


def predeclaration_payload(timestamp_utc=None, *, code_sha256=None):
    """Build the frozen predeclaration JSON payload (before any selection)."""
    timestamp_utc = timestamp_utc or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    return {
        "task": "Part II task 8 — learn and validate distribution ensemble weights",
        "planEntry": "plan/next-model-improvements.md#8-learn-and-validate-distribution-ensemble-weights",
        "predeclarationVersion": ENSEMBLE_VERSION,
        "releaseGatePolicyVersion": GATE_POLICY_VERSION,
        "releaseGateCriteria": copy.deepcopy(FROZEN_GATE_CRITERIA),
        "releaseGateCriteriaSha256": FROZEN_GATE_CRITERIA_SHA256,
        "correctedSplitManifestVersion": mr.CORRECTED_SPLIT_MANIFEST_VERSION,
        "correctedPredeclarationVersion": mr.CORRECTED_PREDECLARATION_VERSION,
        "historicalDeclarations": mr.historical_predeclaration_reference(),
        "frozenAtUtc": timestamp_utc,
        "status": "FROZEN_BEFORE_ANY_REAL_SELECTION_OR_HOLDOUT_INSPECTION",
        "scope": "experimental ensemble optimizer/samplers/validation; default model unchanged",
        "frozenInputs": {
            "sharedContractVersion": mf.CONTRACT_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "datasetVersion": mf.DATASET_VERSION,
            "replayVersion": mr.REPLAY_VERSION,
            "outputContractVersion": mr.OUTPUT_CONTRACT_VERSION,
            "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
            "componentContractVersion": mr.COMPONENT_CONTRACT_VERSION,
            "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "originVersion": replay.ORIGIN_VERSION,
            "sourceDbSha256": "773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde",
            "sourceDbCutoff": "2026-12-15",
            "scoringConfigurations": mr.canonical_scoring_configs(),
        },
        "components": {
            "releasedBaseline": {
                "componentId": DEFAULT_COMPONENTS["baseline"],
                "role": "unchanged current released simulator / shared baseline reference",
                "outputKindPolicy": "rescoreable_box preferred; score_only accepted as comparator when scoringVersion matches",
            },
            "task2Direct": {
                "componentId": DEFAULT_COMPONENTS["direct"],
                "role": "direct boosted score distribution",
                "outputKind": "score_only",
                "rescoreableEnsemble": False,
                "rule": "score-only; only usable under matching scoringVersion; never expose synthetic component box scores",
            },
            "task3Forest": {
                "componentId": DEFAULT_COMPONENTS["forest"],
                "role": "forest-weighted historical complete box lines",
                "outputKind": "rescoreable_box",
                "rescoreableEnsemble": True,
            },
            "task7Boosted": {
                "componentId": DEFAULT_COMPONENTS["boosted"],
                "role": "boosted coherent box-score simulator (selected frozen arm)",
                "outputKind": "rescoreable_box",
                "rescoreableEnsemble": True,
            },
        },
        "inputContract": {
            "ensembleInputContractVersion": ENSEMBLE_INPUT_CONTRACT_VERSION,
            "identityFields": ["caseId", "outcomeId", "gameId", "playerId", "origin",
                               "targetDate", "featureVersion", "league",
                               "scoringVersion", "caseWeight"],
            "requiresChronologicalOutOfFold": True,
            "rejectsDuplicatedCaseIds": True,
            "cutoffRule": ("component trainingCutoff must be strictly before the "
                           "evaluation block start (<= rolling fold trainEnd and "
                           "< validationStart for fold exports); ensemble weight "
                           "fit cohort must be strictly before evaluation block"),
            "drawCountMinimums": {"replay": 320, "finalComparisonWhereTractable": 1000},
            "fullDistributionsRequired": True,
            "rawDrawStorage": "run-specific temporary directory only; artifacts store metadata/aggregates only",
        },
        "optimizer": {
            "objective": "mean weighted CRPS(w) + lambda * ||w - w_equal||^2",
            "crpsDecomposition": "w^T A - 0.5 w^T B w with A_i=mean|X_i-y|, B_ij=mean|X_i-X_j| from fixed empirical predictive draws",
            "constraints": "w >= 0, sum(w) = 1",
            "pairExpectationMethod": "exact sorted-1D prefix-sum expectation (with bounded case batches)",
            "solver": "SciPy SLSQP constrained minimization; deterministic projected-simplex fallback; dense simplex grid audit on small examples",
            "lambdaGridMultipliers": list(LAMBDA_MULTIPLIERS),
            "lambdaScale": ("case-weighted released-baseline CRPS over played development-block cases "
                            "where the unchanged baseline component is available/usable"),
            "lambdaSelection": ("expanding chronological cross-validation on frozen earlier folds "
                                "1-4 (2026-01-01..2026-04-30): for validation fold t=2..4 fit "
                                "weights on earlier folds for each lambda and score exact mixture "
                                "mean CRPS on fold t; pick lowest weighted mean validation CRPS; "
                                "tie within 1e-6 relative picks smaller lambda"),
            "finalWeightFit": "all common usable cases in frozen earlier folds 1-4, strictly before development block 2026-10-01..2026-11-30",
            "weightScope": "global weights per scoringVersion and ensembleKind; role/lead subgroup weights are optional ablation only with >=50 distinct outcomes over >=4 weeks in earlier folds and explicit shrinkage to global vector",
        },
        "samples": {
            "componentSampling": "sample component per draw with fixed weights then sample one fixed empirical draw; rescoreable ensemble samples whole coherent box lines and rescores under active scoringVersion; score-only ensemble never returns box lines",
            "missingComponentPolicy": PREDECLARED_GATE["fallbackPolicy"],
            "weeklyPolicy": PREDECLARED_GATE["weeklyPolicy"],
        },
        "blocks": copy.deepcopy(PREDECLARED_BLOCKS),
        "thresholds": {
            "development": {"values": list(DEVELOPMENT_THRESHOLDS),
                            "provenance": DEVELOPMENT_THRESHOLD_SOURCE,
                            "rule": "FPTS > threshold strict; ties do not beat"},
            "futureConfirmationAndHoldout": {
                "rule": "freeze league-scaled thresholds from verified played outcomes strictly before each block start when fresh data arrives; record provenance",
                "quantiles": [0.5, 0.75, 0.85, 0.9],
                "neverUseEvaluationOutcomes": True,
                "frozenGrid": list(DEVELOPMENT_THRESHOLDS),
                "noAlterationWithoutReviewerPredeclaration": True,
            },
        },
        "primaryGate": copy.deepcopy(FROZEN_GATE_CRITERIA),
        "activationRule": ("default remains released model unless a genuine real untouched "
                           "confirmation block and the predeclared untouched holdout block both "
                           "pass all primary/secondary checks with required sample counts/weeks, "
                           "bootstrap upper 95% CRPS-difference interval < 0, subgroup reporting, "
                           "Lock-In odds checks, and full independently verified prospective saved "
                           "weekly Lock-In evidence with its original secondary gate checks; "
                           "partial/unverified weekly evidence or synthetic/fixture/development-only "
                           "evidence can never activate"),
        "revisionPolicy": ("Any revised sample minima or tolerances are allowed only on earlier "
                           "development folds before the untouched confirmation or holdout "
                           "blocks are opened; record the old value, revised value, reason and "
                           "UTC timestamp before opening the next block. No revision after "
                           "confirmation or holdout outcomes have been inspected."),
        "lateChangePolicy": ("Predeclared blocks, thresholds and gate tolerances are frozen for "
                             "the real confirmation and untouched holdout evaluation; failure "
                             "leaves the ensemble experimental and the default model unchanged."),
        "evidenceStatus": {
            "realMatchedOutOfFoldComponentDistributions": "NOT_YET_AVAILABLE (tasks 2, 3, 7 running in parallel; no real task8 validation claim)",
            "realConfirmationAndHoldoutOutcomes": "PENDING (database cutoff 2026-12-15; blocks after cutoff unobserved)",
            "syntheticFixtureEvidence": "allowed for optimizer/sampler/validation code behavior only, explicitly labelled synthetic",
        },
        "codeSha256": code_sha256,
    }


# ---------------------------------------------------------------------------
# Small numeric/validation helpers
def _finite_1d(values, label, *, min_draw_count=1):
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) < int(min_draw_count):
        raise ValueError(f"{label} must be a one-dimensional array of length >= {min_draw_count}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    return arr


def _as_weights_dict(weights, component_ids=None, *, tolerance=1e-6):
    if isinstance(weights, dict):
        result = {str(key): float(value) for key, value in weights.items()}
    else:
        if component_ids is None:
            raise ValueError("component_ids required when weights are not a mapping")
        values = [float(value) for value in weights]
        if len(values) != len(component_ids):
            raise ValueError("weights length must match component_ids")
        result = {str(cid): value for cid, value in zip(component_ids, values)}
    for key, value in result.items():
        if not math.isfinite(value) or value < -tolerance:
            raise ValueError(f"weight for {key} must be finite and nonnegative")
    total = float(sum(result.values()))
    if abs(total - 1.0) > 1e-5:
        raise ValueError(f"weights must sum to 1 (got {total:.12g})")
    # Clamp tiny negative numerical noise and renormalize exactly.
    clamped = {key: max(0.0, value) for key, value in result.items()}
    total = sum(clamped.values())
    if total <= 0:
        raise ValueError("weights sum must be positive")
    return {key: value / total for key, value in clamped.items()}


def equal_weights(count):
    if int(count) < 1:
        raise ValueError("component count must be positive")
    return np.full(int(count), 1.0 / int(count), dtype=float)


def simplex_grid(count, step=0.05):
    """Enumerate a deterministic dense simplex grid for audit comparisons."""
    count = int(count)
    step = float(step)
    if count < 1 or step <= 0 or step > 1:
        raise ValueError("invalid simplex grid parameters")
    units = int(round(1.0 / step))
    if abs(units * step - 1.0) > 1e-9:
        raise ValueError("simplex grid step must divide 1 exactly")
    rows = []

    def rec(remaining, prefix):
        if len(prefix) == count - 1:
            rows.append(prefix + [remaining])
            return
        for value in range(remaining + 1):
            rec(remaining - value, prefix + [value])

    rec(units, [])
    grid = np.asarray(rows, dtype=float) / units
    # Preserve deterministic lexicographic order and balanced rows.
    return grid


# ---------------------------------------------------------------------------
# Exact vectorized box scoring and component validation
def score_box_fields(box_fields, weights, *, minutes=None):
    """Score complete canonical box-score field arrays under ``weights``.

    Delegates to the central A16a whole-box scorer: validates every draw
    centrally and pairs each draw row with its own aligned fractional minutes
    value when the active rule weights ``min``.  Missing minutes for a
    minute-weighted rule are explicit unavailable (``ScoringLineError``);
    non-minute integer-cent rules preserve the exact vectorized fast path.
    """
    return sl.score_box_arrays(
        box_fields, weights, minutes=minutes, context="ensemble boxScoreDraws")


def _box_fields_from_prediction(prediction, label="boxScoreDraws"):
    raw = prediction.get("boxScoreDraws")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{label} must be a nonempty mapping of scorer fields")
    resolved = mr.resolve_component_fields(raw)
    return resolved["fields"]


def _minutes_from_prediction(prediction, draw_count, *, required):
    raw = prediction.get("minutesDraws")
    if raw is None:
        if required:
            raise sl.ScoringLineError(
                "missing aligned minutesDraws for minute-weighted component "
                "scoring configuration",
                code="missing_minutes")
        return None
    return sl.validate_minutes_array(
        raw, label="minutesDraws", length=int(draw_count), allow_zero=True)


def _local_score_check(prediction, box_fields, scoring_weights, target_version,
                       *, minutes=None, tolerance=0.011):
    if prediction.get("scoreDraws") is None:
        return
    local_version = str(prediction.get("scoringVersion") or "")
    target_version = str(target_version or "")
    if local_version != target_version:
        # Local score draws belong to the component's own scoring version when
        # rescoring under another configuration; box lines are authoritative.
        return
    n = len(next(iter(box_fields.values())))
    given = _finite_1d(prediction["scoreDraws"], "scoreDraws",
                       min_draw_count=n)
    rescored = score_box_fields(box_fields, scoring_weights, minutes=minutes)
    if len(given) != len(rescored):
        raise ValueError("scoreDraws length disagrees with boxScoreDraws")
    if float(np.max(np.abs(given - rescored))) > tolerance:
        raise ValueError("rescoreable scoreDraws disagree with scored boxScoreDraws")


def validate_component_prediction(prediction, *, target_scoring_version=None,
                                  scoring_weights=None, min_draw_count=1):
    """Validate one component prediction and return canonical score/box draws.

    ``score_only`` predictions carry ``scoreDraws`` tagged with their scoring
    version (which must equal the target scoring version; direct score draws
    cannot be rescored) and never expose box lines.  ``rescoreable_box``
    predictions carry complete coherent ``boxScoreDraws`` that are rescored
    under the active scoring weights.  Structured excluded/unavailable
    components carry no predictive draws and a recorded reason; fallback
    components must declare/provide source, version, reason, usable draw count,
    and scoring identity (normalized through the shared prediction contract).
    """
    if not isinstance(prediction, dict):
        raise ValueError("component prediction must be a dict")
    kind = str(prediction.get("outputKind") or "")
    if kind not in ENSEMBLE_KINDS:
        raise ValueError(f"unsupported component outputKind: {kind!r}")
    coverage = prediction.get("coverage")
    reason = prediction.get("reason")
    if reason is None and isinstance(coverage, dict):
        reason = coverage.get("reason")
    declared_outcome = prediction.get("predictionOutcome")
    if declared_outcome is not None and not isinstance(declared_outcome, dict):
        raise ValueError("component predictionOutcome must be a mapping")
    if reason is None and isinstance(declared_outcome, dict):
        reason = declared_outcome.get("reason")
    top_status_raw = prediction.get("status")
    top_status = None
    if top_status_raw not in (None, ""):
        top_status = mpc.normalize_status(top_status_raw)
        if top_status is None:
            raise ValueError(
                f"unsupported component prediction status: {top_status_raw!r}")
    classified = mpc.classify_output(prediction)
    if top_status in (mpc.STATUS_EXCLUDED, mpc.STATUS_FALLBACK,
                      mpc.STATUS_OFFICIAL_ZERO):
        status = top_status
    elif classified == mpc.STATUS_EXCLUDED:
        status = mpc.STATUS_EXCLUDED
    elif top_status == mpc.STATUS_USABLE and classified == mpc.STATUS_USABLE:
        status = mpc.STATUS_USABLE
    else:
        status = classified
    if declared_outcome is not None:
        validated_declared = mpc.validate_prediction_outcome(
            declared_outcome, output=prediction,
            expected_draw_count=(None if status == mpc.STATUS_EXCLUDED else None))
        declared_status = mpc.normalize_status(validated_declared.get("status"))
        if declared_status != status:
            raise ValueError(
                "predictionOutcome status disagrees with component status "
                f"({declared_status!r} != {status!r})")
    out_version = str(prediction.get("scoringVersion") or "")
    if not out_version:
        raise ValueError("component prediction requires scoringVersion")
    if scoring_weights is None:
        scoring_weights = dict(mr.PRIMARY_WEIGHTS)
    if target_scoring_version is None:
        target_scoring_version = model_module.scoring_version(scoring_weights)
    target_scoring_version = str(target_scoring_version)
    coverage_obj = prediction.get("coverage") if isinstance(
        prediction.get("coverage"), dict) else {}
    reason_value = (prediction.get("reason") or coverage_obj.get("reason")
                    or coverage_obj.get("reasonCode"))
    if status == mpc.STATUS_EXCLUDED and not reason_value:
        reason_value = "component_excluded"
    reason_code = (coverage_obj.get("reasonCode") or coverage_obj.get("reason")
                   or prediction.get("reason") or prediction.get("reasonCode"))
    if status == mpc.STATUS_EXCLUDED and not reason_code:
        reason_code = reason_value
    normalized_status = ("usable" if status == mpc.STATUS_OFFICIAL_ZERO
                         else status)
    result = {
        "outputKind": kind, "status": normalized_status,
        "contractStatus": status,
        "reason": reason_value if reason_value is not None else reason,
        "reasonCode": reason_code,
        "outputScoringVersion": out_version,
        "seed": prediction.get("seed"),
        "trainingCutoff": prediction.get("trainingCutoff"),
        "fold": prediction.get("fold"),
        "available": status != mpc.STATUS_EXCLUDED,
        "scoreDraws": None, "boxFields": None, "minutesDraws": None,
        "rescored": False, "drawCount": 0,
        "predictionOutcome": None,
        "independence": mpc.component_independence(
            prediction, status=status),
    }
    if status == mpc.STATUS_EXCLUDED:
        result["available"] = False
        carried = [key for key in ("scoreDraws", "boxScoreDraws", "minutesDraws")
                   if prediction.get(key) is not None]
        if carried:
            raise ValueError(
                "excluded/unavailable component prediction must not carry "
                f"predictive draws: {carried}")
        if not reason:
            raise ValueError(
                "excluded/unavailable component prediction requires structured reason")
        outcome = mpc.build_prediction_outcome(
            prediction, status=mpc.STATUS_EXCLUDED, reason=str(reason),
            usable_draw_count=0, scoring_version=out_version,
            scoring_weights=scoring_weights)
        mpc.validate_prediction_outcome(
            outcome, output=prediction, expected_draw_count=None)
        result["predictionOutcome"] = outcome
        result["independence"] = mpc.component_independence(
            prediction, status=status)
        return result
    if status == mpc.STATUS_OFFICIAL_ZERO:
        if prediction.get("boxScoreDraws") is not None:
            raise ValueError("official_status_zero component must not carry boxScoreDraws")
        if prediction.get("minutesDraws") is not None:
            raise ValueError("official_status_zero component must not carry minutesDraws")
        if kind != "score_only":
            raise ValueError("official_status_zero component must be score_only")
        if out_version != target_scoring_version:
            raise ValueError(
                "official_status_zero component scoringVersion mismatch")
        draws = _finite_1d(prediction.get("scoreDraws"), "scoreDraws",
                           min_draw_count=min_draw_count)
        if np.any(draws != 0.0):
            raise ValueError("official_status_zero component scoreDraws must be zero")
        n = len(draws)
        if declared_outcome is not None and \
                int(declared_outcome.get("usableDrawCount", -1)) != n:
            raise ValueError("predictionOutcome usableDrawCount mismatch")
        outcome = mpc.build_prediction_outcome(
            prediction, status=mpc.STATUS_OFFICIAL_ZERO,
            reason=reason or "official_status_override",
            usable_draw_count=n, scoring_version=out_version,
            scoring_weights=scoring_weights)
        mpc.validate_prediction_outcome(
            outcome, output=prediction, expected_draw_count=n)
        result.update({
            "scoreDraws": draws, "drawCount": n,
            "reason": reason or "official_status_override",
            "predictionOutcome": outcome,
            "independence": mpc.component_independence(
                prediction, status=status),
        })
        return result
    if kind == "score_only":
        if prediction.get("boxScoreDraws") is not None:
            raise ValueError("score-only component must not carry boxScoreDraws")
        if prediction.get("minutesDraws") is not None:
            raise ValueError("score-only component must not invent minutesDraws")
        if out_version != target_scoring_version:
            raise ValueError(
                "direct score-only component scoringVersion mismatch; cannot rescore "
                f"({out_version} != {target_scoring_version})")
        draws = _finite_1d(prediction.get("scoreDraws"), "scoreDraws",
                           min_draw_count=min_draw_count)
        n = len(draws)
        score_draws = draws
        result.update({"scoreDraws": draws, "drawCount": n})
        local_fields = None
    else:
        # rescoreable_box
        fields = _box_fields_from_prediction(prediction)
        n = int(next(iter(len(v) for v in fields.values())))
        if n < int(min_draw_count):
            raise ValueError(f"boxScoreDraws length must be >= {min_draw_count}")
        declared_count = prediction.get("drawCount")
        if declared_count is not None and int(declared_count) != n:
            raise ValueError("declared drawCount disagrees with boxScoreDraws length")
        minutes = _minutes_from_prediction(
            prediction, n, required=sl.requires_minutes(scoring_weights))
        _local_score_check(prediction, fields, scoring_weights, target_scoring_version,
                           minutes=minutes)
        score_draws = score_box_fields(fields, scoring_weights, minutes=minutes)
        result.update({
            "scoreDraws": score_draws, "boxFields": fields, "drawCount": n,
            "rescored": bool(out_version != target_scoring_version),
            "localScoringVersion": out_version,
        })
        if minutes is not None:
            result["minutesDraws"] = minutes
    if status == mpc.STATUS_FALLBACK and np.all(score_draws == 0.0):
        raise ValueError(
            "fallback component carries fabricated all-zero scoreDraws; return "
            "excluded/unavailable or use official_status_zero")
    if declared_outcome is not None and \
            int(declared_outcome.get("usableDrawCount", -1)) != n:
        raise ValueError("predictionOutcome usableDrawCount mismatch")
    outcome = mpc.build_prediction_outcome(
        prediction, status=status, reason=reason,
        usable_draw_count=n, scoring_version=out_version,
        scoring_weights=scoring_weights)
    mpc.validate_prediction_outcome(outcome, output=prediction,
                                    expected_draw_count=n)
    result["predictionOutcome"] = outcome
    result["independence"] = mpc.component_independence(
        prediction, status=status)
    if isinstance(outcome.get("fallbackMetadata"), dict):
        result["fallbackMetadata"] = copy.deepcopy(
            outcome["fallbackMetadata"])
        result["delegatedToReleased"] = bool(
            outcome["fallbackMetadata"].get("delegatedToReleased"))
    else:
        result["delegatedToReleased"] = bool(
            result["independence"].get("delegatedToReleased"))
    result["independentEvidence"] = bool(
        result["independence"].get("independentEvidence"))
    return result


# ---------------------------------------------------------------------------
# Exact pair expectations and CRPS mixture objective
def _sorted_prefix(values):
    arr = np.sort(np.asarray(values, dtype=float))
    prefix = np.concatenate(([0.0], np.cumsum(arr)))
    return arr, prefix


def _pair_expectation_sorted_prepared(x_sorted, x_prefix, y_sorted):
    """Exact mean_{a,b}|x_a - y_b| using sorted arrays and prefix sums."""
    n = len(x_sorted)
    if n == 0 or len(y_sorted) == 0:
        raise ValueError("empty draw arrays")
    y = np.asarray(y_sorted, dtype=float)
    # Number of x values <= each y.
    counts = np.searchsorted(x_sorted, y, side="right")
    x_sum_le = x_prefix[counts]
    x_sum_gt = x_prefix[n] - x_sum_le
    # For x <= y: |x-y| = y-x; for x > y: |x-y| = x-y.
    sum_le = y * counts - x_sum_le
    sum_gt = x_sum_gt - y * (n - counts)
    per_y = sum_le + sum_gt
    return float(np.sum(per_y)) / float(n * len(y))


def _pair_expectation_sorted_prepared_batched(x_sorted, x_prefix, y_sorted,
                                             batch_size=256):
    """Exact mean_{a,b}|x_a - y_b| in bounded chunks over the y array."""
    n = len(x_sorted)
    m = len(y_sorted)
    if n == 0 or m == 0:
        raise ValueError("empty draw arrays")
    batch = max(1, int(batch_size))
    total = 0.0
    for start in range(0, m, batch):
        chunk = y_sorted[start:start + batch]
        counts = np.searchsorted(x_sorted, chunk, side="right")
        x_sum_le = x_prefix[counts]
        x_sum_gt = x_prefix[n] - x_sum_le
        sum_le = chunk * counts - x_sum_le
        sum_gt = x_sum_gt - chunk * (n - counts)
        total += float(np.sum(sum_le + sum_gt))
    return total / float(n * m)


def pair_expectation_sorted(x, y, *, batch_size=None):
    x_sorted, x_prefix = _sorted_prefix(x)
    y_sorted, _ = _sorted_prefix(y)
    if batch_size is not None:
        return _pair_expectation_sorted_prepared_batched(
            x_sorted, x_prefix, y_sorted, batch_size=batch_size)
    return _pair_expectation_sorted_prepared(x_sorted, x_prefix, y_sorted)


def pair_expectation_batched(x, y, batch_size=256):
    """Same exact result computed in bounded batches over the y array."""
    x_sorted, x_prefix = _sorted_prefix(x)
    y_sorted, _ = _sorted_prefix(y)
    return _pair_expectation_sorted_prepared_batched(
        x_sorted, x_prefix, y_sorted, batch_size=batch_size)


def pair_expectation_matrix(draw_arrays, *, batch_size=256):
    """Return B_ij = mean_{a,b}|X_i[a]-X_j[b]| in bounded chunks.

    Args are complete fixed empirical distributions; every sorted pair
    expectation (including ties) is exact.  ``batch_size`` bounds the chunk of
    the compared distribution evaluated at once; ``None`` computes a single
    pass.
    """
    arrays = [np.asarray(values, dtype=float) for values in draw_arrays]
    if not arrays or any(a.ndim != 1 or not len(a) for a in arrays):
        raise ValueError("draw arrays must be nonempty 1D arrays")
    prepared = [_sorted_prefix(a) for a in arrays]
    k = len(arrays)
    matrix = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(i, k):
            if batch_size is None:
                value = _pair_expectation_sorted_prepared(
                    prepared[i][0], prepared[i][1], prepared[j][0])
            else:
                value = _pair_expectation_sorted_prepared_batched(
                    prepared[i][0], prepared[i][1], prepared[j][0],
                    batch_size=batch_size)
            matrix[i, j] = value
            matrix[j, i] = value
    return matrix


def a_terms(draw_arrays, actual):
    y = float(actual)
    return np.asarray([float(np.mean(np.abs(np.asarray(values, dtype=float) - y)))
                       for values in draw_arrays], dtype=float)


def case_ab_terms(draw_arrays, actual, *, batch_size=256):
    """A_i and B_ij for one case from fixed empirical predictive draws."""
    return (a_terms(draw_arrays, actual),
            pair_expectation_matrix(draw_arrays, batch_size=batch_size))


def mean_crps_objective(weights, A, B):
    w = np.asarray(weights, dtype=float)
    return float(w @ A - 0.5 * w @ B @ w)


def penalized_objective(weights, A, B, lambda_value):
    w = np.asarray(weights, dtype=float)
    equal = equal_weights(len(w))
    return mean_crps_objective(w, A, B) + float(lambda_value) * float(
        np.sum((w - equal) ** 2))


def project_simplex(vector):
    """Euclidean projection onto the probability simplex (Duchi et al.)."""
    v = np.asarray(vector, dtype=float)
    if v.ndim != 1 or not len(v):
        raise ValueError("vector must be nonempty 1D")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def _objective_gradient(weights, A, B, lambda_value):
    w = np.asarray(weights, dtype=float)
    equal = equal_weights(len(w))
    grad = A - B @ w + 2.0 * float(lambda_value) * (w - equal)
    return grad


def optimize_from_ab(A, B, lambda_value, *, method="slsqp", tolerance=1e-10):
    """Minimize w^T A - 0.5 w^T B w + lambda||w-w_equal||^2 on the simplex."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    lambda_value = float(lambda_value)
    if lambda_value < 0 or not math.isfinite(lambda_value):
        raise ValueError("lambda must be finite and nonnegative")
    k = len(A)
    if k < 1 or B.shape != (k, k):
        raise ValueError("A and B dimensions must agree")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
        raise ValueError("A and B must be finite")
    if k == 1:
        weights = np.array([1.0])
        return {"weights": weights, "objective": penalized_objective(
            weights, A, B, lambda_value), "success": True, "method": "trivial_one_component",
            "iterations": 0, "message": "one component", "gradientNorm": 0.0}
    equal = equal_weights(k)
    objective = lambda w: penalized_objective(w, A, B, lambda_value)
    def _projected_fallback(start_weights=None):
        # Deterministic projected-gradient fallback with fixed step from an
        # upper bound on the Hessian spectral norm.  Convex problem over the
        # simplex, so convergence is to the unique constrained optimum.
        step = 1.0 / (float(np.linalg.norm(B, 2)) + 2.0 * abs(lambda_value) + 1.0)
        weights = (equal.copy() if start_weights is None
                   else np.asarray(start_weights, dtype=float).copy())
        iterations = 0
        for iterations in range(1, 20001):
            grad = _objective_gradient(weights, A, B, lambda_value)
            updated = project_simplex(weights - step * grad)
            if float(np.max(np.abs(updated - weights))) < 1e-13:
                weights = updated
                break
            weights = updated
        grad = _objective_gradient(weights, A, B, lambda_value)
        return {
            "weights": weights, "objective": objective(weights), "success": True,
            "method": "projected_simplex", "iterations": iterations,
            "message": "deterministic projected gradient",
            "gradientNorm": float(np.linalg.norm(grad - np.mean(grad))),
        }

    if method == "slsqp":
        try:
            from scipy.optimize import minimize
        except Exception:  # pragma: no cover - pinned environment has SciPy
            method = "projected_simplex"
        else:
            try:
                result = minimize(
                    objective, equal,
                    jac=lambda w: _objective_gradient(w, A, B, lambda_value),
                    method="SLSQP", bounds=[(0.0, 1.0)] * k,
                    constraints=[{"type": "eq",
                                  "fun": lambda w: float(np.sum(w) - 1.0),
                                  "jac": lambda w: np.ones(k, dtype=float)}],
                    options={"ftol": tolerance, "maxiter": 1000, "disp": False})
            except Exception as error:  # pragma: no cover - numerical failure
                fallback = _projected_fallback()
                fallback["message"] = (
                    f"SLSQP exception ({type(error).__name__}); used deterministic "
                    "projected-simplex fallback")
                return fallback
            raw = np.asarray(result.x, dtype=float)
            if np.all(np.isfinite(raw)):
                # SLSQP returns a constrained point; projecting removes tiny
                # numerical constraint noise deterministically.
                weights = project_simplex(raw)
                weights = np.clip(weights, 0.0, 1.0)
                if weights.sum() > 0:
                    weights = weights / np.sum(weights)
                    grad = _objective_gradient(weights, A, B, lambda_value)
                    projected_grad = grad - np.mean(grad)
                    if bool(result.success):
                        return {
                            "weights": weights, "objective": objective(weights),
                            "success": True, "method": "scipy_slsqp",
                            "iterations": int(getattr(result, "nit", 0)),
                            "message": str(result.message),
                            "gradientNorm": float(
                                np.linalg.norm(projected_grad)),
                        }
                    # If SLSQP did not report success, compare with the
                    # deterministic convex fallback and return the better
                    # objective with an honest method label.
                    slsqp_candidate = {
                        "weights": weights, "objective": objective(weights),
                        "success": False, "method": "scipy_slsqp",
                        "iterations": int(getattr(result, "nit", 0)),
                        "message": str(result.message),
                        "gradientNorm": float(
                            np.linalg.norm(projected_grad)),
                    }
                    fallback = _projected_fallback()
                    if fallback["objective"] <= slsqp_candidate["objective"]:
                        fallback["message"] = (
                            f"SLSQP unsuccessful ({result.message}); used "
                            "deterministic projected-simplex fallback")
                        return fallback
                    return slsqp_candidate
            fallback = _projected_fallback()
            fallback["message"] = (
                "SLSQP returned non-finite weights; used deterministic "
                "projected-simplex fallback")
            return fallback
    if method != "projected_simplex":
        raise ValueError(f"unsupported optimizer method: {method}")
    return _projected_fallback()


class ABAccumulator:
    """Accumulate case-weighted A/B terms with bounded memory."""

    def __init__(self, component_count, *, pair_batch_size=256):
        self.component_count = int(component_count)
        self.pair_batch_size = int(pair_batch_size)
        self.weight_sum = 0.0
        self.A_sum = np.zeros(self.component_count, dtype=float)
        self.B_sum = np.zeros((self.component_count, self.component_count), dtype=float)
        self.case_count = 0
        self._pending = []

    def add(self, draw_arrays, actual, weight=1.0, batch_size=128, flush=False):
        weight = float(weight)
        if weight <= 0:
            return
        self._pending.append((draw_arrays, float(actual), weight))
        if flush or len(self._pending) >= max(1, int(batch_size)):
            self.flush()

    def flush(self):
        for draw_arrays, actual, weight in self._pending:
            A, B = case_ab_terms(draw_arrays, actual,
                                 batch_size=self.pair_batch_size)
            if len(A) != self.component_count:
                raise ValueError("component count mismatch in AB accumulator")
            self.weight_sum += weight
            self.A_sum += weight * A
            self.B_sum += weight * B
            self.case_count += 1
        self._pending = []

    def means(self):
        self.flush()
        if self.weight_sum <= 0:
            raise ValueError("no positive-weight cases accumulated")
        return self.A_sum / self.weight_sum, self.B_sum / self.weight_sum

    def fit(self, lambda_value, *, method="slsqp"):
        A, B = self.means()
        result = optimize_from_ab(A, B, lambda_value, method=method)
        result["A"] = A
        result["B"] = B
        result["weightSum"] = self.weight_sum
        result["caseCount"] = self.case_count
        return result


# ---------------------------------------------------------------------------
# Deterministic mixture sampling
def _sampling_rng(seed, *parts):
    return mr.exposure_rng(replay.paired_seed(int(seed), ENSEMBLE_VERSION, *parts))


def _default_case_id(case):
    if case.get("caseId"):
        return str(case["caseId"])
    return replay.case_id(case["origin"], case["targetDate"], case["playerId"],
                          case["gameId"])


def _resolve_case_seed(case, scoring_version):
    if case.get("seed") is not None:
        return int(case["seed"])
    return int(mf.case_seed(case["origin"], case["targetDate"], case["gameId"],
                            case["playerId"], scoring_version, case.get("featureVersion",
                                                                      mf.FEATURE_VERSION)))


def _effective_component_weights(weights, availability, statuses, *, policy,
                                 baseline_component_id, independence=None):
    """Apply predeclared missing-component fallback policy.

    ``availability`` maps componentId -> bool; ``statuses`` maps componentId ->
    "usable"|"fallback"|"excluded"|"missing".  Configured weights are frozen;
    missing-component renormalization is reported explicitly together with
    component independence (a component delegating to the released baseline is
    fallback, not independent evidence).
    """
    if policy not in FALLBACK_POLICIES:
        raise ValueError(f"unknown fallback policy: {policy}")
    configured = {cid: float(w) for cid, w in weights.items() if float(w) > 0}
    missing = sorted(cid for cid in configured if not availability.get(cid, False))
    fallback_components = sorted(
        cid for cid in configured
        if availability.get(cid, False) and statuses.get(cid) == "fallback")

    def finalize(result):
        result = dict(result)
        result["configuredWeights"] = dict(configured)
        result["frozen"] = True
        result["frozenRenormalization"] = bool(result.get("renormalized"))
        effective = result.get("effectiveWeights") or {}
        result["effectiveWeightsSum"] = (
            float(sum(effective.values())) if effective else 0.0)
        if independence is not None:
            result["componentIndependence"] = copy.deepcopy(independence)
            result["independentComponents"] = sorted(
                cid for cid in effective
                if bool((independence.get(cid) or {}).get(
                    "independentEvidence", True)))
            result["delegatedComponents"] = sorted(
                cid for cid in effective
                if bool((independence.get(cid) or {}).get(
                    "delegatedToReleased", False)))
            result["independentEffectiveWeight"] = float(sum(
                weight for cid, weight in effective.items()
                if bool((independence.get(cid) or {}).get(
                    "independentEvidence", True))))
            result["delegatedEffectiveWeight"] = float(sum(
                weight for cid, weight in effective.items()
                if bool((independence.get(cid) or {}).get(
                    "delegatedToReleased", False))))
            result["fallbackComponentCount"] = sum(
                1 for cid in effective
                if bool((independence.get(cid) or {}).get(
                    "delegatedToReleased", False)))
        return result

    if policy == "baseline_fallback" and missing:
        if availability.get(baseline_component_id, False):
            return finalize({
                "effectiveWeights": {baseline_component_id: 1.0},
                "policy": policy, "missingComponents": missing,
                "renormalized": False, "fallbackUsed": True,
                "reason": "missing_component_baseline_fallback",
                "baselineFallback": True,
                "fallbackComponents": fallback_components,
            })
        return finalize({
            "effectiveWeights": {}, "policy": policy, "missingComponents": missing,
            "renormalized": False, "fallbackUsed": True,
            "reason": "missing_component_and_baseline_unavailable",
            "baselineFallback": True, "fallbackComponents": fallback_components,
        })
    available_positive = {cid: w for cid, w in configured.items()
                          if availability.get(cid, False)}
    total = sum(available_positive.values())
    if total <= 0:
        return finalize({
            "effectiveWeights": {}, "policy": policy, "missingComponents": missing,
            "renormalized": False, "fallbackUsed": True,
            "reason": "no_component_available", "baselineFallback": False,
            "fallbackComponents": fallback_components,
        })
    renormalized = bool(missing)
    effective = {cid: w / total for cid, w in sorted(available_positive.items())}
    reason = "missing_component_renormalized" if missing else (
        "component_explicit_fallback" if fallback_components else None)
    return finalize({
        "effectiveWeights": effective, "policy": policy,
        "missingComponents": missing, "renormalized": renormalized,
        "fallbackUsed": bool(missing or fallback_components), "reason": reason,
        "baselineFallback": False, "fallbackComponents": fallback_components,
    })


def _component_evidence_for_case(raw, case, *, context="component prediction"):
    """Validate one component prediction's fit/calibration/availability evidence."""
    if not isinstance(raw, dict):
        raise mr.ConsumerEvidenceError("invalid_evidence", f"{context}: prediction must be a dict")
    if raw.get("artifactContractVersion") in getattr(mr, "LEGACY_ARTIFACT_CONTRACT_VERSIONS", ()):
        raise mr.ConsumerEvidenceError(
            "legacy_artifact",
            f"{context}: legacy artifact contract version is rejected for prediction",
            artifactContractVersion=raw.get("artifactContractVersion"))
    fit_manifest = raw.get("fitManifest") if isinstance(raw.get("fitManifest"), dict) else None
    if raw.get("fitManifest") is not None and not isinstance(raw.get("fitManifest"), dict):
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest", f"{context}: fitManifest must be a mapping")
    calibration_cutoff = None
    calibration_entries = []
    try:
        calibration_entries = _collect_calibration_cutoffs({}, {}, case, raw)
    except ValueError as error:
        raise mr.ConsumerEvidenceError("invalid_evidence", str(error)) from error
    if calibration_entries:
        calibration_cutoff = calibration_entries[0][1]
    artifact_cutoffs = raw.get("artifactCutoffs")
    if artifact_cutoffs is None and fit_manifest is not None:
        artifact_cutoffs = fit_manifest.get("artifactCutoffs")
    input_availabilities = raw.get("inputAvailabilities")
    if input_availabilities is None and isinstance(raw.get("inputs"), list):
        input_availabilities = raw.get("inputs")
    evaluated_ids = None
    if case.get("outcomeId") not in (None, ""):
        evaluated_ids = [str(case["outcomeId"])]
    fold_value = case.get("foldInfo", case.get("fold"))
    evaluation_start = case.get("evaluationStart")
    evidence = mr.validate_consumer_evidence(
        origin=case.get("origin"),
        training_cutoff=raw.get("trainingCutoff"),
        fit_manifest=fit_manifest,
        calibration_cutoff=calibration_cutoff,
        artifact_cutoffs=artifact_cutoffs,
        max_input_availability=raw.get("maxInputAvailability"),
        evaluated_outcome_ids=evaluated_ids,
        artifact_available_at=(raw.get("artifactAvailableAt")
                               if raw.get("artifactAvailableAt") not in (None, "")
                               else raw.get("availableAt")),
        input_availabilities=input_availabilities,
        target_date=case.get("targetDate"),
        fold=fold_value,
        evaluation_start=evaluation_start,
        context=context)
    for cal_label, cal_value in calibration_entries[1:]:
        try:
            replay.validate_information_cutoff(
                cal_value, origin=case.get("origin"),
                label=f"calibrationInformationCutoff({cal_label})",
                target_date=case.get("targetDate"), fold=fold_value,
                evaluation_start=evaluation_start, context=context)
        except ValueError as error:
            raise mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error),
                validatorError=str(error)) from error
    return evidence


def _excluded_component_info(raw, error, *, context="component prediction"):
    if not isinstance(error, mr.ConsumerEvidenceError):
        error = mr.ConsumerEvidenceError(
            mr.classify_consumer_evidence_error(error), str(error))
    kind = str(raw.get("outputKind") or "") or None
    return {
        "outputKind": kind, "status": "excluded",
        "reason": error.reason, "reasonCode": error.reason,
        "available": False, "scoreDraws": None, "boxFields": None,
        "minutesDraws": None, "rescored": False, "drawCount": 0,
        "outputScoringVersion": raw.get("scoringVersion"),
        "seed": raw.get("seed"), "trainingCutoff": raw.get("trainingCutoff"),
        "fold": raw.get("fold"), "evidenceError": error.to_dict(),
        "excludedByEvidence": True, "context": context,
    }


def _component_info_for_case(raw, *, case, target_scoring_version, scoring_weights,
                             min_draw_count=1, ensemble_kind=None, context="component"):
    if ensemble_kind == "rescoreable_box" and str(raw.get("outputKind")) == "score_only":
        raise ValueError(
            f"direct score-only component {context} cannot enter rescoreable box ensemble")
    info = validate_component_prediction(
        raw, target_scoring_version=target_scoring_version,
        scoring_weights=scoring_weights, min_draw_count=min_draw_count)
    if not info["available"]:
        if not info.get("reason"):
            info["reason"] = "component_excluded"
        if not info.get("reasonCode"):
            info["reasonCode"] = info["reason"]
        return info
    if ensemble_kind == "rescoreable_box" and info["outputKind"] != "rescoreable_box":
        raise ValueError(
            f"component {context} is not rescoreable_box and cannot enter rescoreable ensemble")
    try:
        evidence = _component_evidence_for_case(
            raw, case, context=f"{context} {case.get('caseId')}")
    except mr.ConsumerEvidenceError as error:
        return _excluded_component_info(
            raw, error, context=f"{context} {case.get('caseId')}")
    info["evidence"] = evidence
    return info


def _ensemble_evidence(origin, target_date, training_cutoff, *, fit_manifest=None,
                       calibration_cutoff=None, artifact_cutoffs=None,
                       max_input_availability=None, evaluated_outcome_ids=None,
                       artifact_available_at=None, input_availabilities=None,
                       fold=None, evaluation_start=None, context="ensemble prediction"):
    return mr.validate_consumer_evidence(
        origin=origin, target_date=target_date, fold=fold,
        evaluation_start=evaluation_start,
        training_cutoff=training_cutoff, fit_manifest=fit_manifest,
        calibration_cutoff=calibration_cutoff,
        artifact_cutoffs=artifact_cutoffs,
        max_input_availability=max_input_availability,
        evaluated_outcome_ids=evaluated_outcome_ids,
        artifact_available_at=artifact_available_at,
        input_availabilities=input_availabilities,
        context=context)


def _ensemble_excluded_output(base_meta, error, *, forecast_basis=None,
                              component_statuses=None, component_evidence_errors=None,
                              extra=None):
    if not isinstance(error, mr.ConsumerEvidenceError):
        error = mr.ConsumerEvidenceError(
            mr.classify_consumer_evidence_error(error), str(error))
    coverage = {
        "status": "excluded",
        "reason": error.reason,
        "reasonCode": error.reason,
        "details": copy.deepcopy(error.details),
        "available": False,
        "fallbackPolicy": base_meta.get("fallbackPolicy"),
        "componentStatuses": dict(component_statuses or {}),
    }
    if component_evidence_errors:
        coverage["componentEvidenceErrors"] = copy.deepcopy(
            component_evidence_errors)
    output = {
        **base_meta,
        "forecastBasis": (forecast_basis or
                          f"ensemble_excluded_{error.reason}"),
        "coverage": coverage,
        "modelWeights": {},
        "componentCoverage": dict(component_statuses or {}),
        "scoreDraws": None,
        "boxScoreDraws": None,
        "available": False,
        "excluded": True,
        "evidenceError": error.to_dict(),
    }
    if extra:
        output.update(copy.deepcopy(extra))
    return output


def sample_ensemble_case(
    case, predictions, weights, *,
    ensemble_kind="rescoreable_box",
    scoring_weights=None,
    scoring_version=None,
    draw_count=320,
    seed=None,
    fallback_policy="renormalize",
    baseline_component_id=DEFAULT_BASELINE_COMPONENT,
    candidate_id="part2-task8_ensemble",
    candidate_version=ENSEMBLE_VERSION,
    training_cutoff="unspecified",
    source_versions=None,
    min_component_draw_count=1,
    component_choices=None,
    fit_manifest=None,
    calibration_cutoff=None,
    artifact_cutoffs=None,
    artifact_available_at=None,
    max_input_availability=None,
    input_availabilities=None,
):
    """Sample one predicted ensemble distribution for a case.

    A component is sampled per draw according to the fixed (or fallback-
    renormalized) weights, then one fixed empirical draw from that component is
    used.  For ``rescoreable_box`` the whole coherent box line is sampled and
    rescored under the active scoring weights; for ``score_only`` only score
    draws are returned and component box scores are never exposed.
    """
    if ensemble_kind not in ENSEMBLE_KINDS:
        raise ValueError(f"unsupported ensemble_kind: {ensemble_kind}")
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    active_version = str(scoring_version or model_module.scoring_version(scoring_weights))
    if model_module.scoring_version(scoring_weights) != active_version:
        raise ValueError("scoring_version does not match scoring_weights")
    draw_count = int(draw_count)
    if draw_count < 1:
        raise ValueError("draw_count must be positive")
    weights = _as_weights_dict(weights)
    seed = _resolve_case_seed(case, active_version) if seed is None else int(seed)
    case_id = _default_case_id(case)
    base_meta = {
        "candidateId": candidate_id,
        "candidateVersion": candidate_version,
        "league": case.get("league") or mr.PRIMARY_LEAGUE["leagueId"],
        "scoringVersion": active_version,
        "featureVersion": case.get("featureVersion") or mf.FEATURE_VERSION,
        "origin": case.get("origin"),
        "gameId": case.get("gameId"),
        "playerId": case.get("playerId"),
        "outputKind": ensemble_kind,
        "trainingCutoff": training_cutoff,
        "sourceVersions": dict(source_versions or {
            "ensemble": ENSEMBLE_VERSION,
            "weightMetadata": WEIGHT_METADATA_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "replayVersion": mr.REPLAY_VERSION,
        }),
        "seed": seed,
        "configuredWeights": weights,
        "ensembleKind": ensemble_kind,
        "fallbackPolicy": fallback_policy,
    }
    try:
        ensemble_evidence = _ensemble_evidence(
            case.get("origin"), case.get("targetDate"), training_cutoff,
            fit_manifest=fit_manifest,
            calibration_cutoff=calibration_cutoff,
            artifact_cutoffs=artifact_cutoffs,
            max_input_availability=max_input_availability,
            evaluated_outcome_ids=(
                [str(case.get("outcomeId"))]
                if case.get("outcomeId") not in (None, "") else None),
            artifact_available_at=artifact_available_at,
            input_availabilities=input_availabilities,
            fold=case.get("foldInfo", case.get("fold")),
            evaluation_start=case.get("evaluationStart"),
            context="ensemble weight prediction")
    except mr.ConsumerEvidenceError as error:
        return _ensemble_excluded_output(base_meta, error)
    # Official Doubtful/Out override applies before any component sampling.
    known = case.get("knownStatus") if isinstance(case.get("knownStatus"), dict) else {}
    known_category = str(known.get("category") or known.get("raw") or "").strip().casefold()
    if (bool(case.get("officialZeroOverride"))
            or (isinstance(case.get("coverage"), dict)
                and case["coverage"].get("statusOverride"))
            or known.get("override") is True
            or known_category in mf.OVERRIDE_STATUSES):
        override_provenance = {
            "source": "ensemble_official_status_override",
            "overrideRule": "existing_out_or_doubtful_zero_rule",
            "usableDrawCount": draw_count,
        }
        override_output = {
            **base_meta,
            "fitManifest": copy.deepcopy(ensemble_evidence.get("fitManifest")),
            "forecastBasis": "official_status_zero",
            "coverage": {"status": "usable", "reason": "official_status_override",
                         "overrideApplied": True,
                         "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO,
                         "usableDrawCount": draw_count},
            "modelWeights": {},
            "componentCoverage": {},
            "scoreDraws": np.zeros(draw_count, dtype=float),
            "overrideApplied": True,
            "provenance": override_provenance,
        }
        override_output.update(mpc.official_zero_outcome_fields(
            scoring_version=active_version, scoring_weights=scoring_weights,
            draw_count=draw_count, reason="official_status_override",
            provenance=override_provenance))
        return override_output
    predictions = predictions or {}
    validated = {}
    statuses = {}
    availability = {}
    independence = {}
    missing_predictions = []
    component_evidence_errors = {}
    for cid in sorted(weights):
        raw = predictions.get(cid)
        if raw is None:
            statuses[cid] = "missing"
            availability[cid] = False
            independence[cid] = {
                "status": "missing", "delegatedToReleased": False,
                "independentEvidence": False, "fallbackSource": None,
                "fallbackVersion": None, "fallbackReason": None,
            }
            missing_predictions.append(cid)
            continue
        info = _component_info_for_case(
            raw, case=case, target_scoring_version=active_version,
            scoring_weights=scoring_weights,
            min_draw_count=min_component_draw_count,
            ensemble_kind=ensemble_kind, context=f"component {cid}")
        validated[cid] = info
        statuses[cid] = info["status"] if info["available"] else "excluded"
        availability[cid] = bool(info["available"])
        if info.get("excludedByEvidence"):
            component_evidence_errors[cid] = copy.deepcopy(info.get("evidenceError"))
        independence[cid] = copy.deepcopy(info.get("independence") or {
            "status": statuses[cid], "delegatedToReleased": False,
            "independentEvidence": bool(info["available"]),
        })
    decision = _effective_component_weights(
        weights, availability, statuses, policy=fallback_policy,
        baseline_component_id=baseline_component_id,
        independence=independence)
    effective = decision["effectiveWeights"]
    if not effective:
        unavailable_provenance = {
            "source": candidate_id,
            "version": candidate_version,
            "reason": decision["reason"],
            "componentStatuses": copy.deepcopy(statuses),
            "componentIndependence": copy.deepcopy(independence),
        }
        coverage = {
            "status": mpc.STATUS_EXCLUDED,
            "reason": decision["reason"],
            "reasonCode": decision["reason"],
            "usableDrawCount": 0,
            "fallbackPolicy": fallback_policy,
            "missingComponents": decision["missingComponents"],
            "configuredWeights": dict(weights),
            "effectiveWeights": {},
            "frozen": True,
            "frozenRenormalization": False,
            "componentStatuses": statuses,
            "componentIndependence": copy.deepcopy(independence),
            "componentContractStatuses": {
                cid: validated[cid].get("contractStatus")
                for cid in validated},
            "available": False,
        }
        if component_evidence_errors:
            coverage["componentEvidenceErrors"] = copy.deepcopy(
                component_evidence_errors)
        unavailable_output = {
            **base_meta,
            "fitManifest": copy.deepcopy(ensemble_evidence.get("fitManifest")),
            "forecastBasis": "ensemble_unavailable",
            "coverage": coverage,
            "modelWeights": {},
            "componentCoverage": statuses,
            "scoreDraws": None,
            "boxScoreDraws": None,
            "available": False,
            "excluded": True,
            "provenance": unavailable_provenance,
        }
        unavailable_output.update(mpc.unavailable_output_fields(
            decision["reason"], provenance=unavailable_provenance,
            scoring_version=active_version, scoring_weights=scoring_weights))
        return unavailable_output
    component_ids = sorted(effective)
    probabilities = np.asarray([effective[cid] for cid in component_ids], dtype=float)
    probabilities = probabilities / probabilities.sum()
    # Component selection stream is separate from within-component draw streams.
    if component_choices is not None:
        if len(component_choices) != draw_count:
            raise ValueError("component_choices length must equal draw_count")
        chosen_components = [str(cid) for cid in component_choices]
        invalid = sorted(set(chosen_components) - set(component_ids))
        if invalid:
            raise ValueError(
                f"component_choices contains unavailable/non-effective components: {invalid}")
        chosen_index = np.asarray([component_ids.index(cid) for cid in chosen_components],
                                  dtype=int)
        choice_method = "forced_component_choices"
    else:
        choice_rng = _sampling_rng(seed, "component-choice", case_id, ensemble_kind,
                                   ",".join(component_ids))
        uniforms = choice_rng.random(draw_count)
        cumulative = np.cumsum(probabilities)
        chosen_index = np.searchsorted(cumulative, uniforms, side="right")
        chosen_index = np.minimum(chosen_index, len(component_ids) - 1)
        chosen_components = [component_ids[i] for i in chosen_index]
        choice_method = "fixed_weights"
    # Pre-draw deterministic within-component index streams for chosen components.
    within = {}
    for cid in sorted(set(chosen_components)):
        info = validated[cid]
        n_component = int(info["drawCount"])
        rng = _sampling_rng(seed, "within-component", case_id, cid)
        within[cid] = rng.integers(0, n_component, size=draw_count)
    component_counts = Counter(chosen_components)
    score_draws = np.empty(draw_count, dtype=float)
    box_fields_out = None
    minutes_out = None
    requires_minutes = sl.requires_minutes(scoring_weights)
    include_minutes = ensemble_kind == "rescoreable_box" and (
        requires_minutes or all(
            validated[cid].get("minutesDraws") is not None
            for cid in component_ids))
    if ensemble_kind == "rescoreable_box":
        canonical_fields = {field: np.empty(draw_count, dtype=np.int64)
                            for field in model_module.COUNTS}
        if include_minutes:
            minutes_out = np.empty(draw_count, dtype=float)
        for cid in component_ids:
            mask = np.asarray([c == cid for c in chosen_components], dtype=bool)
            if not mask.any():
                continue
            indices = within[cid][mask]
            fields = validated[cid]["boxFields"]
            for field in model_module.COUNTS:
                canonical_fields[field][mask] = fields[field][indices]
            if requires_minutes and validated[cid].get("minutesDraws") is None:
                raise sl.ScoringLineError(
                    f"component {cid} missing aligned minutesDraws for "
                    "minute-weighted ensemble scoring",
                    code="missing_minutes")
            if include_minutes and validated[cid].get("minutesDraws") is not None:
                minutes_out[mask] = validated[cid]["minutesDraws"][within[cid][mask]]
        # Every draw's canonical box line is paired with the exact fractional
        # minutes sampled from the same component draw; never a mean/rounded min.
        score_draws = score_box_fields(
            canonical_fields, scoring_weights, minutes=minutes_out)
        box_fields_out = {field: canonical_fields[field]
                          for field in sorted(canonical_fields)}
    else:
        for cid in component_ids:
            mask = np.asarray([c == cid for c in chosen_components], dtype=bool)
            if not mask.any():
                continue
            draws = validated[cid]["scoreDraws"]
            score_draws[mask] = draws[within[cid][mask]]
        box_fields_out = None
        minutes_out = None
    coverage_status = "fallback" if decision["fallbackUsed"] else "usable"
    model_weights = {cid: float(effective[cid]) for cid in component_ids}
    component_fallback_metadata = {}
    component_contract_statuses = {}
    for cid in component_ids:
        info = validated[cid]
        component_contract_statuses[cid] = info.get("contractStatus")
        outcome = info.get("predictionOutcome") or {}
        if isinstance(outcome.get("fallbackMetadata"), dict):
            component_fallback_metadata[cid] = copy.deepcopy(
                outcome["fallbackMetadata"])
        elif info.get("fallbackMetadata") is not None:
            component_fallback_metadata[cid] = copy.deepcopy(
                info["fallbackMetadata"])
    coverage = {
        "status": coverage_status,
        "reason": decision["reason"] or "usable_all_configured_components",
        "reasonCode": decision["reason"] or "usable_all_configured_components",
        "fallbackPolicy": fallback_policy,
        "renormalized": decision["renormalized"],
        "frozen": True,
        "frozenRenormalization": bool(decision["renormalized"]),
        "configuredWeights": dict(weights),
        "effectiveWeights": model_weights,
        "missingComponents": decision["missingComponents"],
        "fallbackComponents": decision["fallbackComponents"],
        "componentStatuses": statuses,
        "componentContractStatuses": component_contract_statuses,
        "componentIndependence": copy.deepcopy(independence),
        "componentFallbackMetadata": component_fallback_metadata,
        "independentComponents": decision.get("independentComponents", []),
        "delegatedComponents": decision.get("delegatedComponents", []),
        "independentEffectiveWeight": decision.get(
            "independentEffectiveWeight", 0.0),
        "delegatedEffectiveWeight": decision.get(
            "delegatedEffectiveWeight", 0.0),
        "componentDrawCounts": {cid: int(validated[cid]["drawCount"])
                                for cid in component_ids},
        "sampledComponentCounts": {cid: int(component_counts.get(cid, 0))
                                   for cid in component_ids},
        "componentChoiceMethod": choice_method,
    }
    if component_evidence_errors:
        coverage["componentEvidenceErrors"] = copy.deepcopy(
            component_evidence_errors)
    if ensemble_kind == "score_only":
        rescored = sorted(cid for cid in component_ids
                          if validated[cid].get("outputKind") == "rescoreable_box")
        direct = sorted(cid for cid in component_ids
                        if validated[cid].get("outputKind") != "rescoreable_box")
        coverage["componentRescoring"] = {
            "ensembleKind": "score_only",
            "scoringVersion": active_version,
            "rescoredComponents": rescored,
            "directScoreComponents": direct,
            "boxScoreDrawsExposed": False,
        }
    output_provenance = {
        "source": candidate_id,
        "version": candidate_version,
        "ensembleKind": ensemble_kind,
        "fallbackPolicy": fallback_policy,
        "configuredWeights": dict(weights),
        "effectiveWeights": model_weights,
        "frozenRenormalization": bool(decision["renormalized"]),
        "componentIndependence": copy.deepcopy(independence),
        "componentContractStatuses": component_contract_statuses,
    }
    output = {
        **base_meta,
        "fitManifest": copy.deepcopy(ensemble_evidence.get("fitManifest")),
        "forecastBasis": ("ensemble_rescoreable_box" if ensemble_kind == "rescoreable_box"
                          else "ensemble_score_only"),
        "coverage": coverage,
        "modelWeights": model_weights,
        "effectiveWeights": model_weights,
        "componentCoverage": statuses,
        "scoreDraws": score_draws,
        "scenarioIds": [f"{case_id}::ensemble::{i:04d}" for i in range(draw_count)],
        "available": True,
        "provenance": output_provenance,
    }
    if ensemble_kind == "rescoreable_box":
        output["boxScoreDraws"] = box_fields_out
        if minutes_out is not None:
            output["minutesDraws"] = minutes_out
    else:
        # Never expose synthetic component box scores for a direct score draw.
        output.pop("boxScoreDraws", None)
        output.pop("minutesDraws", None)
    fallback_meta = None
    if coverage_status == mpc.STATUS_FALLBACK:
        delegated_weight = float(decision.get("delegatedEffectiveWeight", 0.0))
        fallback_meta = mpc.build_fallback_metadata(
            source=candidate_id, version=candidate_version,
            reason=decision["reason"] or "component_fallback",
            usable_draw_count=draw_count, scoring_version=active_version,
            scoring_weights=scoring_weights,
            delegated_to_released=bool(delegated_weight > 0.0),
            extra={
                "effectiveWeights": model_weights,
                "configuredWeights": dict(weights),
                "fallbackPolicy": fallback_policy,
                "frozenRenormalization": bool(decision["renormalized"]),
                "componentIndependence": copy.deepcopy(independence),
            })
        output["fallbackMetadata"] = fallback_meta
    output["predictionOutcome"] = mpc.build_prediction_outcome(
        output, status=coverage_status,
        usable_draw_count=draw_count, scoring_version=active_version,
        scoring_weights=scoring_weights, fallback_metadata=fallback_meta,
        provenance=output_provenance)
    return output


# ---------------------------------------------------------------------------
# Weekly path sampling
def _weekly_same_game_sets(left, right, label="weekly comparison"):
    left_set = sorted(str(item) for item in left)
    right_set = sorted(str(item) for item in right)
    if left_set != right_set:
        raise ValueError(
            f"{label} requires identical game sets; refusing to average medians or "
            f"beat probabilities for different game sets: {left_set} != {right_set}")
    return left_set


def compare_weekly_game_sets(left_game_ids, right_game_ids):
    """Validate that two weekly predictions cover exactly the same game set."""
    return _weekly_same_game_sets(left_game_ids, right_game_ids)


def sample_weekly_path(
    game_cases, weights, *,
    ensemble_kind="score_only",
    scoring_weights=None,
    scoring_version=None,
    draw_count=320,
    seed=0,
    component_persistence=False,
    fallback_policy="renormalize",
    baseline_component_id=DEFAULT_BASELINE_COMPONENT,
    candidate_version=ENSEMBLE_VERSION,
    training_cutoff="unspecified",
    fit_manifest=None,
    calibration_cutoff=None,
    artifact_cutoffs=None,
    artifact_available_at=None,
    max_input_availability=None,
    input_availabilities=None,
):
    """Sample a player weekly path across games.

    ``game_cases`` maps gameId -> ``{"case": case_record, "predictions": {...}}``
    for the same player across the games in one weekly matchup path.  The
    current independent played-game default samples each game independently.
    Setting ``component_persistence=True`` draws one component index per path
    and reuses it across games for testing only; this variant reopens the
    weekly gate and is never the default.
    """
    if not isinstance(game_cases, dict) or not game_cases:
        raise ValueError("game_cases must be a nonempty mapping keyed by gameId")
    game_ids = sorted(str(key) for key in game_cases)
    if len(set(game_ids)) != len(game_ids):
        raise ValueError("duplicate game IDs in weekly path")
    if ensemble_kind not in ENSEMBLE_KINDS:
        raise ValueError(f"unsupported ensemble_kind: {ensemble_kind}")
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    computed_version = model_module.scoring_version(scoring_weights)
    active_version = str(scoring_version or computed_version)
    if active_version != computed_version:
        raise ValueError("scoring_version does not match scoring_weights")
    draw_count = int(draw_count)
    if draw_count < 1:
        raise ValueError("draw_count must be positive")
    weights = _as_weights_dict(weights)
    component_ids = sorted(weights)
    root_seed = int(seed)
    per_game = {}
    excluded_games = []
    availability_by_game = {}
    statuses_by_game = {}
    for game_id in game_ids:
        entry = game_cases[game_id]
        case = entry["case"]
        predictions = entry.get("predictions") or {}
        statuses, availability = {}, {}
        for cid in component_ids:
            raw = predictions.get(cid)
            if raw is None:
                statuses[cid] = "missing"
                availability[cid] = False
                continue
            info = _component_info_for_case(
                raw, case=case, target_scoring_version=active_version,
                scoring_weights=scoring_weights, min_draw_count=1,
                ensemble_kind=ensemble_kind,
                context=f"weekly component {cid}")
            statuses[cid] = info["status"] if info["available"] else "excluded"
            availability[cid] = bool(info["available"])
        statuses_by_game[game_id] = statuses
        availability_by_game[game_id] = availability
    persistence_components = None
    if component_persistence:
        # Draw one component per path from the global fixed weights; per-game
        # availability is handled by the predeclared fallback policy.
        persistence_rng = _sampling_rng(root_seed, "weekly-persistence",
                                        ",".join(game_ids), ensemble_kind)
        # Validate homogeneous availability for the predeclared weights; if a
        # component is missing in any game, fallback still draws once per path.
        probs = np.asarray([weights[cid] for cid in component_ids], dtype=float)
        probs = probs / probs.sum()
        u = persistence_rng.random(draw_count)
        idx = np.minimum(np.searchsorted(np.cumsum(probs), u, side="right"),
                         len(component_ids) - 1)
        persistence_components = [component_ids[i] for i in idx]
    path_score_draws = np.zeros(draw_count, dtype=float)
    fallback_any = False
    component_usage = Counter()
    per_game_summary = {}
    for game_id in game_ids:
        entry = game_cases[game_id]
        case = entry["case"]
        predictions = entry.get("predictions") or {}
        availability = availability_by_game[game_id]
        statuses = statuses_by_game[game_id]
        configured_availability = {
            cid: bool(availability.get(cid, False)) for cid in component_ids}
        if (bool(case.get("officialZeroOverride"))
                or (isinstance(case.get("coverage"), dict)
                    and case["coverage"].get("statusOverride"))):
            game_scores = np.zeros(draw_count, dtype=float)
            override_game = {
                "scoreDraws": game_scores, "overrideApplied": True,
                "forecastBasis": "official_status_zero",
                "coverage": {"status": "usable",
                             "reason": "official_status_override",
                             "overrideApplied": True,
                             "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO,
                             "usableDrawCount": draw_count},
                "ensembleKind": ensemble_kind,
            }
            override_game.update(mpc.official_zero_outcome_fields(
                scoring_version=active_version, scoring_weights=scoring_weights,
                draw_count=draw_count, reason="official_status_override",
                provenance={"source": "ensemble_weekly_official_override"}))
            per_game[game_id] = override_game
            per_game_summary[game_id] = {
                "overrideApplied": True, "available": True,
                "coverageStatus": "usable",
                "contractStatus": mpc.STATUS_OFFICIAL_ZERO,
                "componentCounts": {}}
            continue
        decision = _effective_component_weights(
            weights, configured_availability, statuses, policy=fallback_policy,
            baseline_component_id=baseline_component_id)
        effective = decision["effectiveWeights"]
        if not effective:
            excluded_games.append(game_id)
            unavailable_game = {
                "scoreDraws": None, "available": False,
                "coverage": {"status": mpc.STATUS_EXCLUDED,
                             "reason": decision["reason"],
                             "usableDrawCount": 0,
                             "configuredWeights": dict(weights),
                             "effectiveWeights": {},
                             "frozen": True,
                             "componentIndependence": copy.deepcopy(
                                 decision.get("componentIndependence") or {})},
                "ensembleKind": ensemble_kind,
                "modelWeights": {},
                "effectiveWeights": {},
            }
            unavailable_game.update(mpc.unavailable_output_fields(
                decision["reason"], scoring_version=active_version,
                scoring_weights=scoring_weights,
                provenance={"source": "weekly_ensemble_unavailable",
                            "reason": decision["reason"]}))
            per_game[game_id] = unavailable_game
            per_game_summary[game_id] = {
                "available": False, "status": "excluded",
                "contractStatus": mpc.STATUS_EXCLUDED,
                "coverageStatus": "excluded",
                "reason": decision["reason"], "componentCounts": {},
                "effectiveWeights": {},
                "frozenRenormalization": False,
                "componentIndependence": copy.deepcopy(
                    decision.get("componentIndependence") or {})}
            continue
        if decision["fallbackUsed"]:
            fallback_any = True
        chosen = None
        if component_persistence:
            # For each path draw, use the persisted component when available;
            # otherwise apply the predeclared fallback policy for that game.
            effective_ids = sorted(effective)
            effective_probs = np.asarray([effective[cid] for cid in effective_ids],
                                         dtype=float)
            effective_probs = effective_probs / effective_probs.sum()
            persist_rng = _sampling_rng(root_seed, "weekly-persistence-fallback",
                                        game_id, ensemble_kind)
            fallback_u = persist_rng.random(draw_count)
            fallback_choice = [effective_ids[i] for i in np.minimum(
                np.searchsorted(np.cumsum(effective_probs), fallback_u, side="right"),
                len(effective_ids) - 1)]
            chosen = []
            for i in range(draw_count):
                target = persistence_components[i]
                if target in effective and configured_availability.get(target, False):
                    chosen.append(target)
                else:
                    chosen.append(fallback_choice[i])
        # Sample component draws for this game under the active scoring kind.
        # In the independent played-game default no forced choices are passed,
        # so each played game uses its own deterministic choice stream.  The
        # persistence variant passes the once-per-path component choices.
        game_case_result = sample_ensemble_case(
            case, predictions, weights, ensemble_kind=ensemble_kind,
            scoring_weights=scoring_weights, scoring_version=active_version,
            draw_count=draw_count,
            seed=replay.paired_seed(root_seed, "weekly-game-draw", game_id),
            fallback_policy=fallback_policy,
            baseline_component_id=baseline_component_id,
            candidate_version=candidate_version,
            training_cutoff=training_cutoff,
            fit_manifest=fit_manifest,
            calibration_cutoff=calibration_cutoff,
            artifact_cutoffs=artifact_cutoffs,
            artifact_available_at=artifact_available_at,
            max_input_availability=max_input_availability,
            input_availabilities=input_availabilities,
            component_choices=chosen)
        if not game_case_result.get("available", True):
            excluded_games.append(game_id)
            per_game[game_id] = game_case_result
            per_game_summary[game_id] = {
                "available": False, "status": "excluded",
                "coverageStatus": "excluded", "componentCounts": {}}
            continue
        game_scores = np.asarray(game_case_result["scoreDraws"], dtype=float)
        if game_case_result.get("coverage", {}).get("status") == "fallback":
            fallback_any = True
        coverage_counts = game_case_result.get("coverage", {}).get(
            "sampledComponentCounts", {})
        component_counts = (
            {cid: int(Counter(chosen).get(cid, 0)) for cid in sorted(set(chosen))}
            if chosen is not None else
            {cid: int(count) for cid, count in sorted(coverage_counts.items())
             if int(count) > 0})
        game_coverage = game_case_result.get("coverage") or {}
        per_game[game_id] = {
            "scoreDraws": game_scores,
            "forecastBasis": game_case_result.get("forecastBasis"),
            "coverage": game_coverage,
            "modelWeights": game_case_result.get("modelWeights"),
            "effectiveWeights": game_case_result.get("effectiveWeights")
            or game_case_result.get("modelWeights"),
            "componentIndependence": copy.deepcopy(
                game_coverage.get("componentIndependence") or {}),
            "frozenRenormalization": bool(
                game_coverage.get("frozenRenormalization", False)),
            "scoringIdentity": mpc.scoring_identity(
                active_version, scoring_weights),
            "ensembleKind": ensemble_kind,
        }
        if game_case_result.get("predictionOutcome") is not None:
            per_game[game_id]["predictionOutcome"] = copy.deepcopy(
                game_case_result["predictionOutcome"])
        if game_case_result.get("fallbackMetadata") is not None:
            per_game[game_id]["fallbackMetadata"] = copy.deepcopy(
                game_case_result["fallbackMetadata"])
        if chosen is not None:
            per_game[game_id]["chosenComponents"] = chosen
            per_game[game_id]["effectiveWeights"] = effective
        if game_case_result.get("boxScoreDraws") is not None:
            per_game[game_id]["boxScoreDraws"] = game_case_result["boxScoreDraws"]
        if game_case_result.get("minutesDraws") is not None:
            per_game[game_id]["minutesDraws"] = game_case_result["minutesDraws"]
        for cid, count in component_counts.items():
            component_usage[cid] += int(count)
        path_score_draws += game_scores
        per_game_summary[game_id] = {
            "available": True,
            "coverageStatus": game_coverage.get("status", "usable"),
            "componentCounts": component_counts,
            "componentChoiceMethod": game_coverage.get(
                "componentChoiceMethod"),
            "effectiveWeights": per_game[game_id].get("effectiveWeights") or {},
            "frozen": True,
            "frozenRenormalization": bool(
                game_coverage.get("frozenRenormalization", False)),
            "componentIndependence": copy.deepcopy(
                game_coverage.get("componentIndependence") or {}),
            "componentContractStatuses": copy.deepcopy(
                game_coverage.get("componentContractStatuses") or {}),
            "fallbackMetadata": copy.deepcopy(
                game_case_result.get("fallbackMetadata")),
        }
    return {
        "ensembleVersion": ENSEMBLE_VERSION,
        "ensembleKind": ensemble_kind,
        "scoringVersion": active_version,
        "scoringWeights": scoring_weights,
        "gameIds": game_ids,
        "drawCount": draw_count,
        "seed": root_seed,
        "componentPersistence": bool(component_persistence),
        "componentChoiceMethod": ("persisted_once_per_path" if component_persistence
                                  else "independent_played_game"),
        "weeklyGate": {
            "defaultPolicy": "independent_played_game_component_draws",
            "reopenRequired": bool(component_persistence),
            "reason": ("component persistence across games is an unvalidated weekly variant; "
                       "independent played-game default retained"
                       if component_persistence else
                       "independent played-game default retained"),
            "neverAverageDifferentGameSets": True,
        },
        "fallbackUsed": bool(fallback_any),
        "available": not excluded_games,
        "excludedGames": list(excluded_games),
        "completeGameSetScored": not excluded_games,
        "componentUsage": dict(component_usage),
        "pathScoreDraws": path_score_draws,
        "perGame": per_game,
        "perGameSummary": per_game_summary,
        "modelWeights": weights,
        "configuredWeights": dict(weights),
        "effectiveWeightsByGame": {
            game_id: copy.deepcopy(
                per_game[game_id].get("effectiveWeights")
                or per_game[game_id].get("modelWeights") or {})
            for game_id in game_ids},
        "componentIndependenceByGame": {
            game_id: copy.deepcopy(
                per_game[game_id].get("componentIndependence")
                or (per_game[game_id].get("coverage") or {}).get(
                    "componentIndependence") or {})
            for game_id in game_ids},
        "frozenWeights": True,
        "fallbackAccounting": {
            "fallbackGames": sorted(
                game_id for game_id, summary in per_game_summary.items()
                if summary.get("coverageStatus") == mpc.STATUS_FALLBACK),
            "excludedGames": list(excluded_games),
            "frozenRenormalizationGames": sorted(
                game_id for game_id, summary in per_game_summary.items()
                if summary.get("frozenRenormalization")),
        },
        "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
        "candidateVersion": candidate_version,
        "trainingCutoff": training_cutoff,
    }


# ---------------------------------------------------------------------------
# Component bundle input contract, identity/cutoff validation and cohorts
BUNDLE_VERSION = "part2-task8-component-bundle-2"
PREDICTION_FIELDS = (
    "candidateId", "candidateVersion", "league", "scoringVersion",
    "featureVersion", "origin", "gameId", "playerId", "forecastBasis",
    "coverage", "trainingCutoff", "sourceVersions", "seed", "outputKind",
    "status", "reason", "drawCount", "scoreDraws", "boxScoreDraws",
    "minutesDraws", "scenarioIds", "provenance", "modelWeights",
    "componentCoverage", "contractVersion", "outputContractVersion",
    "predictionOutcome", "fallbackMetadata", "delegatedToReleased",
    "officialStatusZero",
)


def _parse_day(value, label):
    text = str(value or "").strip()
    if len(text) < 10:
        raise ValueError(f"{label} must be an ISO date YYYY-MM-DD")
    try:
        parsed = date.fromisoformat(text[:10])
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO date YYYY-MM-DD: {value!r}") from error
    return parsed.isoformat()


def resolve_scoring_config(*, scoring_version=None, scoring_weights=None,
                           league_id=None):
    """Resolve a canonical scoring configuration or validate explicit weights."""
    if scoring_weights is not None:
        weights = {str(key): float(value) for key, value in dict(scoring_weights).items()}
        version = model_module.scoring_version(weights)
        if scoring_version is not None and str(scoring_version) != version:
            raise ValueError(
                "explicit scoringWeights and scoringVersion disagree: "
                f"{version} != {scoring_version}")
        return {
            "leagueId": str(league_id) if league_id is not None else mr.PRIMARY_LEAGUE["leagueId"],
            "scoringWeights": weights,
            "scoringVersion": version,
            "source": "explicit_scoring_weights",
        }
    candidates = list(mr.CANONICAL_LEAGUES.values())
    if scoring_version is not None:
        matches = [item for item in candidates
                   if item["scoringVersion"] == str(scoring_version)]
        if not matches:
            raise ValueError(f"unknown scoringVersion: {scoring_version!r}")
        cfg = matches[0]
        if league_id is not None and str(league_id) != cfg["leagueId"]:
            # The same weights may be used by another league label; keep the
            # explicit league identity while using the exact weights.
            return {
                "leagueId": str(league_id),
                "scoringWeights": dict(cfg["weights"]),
                "scoringVersion": cfg["scoringVersion"],
                "source": "canonical_scoring_version_with_league_override",
            }
        return {
            "leagueId": cfg["leagueId"],
            "scoringWeights": dict(cfg["weights"]),
            "scoringVersion": cfg["scoringVersion"],
            "source": "canonical_scoring_version",
        }
    if league_id is not None:
        matches = [item for item in candidates if item["leagueId"] == str(league_id)]
        if len(matches) == 1:
            cfg = matches[0]
            return {
                "leagueId": cfg["leagueId"],
                "scoringWeights": dict(cfg["weights"]),
                "scoringVersion": cfg["scoringVersion"],
                "source": "canonical_league_id",
            }
    raise ValueError("scoring_weights or a recognized scoring_version/league_id is required")


def _extract_bundle_scoring(bundle):
    league = bundle.get("league")
    league_obj = league if isinstance(league, dict) else {}
    league_id = (bundle.get("leagueId") or league_obj.get("leagueId")
                 or (league if isinstance(league, str) and league else None))
    weights = bundle.get("scoringWeights")
    if weights is None:
        weights = league_obj.get("scoringWeights") or league_obj.get("weights")
    version = bundle.get("scoringVersion") or league_obj.get("scoringVersion")
    if weights is None and version is None and league_id is None:
        raise ValueError("bundle requires scoringVersion/scoringWeights/league identity")
    config = resolve_scoring_config(scoring_version=version,
                                    scoring_weights=weights,
                                    league_id=league_id)
    if version is not None and str(version) != config["scoringVersion"]:
        raise ValueError(
            f"bundle scoringVersion {version!r} does not match scoringWeights "
            f"({config['scoringVersion']})")
    return config


def _fold_spec(fold, label="fold"):
    if fold is None:
        return None
    if isinstance(fold, dict):
        spec = dict(fold)
    else:
        try:
            number = int(fold)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid {label}: {fold!r}") from error
        spec = next((dict(item) for item in mf.ROLLING_FOLDS
                     if int(item["fold"]) == number), None)
        if spec is None:
            raise ValueError(f"unknown rolling fold: {fold!r}")
    for required in ("fold", "trainEnd", "validationStart", "validationEnd"):
        if spec.get(required) in (None, ""):
            raise ValueError(f"{label} missing {required}")
    spec["fold"] = int(spec["fold"])
    spec["trainEnd"] = _parse_day(spec["trainEnd"], f"{label}.trainEnd")
    spec["validationStart"] = _parse_day(spec["validationStart"],
                                          f"{label}.validationStart")
    spec["validationEnd"] = _parse_day(spec["validationEnd"],
                                        f"{label}.validationEnd")
    if not (spec["trainEnd"] < spec["validationStart"] <= spec["validationEnd"]):
        raise ValueError(f"{label} has invalid chronological bounds")
    return spec


def validate_cutoff(training_cutoff, target_date, *, origin,
                    fold=None, evaluation_start=None, context="case",
                    calibration_cutoff=None):
    """Reject look-ahead estimator/calibration cutoffs and fold leakage.

    ``origin`` is required: the shared validator treats a date-only inclusive
    cutoff as the end of that UTC day and rejects a timestamp equal to the
    origin.  Target-date, evaluation-start and fold membership checks remain
    additional constraints.  When ``calibration_cutoff`` is supplied, both the
    estimator cutoff and the calibration artifact cutoff must pass.
    """
    if origin in (None, ""):
        raise ValueError(f"{context}: origin is required")
    if training_cutoff in (None, "") or replay.is_placeholder_cutoff(training_cutoff):
        raise ValueError(
            f"{context}: placeholder trainingCutoff {training_cutoff!r} is not valid "
            "point-in-time fit evidence")
    if calibration_cutoff not in (None, "") and replay.is_placeholder_cutoff(calibration_cutoff):
        raise ValueError(
            f"{context}: placeholder calibrationCutoff {calibration_cutoff!r} is not "
            "valid point-in-time fit evidence")
    target_day = _parse_day(target_date, f"{context}: targetDate")
    spec = _fold_spec(fold, f"{context}: fold")
    cutoff_value = replay.validate_information_cutoff(
        training_cutoff, origin=origin, label="trainingCutoff",
        target_date=target_day, fold=spec, evaluation_start=evaluation_start,
        context=context, calibration_cutoff=calibration_cutoff,
        calibration_label="calibrationCutoff")
    return cutoff_value


def _canonical_prediction_from_record(record):
    if isinstance(record.get("prediction"), dict):
        raw = dict(record["prediction"])
        # Record-level status/coverage can declare an explicit fallback or
        # exclusion and is preserved in provenance.
        for key in ("status", "reason", "coverage"):
            if key in record and key not in raw:
                raw[key] = record[key]
        return raw
    flat = {key: record[key] for key in PREDICTION_FIELDS if key in record}
    return flat if flat else None


def _normalize_outcome(record, case_identity, scoring_weights):
    raw = record.get("outcome")
    if raw is None:
        raw = record.get("outcomeRecord")
    coverage = record.get("coverage") if isinstance(record.get("coverage"), dict) else {}
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("outcome must be a mapping; raw events are never accepted")
    case_coverage = case_identity.get("coverage") if isinstance(
        case_identity.get("coverage"), dict) else {}
    override = bool(
        coverage.get("statusOverride")
        or case_coverage.get("statusOverride")
        or raw.get("statusOverride")
        or raw.get("officialStatusZero")
        or raw.get("officialZero")
        or str(raw.get("forecastBasis") or "") == "official_status_zero")
    if raw.get("outcomeId") not in (None, "") and str(raw["outcomeId"]) != case_identity["outcomeId"]:
        raise ValueError("outcomeId mismatch between outcome record and case identity")
    played_raw = raw.get("playedVerified", raw.get("played"))
    if played_raw is None:
        played = bool(raw.get("boxScore") or raw.get("line") or override)
    else:
        played = bool(played_raw)
    line = None
    box = raw.get("boxScore")
    candidate_outcome = None
    raw_minutes = raw.get("minutes")
    needs_minutes = sl.requires_minutes(scoring_weights)
    if isinstance(box, dict):
        # Task 1 verified outcome records use playedVerified + boxScore.
        candidate_outcome = dict(raw)
        candidate_outcome.setdefault("playedVerified", played)
        candidate_outcome["boxScore"] = box
        line = mf.outcome_line_for_scoring(candidate_outcome)
        if played and not override:
            if raw_minutes is None and needs_minutes:
                raise sl.ScoringLineError(
                    "missing minutes for a scoring configuration requiring minutes",
                    code="missing_minutes")
            if raw_minutes is not None:
                sl.validate_minutes_value(
                    raw_minutes, label="outcome minutes", allow_zero=False)
    elif isinstance(raw.get("line"), dict):
        supplied_line = dict(raw["line"])
        if "min" in supplied_line:
            raise sl.ScoringLineError(
                "fractional minutes must not be placed in outcome line counts",
                code="minutes_in_count_line")
        validated_line = sl.validate_scoring_line(
            supplied_line, require_complete=False, context="outcome line")
        if all(field in validated_line for field in model_module.COUNTS):
            line = {field: int(validated_line[field])
                    for field in model_module.COUNTS}
        if played and not override:
            if raw_minutes is None and needs_minutes:
                raise sl.ScoringLineError(
                    "missing minutes for a scoring configuration requiring minutes",
                    code="missing_minutes")
            if raw_minutes is not None:
                sl.validate_minutes_value(
                    raw_minutes, label="outcome minutes", allow_zero=False)
    actual_raw = raw.get("actualScore", raw.get("actual", raw.get("score")))
    actual = None
    provisional_actual = None
    classification = None
    evidence = None
    if override:
        played = True
        actual = 0.0
    elif actual_raw is not None:
        try:
            actual = float(actual_raw)
        except (TypeError, ValueError) as error:
            raise ValueError("outcome actual score must be numeric") from error
        if not math.isfinite(actual):
            raise ValueError("outcome actual score must be finite")
        if isinstance(raw, dict):
            evidence_record = {
                "status": raw.get("status", "played" if played else "unknown"),
                "minutes": raw_minutes,
                "boxScore": line if line is not None else box,
                "disciplineVerified": raw.get("disciplineVerified"),
                "gameId": raw.get("gameId", case_identity.get("gameId")),
                "playerId": raw.get("playerId", case_identity.get("playerId")),
                "targetDate": raw.get("targetDate", case_identity.get("targetDate")),
                "source": raw.get("source") or "ml_ensemble_outcome",
            }
            classification = mf.outcome_evidence(evidence_record, scoring_weights)
            evidence = grading_evidence.evidence_summary(classification)
            if grading_evidence.is_provisional_played(classification):
                provisional_actual = mf.outcome_diagnostic_score(
                    evidence_record, scoring_weights)
    elif played and line is not None:
        evidence_record = {
            "status": (raw.get("status") or "played") if isinstance(raw, dict) else "played",
            "minutes": raw_minutes,
            "boxScore": line,
            "disciplineVerified": (raw.get("disciplineVerified")
                                   if isinstance(raw, dict) else None),
            "gameId": (raw.get("gameId") if isinstance(raw, dict) else None)
            or case_identity.get("gameId"),
            "playerId": (raw.get("playerId") if isinstance(raw, dict) else None)
            or case_identity.get("playerId"),
            "targetDate": (raw.get("targetDate") if isinstance(raw, dict) else None)
            or case_identity.get("targetDate"),
            "source": (raw.get("source") if isinstance(raw, dict) else None)
            or "ml_ensemble_outcome",
        }
        classification = mf.outcome_evidence(evidence_record, scoring_weights)
        evidence = grading_evidence.evidence_summary(classification)
        if grading_evidence.is_authoritative_played(classification):
            actual = float(classification["scoring"]["authoritativeFpts"])
        elif grading_evidence.is_provisional_played(classification):
            actual = None
            provisional_actual = mf.outcome_diagnostic_score(
                evidence_record, scoring_weights)
        else:
            actual = None
            reason = (evidence.get("scoringReason") or evidence.get("reason")
                      or evidence.get("resultState"))
            if needs_minutes and evidence.get("resultState") == "unknown_incomplete":
                raise sl.ScoringLineError(
                    "played outcome minutes unavailable for scoring configuration",
                    code="missing_minutes")
            raise ValueError(
                "played outcome evidence unavailable for scoring: " + str(reason))
    if played and actual is None and provisional_actual is None:
        raise ValueError(
            "played outcome requires actual score or a complete verified box line")
    result_state = (classification or {}).get("resultState")
    grade_availability = ((classification or {}).get("grade") or {}).get(
        "availability")
    scoring_status = ((classification or {}).get("scoring") or {}).get("status")
    return {
        "playedVerified": bool(played),
        "officialZeroOverride": override,
        "actual": actual,
        "provisionalActual": provisional_actual,
        "outcomeAuthoritative": bool(override or actual is not None),
        "resultState": result_state or ("verified_played" if played else "verified_dnp"),
        "gradeAvailability": grade_availability or "authoritative",
        "scoringEvidenceStatus": scoring_status,
        "scoringEvidenceReason": (evidence or {}).get("scoringReason"),
        "evidence": evidence,
        "outcomeLine": line,
        "sourceStatus": raw.get("status"),
        "outcomeVersion": raw.get("outcomeVersion"),
    }


def _lead_bucket_for(origin, target_date, record):
    explicit = record.get("leadBucket")
    if explicit:
        return str(explicit)
    hours = record.get("originLeadHours")
    if hours is None:
        offset_days = record.get("originLeadOffsetDays")
        if offset_days is not None:
            hours = float(offset_days) * 24.0
    if hours is None:
        target_midnight = datetime.combine(date.fromisoformat(target_date),
                                            datetime.min.time(), tzinfo=timezone.utc)
        hours = (target_midnight - replay.parse_timestamp(origin)).total_seconds() / 3600.0
    hours = float(hours)
    for lower, upper, name in mf.LEAD_BUCKETS:
        if hours >= lower and (upper is None or hours < upper):
            return name
    return "lead_unknown"


def _history_bucket_for(record):
    explicit = record.get("historyBucket")
    if explicit:
        return str(explicit)
    games = record.get("historyGames")
    if games is None:
        return "history_unknown"
    games = int(games)
    if games < 3:
        return "history_0_2"
    if games < 10:
        return "history_3_9"
    return "history_10_plus"


def _role_bucket_for(record, outcome):
    explicit = record.get("roleBucket")
    if explicit:
        return str(explicit)
    role = record.get("role")
    if isinstance(role, str) and role:
        return role
    if outcome.get("sourceStatus") == "played":
        starter = record.get("starter")
        if starter is not None:
            return "starter" if bool(starter) else "bench"
    return "role_unknown"


def validate_fit_cohort_split(cases, *, before_date, label="fit cohort"):
    """Reject any fit case dated on/after the evaluation block start."""
    boundary = _parse_day(before_date, f"{label} before_date")
    offenders = [case["caseId"] for case in cases
                 if str(case["targetDate"])[:10] >= boundary]
    if offenders:
        raise ValueError(
            f"{label}: fit cutoff leakage: {len(offenders)} case(s) dated on/after "
            f"{boundary}; first={offenders[0]}")
    return boundary


_CALIBRATION_CUTOFF_KEYS = (
    "calibrationCutoff", "calibrationTrainingCutoff",
    "calibrationFitCutoff", "calibrationInformationCutoff",
)


def _collect_calibration_cutoffs(bundle, record, case, prediction=None):
    """Collect calibration-artifact cutoffs from record/case/prediction/bundle."""
    found = []

    def add(value, label):
        if value in (None, ""):
            return
        if replay.is_placeholder_cutoff(value):
            raise ValueError(
                f"placeholder calibration cutoff {value!r} at {label} is not valid "
                "point-in-time evidence")
        normalized = replay.normalize_cutoff(value, label=label)
        if normalized not in {item[1] for item in found}:
            found.append((label, normalized))

    for label, source in (("bundle", bundle), ("record", record),
                          ("case", case), ("prediction", prediction)):
        if not isinstance(source, dict):
            continue
        for key in _CALIBRATION_CUTOFF_KEYS:
            if source.get(key) not in (None, ""):
                add(source[key], f"{label}.{key}")
        manifest = source.get("fitManifest")
        if isinstance(manifest, dict):
            if manifest.get("calibrationInformationCutoff") not in (None, ""):
                add(manifest["calibrationInformationCutoff"],
                    f"{label}.fitManifest.calibrationInformationCutoff")
            cutoffs = manifest.get("artifactCutoffs")
            if isinstance(cutoffs, dict) and cutoffs.get("calibration_transform") not in (None, ""):
                add(cutoffs["calibration_transform"],
                    f"{label}.fitManifest.artifactCutoffs.calibration_transform")
        cutoffs = source.get("artifactCutoffs")
        if (isinstance(cutoffs, dict)
                and cutoffs.get("calibration_transform") not in (None, "")):
            add(cutoffs["calibration_transform"],
                f"{label}.artifactCutoffs.calibration_transform")
    return found


def _validate_bundle_fit_manifests(bundle, record, case, prediction, *,
                                   origin, target_day, outcome_id, fold_spec,
                                   evaluation_start, context):
    """Validate any embedded fit manifests against this case origin/outcome."""
    normalized = []
    for label, source in (("bundle", bundle), ("record", record),
                          ("case", case), ("prediction", prediction)):
        if not isinstance(source, dict):
            continue
        manifest = source.get("fitManifest")
        if manifest is None:
            continue
        validated = replay.validate_fit_manifest(
            manifest, origin=origin, target_date=target_day, fold=fold_spec,
            evaluation_start=evaluation_start, evaluated_outcome_ids=[outcome_id],
            context=f"{context} {label}.fitManifest")
        normalized.append(validated)
    return normalized


def _validate_bundle_artifact_cutoffs(bundle, record, case, prediction, *,
                                      origin, target_day, fold_spec,
                                      evaluation_start, context):
    """Validate top-level ``artifactCutoffs`` role mappings at this case origin."""
    normalized = []
    for label, source in (("bundle", bundle), ("record", record),
                          ("case", case), ("prediction", prediction)):
        if not isinstance(source, dict):
            continue
        cutoffs = source.get("artifactCutoffs")
        if cutoffs is None:
            continue
        validated = replay.validate_artifact_cutoffs(
            cutoffs, origin=origin, target_date=target_day, fold=fold_spec,
            evaluation_start=evaluation_start,
            context=f"{context} {label}.artifactCutoffs")
        normalized.append((label, validated))
    return normalized


def normalize_component_bundle(bundle, *, scoring_weights=None,
                               scoring_version=None, league_id=None,
                               ensemble_kind=None, min_draw_count=1):
    """Validate and normalize a chronological out-of-fold component bundle."""
    if not isinstance(bundle, dict):
        raise ValueError("component bundle must be a mapping")
    if bundle.get("bundleVersion") not in (None, BUNDLE_VERSION):
        raise ValueError(
            f"unsupported bundleVersion: {bundle.get('bundleVersion')!r}")
    component_id = str(bundle.get("componentId") or "").strip()
    component_version = str(bundle.get("componentVersion") or "").strip()
    if not component_id or not component_version:
        raise ValueError("bundle requires componentId and componentVersion")
    if "componentRole" in bundle and bundle["componentRole"] is not None:
        bundle_role = str(bundle["componentRole"])
    else:
        bundle_role = None
    feature_version = str(bundle.get("featureVersion") or "")
    if feature_version != mf.FEATURE_VERSION:
        raise ValueError(
            f"bundle featureVersion mismatch: {feature_version!r} != "
            f"{mf.FEATURE_VERSION!r}")
    origin_version = str(bundle.get("originVersion") or replay.ORIGIN_VERSION)
    if origin_version != replay.ORIGIN_VERSION:
        raise ValueError(
            f"bundle originVersion mismatch: {origin_version!r} != "
            f"{replay.ORIGIN_VERSION!r}")
    if bundle.get("replayVersion") not in (None, mr.REPLAY_VERSION):
        raise ValueError("bundle replayVersion mismatch")
    if bundle.get("outputContractVersion") not in (None, mr.OUTPUT_CONTRACT_VERSION):
        raise ValueError("bundle outputContractVersion mismatch")
    config = _extract_bundle_scoring(bundle)
    if scoring_version is not None and config["scoringVersion"] != str(scoring_version):
        raise ValueError(
            "mixed scoring versions: bundle scoringVersion "
            f"{config['scoringVersion']} != target {scoring_version}")
    if scoring_weights is not None:
        target_config = resolve_scoring_config(scoring_weights=scoring_weights,
                                                scoring_version=config["scoringVersion"],
                                                league_id=league_id)
        if target_config["scoringVersion"] != config["scoringVersion"]:
            raise ValueError("bundle scoringVersion disagrees with target scoringWeights")
        if target_config["scoringWeights"] != config["scoringWeights"]:
            raise ValueError("bundle scoringWeights disagree with target weights")
    elif scoring_version is not None:
        target_config = resolve_scoring_config(scoring_version=scoring_version,
                                                league_id=league_id)
        if target_config["scoringWeights"] != config["scoringWeights"]:
            raise ValueError("bundle scoringWeights disagree with target scoringVersion")
    if league_id is not None and str(league_id) != config["leagueId"]:
        raise ValueError(
            f"bundle league mismatch: {config['leagueId']} != {league_id}")
    if ensemble_kind is not None:
        if ensemble_kind not in ENSEMBLE_KINDS:
            raise ValueError(f"unsupported ensemble_kind: {ensemble_kind}")
        declared_kind = bundle.get("outputKind")
        if (ensemble_kind == "rescoreable_box"
                and str(declared_kind or "") == "score_only"):
            raise ValueError(
                f"direct score-only component {component_id} cannot enter a "
                "rescoreable box ensemble")
        if (bundle_role and "direct" in bundle_role.casefold()
                and ensemble_kind == "rescoreable_box"):
            raise ValueError(
                f"direct score-only component {component_id} cannot enter a "
                "rescoreable box ensemble")
    bundle_out_of_fold = bundle.get("outOfFold")
    if bundle_out_of_fold is not None and bundle_out_of_fold is not True:
        raise ValueError(
            "chronological out-of-fold predictions required: bundle outOfFold must be true")
    bundle_cutoff = bundle.get("trainingCutoff")
    if bundle_cutoff not in (None, ""):
        if replay.is_placeholder_cutoff(bundle_cutoff):
            raise ValueError(
                f"placeholder bundle trainingCutoff {bundle_cutoff!r} is not valid "
                "point-in-time fit evidence")
        bundle_cutoff = replay.normalize_cutoff(
            bundle_cutoff, label="bundle trainingCutoff")
    bundle_fold = bundle.get("foldInfo", bundle.get("fold"))
    bundle_split = bundle.get("evaluationSplit", bundle.get("split"))
    records = bundle.get("cases")
    if records is None:
        records = bundle.get("predictions")
    if not isinstance(records, list) or not records:
        raise ValueError("bundle requires a nonempty cases/predictions list")
    normalized_cases = {}
    order = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"bundle case #{index} must be a mapping")
        case = record.get("case") if isinstance(record.get("case"), dict) else {}
        def pick(key, default=None):
            if key in record and record[key] is not None:
                return record[key]
            if key in case and case[key] is not None:
                return case[key]
            return default
        if pick("componentId") not in (None, "") and str(pick("componentId")) != component_id:
            raise ValueError("record componentId does not match bundle componentId")
        game_id = pick("gameId")
        player_id = pick("playerId")
        target_raw = pick("targetDate")
        origin_raw = pick("origin")
        if game_id in (None, "") or player_id in (None, "") or target_raw in (None, "") \
                or origin_raw in (None, ""):
            raise ValueError(f"case #{index} requires origin, targetDate, gameId, playerId")
        game_id = str(game_id)
        player_id = str(player_id)
        target_day = _parse_day(target_raw, f"case #{index} targetDate")
        origin = replay.iso_timestamp(origin_raw)
        canonical_case_id = replay.case_id(origin, target_day, player_id, game_id)
        provided_case_id = pick("caseId")
        if provided_case_id not in (None, "") and str(provided_case_id) != canonical_case_id:
            raise ValueError(
                f"caseId {provided_case_id!r} does not match canonical task 1 "
                f"identity {canonical_case_id!r}")
        canonical_outcome_id = mf.outcome_id(target_day, game_id, player_id)
        provided_outcome_id = pick("outcomeId")
        if provided_outcome_id not in (None, "") and str(provided_outcome_id) != canonical_outcome_id:
            raise ValueError(
                f"outcomeId {provided_outcome_id!r} does not match canonical "
                f"task 1 outcomeId {canonical_outcome_id!r}")
        if canonical_case_id in normalized_cases:
            raise ValueError(f"duplicated caseId in bundle: {canonical_case_id}")
        record_feature = str(pick("featureVersion", feature_version))
        if record_feature != mf.FEATURE_VERSION:
            raise ValueError(
                f"record featureVersion mismatch: {record_feature!r}")
        record_origin_version = str(pick("originVersion", origin_version))
        if record_origin_version != replay.ORIGIN_VERSION:
            raise ValueError(f"record originVersion mismatch: {record_origin_version!r}")
        record_version = str(pick("scoringVersion", config["scoringVersion"]))
        if record_version != config["scoringVersion"]:
            raise ValueError(
                f"record scoringVersion {record_version!r} differs from bundle "
                f"scoringVersion {config['scoringVersion']!r}")
        record_league = pick("leagueId")
        if record_league is None:
            league_field = pick("league")
            if isinstance(league_field, dict):
                record_league = league_field.get("leagueId")
            elif isinstance(league_field, str) and league_field:
                record_league = league_field
        if record_league not in (None, "") and str(record_league) != config["leagueId"]:
            raise ValueError(
                f"record league {record_league!r} differs from bundle league "
                f"{config['leagueId']!r}")
        try:
            case_weight = float(pick("caseWeight", 1.0))
        except (TypeError, ValueError) as error:
            raise ValueError("caseWeight must be numeric") from error
        if not math.isfinite(case_weight) or case_weight <= 0:
            raise ValueError("caseWeight must be finite and positive")
        record_out_of_fold = pick("outOfFold", bundle_out_of_fold)
        if record_out_of_fold is not True:
            raise ValueError(
                "chronological out-of-fold predictions required: outOfFold must be true")
        record_fold = pick("foldInfo", None)
        if record_fold is None:
            record_fold = pick("fold", bundle_fold)
        fold_spec = _fold_spec(record_fold, f"case {canonical_case_id} fold")
        evaluation_start = pick("evaluationStart")
        if evaluation_start is not None and fold_spec is not None:
            if _parse_day(evaluation_start, "evaluationStart") != fold_spec["validationStart"]:
                raise ValueError("evaluationStart disagrees with fold validationStart")
        cutoff_raw = pick("trainingCutoff", bundle_cutoff)
        prediction_raw = _canonical_prediction_from_record(record)
        calibration_entries = _collect_calibration_cutoffs(
            bundle, record, case, prediction_raw)
        calibration_cutoff = (
            calibration_entries[0][1] if calibration_entries else None)
        cutoff_day = validate_cutoff(
            cutoff_raw, target_day, origin=origin, fold=fold_spec,
            evaluation_start=evaluation_start,
            context=f"component {component_id} case {canonical_case_id}",
            calibration_cutoff=calibration_cutoff)
        for calibration_label, calibration_value in calibration_entries[1:]:
            replay.validate_information_cutoff(
                calibration_value, origin=origin,
                label=f"calibrationCutoff({calibration_label})",
                target_date=target_day, fold=fold_spec,
                evaluation_start=evaluation_start,
                context=f"component {component_id} case {canonical_case_id}")
        _validate_bundle_artifact_cutoffs(
            bundle, record, case, prediction_raw, origin=origin,
            target_day=target_day, fold_spec=fold_spec,
            evaluation_start=evaluation_start,
            context=f"component {component_id} case {canonical_case_id}")
        validated_manifests = _validate_bundle_fit_manifests(
            bundle, record, case, prediction_raw, origin=origin,
            target_day=target_day, outcome_id=canonical_outcome_id,
            fold_spec=fold_spec, evaluation_start=evaluation_start,
            context=f"component {component_id} case {canonical_case_id}")
        for manifest in validated_manifests:
            if manifest["fitInformationCutoff"] != replay.normalize_cutoff(
                    cutoff_raw, label="case trainingCutoff"):
                raise ValueError(
                    "case trainingCutoff disagrees with fitManifest "
                    "fitInformationCutoff")
        split_value = pick("split", pick("evaluationSplit", bundle_split))
        if split_value in (None, ""):
            split_value = mf.split_for_date(target_day)
        split_value = str(split_value)
        if split_value in ("training",):
            raise ValueError("out-of-fold prediction cannot be in the training split")
        coverage = record.get("coverage") if isinstance(record.get("coverage"), dict) else {}
        if isinstance(record.get("case"), dict) and isinstance(
                record["case"].get("coverage"), dict):
            case_cov = record["case"]["coverage"]
            merged_cov = dict(case_cov)
            merged_cov.update(coverage)
            coverage = merged_cov
        identity = {
            "caseId": canonical_case_id, "outcomeId": canonical_outcome_id,
            "gameId": game_id, "playerId": player_id, "targetDate": target_day,
            "origin": origin, "featureVersion": mf.FEATURE_VERSION,
            "originVersion": replay.ORIGIN_VERSION,
            "leagueId": config["leagueId"],
            "scoringVersion": config["scoringVersion"],
            "caseWeight": case_weight, "coverage": coverage,
        }
        outcome = _normalize_outcome(record, identity, config["scoringWeights"])
        # Prediction presence/status.
        record_status = str(pick("status") or "").strip().casefold()
        if prediction_raw is None and record_status == "missing":
            component_entry = {
                "available": False, "status": "missing",
                "contractStatus": "missing",
                "reason": pick("reason") or "component_case_missing",
                "explicitFallback": False, "outputKind": None,
                "scoreDraws": None, "boxFields": None, "minutesDraws": None,
                "drawCount": 0, "outputScoringVersion": None, "rescored": False,
                "seed": None, "trainingCutoff": cutoff_day,
                "predictionTrainingCutoff": None,
                "predictionOutcome": None,
                "independence": {
                    "status": "missing", "delegatedToReleased": False,
                    "independentEvidence": False, "fallbackSource": None,
                    "fallbackVersion": None, "fallbackReason": None},
                "delegatedToReleased": False,
                "independentEvidence": False,
            }
        elif prediction_raw is None:
            raise ValueError(
                f"component {component_id} case {canonical_case_id} has no prediction")
        else:
            if record_status == "missing":
                prediction_raw["status"] = "missing"
            elif record_status in ("usable", "fallback", "excluded", "unavailable",
                                   "official_status_zero") and \
                    "status" not in prediction_raw:
                prediction_raw["status"] = record_status
            if prediction_raw.get("status") == "missing":
                component_entry = {
                    "available": False, "status": "missing",
                    "contractStatus": "missing",
                    "reason": prediction_raw.get("reason") or "component_case_missing",
                    "explicitFallback": False, "outputKind": prediction_raw.get("outputKind"),
                    "scoreDraws": None, "boxFields": None, "minutesDraws": None,
                    "drawCount": 0, "outputScoringVersion": prediction_raw.get("scoringVersion"),
                    "rescored": False, "seed": prediction_raw.get("seed"),
                    "trainingCutoff": cutoff_day,
                    "predictionTrainingCutoff": prediction_raw.get("trainingCutoff"),
                    "predictionOutcome": None,
                    "independence": {
                        "status": "missing", "delegatedToReleased": False,
                        "independentEvidence": False, "fallbackSource": None,
                        "fallbackVersion": None, "fallbackReason": None},
                    "delegatedToReleased": False,
                    "independentEvidence": False,
                }
            else:
                if prediction_raw.get("scoringVersion") in (None, ""):
                    raise ValueError("prediction requires explicit scoringVersion")
                if str(prediction_raw["scoringVersion"]) != config["scoringVersion"]:
                    raise ValueError(
                        "prediction scoringVersion disagrees with case scoringVersion")
                for field_name in ("gameId", "playerId", "featureVersion"):
                    if (prediction_raw.get(field_name) not in (None, "")
                            and str(prediction_raw[field_name]) != str(identity[field_name])):
                        raise ValueError(
                            f"prediction {field_name} disagrees with case identity")
                if prediction_raw.get("origin") not in (None, ""):
                    if replay.iso_timestamp(prediction_raw["origin"]) != origin:
                        raise ValueError("prediction origin disagrees with case identity")
                if prediction_raw.get("trainingCutoff") not in (None, ""):
                    prediction_cutoff = replay.normalize_cutoff(
                        prediction_raw["trainingCutoff"],
                        label="prediction.trainingCutoff")
                    if prediction_cutoff != cutoff_day:
                        raise ValueError(
                            "prediction trainingCutoff disagrees with case trainingCutoff")
                if ensemble_kind == "rescoreable_box" and str(
                        prediction_raw.get("outputKind") or "") == "score_only":
                    raise ValueError(
                        f"direct score-only component {component_id} cannot enter "
                        "a rescoreable box ensemble")
                validated = validate_component_prediction(
                    prediction_raw,
                    target_scoring_version=config["scoringVersion"],
                    scoring_weights=config["scoringWeights"],
                    min_draw_count=int(min_draw_count))
                explicit_fallback = bool(
                    validated["status"] == "fallback"
                    or validated.get("contractStatus") == mpc.STATUS_FALLBACK
                    or str(pick("forecastBasis") or prediction_raw.get("forecastBasis") or "")
                    == "fallback")
                component_entry = {
                    "available": bool(validated["available"]),
                    "status": validated["status"] if validated["available"] else "excluded",
                    "contractStatus": validated.get("contractStatus"),
                    "reason": validated.get("reason"),
                    "explicitFallback": explicit_fallback,
                    "fallbackMetadata": copy.deepcopy(
                        validated.get("fallbackMetadata")),
                    "delegatedToReleased": bool(
                        validated.get("delegatedToReleased")
                        or (validated.get("independence") or {}).get(
                            "delegatedToReleased")),
                    "independentEvidence": bool(
                        validated.get("independentEvidence")
                        if validated.get("independentEvidence") is not None
                        else (validated.get("independence") or {}).get(
                            "independentEvidence")),
                    "independence": copy.deepcopy(
                        validated.get("independence") or {
                            "status": validated.get("contractStatus"),
                            "delegatedToReleased": bool(
                                validated.get("delegatedToReleased")),
                            "independentEvidence": bool(
                                validated.get("independentEvidence")),
                            "fallbackSource": None, "fallbackVersion": None,
                            "fallbackReason": None}),
                    "predictionOutcome": copy.deepcopy(
                        validated.get("predictionOutcome")),
                    "outputKind": validated["outputKind"],
                    "scoreDraws": validated["scoreDraws"],
                    "boxFields": validated["boxFields"],
                    "minutesDraws": validated["minutesDraws"],
                    "drawCount": int(validated["drawCount"]),
                    "outputScoringVersion": validated["outputScoringVersion"],
                    "rescored": bool(validated["rescored"]),
                    "seed": validated.get("seed"),
                    "trainingCutoff": cutoff_day,
                    "predictionTrainingCutoff": validated.get("trainingCutoff"),
                }
        component_entry["calibrationCutoff"] = calibration_cutoff
        normalized_cases[canonical_case_id] = {
            "identity": identity, "outcome": outcome,
            "component": component_entry,
            "split": split_value, "fold": fold_spec,
            "cutoff": cutoff_day,
            "calibrationCutoff": calibration_cutoff,
            "fitManifest": (validated_manifests[0]
                            if validated_manifests else None),
            "record": record,
        }
        order.append(canonical_case_id)
    return {
        "bundleVersion": BUNDLE_VERSION,
        "componentId": component_id,
        "componentVersion": component_version,
        "componentRole": bundle_role,
        "leagueId": config["leagueId"],
        "scoringVersion": config["scoringVersion"],
        "scoringWeights": config["scoringWeights"],
        "scoringSource": config["source"],
        "featureVersion": mf.FEATURE_VERSION,
        "originVersion": replay.ORIGIN_VERSION,
        "outOfFold": True,
        "trainingCutoff": bundle_cutoff,
        "fold": _fold_spec(bundle_fold, "bundle fold") if bundle_fold is not None else None,
        "evaluationSplit": bundle_split,
        "sourceVersions": dict(bundle.get("sourceVersions") or {}),
        "provenance": dict(bundle.get("provenance") or {}),
        "cases": normalized_cases,
        "caseOrder": order,
    }


def _identity_comparison_fields():
    return ("outcomeId", "gameId", "playerId", "targetDate", "origin",
            "featureVersion", "originVersion", "leagueId", "scoringVersion",
            "caseWeight")


def build_cohort(bundles, *, scoring_weights=None, scoring_version=None,
                 league_id=None, ensemble_kind="score_only",
                 baseline_component_id=DEFAULT_BASELINE_COMPONENT,
                 min_draw_count=1):
    """Match normalized component bundles by exact task 1 case identity.

    Never averages or joins cases with different origin/target/game/player,
    scoring version, feature version or outcome identity.  Returns in-memory
    arrays for fitting/evaluation; durable artifacts keep only summaries.
    """
    if ensemble_kind not in ENSEMBLE_KINDS:
        raise ValueError(f"unsupported ensemble_kind: {ensemble_kind}")
    if isinstance(bundles, dict):
        items = list(bundles.items())
    else:
        items = [(None, bundle) for bundle in bundles]
    normalized = {}
    for key, bundle in items:
        item = normalize_component_bundle(
            bundle, scoring_weights=scoring_weights,
            scoring_version=scoring_version, league_id=league_id,
            ensemble_kind=ensemble_kind, min_draw_count=min_draw_count)
        if key is not None and str(key) != item["componentId"]:
            raise ValueError("bundle mapping key does not match componentId")
        if item["componentId"] in normalized:
            raise ValueError(f"duplicate componentId: {item['componentId']}")
        normalized[item["componentId"]] = item
    if not normalized:
        raise ValueError("at least one component bundle is required")
    if scoring_version is not None:
        target_version = str(scoring_version)
    elif scoring_weights is not None:
        target_version = model_module.scoring_version(dict(scoring_weights))
    else:
        target_version = next(iter(normalized.values()))["scoringVersion"]
    target_league = league_id
    if target_league is None:
        target_league = next(iter(normalized.values()))["leagueId"]
    if scoring_weights is None:
        weights_source = next((item["scoringWeights"] for item in normalized.values()
                               if item["scoringVersion"] == target_version), None)
        if weights_source is None:
            raise ValueError("mixed or unknown scoring versions across bundles")
        target_weights = dict(weights_source)
    else:
        target_weights = {str(k): float(v) for k, v in dict(scoring_weights).items()}
        if model_module.scoring_version(target_weights) != target_version:
            raise ValueError("target scoring_version disagrees with scoring_weights")
    for component_id, item in normalized.items():
        if item["scoringVersion"] != target_version:
            raise ValueError(
                "mixed scoring versions are never combined: "
                f"{item['componentId']} has {item['scoringVersion']} != {target_version}")
        if item["leagueId"] != str(target_league):
            raise ValueError(
                f"mixed league identities are never combined: {item['leagueId']} "
                f"!= {target_league}")
        if item["scoringWeights"] != target_weights:
            raise ValueError(
                f"scoring weights differ within scoringVersion for {item['componentId']}")
    component_ids = list(normalized)
    if baseline_component_id not in normalized:
        # Baseline fallback policy can still be evaluated; record absent baseline.
        pass
    all_case_ids = set()
    for item in normalized.values():
        all_case_ids.update(item["cases"])
    cases = []
    availability_counts = Counter()
    status_counts = Counter()
    explicit_fallback_counts = Counter()
    for case_id in sorted(all_case_ids, key=lambda cid: (
            next((entry["identity"]["targetDate"] for entry in
                  (bundle["cases"].get(cid) for bundle in normalized.values())
                  if entry is not None), ""),
            next((entry["identity"]["origin"] for entry in
                  (bundle["cases"].get(cid) for bundle in normalized.values())
                  if entry is not None), ""),
            next((entry["identity"]["gameId"] for entry in
                  (bundle["cases"].get(cid) for bundle in normalized.values())
                  if entry is not None), ""),
            next((entry["identity"]["playerId"] for entry in
                  (bundle["cases"].get(cid) for bundle in normalized.values())
                  if entry is not None), ""),
            cid)):
        present = [(cid, bundle["cases"][case_id])
                   for cid, bundle in normalized.items()
                   if case_id in bundle["cases"]]
        anchor_cid, anchor = present[0]
        anchor_identity = anchor["identity"]
        for cid, entry in present[1:]:
            for field_name in _identity_comparison_fields():
                if entry["identity"][field_name] != anchor_identity[field_name]:
                    raise ValueError(
                        f"case identity mismatch for {case_id} field {field_name}: "
                        f"{anchor_cid}={anchor_identity[field_name]!r} vs "
                        f"{cid}={entry['identity'][field_name]!r}")
            # Outcome grading must agree across components.
            for outcome_field in ("playedVerified", "officialZeroOverride", "actual",
                                  "outcomeAuthoritative", "resultState",
                                  "gradeAvailability"):
                if entry["outcome"].get(outcome_field) != anchor["outcome"].get(outcome_field):
                    raise ValueError(
                        f"outcome mismatch for {case_id} field {outcome_field}")
        # Resolve outcome missing actual: if one present lacks actual while
        # another defines it, require both played flags agree and use present.
        outcome = dict(anchor["outcome"])
        for _, entry in present[1:]:
            if outcome["actual"] is None and entry["outcome"]["actual"] is not None:
                outcome["actual"] = entry["outcome"]["actual"]
            if outcome["outcomeLine"] is None and entry["outcome"]["outcomeLine"] is not None:
                outcome["outcomeLine"] = entry["outcome"]["outcomeLine"]
        case_components = {}
        for cid in component_ids:
            if case_id in normalized[cid]["cases"]:
                component = normalized[cid]["cases"][case_id]["component"]
                case_components[cid] = component
                if component["available"]:
                    availability_counts[cid] += 1
                status_counts[(cid, component["status"])] += 1
                if component.get("explicitFallback"):
                    explicit_fallback_counts[cid] += 1
            else:
                case_components[cid] = {
                    "available": False, "status": "missing",
                    "contractStatus": "missing",
                    "reason": "component_case_missing",
                    "explicitFallback": False,
                    "outputKind": None, "scoreDraws": None, "boxFields": None,
                    "minutesDraws": None, "drawCount": 0,
                    "outputScoringVersion": None, "rescored": False,
                    "seed": None, "trainingCutoff": None,
                    "predictionTrainingCutoff": None,
                    "missingFromBundle": True,
                    "predictionOutcome": None,
                    "independence": {
                        "status": "missing", "delegatedToReleased": False,
                        "independentEvidence": False, "fallbackSource": None,
                        "fallbackVersion": None, "fallbackReason": None},
                    "delegatedToReleased": False,
                    "independentEvidence": False,
                }
                status_counts[(cid, "missing")] += 1
        # Infer strata from anchor record/case, or outcome starter.
        record = anchor["record"]
        case_obj = record.get("case") if isinstance(record.get("case"), dict) else {}
        def stratum(name):
            return (record.get(name) or case_obj.get(name))
        strata = {
            "roleBucket": _role_bucket_for(
                {"roleBucket": stratum("roleBucket"), "role": stratum("role"),
                 "starter": (outcome.get("sourceStatus") == "played"
                             and (record.get("starter") if record.get("starter") is not None
                                  else case_obj.get("starter")))},
                outcome),
            "historyBucket": _history_bucket_for(
                {"historyBucket": stratum("historyBucket"),
                 "historyGames": stratum("historyGames")}),
            "leadBucket": _lead_bucket_for(
                anchor_identity["origin"], anchor_identity["targetDate"],
                {"leadBucket": stratum("leadBucket"),
                 "originLeadHours": stratum("originLeadHours"),
                 "originLeadOffsetDays": stratum("originLeadOffsetDays")}),
        }
        official_override = bool(outcome["officialZeroOverride"])
        played = bool(outcome["playedVerified"] or official_override)
        eligible = bool(played and (official_override or outcome["actual"] is not None))
        provisional_eligible = bool(
            played and not eligible and outcome.get("provisionalActual") is not None)
        ineligible_reason = None
        if not played:
            ineligible_reason = "outcome_not_played"
        elif outcome["actual"] is None and not official_override:
            if provisional_eligible:
                ineligible_reason = "provisional_unverified_discipline"
            elif outcome.get("resultState") in {"unknown_incomplete",
                                                "corrupt_contradictory"}:
                ineligible_reason = "outcome_evidence_" + str(outcome.get("resultState"))
            else:
                ineligible_reason = "outcome_actual_missing"
        cases.append({
            "caseId": case_id,
            "outcomeId": anchor_identity["outcomeId"],
            "gameId": anchor_identity["gameId"],
            "playerId": anchor_identity["playerId"],
            "targetDate": anchor_identity["targetDate"],
            "origin": anchor_identity["origin"],
            "featureVersion": anchor_identity["featureVersion"],
            "originVersion": anchor_identity["originVersion"],
            "leagueId": anchor_identity["leagueId"],
            "scoringVersion": anchor_identity["scoringVersion"],
            "scoringWeights": dict(target_weights),
            "caseWeight": float(anchor_identity["caseWeight"]),
            "split": anchor["split"],
            "fold": (anchor["fold"]["fold"] if anchor["fold"] is not None else None),
            "trainingCutoff": anchor["cutoff"],
            "calibrationCutoff": anchor.get("calibrationCutoff"),
            "fitManifest": copy.deepcopy(anchor.get("fitManifest")),
            "actual": outcome["actual"],
            "provisionalActual": outcome.get("provisionalActual"),
            "playedVerified": bool(outcome["playedVerified"]),
            "officialZeroOverride": official_override,
            "playedEligible": eligible,
            "provisionalEligible": provisional_eligible,
            "ineligibleReason": ineligible_reason,
            "resultState": outcome.get("resultState"),
            "gradeAvailability": outcome.get("gradeAvailability"),
            "scoringEvidenceStatus": outcome.get("scoringEvidenceStatus"),
            "scoringEvidenceReason": outcome.get("scoringEvidenceReason"),
            "outcomeAuthoritative": bool(outcome.get("outcomeAuthoritative")),
            "evidence": outcome.get("evidence"),
            "outcomeLine": outcome["outcomeLine"],
            "strata": strata,
            "weekBlock": mr._week_block(anchor_identity["targetDate"]),
            "components": case_components,
        })
    eligible_cases = [case for case in cases if case["playedEligible"]]
    provisional_cases = [case for case in cases if case.get("provisionalEligible")]
    distinct_outcomes = sorted({case["outcomeId"] for case in eligible_cases})
    distinct_weeks = sorted({case["weekBlock"] for case in eligible_cases})
    cohort = {
        "cohortVersion": ENSEMBLE_INPUT_CONTRACT_VERSION,
        "ensembleKind": ensemble_kind,
        "leagueId": str(target_league),
        "scoringVersion": target_version,
        "scoringWeights": target_weights,
        "baselineComponentId": baseline_component_id,
        "components": {
            cid: {
                "componentId": cid,
                "componentVersion": item["componentVersion"],
                "componentRole": item["componentRole"],
                "trainingCutoff": item["trainingCutoff"],
                "fold": item["fold"],
                "sourceVersions": item["sourceVersions"],
                "provenance": item["provenance"],
                "caseCount": len(item["cases"]),
            }
            for cid, item in normalized.items()
        },
        "componentIds": component_ids,
        "cases": cases,
        "eligibleCases": eligible_cases,
        "counts": {
            "matchedCases": len(cases),
            "eligiblePlayedCases": len(eligible_cases),
            "ineligibleCases": len(cases) - len(eligible_cases),
            "provisionalUnverifiedCases": len(provisional_cases),
            "distinctEligibleOutcomes": len(distinct_outcomes),
            "distinctEligibleWeeks": len(distinct_weeks),
            "officialZeroOverrideCases": sum(
                1 for case in eligible_cases if case["officialZeroOverride"]),
            "componentAvailableCases": dict(availability_counts),
            "componentStatusCounts": {
                f"{cid}:{status}": count
                for (cid, status), count in sorted(status_counts.items())},
            "explicitFallbackCases": dict(explicit_fallback_counts),
        },
        "provisionalSummary": {
            "recordType": "provisional_historical_summary",
            "authoritative": False,
            "diagnosticOnly": True,
            "provisionalOnly": True,
            "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
            "caseCount": len(provisional_cases),
            "outcomeIds": sorted({case["outcomeId"] for case in provisional_cases}),
            "cases": [
                {
                    "caseId": case["caseId"],
                    "outcomeId": case["outcomeId"],
                    "provisionalActual": case.get("provisionalActual"),
                    "actual": case.get("actual"),
                    "resultState": case.get("resultState"),
                    "gradeAvailability": case.get("gradeAvailability"),
                    "scoringEvidenceStatus": case.get("scoringEvidenceStatus"),
                }
                for case in provisional_cases
            ],
        },
    }
    return cohort


def load_component_bundle(path, **kwargs):
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    return normalize_component_bundle(bundle, **kwargs)


def summarize_cohort(cohort):
    """Compact JSON-safe cohort summary without predictive draw arrays."""
    cases = cohort["cases"]
    eligible = cohort["eligibleCases"]
    return {
        "cohortVersion": cohort["cohortVersion"],
        "ensembleKind": cohort["ensembleKind"],
        "leagueId": cohort["leagueId"],
        "scoringVersion": cohort["scoringVersion"],
        "baselineComponentId": cohort["baselineComponentId"],
        "componentIds": list(cohort["componentIds"]),
        "components": copy.deepcopy(cohort["components"]),
        "counts": copy.deepcopy(cohort["counts"]),
        "targetDateRange": ([min((c["targetDate"] for c in eligible), default=None),
                             max((c["targetDate"] for c in eligible), default=None)]),
        "splits": dict(Counter(case["split"] for case in eligible)),
        "folds": dict(Counter(str(case["fold"]) for case in eligible)),
        "weeks": sorted({case["weekBlock"] for case in eligible}),
    }


# ---------------------------------------------------------------------------
# Exact mixture distributions, full metrics and paired block evaluation
def weighted_quantile(values, probabilities, quantile):
    """Weighted empirical quantile using midpoint cumulative-mass interpolation.

    The mixture distribution is represented by atoms ``values`` with positive
    mass ``probabilities``.  Plotting positions are cumulative mass minus half
    the atom mass; equal-weight atoms of a symmetric two-point distribution
    therefore have a conventional median at their midpoint.  This is computed
    from the full predictive distribution, never from component medians.
    """
    arr = np.asarray(values, dtype=float).ravel()
    probs = np.asarray(probabilities, dtype=float).ravel()
    if arr.size == 0 or probs.shape != arr.shape:
        raise ValueError("weighted quantile requires matching nonempty arrays")
    if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(probs)):
        raise ValueError("weighted quantile values/probabilities must be finite")
    if np.any(probs < 0) or probs.sum() <= 0:
        raise ValueError("weighted quantile probabilities must be nonnegative")
    q = float(quantile)
    if not (0.0 <= q <= 1.0):
        raise ValueError("quantile must be in [0, 1]")
    probs = probs / probs.sum()
    order = np.argsort(arr, kind="mergesort")
    sorted_values = arr[order]
    sorted_probs = probs[order]
    cumulative = np.cumsum(sorted_probs)
    midpoints = cumulative - 0.5 * sorted_probs
    if q <= midpoints[0]:
        return float(sorted_values[0])
    if q >= midpoints[-1]:
        return float(sorted_values[-1])
    return float(np.interp(q, midpoints, sorted_values))


def _combine_weighted_draws(component_draws, component_weights):
    values = []
    probs = []
    for draws, weight in zip(component_draws, component_weights):
        arr = np.asarray(draws, dtype=float)
        if weight <= 0:
            continue
        values.append(arr)
        probs.append(np.full(len(arr), float(weight) / float(len(arr)), dtype=float))
    if not values:
        return np.array([], dtype=float), np.array([], dtype=float)
    return np.concatenate(values), np.concatenate(probs)


def mixture_case_metrics(case, effective_weights, *, thresholds=DEVELOPMENT_THRESHOLDS,
                         include_component_probabilities=True):
    """Full-distribution metrics for an exact weighted empirical mixture.

    CRPS uses the exact ``w^T A - 0.5 w^T B w`` decomposition over the fixed
    empirical component draws.  Threshold probabilities, pinball expectation
    and component probabilities are weighted averages of full component
    distributions; interval bounds/widths/median are computed from the combined
    weighted predictive distribution.
    """
    if case.get("officialZeroOverride"):
        zeros = np.zeros(1, dtype=float)
        metrics = mr.case_score_metrics(zeros, 0.0, thresholds)
        return {
            "metrics": metrics, "componentMetrics": {}, "effectiveWeights": {},
            "coverage": {"status": "usable", "reason": "official_status_override",
                         "overrideApplied": True},
            "fallbackUsed": False, "scored": True,
        }
    component_ids = sorted(effective_weights)
    if not component_ids:
        return {"metrics": None, "componentMetrics": {}, "effectiveWeights": {},
                "coverage": {"status": "excluded", "reason": "no_component_available"},
                "fallbackUsed": True, "scored": False}
    draws_list = []
    weights_list = []
    valid_ids = []
    for cid in component_ids:
        weight = float(effective_weights[cid])
        component = case["components"].get(cid) or {}
        if weight <= 0:
            continue
        draws = component.get("scoreDraws")
        if not component.get("available") or draws is None or not len(draws):
            continue
        draws_list.append(np.asarray(draws, dtype=float))
        weights_list.append(weight)
        valid_ids.append(cid)
    if not draws_list:
        return {"metrics": None, "componentMetrics": {}, "effectiveWeights": {},
                "coverage": {"status": "excluded", "reason": "no_component_distribution"},
                "fallbackUsed": True, "scored": False}
    total = float(sum(weights_list))
    mixture_weights = np.asarray([w / total for w in weights_list], dtype=float)
    A, B = case_ab_terms(draws_list, float(case["actual"]))
    mixture_crps = float(mixture_weights @ A - 0.5 * mixture_weights @ B @ mixture_weights)
    # Component full metrics for additive expectations.
    component_metrics = [mr.case_score_metrics(draws, float(case["actual"]), thresholds)
                         for draws in draws_list]
    combined_values, combined_probs = _combine_weighted_draws(draws_list, mixture_weights)
    q10 = weighted_quantile(combined_values, combined_probs, .10)
    q25 = weighted_quantile(combined_values, combined_probs, .25)
    q50 = weighted_quantile(combined_values, combined_probs, .50)
    q75 = weighted_quantile(combined_values, combined_probs, .75)
    q90 = weighted_quantile(combined_values, combined_probs, .90)
    actual = float(case["actual"])
    probabilities = {}
    for threshold in thresholds:
        probabilities[threshold] = float(sum(
            w * float(metric["strictBeatProbabilities"][threshold])
            for w, metric in zip(mixture_weights, component_metrics)))
    brier_terms = []
    for threshold, probability in probabilities.items():
        beaten = 1.0 if actual > float(threshold) else 0.0
        brier_terms.append((probability - beaten) ** 2)
    metrics = {
        "crps": mixture_crps,
        "medianMae": float(abs(q50 - actual)),
        "p10Error": float(q10 - actual),
        "p90Error": float(q90 - actual),
        "coverage50": float(1.0 if q25 <= actual <= q75 else 0.0),
        "width50": float(q75 - q25),
        "coverage80": float(1.0 if q10 <= actual <= q90 else 0.0),
        "width80": float(q90 - q10),
        "strictBeatBrier": float(np.mean(brier_terms)) if brier_terms else None,
        "strictBeatProbabilities": probabilities,
        "pinballLower10": float(sum(w * metric["pinballLower10"]
                                    for w, metric in zip(mixture_weights, component_metrics))),
        "pinballUpper90": float(sum(w * metric["pinballUpper90"]
                                    for w, metric in zip(mixture_weights, component_metrics))),
        "pinballMedian": float(sum(w * metric["pinballMedian"]
                                   for w, metric in zip(mixture_weights, component_metrics))),
        "median": q50,
    }
    probability_metrics = {}
    if include_component_probabilities and isinstance(case.get("outcomeLine"), dict):
        outcome_line = case["outcomeLine"]
        for field in mr.COMPONENT_PROBABILITY_FIELDS:
            actual_field = outcome_line.get(field)
            if actual_field is None:
                continue
            all_box = all((case["components"].get(cid) or {}).get("boxFields") is not None
                          and field in case["components"][cid]["boxFields"]
                          for cid in valid_ids)
            if not all_box:
                continue
            p1 = 0.0
            p2 = 0.0
            for cid, weight in zip(valid_ids, mixture_weights):
                values = np.asarray(case["components"][cid]["boxFields"][field], dtype=float)
                p1 += float(weight) * float((values >= 1).mean())
                p2 += float(weight) * float((values >= 2).mean())
            actual_value = float(actual_field)
            probability_metrics[field] = {
                "p1Plus": float(p1), "p2Plus": float(p2),
                "brierP1Plus": float((p1 - (1.0 if actual_value >= 1 else 0.0)) ** 2),
                "brierP2Plus": float((p2 - (1.0 if actual_value >= 2 else 0.0)) ** 2),
            }
    return {
        "metrics": metrics, "componentMetrics": probability_metrics,
        "effectiveWeights": {cid: float(w) for cid, w in zip(valid_ids, mixture_weights)},
        "rawEffectiveWeights": {cid: float(effective_weights[cid])
                                for cid in component_ids},
        "coverage": {}, "fallbackUsed": False, "scored": True,
    }


def _component_case_metrics(case, component_id, thresholds):
    if case.get("officialZeroOverride"):
        return mr.case_score_metrics(np.zeros(1, dtype=float), 0.0, thresholds)
    component = case["components"].get(component_id) or {}
    if not component.get("available") or component.get("scoreDraws") is None:
        return None
    return mr.case_score_metrics(component["scoreDraws"], float(case["actual"]),
                                 thresholds)


def case_decision(case, configured_weights, *, fallback_policy,
                  baseline_component_id):
    """Resolve per-case effective weights and explicit fallback accounting."""
    if case.get("officialZeroOverride"):
        configured = {cid: float(w) for cid, w in configured_weights.items()
                      if float(w) > 0}
        total = sum(configured.values())
        effective = ({cid: w / total for cid, w in sorted(configured.items())}
                     if total > 0 else {})
        independence = {
            cid: {"status": mpc.STATUS_OFFICIAL_ZERO,
                  "delegatedToReleased": False,
                  "independentEvidence": False,
                  "fallbackSource": None, "fallbackVersion": None,
                  "fallbackReason": None}
            for cid in configured
        }
        return {
            "effectiveWeights": effective,
            "configuredWeights": configured,
            "frozen": True,
            "frozenRenormalization": False,
            "effectiveWeightsSum": float(sum(effective.values()))
            if effective else 0.0,
            "componentIndependence": independence,
            "independentComponents": [],
            "delegatedComponents": [],
            "independentEffectiveWeight": 0.0,
            "delegatedEffectiveWeight": 0.0,
            "fallbackComponentCount": 0,
            "policy": fallback_policy,
            "missingComponents": [], "renormalized": False,
            "fallbackUsed": False, "reason": "official_status_override",
            "baselineFallback": False, "fallbackComponents": [],
            "overrideApplied": True, "available": True,
            "status": "usable",
            "contractStatus": mpc.STATUS_OFFICIAL_ZERO,
        }
    availability = {cid: bool((case["components"].get(cid) or {}).get("available"))
                    for cid in configured_weights}
    statuses = {}
    independence = {}
    for cid in configured_weights:
        component = case["components"].get(cid) or {}
        status = str(component.get("status") or "missing")
        if component.get("explicitFallback") and status == "usable":
            status = "fallback"
        statuses[cid] = status
        if isinstance(component.get("independence"), dict):
            independence[cid] = copy.deepcopy(component["independence"])
        else:
            independence[cid] = {
                "status": component.get("contractStatus") or status,
                "delegatedToReleased": bool(
                    component.get("delegatedToReleased")),
                "independentEvidence": bool(
                    component.get("available") and status == mpc.STATUS_USABLE
                    and not component.get("delegatedToReleased")),
                "fallbackSource": None,
                "fallbackVersion": None,
                "fallbackReason": component.get("reason"),
            }
    decision = _effective_component_weights(
        configured_weights, availability, statuses, policy=fallback_policy,
        baseline_component_id=baseline_component_id,
        independence=independence)
    decision["overrideApplied"] = False
    decision["available"] = bool(decision["effectiveWeights"])
    decision["status"] = ("usable" if decision["available"] and not decision["fallbackUsed"]
                          else ("fallback" if decision["available"] else "excluded"))
    decision["contractStatus"] = (
        mpc.STATUS_FALLBACK if decision["status"] == "fallback"
        else (mpc.STATUS_EXCLUDED if decision["status"] == "excluded"
              else mpc.STATUS_USABLE))
    return decision


def _cohort_filter(cases, cohort_kind, configured_weights):
    selected = []
    for case in cases:
        if not case.get("playedEligible"):
            continue
        if cohort_kind == "all_eligible":
            selected.append(case)
            continue
        if cohort_kind != "common_matched":
            raise ValueError(f"unknown cohort kind: {cohort_kind}")
        if case.get("officialZeroOverride"):
            selected.append(case)
            continue
        positive = [cid for cid, weight in configured_weights.items() if float(weight) > 0]
        all_usable = True
        for cid in positive:
            component = case["components"].get(cid) or {}
            if (not component.get("available") or component.get("status") != "usable"
                    or component.get("explicitFallback")):
                all_usable = False
                break
        if all_usable:
            selected.append(case)
    return selected


def _records_summary(records):
    return mr.summarize_case_records(records) if records else {
        "cases": 0, "weightSum": 0.0, "metrics": None,
        "strictBeatBrierByThreshold": {}, "componentMetrics": {},
        "minutesMetrics": None, "distinctOutcomes": 0,
    }


def _record_from_case(case, metrics, *, component_metrics=None):
    return {
        "caseId": case["caseId"], "outcomeId": case["outcomeId"],
        "targetDate": case["targetDate"], "weekBlock": case["weekBlock"],
        "actual": case["actual"], "caseWeight": float(case["caseWeight"]),
        "metrics": metrics,
        "componentMetrics": component_metrics or {},
    }


def _weighted_average(records, key):
    total_w = 0.0
    total = 0.0
    for record in records:
        value = record["metrics"].get(key)
        if value is None:
            continue
        weight = float(record.get("caseWeight", 1.0))
        total_w += weight
        total += weight * float(value)
    return float(total / total_w) if total_w > 0 else None


def _metric_diff(left_records, right_records, key):
    """Paired weighted mean left-right for records aligned by caseId."""
    left = {record["caseId"]: record for record in left_records}
    right = {record["caseId"]: record for record in right_records}
    common = sorted(set(left) & set(right))
    total_w = 0.0
    total = 0.0
    for case_id in common:
        a = left[case_id]["metrics"].get(key)
        b = right[case_id]["metrics"].get(key)
        if a is None or b is None:
            continue
        weight = min(float(left[case_id].get("caseWeight", 1.0)),
                     float(right[case_id].get("caseWeight", 1.0)))
        total_w += weight
        total += weight * (float(a) - float(b))
    return float(total / total_w) if total_w > 0 else None, common


def _coverage_error(value, nominal):
    return None if value is None else float(abs(float(value) - float(nominal)))


def _lock_in_summary(records, thresholds):
    summary = _records_summary(records)
    metrics = summary.get("metrics") or {}
    probabilities = {}
    observed = {}
    brier = summary.get("strictBeatBrierByThreshold") or {}
    threshold_prob_sum = {threshold: 0.0 for threshold in thresholds}
    total_w = 0.0
    observed_sum = {threshold: 0.0 for threshold in thresholds}
    calibration_error = {}
    for record in records:
        weight = float(record.get("caseWeight", 1.0))
        total_w += weight
        actual = float(record["actual"])
        probs = record["metrics"].get("strictBeatProbabilities") or {}
        for threshold in thresholds:
            threshold_prob_sum[threshold] += weight * float(probs.get(threshold, 0.0))
            observed_sum[threshold] += weight * (1.0 if actual > float(threshold) else 0.0)
    for threshold in thresholds:
        probabilities[str(threshold)] = (threshold_prob_sum[threshold] / total_w
                                         if total_w > 0 else None)
        observed[str(threshold)] = (observed_sum[threshold] / total_w
                                    if total_w > 0 else None)
        calibration_error[str(threshold)] = (
            abs(probabilities[str(threshold)] - observed[str(threshold)])
            if total_w > 0 else None)
    valid_errors = [value for value in calibration_error.values() if value is not None]
    return {
        "rule": "FPTS > threshold (strict; ties do not beat)",
        "thresholds": list(thresholds),
        "probabilities": probabilities,
        "observedBeatRates": observed,
        "strictBeatBrierByThreshold": dict(brier),
        "meanStrictBeatBrier": metrics.get("strictBeatBrier"),
        "calibrationErrorByThreshold": calibration_error,
        "meanCalibrationError": (float(np.mean(valid_errors))
                                 if valid_errors else None),
    }


def _subgroup_report(paired_cases, ensemble_records, baseline_records,
                     diagnostics_records, *, thresholds, min_outcomes=50,
                     min_weeks=4):
    ensemble_by_id = {record["caseId"]: record for record in ensemble_records}
    baseline_by_id = {record["caseId"]: record for record in baseline_records}
    diagnostics_by_id = {record["caseId"]: record for record in diagnostics_records}
    fields = ("roleBucket", "historyBucket", "leadBucket")
    output = {"fields": list(fields), "minDistinctOutcomesForClaims": min_outcomes,
              "minWeeksForClaims": min_weeks, "groups": {},
              "worstSubgroup": None, "worstClaimEligibleSubgroup": None}
    all_group_diffs = []
    claim_diffs = []
    for field in fields:
        groups = defaultdict(list)
        for case in paired_cases:
            groups[str(case["strata"].get(field) or "unknown")].append(case)
        field_out = {}
        for group, group_cases in sorted(groups.items()):
            ids = {case["caseId"] for case in group_cases}
            ens = [ensemble_by_id[cid] for cid in ids if cid in ensemble_by_id]
            base = [baseline_by_id[cid] for cid in ids if cid in baseline_by_id]
            diag = [diagnostics_by_id[cid] for cid in ids if cid in diagnostics_by_id]
            ens_summary = _records_summary(ens)
            base_summary = _records_summary(base)
            diag_summary = _records_summary(diag)
            distinct_outcomes = len({case["outcomeId"] for case in group_cases})
            weeks = len({case["weekBlock"] for case in group_cases})
            eligible_claim = (distinct_outcomes >= min_outcomes
                              and weeks >= min_weeks)
            ens_crps = (ens_summary.get("metrics") or {}).get("crps")
            base_crps = (base_summary.get("metrics") or {}).get("crps")
            crps_diff = (float(ens_crps) - float(base_crps)
                         if ens_crps is not None and base_crps is not None else None)
            crps_rel = ((float(base_crps) - float(ens_crps)) / float(base_crps)
                        if crps_diff is not None and base_crps else None)
            entry = {
                "field": field, "group": group,
                "cases": len(group_cases), "distinctOutcomes": distinct_outcomes,
                "weeks": weeks,
                "claimEligible": bool(eligible_claim),
                "reportingStatus": ("eligible_claim" if eligible_claim
                                    else "descriptive_only_insufficient_cohort"),
                "ensemble": ens_summary, "baseline": base_summary,
                "diagnostics": diag_summary,
                "crpsDifference": crps_diff,
                "crpsImprovementRelative": crps_rel,
                "widths": {
                    "ensemble50": (ens_summary.get("metrics") or {}).get("width50"),
                    "baseline50": (base_summary.get("metrics") or {}).get("width50"),
                    "ensemble80": (ens_summary.get("metrics") or {}).get("width80"),
                    "baseline80": (base_summary.get("metrics") or {}).get("width80"),
                },
            }
            field_out[group] = entry
            if crps_diff is not None:
                all_group_diffs.append(entry)
                if eligible_claim:
                    claim_diffs.append(entry)
        output["groups"][field] = field_out
    if all_group_diffs:
        worst = max(all_group_diffs, key=lambda item: (
            item["crpsDifference"], item["field"], item["group"]))
        output["worstSubgroup"] = {
            "field": worst["field"], "group": worst["group"],
            "crpsDifference": worst["crpsDifference"],
            "cases": worst["cases"], "distinctOutcomes": worst["distinctOutcomes"],
            "weeks": worst["weeks"], "claimEligible": worst["claimEligible"],
            "reportingStatus": worst["reportingStatus"],
        }
    if claim_diffs:
        worst_claim = max(claim_diffs, key=lambda item: (
            item["crpsDifference"], item["field"], item["group"]))
        output["worstClaimEligibleSubgroup"] = {
            "field": worst_claim["field"], "group": worst_claim["group"],
            "crpsDifference": worst_claim["crpsDifference"],
            "cases": worst_claim["cases"],
            "distinctOutcomes": worst_claim["distinctOutcomes"],
            "weeks": worst_claim["weeks"], "claimEligible": True,
            "reportingStatus": worst_claim["reportingStatus"],
        }
    return output


def evaluate_block(
    cases, weights, *, component_ids=None, baseline_component_id=DEFAULT_BASELINE_COMPONENT,
    thresholds=DEVELOPMENT_THRESHOLDS, fallback_policy="renormalize",
    cohort_kind="common_matched", bootstrap_replicates=BOOTSTRAP_REPLICATES,
    bootstrap_seed=BOOTSTRAP_SEED, min_distinct_outcomes=0, min_weeks=0,
    subgroup_min_outcomes=50, subgroup_min_weeks=4, best_single_fit_component=None,
    block_name="evaluation", gate_tolerances=None, evidence_kind="unspecified",
    validation_mode="production", source_verifier=None,
):
    """Evaluate one matched/eligible cohort with full metrics and paired gates."""
    if fallback_policy not in FALLBACK_POLICIES:
        raise ValueError(f"unknown fallback policy: {fallback_policy}")
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    weights = _as_weights_dict(weights)
    component_ids = list(component_ids or sorted(weights))
    if set(weights) != set(component_ids):
        raise ValueError("weights keys must match component_ids")
    if baseline_component_id not in component_ids:
        raise ValueError(
            f"baseline component {baseline_component_id!r} must be configured")
    block_disposition = mek.inspect_evidence(
        {"cases": cases}, requested_evidence_kind=evidence_kind,
        context=f"evaluate_block {block_name}", root_label="blockInput",
        validation_mode=validation_mode, source_verifier=source_verifier)
    real_eval = _is_real_evidence_kind(evidence_kind)
    if real_eval:
        criteria = validate_real_gate_parameters(
            evidence_kind=evidence_kind,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed,
            grids={"evaluation": thresholds},
            thresholds=thresholds,
            subgroup_min_outcomes=subgroup_min_outcomes,
            subgroup_min_weeks=subgroup_min_weeks,
            gate_tolerances=gate_tolerances,
            context=f"evaluate_block {block_name}")
        required_minima = {
            "development": (500, 8),
            "confirmation": (200, 4),
            "untouchedHoldout": (200, 4),
            "untouched_holdout": (200, 4),
        }.get(block_name)
        if required_minima is not None:
            if (int(min_distinct_outcomes), int(min_weeks)) != required_minima:
                raise ValueError(
                    f"evaluate_block {block_name}: real release gate requires "
                    f"frozen minima distinctOutcomes={required_minima[0]}, "
                    f"weeks={required_minima[1]} (got {min_distinct_outcomes}, "
                    f"{min_weeks})")
        if not structural_mode:
            conflict_reason = mek.real_mode_conflict_reason(block_disposition)
            if conflict_reason is not None:
                from . import ml_ensemble_evidence as _mee
                raise _mee.EnsembleEvidenceError(
                    "synthetic_real_evidence_conflict",
                    f"evaluate_block {block_name}: {conflict_reason}",
                    markers=block_disposition["markers"][:8])
        else:
            evidence_kind = str(block_disposition["evidenceKind"])
            real_eval = False
        tolerances = copy.deepcopy(criteria["secondaryTolerances"])
    else:
        criteria = copy.deepcopy(PREDECLARED_GATE)
        criteria.setdefault("thresholdGrid", list(DEVELOPMENT_THRESHOLDS))
        tolerances = copy.deepcopy(criteria["secondaryTolerances"])
        if gate_tolerances:
            tolerances = {**tolerances, **dict(gate_tolerances)}
    equal_map = {cid: 1.0 / len(component_ids) for cid in component_ids}
    selected = _cohort_filter(cases, cohort_kind, weights)
    fallback_counts = Counter()
    excluded_fallback_reasons = Counter()
    missing_counts = Counter()
    coverage_status_counts = Counter()
    component_effective_weight_cases = Counter()
    component_contract_status_counts = Counter()
    component_independence_counts = {cid: Counter() for cid in component_ids}
    component_delegation_counts = Counter()
    unavailable_cases = 0
    scored_cases = []
    scored_records = []
    baseline_records = []
    paired_cases = []
    paired_records = []
    equal_records = []
    diagnostics_records = []
    component_records = {cid: [] for cid in component_ids}
    excluded_cases = []
    decisions = {}
    scored_ids = set()
    for case in selected:
        decision = case_decision(case, weights, fallback_policy=fallback_policy,
                                 baseline_component_id=baseline_component_id)
        decisions[case["caseId"]] = decision
        for cid in component_ids:
            component = case["components"].get(cid) or {}
            comp_status = str(component.get("contractStatus")
                              or component.get("status") or "missing")
            component_contract_status_counts[f"{cid}:{comp_status}"] += 1
            independence = component.get("independence") or {}
            fallback_meta = component.get("fallbackMetadata") or {}
            delegated = bool(
                component.get("delegatedToReleased")
                or independence.get("delegatedToReleased")
                or (isinstance(fallback_meta, dict)
                    and fallback_meta.get("delegatedToReleased") is True))
            if delegated:
                component_delegation_counts[cid] += 1
            if component.get("available"):
                if delegated:
                    component_independence_counts[cid][
                        "delegatedReleasedFallback"] += 1
                elif comp_status == mpc.STATUS_FALLBACK or \
                        component.get("explicitFallback"):
                    component_independence_counts[cid][
                        "fallbackNotDelegated"] += 1
                else:
                    component_independence_counts[cid][
                        "independentEvidence"] += 1
            else:
                component_independence_counts[cid][
                    f"unavailable:{comp_status}"] += 1
        if decision.get("overrideApplied"):
            coverage_status_counts["official_status_override"] += 1
        else:
            coverage_status_counts[decision.get("status", "unknown")] += 1
            for cid in decision.get("missingComponents") or []:
                missing_counts[cid] += 1
            if decision.get("fallbackUsed"):
                reason = decision.get("reason") or "fallback"
                if decision.get("status") == "fallback":
                    fallback_counts[reason] += 1
                    if decision.get("baselineFallback"):
                        fallback_counts["baseline_fallback"] += 1
                    if decision.get("renormalized"):
                        fallback_counts["renormalized"] += 1
                else:
                    excluded_fallback_reasons[reason] += 1
        evaluation = mixture_case_metrics(
            case, decision.get("effectiveWeights", {}), thresholds=thresholds)
        if not evaluation["scored"]:
            unavailable_cases += 1
            excluded_cases.append(case["caseId"])
            continue
        for cid, weight in evaluation["effectiveWeights"].items():
            if weight > 0:
                component_effective_weight_cases[cid] += 1
        scored_cases.append(case)
        scored_ids.add(case["caseId"])
        ens_record = _record_from_case(
            case, evaluation["metrics"],
            component_metrics=evaluation.get("componentMetrics"))
        scored_records.append(ens_record)
        # Baseline record is available for override (deterministic zero) or
        # when the released baseline component is available.
        baseline_metrics = _component_case_metrics(case, baseline_component_id,
                                                   thresholds)
        baseline_available = baseline_metrics is not None
        if baseline_metrics is not None:
            baseline_record = _record_from_case(case, baseline_metrics)
            baseline_records.append(baseline_record)
            paired_cases.append(case)
            paired_records.append(ens_record)
            equal_eval = mixture_case_metrics(
                case, case_decision(case, equal_map, fallback_policy=fallback_policy,
                                    baseline_component_id=baseline_component_id
                                    ).get("effectiveWeights", {}),
                thresholds=thresholds)
            equal_records.append(_record_from_case(
                case, equal_eval["metrics"],
                component_metrics=equal_eval.get("componentMetrics")))
        else:
            baseline_record = None
        for cid in component_ids:
            comp_metrics = _component_case_metrics(case, cid, thresholds)
            if comp_metrics is not None:
                component_records[cid].append(_record_from_case(case, comp_metrics))
    # Per-strata candidate/fallback/excluded counts for the ensemble policy.
    fallback_accounting_by_strata = {}
    for dimension in ("roleBucket", "historyBucket", "leadBucket"):
        groups = defaultdict(list)
        for case in selected:
            value = (case.get("strata") or {}).get(dimension, "unknown")
            groups[str(value)].append(case)
        dimension_out = {}
        for group_value, group_cases in sorted(groups.items()):
            group_status_counts = Counter()
            group_fallback_counts = Counter()
            group_excluded_fallback_reasons = Counter()
            group_missing_counts = Counter()
            group_component_weight_cases = Counter()
            group_component_contract_counts = Counter()
            group_component_delegation_counts = Counter()
            group_scored = 0
            group_excluded = 0
            group_override = 0
            for case in group_cases:
                group_decision = decisions[case["caseId"]]
                for cid in component_ids:
                    component = case["components"].get(cid) or {}
                    comp_status = str(component.get("contractStatus")
                                      or component.get("status") or "missing")
                    group_component_contract_counts[f"{cid}:{comp_status}"] += 1
                    independence = component.get("independence") or {}
                    fallback_meta = component.get("fallbackMetadata") or {}
                    delegated = bool(
                        component.get("delegatedToReleased")
                        or independence.get("delegatedToReleased")
                        or (isinstance(fallback_meta, dict)
                            and fallback_meta.get("delegatedToReleased") is True))
                    if delegated:
                        group_component_delegation_counts[cid] += 1
                if case["caseId"] in scored_ids:
                    group_scored += 1
                    for cid, weight in group_decision.get(
                            "effectiveWeights", {}).items():
                        if weight > 0:
                            group_component_weight_cases[cid] += 1
                else:
                    group_excluded += 1
                if group_decision.get("overrideApplied"):
                    group_override += 1
                    group_status_counts["official_status_override"] += 1
                    continue
                group_status_counts[group_decision.get("status", "unknown")] += 1
                for cid in group_decision.get("missingComponents") or []:
                    group_missing_counts[cid] += 1
                if group_decision.get("fallbackUsed"):
                    reason = group_decision.get("reason") or "fallback"
                    if group_decision.get("status") == "fallback":
                        group_fallback_counts[reason] += 1
                        if group_decision.get("baselineFallback"):
                            group_fallback_counts["baseline_fallback"] += 1
                        if group_decision.get("renormalized"):
                            group_fallback_counts["renormalized"] += 1
                    else:
                        group_excluded_fallback_reasons[reason] += 1
            dimension_out[group_value] = {
                "evaluationCases": len(group_cases),
                "scoredCases": group_scored,
                "excludedCases": group_excluded,
                "officialZeroOverrideCases": group_override,
                "fallbackCases": sum(
                    1 for case in group_cases
                    if decisions[case["caseId"]].get("status") == "fallback"),
                "renormalizedCases": group_fallback_counts.get("renormalized", 0),
                "baselineFallbackCases": group_fallback_counts.get(
                    "baseline_fallback", 0),
                "explicitComponentFallbackCases": group_fallback_counts.get(
                    "component_explicit_fallback", 0),
                "coverageStatusCounts": dict(sorted(group_status_counts.items())),
                "fallbackReasons": dict(sorted(group_fallback_counts.items())),
                "excludedFallbackReasons": dict(sorted(
                    group_excluded_fallback_reasons.items())),
                "missingComponentCounts": dict(sorted(group_missing_counts.items())),
                "componentEffectiveWeightCases": dict(sorted(
                    group_component_weight_cases.items())),
                "componentContractStatusCounts": dict(sorted(
                    group_component_contract_counts.items())),
                "componentDelegatedReleasedFallbackCases": dict(sorted(
                    group_component_delegation_counts.items())),
            }
        fallback_accounting_by_strata[dimension] = dimension_out
    # Diagnostic: all-eligible cohort is evaluated with its own fallback calls.
    ensemble_summary = _records_summary(paired_records)
    all_scored_summary = _records_summary(scored_records)
    baseline_summary = _records_summary(baseline_records)
    equal_summary = _records_summary(equal_records)
    component_summaries = {}
    for cid, records in component_records.items():
        summary = _records_summary(records)
        component_summaries[cid] = {
            "cases": summary["cases"],
            "distinctOutcomes": summary["distinctOutcomes"],
            "metrics": summary["metrics"],
            "componentMetrics": summary.get("componentMetrics"),
            "lockInOdds": _lock_in_summary(records, thresholds) if records else None,
        }
    best_single_observed = None
    observed_crps = {
        cid: entry["metrics"]["crps"] for cid, entry in component_summaries.items()
        if entry["metrics"] and entry["metrics"].get("crps") is not None
    }
    if observed_crps:
        best_single_observed = min(observed_crps, key=observed_crps.get)
    ensemble_metrics = ensemble_summary.get("metrics") or {}
    baseline_metrics = baseline_summary.get("metrics") or {}
    # Paired deltas and bootstrap; missing metric values are skipped clearly.
    paired_by_id = {record["caseId"]: record for record in paired_records}
    baseline_by_id = {record["caseId"]: record for record in baseline_records}
    equal_by_id = {record["caseId"]: record for record in equal_records}
    diagnostic_records = [
        record for record in scored_records
        if record["caseId"] not in paired_by_id
    ]
    case_diffs = []
    for case in paired_cases:
        ens = paired_by_id[case["caseId"]]
        base = baseline_by_id[case["caseId"]]
        diffs = {}
        for key in ("crps", "strictBeatBrier", "medianMae", "pinballLower10",
                    "pinballUpper90", "pinballMedian", "coverage50", "width50",
                    "coverage80", "width80"):
            left = ens["metrics"].get(key)
            right = base["metrics"].get(key)
            if left is not None and right is not None:
                diffs[key] = float(left) - float(right)
        case_diffs.append({
            "caseId": case["caseId"], "date": case["targetDate"],
            "weekBlock": case["weekBlock"], "weight": float(case["caseWeight"]),
            "diffs": diffs,
        })
    bootstrap = mr.paired_block_bootstrap(
        case_diffs, replicates=int(bootstrap_replicates), seed=int(bootstrap_seed))
    week_boot = bootstrap.get("weekBlockBootstrap", {"blocks": 0, "metrics": {}})
    boot_crps = week_boot.get("metrics", {}).get("crps", {})
    bootstrap_crps_upper = boot_crps.get("ciUpper95")
    # Paired metric differences.
    paired_crps_diff, _ = _metric_diff(paired_records, baseline_records, "crps")
    if paired_crps_diff is None and case_diffs:
        paired_crps_diff = boot_crps.get("observed")
    crps_improvement_relative = (
        float(-paired_crps_diff) / float(baseline_metrics["crps"])
        if paired_crps_diff is not None and baseline_metrics.get("crps") else None)
    brier_diff = None
    if (ensemble_metrics.get("strictBeatBrier") is not None
            and baseline_metrics.get("strictBeatBrier") is not None):
        brier_diff = float(ensemble_metrics["strictBeatBrier"]) - float(
            baseline_metrics["strictBeatBrier"])
    coverage_errors = {}
    for interval, nominal in (("50", 0.50), ("80", 0.80)):
        ens_cov = ensemble_metrics.get(f"coverage{interval}")
        base_cov = baseline_metrics.get(f"coverage{interval}")
        ens_error = _coverage_error(ens_cov, nominal)
        base_error = _coverage_error(base_cov, nominal)
        coverage_errors[interval] = {
            "nominal": nominal,
            "ensembleCoverage": ens_cov,
            "baselineCoverage": base_cov,
            "ensembleAbsError": ens_error,
            "baselineAbsError": base_error,
            "errorDeterioration": (float(ens_error) - float(base_error)
                                   if ens_error is not None and base_error is not None
                                   else None),
            "widthEnsemble": ensemble_metrics.get(f"width{interval}"),
            "widthBaseline": baseline_metrics.get(f"width{interval}"),
        }
    per_threshold_diff = {}
    ens_thresholds = ensemble_summary.get("strictBeatBrierByThreshold") or {}
    base_thresholds = baseline_summary.get("strictBeatBrierByThreshold") or {}
    for threshold in sorted(set(ens_thresholds) & set(base_thresholds)):
        per_threshold_diff[str(threshold)] = float(ens_thresholds[threshold]) - float(
            base_thresholds[threshold])
    ensemble_pinball = float(np.mean([
        ensemble_metrics.get(key) for key in (
            "pinballLower10", "pinballUpper90", "pinballMedian")
        if ensemble_metrics.get(key) is not None])) if ensemble_metrics else None
    baseline_pinball = float(np.mean([
        baseline_metrics.get(key) for key in (
            "pinballLower10", "pinballUpper90", "pinballMedian")
        if baseline_metrics.get(key) is not None])) if baseline_metrics else None
    pinball_rel_deterioration = (
        float(ensemble_pinball - baseline_pinball) / float(baseline_pinball)
        if ensemble_pinball is not None and baseline_pinball else None)
    median_mae_deterioration = (
        float(ensemble_metrics["medianMae"] - baseline_metrics["medianMae"])
        if ensemble_metrics.get("medianMae") is not None
        and baseline_metrics.get("medianMae") is not None else None)
    ensemble_lock_in = _lock_in_summary(paired_records, thresholds) if paired_records else None
    baseline_lock_in = _lock_in_summary(baseline_records, thresholds) if baseline_records else None
    lock_in_brier_deterioration = None
    lock_in_calibration_deterioration = None
    if ensemble_lock_in and baseline_lock_in:
        e_b = ensemble_lock_in.get("meanStrictBeatBrier")
        b_b = baseline_lock_in.get("meanStrictBeatBrier")
        if e_b is not None and b_b is not None:
            lock_in_brier_deterioration = float(e_b) - float(b_b)
        e_c = ensemble_lock_in.get("meanCalibrationError")
        b_c = baseline_lock_in.get("meanCalibrationError")
        if e_c is not None and b_c is not None:
            lock_in_calibration_deterioration = float(e_c) - float(b_c)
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
            "requiredRelativeImprovement": criteria["minCrpsImprovementRelative"]},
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
                     and float(bootstrap_crps_upper) <
                     float(criteria["bootstrapCrpsCiUpperMaxExclusive"])),
            "observedUpper95": bootstrap_crps_upper,
            "required": "< 0",
            "blocks": week_boot.get("blocks", 0),
            "replicates": int(week_boot.get("replicates", int(bootstrap_replicates)))},
    }
    primary_pass = all(check["pass"] for check in checks.values())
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
            "maxRelativeDeterioration": tolerances["maxPinballRelativeDeterioration"]},
        "perThresholdStrictBrierDeterioration": {
            "pass": (bool(per_threshold_diff) and max(per_threshold_diff.values())
                     <= float(tolerances["maxPerThresholdStrictBrierDeterioration"])),
            "observedMaxDeterioration": (max(per_threshold_diff.values())
                                         if per_threshold_diff else None),
            "maxDeterioration": tolerances["maxPerThresholdStrictBrierDeterioration"],
            "byThreshold": per_threshold_diff},
        "lockInOddsBrierDeterioration": {
            "pass": (lock_in_brier_deterioration is not None
                     and lock_in_brier_deterioration
                     <= float(tolerances.get("maxLockInOddsBrierDeterioration", 0.001))),
            "observedDeterioration": lock_in_brier_deterioration,
            "maxDeterioration": tolerances.get("maxLockInOddsBrierDeterioration", 0.001)},
        "lockInOddsMeanCalibrationErrorDeterioration": {
            "pass": (lock_in_calibration_deterioration is not None
                     and lock_in_calibration_deterioration
                     <= float(tolerances.get(
                         "maxLockInOddsMeanCalibrationErrorDeterioration", 0.01))),
            "observedDeterioration": lock_in_calibration_deterioration,
            "maxDeterioration": tolerances.get(
                "maxLockInOddsMeanCalibrationErrorDeterioration", 0.01)},
    }
    secondary_pass = all(check["pass"] for check in secondary_checks.values())
    launch_pass = primary_pass and secondary_pass
    subgroups = _subgroup_report(
        paired_cases, paired_records, baseline_records, diagnostic_records,
        thresholds=thresholds, min_outcomes=subgroup_min_outcomes,
        min_weeks=subgroup_min_weeks)
    return {
        "evaluationVersion": ENSEMBLE_VERSION,
        "gatePolicyVersion": GATE_POLICY_VERSION,
        "evidenceKind": str(evidence_kind),
        "diagnosticMode": not real_eval,
        "blockName": block_name, "cohortKind": cohort_kind,
        "fallbackPolicy": fallback_policy,
        "scoringVersion": cases[0]["scoringVersion"] if cases else None,
        "componentIds": component_ids, "weights": weights,
        "equalWeights": equal_map,
        "thresholds": list(thresholds),
        "thresholdRule": "FPTS > threshold (strict; ties do not beat)",
        "cohort": {
            "matchedEligibleCases": len(selected),
            "scoredCases": len(scored_cases),
            "pairedScoredCases": len(paired_cases),
            "excludedCases": unavailable_cases,
            "excludedCaseIds": excluded_cases[:20],
            "excludedCaseIdsTruncated": len(excluded_cases) > 20,
            "pairedDistinctOutcomes": distinct_outcomes,
            "pairedDistinctWeeks": weeks,
            "pairedOutcomeIds": sorted({case["outcomeId"] for case in paired_cases})[:200],
            "pairedOutcomeIdsTruncated": len(
                {case["outcomeId"] for case in paired_cases}) > 200,
            "weeks": sorted({case["weekBlock"] for case in paired_cases}),
            "officialZeroOverrideCases": sum(
                1 for case in paired_cases if case["officialZeroOverride"]),
            "fallbackCounts": dict(fallback_counts),
            "missingComponentCounts": dict(missing_counts),
            "coverageStatusCounts": dict(coverage_status_counts),
            "componentEffectiveWeightCases": dict(component_effective_weight_cases),
        },
        "fallbackAccounting": {
            "policy": fallback_policy,
            "frozenWeights": True,
            "configuredWeights": copy.deepcopy(weights),
            "componentEffectiveWeightCases": dict(component_effective_weight_cases),
            "fallbackCases": sum(
                1 for case in selected
                if decisions[case["caseId"]].get("status") == "fallback"),
            "excludedCases": len(excluded_cases),
            "renormalizedCases": fallback_counts.get("renormalized", 0),
            "baselineFallbackCases": fallback_counts.get("baseline_fallback", 0),
            "explicitComponentFallbackCases": fallback_counts.get(
                "component_explicit_fallback", 0),
            "missingComponentCounts": dict(missing_counts),
            "byReason": dict(sorted(fallback_counts.items())),
            "excludedFallbackReasons": dict(sorted(
                excluded_fallback_reasons.items())),
            "componentContractStatusCounts": dict(
                sorted(component_contract_status_counts.items())),
            "componentIndependenceCounts": {
                cid: dict(sorted(counts.items()))
                for cid, counts in sorted(component_independence_counts.items())},
            "componentDelegatedReleasedFallbackCases": dict(
                sorted(component_delegation_counts.items())),
            "byStrata": fallback_accounting_by_strata,
            "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
        },
        "ensemble": {
            "summary": ensemble_summary,
            "lockInOdds": ensemble_lock_in,
            "allEligibleScoredSummary": all_scored_summary,
            "allEligibleScoredCases": len(scored_cases),
            "diagnosticCasesWithoutBaseline": len(diagnostic_records),
        },
        "baseline": {
            "componentId": baseline_component_id,
            "summary": baseline_summary,
            "lockInOdds": baseline_lock_in,
        },
        "equalWeights": {"summary": equal_summary},
        "components": component_summaries,
        "comparisons": {
            "bestSingleObservedComponent": best_single_observed,
            "bestSingleObservedSelection": (
                "lowest observed cohort CRPS comparator (in-sample descriptive; "
                "not used for activation gate)"),
            "bestSingleSelectedOnFitComponent": best_single_fit_component,
            "bestSingleSelectedOnFit": (
                component_summaries.get(best_single_fit_component)
                if best_single_fit_component else None),
            "learnedVsBestObservedCrpsDifference": (
                float(ensemble_metrics["crps"]) - float(
                    component_summaries[best_single_observed]["metrics"]["crps"])
                if best_single_observed and ensemble_metrics.get("crps") is not None
                else None),
            "learnedVsEqualCrpsDifference": (
                float(ensemble_metrics["crps"]) - float(
                    (equal_summary.get("metrics") or {}).get("crps"))
                if ensemble_metrics.get("crps") is not None
                and (equal_summary.get("metrics") or {}).get("crps") is not None
                else None),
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
        },
        "bootstrap": bootstrap,
        "bootstrapWeekBlockCrps": boot_crps,
        "subgroups": subgroups,
        "checks": checks,
        "secondaryChecks": secondary_checks,
        "primaryGatePass": bool(primary_pass),
        "secondaryGatePass": bool(secondary_pass),
        "launchGatePass": bool(launch_pass),
        "gatePass": bool(launch_pass),
        "blockRequirements": {
            "minDistinctOutcomes": int(min_distinct_outcomes),
            "minWeeks": int(min_weeks),
        },
    }


# ---------------------------------------------------------------------------
# Weight fitting, earlier-fold lambda selection and subgroup ablation
def _case_fit_draws(case, component_ids, *, require_common=True):
    if case.get("officialZeroOverride"):
        zeros = np.zeros(1, dtype=float)
        return [zeros.copy() for _ in component_ids]
    arrays = []
    for cid in component_ids:
        component = case["components"].get(cid) or {}
        if require_common:
            if (not component.get("available") or component.get("status") != "usable"
                    or component.get("explicitFallback")):
                return None
        draws = component.get("scoreDraws")
        if not component.get("available") or draws is None or not len(draws):
            return None
        arrays.append(np.asarray(draws, dtype=float))
    return arrays


def fit_case_terms(cases, component_ids, *, require_common=True, before_date=None,
                   label="fit cases"):
    """Accumulate case-weighted A/B terms from common matched usable cases."""
    component_ids = list(component_ids)
    if not component_ids:
        raise ValueError("component_ids must be nonempty")
    if before_date is not None:
        validate_fit_cohort_split(cases, before_date=before_date, label=label)
    accumulator = ABAccumulator(len(component_ids))
    used = []
    skipped = Counter()
    for case in cases:
        if not case.get("playedEligible"):
            skipped["not_played_eligible"] += 1
            continue
        arrays = _case_fit_draws(case, component_ids, require_common=require_common)
        if arrays is None:
            skipped["missing_or_fallback_component"] += 1
            continue
        accumulator.add(arrays, float(case["actual"]),
                        weight=float(case["caseWeight"]), batch_size=128)
        used.append(case)
    if not used:
        raise ValueError(
            f"{label}: no common matched usable played cases with all components")
    A, B = accumulator.means()
    outcome_ids = sorted({case["outcomeId"] for case in used})
    weeks = sorted({case["weekBlock"] for case in used})
    return {
        "A": A, "B": B, "weightSum": float(accumulator.weight_sum),
        "caseCount": len(used), "skippedCounts": dict(skipped),
        "distinctOutcomes": len(outcome_ids), "weeks": len(weeks),
        "weekBlocks": weeks,
        "targetDateMin": min(case["targetDate"] for case in used),
        "targetDateMax": max(case["targetDate"] for case in used),
        "trainingCutoffMax": max(case.get("trainingCutoff") or "" for case in used),
        "caseIds": [case["caseId"] for case in used],
        "_cases": used,
    }


def _combine_weighted_A_B(terms_list):
    total_weight = sum(float(item["weightSum"]) for item in terms_list)
    if total_weight <= 0:
        raise ValueError("no positive term weights to combine")
    k = len(terms_list[0]["A"])
    A = sum(float(item["weightSum"]) * np.asarray(item["A"], dtype=float)
            for item in terms_list) / total_weight
    B = sum(float(item["weightSum"]) * np.asarray(item["B"], dtype=float)
            for item in terms_list) / total_weight
    return A, B, total_weight


def _fold_number_from_label(label, cases):
    if isinstance(label, (int, np.integer)):
        return int(label)
    text = str(label)
    if text.startswith("fold_"):
        text = text.split("_", 1)[1]
    try:
        return int(text)
    except ValueError:
        folds = {case.get("fold") for case in cases if case.get("fold") is not None}
        if len(folds) == 1:
            return int(next(iter(folds)))
        return None


def _validate_fold_cohort(label, cases):
    if not cases:
        raise ValueError(f"fold {label!r} has no cases")
    number = _fold_number_from_label(label, cases)
    if number is not None:
        spec = _fold_spec(number, f"fold {label}")
        for case in cases:
            if case.get("fold") is not None and int(case["fold"]) != int(spec["fold"]):
                raise ValueError(
                    f"fold {label!r} contains case assigned to fold {case['fold']}")
            if not (spec["validationStart"] <= case["targetDate"]
                    <= spec["validationEnd"]):
                raise ValueError(
                    f"fold {label!r} case {case['caseId']} targetDate "
                    f"{case['targetDate']} outside validation window")
            cutoff = case.get("trainingCutoff")
            if cutoff is None:
                # A cohort case must carry its validated cutoff.
                raise ValueError(f"fold {label!r} case missing trainingCutoff")
            origin = case.get("origin")
            if origin in (None, ""):
                raise ValueError(f"fold {label!r} case missing origin")
            validate_cutoff(cutoff, case["targetDate"], origin=origin, fold=spec,
                            context=f"fold {label} case {case['caseId']}",
                            calibration_cutoff=case.get("calibrationCutoff"))
        return {"label": str(label), "fold": spec["fold"],
                "trainEnd": spec["trainEnd"],
                "validationStart": spec["validationStart"],
                "validationEnd": spec["validationEnd"],
                "targetDateMin": min(case["targetDate"] for case in cases),
                "targetDateMax": max(case["targetDate"] for case in cases),
                "specSource": "frozen_rolling_folds"}
    for case in cases:
        cutoff = case.get("trainingCutoff")
        if cutoff is not None:
            origin = case.get("origin")
            if origin in (None, ""):
                raise ValueError(f"fold {label!r} case missing origin")
            validate_cutoff(
                cutoff, case["targetDate"], origin=origin,
                context=f"fold {label} case {case['caseId']}",
                calibration_cutoff=case.get("calibrationCutoff"))
    dates = sorted(case["targetDate"] for case in cases)
    return {"label": str(label), "fold": number, "trainEnd": None,
            "validationStart": dates[0], "validationEnd": dates[-1],
            "targetDateMin": dates[0], "targetDateMax": dates[-1],
            "specSource": "record_dates"}


def _select_lambda_by_earlier_folds(fold_terms, lambda_scale, *,
                                    component_ids,
                                    lambda_multipliers=LAMBDA_MULTIPLIERS,
                                    optimizer_method="slsqp",
                                    lambda_scale_by_fold=None):
    component_ids = [str(cid) for cid in component_ids]
    if not component_ids or len(set(component_ids)) != len(component_ids):
        raise ValueError("lambda selection requires unique component_ids")
    labels = sorted(fold_terms, key=lambda item: (
        int(fold_terms[item]["fold"]) if fold_terms[item].get("fold") is not None
        else 10**9, fold_terms[item]["targetDateMin"], str(item)))
    if len(labels) < 2:
        raise ValueError("lambda selection requires at least two chronological folds")
    # Verify strict chronology and non-overlap of validation windows.
    for previous, current in zip(labels, labels[1:]):
        prev_info, curr_info = fold_terms[previous], fold_terms[current]
        if prev_info["targetDateMax"] >= curr_info["targetDateMin"]:
            raise ValueError(
                f"folds are not strictly chronological: {previous} ends "
                f"{prev_info['targetDateMax']} >= {current} starts "
                f"{curr_info['targetDateMin']}")
        if (prev_info.get("validationEnd") is not None
                and curr_info.get("validationStart") is not None
                and prev_info["validationEnd"] >= curr_info["validationStart"]):
            raise ValueError(
                f"folds overlap: {previous} validationEnd "
                f"{prev_info['validationEnd']} >= {current} validationStart "
                f"{curr_info['validationStart']}")
    fold_scale_map = None
    if lambda_scale_by_fold is not None:
        if not isinstance(lambda_scale_by_fold, dict):
            raise ValueError(
                "lambda_scale_by_fold must map validation fold -> earlier-only scale")
        fold_scale_map = {}
        for key, value in lambda_scale_by_fold.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"lambda_scale_by_fold[{key!r}] must be positive and finite")
            if not math.isfinite(numeric) or numeric <= 0:
                raise ValueError(
                    f"lambda_scale_by_fold[{key!r}] must be positive and finite")
            fold_scale_map[str(key)] = numeric
    selected_multiplier = float(lambda_multipliers[0])
    candidate_rows = {float(mult): {
        "multiplier": float(mult), "lambda": float(mult) * float(lambda_scale),
        "folds": [], "weightedValidationSum": 0.0,
        "validationWeightSum": 0.0,
    } for mult in lambda_multipliers}
    validation_fold_labels = labels[1:]
    for validation_label in validation_fold_labels:
        validation_terms = fold_terms[validation_label]
        training_labels = labels[:labels.index(validation_label)]
        if not training_labels:
            continue
        if fold_scale_map is not None:
            # B04: a data-dependent lambda scale for each expanding validation
            # fold must be derived only from that fold's earlier training
            # inputs, never from the validation fold's own targets or future
            # folds.
            if str(validation_label) not in fold_scale_map:
                raise ValueError(
                    "lambda_scale_by_fold missing scale for validation fold "
                    f"{validation_label!r}; validation-fold targets cannot "
                    "supply the tuning scale")
            fold_lambda_scale = fold_scale_map[str(validation_label)]
        else:
            fold_lambda_scale = float(lambda_scale)
        A_train, B_train, train_weight = _combine_weighted_A_B(
            [fold_terms[label] for label in training_labels])
        for mult in lambda_multipliers:
            lam = float(mult) * float(fold_lambda_scale)
            solution = optimize_from_ab(
                A_train, B_train, lam, method=optimizer_method)
            weights = solution["weights"]
            if len(weights) != len(component_ids):
                raise ValueError(
                    "optimizer weight length does not match component_ids")
            val_crps = mean_crps_objective(weights, validation_terms["A"],
                                           validation_terms["B"])
            row = candidate_rows[float(mult)]
            row["folds"].append({
                "validationFold": str(validation_label),
                "trainingFolds": [str(item) for item in training_labels],
                "lambdaScale": float(fold_lambda_scale),
                "lambda": float(lam),
                "scaleTrainingFolds": [str(item) for item in training_labels],
                "scaleSource": (
                    "earlier_training_folds_only" if fold_scale_map is not None
                    else "global_lambda_scale"),
                "weights": {cid: float(weights[i])
                            for i, cid in enumerate(component_ids)},
                "validationCrpsMean": float(val_crps),
                "validationCaseWeightSum": float(validation_terms["weightSum"]),
                "optimizerSuccess": bool(solution["success"]),
                "optimizerMethod": solution["method"],
                "optimizerIterations": int(solution["iterations"]),
            })
            row["weightedValidationSum"] += (
                float(validation_terms["weightSum"]) * float(val_crps))
            row["validationWeightSum"] += float(validation_terms["weightSum"])
    candidates = []
    for mult in lambda_multipliers:
        row = candidate_rows[float(mult)]
        if row["validationWeightSum"] <= 0:
            raise ValueError("no validation case weights for lambda selection")
        row["validationCrpsMean"] = (
            row["weightedValidationSum"] / row["validationWeightSum"])
        if fold_scale_map is not None:
            row["foldLambdaScales"] = {
                str(label): float(fold_scale_map[str(label)])
                for label in validation_fold_labels
                if str(label) in fold_scale_map}
        candidates.append(row)
    best_value = min(item["validationCrpsMean"] for item in candidates)
    tolerance = 1e-6 * max(1.0, abs(best_value))
    tied = [item for item in candidates
            if abs(item["validationCrpsMean"] - best_value) <= tolerance]
    chosen = min(tied, key=lambda item: float(item["multiplier"]))
    selected_multiplier = float(chosen["multiplier"])
    result = {
        "lambdaMultipliers": [float(mult) for mult in lambda_multipliers],
        "lambdaScale": float(lambda_scale),
        "lambdaScaleByValidationFold": (
            {str(label): float(fold_scale_map[str(label)])
             for label in validation_fold_labels}
            if fold_scale_map is not None else None),
        "lambdaScaleSource": (
            "per_validation_fold_earlier_training_inputs_only"
            if fold_scale_map is not None else "global_lambda_scale"),
        "candidates": candidates,
        "selectedMultiplier": selected_multiplier,
        "selectedLambda": float(selected_multiplier) * float(lambda_scale),
        "selectionMetric": "weighted mean validation CRPS across earlier folds",
        "tieRule": "within 1e-6 relative of best validation CRPS choose smaller lambda",
        "validationFolds": [str(item) for item in validation_fold_labels],
        "trainingSchedule": "expanding chronological folds: fit on all earlier folds",
    }
    return result


def fit_ensemble_weights(
    earlier_folds, *, component_ids=None, scoring_weights=None, scoring_version=None,
    league_id=None, ensemble_kind="score_only", baseline_component_id=DEFAULT_BASELINE_COMPONENT,
    development_cases_for_scale, lambda_multipliers=LAMBDA_MULTIPLIERS,
    optimizer_method="slsqp", evidence_kind="unspecified",
    created_utc=None, validation_mode="production", source_verifier=None,
    package=None,
):
    """Fit global simplex weights on earlier folds, selecting lambda on CV.

    ``earlier_folds`` maps fold label -> cohort case list (validated bundles).
    ``development_cases_for_scale`` supplies only baseline development-block
    CRPS used to scale lambda; no evaluation outcomes are used to fit weights,
    and development dates must be strictly after every earlier fold case.
    """
    if not isinstance(earlier_folds, dict) or not earlier_folds:
        raise ValueError("earlier_folds must be a nonempty mapping label -> cases")
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    first_case = next((case for cases in earlier_folds.values() for case in cases), None)
    if first_case is None:
        raise ValueError("earlier_folds contains no cases")
    if _is_real_evidence_kind(evidence_kind):
        fit_input_cases = [
            case for cases in earlier_folds.values() for case in cases
            if isinstance(case, dict)] + [
            case for case in (development_cases_for_scale or [])
            if isinstance(case, dict)]
        fit_disposition = mek.inspect_evidence(
            {"package": package if isinstance(package, dict) else {},
             "cases": fit_input_cases},
            requested_evidence_kind=evidence_kind,
            context="ensemble weight fit", root_label="fitInput",
            validation_mode=validation_mode, source_verifier=source_verifier)
        if not structural_mode:
            conflict_reason = mek.real_mode_conflict_reason(fit_disposition)
            if conflict_reason is not None:
                raise ValueError(
                    f"synthetic_real_evidence_conflict: fit: {conflict_reason}")
            if not fit_disposition["authoritativeEligible"]:
                codes = list(fit_disposition.get("blockerCodes") or [
                    mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
                raise ValueError(
                    f"{codes[0]}: real weight fit requires independently "
                    "verified frozen source identity and compatible "
                    "source/manifest provenance")
    if component_ids is None:
        component_ids = [cid for cid in (
            first_case.get("componentIds") or [])]
        if not component_ids:
            component_ids = list(first_case["components"])
    component_ids = list(component_ids)
    if len(set(component_ids)) != len(component_ids) or not component_ids:
        raise ValueError("component_ids must be unique and nonempty")
    if baseline_component_id not in component_ids:
        raise ValueError("baseline_component_id must be in component_ids")
    target_version = str(scoring_version or first_case["scoringVersion"])
    target_weights = ({str(k): float(v) for k, v in dict(scoring_weights).items()}
                      if scoring_weights is not None
                      else dict(first_case["scoringWeights"]))
    if model_module.scoring_version(target_weights) != target_version:
        raise ValueError("scoring_version disagrees with scoring_weights")
    dev_cases = list(development_cases_for_scale or [])
    if not dev_cases:
        raise ValueError("development_cases_for_scale is required for lambda scale")
    for case in dev_cases:
        if case.get("scoringVersion") != target_version:
            raise ValueError("development scale cases have a different scoringVersion")
    fold_infos = {}
    fold_terms = {}
    for label, cases in earlier_folds.items():
        info = _validate_fold_cohort(label, cases)
        fold_infos[str(label)] = info
        terms = fit_case_terms(cases, component_ids, require_common=True,
                               label=f"fold {label}")
        for case in terms["_cases"]:
            if case.get("scoringVersion") != target_version:
                raise ValueError("fit fold has a different scoringVersion")
        terms["fold"] = info["fold"]
        terms["validationStart"] = info["validationStart"]
        terms["validationEnd"] = info["validationEnd"]
        terms["targetDateMin"] = info["targetDateMin"]
        terms["targetDateMax"] = info["targetDateMax"]
        fold_terms[str(label)] = terms
    all_earlier_cases = [case for label in earlier_folds
                         for case in earlier_folds[label]]
    earlier_max_date = max(case["targetDate"] for case in all_earlier_cases)
    dev_min_date = min(case["targetDate"] for case in dev_cases)
    dev_max_date = max(case["targetDate"] for case in dev_cases)
    if earlier_max_date >= dev_min_date:
        raise ValueError(
            "fit cutoff leakage: earlier fold cases must end strictly before "
            f"development scale cases ({earlier_max_date} >= {dev_min_date})")
    validate_fit_cohort_split(all_earlier_cases, before_date=dev_min_date,
                              label="earlier fold weight fit")
    # Development baseline CRPS scale, computed from released baseline draws
    # on played development cases where the baseline is available/usable.
    scale_weight_sum = 0.0
    scale_crps_sum = 0.0
    scale_cases = []
    scale_outcomes = set()
    scale_weeks = set()
    for case in dev_cases:
        if not case.get("playedEligible"):
            continue
        if case.get("officialZeroOverride"):
            baseline_metrics = mr.case_score_metrics(
                np.zeros(1, dtype=float), 0.0, DEVELOPMENT_THRESHOLDS)
        else:
            component = case["components"].get(baseline_component_id) or {}
            if (not component.get("available")
                    or component.get("status") != "usable"
                    or component.get("explicitFallback")
                    or component.get("scoreDraws") is None):
                continue
            baseline_metrics = mr.case_score_metrics(
                component["scoreDraws"], float(case["actual"]),
                DEVELOPMENT_THRESHOLDS)
        weight = float(case["caseWeight"])
        scale_weight_sum += weight
        scale_crps_sum += weight * float(baseline_metrics["crps"])
        scale_cases.append(case)
        scale_outcomes.add(case["outcomeId"])
        scale_weeks.add(case["weekBlock"])
    if scale_weight_sum <= 0 or not scale_cases:
        raise ValueError("development scale cohort has no usable baseline cases")
    lambda_scale = float(scale_crps_sum / scale_weight_sum)
    if not math.isfinite(lambda_scale) or lambda_scale <= 0:
        raise ValueError("development baseline CRPS scale must be positive and finite")
    selection = _select_lambda_by_earlier_folds(
        fold_terms, lambda_scale, component_ids=component_ids,
        lambda_multipliers=lambda_multipliers,
        optimizer_method=optimizer_method)
    chosen_lambda = selection["selectedLambda"]
    A_train, B_train, train_weight = _combine_weighted_A_B(
        [fold_terms[label] for label in fold_terms])
    final_solution = optimize_from_ab(
        A_train, B_train, chosen_lambda, method=optimizer_method)
    vector = np.asarray(final_solution["weights"], dtype=float)
    # Canonical nonnegative normalized weights in requested component order.
    vector = np.clip(vector, 0.0, 1.0)
    vector = vector / vector.sum()
    weight_map = {cid: float(vector[i]) for i, cid in enumerate(component_ids)}
    equal_map = {cid: 1.0 / len(component_ids) for cid in component_ids}
    training_component_crps = {
        cid: float(A_train[i] - 0.5 * B_train[i, i])
        for i, cid in enumerate(component_ids)
    }
    best_single_training = min(training_component_crps,
                               key=training_component_crps.get)
    fold_summary = {}
    for label in sorted(fold_terms, key=lambda item: (
            fold_terms[item]["fold"] if fold_terms[item].get("fold") is not None else 10**9,
            str(item))):
        terms = fold_terms[label]
        fold_summary[str(label)] = {
            "fold": terms["fold"],
            "targetDateMin": terms["targetDateMin"],
            "targetDateMax": terms["targetDateMax"],
            "trainingCases": terms["caseCount"],
            "distinctOutcomes": terms["distinctOutcomes"],
            "weeks": terms["weeks"],
            "weightSum": terms["weightSum"],
        }
    created = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    used_case_rows = [case for terms in fold_terms.values()
                      for case in terms["_cases"]]
    used_outcome_ids = sorted({str(case["outcomeId"]) for case in used_case_rows})
    fit_target_min = min(case["targetDate"] for case in used_case_rows)
    fit_target_max = max(case["targetDate"] for case in used_case_rows)
    cutoff_candidates = [fit_target_max]
    for case in all_earlier_cases:
        raw_cutoff = case.get("trainingCutoff")
        if raw_cutoff in (None, ""):
            continue
        if replay.is_placeholder_cutoff(raw_cutoff):
            raise ValueError(
                "fit cutoff leakage: placeholder component trainingCutoff is not "
                "valid evidence for ensemble weight fitting")
        cutoff_candidates.append(replay.resolve_cutoff(
            raw_cutoff, label="component trainingCutoff")["latestIncludedDate"])
    weight_cutoff = max(cutoff_candidates)
    weight_fit_manifest = mr.make_consumer_fit_manifest(
        model_version=ENSEMBLE_VERSION,
        training_cutoff=weight_cutoff,
        training_outcome_ids=used_outcome_ids,
        training_outcome_date_range={"from": fit_target_min, "to": fit_target_max},
        feature_version=mf.FEATURE_VERSION,
        preprocessing_version="ensemble_weight_fit_preprocessing_1",
        calibration_version="none",
        execution_timestamp=created,
        context="ensemble weight fit")
    return {
        "weightMetadataVersion": WEIGHT_METADATA_VERSION,
        "trainingCutoff": weight_cutoff,
        "fitInformationCutoff": weight_cutoff,
        "fitManifest": weight_fit_manifest,
        "ensembleVersion": ENSEMBLE_VERSION,
        "createdUtc": created,
        "evidenceKind": str(evidence_kind),
        "activationStatus": "experimental_not_activated",
        "defaultModelUnchanged": True,
        "scoringVersion": target_version,
        "scoringWeights": target_weights,
        "leagueId": str(league_id or first_case.get("leagueId") or ""),
        "ensembleKind": ensemble_kind,
        "baselineComponentId": baseline_component_id,
        "componentIds": component_ids,
        "weights": weight_map,
        "weightsVector": [float(value) for value in vector],
        "equalWeights": equal_map,
        "penalty": {
            "form": "mean_crps + lambda * ||w - w_equal||^2",
            "lambdaScale": lambda_scale,
            "lambdaScaleSource": {
                "baselineComponentId": baseline_component_id,
                "developmentBaselineCrps": lambda_scale,
                "developmentCases": len(scale_cases),
                "developmentDistinctOutcomes": len(scale_outcomes),
                "developmentWeeks": len(scale_weeks),
                "developmentTargetDateMin": min(case["targetDate"] for case in scale_cases),
                "developmentTargetDateMax": max(case["targetDate"] for case in scale_cases),
                "note": ("only development baseline draws are used to scale lambda; "
                         "weights fit on earlier folds only"),
            },
            "selection": selection,
        },
        "finalFit": {
            "lambda": chosen_lambda,
            "selectedLambdaMultiplier": selection["selectedMultiplier"],
            "objective": float(penalized_objective(vector, A_train, B_train,
                                                    chosen_lambda)),
            "meanCrpsAtWeights": float(mean_crps_objective(vector, A_train, B_train)),
            "meanCrpsEqualWeights": float(mean_crps_objective(
                np.asarray([equal_map[cid] for cid in component_ids]), A_train, B_train)),
            "optimizerMethod": final_solution["method"],
            "optimizerSuccess": bool(final_solution["success"]),
            "optimizerIterations": int(final_solution["iterations"]),
            "optimizerMessage": final_solution["message"],
            "gradientNorm": float(final_solution["gradientNorm"]),
            "A": [float(value) for value in A_train],
            "B": [[float(value) for value in row] for row in B_train],
            "trainingCases": int(sum(
                terms["caseCount"] for terms in fold_terms.values())),
            "weightSum": float(train_weight),
            "trainingComponentCrps": training_component_crps,
            "bestSingleComponentOnTraining": best_single_training,
            "bestSingleOnTrainingCrps": float(
                training_component_crps[best_single_training]),
            "learnedVsEqualTrainingCrpsDifference": float(
                mean_crps_objective(vector, A_train, B_train)
                - mean_crps_objective(
                    np.asarray([equal_map[cid] for cid in component_ids]),
                    A_train, B_train)),
            "foldSummary": fold_summary,
            "fitTargetDateMin": min(terms["targetDateMin"]
                                    for terms in fold_terms.values()),
            "fitTargetDateMax": max(terms["targetDateMax"]
                                    for terms in fold_terms.values()),
            "fitTrainingCutoffMax": max(terms["trainingCutoffMax"]
                                        for terms in fold_terms.values()),
            "fitInformationCutoff": weight_cutoff,
            "fitOutOfFoldOnly": True,
        },
    }


def fit_subgroup_weights_ablation(
    development_cases, *, global_weights, component_ids=None,
    scoring_version=None, scoring_weights=None, baseline_component_id=DEFAULT_BASELINE_COMPONENT,
    lambda_value=0.0, shrinkage_to_global=0.5, strata_fields=("roleBucket", "historyBucket", "leadBucket"),
    min_distinct_outcomes=50, min_weeks=4,
):
    """Optional later subgroup-weight ablation with explicit global shrinkage.

    Subgroup weights are never fit or applied unless the subgroup has enough
    independent development outcomes/weeks; smaller groups are descriptive only.
    The returned vector is ``(1-shrinkage)*fit + shrinkage*global``.
    """
    if not (0.0 <= float(shrinkage_to_global) <= 1.0):
        raise ValueError("shrinkage_to_global must be in [0, 1]")
    global_weights = _as_weights_dict(global_weights)
    component_ids = list(component_ids or sorted(global_weights))
    if set(component_ids) != set(global_weights):
        raise ValueError("global_weights keys must match component_ids")
    global_vector = np.asarray([global_weights[cid] for cid in component_ids], dtype=float)
    output = {
        "ablationVersion": WEIGHT_METADATA_VERSION,
        "status": "ablation_only_never_default",
        "shrinkageToGlobal": float(shrinkage_to_global),
        "lambda": float(lambda_value),
        "minDistinctOutcomes": int(min_distinct_outcomes),
        "minWeeks": int(min_weeks),
        "componentIds": component_ids,
        "globalWeights": global_weights,
        "groups": {},
    }
    for field in strata_fields:
        by_group = defaultdict(list)
        for case in development_cases:
            if case.get("playedEligible"):
                by_group[str(case["strata"].get(field) or "unknown")].append(case)
        field_out = {}
        for group, group_cases in sorted(by_group.items()):
            distinct_outcomes = len({case["outcomeId"] for case in group_cases})
            weeks = len({case["weekBlock"] for case in group_cases})
            eligible = (distinct_outcomes >= int(min_distinct_outcomes)
                        and weeks >= int(min_weeks))
            entry = {
                "field": field, "group": group, "cases": len(group_cases),
                "distinctOutcomes": distinct_outcomes, "weeks": weeks,
                "claimEligible": bool(eligible),
            }
            if not eligible:
                entry.update({
                    "status": "descriptive_only_insufficient_cohort",
                    "weights": None,
                    "reason": ("requires >=50 distinct outcomes over >=4 weeks "
                               "for subgroup weight fitting"),
                })
            else:
                try:
                    terms = fit_case_terms(group_cases, component_ids,
                                           require_common=True,
                                           label=f"subgroup {field}={group}")
                except ValueError as error:
                    entry.update({
                        "status": "descriptive_only_no_common_usable_cases",
                        "weights": None, "reason": str(error),
                    })
                else:
                    solution = optimize_from_ab(terms["A"], terms["B"],
                                                float(lambda_value))
                    fit_vector = np.asarray(solution["weights"], dtype=float)
                    shrunk = ((1.0 - float(shrinkage_to_global)) * fit_vector
                              + float(shrinkage_to_global) * global_vector)
                    shrunk = np.clip(shrunk, 0.0, 1.0)
                    shrunk = shrunk / shrunk.sum()
                    entry.update({
                        "status": "fitted_ablation_only",
                        "rawFitWeights": {cid: float(fit_vector[i])
                                          for i, cid in enumerate(component_ids)},
                        "weights": {cid: float(shrunk[i])
                                    for i, cid in enumerate(component_ids)},
                        "trainingCases": terms["caseCount"],
                        "optimizerMethod": solution["method"],
                        "optimizerSuccess": bool(solution["success"]),
                        "shrinkageFormula": "(1-shrinkage)*subgroup_fit + shrinkage*global",
                    })
            field_out[group] = entry
        output["groups"][field] = field_out
    return output


# ---------------------------------------------------------------------------
# Activation gate orchestration and compact versioned metadata
def _normalize_threshold_grid(values, label="thresholds"):
    try:
        grid = [float(value) for value in values]
    except TypeError as error:
        raise ValueError(f"{label} must be an iterable of finite numbers") from error
    if not grid or any(not math.isfinite(value) for value in grid):
        raise ValueError(f"{label} must be nonempty and finite")
    if len(set(grid)) != len(grid):
        raise ValueError(f"{label} must not contain duplicate thresholds")
    return grid


def _normalize_block_thresholds(thresholds, block_thresholds):
    default_grid = _normalize_threshold_grid(thresholds, "thresholds")
    supplied = block_thresholds or {}
    if not isinstance(supplied, dict):
        raise ValueError("block_thresholds must be a mapping blockName -> thresholds")
    unknown = sorted(set(supplied) - set(ACTIVATION_BLOCK_NAMES))
    if unknown:
        raise ValueError(f"unknown block threshold keys: {unknown}")
    return {
        block: (_normalize_threshold_grid(supplied[block],
                                          f"block_thresholds[{block}]")
                if block in supplied else list(default_grid))
        for block in ACTIVATION_BLOCK_NAMES
    }


def _is_real_evidence_kind(evidence_kind):
    return mek.is_real_evidence_kind(evidence_kind)


def frozen_gate_criteria():
    """Return the immutable B05 frozen release-gate predeclaration copy."""
    return mr.frozen_release_gate_criteria()


def validate_real_gate_parameters(
        *, evidence_kind, bootstrap_replicates, bootstrap_seed, grids,
        thresholds=None, min_draw_count=None, subgroup_min_outcomes=None,
        subgroup_min_weeks=None, gate_tolerances=None,
        diagnostic_options=None, context="release gate"):
    """Bind real gate parameters to the frozen predeclaration.

    Non-real/synthetic runs are explicitly diagnostic and may use smaller
    parameters; they can never promote.  Real evidence rejects any attempt to
    weaken/alter frozen minima, draw counts, bootstrap settings, threshold
    grid or tolerances via package/CLI/function parameters.
    """
    criteria = frozen_gate_criteria()
    if _is_real_evidence_kind(evidence_kind):
        if diagnostic_options:
            raise ValueError(
                f"{context}: diagnostic parameters cannot be used for real "
                "evidence; frozen predeclaration values are required")
        if int(bootstrap_replicates) != int(criteria["bootstrapReplicates"]):
            raise ValueError(
                f"{context}: real release gate requires frozen "
                f"bootstrapReplicates={criteria['bootstrapReplicates']} "
                f"(got {bootstrap_replicates}); cannot weaken via caller params")
        if int(bootstrap_seed) != int(criteria["bootstrapSeed"]):
            raise ValueError(
                f"{context}: real release gate requires frozen bootstrapSeed="
                f"{criteria['bootstrapSeed']} (got {bootstrap_seed})")
        frozen_grid = [float(value) for value in criteria["thresholdGrid"]]
        if thresholds is not None:
            try:
                supplied_default = [float(value) for value in thresholds]
            except TypeError as error:
                raise ValueError(
                    f"{context}: thresholds must be finite numbers") from error
            if supplied_default != frozen_grid:
                raise ValueError(
                    f"{context}: real release gate requires frozen strict "
                    f"threshold grid {frozen_grid} (got {supplied_default})")
        for block_name, grid in (grids or {}).items():
            if grid is None:
                continue
            supplied = [float(value) for value in grid]
            if supplied != frozen_grid:
                raise ValueError(
                    f"{context}: real release gate requires frozen strict "
                    f"threshold grid {frozen_grid} for {block_name} "
                    f"(got {supplied})")
        if min_draw_count is not None and int(min_draw_count) < int(
                criteria["realEvidenceMinDrawsPerComponent"]):
            raise ValueError(
                f"{context}: real evidence requires at least "
                f"{criteria['realEvidenceMinDrawsPerComponent']} draws per "
                f"relevant forecast/representation (got {min_draw_count})")
        if subgroup_min_outcomes is not None and int(subgroup_min_outcomes) != int(
                criteria["subgroupMinDistinctOutcomes"]):
            raise ValueError(
                f"{context}: real release gate requires frozen "
                f"subgroupMinDistinctOutcomes={criteria['subgroupMinDistinctOutcomes']} "
                f"(got {subgroup_min_outcomes})")
        if subgroup_min_weeks is not None and int(subgroup_min_weeks) != int(
                criteria["subgroupMinWeeks"]):
            raise ValueError(
                f"{context}: real release gate requires frozen "
                f"subgroupMinWeeks={criteria['subgroupMinWeeks']} "
                f"(got {subgroup_min_weeks})")
        if gate_tolerances:
            merged = {**criteria["secondaryTolerances"],
                      **dict(gate_tolerances)}
            if merged != criteria["secondaryTolerances"]:
                raise ValueError(
                    f"{context}: real release gate tolerances are frozen; "
                    "cannot weaken via caller parameters")
        return criteria
    return copy.deepcopy(criteria)


def validate_split_predeclaration_binding(manifest, *, cases=None,
                                          require_membership=True,
                                          context="release gate split manifest"):
    """Validate corrected split/predeclaration and frozen gate policy."""
    summary = mr.validate_corrected_split_manifest(
        manifest, cases=cases, require_membership=require_membership,
        require_exact_cases=bool(cases is not None),
        context=context)
    pre = manifest.get("predeclaration") or {}
    if pre.get("releaseGatePolicyVersion") != GATE_POLICY_VERSION:
        raise ValueError(
            f"{context}: split predeclaration releaseGatePolicyVersion "
            f"{pre.get('releaseGatePolicyVersion')!r} does not match frozen "
            f"{GATE_POLICY_VERSION!r}")
    if pre.get("releaseGateCriteriaSha256") != FROZEN_GATE_CRITERIA_SHA256:
        raise ValueError(
            f"{context}: split predeclaration releaseGateCriteriaSha256 does "
            "not match frozen release-gate criteria")
    return summary


def _block_split_name(block_name):
    return {"untouchedHoldout": "untouched_holdout"}.get(block_name, block_name)


def _validate_activation_block_dates(block_name, cases, *, spec=None):
    """Ensure cases fall inside the corrected predeclared chronological span."""
    if not cases:
        return
    spec = spec or PREDECLARED_BLOCKS.get(block_name)
    if spec is None:
        raise ValueError(f"unknown predeclared activation block: {block_name!r}")
    start, end = spec["start"], spec["end"]
    offenders = []
    for case in cases:
        target_day = str(case.get("targetDate") or "")[:10]
        try:
            date.fromisoformat(target_day)
        except ValueError:
            raise ValueError(
                f"case {case.get('caseId')!r} has invalid targetDate "
                f"{case.get('targetDate')!r}") from None
        if target_day < start or target_day > end:
            offenders.append((case.get("caseId"), target_day))
    if offenders:
        case_id, target_day = offenders[0]
        raise ValueError(
            f"case {case_id!r} dated {target_day} is outside predeclared "
            f"{block_name} block {start}..{end} ({len(offenders)} offender(s))")


def validate_block_membership(block_name, cases, *, split_manifest=None,
                              require_split_manifest_membership=False,
                              context="activation block"):
    """Reject duplicate cases/outcomes, wrong dates/splits/folds and tampered
    declared membership for one chronological evaluation block."""
    cases = list(cases or [])
    spec = PREDECLARED_BLOCKS.get(block_name)
    if spec is None:
        raise ValueError(f"{context}: unknown predeclared block {block_name!r}")
    split_name = _block_split_name(block_name)
    _validate_activation_block_dates(block_name, cases, spec=spec)
    seen_case_ids = set()
    seen_outcome_origins = set()
    seen_target_keys = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError(f"{context}: every case must be a mapping")
        case_id = str(case.get("caseId") or "")
        outcome_id = str(case.get("outcomeId") or "")
        origin = replay.canonical_origin(case.get("origin"), context=context)
        target_day = str(case.get("targetDate"))[:10]
        game_id = str(case.get("gameId"))
        player_id = str(case.get("playerId"))
        if not case_id or not outcome_id:
            raise ValueError(
                f"{context}: case/outcome identity is required for membership")
        if case_id in seen_case_ids:
            raise ValueError(
                f"{context}: duplicate caseId {case_id!r} in {block_name} block")
        seen_case_ids.add(case_id)
        key = (outcome_id, origin)
        if key in seen_outcome_origins:
            raise ValueError(
                f"{context}: duplicate outcome/origin membership {outcome_id!r}"
                f" at {origin} in {block_name} block")
        seen_outcome_origins.add(key)
        target_key = (target_day, game_id, player_id, origin)
        if target_key in seen_target_keys:
            raise ValueError(
                f"{context}: duplicate case date/game/player/origin membership "
                f"in {block_name} block")
        seen_target_keys.add(target_key)
        canonical_split = mr.split_for_corrected_date(target_day)
        if canonical_split != split_name:
            raise ValueError(
                f"{context}: case {case_id!r} dated {target_day} belongs to "
                f"{canonical_split!r}, not {block_name!r}")
        supplied_split = case.get("split") or case.get("correctedSplit")
        if supplied_split not in (None, "") and str(supplied_split) not in (
                split_name, block_name):
            raise ValueError(
                f"{context}: case {case_id!r} declares split "
                f"{supplied_split!r} but is evaluated as {block_name!r}")
        canonical_fold = mr.canonical_fold_for_day(target_day)
        fold_raw = case.get("fold")
        if fold_raw in (None, ""):
            if case.get("foldInfo") not in (None, "") and canonical_fold is not None:
                fold_raw = case["foldInfo"].get("fold")
        if fold_raw not in (None, ""):
            if canonical_fold is None:
                raise ValueError(
                    f"{context}: case {case_id!r} dated {target_day} is outside "
                    "the frozen rolling fold windows but declares a fold")
            if int(fold_raw) != int(canonical_fold):
                raise ValueError(
                    f"{context}: case {case_id!r} declares fold {fold_raw} but "
                    f"targetDate belongs to frozen fold {canonical_fold}")
    if split_manifest is not None:
        if not isinstance(split_manifest, dict):
            raise ValueError(f"{context}: split_manifest must be a mapping")
        validate_split_predeclaration_binding(
            split_manifest, require_membership=True,
            context=f"{context} split manifest")
        if require_split_manifest_membership:
            block = (split_manifest.get("splits") or {}).get(split_name)
            if not isinstance(block, dict):
                raise ValueError(
                    f"{context}: split manifest missing {split_name!r} block")
            entries = block.get("membershipEntries")
            if not isinstance(entries, list):
                raise ValueError(
                    f"{context}: split manifest {split_name!r} must declare "
                    "immutable membershipEntries for real gate evaluations")
            if cases and not entries:
                raise ValueError(
                    f"{context}: split manifest {split_name!r} must declare "
                    "immutable membershipEntries for real gate evaluations")
            entry_map = {}
            for entry in entries:
                entry_case_id = str(entry.get("caseId"))
                if entry_case_id in entry_map:
                    raise ValueError(
                        f"{context}: duplicate membershipEntry caseId "
                        f"{entry_case_id!r} in {split_name!r}")
                entry_map[entry_case_id] = entry
            for case in cases:
                if (not case.get("playedEligible")
                        and not case.get("officialZeroOverride")):
                    continue
                if case.get("officialZeroOverride"):
                    # Official status-zero cases are declared in raw calendar
                    # membership, not the played-outcome eligible weights.
                    continue
                entry = entry_map.get(str(case["caseId"]))
                if entry is None:
                    raise ValueError(
                        f"{context}: case {case['caseId']!r} is not in declared "
                        f"{split_name!r} membership")
                for key in ("outcomeId", "targetDate", "gameId", "playerId"):
                    if str(entry.get(key)) != str(case.get(key)):
                        raise ValueError(
                            f"{context}: case {case['caseId']!r} {key} disagrees "
                            "with immutable declared membership")
                if replay.canonical_origin(entry.get("origin")) != \
                        replay.canonical_origin(case.get("origin")):
                    raise ValueError(
                        f"{context}: case {case['caseId']!r} origin disagrees "
                        "with immutable declared membership")
    return {
        "block": block_name, "split": split_name,
        "caseCount": len(cases),
        "caseIds": sorted(seen_case_ids),
        "outcomeIds": sorted({str(case.get("outcomeId")) for case in cases}),
        "targetDates": sorted({str(case.get("targetDate"))[:10] for case in cases}),
    }


def validate_real_draw_counts(cases, *, minimum=None, ensemble_kind=None,
                              context="real release gate"):
    """Require at least frozen draws per relevant forecast/representation."""
    criteria = frozen_gate_criteria()
    required = int(criteria["realEvidenceMinDrawsPerComponent"]
                   if minimum is None else minimum)
    if required < int(criteria["realEvidenceMinDrawsPerComponent"]):
        raise ValueError(
            f"{context}: real evidence requires at least "
            f"{criteria['realEvidenceMinDrawsPerComponent']} draws per relevant "
            f"forecast/representation (got {required})")
    checked = 0
    for case in cases or []:
        components = case.get("components")
        if not isinstance(components, dict):
            continue
        for cid, component in components.items():
            if not isinstance(component, dict) or not component.get("available"):
                continue
            kind = str(component.get("outputKind") or ensemble_kind or "")
            draws = component.get("scoreDraws")
            if kind == "score_only" or ensemble_kind == "score_only":
                if draws is None or len(draws) < required:
                    raise ValueError(
                        f"{context}: component {cid!r} case "
                        f"{case.get('caseId')!r} score-only forecast has "
                        f"{0 if draws is None else len(draws)} draws; real "
                        f"evidence requires at least {required} draws")
                checked += 1
            if kind == "rescoreable_box" or ensemble_kind == "rescoreable_box":
                box = component.get("boxFields")
                if box is None and isinstance(component.get("boxScoreDraws"), dict):
                    box = component["boxScoreDraws"]
                if not isinstance(box, dict) or not box:
                    raise ValueError(
                        f"{context}: component {cid!r} case "
                        f"{case.get('caseId')!r} rescoreable-box forecast is "
                        "missing complete box draw fields")
                lengths = {field: len(values) for field, values in box.items()}
                if any(length < required for length in lengths.values()):
                    raise ValueError(
                        f"{context}: component {cid!r} case "
                        f"{case.get('caseId')!r} rescoreable-box forecast has "
                        f"draws below required; real evidence requires at "
                        f"least {required} draws: {lengths}")
                minutes = component.get("minutesDraws")
                if minutes is not None and len(minutes) < required:
                    raise ValueError(
                        f"{context}: component {cid!r} case "
                        f"{case.get('caseId')!r} aligned minutes draws below "
                        f"required; real evidence requires at least {required} draws")
                if draws is not None and len(draws) < required:
                    raise ValueError(
                        f"{context}: component {cid!r} case "
                        f"{case.get('caseId')!r} scored box draws below "
                        f"required; real evidence requires at least {required} draws")
                checked += 1
    if checked == 0:
        raise ValueError(
            f"{context}: no relevant real forecast draws were available to "
            "validate against the frozen minimum")
    return {"minimumDraws": required, "forecastsChecked": checked}


def evaluate_activation_candidate(
    development_cases, confirmation_cases, weights, *,
    component_ids=None, baseline_component_id=DEFAULT_BASELINE_COMPONENT,
    thresholds=DEVELOPMENT_THRESHOLDS, block_thresholds=None,
    fallback_policy="renormalize", evidence_kind="unspecified",
    untouched_holdout_cases=None, best_single_fit_component=None,
    bootstrap_replicates=BOOTSTRAP_REPLICATES, bootstrap_seed=BOOTSTRAP_SEED,
    split_manifest=None, weekly_lock_in_result=None, diagnostic_options=None,
    validation_mode="production", source_verifier=None,
    expected_candidate_identity=None,
):
    """Evaluate predeclared development/confirmation/holdout gates and activation rule.

    Real evidence is bound to the frozen B05 predeclaration, corrected split
    manifest and full independently verified prospective saved weekly Lock-In
    evidence.  Synthetic/diagnostic runs may use explicit diagnostic options but
    can never activate.
    """
    weights = _as_weights_dict(weights)
    component_ids = list(component_ids or sorted(weights))
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    evidence_is_real = _is_real_evidence_kind(evidence_kind)
    if evidence_is_real and diagnostic_options:
        raise ValueError(
            "diagnostic parameters cannot be used for real evidence; frozen "
            "predeclaration parameters are required")
    grids = _normalize_block_thresholds(thresholds, block_thresholds)
    validate_real_gate_parameters(
        evidence_kind=evidence_kind, bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed, grids=grids, thresholds=thresholds,
        subgroup_min_outcomes=PREDECLARED_GATE["subgroupMinDistinctOutcomes"],
        subgroup_min_weeks=PREDECLARED_GATE["subgroupMinWeeks"],
        diagnostic_options=diagnostic_options, context="activation gate")
    gate_disposition = mek.inspect_evidence(
        {"developmentCases": development_cases or [],
         "confirmationCases": confirmation_cases or [],
         "untouchedHoldoutCases": untouched_holdout_cases or [],
         "weeklyLockIn": weekly_lock_in_result or {},
         "splitManifest": split_manifest or {}},
        requested_evidence_kind=evidence_kind,
        context="activation gate", root_label="gateInput",
        validation_mode=validation_mode, source_verifier=source_verifier)
    criteria = (frozen_gate_criteria() if evidence_is_real
                else copy.deepcopy(PREDECLARED_GATE))
    diagnostic_minima = {}
    if isinstance(diagnostic_options, dict):
        for block_name, pair in (diagnostic_options.get("minima") or {}).items():
            diagnostic_minima[block_name] = (int(pair[0]), int(pair[1]))
    if evidence_is_real:
        if split_manifest is None:
            raise ValueError(
                "real release gate requires a validated corrected split/"
                "predeclaration manifest (pit-ml-split-manifest-3 / "
                "pit-ml-predeclaration-3)")
        split_manifest_validation = validate_split_predeclaration_binding(
            split_manifest, require_membership=True,
            context="activation gate")
        if not structural_mode:
            conflict_reason = mek.real_mode_conflict_reason(gate_disposition)
            if conflict_reason is not None:
                from . import ml_ensemble_evidence as _mee
                raise _mee.EnsembleEvidenceError(
                    "synthetic_real_evidence_conflict",
                    f"activation gate: {conflict_reason}",
                    markers=gate_disposition["markers"][:8])
            if not gate_disposition["authoritativeEligible"]:
                codes = list(gate_disposition.get("blockerCodes") or [
                    mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
                from . import ml_ensemble_evidence as _mee
                raise _mee.EnsembleEvidenceError(
                    codes[0],
                    "real activation gate requires independently verified "
                    "frozen source identity and compatible source/manifest "
                    f"provenance (blockers={codes})",
                    disposition=mek.disposition_summary(gate_disposition))
    else:
        split_manifest_validation = None
        if split_manifest is not None:
            split_manifest_validation = validate_split_predeclaration_binding(
                split_manifest,
                require_membership=bool(
                    split_manifest.get("membershipDeclaration") is not None),
                context="diagnostic activation gate")
    if structural_mode and evidence_is_real:
        evidence_is_real = False
        evidence_kind = gate_disposition["evidenceKind"]
    elif not evidence_is_real and gate_disposition["fixtureOnly"]:
        evidence_kind = gate_disposition["evidenceKind"]
    block_inputs = [
        ("development", list(development_cases or [])),
        ("confirmation", list(confirmation_cases or [])),
        ("untouchedHoldout", list(untouched_holdout_cases or [])),
    ]
    if untouched_holdout_cases is None:
        block_inputs = block_inputs[:2]
    membership_summaries = {}
    global_case_ids = set()
    global_outcome_ids = set()
    for block_name, cases in block_inputs:
        summary = validate_block_membership(
            block_name, cases, split_manifest=split_manifest,
            require_split_manifest_membership=evidence_is_real,
            context="activation gate")
        membership_summaries[block_name] = summary
        overlap_cases = global_case_ids & set(summary["caseIds"])
        if overlap_cases:
            raise ValueError(
                f"activation gate: duplicate caseId across blocks: "
                f"{sorted(overlap_cases)[:3]}")
        global_case_ids.update(summary["caseIds"])
        overlap_outcomes = global_outcome_ids & set(summary["outcomeIds"])
        if overlap_outcomes:
            raise ValueError(
                "activation gate: outcome IDs duplicated across chronological "
                f"blocks (double counting rejected): "
                f"{sorted(overlap_outcomes)[:3]}")
        global_outcome_ids.update(summary["outcomeIds"])
        # Repeated lead origins inside one block must allocate outcome weight 1.
        weights_by_outcome = defaultdict(list)
        for case in cases:
            weights_by_outcome[str(case["outcomeId"])].append(
                float(case.get("caseWeight", 1.0)))
        for outcome_id, values in weights_by_outcome.items():
            if len(values) > 1 and abs(sum(values) - 1.0) > 1e-6:
                raise ValueError(
                    f"activation gate: outcome {outcome_id!r} repeated across "
                    f"origins with weights summing to {sum(values)} (must equal "
                    "1; duplicate outcome membership rejected)")
    common = {
        "component_ids": component_ids,
        "baseline_component_id": baseline_component_id,
        "fallback_policy": fallback_policy,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "best_single_fit_component": best_single_fit_component,
        "evidence_kind": evidence_kind,
    }
    blocks = {}
    evaluated_blocks = []
    block_specs = [
        ("development", block_inputs[0][1],
         criteria["developmentMinDistinctOutcomes"],
         criteria["developmentMinWeeks"]),
        ("confirmation", block_inputs[1][1],
         criteria["confirmationMinDistinctOutcomes"],
         criteria["confirmationMinWeeks"]),
    ]
    if untouched_holdout_cases is not None:
        block_specs.append((
            "untouchedHoldout", block_inputs[2][1],
            criteria["untouchedHoldoutMinDistinctOutcomes"],
            criteria["untouchedHoldoutMinWeeks"]))
    for block_name, cases, min_outcomes, min_weeks in block_specs:
        if not evidence_is_real and block_name in diagnostic_minima:
            min_outcomes, min_weeks = diagnostic_minima[block_name]
        blocks[block_name] = {}
        evaluated_blocks.append(block_name)
        for cohort_kind in ("common_matched", "all_eligible"):
            blocks[block_name][cohort_kind] = evaluate_block(
                cases, weights, cohort_kind=cohort_kind,
                thresholds=tuple(grids[block_name]),
                min_distinct_outcomes=min_outcomes,
                min_weeks=min_weeks, block_name=block_name, **common)
    development_pass = all(
        item["launchGatePass"] for item in blocks["development"].values())
    confirmation_pass = all(
        item["launchGatePass"] for item in blocks["confirmation"].values())
    holdout_pass = (all(item["launchGatePass"]
                        for item in blocks["untouchedHoldout"].values())
                    if "untouchedHoldout" in blocks else None)
    if evidence_is_real:
        all_eval_cases = [
            *block_inputs[0][1], *block_inputs[1][1],
            *(block_inputs[2][1] if len(block_inputs) > 2 else [])]
        validate_real_draw_counts(
            all_eval_cases,
            minimum=criteria["realEvidenceMinDrawsPerComponent"],
            context="activation gate")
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
        and _is_real_evidence_kind(weekly.get("evidenceKind") or evidence_kind))
    if evidence_is_real and weekly is not None and not weekly_real_summary:
        weekly_evaluated = False
        weekly_passed = False
    weekly_full_pre = bool(
        weekly and weekly_evaluated and weekly_passed
        and weekly.get("verifiedProspectiveEvidence") is True
        and weekly.get("fullEvidencePass") is True
        and weekly.get("partial") is not True
        and weekly.get("verificationRequired") is True
        and weekly.get("gatePolicyVersion") == GATE_POLICY_VERSION
        and weekly.get("gateCriteriaSha256") == FROZEN_GATE_CRITERIA_SHA256
        and weekly_summary_validation.get("realFullPass") is True
        and weekly_summary_validation.get("valid") is True)
    weekly_full = bool(weekly_full_pre and weekly_identity_ok)
    weekly_partial = bool(
        (weekly and weekly.get("partial"))
        or (evidence_is_real and weekly is not None
            and not weekly_real_summary))
    activation_allowed = bool(
        evidence_is_real and development_pass and confirmation_pass
        and holdout_pass is True and weekly_full)
    if not evidence_is_real:
        status = "experimental_blocked_non_real_evidence"
        reason = ("synthetic/fixture/development-only evidence can never activate; "
                  "real matched out-of-fold component distributions, genuine "
                  "untouched confirmation/holdout blocks and independently "
                  "verified prospective weekly Lock-In evidence are required")
    elif not development_pass:
        status = "experimental_failed_development_gate"
        reason = "development gate did not pass on all required cohorts"
    elif not confirmation_pass:
        status = "experimental_failed_confirmation_gate"
        reason = "untouched confirmation gate did not pass on all required cohorts"
    elif holdout_pass is None:
        status = "experimental_pending_untouched_holdout"
        reason = ("real development and confirmation gates passed; the predeclared "
                  "untouched holdout block must still be evaluated and pass before "
                  "activation")
    elif holdout_pass is False:
        status = "experimental_failed_untouched_holdout_gate"
        reason = "final untouched holdout gate did not pass"
    elif not weekly_evaluated:
        if weekly_partial or (weekly and weekly.get("eventsProvided")):
            status = ("experimental_partial_or_unverified_saved_weekly_lockin_evidence")
            reason = ("saved weekly Lock-In events were supplied but none "
                      "satisfied the full independent verification/completion "
                      "contract; partial gate status reported and activation "
                      "stays false")
        else:
            status = "experimental_pending_saved_weekly_lockin_evidence"
            reason = ("saved independently verified prospective weekly Lock-In "
                      "evidence is required for activation (omitting the field "
                      "or requireSavedWeeklyLockIn=False cannot bypass); "
                      "historical threshold proxies are never substituted")
    elif weekly_partial or not weekly_full:
        if weekly_full_pre and not weekly_identity_ok:
            status = "experimental_ineligible_weekly_candidate_identity"
            reason = ("saved weekly Lock-In evidence is for a different "
                      "candidate identity/fit and cannot qualify this release "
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
            status = ("experimental_partial_or_unverified_saved_weekly_lockin_evidence")
            reason = ("saved weekly Lock-In evidence is partial/unverified or does "
                      "not satisfy the B06/B07/B02 verification/completion "
                      "contracts; partial gate status reported explicitly and "
                      "activation remains false until full required evidence passes")
    else:
        status = "passed_real_confirmation_and_holdout_gate_candidate_only"
        reason = ("real development, untouched confirmation, predeclared "
                  "untouched holdout gates and full verified prospective weekly "
                  "Lock-In evidence passed; activation remains an explicit "
                  "release decision and the released default model is unchanged "
                  "by this module")
    gate_disposition_summary = mek.disposition_summary(gate_disposition)
    return {
        "evaluationVersion": ENSEMBLE_VERSION,
        "gatePolicyVersion": GATE_POLICY_VERSION,
        "gateCriteriaSha256": FROZEN_GATE_CRITERIA_SHA256,
        "evidenceKind": str(evidence_kind),
        "diagnosticMode": bool(not evidence_is_real or structural_mode),
        "syntheticOnly": bool(
            gate_disposition_summary["syntheticOnly"] or not evidence_is_real),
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
                }
                for cohort, result in cohorts.items()
            }
            for block, cohorts in blocks.items()
        },
        "developmentGatePass": bool(development_pass),
        "confirmationGatePass": bool(confirmation_pass),
        "untouchedHoldoutGatePass": holdout_pass,
        "weeklyLockInRequired": True,
        "weeklyLockIn": weekly or {
            "status": "pending_no_saved_weekly_lock_in_decisions",
            "evaluated": False, "pending": True, "passed": None,
            "fullEvidencePass": False, "verifiedProspectiveEvidence": False,
            "partial": True, "independenceDefault": True,
        },
        "savedWeeklyLockInGatePass": bool(weekly_full),
        "weeklyLockInFullEvidencePass": bool(weekly_full),
        "weeklyLockInPartial": weekly_partial,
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
        "realConfirmationPending": (not evidence_is_real),
        "untouchedHoldoutPending": holdout_pass is None,
        "prospectiveValidationPending": bool(
            not evidence_is_real or not weekly_full or holdout_pass is None),
    }


def calibration_metadata_payload(
    activation_result, *, thresholds=DEVELOPMENT_THRESHOLDS,
    threshold_provenance=None, threshold_provenance_by_block=None,
    created_utc=None, evidence_kind="unspecified",
):
    """Build compact calibration/Lock-In-odds metadata without raw draws."""
    created = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    blocks_summary = {}
    for block, cohorts in activation_result.get("blocks", {}).items():
        blocks_summary[block] = {}
        for cohort, result in cohorts.items():
            compact_cohort = {key: copy.deepcopy(value)
                              for key, value in result["cohort"].items()
                              if key not in ("pairedOutcomeIds", "excludedCaseIds")}
            compact_cohort["pairedOutcomeIdsRetained"] = False
            blocks_summary[block][cohort] = {
                "gate": {
                    "primaryGatePass": result["primaryGatePass"],
                    "secondaryGatePass": result["secondaryGatePass"],
                    "launchGatePass": result["launchGatePass"],
                    "checks": result["checks"],
                    "secondaryChecks": result["secondaryChecks"],
                },
                "cohort": compact_cohort,
                "fallbackAccounting": result["fallbackAccounting"],
                "comparisons": result["comparisons"],
                "bootstrapWeekBlockCrps": result["bootstrapWeekBlockCrps"],
                "subgroups": result["subgroups"],
                "ensembleLockInOdds": result["ensemble"]["lockInOdds"],
                "baselineLockInOdds": result["baseline"]["lockInOdds"],
                "metrics": {
                    "ensemble": result["ensemble"]["summary"]["metrics"],
                    "baseline": result["baseline"]["summary"]["metrics"],
                    "strictBeatBrierByThresholdEnsemble":
                        result["ensemble"]["summary"]["strictBeatBrierByThreshold"],
                    "strictBeatBrierByThresholdBaseline":
                        result["baseline"]["summary"]["strictBeatBrierByThreshold"],
                    "widths": {
                        "ensemble50": (result["ensemble"]["summary"]["metrics"] or {}).get("width50"),
                        "baseline50": (result["baseline"]["summary"]["metrics"] or {}).get("width50"),
                        "ensemble80": (result["ensemble"]["summary"]["metrics"] or {}).get("width80"),
                        "baseline80": (result["baseline"]["summary"]["metrics"] or {}).get("width80"),
                    },
                },
                "components": result["components"],
                "equalWeightsSummary": result["equalWeights"]["summary"],
            }
    provenance = threshold_provenance or {
        "source": DEVELOPMENT_THRESHOLD_SOURCE["source"],
        "split": "development",
        "sourceSplitNames": DEVELOPMENT_THRESHOLD_SOURCE["sourceSplitNames"],
        "sourceThrough": DEVELOPMENT_THRESHOLD_SOURCE["sourceThrough"],
        "sourceOutcomeCount": DEVELOPMENT_THRESHOLD_SOURCE["sourceOutcomeCount"],
        "quantiles": DEVELOPMENT_THRESHOLD_SOURCE["quantiles"],
        "strictRule": DEVELOPMENT_THRESHOLD_SOURCE["strictRule"],
    }
    block_grids = activation_result.get("thresholdsByBlock") or {
        block: [float(value) for value in thresholds]
        for block in activation_result.get("blocks", {})
    }
    supplied_provenance = threshold_provenance_by_block or {}
    if not isinstance(supplied_provenance, dict):
        raise ValueError("threshold_provenance_by_block must be a mapping")
    provenance_by_block = {}
    for block in block_grids:
        if block in supplied_provenance:
            provenance_by_block[block] = copy.deepcopy(supplied_provenance[block])
        elif block == "development":
            provenance_by_block[block] = copy.deepcopy(provenance)
        else:
            provenance_by_block[block] = {
                "source": "development_threshold_grid_used_by_default",
                "note": ("no block-specific provenance supplied; for genuine future "
                         "evaluation freeze thresholds from played outcomes strictly "
                         "before this block start and record provenance"),
            }
    criteria = frozen_gate_criteria()
    return {
        "calibrationMetadataVersion": CALIBRATION_METADATA_VERSION,
        "ensembleVersion": ENSEMBLE_VERSION,
        "gatePolicyVersion": GATE_POLICY_VERSION,
        "gateCriteriaSha256": FROZEN_GATE_CRITERIA_SHA256,
        "gateCriteria": copy.deepcopy(criteria),
        "correctedSplitManifestVersion": mr.CORRECTED_SPLIT_MANIFEST_VERSION,
        "correctedPredeclarationVersion": mr.CORRECTED_PREDECLARATION_VERSION,
        "historicalDeclarations": mr.historical_predeclaration_reference(),
        "createdUtc": created,
        "evidenceKind": str(evidence_kind),
        "activationStatus": activation_result.get("activationStatus"),
        "activationAllowed": bool(activation_result.get("activationAllowed")),
        "defaultModelUnchanged": True,
        "weeklyLockInRequired": True,
        "weeklyLockIn": mci.strip_weekly_identity_annotations(
            activation_result.get("weeklyLockIn") or {
                "status": "pending_no_saved_weekly_lock_in_decisions",
                "evaluated": False, "pending": True, "passed": None,
                "fullEvidencePass": False,
                "verifiedProspectiveEvidence": False, "partial": True,
            }),
        "savedWeeklyLockInGatePass": activation_result.get(
            "savedWeeklyLockInGatePass"),
        "thresholds": {
            "grid": [float(value) for value in thresholds],
            "byBlock": {block: [float(value) for value in values]
                        for block, values in block_grids.items()},
            "strictRule": "FPTS > threshold (ties do not beat)",
            "frozenGrid": list(criteria["thresholdGrid"]),
            "provenance": provenance,
            "provenanceByBlock": provenance_by_block,
            "futureBlocks": {
                "rule": ("freeze thresholds from verified played outcomes strictly "
                         "before each future block opens; never use evaluation outcomes"),
                "quantiles": [0.5, 0.75, 0.85, 0.9],
                "frozenGrid": list(criteria["thresholdGrid"]),
                "noAlterationWithoutReviewerPredeclaration": True,
            },
        },
        "calibration": blocks_summary,
        "bootstrapSeed": int(activation_result.get("bootstrapSeed", BOOTSTRAP_SEED)),
        "bootstrapReplicates": int(activation_result.get(
            "bootstrapReplicates", BOOTSTRAP_REPLICATES)),
        "subgroupClaimMinimums": {
            "distinctOutcomes": criteria["subgroupMinDistinctOutcomes"],
            "weeks": criteria["subgroupMinWeeks"],
            "smallerCohorts": "descriptive_only",
        },
        "rawPredictiveDrawsRetained": False,
        "note": ("Compact calibration/Lock-In odds metadata only; full empirical "
                 "predictive draws stay in temporary evaluation memory and are "
                 "never written to this artifact."),
    }


def to_json_safe(value):
    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [to_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("metadata cannot contain NaN or infinite floats")
        return float(value)
    return value



def _weekly_summary_candidates(payload):
    """Locate persisted weekly gate summaries for binding validation."""
    candidates = []
    if not isinstance(payload, dict):
        return candidates
    for key in ("weeklyLockIn", "weekly_lock_in_result", "weeklyLockInResult"):
        if isinstance(payload.get(key), dict):
            candidates.append(payload[key])
    for container_key in ("gateReport", "activation", "gate", "gateResult",
                          "activationResult", "calibration"):
        container = payload.get(container_key)
        if isinstance(container, dict):
            for key in ("weeklyLockIn", "weekly_lock_in_result",
                        "weeklyLockInResult"):
                if isinstance(container.get(key), dict):
                    candidates.append(container[key])
    return candidates


def _validate_weekly_metadata_payload(
        payload, *, evidence_kind=None,
        require_summary_for_activation=True):
    """Reject forged/unbound weekly gate pass or activation claims in metadata."""
    from . import weekly_gate as _weekly_gate
    evidence = (payload.get("evidenceKind") if isinstance(payload, dict)
                else None) or evidence_kind
    summaries = _weekly_summary_candidates(payload)
    validated = []
    for summary in summaries:
        validation = _weekly_gate.validate_weekly_gate_summary(
            summary, evidence_kind=evidence)
        validated.append(validation)
    if (require_summary_for_activation
            and isinstance(payload, dict)
            and payload.get("activationAllowed") is True):
        if not any(item.get("realFullPass") is True for item in validated):
            raise ValueError(
                "metadata claims activationAllowed=True without a verified "
                "canonical weekly Lock-In summary binding (C04)")
    return validated


def _sha256_optional_json(value):
    if value in (None, "", [], {}):
        return None
    try:
        return mr.canonical_sha256(value)
    except (TypeError, ValueError):
        return None


def _extract_metadata_case_identity(payload):
    validation = (payload.get("validation")
                  if isinstance(payload.get("validation"), dict) else {})
    identity = (payload.get("identity")
                if isinstance(payload.get("identity"), dict) else {})
    if not identity and isinstance(validation.get("identity"), dict):
        identity = validation["identity"]
    case_manifest = (validation.get("caseManifest")
                     if isinstance(validation.get("caseManifest"), dict) else {})
    split_summary = (validation.get("splitManifest")
                     if isinstance(validation.get("splitManifest"), dict) else {})
    split_manifest = (payload.get("splitManifest")
                      if isinstance(payload.get("splitManifest"), dict) else {})
    case_count = identity.get("caseCount")
    if case_count in (None, ""):
        case_count = case_manifest.get("caseCount")
    return {
        "identitySha256": identity.get("identitySha256"),
        "identityManifestSha256": identity.get("manifestSha256"),
        "joinFields": copy.deepcopy(identity.get("joinFields")),
        "caseCount": case_count,
        "caseManifestVersion": case_manifest.get("caseManifestVersion"),
        "caseManifestSha256": (case_manifest.get("caseManifestSha256")
                               or case_manifest.get("manifestSha256")),
        "caseIdsSha256": case_manifest.get("caseIdsSha256"),
        "casesSha256": case_manifest.get("casesSha256"),
        "membershipSha256": case_manifest.get("membershipSha256"),
        "caseManifestSplitSha256": case_manifest.get("splitManifestSha256"),
        "splitManifestVersion": (
            split_summary.get("splitManifestVersion")
            or split_manifest.get("splitManifestVersion")
            or split_manifest.get("manifestVersion")),
        "splitManifestSha256": (
            split_summary.get("manifestSha256")
            or split_manifest.get("generatedManifestSha256")),
        "splitManifestCanonicalSha256": (
            split_summary.get("canonicalManifestSha256")
            or split_manifest.get("manifestSha256")),
        "predeclarationVersion": split_summary.get("predeclarationVersion"),
        "releaseGatePolicyVersion": split_summary.get(
            "releaseGatePolicyVersion"),
        "releaseGateCriteriaSha256": split_summary.get(
            "releaseGateCriteriaSha256"),
    }


def _extract_metadata_fit_artifact_identity(artifact):
    if not isinstance(artifact, dict) or not artifact:
        return {}
    ledger = (artifact.get("fitLedger")
              if isinstance(artifact.get("fitLedger"), dict) else {})
    fit_manifest = (artifact.get("fitManifest")
                    if isinstance(artifact.get("fitManifest"), dict) else {})
    training_ids = list(
        fit_manifest.get("trainingOutcomeIds")
        or artifact.get("trainingOutcomeIds") or [])
    return {
        "fitManifestSha256": (_sha256_optional_json(fit_manifest)
                              if fit_manifest else None),
        "fitInformationCutoff": (
            fit_manifest.get("fitInformationCutoff")
            or artifact.get("fitInformationCutoff")
            or ledger.get("fitInformationCutoff")),
        "fitLedgerSha256": (artifact.get("fitLedgerSha256")
                            or ledger.get("ledgerSha256")),
        "fitLedgerInputDigest": (artifact.get("fitLedgerInputDigest")
                                 or ledger.get("consumedInputDigest")),
        "fitLedgerVersion": (artifact.get("fitLedgerVersion")
                             or ledger.get("ledgerVersion")),
        "trainingOutcomeIdsSha256": (
            mr.canonical_sha256(sorted(str(item) for item in training_ids))
            if training_ids else None),
        "trainingOutcomeCount": len(training_ids),
        "artifactSha256": mr.canonical_sha256(artifact),
    }


def build_metadata_source_identity(
        payload, *, fit_manifest, training_cutoff, scoring_version,
        scoring_weights, component_ids, evidence_kind, source_versions,
        candidate_id=None, candidate_version=None, feature_version=None):
    """Build the canonical schema/cases/fit/export source identity binding.

    The binding is embedded in saved metadata and recomputed on load.  Stored
    authority flags are never consulted: the exact binding is handed to an
    independent ``source_verifier`` which must resolve the retained package
    source and fit ledgers on its own.
    """
    payload = payload if isinstance(payload, dict) else {}
    validation = (payload.get("validation")
                  if isinstance(payload.get("validation"), dict) else {})
    normalized_weights = {
        str(key): float(value)
        for key, value in sorted(dict(scoring_weights or {}).items())}
    source_versions = dict(source_versions or {})
    candidate_id = str(candidate_id or METADATA_CANDIDATE_ID)
    candidate_version = str(candidate_version or ENSEMBLE_VERSION)
    schema = to_json_safe({
        "weightMetadataVersion": payload.get("weightMetadataVersion"),
        "calibrationMetadataVersion": payload.get(
            "calibrationMetadataVersion"),
        "ensembleVersion": (payload.get("ensembleVersion")
                            or candidate_version),
        "gatePolicyVersion": payload.get("gatePolicyVersion"),
        "gateCriteriaSha256": payload.get("gateCriteriaSha256"),
        "correctedSplitManifestVersion": payload.get(
            "correctedSplitManifestVersion"),
        "correctedPredeclarationVersion": payload.get(
            "correctedPredeclarationVersion"),
        "inputContractVersion": source_versions.get("inputContract"),
        "featureVersion": (source_versions.get("featureVersion")
                           or feature_version),
        "originVersion": source_versions.get("originVersion"),
        "replayVersion": source_versions.get("replayVersion"),
        "scoringVersion": str(scoring_version),
        "scoringWeights": normalized_weights,
        "scoringWeightsSha256": mr.canonical_sha256(normalized_weights),
        "componentIds": [str(cid) for cid in (component_ids or [])],
        "leagueId": payload.get("leagueId") or validation.get("leagueId"),
        "evidenceKind": str(evidence_kind),
        "validationMode": (payload.get("validationMode") or "production"),
        "rawPredictiveDrawsRetained": bool(
            payload.get("rawPredictiveDrawsRetained") is False),
    })
    fit_manifest_safe = (fit_manifest if isinstance(fit_manifest, dict)
                         else {})
    training_ids = list(fit_manifest_safe.get("trainingOutcomeIds") or [])
    weights_payload = (payload.get("weights")
                       if isinstance(payload.get("weights"), dict) else {})
    baseline_component = (
        payload.get("baselineComponentId")
        or validation.get("baselineComponentId")
        or weights_payload.get("baselineComponentId"))
    fit = to_json_safe({
        "trainingCutoff": str(training_cutoff),
        "fitInformationCutoff": fit_manifest_safe.get(
            "fitInformationCutoff"),
        "fitManifestSha256": (_sha256_optional_json(fit_manifest_safe)
                              if fit_manifest_safe else None),
        "maxInputAvailability": fit_manifest_safe.get(
            "maxInputAvailability"),
        "fitType": fit_manifest_safe.get("fitType"),
        "trainingOutcomeIdsSha256": (
            mr.canonical_sha256(sorted(str(item) for item in training_ids))
            if training_ids else None),
        "trainingOutcomeCount": len(training_ids),
        "trainingOutcomeDateRange": copy.deepcopy(
            fit_manifest_safe.get("trainingOutcomeDateRange")),
        "componentIds": [str(cid) for cid in (component_ids or [])],
        "baselineComponentId": baseline_component,
        "weights": _extract_metadata_fit_artifact_identity(
            payload.get("weights")),
        "calibration": _extract_metadata_fit_artifact_identity(
            payload.get("calibration")),
        "componentsSha256": _sha256_optional_json(
            validation.get("components")),
    })
    export = to_json_safe({
        "source": copy.deepcopy(payload.get("source")),
        "sourceVersions": copy.deepcopy(source_versions),
        "producerSourceVersions": (
            copy.deepcopy(payload.get("sourceVersions"))
            if isinstance(payload.get("sourceVersions"), dict) else {}),
        "pipelineVersion": payload.get("pipelineVersion"),
        "evidenceKind": str(evidence_kind),
        "candidateId": candidate_id,
        "candidateVersion": candidate_version,
        "featureVersion": (feature_version
                           or source_versions.get("featureVersion")
                           or mf.FEATURE_VERSION),
        "scoringVersion": str(scoring_version),
    })
    identity = to_json_safe({
        "contractVersion": METADATA_SOURCE_IDENTITY_VERSION,
        "scope": METADATA_SOURCE_IDENTITY_SCOPE,
        "candidateId": candidate_id,
        "candidateVersion": candidate_version,
        "schema": schema,
        "cases": _extract_metadata_case_identity(payload),
        "fit": fit,
        "export": export,
    })
    identity["bindingSha256"] = mr.canonical_sha256({
        key: value for key, value in identity.items()
        if key != "bindingSha256"})
    return identity


def _compact_metadata_source_identity(identity):
    """Return the persisted compact schema/cases/fit/export identity record."""
    identity = identity if isinstance(identity, dict) else {}
    return {
        "contractVersion": identity.get("contractVersion"),
        "scope": identity.get("scope"),
        "candidateId": identity.get("candidateId"),
        "candidateVersion": identity.get("candidateVersion"),
        "schemaSha256": mr.canonical_sha256(identity.get("schema")),
        "casesSha256": mr.canonical_sha256(identity.get("cases")),
        "fitSha256": mr.canonical_sha256(identity.get("fit")),
        "exportSha256": mr.canonical_sha256(identity.get("export")),
        "bindingSha256": identity.get("bindingSha256"),
    }


def _identity_from_saved_manifest(payload, manifest):
    source_versions = (manifest.get("sourceVersions")
                       if isinstance(manifest.get("sourceVersions"), dict)
                       else {})
    fit_manifest = manifest.get("fitManifest")
    payload_weights = payload.get("scoringWeights")
    return build_metadata_source_identity(
        payload,
        fit_manifest=fit_manifest,
        training_cutoff=(manifest.get("trainingCutoff")
                         or payload.get("trainingCutoff")),
        scoring_version=(manifest.get("scoringVersion")
                         or payload.get("scoringVersion")),
        scoring_weights=(payload_weights
                         if isinstance(payload_weights, dict) else {}),
        component_ids=(payload.get("componentIds")
                       if isinstance(payload.get("componentIds"), list)
                       else []),
        evidence_kind=(payload.get("evidenceKind")
                       or source_versions.get("evidenceKind")
                       or "unspecified"),
        source_versions=source_versions,
        candidate_id=manifest.get("candidateId"),
        candidate_version=manifest.get("candidateVersion"),
        feature_version=manifest.get("featureVersion"),
    )


def _metadata_source_identity_mismatch(expected, identity):
    if expected in (None, ""):
        return None
    if isinstance(expected, str):
        if expected == identity.get("bindingSha256"):
            return None
        return (
            f"expected source identity digest {expected!r} disagrees with "
            f"{identity.get('bindingSha256')!r}")
    if not isinstance(expected, dict):
        return (
            "expected_source_identity must be a mapping or sha256 string, "
            f"got {type(expected).__name__}")
    def walk(expected_value, actual_value, path):
        if isinstance(expected_value, dict):
            if not isinstance(actual_value, dict):
                return f"{path or 'sourceIdentity'} must be a mapping"
            for key, value in expected_value.items():
                if key not in actual_value:
                    return (f"{path}.{key} missing" if path
                            else f"{key} missing")
                mismatch = walk(
                    value, actual_value[key],
                    f"{path}.{key}" if path else str(key))
                if mismatch:
                    return mismatch
            return None
        try:
            if mr.canonical_sha256(expected_value) != mr.canonical_sha256(
                    actual_value):
                return f"{path or 'sourceIdentity'} disagrees with expected value"
        except (TypeError, ValueError):
            if expected_value != actual_value:
                return f"{path or 'sourceIdentity'} disagrees with expected value"
        return None
    return walk(expected, identity, "")


def _metadata_authority_blocker_code(disposition):
    codes = list(disposition.get("blockerCodes") or [])
    for code in codes:
        if code not in (mek.STRUCTURAL_ONLY_CODE,):
            return code
    return mek.UNVERIFIED_SOURCE_IDENTITY_CODE


def _validate_metadata_source_consistency(payload, manifest=None):
    """Verify internal source hashes without trusting stored authority flags."""
    def mismatch(detail):
        raise ValueError(
            f"{mek.SOURCE_IDENTITY_MISMATCH_CODE}: ensemble metadata {detail}")

    validation = (payload.get("validation")
                  if isinstance(payload.get("validation"), dict) else {})
    for key in ("weights", "calibration"):
        artifact = payload.get(key)
        if not isinstance(artifact, dict):
            continue
        ledger = artifact.get("fitLedger")
        if isinstance(ledger, dict):
            recorded = ledger.get("ledgerSha256")
            recomputed = mr.canonical_sha256({
                name: value for name, value in ledger.items()
                if name != "ledgerSha256"})
            if recorded in (None, "") or recorded != recomputed:
                mismatch(f"{key} fit ledger digest disagrees with ledger content")
            if (artifact.get("fitLedgerSha256") not in (None, "")
                    and artifact.get("fitLedgerSha256") != recorded):
                mismatch(f"{key} fitLedgerSha256 disagrees with embedded ledger")
            if (artifact.get("fitLedgerInputDigest") not in (None, "")
                    and artifact.get("fitLedgerInputDigest")
                    != ledger.get("consumedInputDigest")):
                mismatch(
                    f"{key} fitLedgerInputDigest disagrees with embedded ledger")
            if (artifact.get("fitLedgerVersion") not in (None, "")
                    and artifact.get("fitLedgerVersion")
                    != ledger.get("ledgerVersion")):
                mismatch(f"{key} fitLedgerVersion disagrees with embedded ledger")
            fit_manifest = artifact.get("fitManifest")
            if (isinstance(fit_manifest, dict)
                    and fit_manifest.get("fitInformationCutoff") not in (None, "")
                    and ledger.get("fitInformationCutoff") not in (None, "")
                    and fit_manifest.get("fitInformationCutoff")
                    != ledger.get("fitInformationCutoff")):
                mismatch(f"{key} fitManifest cutoff disagrees with fit ledger")
        elif artifact.get("fitLedgerSha256") not in (None, ""):
            mismatch(f"{key} fitLedgerSha256 present without embedded fitLedger")
    manifest_fit = (manifest.get("fitManifest")
                    if isinstance(manifest, dict) else None)
    payload_fit = payload.get("fitManifest")
    if isinstance(manifest_fit, dict) and isinstance(payload_fit, dict):
        if mr.canonical_sha256(manifest_fit) != mr.canonical_sha256(payload_fit):
            mismatch("payload fitManifest disagrees with artifact manifest")
    payload_identity = payload.get("identity")
    validation_identity = validation.get("identity")
    if isinstance(payload_identity, dict) and isinstance(
            validation_identity, dict) and payload_identity and validation_identity:
        if mr.canonical_sha256(payload_identity) != mr.canonical_sha256(
                validation_identity):
            mismatch("payload identity disagrees with validation identity")
    case_manifest = validation.get("caseManifest")
    if isinstance(case_manifest, dict) and case_manifest:
        if (isinstance(payload_identity, dict)
                and payload_identity.get("caseCount") not in (None, "")
                and case_manifest.get("caseCount") not in (None, "")):
            try:
                if int(payload_identity["caseCount"]) != int(
                        case_manifest["caseCount"]):
                    mismatch("caseManifest caseCount disagrees with identity")
            except (TypeError, ValueError):
                mismatch("caseManifest caseCount is invalid")
        split_summary = validation.get("splitManifest")
        if (isinstance(split_summary, dict)
                and case_manifest.get("splitManifestSha256") not in (None, "")
                and split_summary.get("manifestSha256") not in (None, "")
                and case_manifest.get("splitManifestSha256")
                != split_summary.get("manifestSha256")):
            mismatch(
                "caseManifest splitManifestSha256 disagrees with split manifest")
    split_manifest = payload.get("splitManifest")
    split_summary = validation.get("splitManifest")
    if isinstance(split_manifest, dict) and isinstance(split_summary, dict):
        if (split_summary.get("manifestSha256") not in (None, "")
                and split_manifest.get("generatedManifestSha256") not in (None, "")
                and split_summary.get("manifestSha256")
                != split_manifest.get("generatedManifestSha256")):
            mismatch(
                "split manifest summary hash disagrees with payload splitManifest")
        if (split_summary.get("canonicalManifestSha256") not in (None, "")
                and split_manifest.get("manifestSha256") not in (None, "")
                and split_summary.get("canonicalManifestSha256")
                != split_manifest.get("manifestSha256")):
            mismatch(
                "split manifest canonical hash disagrees with payload splitManifest")
    if isinstance(manifest, dict):
        if (payload.get("scoringVersion") not in (None, "")
                and manifest.get("scoringVersion") not in (None, "")
                and str(payload.get("scoringVersion"))
                != str(manifest.get("scoringVersion"))):
            mismatch("payload scoringVersion disagrees with artifact manifest")
        if (payload.get("trainingCutoff") not in (None, "")
                and manifest.get("trainingCutoff") not in (None, "")
                and str(payload.get("trainingCutoff"))
                != str(manifest.get("trainingCutoff"))):
            mismatch("payload trainingCutoff disagrees with artifact manifest")


def _metadata_verifier_scope_mismatch(result, identity):
    if not isinstance(result, dict):
        return None
    expected_scope = identity.get("scope")
    for key in ("scope", "verificationScope"):
        value = result.get(key)
        if value not in (None, "") and str(value) != str(expected_scope):
            return (
                f"source verifier {key} {value!r} does not match metadata "
                f"scope {expected_scope!r}")
    for key in ("bindingSha256", "sourceIdentitySha256"):
        value = result.get(key)
        if value not in (None, "") and str(value) != str(
                identity.get("bindingSha256")):
            return (
                f"source verifier {key} disagrees with metadata source "
                "identity digest")
    schema = identity.get("schema") or {}
    fit = identity.get("fit") or {}
    expected_values = {
        "candidateId": identity.get("candidateId"),
        "candidateVersion": identity.get("candidateVersion"),
        "scoringVersion": schema.get("scoringVersion"),
        "scoringWeightsSha256": schema.get("scoringWeightsSha256"),
        "trainingCutoff": fit.get("trainingCutoff"),
    }
    for key, expected in expected_values.items():
        value = result.get(key)
        if value not in (None, "") and str(value) != str(expected):
            return f"source verifier {key} {value!r} disagrees with {expected!r}"
    if result.get("componentIds") is not None:
        if [str(item) for item in (result.get("componentIds") or [])] != [
                str(item) for item in (schema.get("componentIds") or [])]:
            return (
                "source verifier componentIds disagree with metadata source "
                "identity")
    returned_identity = result.get("sourceIdentity")
    if isinstance(returned_identity, dict):
        value = returned_identity.get("bindingSha256")
        if value not in (None, "") and str(value) != str(
                identity.get("bindingSha256")):
            return (
                "source verifier returned sourceIdentity for a different "
                "binding")
        value = returned_identity.get("scope")
        if value not in (None, "") and str(value) != str(expected_scope):
            return (
                "source verifier returned sourceIdentity for a different scope")
    return None


def _wrap_metadata_source_verifier(user_verifier, identity):
    if user_verifier is None:
        return None
    if not callable(user_verifier):
        return user_verifier
    def _wrapper(binding, context=None):
        augmented = (copy.deepcopy(binding) if isinstance(binding, dict)
                     else {"binding": binding})
        schema = identity.get("schema") or {}
        fit = identity.get("fit") or {}
        augmented.update({
            "scope": identity.get("scope"),
            "verificationScope": identity.get("scope"),
            "artifactKind": "ensemble_metadata",
            "candidateId": identity.get("candidateId"),
            "candidateVersion": identity.get("candidateVersion"),
            "sourceIdentity": copy.deepcopy(identity),
            "metadataSourceIdentity": copy.deepcopy(identity),
            "sourceIdentitySha256": identity.get("bindingSha256"),
            "bindingSha256": identity.get("bindingSha256"),
            "scoringVersion": schema.get("scoringVersion"),
            "scoringWeightsSha256": schema.get("scoringWeightsSha256"),
            "componentIds": list(schema.get("componentIds") or []),
            "trainingCutoff": fit.get("trainingCutoff"),
        })
        try:
            try:
                result = user_verifier(augmented, context=context)
            except TypeError:
                result = user_verifier(augmented)
        except Exception:
            raise
        if isinstance(result, dict):
            mismatch = _metadata_verifier_scope_mismatch(result, identity)
            if mismatch is not None:
                return {
                    "verified": False,
                    "verifier": (result.get("verifier")
                                 or getattr(user_verifier, "__name__",
                                            "callable")),
                    "sourceId": result.get("sourceId"),
                    "errors": [mek.SOURCE_IDENTITY_MISMATCH_CODE],
                    "reason": mismatch,
                }
        return result
    try:
        _wrapper.__name__ = getattr(
            user_verifier, "__name__", "source_verifier")
    except (AttributeError, TypeError):
        pass
    return _wrapper


def _normalize_real_metadata_payload(payload, disposition_summary):
    normalized = copy.deepcopy(payload)
    summary = copy.deepcopy(disposition_summary)
    normalized["evidenceKind"] = summary.get("evidenceKind")
    normalized["evidenceDisposition"] = summary
    for key in (
            "syntheticOnly", "notRealEvidence", "fixtureOnly",
            "contractFixtureOnly", "diagnosticOnly",
            "structuralValidationOnly", "authoritativeEligible",
            "realEvidenceBound", "sourceIdentityVerified"):
        normalized[key] = bool(summary.get(key))
    normalized["blockerCodes"] = list(summary.get("blockerCodes") or [])
    normalized["markers"] = list(summary.get("markers") or [])
    if not summary.get("authoritativeEligible"):
        normalized["activationAllowed"] = False
    return normalized


def _weekly_metadata_authority_claims(payload):
    if not isinstance(payload, dict):
        return False
    if payload.get("activationAllowed") is True:
        return True
    if payload.get("savedWeeklyLockInGatePass") is True:
        return True
    if payload.get("weeklyLockInFullEvidencePass") is True:
        return True
    for summary in _weekly_summary_candidates(payload):
        if not isinstance(summary, dict):
            continue
        if (summary.get("fullEvidencePass") is True
                or summary.get("verifiedProspectiveEvidence") is True):
            return True
    return False


def _validate_weekly_candidate_identity_payload(
        payload, *, expected_candidate_identity=None, evidence_kind=None,
        phase="load"):
    """Bind persisted weekly summaries to the metadata candidate identity."""
    from . import weekly_gate as _weekly_gate
    summaries = _weekly_summary_candidates(payload)
    unique = []
    seen = set()
    for summary in summaries:
        if not isinstance(summary, dict):
            continue
        try:
            digest = mci.sha256_canonical(summary)
        except Exception:
            digest = None
        if digest is not None:
            if digest in seen:
                continue
            seen.add(digest)
        unique.append(summary)
    evidence = ((payload.get("evidenceKind") if isinstance(payload, dict) else None)
                or evidence_kind)
    bindings = []
    for summary in unique:
        validation = _weekly_gate.validate_weekly_gate_summary(
            summary, evidence_kind=evidence)
        binding = mci.evaluate_weekly_candidate_binding(
            summary, expected_candidate_identity=expected_candidate_identity,
            evidence_kind=evidence, summary_validation=validation)
        bindings.append(binding)
    if not bindings:
        return []
    all_matched = all(
        binding.get("candidateIdentityMatched") is True
        and binding.get("identityEligibleForRelease") is True
        for binding in bindings)
    mismatch_fields = sorted({
        field for binding in bindings
        for field in (binding.get("mismatchFields") or [])})
    blockers = sorted({
        item for binding in bindings
        for item in (binding.get("blockers") or [])})
    if all_matched:
        status = "matched"
        fit_relation = "same_fit_exact_identity"
    else:
        priority = {
            "mismatch": 0, "resolved_identity_invalid": 1,
            "unresolved_weekly_identity": 2, "expected_identity_invalid": 3,
            "missing_expected_identity": 4,
        }
        nonmatched = [binding for binding in bindings
                      if not binding.get("identityEligibleForRelease")]
        nonmatched.sort(key=lambda item: priority.get(
            item.get("identityStatus"), 5))
        status = nonmatched[0].get("identityStatus")
        fit_relation = nonmatched[0].get("fitRelation")
    prior = any(bool(binding.get("priorFrozenFit")) for binding in bindings)
    compact_records = [
        mci.compact_binding_metadata_record(binding)
        for binding in bindings]
    aggregate = compact_records[0] if len(compact_records) == 1 else {
        "bindingVersion": mci.CANDIDATE_BINDING_CONTRACT_VERSION,
        "identityStatus": status,
        "candidateIdentityMatched": bool(all_matched),
        "identityEligibleForRelease": bool(all_matched),
        "fitRelation": fit_relation,
        "priorFrozenFit": prior,
        "mismatchFields": mismatch_fields,
        "blockers": blockers,
        "bindings": compact_records,
    }
    payload["weeklyCandidateIdentityBinding"] = copy.deepcopy(aggregate)
    payload["weeklyCandidateIdentityMatched"] = bool(all_matched)
    payload["weeklyCandidateIdentityStatus"] = status
    payload["weeklyCandidateIdentityEligibleForRelease"] = bool(all_matched)
    if mismatch_fields:
        payload["weeklyCandidateIdentityMismatchFields"] = mismatch_fields
    if blockers:
        payload["weeklyCandidateIdentityBlockers"] = blockers
    if not all_matched:
        if _weekly_metadata_authority_claims(payload):
            raise ValueError(
                "weekly_candidate_identity_mismatch: metadata "
                f"{phase} cannot claim real weekly/full-evidence gate pass or "
                "activation for a different candidate identity "
                f"(status={status}; mismatchFields={mismatch_fields}; "
                f"blockers={blockers})")
        payload["activationAllowed"] = False
        payload["savedWeeklyLockInGatePass"] = False
        payload["weeklyLockInFullEvidencePass"] = False
    return bindings


def _resolve_metadata_candidate_identity(
        payload, *, scoring_version=None, scoring_weights=None,
        component_ids=None, training_cutoff=None,
        expected_candidate_identity=None, allow_attach=False,
        phase="save"):
    payload_identity, identity_errors = \
        mci.candidate_identity_from_metadata_payload(
            payload, scoring_version=scoring_version,
            scoring_weights=scoring_weights, component_ids=component_ids,
            training_cutoff=training_cutoff)
    if identity_errors:
        raise ValueError(
            "metadata candidate identity inconsistent "
            f"({phase}): {'; '.join(identity_errors)}")
    if expected_candidate_identity is not None:
        try:
            supplied = mci.normalize_candidate_identity(
                expected_candidate_identity,
                label="expected candidate identity")
        except ValueError as error:
            raise ValueError(str(error)) from error
        if payload_identity is not None and mci.canonical_json(
                payload_identity) != mci.canonical_json(supplied):
            raise ValueError(
                "metadata candidateIdentity disagrees with expected "
                "candidate identity")
        if payload_identity is None:
            probe = copy.deepcopy(payload)
            probe["candidateIdentity"] = supplied
            _, probe_errors = mci.candidate_identity_from_metadata_payload(
                probe, scoring_version=scoring_version,
                scoring_weights=scoring_weights, component_ids=component_ids,
                training_cutoff=training_cutoff)
            if probe_errors:
                raise ValueError(
                    "metadata payload disagrees with expected candidate "
                    f"identity ({phase}): {'; '.join(probe_errors)}")
            if not allow_attach:
                raise ValueError(
                    "metadata payload lacks candidateIdentity required by the "
                    "expected candidate identity")
        return supplied
    return payload_identity



def save_ensemble_metadata(
    path, payload, *, scoring_version, scoring_weights, component_ids,
    training_cutoff, evidence_kind="unspecified", created_utc=None,
    source_verifier=None, validation_mode=None, expected_source_identity=None,
    expected_candidate_identity=None,
):
    """Persist compact versioned weight/calibration metadata with hash manifest.

    Production real metadata requires a current independent ``source_verifier``
    result over the exact schema/cases/fit/export source identity binding.
    Stored ``authoritativeEligible``/``sourceIdentityVerified``/
    ``realEvidenceBound`` fields are never accepted as proof.
    """
    created = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = copy.deepcopy(payload)
    if validation_mode not in (None, *mek.VALIDATION_MODES):
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    if (mek.normalize_evidence_kind(evidence_kind) == "unspecified"
            and payload.get("evidenceKind") not in (None, "")):
        evidence_kind = payload.get("evidenceKind")
    _validate_weekly_metadata_payload(
        payload, evidence_kind=(payload.get("evidenceKind") or evidence_kind),
        require_summary_for_activation=False)
    payload_structural = bool(
        payload.get("structuralValidationOnly") is True
        or (isinstance(payload.get("evidenceDisposition"), dict)
            and payload["evidenceDisposition"].get(
                "structuralValidationOnly") is True))
    effective_validation_mode = (
        validation_mode
        or ("contract_fixture" if payload_structural else "production"))
    payload_structural = bool(
        payload_structural
        or effective_validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    payload.setdefault("weightMetadataVersion", WEIGHT_METADATA_VERSION)
    payload.setdefault("calibrationMetadataVersion", CALIBRATION_METADATA_VERSION)
    payload.setdefault("gatePolicyVersion", GATE_POLICY_VERSION)
    payload.setdefault("gateCriteriaSha256", FROZEN_GATE_CRITERIA_SHA256)
    payload.setdefault("gateCriteria", frozen_gate_criteria())
    payload.setdefault(
        "correctedSplitManifestVersion", mr.CORRECTED_SPLIT_MANIFEST_VERSION)
    payload.setdefault(
        "correctedPredeclarationVersion", mr.CORRECTED_PREDECLARATION_VERSION)
    if isinstance(payload.get("calibration"), dict):
        payload["calibration"].setdefault(
            "gatePolicyVersion", GATE_POLICY_VERSION)
        payload["calibration"].setdefault(
            "gateCriteriaSha256", FROZEN_GATE_CRITERIA_SHA256)
    payload.setdefault("createdUtc", created)
    payload["evidenceKind"] = str(evidence_kind)
    payload["validationMode"] = effective_validation_mode
    payload["activationStatus"] = payload.get(
        "activationStatus", "experimental_not_activated")
    payload["defaultModelUnchanged"] = True
    payload["componentIds"] = list(component_ids)
    payload["scoringVersion"] = str(scoring_version)
    payload["scoringWeights"] = {str(k): float(v)
                                 for k, v in dict(scoring_weights).items()}
    payload["rawPredictiveDrawsRetained"] = False
    if replay.is_placeholder_cutoff(training_cutoff):
        raise ValueError(
            f"placeholder ensemble trainingCutoff {training_cutoff!r} is not valid "
            "point-in-time fit evidence")
    cutoff_res = replay.resolve_cutoff(
        training_cutoff, label="ensemble trainingCutoff")
    payload_cutoff = payload.get("trainingCutoff")
    if payload_cutoff in (None, ""):
        payload["trainingCutoff"] = cutoff_res["value"]
    elif replay.normalize_cutoff(payload_cutoff, label="payload trainingCutoff") != cutoff_res["value"]:
        raise ValueError("payload trainingCutoff disagrees with ensemble training_cutoff")
    resolved_metadata_identity = _resolve_metadata_candidate_identity(
        payload, scoring_version=scoring_version,
        scoring_weights=scoring_weights, component_ids=component_ids,
        training_cutoff=cutoff_res["value"],
        expected_candidate_identity=expected_candidate_identity,
        allow_attach=True, phase="save")
    if resolved_metadata_identity is not None:
        if resolved_metadata_identity["scoringVersion"] != str(scoring_version):
            raise ValueError(
                "metadata scoring_version disagrees with candidateIdentity "
                "scoringVersion")
        if mci.canonical_json(mci.normalize_scoring_weights(scoring_weights)) != \
                mci.canonical_json(resolved_metadata_identity["scoringWeights"]):
            raise ValueError(
                "metadata scoring_weights disagree with candidateIdentity "
                "scoringWeights")
        if sorted({str(cid) for cid in component_ids}) != \
                resolved_metadata_identity["componentIds"]:
            raise ValueError(
                "metadata component_ids disagree with candidateIdentity "
                "componentIds")
        if resolved_metadata_identity["fitInformationCutoff"] != \
                cutoff_res["value"]:
            raise ValueError(
                "metadata trainingCutoff disagrees with candidateIdentity "
                "fitInformationCutoff")
        payload["candidateIdentity"] = \
            mci.compact_candidate_identity_reference(
                resolved_metadata_identity)
    _validate_weekly_candidate_identity_payload(
        payload, expected_candidate_identity=resolved_metadata_identity,
        evidence_kind=evidence_kind, phase="save")
    fit_manifest = payload.get("fitManifest")
    if fit_manifest is None:
        weights_payload = payload.get("weights") if isinstance(payload.get("weights"), dict) else {}
        cal_payload = payload.get("calibration") if isinstance(payload.get("calibration"), dict) else {}
        outcome_ids = weights_payload.get("trainingOutcomeIds")
        date_range = None
        final_fit = (weights_payload.get("finalFit")
                     if isinstance(weights_payload.get("finalFit"), dict) else {})
        if final_fit.get("fitTargetDateMin") and final_fit.get("fitTargetDateMax"):
            date_range = {"from": final_fit["fitTargetDateMin"],
                          "to": final_fit["fitTargetDateMax"]}
        calibration_cutoff = (payload.get("calibrationInformationCutoff")
                              or cal_payload.get("calibrationInformationCutoff")
                              or cal_payload.get("informationCutoff"))
        try:
            fit_manifest = mr.make_consumer_fit_manifest(
                model_version=ENSEMBLE_VERSION,
                training_cutoff=cutoff_res["value"],
                training_outcome_ids=outcome_ids,
                training_outcome_date_range=date_range,
                feature_version=mf.FEATURE_VERSION,
                preprocessing_version="ensemble_metadata_preprocessing_1",
                calibration_version=(cal_payload.get("calibrationMetadataVersion")
                                     or "none"),
                calibration_information_cutoff=calibration_cutoff,
                execution_timestamp=created,
                context="ensemble metadata")
        except mr.ConsumerEvidenceError as error:
            raise ValueError(str(error)) from error
        payload["fitManifest"] = fit_manifest
    else:
        try:
            fit_manifest = replay.validate_fit_manifest(
                fit_manifest, context="ensemble metadata fitManifest")
        except ValueError as error:
            raise ValueError(str(error)) from error
        if fit_manifest["fitInformationCutoff"] != cutoff_res["value"]:
            raise ValueError(
                "ensemble metadata fitManifest cutoff disagrees with training_cutoff")
        payload["fitManifest"] = fit_manifest
    payload = to_json_safe(payload)
    _validate_metadata_source_consistency(payload)
    source_versions = {
        "ensemble": ENSEMBLE_VERSION,
        "weightMetadata": WEIGHT_METADATA_VERSION,
        "calibrationMetadata": CALIBRATION_METADATA_VERSION,
        "inputContract": ENSEMBLE_INPUT_CONTRACT_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "replayVersion": mr.REPLAY_VERSION,
        "originVersion": replay.ORIGIN_VERSION,
        "evidenceKind": str(evidence_kind),
    }
    identity = build_metadata_source_identity(
        payload, fit_manifest=fit_manifest,
        training_cutoff=cutoff_res["value"],
        scoring_version=str(scoring_version),
        scoring_weights=payload["scoringWeights"],
        component_ids=payload["componentIds"],
        evidence_kind=str(evidence_kind), source_versions=source_versions,
        candidate_id=METADATA_CANDIDATE_ID,
        candidate_version=ENSEMBLE_VERSION, feature_version=mf.FEATURE_VERSION)
    mismatch = _metadata_source_identity_mismatch(
        expected_source_identity, identity)
    if mismatch is not None:
        raise ValueError(f"{mek.SOURCE_IDENTITY_MISMATCH_CODE}: {mismatch}")
    real_mode = bool(
        mek.is_real_evidence_kind(evidence_kind)
        or mek.is_real_evidence_kind(payload.get("evidenceKind")))
    payload["sourceIdentity"] = (
        copy.deepcopy(identity) if real_mode
        else _compact_metadata_source_identity(identity))
    wrapped_verifier = (
        _wrap_metadata_source_verifier(source_verifier, identity)
        if real_mode else None)
    meta_disposition = mek.inspect_evidence(
        {"payload": payload,
         "sourceVersions": {"evidenceKind": str(evidence_kind)}},
        requested_evidence_kind=evidence_kind,
        context="ensemble metadata save", root_label="metadata",
        validation_mode=effective_validation_mode,
        source_verifier=wrapped_verifier)
    conflict_reason = mek.real_mode_conflict_reason(meta_disposition)
    claims_real = bool(
        real_mode
        or payload.get("activationAllowed") is True
        or payload.get("authoritativeEligible") is True
        or payload.get("realEvidenceBound") is True
        or payload.get("sourceIdentityVerified") is True)
    if real_mode:
        if conflict_reason is not None:
            raise ValueError(
                f"synthetic_real_evidence_conflict: metadata: synthetic/fixture "
                f"evidence cannot claim real evidence ({conflict_reason})")
        if payload_structural or not meta_disposition["authoritativeEligible"]:
            code = _metadata_authority_blocker_code(meta_disposition)
            raise ValueError(
                f"{code}: real metadata requires independently verified "
                "frozen source identity")
    elif conflict_reason is not None and claims_real:
        raise ValueError(
            f"synthetic_real_evidence_conflict: metadata: synthetic/fixture "
            f"evidence cannot claim real evidence ({conflict_reason})")
    meta_disposition_summary = mek.disposition_summary(meta_disposition)
    if meta_disposition_summary["fixtureOnly"] or not mek.is_real_evidence_kind(
            evidence_kind):
        meta_disposition_summary.update({
            "syntheticOnly": bool(
                meta_disposition_summary["syntheticOnly"]
                or meta_disposition_summary["fixtureOnly"]
                or not mek.is_real_evidence_kind(evidence_kind)),
            "notRealEvidence": True,
            "diagnosticOnly": True,
            "authoritativeEligible": False,
            "realEvidenceBound": False,
            "sourceIdentityVerified": False,
            "activationAllowed": False,
        })
        if payload.get("activationAllowed") is True:
            raise ValueError(
                "metadata claims activationAllowed=True on non-real or "
                "fixture-marked evidence")
    payload["evidenceDisposition"] = copy.deepcopy(meta_disposition_summary)
    payload["syntheticOnly"] = bool(meta_disposition_summary["syntheticOnly"])
    payload["notRealEvidence"] = bool(
        meta_disposition_summary["notRealEvidence"])
    payload["fixtureOnly"] = bool(meta_disposition_summary["fixtureOnly"])
    payload["contractFixtureOnly"] = bool(
        meta_disposition_summary["contractFixtureOnly"])
    payload["diagnosticOnly"] = bool(
        meta_disposition_summary["diagnosticOnly"])
    payload["structuralValidationOnly"] = bool(
        meta_disposition_summary["structuralValidationOnly"])
    payload["authoritativeEligible"] = bool(
        meta_disposition_summary["authoritativeEligible"])
    payload["realEvidenceBound"] = bool(
        meta_disposition_summary["realEvidenceBound"])
    payload["sourceIdentityVerified"] = bool(
        meta_disposition_summary["sourceIdentityVerified"])
    payload["blockerCodes"] = list(meta_disposition_summary["blockerCodes"])
    payload["markers"] = list(meta_disposition_summary["markers"])
    payload.setdefault("provenance", {
        "source": "ml_ensemble_metadata",
        "evidenceKind": str(evidence_kind),
        "syntheticOnly": bool(meta_disposition_summary["syntheticOnly"]),
        "diagnosticOnly": bool(meta_disposition_summary["diagnosticOnly"]),
        "contractFixtureOnly": bool(
            meta_disposition_summary["contractFixtureOnly"]),
        "structuralValidationOnly": bool(
            meta_disposition_summary["structuralValidationOnly"]),
    })
    _validate_weekly_metadata_payload(
        payload, evidence_kind=(payload.get("evidenceKind") or evidence_kind))
    safe = to_json_safe(payload)
    return mr.save_artifact(
        path, safe,
        candidate_id=METADATA_CANDIDATE_ID,
        candidate_version=ENSEMBLE_VERSION,
        training_cutoff=cutoff_res["value"],
        fit_manifest=fit_manifest,
        source_versions=source_versions,
        scoring_version=str(scoring_version), arrays=None)


def load_ensemble_metadata(path, *, origin=None, target_date=None, fold=None,
                           evaluation_start=None, evaluated_outcome_ids=None,
                           require_authoritative=False,
                           validation_mode="production",
                           source_verifier=None,
                           expected_source_identity=None,
                           expected_candidate_identity=None):
    """Verify hashes, versions and point-in-time fit evidence of metadata.

    Authoritative access requires an independent ``source_verifier`` capable
    of resolving the exact persisted schema/cases/fit/export source identity.
    Stored authority flags are never treated as verification proof; old
    unbound artifacts are rejected for authority (or downgraded to diagnostic
    when they make no authority claim) while completed diagnostics stay
    readable.
    """
    if validation_mode not in mek.VALIDATION_MODES:
        raise ValueError(f"unsupported validation_mode {validation_mode!r}")
    loaded = mr.load_artifact(
        path, read_only=True, origin=origin, target_date=target_date,
        fold=fold, evaluation_start=evaluation_start,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative)
    payload = loaded["payload"]
    manifest = loaded["manifest"]
    mr.reject_legacy_artifact_contract(
        manifest, context="ensemble metadata")
    _validate_weekly_metadata_payload(
        payload,
        evidence_kind=(payload.get("evidenceKind")
                       or (manifest.get("sourceVersions") or {}).get(
                           "evidenceKind")),
        require_summary_for_activation=False)
    persisted_disposition = (
        payload.get("evidenceDisposition")
        if isinstance(payload.get("evidenceDisposition"), dict) else {})
    claims_authority = bool(
        payload.get("activationAllowed") is True
        or payload.get("authoritativeEligible") is True
        or payload.get("realEvidenceBound") is True
        or payload.get("sourceIdentityVerified") is True
        or persisted_disposition.get("activationAllowed") is True
        or persisted_disposition.get("authoritativeEligible") is True
        or persisted_disposition.get("realEvidenceBound") is True
        or persisted_disposition.get("sourceIdentityVerified") is True)
    claims_real_kind = bool(
        mek.is_real_evidence_kind(payload.get("evidenceKind"))
        or mek.is_real_evidence_kind(
            (manifest.get("sourceVersions") or {}).get("evidenceKind")))
    persisted_identity = payload.get("sourceIdentity")
    source_identity_present = bool(
        isinstance(persisted_identity, dict) and persisted_identity)
    identity = None
    deferred_identity_mismatch = None
    authoritative_mismatch_scope = bool(
        claims_real_kind or claims_authority or require_authoritative)
    if source_identity_present:
        if (persisted_identity.get("contractVersion")
                != METADATA_SOURCE_IDENTITY_VERSION):
            message = (
                f"{mek.SOURCE_IDENTITY_MISMATCH_CODE}: unsupported metadata "
                f"source identity version "
                f"{persisted_identity.get('contractVersion')!r}")
            if authoritative_mismatch_scope:
                raise ValueError(message)
            deferred_identity_mismatch = message
        if persisted_identity.get("scope") != METADATA_SOURCE_IDENTITY_SCOPE:
            message = (
                f"{mek.SOURCE_IDENTITY_MISMATCH_CODE}: metadata source "
                f"identity scope {persisted_identity.get('scope')!r} is not "
                f"{METADATA_SOURCE_IDENTITY_SCOPE!r}")
            if authoritative_mismatch_scope:
                raise ValueError(message)
            deferred_identity_mismatch = deferred_identity_mismatch or message
        _validate_metadata_source_consistency(payload, manifest)
        identity = _identity_from_saved_manifest(payload, manifest)
        expected_persisted = (
            identity if set(persisted_identity) >= {
                "schema", "cases", "fit", "export"}
            else _compact_metadata_source_identity(identity))
        if (mr.canonical_sha256(expected_persisted)
                != mr.canonical_sha256(persisted_identity)):
            message = (
                f"{mek.SOURCE_IDENTITY_MISMATCH_CODE}: ensemble metadata "
                "source identity disagrees with payload/manifest schema, "
                "cases, fit or export")
            if authoritative_mismatch_scope:
                raise ValueError(message)
            deferred_identity_mismatch = deferred_identity_mismatch or message
        mismatch = _metadata_source_identity_mismatch(
            expected_source_identity, identity)
        if mismatch is not None:
            raise ValueError(f"{mek.SOURCE_IDENTITY_MISMATCH_CODE}: {mismatch}")
    elif expected_source_identity not in (None, ""):
        raise ValueError(
            f"{mek.SOURCE_IDENTITY_MISMATCH_CODE}: expected source identity "
            "cannot be satisfied by an old unbound metadata artifact")
    need_verifier = bool(
        source_identity_present and source_verifier is not None
        and (claims_real_kind or claims_authority or require_authoritative))
    wrapped_verifier = (
        _wrap_metadata_source_verifier(source_verifier, identity)
        if need_verifier else None)
    metadata_disposition = mek.inspect_evidence(
        {"payload": payload, "artifactManifest": manifest},
        requested_evidence_kind=payload.get("evidenceKind")
        or manifest.get("sourceVersions", {}).get("evidenceKind")
        or "unspecified",
        context="ensemble metadata load", root_label="metadata",
        validation_mode=validation_mode,
        source_verifier=wrapped_verifier)
    metadata_summary = mek.disposition_summary(metadata_disposition)
    conflict_reason = mek.real_mode_conflict_reason(metadata_disposition)
    if (metadata_summary["fixtureOnly"]
            and (claims_authority or claims_real_kind
                 or require_authoritative)):
        raise ValueError(
            f"synthetic_real_evidence_conflict: metadata: persisted fixture-"
            "marked metadata cannot claim real evidence or activation "
            f"({conflict_reason or metadata_summary['markers'][:6]})")
    if (conflict_reason is not None and validation_mode == "production"
            and not metadata_summary["fixtureOnly"] and claims_real_kind):
        raise ValueError(
            f"synthetic_real_evidence_conflict: metadata: {conflict_reason}")
    if claims_real_kind:
        if not source_identity_present:
            if require_authoritative or claims_authority:
                raise ValueError(
                    f"{mek.UNVERIFIED_SOURCE_IDENTITY_CODE}: old unbound "
                    "ensemble metadata lacks an independently verifiable "
                    "source identity binding")
        elif (require_authoritative or claims_authority) and not (
                metadata_disposition["authoritativeEligible"]
                and metadata_disposition["sourceIdentityVerified"]):
            code = _metadata_authority_blocker_code(metadata_disposition)
            raise ValueError(
                f"{code}: persisted real metadata requires independently "
                "verified source/manifest provenance")
    if require_authoritative and not claims_real_kind:
        if not (metadata_disposition["authoritativeEligible"]
                and metadata_disposition["sourceIdentityVerified"]):
            code = _metadata_authority_blocker_code(metadata_disposition)
            raise ValueError(
                f"{code}: authoritative metadata access requires an "
                "independently verified real source identity")
    if metadata_summary["fixtureOnly"] and claims_authority:
        raise ValueError(
            "metadata fixture-marked evidence cannot claim authority or "
            "activation")
    fit_manifest = manifest.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        raise ValueError("ensemble metadata missing fitManifest")
    if (fit_manifest.get("fitManifestStatus")
            == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
            or replay.is_placeholder_cutoff(fit_manifest.get("fitInformationCutoff"))):
        raise ValueError(
            "placeholder ensemble metadata artifact is rejected for prediction")
    payload_fit = payload.get("fitManifest")
    if payload_fit is not None:
        if not isinstance(payload_fit, dict):
            raise ValueError("ensemble payload fitManifest must be a mapping")
        if (mr.canonical_sha256(payload_fit)
                != mr.canonical_sha256(fit_manifest)):
            raise ValueError("ensemble payload fitManifest disagrees with artifact manifest")
    if payload.get("weightMetadataVersion") != WEIGHT_METADATA_VERSION:
        raise ValueError(
            "unsupported weight metadata version (old/incompatible artifacts "
            f"rejected; requires {WEIGHT_METADATA_VERSION!r})")
    if payload.get("calibrationMetadataVersion") != CALIBRATION_METADATA_VERSION:
        raise ValueError(
            "unsupported calibration metadata version (old/incompatible "
            f"artifacts rejected; requires {CALIBRATION_METADATA_VERSION!r})")
    if payload.get("rawPredictiveDrawsRetained") is not False:
        raise ValueError("metadata must not claim or contain raw predictive draws")
    gate_policy = payload.get("gatePolicyVersion")
    if gate_policy is None:
        calibration_block = payload.get("calibration")
        if isinstance(calibration_block, dict):
            gate_policy = calibration_block.get("gatePolicyVersion")
    if gate_policy != GATE_POLICY_VERSION:
        raise ValueError(
            "unsupported or missing ensemble gate policy version "
            f"{gate_policy!r}; incompatible old artifacts rejected; requires "
            f"{GATE_POLICY_VERSION!r}")
    gate_sha = payload.get("gateCriteriaSha256")
    if gate_sha is None:
        calibration_block = payload.get("calibration")
        if isinstance(calibration_block, dict):
            gate_sha = calibration_block.get("gateCriteriaSha256")
    if gate_sha is not None and gate_sha != FROZEN_GATE_CRITERIA_SHA256:
        raise ValueError(
            "ensemble metadata frozen gate criteria digest disagrees with the "
            "B05 frozen predeclaration")
    if payload.get("activationAllowed") is True and not (
            payload.get("evidenceKind") in REAL_EVIDENCE_KINDS
            or str(payload.get("evidenceKind")).casefold() in REAL_EVIDENCE_KINDS):
        raise ValueError(
            "metadata claims activationAllowed=True on non-real evidence")
    if deferred_identity_mismatch is not None:
        raise ValueError(deferred_identity_mismatch)
    resolved_metadata_identity = _resolve_metadata_candidate_identity(
        payload,
        scoring_version=payload.get("scoringVersion"),
        scoring_weights=payload.get("scoringWeights"),
        component_ids=payload.get("componentIds"),
        training_cutoff=(fit_manifest or {}).get("fitInformationCutoff"),
        expected_candidate_identity=expected_candidate_identity,
        allow_attach=False, phase="load")
    _validate_weekly_candidate_identity_payload(
        payload, expected_candidate_identity=resolved_metadata_identity,
        evidence_kind=payload.get("evidenceKind"), phase="load")
    _validate_weekly_metadata_payload(
        payload, evidence_kind=payload.get("evidenceKind"))
    if resolved_metadata_identity is not None:
        loaded["candidateIdentity"] = copy.deepcopy(
            resolved_metadata_identity)
    loaded["weeklyCandidateIdentityBinding"] = copy.deepcopy(
        payload.get("weeklyCandidateIdentityBinding"))
    if claims_real_kind:
        loaded["payload"] = _normalize_real_metadata_payload(
            payload, metadata_summary)
    loaded["sourceIdentity"] = copy.deepcopy(
        identity if identity is not None else (
            persisted_identity if source_identity_present else None))
    loaded["sourceIdentityVerified"] = bool(
        metadata_summary["sourceIdentityVerified"])
    loaded["authoritativeEligible"] = bool(
        metadata_summary["authoritativeEligible"])
    loaded["realEvidenceBound"] = bool(metadata_summary["realEvidenceBound"])
    loaded["evidenceDisposition"] = copy.deepcopy(metadata_summary)
    return loaded


def save_json_with_sha256(path, payload, *, indent=2):
    """Write compact canonical JSON and a matching .sha256 sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = to_json_safe(payload)
    text = json.dumps(safe, indent=indent, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(str(path) + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8")
    return {"path": str(path), "sha256": digest, "bytes": len(text.encode("utf-8"))}


# ---------------------------------------------------------------------------
# Synthetic fixture builders and self-audit (never real validation evidence)
def canonical_box_line(**overrides):
    """Build a complete canonical 16-field synthetic box line."""
    line = {field: 0 for field in model_module.COUNTS}
    line.update({
        "pts": 12, "fgm": 5, "fga": 10, "fg3m": 1, "fg3a": 3,
        "ftm": 1, "fta": 2, "oreb": 1, "dreb": 4, "ast": 2, "stl": 1,
        "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
    })
    for key, value in overrides.items():
        canonical = model_module.ALIASES.get(key, key)
        if canonical not in line:
            raise ValueError(f"unknown canonical box field: {key!r}")
        line[canonical] = int(value)
    return line


def box_fields_from_lines(lines):
    if not lines:
        raise ValueError("at least one box line is required")
    canonical_lines = []
    for line in lines:
        if not isinstance(line, dict):
            raise ValueError("box line must be a mapping")
        canonical_lines.append({field: int(line[field]) for field in model_module.COUNTS})
    return {field: np.asarray([line[field] for line in canonical_lines], dtype=np.int64)
            for field in model_module.COUNTS}


def make_synthetic_bundle(
    component_id, rows, *, scoring_weights=None, scoring_version=None,
    league_id=None, component_version="synthetic-component-1", component_role=None,
    output_kind=None, bundle_out_of_fold=True, bundle_fold=None,
    bundle_evaluation_split=None, bundle_training_cutoff=None,
    source_versions=None, provenance=None, bundle_fit_manifest=None,
):
    """Create a valid bundle dict from compact synthetic row specifications.

    This is intentionally only a fixture/test builder; real component bundles
    must come from tasks 2, 3 and 7 chronological out-of-fold exports.
    """
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(scoring_weights)
    if model_module.scoring_version(scoring_weights) != scoring_version:
        raise ValueError("scoring_version does not match scoring_weights")
    league_id = str(league_id or mr.PRIMARY_LEAGUE["leagueId"])
    cases = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("synthetic row must be a mapping")
        origin = replay.iso_timestamp(row["origin"])
        target_date = _parse_day(row["targetDate"], "targetDate")
        game_id = str(row["gameId"])
        player_id = str(row["playerId"])
        case_id = replay.case_id(origin, target_date, player_id, game_id)
        outcome_id = mf.outcome_id(target_date, game_id, player_id)
        fold = row.get("fold", bundle_fold)
        fold_spec = _fold_spec(fold, "synthetic fold") if fold is not None else None
        cutoff = row.get("trainingCutoff", bundle_training_cutoff)
        if cutoff in (None, ""):
            if fold_spec is not None:
                cutoff = fold_spec["trainEnd"]
            else:
                cutoff = (date.fromisoformat(target_date)
                          - timedelta(days=1)).isoformat()
        cutoff_value = replay.normalize_cutoff(cutoff, label="trainingCutoff")
        calibration_cutoff = row.get(
            "calibrationCutoff",
            row.get("calibrationTrainingCutoff",
                    row.get("calibrationFitCutoff")))
        calibration_cutoff_value = (
            replay.normalize_cutoff(calibration_cutoff,
                                    label="calibrationCutoff")
            if calibration_cutoff not in (None, "") else None)
        split = row.get("evaluationSplit", row.get("split", bundle_evaluation_split))
        if split is None:
            split = "synthetic_fixture"
        record_status = row.get("status", "usable")
        row_kind = row.get("outputKind", output_kind)
        if row.get("prediction") is not None:
            prediction = copy.deepcopy(row["prediction"])
        elif record_status == "missing":
            prediction = None
        else:
            if row_kind is None:
                row_kind = ("rescoreable_box" if row.get("boxLines") is not None
                            else "score_only")
            if row_kind == "score_only":
                if row.get("scoreDraws") is None:
                    raise ValueError("score_only synthetic row requires scoreDraws")
                if row.get("minutesDraws") is not None:
                    raise ValueError(
                        "score_only synthetic row must not invent minutesDraws")
                prediction = {
                    "candidateId": component_id,
                    "candidateVersion": component_version,
                    "scoringVersion": scoring_version,
                    "scoreDraws": [float(value) for value in row["scoreDraws"]],
                    "outputKind": "score_only",
                }
            elif row_kind == "rescoreable_box":
                lines = row.get("boxLines")
                if lines is None and row.get("boxScoreDraws") is not None:
                    prediction = {
                        "candidateId": component_id,
                        "candidateVersion": component_version,
                        "scoringVersion": scoring_version,
                        "boxScoreDraws": copy.deepcopy(row["boxScoreDraws"]),
                        "outputKind": "rescoreable_box",
                    }
                else:
                    if lines is None:
                        raise ValueError("rescoreable_box synthetic row requires boxLines")
                    fields = box_fields_from_lines(lines)
                    prediction = {
                        "candidateId": component_id,
                        "candidateVersion": component_version,
                        "scoringVersion": scoring_version,
                        "boxScoreDraws": {field: [int(v) for v in values]
                                          for field, values in fields.items()},
                        "outputKind": "rescoreable_box",
                    }
                if row.get("minutesDraws") is not None:
                    prediction["minutesDraws"] = [
                        float(value) for value in row["minutesDraws"]]
            else:
                raise ValueError(f"unsupported synthetic row outputKind: {row_kind!r}")
            prediction.setdefault("status", record_status)
            if row.get("reason") is not None:
                prediction["reason"] = row["reason"]
            if row.get("coverage") is not None:
                prediction["coverage"] = copy.deepcopy(row["coverage"])
            if row.get("seed") is not None:
                prediction["seed"] = int(row["seed"])
            prediction.setdefault("trainingCutoff", cutoff_value)
        coverage = copy.deepcopy(row.get("coverage") or {})
        if row.get("statusOverride") or row.get("officialZeroOverride"):
            coverage["statusOverride"] = True
        outcome_raw = {
            "outcomeId": outcome_id,
            "playedVerified": bool(row.get("playedVerified", True)),
            "status": row.get("outcomeStatus", "played"),
            "disciplineVerified": row.get("disciplineVerified", True),
        }
        if row.get("outcomeLine") is not None:
            outcome_raw["boxScore"] = copy.deepcopy(row["outcomeLine"])
        if row.get("outcomeMinutes") is not None:
            outcome_raw["minutes"] = float(row["outcomeMinutes"])
        if row.get("statusOverride") or row.get("officialZeroOverride"):
            outcome_raw["statusOverride"] = True
        if row.get("actual") is not None:
            outcome_raw["actual"] = float(row["actual"])
        record = {
            "caseId": case_id, "outcomeId": outcome_id,
            "origin": origin, "targetDate": target_date,
            "gameId": game_id, "playerId": player_id,
            "featureVersion": mf.FEATURE_VERSION,
            "originVersion": replay.ORIGIN_VERSION,
            "leagueId": league_id, "scoringVersion": scoring_version,
            "caseWeight": float(row.get("caseWeight", 1.0)),
            "outOfFold": bool(row.get("outOfFold", bundle_out_of_fold)),
            "trainingCutoff": cutoff_value,
            "evaluationSplit": str(split),
            "split": str(split),
            "status": record_status,
            "forecastBasis": row.get("forecastBasis"),
            "coverage": coverage,
            "outcome": outcome_raw,
            "prediction": prediction,
        }
        for key in ("roleBucket", "historyBucket", "leadBucket", "historyGames",
                    "leadHours", "originLeadHours", "originLeadOffsetDays",
                    "starter", "role"):
            if row.get(key) is not None:
                record[key] = row[key]
        if calibration_cutoff_value is not None:
            record["calibrationCutoff"] = calibration_cutoff_value
        if row.get("fitManifest") is not None:
            record["fitManifest"] = copy.deepcopy(row["fitManifest"])
        if fold_spec is not None:
            record["fold"] = fold_spec["fold"]
            record["foldInfo"] = fold_spec
        if row.get("caseId") is not None:
            record["caseId"] = row["caseId"]
        if row.get("outcomeId") is not None:
            record["outcomeId"] = row["outcomeId"]
        cases.append(record)
    bundle = {
        "bundleVersion": BUNDLE_VERSION,
        "componentId": component_id,
        "componentVersion": component_version,
        "componentRole": component_role,
        "leagueId": league_id,
        "scoringVersion": scoring_version,
        "scoringWeights": scoring_weights,
        "featureVersion": mf.FEATURE_VERSION,
        "originVersion": replay.ORIGIN_VERSION,
        "replayVersion": mr.REPLAY_VERSION,
        "outputContractVersion": mr.OUTPUT_CONTRACT_VERSION,
        "outOfFold": bool(bundle_out_of_fold),
        "trainingCutoff": (replay.normalize_cutoff(
            bundle_training_cutoff, label="trainingCutoff")
            if bundle_training_cutoff is not None else None),
        "evaluationSplit": bundle_evaluation_split,
        "sourceVersions": dict(source_versions or {
            "synthetic": SYNTHETIC_FIXTURE_VERSION,
            "component": component_version,
        }),
        "provenance": dict(provenance or {
            "source": "synthetic_fixture_builder",
            "realEvidence": False,
        }),
        "cases": cases,
    }
    if bundle_fold is not None:
        bundle["fold"] = bundle_fold
    if bundle_fit_manifest is not None:
        bundle["fitManifest"] = copy.deepcopy(bundle_fit_manifest)
    return bundle


def build_audit_fixture():
    """Compact synthetic fixture metadata with hand-calculated expectations."""
    return {
        "fixtureVersion": SYNTHETIC_FIXTURE_VERSION,
        "synthetic": True,
        "realEvidence": False,
        "description": ("Tiny deterministic synthetic audit fixture for Part II task 8 "
                        "optimizer, mixture metrics, samplers, fallbacks and metadata; "
                        "never a real model validation dataset"),
        "handMixture": {
            "componentDraws": {"A": [0.0, 10.0], "B": [6.0, 6.0]},
            "mixtureWeights": {"A": 0.5, "B": 0.5},
            "mixtureAtoms": {"0.0": 0.25, "6.0": 0.5, "10.0": 0.25},
            "actual": 5.0,
            "strictThresholds": [5.0, 6.0],
            "strictBeatProbabilities": {"5.0": 0.75, "6.0": 0.25},
            "brierStrict": 0.3125,
            "expectedCrps": 1.125,
            "explicitEqualDrawRepresentation": [0.0, 6.0, 6.0, 10.0],
        },
        "crossingQuantiles": {
            "componentDraws": {"A": [0.0, 0.0, 10.0], "B": [0.0, 10.0, 10.0]},
            "componentMedians": {"A": 0.0, "B": 10.0},
            "equalMixtureMedian": 5.0,
        },
        "fractionalThresholdTie": {
            "draws": [5.0, 5.0, 10.0],
            "threshold": 5.0,
            "strictP": 0.3333333333333333,
            "nonStrictP": 1.0,
            "actualAtTie": 5.0,
            "strictBrier": 0.1111111111111111,
            "strictOutcomeBeaten": False,
        },
        "gridExample": {
            "componentDraws": {"zero_model": [0.0, 0.0], "ten_model": [10.0, 10.0]},
            "actual": 5.0,
            "formula": "CRPS(w) = 5 - 10*w*(1-w), minimum w=0.5 at CRPS=2.5",
            "expectedWeights": {"zero_model": 0.5, "ten_model": 0.5},
            "expectedCrps": 2.5,
            "gridStep": 0.05,
        },
        "weeklyTwoGameExample": {
            "games": ["synthetic_game_1", "synthetic_game_2"],
            "defaultPolicy": "independent_played_game_component_draws",
            "persistencePolicy": "draw component once per path and reopen weekly gate",
            "differentGameSetsRejected": True,
        },
        "predeclaredBlocks": copy.deepcopy(PREDECLARED_BLOCKS),
        "predeclaredGate": copy.deepcopy(PREDECLARED_GATE),
    }


def _check(name, condition, details=None):
    return {"name": name, "pass": bool(condition), "details": details or {}}


def run_fixture_audit():
    """Run the full synthetic audit checklist; returns compact evidence."""
    checks = []
    primary_weights = dict(mr.PRIMARY_WEIGHTS)
    alternate_weights = dict(mr.ALTERNATE_WEIGHTS)
    # 1. Two discrete distributions with hand-computed mixture probabilities/CRPS.
    hand_A = np.array([0.0, 10.0])
    hand_B = np.array([6.0, 6.0])
    hand_weights = {"A": 0.5, "B": 0.5}
    hand_case = {
        "caseId": "synthetic_hand_case", "outcomeId": "synthetic_hand_outcome",
        "actual": 5.0, "officialZeroOverride": False, "caseWeight": 1.0,
        "components": {
            "A": {"available": True, "status": "usable", "scoreDraws": hand_A},
            "B": {"available": True, "status": "usable", "scoreDraws": hand_B},
        },
        "outcomeLine": None,
    }
    hand_metrics = mixture_case_metrics(
        hand_case, hand_weights, thresholds=(5.0, 6.0))["metrics"]
    explicit_crps = mr.empirical_crps([0.0, 6.0, 6.0, 10.0], 5.0)
    checks.append(_check(
        "two_discrete_distributions_hand_mixture",
        abs(hand_metrics["crps"] - 1.125) < 1e-12
        and abs(explicit_crps - 1.125) < 1e-12
        and abs(hand_metrics["strictBeatProbabilities"][5.0] - 0.75) < 1e-12
        and abs(hand_metrics["strictBeatProbabilities"][6.0] - 0.25) < 1e-12
        and abs(hand_metrics["strictBeatBrier"] - 0.3125) < 1e-12,
        {"crps": hand_metrics["crps"], "explicitScipyArrayCrps": explicit_crps,
         "strictBeatProbabilities": {str(k): v for k, v in
                                     hand_metrics["strictBeatProbabilities"].items()},
         "handBrier": hand_metrics["strictBeatBrier"]}))
    # 2. All weight on one model (dominated component).
    dom_A, dom_B = [0.0, 0.0], [10.0, 10.0]
    A_dom = a_terms([dom_A, dom_B], 10.0)
    B_dom = pair_expectation_matrix([dom_A, dom_B])
    dom_sol = optimize_from_ab(A_dom, B_dom, 0.0)
    checks.append(_check(
        "all_weight_on_one_model",
        abs(dom_sol["weights"][0]) < 1e-6 and abs(dom_sol["weights"][1] - 1.0) < 1e-6
        and abs(dom_sol["objective"] - 0.0) < 1e-8,
        {"weights": [float(x) for x in dom_sol["weights"]],
         "objective": dom_sol["objective"], "method": dom_sol["method"]}))
    # 3. Equal weights and dense simplex grid optimization.
    A_grid = a_terms([dom_A, dom_B], 5.0)
    B_grid = pair_expectation_matrix([dom_A, dom_B])
    equal_sol_obj = mean_crps_objective(np.array([0.5, 0.5]), A_grid, B_grid)
    opt_sol = optimize_from_ab(A_grid, B_grid, 0.0)
    grid = simplex_grid(2, step=0.05)
    grid_values = [mean_crps_objective(row, A_grid, B_grid) for row in grid]
    best_grid_index = int(np.argmin(grid_values))
    best_grid_weights = grid[best_grid_index]
    checks.append(_check(
        "equal_weights_and_dense_simplex_grid",
        abs(equal_sol_obj - 2.5) < 1e-10
        and np.max(np.abs(opt_sol["weights"] - np.array([0.5, 0.5]))) < 1e-4
        and abs(opt_sol["objective"] - 2.5) < 1e-6
        and opt_sol["objective"] <= float(np.min(grid_values)) + 1e-8
        and np.max(np.abs(best_grid_weights - np.array([0.5, 0.5]))) < 1e-9,
        {"equalObjective": equal_sol_obj,
         "optimizerWeights": [float(x) for x in opt_sol["weights"]],
         "optimizerObjective": opt_sol["objective"],
         "optimizerMethod": opt_sol["method"],
         "denseGridStep": 0.05, "denseGridRows": int(len(grid)),
         "bestGridWeights": [float(x) for x in best_grid_weights],
         "bestGridObjective": float(np.min(grid_values))}))
    # 4/5. No component available + missing-component renormalization.
    no_comp_prediction = sample_ensemble_case(
        {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
         "gameId": "synthetic_no_comp_game", "playerId": "synthetic_no_comp_player",
         "league": mr.PRIMARY_LEAGUE["leagueId"]},
        {}, {"A": 0.6, "B": 0.4}, ensemble_kind="score_only",
        scoring_weights=primary_weights, draw_count=16, seed=11,
        training_cutoff="2027-01-01")
    missing_prediction = sample_ensemble_case(
        {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
         "gameId": "synthetic_missing_game", "playerId": "synthetic_missing_player",
         "league": mr.PRIMARY_LEAGUE["leagueId"]},
        {"A": make_synthetic_bundle(
            "A", [{"origin": "2027-01-08T12:00:00+00:00",
                   "targetDate": "2027-01-10", "gameId": "synthetic_missing_game",
                   "playerId": "synthetic_missing_player", "actual": 5.0,
                   "scoreDraws": [0.0, 10.0], "trainingCutoff": "2027-01-01"}],
            scoring_weights=primary_weights)["cases"][0]["prediction"]},
        {"A": 0.6, "B": 0.4}, ensemble_kind="score_only",
        scoring_weights=primary_weights, draw_count=24, seed=12,
        training_cutoff="2027-01-01")
    baseline_fallback_weights = {"A": 0.5, "baseline": 0.5}
    baseline_pred = make_synthetic_bundle(
        "baseline", [{"origin": "2027-01-08T12:00:00+00:00",
                      "targetDate": "2027-01-10", "gameId": "synthetic_bf_game",
                      "playerId": "synthetic_bf_player", "actual": 5.0,
                      "scoreDraws": [4.0, 6.0], "trainingCutoff": "2027-01-01"}],
        scoring_weights=primary_weights)["cases"][0]["prediction"]
    bf_prediction = sample_ensemble_case(
        {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
         "gameId": "synthetic_bf_game", "playerId": "synthetic_bf_player",
         "league": mr.PRIMARY_LEAGUE["leagueId"]},
        {"baseline": baseline_pred}, baseline_fallback_weights,
        ensemble_kind="score_only", scoring_weights=primary_weights,
        draw_count=10, seed=13, fallback_policy="baseline_fallback",
        baseline_component_id="baseline", training_cutoff="2027-01-01")
    checks.append(_check(
        "no_component_available",
        no_comp_prediction.get("available") is False
        and no_comp_prediction["scoreDraws"] is None
        and no_comp_prediction["coverage"]["reason"] == "no_component_available",
        {"coverage": no_comp_prediction["coverage"],
         "available": no_comp_prediction.get("available")}))
    checks.append(_check(
        "missing_component_renormalization_and_baseline_fallback",
        missing_prediction.get("available") is True
        and missing_prediction["coverage"]["status"] == "fallback"
        and missing_prediction["coverage"]["renormalized"] is True
        and missing_prediction["coverage"]["reason"] == "missing_component_renormalized"
        and missing_prediction["modelWeights"] == {"A": 1.0}
        and all(value in (0.0, 10.0) for value in missing_prediction["scoreDraws"])
        and bf_prediction["modelWeights"] == {"baseline": 1.0}
        and bf_prediction["coverage"]["reason"] == "missing_component_baseline_fallback"
        and all(value in (4.0, 6.0) for value in bf_prediction["scoreDraws"]),
        {"renormalized": {"weights": missing_prediction["modelWeights"],
                          "coverage": missing_prediction["coverage"]},
         "baselineFallback": {"weights": bf_prediction["modelWeights"],
                              "coverage": bf_prediction["coverage"]}}))
    # 6/coherence. Rescoreable box sampling and direct score-only exclusion.
    box_line_low = canonical_box_line(pts=10, ast=0, fgm=4, fga=8, fg3m=0, fg3a=0,
                                      ftm=2, fta=2)
    box_line_high = canonical_box_line(pts=0, ast=10, fgm=0, fga=0, fg3m=0, fg3a=0,
                                       ftm=0, fta=0)
    box_bundle = make_synthetic_bundle(
        "forest", [{"origin": "2027-01-08T12:00:00+00:00",
                    "targetDate": "2027-01-10", "gameId": "synthetic_box_game",
                    "playerId": "synthetic_box_player", "actual": 5.0,
                    "boxLines": [box_line_low, box_line_high],
                    "trainingCutoff": "2027-01-01"}],
        scoring_weights=primary_weights, output_kind="rescoreable_box")
    box_prediction = box_bundle["cases"][0]["prediction"]
    sampled_primary = sample_ensemble_case(
        {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
         "gameId": "synthetic_box_game", "playerId": "synthetic_box_player",
         "league": mr.PRIMARY_LEAGUE["leagueId"]},
        {"forest": box_prediction}, {"forest": 1.0}, ensemble_kind="rescoreable_box",
        scoring_weights=primary_weights, draw_count=80, seed=14,
        training_cutoff="2027-01-01")
    sampled_alt = sample_ensemble_case(
        {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
         "gameId": "synthetic_box_game", "playerId": "synthetic_box_player",
         "league": mr.ALTERNATE_LEAGUE["leagueId"]},
        {"forest": box_prediction}, {"forest": 1.0}, ensemble_kind="rescoreable_box",
        scoring_weights=alternate_weights, draw_count=80, seed=14,
        training_cutoff="2027-01-01")
    primary_low = model_module.score(box_line_low, primary_weights)
    primary_high = model_module.score(box_line_high, primary_weights)
    alt_low = model_module.score(box_line_low, alternate_weights)
    alt_high = model_module.score(box_line_high, alternate_weights)
    fields = sampled_primary["boxScoreDraws"]
    coherent = all(
        (int(fields["pts"][i]) == 10 and int(fields["ast"][i]) == 0
         and abs(float(sampled_primary["scoreDraws"][i]) - primary_low) < 1e-9)
        or (int(fields["pts"][i]) == 0 and int(fields["ast"][i]) == 10
            and abs(float(sampled_primary["scoreDraws"][i]) - primary_high) < 1e-9)
        for i in range(80))
    score_only_bundle = make_synthetic_bundle(
        "direct", [{"origin": "2027-01-08T12:00:00+00:00",
                    "targetDate": "2027-01-10", "gameId": "synthetic_box_game",
                    "playerId": "synthetic_box_player", "actual": 5.0,
                    "scoreDraws": [primary_low, primary_high],
                    "trainingCutoff": "2027-01-01"}],
        scoring_weights=primary_weights, output_kind="score_only")
    direct_cross_version_rejected = False
    try:
        sample_ensemble_case(
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "synthetic_box_game", "playerId": "synthetic_box_player",
             "league": mr.ALTERNATE_LEAGUE["leagueId"]},
            {"direct": score_only_bundle["cases"][0]["prediction"]},
            {"direct": 1.0}, ensemble_kind="score_only",
            scoring_weights=alternate_weights, draw_count=4, seed=15,
            training_cutoff="2027-01-01")
    except ValueError:
        direct_cross_version_rejected = True
    direct_rescore_rejected = False
    try:
        sample_ensemble_case(
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "synthetic_box_game", "playerId": "synthetic_box_player",
             "league": mr.PRIMARY_LEAGUE["leagueId"]},
            {"direct": score_only_bundle["cases"][0]["prediction"]},
            {"direct": 1.0}, ensemble_kind="rescoreable_box",
            scoring_weights=primary_weights, draw_count=4, seed=16,
            training_cutoff="2027-01-01")
    except ValueError:
        direct_rescore_rejected = True
    score_only_sampled = sample_ensemble_case(
        {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
         "gameId": "synthetic_box_game", "playerId": "synthetic_box_player",
         "league": mr.PRIMARY_LEAGUE["leagueId"]},
        {"direct": score_only_bundle["cases"][0]["prediction"],
         "forest": box_prediction}, {"direct": 0.5, "forest": 0.5},
        ensemble_kind="score_only", scoring_weights=primary_weights,
        draw_count=20, seed=17, training_cutoff="2027-01-01")
    checks.append(_check(
        "different_league_scoring_versions_and_coherent_box_sampling",
        coherent
        and all(
            abs(float(sampled_alt["scoreDraws"][i]) - (
                alt_low if int(sampled_alt["boxScoreDraws"]["pts"][i]) == 10
                else alt_high)) < 1e-9 for i in range(80))
        and direct_cross_version_rejected and direct_rescore_rejected
        and "boxScoreDraws" not in score_only_sampled
        and sampled_primary["scoringVersion"] == mr.PRIMARY_SCORING_VERSION
        and sampled_alt["scoringVersion"] == mr.ALTERNATE_SCORING_VERSION
        and abs(primary_low - alt_low) > 1e-9,
        {"primaryLow": primary_low, "primaryHigh": primary_high,
         "alternateLow": alt_low, "alternateHigh": alt_high,
         "coherentBoxLines": coherent,
         "directCrossScoringVersionRejected": direct_cross_version_rejected,
         "directInRescoreableRejected": direct_rescore_rejected,
         "scoreOnlyNeverExposesBox": "boxScoreDraws" not in score_only_sampled,
         "primaryScoringVersion": sampled_primary["scoringVersion"],
         "alternateScoringVersion": sampled_alt["scoringVersion"]}))
    # 7. Duplicate case IDs and mismatched scoring bundle mix.
    dup_row = {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
               "gameId": "synthetic_dup_game", "playerId": "synthetic_dup_player",
               "actual": 5.0, "scoreDraws": [1.0, 2.0],
               "trainingCutoff": "2027-01-01"}
    dup_bundle = make_synthetic_bundle("dup", [dup_row, copy.deepcopy(dup_row)],
                                       scoring_weights=primary_weights)
    duplicate_rejected = False
    try:
        normalize_component_bundle(dup_bundle)
    except ValueError as error:
        duplicate_rejected = "duplicated caseId" in str(error)
    alt_bundle = make_synthetic_bundle(
        "alt_component", [dup_row], scoring_weights=alternate_weights,
        league_id=mr.ALTERNATE_LEAGUE["leagueId"])
    mixed_versions_rejected = False
    try:
        build_cohort([dup_bundle | {"cases": [dup_bundle["cases"][0]]}, alt_bundle],
                     scoring_weights=primary_weights,
                     scoring_version=mr.PRIMARY_SCORING_VERSION)
    except ValueError as error:
        mixed_versions_rejected = "mixed scoring versions" in str(error)
    checks.append(_check(
        "duplicated_case_ids_and_different_scoring_version_mix",
        duplicate_rejected and mixed_versions_rejected,
        {"duplicateRejected": duplicate_rejected,
         "mixedScoringVersionsRejected": mixed_versions_rejected}))
    # 8. Fit cutoff leakage.
    leakage_checks = {}
    for label, mutator in (
            ("cutoffEqualsTargetDate", lambda r: r.update({"trainingCutoff": r["targetDate"]})),
            ("cutoffAfterTargetDate", lambda r: r.update({"trainingCutoff": "2027-01-11"}))):
        bundle = make_synthetic_bundle(
            "leak", [{"origin": "2027-01-08T12:00:00+00:00",
                      "targetDate": "2027-01-10", "gameId": f"g_{label}",
                      "playerId": "p_leak", "actual": 5.0,
                      "scoreDraws": [0.0, 10.0], "trainingCutoff": "2027-01-01"}],
            scoring_weights=primary_weights)
        mutator(bundle["cases"][0])
        try:
            normalize_component_bundle(bundle)
        except ValueError:
            leakage_checks[label] = True
        else:
            leakage_checks[label] = False
    fold_leak_bundle = make_synthetic_bundle(
        "leak_fold", [{"origin": "2026-03-04T12:00:00+00:00",
                       "targetDate": "2026-03-05", "gameId": "g_fold_leak",
                       "playerId": "p_leak", "actual": 5.0,
                       "scoreDraws": [0.0, 10.0], "fold": 3,
                       "trainingCutoff": "2026-02-26"}],
        scoring_weights=primary_weights)
    fold_record = fold_leak_bundle["cases"][0]
    fold_record.pop("foldInfo", None)
    fold_record["fold"] = 3
    fold_leak_rejected = False
    try:
        normalize_component_bundle(fold_leak_bundle)
    except ValueError as error:
        fold_leak_rejected = "fit cutoff leakage" in str(error)
    fit_boundary_rejected = False
    try:
        validate_fit_cohort_split(
            [{"caseId": "c", "targetDate": "2026-10-01"}],
            before_date="2026-10-01")
    except ValueError:
        fit_boundary_rejected = True
    checks.append(_check(
        "fit_cutoff_leakage",
        all(leakage_checks.values()) and fold_leak_rejected and fit_boundary_rejected,
        {"perCase": leakage_checks, "foldCutoffRejected": fold_leak_rejected,
         "fitCohortBoundaryRejected": fit_boundary_rejected}))
    # 9. Crossing quantile mixtures.
    cross_A = np.array([0.0, 0.0, 10.0])
    cross_B = np.array([0.0, 10.0, 10.0])
    cross_case = {
        "caseId": "synthetic_cross_case", "outcomeId": "synthetic_cross_outcome",
        "actual": 5.0, "officialZeroOverride": False, "caseWeight": 1.0,
        "components": {
            "A": {"available": True, "status": "usable", "scoreDraws": cross_A},
            "B": {"available": True, "status": "usable", "scoreDraws": cross_B},
        },
        "outcomeLine": None,
    }
    cross_metrics = mixture_case_metrics(
        cross_case, {"A": 0.5, "B": 0.5}, thresholds=(0.0, 5.0, 10.0))["metrics"]
    checks.append(_check(
        "crossing_quantile_mixtures",
        np.median(cross_A) == 0.0 and np.median(cross_B) == 10.0
        and abs(cross_metrics["median"] - 5.0) < 1e-12
        and abs(cross_metrics["strictBeatProbabilities"][0.0] - 0.5) < 1e-12,
        {"componentMedians": {"A": float(np.median(cross_A)),
                              "B": float(np.median(cross_B))},
         "mixtureMedian": cross_metrics["median"],
         "mixturePAtoms": cross_metrics["strictBeatProbabilities"]}))
    # 10. Fractional threshold ties and strict > semantics.
    tie_draws = np.array([5.0, 5.0, 10.0])
    strict_probs = mr.threshold_probabilities(tie_draws, [5.0], strict=True)
    non_strict_probs = mr.threshold_probabilities(tie_draws, [5.0], strict=False)
    tie_metrics = mr.case_score_metrics(tie_draws, 5.0, [5.0], strict=True)
    checks.append(_check(
        "fractional_threshold_ties_strict_greater",
        abs(strict_probs[5.0] - 1.0 / 3.0) < 1e-12
        and abs(non_strict_probs[5.0] - 1.0) < 1e-12
        and abs(tie_metrics["strictBeatBrier"]
                - (1.0 / 3.0) ** 2) < 1e-12
        and hand_metrics["strictBeatProbabilities"][6.0] == 0.25,
        {"draws": [5.0, 5.0, 10.0], "threshold": 5.0,
         "strictP": strict_probs[5.0], "nonStrictP": non_strict_probs[5.0],
         "actualAtTie": 5.0, "strictOutcomeBeaten": False,
         "strictBrier": tie_metrics["strictBeatBrier"]}))
    # 11/12. Official zero and two-game weekly comparisons.
    override_origin = "2027-01-09T12:00:00+00:00"
    override_pred = make_synthetic_bundle(
        "baseline", [{"origin": override_origin, "targetDate": "2027-01-11",
                      "gameId": "synthetic_zero_game", "playerId": "synthetic_zero_player",
                      "actual": None, "statusOverride": True,
                      "scoreDraws": [1.0, 2.0], "trainingCutoff": "2027-01-01"}],
        scoring_weights=primary_weights)
    override_cohort = build_cohort(
        [override_pred], scoring_weights=primary_weights,
        scoring_version=mr.PRIMARY_SCORING_VERSION,
        ensemble_kind="score_only", min_draw_count=1)
    override_case = override_cohort["eligibleCases"][0]
    override_sample = sample_ensemble_case(
        override_case, {"baseline": override_pred["cases"][0]["prediction"]},
        {"baseline": 1.0}, ensemble_kind="score_only",
        scoring_weights=primary_weights, draw_count=8, seed=21,
        training_cutoff="2027-01-01")
    override_metrics = mixture_case_metrics(
        override_case, {"baseline": 1.0}, thresholds=(5.0, 10.0))["metrics"]
    # Two-game weekly path: game 1 official zero, game 2 ordinary played game.
    game2_origin = "2027-01-12T12:00:00+00:00"
    game2_bundle = make_synthetic_bundle(
        "baseline", [{"origin": game2_origin, "targetDate": "2027-01-14",
                      "gameId": "synthetic_weekly_game_2",
                      "playerId": "synthetic_zero_player", "actual": 5.0,
                      "scoreDraws": [4.0, 6.0], "trainingCutoff": "2027-01-01"}],
        scoring_weights=primary_weights)
    weekly_cases = {
        "synthetic_zero_game": {
            "case": {"caseId": override_case["caseId"],
                     "origin": override_case["origin"],
                     "targetDate": override_case["targetDate"],
                     "gameId": override_case["gameId"],
                     "playerId": override_case["playerId"],
                     "featureVersion": mf.FEATURE_VERSION,
                     "league": mr.PRIMARY_LEAGUE["leagueId"],
                     "coverage": {"statusOverride": True},
                     "seed": 22},
            "predictions": {"baseline": override_pred["cases"][0]["prediction"]},
        },
        "synthetic_weekly_game_2": {
            "case": {"caseId": replay.case_id(game2_origin, "2027-01-14",
                                               "synthetic_zero_player",
                                               "synthetic_weekly_game_2"),
                     "origin": game2_origin, "targetDate": "2027-01-14",
                     "gameId": "synthetic_weekly_game_2",
                     "playerId": "synthetic_zero_player",
                     "featureVersion": mf.FEATURE_VERSION,
                     "league": mr.PRIMARY_LEAGUE["leagueId"], "seed": 23},
            "predictions": {"baseline": game2_bundle["cases"][0]["prediction"]},
        },
    }
    weekly_default = sample_weekly_path(
        weekly_cases, {"baseline": 1.0}, ensemble_kind="score_only",
        scoring_weights=primary_weights, draw_count=12, seed=24,
        training_cutoff="2027-01-01")
    weekly_persist = sample_weekly_path(
        weekly_cases, {"baseline": 1.0}, ensemble_kind="score_only",
        scoring_weights=primary_weights, draw_count=12, seed=24,
        component_persistence=True, training_cutoff="2027-01-01")
    game2_draws = weekly_default["perGame"]["synthetic_weekly_game_2"]["scoreDraws"]
    different_sets_rejected = False
    try:
        compare_weekly_game_sets(["synthetic_zero_game", "synthetic_weekly_game_2"],
                                 ["synthetic_zero_game"])
    except ValueError:
        different_sets_rejected = True
    checks.append(_check(
        "official_zero_and_two_game_weekly_comparisons",
        override_case["officialZeroOverride"] is True
        and override_case["actual"] == 0.0
        and override_sample["forecastBasis"] == "official_status_zero"
        and np.all(override_sample["scoreDraws"] == 0.0)
        and override_metrics["crps"] == 0.0
        and override_metrics["coverage50"] == 1.0
        and override_metrics["coverage80"] == 1.0
        and weekly_default["weeklyGate"]["defaultPolicy"]
        == "independent_played_game_component_draws"
        and weekly_default["componentPersistence"] is False
        and weekly_default["weeklyGate"]["reopenRequired"] is False
        and np.allclose(weekly_default["pathScoreDraws"], game2_draws)
        and np.all(weekly_default["perGame"]["synthetic_zero_game"]["scoreDraws"] == 0.0)
        and weekly_persist["componentPersistence"] is True
        and weekly_persist["weeklyGate"]["reopenRequired"] is True
        and compare_weekly_game_sets(["g1", "g2"], ["g2", "g1"]) == ["g1", "g2"]
        and different_sets_rejected,
        {"officialZero": {"actual": override_case["actual"],
                          "crps": override_metrics["crps"],
                          "coverage50": override_metrics["coverage50"],
                          "coverage80": override_metrics["coverage80"]},
         "weeklyDefault": {
             "policy": weekly_default["weeklyGate"]["defaultPolicy"],
             "pathEqualsPlayedGamePlusZero": bool(
                 np.allclose(weekly_default["pathScoreDraws"], game2_draws))},
         "weeklyPersistence": weekly_persist["weeklyGate"],
         "differentGameSetsRejected": different_sets_rejected}))
    # 13. Versioned metadata round-trip, tamper check and compactness.
    with __import__("tempfile").TemporaryDirectory(prefix="p2-t8-metadata-audit-") as tmp:
        fit_like = {
            "weights": {"baseline": 0.5, "forest": 0.5},
            "lambdaScale": 4.2, "evidenceKind": "synthetic_fixture",
            "activationStatus": "experimental_not_activated",
            "componentIds": ["baseline", "forest"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        }
        calibration_like = calibration_metadata_payload(
            {"blocks": {}, "activationStatus": "experimental_not_activated",
             "activationAllowed": False},
            thresholds=DEVELOPMENT_THRESHOLDS, evidence_kind="synthetic_fixture")
        metadata_payload = {"weights": fit_like, "calibration": calibration_like,
                            "activationStatus": "experimental_not_activated"}
        metadata_path = Path(tmp) / "ensemble_metadata"
        manifest = save_ensemble_metadata(
            metadata_path, metadata_payload,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=primary_weights,
            component_ids=["baseline", "forest"],
            training_cutoff="2026-04-30", evidence_kind="synthetic_fixture")
        loaded = load_ensemble_metadata(metadata_path)
        payload_bytes = (metadata_path / "payload.json").read_bytes()
        compact = len(payload_bytes) < 100000 and b"scoreDraws" not in payload_bytes
        tamper_detected = False
        payload_file = metadata_path / "payload.json"
        original = payload_file.read_bytes()
        payload_file.write_bytes(original.replace(b"0.5", b"0.6", 1))
        try:
            load_ensemble_metadata(metadata_path)
        except ValueError:
            tamper_detected = True
        finally:
            payload_file.write_bytes(original)
        metadata_ok = (
            manifest["files"]["payload.json"]
            == hashlib.sha256(original).hexdigest()
            and loaded["payload"]["weights"]["evidenceKind"] == "synthetic_fixture"
            and loaded["payload"]["calibration"]["rawPredictiveDrawsRetained"] is False
            and compact and tamper_detected)
        metadata_details = {
            "manifestSha256": manifest["manifestSha256"],
            "payloadSha256": manifest["files"]["payload.json"],
            "payloadBytes": len(payload_bytes),
            "compactNoRawDraws": compact,
            "tamperDetected": tamper_detected,
        }
    checks.append(_check("versioned_weight_and_calibration_metadata", metadata_ok,
                         metadata_details))
    # 14. Activation gate never activates on synthetic evidence; default unchanged.
    synthetic_activation = evaluate_activation_candidate(
        [], [], {"baseline": 0.5, "forest": 0.5},
        component_ids=["baseline", "forest"],
        baseline_component_id="baseline",
        evidence_kind="synthetic_fixture")
    checks.append(_check(
        "default_remains_released_model_on_synthetic_or_failed_gate",
        synthetic_activation["activationAllowed"] is False
        and synthetic_activation["defaultModelUnchanged"] is True
        and synthetic_activation["activationStatus"]
        == "experimental_blocked_non_real_evidence"
        and model_module.VERSION == "quarter-role-closing-6",
        {"activationAllowed": synthetic_activation["activationAllowed"],
         "activationStatus": synthetic_activation["activationStatus"],
         "defaultModelUnchanged": synthetic_activation["defaultModelUnchanged"],
         "releasedModelVersion": model_module.VERSION}))
    return {
        "auditVersion": SYNTHETIC_FIXTURE_VERSION,
        "evidenceKind": "synthetic_fixture",
        "realEvidence": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "allPassed": all(check["pass"] for check in checks),
        "checkCount": len(checks),
        "passedCount": sum(1 for check in checks if check["pass"]),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Cohort package pipeline and additive experimental CLI helpers
def _normalize_scoring_selection(value):
    if value in (None, ""):
        return None
    text = str(value).casefold()
    if text in ("primary", "alternate", "minute", "minute_weighted"):
        return dict(mr.canonical_league_for_scoring_label(text)["weights"])
    raise ValueError(
        "scoring selection must be 'primary', 'alternate', 'minute' or "
        "'minute_weighted'")


def run_package_pipeline(
    package, *, ensemble_kind=None, scoring_weights=None, scoring_version=None,
    league_id=None, baseline_component_id=None, fallback_policy=None,
    earlier_fold_numbers=None, development_split=None, confirmation_split=None,
    holdout_split=None, evidence_kind=None, optimizer_method="slsqp",
    bootstrap_replicates=BOOTSTRAP_REPLICATES, bootstrap_seed=BOOTSTRAP_SEED,
    metadata_output=None, thresholds=DEVELOPMENT_THRESHOLDS,
    block_thresholds=None, threshold_provenance_by_block=None,
    lambda_multipliers=LAMBDA_MULTIPLIERS, created_utc=None,
    validation_mode="production", source_verifier=None,
    candidate_id=None, candidate_version=None, expected_candidate_identity=None,
    weekly_lock_in_events=None,
):
    """Run fit -> confirmation gate -> compact metadata on a bundle package.

    The package format is::

        {
          "componentIds": [...],                # optional declaration
          "components": [bundle, ...] | {id: bundle},
          "scoringVersion": ..., "scoringWeights": {...}, "leagueId": ...,
          "ensembleKind": "score_only" | "rescoreable_box",
          "baselineComponentId": "released_baseline",
          "evidenceKind": "unspecified" | "synthetic_fixture" | "real",
          "earlierFoldNumbers": [1, 2, 3, 4],
          "splits": {"development": "development", "confirmation": "confirmation",
                     "untouchedHoldout": "untouched_holdout"}
        }

    Each bundle is the versioned chronological out-of-fold component bundle
    accepted by :func:`normalize_component_bundle`.  Real activation remains
    impossible unless the package explicitly declares real evidence AND every
    predeclared gate passes on a genuine untouched confirmation block.

    A10b corrected path: A10a-format packages, manifests and real evidence
    are strictly validated through ``ml_ensemble_evidence`` (canonical joins,
    per-case cutoff/OOF, representation, outcome evidence) before any fit or
    evaluation.  Legacy synthetic unit-test packages without A10a markers
    retain the pre-existing path for backwards compatibility.
    """
    from . import ml_ensemble_a10b as _a10b
    if _a10b.should_handle_package(
            package, ensemble_kind=ensemble_kind, evidence_kind=evidence_kind):
        return _a10b.run_package_pipeline(
            package,
            ensemble_kind=ensemble_kind,
            scoring_weights=scoring_weights,
            scoring_version=scoring_version,
            league_id=league_id,
            baseline_component_id=baseline_component_id,
            fallback_policy=fallback_policy,
            earlier_fold_numbers=earlier_fold_numbers,
            development_split=development_split,
            confirmation_split=confirmation_split,
            holdout_split=holdout_split,
            evidence_kind=evidence_kind,
            optimizer_method=optimizer_method,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed,
            metadata_output=metadata_output,
            thresholds=thresholds,
            block_thresholds=block_thresholds,
            threshold_provenance_by_block=threshold_provenance_by_block,
            lambda_multipliers=lambda_multipliers,
            created_utc=created_utc,
            validation_mode=validation_mode,
            source_verifier=source_verifier,
            candidate_id=candidate_id, candidate_version=candidate_version,
            expected_candidate_identity=expected_candidate_identity,
            weekly_lock_in_events=weekly_lock_in_events)
    if isinstance(package, dict):
        legacy_evidence = evidence_kind or package.get("evidenceKind") or ""
        if mek.is_real_evidence_kind(legacy_evidence):
            legacy_min_draws = package.get("minDrawCount")
            real_min = int(PREDECLARED_GATE["realEvidenceMinDrawsPerComponent"])
            # Preserve the historical explicit below-minimum draw-count error
            # for legacy synthetic packages; otherwise fail closed and require
            # the strict A10a-validated package path for real evidence.
            if legacy_min_draws is None or int(legacy_min_draws) >= real_min:
                raise ValueError(
                    "real evidence requires an A10a-validated ensemble package "
                    "(canonical joins, per-case fit manifests and outcome "
                    "evidence) passed through the corrected pipeline")
    if not isinstance(package, dict):
        raise ValueError("execution package must be a mapping")
    bundles = package.get("components")
    if bundles is None:
        bundles = package.get("bundles")
    if not bundles:
        raise ValueError("execution package requires components/bundles")
    kind = ensemble_kind or package.get("ensembleKind") or "score_only"
    if kind not in ENSEMBLE_KINDS:
        raise ValueError(f"unsupported ensembleKind: {kind!r}")
    if scoring_weights is None:
        scoring_weights = package.get("scoringWeights")
    if scoring_weights is None and package.get("scoring") is not None:
        scoring_weights = _normalize_scoring_selection(package.get("scoring"))
    if scoring_version is None:
        scoring_version = package.get("scoringVersion")
    if league_id is None:
        league_id = package.get("leagueId")
    baseline_id = (baseline_component_id or package.get("baselineComponentId")
                   or DEFAULT_BASELINE_COMPONENT)
    fallback = (fallback_policy or package.get("fallbackPolicy")
                or PREDECLARED_GATE["fallbackPolicy"]["default"])
    if fallback not in FALLBACK_POLICIES:
        raise ValueError(f"unknown fallback policy: {fallback!r}")
    evidence = (evidence_kind or package.get("evidenceKind") or "unspecified")
    evidence_is_real = mek.is_real_evidence_kind(evidence)
    if "requireSavedWeeklyLockIn" in package and package.get(
            "requireSavedWeeklyLockIn") is not True:
        raise ValueError(
            "frozen release gate requires saved weekly Lock-In evidence; "
            "requireSavedWeeklyLockIn=False cannot bypass the gate")
    min_draw_count = package.get("minDrawCount")
    if min_draw_count in (None, ""):
        min_draw_count = (int(PREDECLARED_GATE["realEvidenceMinDrawsPerComponent"])
                          if evidence_is_real else 1)
    else:
        min_draw_count = int(min_draw_count)
        if (evidence_is_real
                and min_draw_count < int(PREDECLARED_GATE[
                    "realEvidenceMinDrawsPerComponent"])):
            raise ValueError(
                "real evidence requires at least "
                f"{PREDECLARED_GATE['realEvidenceMinDrawsPerComponent']} draws per "
                f"component case (got minDrawCount={min_draw_count})")
    if min_draw_count < 1:
        raise ValueError("minDrawCount must be positive")
    legacy_disposition = mek.inspect_evidence(
        package, requested_evidence_kind=evidence,
        context="legacy ensemble pipeline", root_label="package",
        validation_mode=validation_mode, source_verifier=source_verifier)
    if evidence_is_real and validation_mode != mek.CONTRACT_FIXTURE_VALIDATION_MODE:
        conflict_reason = mek.real_mode_conflict_reason(legacy_disposition)
        if conflict_reason is not None:
            raise ValueError(
                f"synthetic_real_evidence_conflict: synthetic/fixture package "
                f"cannot claim real evidence ({conflict_reason})")
        if not legacy_disposition["authoritativeEligible"]:
            codes = list(legacy_disposition.get("blockerCodes") or [
                mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
            raise ValueError(f"{codes[0]}: real evidence requires independently "
                             "verified frozen source identity")
    if validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE:
        evidence_is_real = False
        evidence = legacy_disposition["evidenceKind"]
    elif not evidence_is_real and legacy_disposition["fixtureOnly"]:
        evidence = legacy_disposition["evidenceKind"]
    if evidence_is_real:
        legacy_grids = _normalize_block_thresholds(
            thresholds, package.get("blockThresholds",
                                    package.get("thresholdsByBlock")))
        validate_real_gate_parameters(
            evidence_kind=evidence,
            bootstrap_replicates=int(bootstrap_replicates),
            bootstrap_seed=int(bootstrap_seed),
            grids=legacy_grids, thresholds=thresholds,
            min_draw_count=min_draw_count,
            context="legacy ensemble package pipeline")
        if [float(item) for item in lambda_multipliers] != [
                float(item) for item in LAMBDA_MULTIPLIERS]:
            raise ValueError(
                "real release gate requires frozen lambdaMultipiers "
                f"{list(LAMBDA_MULTIPLIERS)}")
    cohort = build_cohort(
        bundles, scoring_weights=scoring_weights, scoring_version=scoring_version,
        league_id=league_id, ensemble_kind=kind,
        baseline_component_id=baseline_id,
        min_draw_count=min_draw_count)
    if evidence_is_real:
        validate_real_draw_counts(
            cohort["cases"], minimum=min_draw_count, ensemble_kind=kind,
            context="legacy ensemble package pipeline")
    component_ids = list(cohort["componentIds"])
    if baseline_id not in component_ids:
        raise ValueError(
            f"baseline component {baseline_id!r} is not present in the package")
    fold_numbers = earlier_fold_numbers
    if fold_numbers is None:
        fold_numbers = package.get("earlierFoldNumbers", [1, 2, 3, 4])
    fold_numbers = [int(item) for item in fold_numbers]
    earlier_folds = {}
    for fold_number in fold_numbers:
        fold_cases = [case for case in cohort["cases"]
                      if case.get("fold") is not None
                      and int(case["fold"]) == int(fold_number)]
        if not fold_cases:
            raise ValueError(
                f"package has no cases for earlier fit fold {fold_number}")
        earlier_folds[int(fold_number)] = fold_cases
    split_config = package.get("splits") if isinstance(package.get("splits"), dict) else {}
    dev_split = development_split or split_config.get("development") or \
        package.get("developmentSplit") or "development"
    conf_split = confirmation_split or split_config.get("confirmation") or \
        package.get("confirmationSplit") or "confirmation"
    hold_split = holdout_split or split_config.get("untouchedHoldout") or \
        package.get("holdoutSplit") or "untouched_holdout"
    development_cases = [case for case in cohort["cases"]
                         if case["split"] == dev_split]
    if not development_cases:
        raise ValueError(
            f"package has no development-split cases ({dev_split!r}) for lambda scale")
    confirmation_cases = [case for case in cohort["cases"]
                          if case["split"] == conf_split]
    holdout_cases = [case for case in cohort["cases"]
                     if case["split"] == hold_split]
    resolved_block_thresholds = (
        block_thresholds if block_thresholds is not None
        else package.get("blockThresholds", package.get("thresholdsByBlock")))
    resolved_provenance_by_block = (
        threshold_provenance_by_block if threshold_provenance_by_block is not None
        else package.get("thresholdProvenanceByBlock"))
    created = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fit = fit_ensemble_weights(
        earlier_folds, component_ids=component_ids,
        scoring_weights=cohort["scoringWeights"],
        scoring_version=cohort["scoringVersion"], league_id=cohort["leagueId"],
        ensemble_kind=kind, baseline_component_id=baseline_id,
        development_cases_for_scale=development_cases,
        lambda_multipliers=lambda_multipliers,
        optimizer_method=optimizer_method, evidence_kind=evidence,
        created_utc=created, validation_mode=validation_mode,
        source_verifier=source_verifier, package=package)
    # D04c: derive the canonical candidate identity from the exact same
    # legacy fit/calibration/scoring configuration before evaluating weekly
    # evidence, so the weekly gate cannot qualify a different fit/arm.
    resolved_grids = _normalize_block_thresholds(
        thresholds, resolved_block_thresholds)
    legacy_default_provenance = {
        "source": DEVELOPMENT_THRESHOLD_SOURCE["source"],
        "split": "development",
        "sourceSplitNames": DEVELOPMENT_THRESHOLD_SOURCE["sourceSplitNames"],
        "sourceThrough": DEVELOPMENT_THRESHOLD_SOURCE["sourceThrough"],
        "sourceOutcomeCount": DEVELOPMENT_THRESHOLD_SOURCE["sourceOutcomeCount"],
        "quantiles": DEVELOPMENT_THRESHOLD_SOURCE["quantiles"],
        "strictRule": DEVELOPMENT_THRESHOLD_SOURCE["strictRule"],
    }
    evaluated_blocks = ["development", "confirmation"]
    if holdout_cases:
        evaluated_blocks.append("untouchedHoldout")
    supplied_legacy_provenance = resolved_provenance_by_block or {}
    legacy_provenance_by_block = {}
    for block_name in evaluated_blocks:
        if (isinstance(supplied_legacy_provenance, Mapping)
                and block_name in supplied_legacy_provenance):
            legacy_provenance_by_block[block_name] = copy.deepcopy(
                supplied_legacy_provenance[block_name])
        elif block_name == "development":
            legacy_provenance_by_block[block_name] = copy.deepcopy(
                legacy_default_provenance)
        else:
            legacy_provenance_by_block[block_name] = {
                "source": "development_threshold_grid_used_by_default",
                "note": ("no block-specific provenance supplied; for genuine "
                         "future evaluation freeze thresholds from played "
                         "outcomes strictly before this block start and record "
                         "provenance"),
            }
    legacy_calibration_mapping = {
        "calibrationMetadataVersion": CALIBRATION_METADATA_VERSION,
        "thresholds": {
            "grid": [float(value) for value in thresholds],
            "byBlock": {
                block_name: [float(value) for value in resolved_grids[block_name]]
                for block_name in evaluated_blocks},
        },
        "thresholdProvenanceByBlock": legacy_provenance_by_block,
    }
    resolved_candidate_id = (
        str(candidate_id).strip() if candidate_id not in (None, "") else
        str(package.get("candidateId")).strip()
        if package.get("candidateId") not in (None, "") else
        "part2-task8_distribution_ensemble")
    resolved_candidate_version = (
        str(candidate_version).strip() if candidate_version not in (None, "")
        else str(package.get("candidateVersion")).strip()
        if package.get("candidateVersion") not in (None, "") else
        str(ENSEMBLE_VERSION))
    legacy_fit_cutoff = (fit.get("fitInformationCutoff")
                         or fit.get("trainingCutoff")
                         or fit["finalFit"]["fitTrainingCutoffMax"])
    derived_candidate_identity = mci.candidate_identity_from_legacy_fit(
        cohort, fit, legacy_calibration_mapping,
        candidate_id=resolved_candidate_id,
        candidate_version=resolved_candidate_version,
        component_ids=component_ids,
        baseline_component_id=baseline_id,
        ensemble_kind=kind,
        league_id=cohort["leagueId"],
        scoring_version=cohort["scoringVersion"],
        scoring_weights=cohort["scoringWeights"],
        fit_information_cutoff=legacy_fit_cutoff,
        ensemble_version=ENSEMBLE_VERSION,
        pipeline_version=ENSEMBLE_VERSION,
        calibration_metadata_version=CALIBRATION_METADATA_VERSION)
    if expected_candidate_identity is not None:
        supplied_candidate_identity = mci.normalize_candidate_identity(
            expected_candidate_identity,
            label="supplied expected candidate identity")
        if mci.canonical_json(supplied_candidate_identity) != \
                mci.canonical_json(derived_candidate_identity):
            raise ValueError(
                "supplied expected candidate identity disagrees with the "
                "legacy fitted weights/calibration/component artifacts")
        candidate_identity = supplied_candidate_identity
    else:
        candidate_identity = derived_candidate_identity
    weekly_events = weekly_lock_in_events
    if weekly_events is None:
        weekly_events = package.get("weeklyLockInReferences")
    if weekly_events is None and isinstance(package.get("weeklyLockInEvents"), dict) \
            and package["weeklyLockInEvents"].get("manifestVersion"):
        weekly_events = package.get("weeklyLockInEvents")
    if weekly_events is None:
        weekly_events = package.get(
            "weeklyLockInEvents", package.get("savedLockInDecisions"))
    weekly_base_dir = None
    if hasattr(_a10b, "_package_resolution_base_dir"):
        weekly_base_dir = _a10b._package_resolution_base_dir(package, {})
    weekly_lock_in_result = _a10b.evaluate_weekly_lock_in_events(
        weekly_events, evidence_kind=evidence,
        validation_mode=validation_mode, source_verifier=source_verifier,
        base_dir=weekly_base_dir,
        expected_candidate_identity=candidate_identity)
    activation = evaluate_activation_candidate(
        development_cases, confirmation_cases, fit["weights"],
        component_ids=component_ids, baseline_component_id=baseline_id,
        thresholds=thresholds, block_thresholds=resolved_block_thresholds,
        fallback_policy=fallback, evidence_kind=evidence,
        untouched_holdout_cases=(holdout_cases if holdout_cases else None),
        best_single_fit_component=fit["finalFit"]["bestSingleComponentOnTraining"],
        bootstrap_replicates=int(bootstrap_replicates),
        bootstrap_seed=int(bootstrap_seed),
        split_manifest=package.get("splitManifest"),
        weekly_lock_in_result=weekly_lock_in_result,
        validation_mode=validation_mode, source_verifier=source_verifier,
        expected_candidate_identity=candidate_identity)
    calibration = calibration_metadata_payload(
        activation, thresholds=thresholds,
        threshold_provenance={
            "source": DEVELOPMENT_THRESHOLD_SOURCE["source"],
            "split": "development",
            "sourceSplitNames": DEVELOPMENT_THRESHOLD_SOURCE["sourceSplitNames"],
            "sourceThrough": DEVELOPMENT_THRESHOLD_SOURCE["sourceThrough"],
            "sourceOutcomeCount": DEVELOPMENT_THRESHOLD_SOURCE["sourceOutcomeCount"],
            "quantiles": DEVELOPMENT_THRESHOLD_SOURCE["quantiles"],
            "strictRule": DEVELOPMENT_THRESHOLD_SOURCE["strictRule"],
        },
        threshold_provenance_by_block=resolved_provenance_by_block,
        created_utc=created, evidence_kind=evidence)
    legacy_disposition_summary = mek.disposition_summary(legacy_disposition)
    legacy_disposition_summary.update({
        "evidenceKind": evidence,
        "syntheticOnly": bool(
            legacy_disposition_summary["syntheticOnly"]
            or not evidence_is_real),
        "notRealEvidence": bool(
            legacy_disposition_summary["notRealEvidence"]
            or not evidence_is_real),
        "fixtureOnly": bool(legacy_disposition_summary["fixtureOnly"]),
        "contractFixtureOnly": bool(
            legacy_disposition_summary["contractFixtureOnly"]
            or validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE),
        "diagnosticOnly": bool(
            legacy_disposition_summary["diagnosticOnly"]
            or not evidence_is_real),
        "structuralValidationOnly": bool(
            validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE),
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "activationAllowed": False,
        "defaultModelUnchanged": True,
    })
    payload = {
        "weights": fit,
        "calibration": calibration,
        "activationStatus": activation["activationStatus"],
        "activationAllowed": bool(
            activation["activationAllowed"] and evidence_is_real),
        "defaultModelUnchanged": True,
        "evidenceKind": evidence,
        "syntheticOnly": bool(legacy_disposition_summary["syntheticOnly"]),
        "notRealEvidence": bool(legacy_disposition_summary["notRealEvidence"]),
        "fixtureOnly": bool(legacy_disposition_summary["fixtureOnly"]),
        "contractFixtureOnly": bool(
            legacy_disposition_summary["contractFixtureOnly"]),
        "diagnosticOnly": bool(legacy_disposition_summary["diagnosticOnly"]),
        "structuralValidationOnly": bool(
            legacy_disposition_summary["structuralValidationOnly"]),
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "validationMode": validation_mode,
        "evidenceDisposition": copy.deepcopy(legacy_disposition_summary),
        "blockerCodes": list(legacy_disposition_summary["blockerCodes"]),
        "markers": list(legacy_disposition_summary["markers"]),
        "provenance": {
            "source": "ml_ensemble_legacy_pipeline",
            "evidenceKind": evidence,
            "syntheticOnly": bool(
                legacy_disposition_summary["syntheticOnly"]),
            "diagnosticOnly": bool(
                legacy_disposition_summary["diagnosticOnly"]),
            "contractFixtureOnly": bool(
                legacy_disposition_summary["contractFixtureOnly"]),
            "structuralValidationOnly": bool(
                legacy_disposition_summary["structuralValidationOnly"]),
        },
        "candidateIdentity": mci.compact_candidate_identity_reference(
            candidate_identity),
        "componentManifests": mci.component_manifests_from_cohort(
            cohort, component_ids),
        "pipelineVersion": ENSEMBLE_VERSION,
        "ensembleVersion": ENSEMBLE_VERSION,
    }
    metadata_manifest = None
    if metadata_output is not None:
        metadata_manifest = save_ensemble_metadata(
            metadata_output, payload,
            scoring_version=cohort["scoringVersion"],
            scoring_weights=cohort["scoringWeights"],
            component_ids=component_ids,
            training_cutoff=fit.get("trainingCutoff",
                                   fit["finalFit"]["fitTrainingCutoffMax"]),
            evidence_kind=evidence, created_utc=created,
            expected_candidate_identity=candidate_identity)
    return {
        "pipelineVersion": ENSEMBLE_VERSION,
        "evidenceKind": evidence,
        "syntheticOnly": bool(legacy_disposition_summary["syntheticOnly"]),
        "notRealEvidence": bool(legacy_disposition_summary["notRealEvidence"]),
        "fixtureOnly": bool(legacy_disposition_summary["fixtureOnly"]),
        "contractFixtureOnly": bool(
            legacy_disposition_summary["contractFixtureOnly"]),
        "diagnosticOnly": bool(legacy_disposition_summary["diagnosticOnly"]),
        "structuralValidationOnly": bool(
            legacy_disposition_summary["structuralValidationOnly"]),
        "authoritativeEligible": False,
        "realEvidenceBound": False,
        "activationAllowed": False,
        "evidenceDisposition": copy.deepcopy(legacy_disposition_summary),
        "blockerCodes": list(legacy_disposition_summary["blockerCodes"]),
        "markers": list(legacy_disposition_summary["markers"]),
        "cohortSummary": summarize_cohort(cohort),
        "weights": fit,
        "activation": activation,
        "calibration": calibration,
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
        "metadataPayload": payload,
        "metadataManifest": metadata_manifest,
        "metadataOutput": str(metadata_output) if metadata_output is not None else None,
    }


def compact_pipeline_summary(result):
    """Small JSON-safe CLI/evidence summary without per-case arrays."""
    fit = result["weights"]
    activation = result["activation"]
    return {
        "pipelineVersion": result["pipelineVersion"],
        "evidenceKind": result["evidenceKind"],
        "cohort": result["cohortSummary"],
        "weights": fit["weights"],
        "equalWeights": fit["equalWeights"],
        "penalty": fit["penalty"],
        "finalFit": {key: fit["finalFit"][key] for key in (
            "lambda", "selectedLambdaMultiplier", "objective",
            "meanCrpsAtWeights", "meanCrpsEqualWeights", "optimizerMethod",
            "optimizerSuccess", "optimizerIterations", "gradientNorm",
            "trainingCases", "weightSum", "trainingComponentCrps",
            "bestSingleComponentOnTraining", "bestSingleOnTrainingCrps",
            "learnedVsEqualTrainingCrpsDifference", "fitTargetDateMin",
            "fitTargetDateMax", "fitTrainingCutoffMax", "fitOutOfFoldOnly",
            "foldSummary")},
        "activation": {
            "activationAllowed": activation["activationAllowed"],
            "activationStatus": activation["activationStatus"],
            "activationReason": activation["activationReason"],
            "gatePolicyVersion": activation.get("gatePolicyVersion"),
            "gateCriteriaSha256": activation.get("gateCriteriaSha256"),
            "diagnosticMode": activation.get("diagnosticMode"),
            "splitManifest": activation.get("splitManifest"),
            "developmentGatePass": activation["developmentGatePass"],
            "confirmationGatePass": activation["confirmationGatePass"],
            "untouchedHoldoutGatePass": activation["untouchedHoldoutGatePass"],
            "defaultModelUnchanged": activation["defaultModelUnchanged"],
            "realConfirmationPending": activation["realConfirmationPending"],
            "untouchedHoldoutPending": activation.get("untouchedHoldoutPending"),
            "prospectiveValidationPending": activation.get(
                "prospectiveValidationPending"),
            "weeklyLockInRequired": activation.get("weeklyLockInRequired"),
            "weeklyLockInFullEvidencePass": activation.get(
                "weeklyLockInFullEvidencePass"),
            "weeklyLockInPartial": activation.get("weeklyLockInPartial"),
            "savedWeeklyLockInGatePass": activation.get(
                "savedWeeklyLockInGatePass"),
            "weeklyLockIn": activation.get("weeklyLockIn"),
            "candidateIdentity": activation.get("candidateIdentity"),
            "weeklyCandidateIdentityBinding": activation.get(
                "weeklyCandidateIdentityBinding"),
            "weeklyCandidateIdentityMatched": activation.get(
                "weeklyCandidateIdentityMatched"),
            "weeklyCandidateIdentityStatus": activation.get(
                "weeklyCandidateIdentityStatus"),
            "weeklyCandidateIdentityEligibleForRelease": activation.get(
                "weeklyCandidateIdentityEligibleForRelease"),
            "blockGateSummary": activation["blockGateSummary"],
        },
        "metadataManifest": result.get("metadataManifest"),
        "metadataOutput": result.get("metadataOutput"),
        **{
            key: to_json_safe(result[key])
            for key in ("pipelineVersion", "identity", "sampler",
                        "preFitReport", "validation", "source",
                        "candidateIdentity", "weeklyCandidateIdentityBinding")
            if key in result
        },
    }


def _load_json_file(path, label):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {error}") from error


def cli_command(options):
    """Execute additive experimental task 8 CLI actions."""
    action = str(getattr(options, "ml_action", getattr(options, "action", "")))
    if action == "ensemble-predeclare":
        output = getattr(options, "output", None)
        if output is None:
            raise ValueError("ensemble-predeclare requires --output")
        code_path = Path(getattr(options, "code", None) or __file__)
        code_sha = hashlib.sha256(code_path.read_bytes()).hexdigest()
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload = predeclaration_payload(timestamp, code_sha256=code_sha)
        written = save_json_with_sha256(output, payload)
        return {
            "action": action,
            "predeclarationVersion": ENSEMBLE_VERSION,
            "frozenAtUtc": timestamp,
            "status": payload["status"],
            "codeSha256": code_sha,
            "output": written["path"],
            "sha256": written["sha256"],
            "bytes": written["bytes"],
            "activationRule": payload["activationRule"],
        }
    if action == "ensemble-fixture-audit":
        fixture = build_audit_fixture()
        audit = run_fixture_audit()
        combined = {
            "fixtureVersion": SYNTHETIC_FIXTURE_VERSION,
            "synthetic": True,
            "realEvidence": False,
            "fixture": fixture,
            "audit": audit,
        }
        output = getattr(options, "output", None)
        written = None
        if output is not None:
            written = save_json_with_sha256(output, combined)
        return {
            "action": action,
            "fixtureVersion": SYNTHETIC_FIXTURE_VERSION,
            "synthetic": True,
            "realEvidence": False,
            "allPassed": audit["allPassed"],
            "passedCount": audit["passedCount"],
            "checkCount": audit["checkCount"],
            "checks": [{"name": item["name"], "pass": item["pass"]}
                       for item in audit["checks"]],
            "activationAllowed": audit["activationAllowed"],
            "defaultModelUnchanged": audit["defaultModelUnchanged"],
            "output": written["path"] if written else None,
            "sha256": written["sha256"] if written else None,
            "bytes": written["bytes"] if written else None,
        }
    if action == "ensemble-fit":
        input_path = getattr(options, "input", None)
        if input_path is None:
            raise ValueError("ensemble-fit requires --input")
        package = _load_json_file(input_path, "ensemble package")
        if isinstance(package, dict) and any(
                key in package for key in (
                    "packagePath", "packages", "package", "manifestVersion",
                    "packageManifest", "packageSha256")):
            package = dict(package)
            package["_manifestBaseDir"] = str(
                Path(input_path).resolve().parent)
            package["_manifestSourcePath"] = str(Path(input_path).resolve())
        weekly_refs_path = getattr(options, "weekly_lockin_references", None)
        if weekly_refs_path is not None:
            weekly_refs_path = Path(weekly_refs_path)
            try:
                weekly_refs = json.loads(
                    weekly_refs_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"--weekly-lockin-references is not readable JSON: {error}"
                ) from error
            package = dict(package)
            package["weeklyLockInReferences"] = weekly_refs
            package["_weeklyLockInBaseDir"] = str(
                weekly_refs_path.resolve().parent)
        folds_text = getattr(options, "earlier_folds", None)
        earlier_folds = None
        if folds_text not in (None, ""):
            try:
                earlier_folds = [int(item.strip())
                                 for item in str(folds_text).split(",") if item.strip()]
            except ValueError as error:
                raise ValueError("--earlier-folds must be comma-separated integers") from error
        output = getattr(options, "output", None)
        result = run_package_pipeline(
            package,
            ensemble_kind=getattr(options, "ensemble_kind", None),
            scoring_weights=_normalize_scoring_selection(
                getattr(options, "scoring", None)),
            fallback_policy=getattr(options, "fallback_policy", None),
            earlier_fold_numbers=earlier_folds,
            evidence_kind=getattr(options, "evidence_kind", None),
            optimizer_method=getattr(options, "optimizer_method", "slsqp") or "slsqp",
            bootstrap_replicates=int(getattr(options, "bootstrap_replicates", None)
                                     or BOOTSTRAP_REPLICATES),
            metadata_output=output)
        return {"action": action, **compact_pipeline_summary(result)}
    if action == "ensemble-validate-metadata":
        artifact = getattr(options, "artifact", None)
        if artifact is None:
            raise ValueError("ensemble-validate-metadata requires --artifact")
        loaded = load_ensemble_metadata(artifact)
        payload = loaded["payload"]
        return {
            "action": action,
            "artifact": str(artifact),
            "weightMetadataVersion": payload.get("weightMetadataVersion"),
            "calibrationMetadataVersion": payload.get("calibrationMetadataVersion"),
            "ensembleVersion": (payload.get("ensembleVersion")
                                or loaded["manifest"].get("candidateVersion")),
            "activationStatus": payload.get("activationStatus"),
            "activationAllowed": payload.get("activationAllowed"),
            "defaultModelUnchanged": payload.get("defaultModelUnchanged"),
            "evidenceKind": payload.get("evidenceKind"),
            "componentIds": payload.get("componentIds"),
            "scoringVersion": payload.get("scoringVersion"),
            "rawPredictiveDrawsRetained": payload.get("rawPredictiveDrawsRetained"),
            "authoritativeEligible": payload.get("authoritativeEligible"),
            "realEvidenceBound": payload.get("realEvidenceBound"),
            "sourceIdentityVerified": payload.get("sourceIdentityVerified"),
            "sourceIdentityBindingSha256": (
                (loaded.get("sourceIdentity") or {}).get("bindingSha256")
                if isinstance(loaded.get("sourceIdentity"), dict) else None),
            "blockerCodes": payload.get("blockerCodes"),
            "manifestSha256": loaded["manifest"]["manifestSha256"],
            "files": loaded["manifest"]["files"],
        }
    raise ValueError(f"unknown ml ensemble subcommand: {action!r}")
