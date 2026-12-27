"""D19 direct tuning/calibration producing-fit evidence tests.

All fixtures here are synthetic contract-only structures (no real evidence,
no network, no candidate activation).  They cover the Oct 9 prediction with a
Nov 5 producing-fit cutoff and a Nov 1 selecting origin, selector and strict
consumer rejection, changed identities with unchanged vectors, genuine
earlier fits, later label revisions, confirmation boundary cases, reused
outcomes, quantile order/weights/alternate scoring identity and the retained
exact prediction arrays without refitting evaluated outcomes.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

import numpy as np

from . import ml_direct as md
from . import ml_direct_oof as oof
from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import replay_origin as replay
from .test_ml_direct_label_cutoffs import (
    FIXED_TS,
    TUNING_Q,
    WEIGHTS,
    SCORING_VERSION,
    _block,
    _outcome_score,
    _prediction_record,
    _row,
    _store,
    _strict_calibration_record,
    _tuning_record,
)
from .test_ml_direct_oof import (
    FIXED_EXECUTION_TS,
    build_synthetic_fixture,
)

GRID = ((2, 1), (3, 1))
TUNING_GAME = "0022600101"
TUNING_PLAYER = "92101"
TUNING_DAY = "2026-10-10"
TUNING_ORIGIN = "2026-10-09T12:00:00+00:00"
LABEL_AVAILABLE = "2026-10-11T12:00:00+00:00"
CAL_ROW_CUTOFF = "2026-11-01T11:59:59.999999+00:00"


def _manifest(*, cutoff="2026-10-01T12:00:00+00:00",
              available_at="2026-09-30T12:00:00+00:00",
              authoritative=True,
              training_ids=("2026-09-20|synthetic-game|synthetic-player",),
              execution_timestamp=FIXED_TS, extra=None):
    inputs = []
    if available_at is not None:
        inputs.append({
            "source": "syntheticAppearances",
            "revisionId": "synthetic-rev-1",
            "availableAt": available_at,
            "evidenceQuality": (
                "recorded_observation" if authoritative else "unknown"),
        })
    else:
        inputs.append({
            "source": "syntheticAppearances",
            "revisionId": "synthetic-rev-1",
            "evidenceQuality": "unknown",
        })
    manifest_extra = {"directOOFBlock": "fold_1_probe",
                      "producerRole": "tuning_prediction_fold_model"}
    if extra:
        manifest_extra.update(extra)
    return replay.make_fit_manifest(
        fit_information_cutoff=cutoff,
        training_outcome_ids=list(training_ids),
        training_outcome_date_range={"from": "2026-09-01", "to": "2026-09-30"},
        model_version=md.CANDIDATE_VERSION,
        preprocessing_version=oof.DEFAULT_PREPROCESSING_VERSION,
        feature_version=mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        retrospective=True,
        execution_timestamp=execution_timestamp,
        inputs=inputs,
        extra=manifest_extra)


def _membership(manifest, *, case_ids=("synthetic-case-1",)):
    ids = sorted(str(item) for item in manifest["trainingOutcomeIds"])
    return {
        "trainingCaseIdsSha256": replay.canonical_sha256(list(case_ids)),
        "trainingCaseCount": len(case_ids),
        "snapshotSha256": replay.canonical_sha256({"synthetic": "snapshot"}),
        "snapshotOutcomeIdsSha256": replay.canonical_sha256(ids),
        "snapshotOutcomeCount": len(ids),
    }


def _config_for(key):
    configs = oof._tuning_config_list({"max_iter": 1}, (key,))
    return configs[0]


def _identity(manifest, records, predictions_hash, prediction_set_id, *,
              config, fold=1, block_id="fold_1_probe",
              tuning_quantiles=TUNING_Q,
              contract="d19-direct-tuning-prediction-1",
              weights=WEIGHTS, scoring_version=SCORING_VERSION,
              evidence_kind="synthetic_fixture", membership=None,
              model_state_sha256=None):
    return oof._build_producing_fit_identity(
        manifest, model_config=config, weights=weights,
        scoring_version=scoring_version, evidence_kind=evidence_kind,
        fold=fold, block_id=block_id, prediction_records=records,
        predictions_content_sha256=predictions_hash,
        prediction_set_id=prediction_set_id,
        prediction_contract_version=contract,
        tuning_quantiles=tuning_quantiles,
        training_membership=(
            _membership(manifest) if membership is None else membership),
        model_state_sha256=model_state_sha256,
        native_artifact="in_process_tuning_fold_model_not_saved_artifact")


def _build_cache(records, predictions_by_config, *, manifests=None,
                 grid=GRID, tuning_quantiles=TUNING_Q,
                 weights=WEIGHTS, scoring_version=SCORING_VERSION,
                 evidence_kind="synthetic_fixture"):
    """Build a D19-shaped tuning cache for the records grouped by fold."""
    configs = oof._tuning_config_list({"max_iter": 1}, grid)
    by_fold = defaultdict(list)
    for record in records:
        by_fold[int(record["fold"])].append(record)
    cache = {}
    for fold, fold_records in sorted(by_fold.items()):
        if manifests is not None and fold in manifests:
            manifest = manifests[fold]
        else:
            manifest = _manifest()
        membership = _membership(manifest)
        entries = {}
        for config in configs:
            key = (int(config["max_leaf_nodes"]),
                   int(config["min_samples_leaf"]))
            source = predictions_by_config[f"{key[0]}x{key[1]}"]
            quantile_predictions = {}
            for quantile in tuning_quantiles:
                raw_values = list(source[str(float(quantile))])
                if len(raw_values) < len(fold_records):
                    raw_values = raw_values * len(fold_records)
                quantile_predictions[str(float(quantile))] = np.asarray(
                    raw_values[:len(fold_records)], dtype=np.float64)
            content_hash = oof._tuning_predictions_hash(
                fold_records, quantile_predictions, tuning_quantiles)
            prediction_set_id = (
                f"tuningpred:{fold}:{key[0]}x{key[1]}:{content_hash[:16]}")
            block_id = f"fold_{fold}_probe"
            identity = _identity(
                manifest, fold_records, content_hash, prediction_set_id,
                config=config, fold=fold, block_id=block_id,
                tuning_quantiles=tuning_quantiles, weights=weights,
                scoring_version=scoring_version,
                evidence_kind=evidence_kind, membership=membership)
            entries[key] = {
                "config": copy.deepcopy(config),
                "predictions": quantile_predictions,
                "predictionsContentSha256": content_hash,
                "predictionSetId": prediction_set_id,
                "fitIdentitySha256": replay.canonical_sha256(identity),
                "predictionArtifactIdentity": identity,
            }
        cache[fold] = {
            "fold": fold,
            "blockId": f"fold_{fold}_probe",
            "configs": entries,
            "configList": copy.deepcopy(configs),
            "predictionRecords": fold_records,
            "predictionCounts": {
                "predictionEligibleCases": len(fold_records)},
            "validationCounts": {
                "predictionEligibleCases": len(fold_records)},
            "trainingReady": True,
            "trainingCaseIdsSha256": membership["trainingCaseIdsSha256"],
            "snapshotSha256": membership["snapshotSha256"],
            "eligibleTrainingOutcomeIdsSha256": replay.canonical_sha256(
                sorted(str(item) for item in manifest["trainingOutcomeIds"])),
            "snapshotOutcomeIdsSha256": membership[
                "snapshotOutcomeIdsSha256"],
            "snapshotOutcomeCount": membership["snapshotOutcomeCount"],
            "scoringVersion": scoring_version,
            "featureVersion": mf.FEATURE_VERSION,
        }
    return cache


def _select(block, cache, store, *, earlier_folds=None, weights=WEIGHTS,
            grid=GRID, tuning_quantiles=TUNING_Q,
            evidence_kind="synthetic_fixture", completion_check=None):
    if earlier_folds is None:
        earlier_folds = [int(fold) for fold in sorted(cache)]
    return oof._select_tuning_for_block(
        block, earlier_folds, cache, tuning_quantiles, {"max_iter": 1}, grid,
        revision_store=store, weights=weights,
        completion_check=completion_check, evidence_kind=evidence_kind,
        execution_timestamp=FIXED_TS)


def _rehash_identity(identity, *, producer_fit_sha=True, identity_sha=True):
    identity = copy.deepcopy(identity)
    if producer_fit_sha:
        identity["producerFitSha256"] = replay.canonical_sha256(
            identity["producerFit"])
        identity["producerFitId"] = (
            f"direct-producing-fit:{identity['producerFitSha256'][:16]}")
        identity["fitId"] = identity["producerFitId"]
    new_sha = replay.canonical_sha256(identity)
    if identity_sha:
        return identity, new_sha
    return identity, replay.canonical_sha256(identity)


def _base_tuning_setup(*, points=20, row_kwargs=None):
    row_kwargs = dict(row_kwargs or {})
    row = _row(TUNING_PLAYER, TUNING_DAY, TUNING_GAME, points=points,
               known_from=row_kwargs.pop("known_from", LABEL_AVAILABLE),
               **row_kwargs)
    store = _store([row])
    actual = _outcome_score(row)
    record = _tuning_record(day=TUNING_DAY, origin=TUNING_ORIGIN,
                            game=TUNING_GAME, player=TUNING_PLAYER, fold=1)
    predictions = {
        "2x1": {str(float(q)): [actual] for q in TUNING_Q},
        "3x1": {str(float(q)): [actual + 6.0] for q in TUNING_Q},
    }
    block = _block(block_id="probe", fold=2,
                   origin="2026-11-01T12:00:00+00:00")
    return row, store, actual, record, predictions, block


class D19ProducingFitEvidenceTest(unittest.TestCase):
    def test_oct9_prediction_with_nov5_fit_and_nov1_selection_rejected(self):
        row, store, actual, record, predictions, block = \
            _base_tuning_setup()
        valid_manifest = _manifest()
        valid_cache = _build_cache(
            [record], predictions, manifests={1: valid_manifest})
        selected, selection = _select(block, valid_cache, store)
        self.assertEqual(selection["selectionMode"],
                         "earlier_folds_pinball")
        self.assertEqual(selected["max_leaf_nodes"], 2)
        self.assertTrue(oof._validate_tuning_selection_membership(
            selection, block, evaluated_outcome_ids=[]))

        # Same prediction vectors/hash but Nov 5 producing-fit cutoff: the
        # prediction origin (Oct 9) and selecting origin (Nov 1) are both
        # earlier than the producing fit.
        leaky_manifest = _manifest(
            cutoff="2026-11-05T12:00:00+00:00",
            available_at="2026-11-04T12:00:00+00:00")
        leaky_cache = _build_cache(
            [record], predictions, manifests={1: leaky_manifest})
        valid_identity = valid_cache[1]["configs"][(2, 1)][
            "predictionArtifactIdentity"]
        leaky_identity = leaky_cache[1]["configs"][(2, 1)][
            "predictionArtifactIdentity"]
        self.assertNotEqual(
            valid_identity["producerFitManifestSha256"],
            leaky_identity["producerFitManifestSha256"])
        self.assertEqual(
            valid_identity["predictionsContentSha256"],
            leaky_identity["predictionsContentSha256"])
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, leaky_cache, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_cutoff_leakage")

        # Strict consumer fed the same vectors with the leaky producing fit.
        tampered = copy.deepcopy(selection)
        pred_evidence = tampered["predictionEvidence"]
        for key, entry in pred_evidence["configPredictions"].items():
            entry["predictionArtifactIdentity"] = copy.deepcopy(leaky_identity)
            entry["fitIdentitySha256"] = replay.canonical_sha256(
                leaky_identity)
        tampered["predictionEvidenceSha256"] = replay.canonical_sha256(
            pred_evidence)
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_tuning_selection_membership(
                tampered, block, require_authoritative=False,
                evaluated_outcome_ids=[])
        self.assertEqual(context.exception.code,
                         "tuning_fit_cutoff_leakage")

        # Earlier-quantile calibration: same leaky producing fit is rejected
        # by the strict record validator instead of becoming authoritative.
        pred = _prediction_record(
            day=TUNING_DAY, origin=TUNING_ORIGIN, game=TUNING_GAME,
            player=TUNING_PLAYER, fold=1)
        strict = _strict_calibration_record(
            pred, store=store, cutoff=CAL_ROW_CUTOFF,
            scoring_weights=WEIGHTS)
        valid_block = md.fit_pit_calibration(
            [strict], information_cutoff=CAL_ROW_CUTOFF,
            fit_metadata={"evidenceKind": "real",
                          "scoringVersion": SCORING_VERSION,
                          "executionTimestamp": FIXED_TS})
        self.assertTrue(valid_block["authoritativeFitEligible"])
        self.assertFalse(valid_block["diagnosticOnly"])
        leaky_cal_identity = _identity(
            leaky_manifest, [strict], strict["predictionSetSha256"],
            strict["predictionSetId"],
            config=md.normalize_model_config({"max_iter": 1}),
            fold=1, block_id="fold_1_probe", tuning_quantiles=None)
        leaky_record = dict(strict)
        leaky_record["rawFitManifestSha256"] = leaky_cal_identity[
            "producerFitManifestSha256"]
        leaky_record["sourceFitManifestSha256"] = leaky_cal_identity[
            "producerFitManifestSha256"]
        leaky_record["predictionArtifactIdentity"] = leaky_cal_identity
        leaky_record["predictionArtifactIdentitySha256"] = (
            replay.canonical_sha256(leaky_cal_identity))
        with self.assertRaises(ValueError) as context:
            md.fit_pit_calibration(
                [leaky_record], information_cutoff=CAL_ROW_CUTOFF,
                fit_metadata={"evidenceKind": "real",
                              "scoringVersion": SCORING_VERSION,
                              "executionTimestamp": FIXED_TS})
        self.assertIn("leakage", str(context.exception))

    def test_calibration_block_validates_producer_identity_and_rejects_tampering(self):
        row, store, actual, record, predictions, block = \
            _base_tuning_setup()
        pred = _prediction_record(
            day=TUNING_DAY, origin=TUNING_ORIGIN, game=TUNING_GAME,
            player=TUNING_PLAYER, fold=1)
        strict = _strict_calibration_record(
            pred, store=store, cutoff=CAL_ROW_CUTOFF, scoring_weights=WEIGHTS)
        valid_block = md.fit_pit_calibration(
            [strict], information_cutoff=CAL_ROW_CUTOFF,
            fit_metadata={"evidenceKind": "real",
                          "scoringVersion": SCORING_VERSION,
                          "executionTimestamp": FIXED_TS})
        self.assertTrue(valid_block["authoritativeFitEligible"])
        self.assertFalse(valid_block["diagnosticOnly"])
        self.assertEqual(valid_block["producingFitEvidenceEntryCount"], 1)
        self.assertEqual(
            valid_block["legacyMissingProducingFitEvidenceCount"], 0)
        self.assertTrue(valid_block["allProducingFitsAuthoritative"])
        self.assertFalse(valid_block["labelEvidence"][
            "legacyDiagnosticProducingFitEvidence"])
        revision = valid_block["labelEvidence"]["labelRevisions"][0]
        self.assertEqual(revision["producerFitEvidenceStatus"], "validated")
        self.assertIs(revision["producerFitAuthoritative"], True)
        self.assertIsInstance(
            revision["predictionArtifactIdentity"], dict)
        self.assertEqual(
            revision["predictionArtifactIdentitySha256"],
            replay.canonical_sha256(
                revision["predictionArtifactIdentity"]))
        validated = md._validate_calibration_block(
            valid_block, require_authoritative=True)
        self.assertEqual(validated["calibrationArtifactSha256"],
                         valid_block["calibrationArtifactSha256"])

        # Tampering a flattened producing-fit field with recomputed block
        # hashes still fails chronology validation.
        tampered = copy.deepcopy(valid_block)
        tampered_revisions = tampered["labelEvidence"]["labelRevisions"]
        tampered_revisions[0]["producingFitInformationCutoff"] = (
            "2026-11-05T12:00:00+00:00")
        evidence_sha = md.calibration_label_evidence_sha256(
            tampered_revisions)
        tampered["labelEvidenceSha256"] = evidence_sha
        tampered["labelEvidence"]["labelRevisionsSha256"] = evidence_sha
        tampered["calibrationArtifactSha256"] = md._calibration_artifact_hash(
            tampered)
        with self.assertRaises(ValueError) as context:
            md._validate_calibration_block(tampered)
        self.assertIn("leakage", str(context.exception))

        # Identity hash mismatch is rejected even before chronology.
        hash_tampered = copy.deepcopy(valid_block)
        hash_tampered["labelEvidence"]["labelRevisions"][0][
            "predictionArtifactIdentity"]["producerFit"][
            "executionTimestamp"] = "2026-10-02T12:00:00+00:00"
        hash_tampered["calibrationArtifactSha256"] = (
            md._calibration_artifact_hash(hash_tampered))
        with self.assertRaises(ValueError):
            md._validate_calibration_block(hash_tampered)

        # Non-authoritative producing fit cannot become authoritative merely
        # by flipping the block claim.
        nonauth_manifest = _manifest(authoritative=False)
        nonauth_identity = _identity(
            nonauth_manifest, [strict], strict["predictionSetSha256"],
            strict["predictionSetId"],
            config=md.normalize_model_config({"max_iter": 1}),
            fold=1, block_id="fold_1_probe", tuning_quantiles=None)
        nonauth_record = dict(strict)
        nonauth_record["rawFitManifestSha256"] = nonauth_identity[
            "producerFitManifestSha256"]
        nonauth_record["sourceFitManifestSha256"] = nonauth_identity[
            "producerFitManifestSha256"]
        nonauth_record["predictionArtifactIdentity"] = nonauth_identity
        nonauth_record["predictionArtifactIdentitySha256"] = (
            replay.canonical_sha256(nonauth_identity))
        nonauth_block = md.fit_pit_calibration(
            [nonauth_record], information_cutoff=CAL_ROW_CUTOFF,
            fit_metadata={"evidenceKind": "real",
                          "scoringVersion": SCORING_VERSION,
                          "executionTimestamp": FIXED_TS})
        self.assertFalse(nonauth_block["authoritativeFitEligible"])
        self.assertTrue(nonauth_block["diagnosticOnly"])
        self.assertFalse(nonauth_block["allProducingFitsAuthoritative"])
        md._validate_calibration_block(nonauth_block)
        claim_tampered = copy.deepcopy(nonauth_block)
        claim_tampered["authoritativeFitEligible"] = True
        claim_tampered["diagnosticOnly"] = False
        claim_tampered["calibrationArtifactSha256"] = (
            md._calibration_artifact_hash(claim_tampered))
        with self.assertRaises(ValueError) as context:
            md._validate_calibration_block(claim_tampered)
        self.assertIn("authoritative", str(context.exception))

        # Legacy strict record with no producing-fit identity is labeled
        # diagnostic and cannot be flipped to authoritative.
        legacy_record = dict(strict)
        for field in (
                "predictionArtifactIdentity",
                "predictionArtifactIdentitySha256",
                "producerFitEvidenceVersion", "producerFitId",
                "producerFitSha256", "producerFitManifestSha256",
                "producerFitAuthoritative", "producerFitEvidenceStatus",
                "producingFitInformationCutoff",
                "producingFitMaxInputAvailability"):
            legacy_record.pop(field, None)
        legacy_block = md.fit_pit_calibration(
            [legacy_record], information_cutoff=CAL_ROW_CUTOFF,
            fit_metadata={"evidenceKind": "real",
                          "scoringVersion": SCORING_VERSION,
                          "executionTimestamp": FIXED_TS})
        self.assertFalse(legacy_block["authoritativeFitEligible"])
        self.assertTrue(legacy_block["diagnosticOnly"])
        self.assertEqual(
            legacy_block["legacyMissingProducingFitEvidenceCount"], 1)
        self.assertFalse(legacy_block["allProducingFitsAuthoritative"])
        legacy_tampered = copy.deepcopy(legacy_block)
        legacy_tampered["authoritativeFitEligible"] = True
        legacy_tampered["diagnosticOnly"] = False
        legacy_tampered["calibrationArtifactSha256"] = (
            md._calibration_artifact_hash(legacy_tampered))
        with self.assertRaises(ValueError) as context:
            md._validate_calibration_block(legacy_tampered)
        self.assertIn("authoritative", str(context.exception))
        with self.assertRaises(ValueError) as context:
            md.fit_pit_calibration(
                [legacy_record], information_cutoff=CAL_ROW_CUTOFF,
                fit_metadata={"evidenceKind": "real",
                              "scoringVersion": SCORING_VERSION,
                              "executionTimestamp": FIXED_TS,
                              "requireProducingFitEvidence": True})
        self.assertIn("missing producing fit evidence", str(context.exception))

    def test_changed_fit_identity_with_unchanged_vectors_rejected(self):
        row, store, actual, record, predictions, block = \
            _base_tuning_setup()
        cache = _build_cache([record], predictions)
        with mock.patch.object(
                md, "_fit_one_quantile",
                side_effect=AssertionError("selector must not fit")):
            selected, selection = _select(block, cache, store)
        key = (2, 1)

        # Stale hash after changing the producing fit identity while the
        # cached prediction vectors are unchanged.
        stale = copy.deepcopy(cache)
        stale[1]["configs"][key][
            "predictionArtifactIdentity"]["producerFit"][
            "executionTimestamp"] = "2026-10-02T12:00:00+00:00"
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, stale, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_hash_mismatch")

        # Rehashed identity whose training membership disagrees with the
        # cached producing-fit snapshot.
        membership_tampered = copy.deepcopy(cache)
        identity = membership_tampered[1]["configs"][key][
            "predictionArtifactIdentity"]
        other_sha = replay.canonical_sha256(["synthetic-other-outcome"])
        identity["producerFit"]["trainingOutcomeIdsSha256"] = other_sha
        identity["trainingOutcomeIdsSha256"] = other_sha
        identity, identity_sha = _rehash_identity(identity)
        membership_tampered[1]["configs"][key][
            "predictionArtifactIdentity"] = identity
        membership_tampered[1]["configs"][key][
            "fitIdentitySha256"] = identity_sha
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, membership_tampered, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_mismatch")
        self.assertIn("training membership", str(context.exception))

        # Rehashed identity carrying a different configuration than the
        # cached config for the same fold/config key.
        config_tampered = copy.deepcopy(cache)
        identity = config_tampered[1]["configs"][key][
            "predictionArtifactIdentity"]
        new_config = md.normalize_model_config(
            {"max_iter": 1, "max_leaf_nodes": 9, "min_samples_leaf": 1})
        identity["config"] = copy.deepcopy(new_config)
        identity["modelConfig"] = copy.deepcopy(new_config)
        identity["modelConfigSha256"] = replay.canonical_sha256(new_config)
        identity["configKey"] = [9, 1]
        identity["producerFit"]["modelConfigSha256"] = (
            replay.canonical_sha256(new_config))
        identity, identity_sha = _rehash_identity(identity)
        config_tampered[1]["configs"][key][
            "predictionArtifactIdentity"] = identity
        config_tampered[1]["configs"][key]["fitIdentitySha256"] = identity_sha
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, config_tampered, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_hash_mismatch")
        self.assertIn("configuration", str(context.exception).lower())

        # Strict consumer rejects the stale identity in a persisted selection.
        tampered_selection = copy.deepcopy(selection)
        pred_evidence = tampered_selection["predictionEvidence"]
        pred_evidence["configPredictions"]["fold1:2x1"][
            "predictionArtifactIdentity"]["producerFit"][
            "executionTimestamp"] = "2026-10-02T12:00:00+00:00"
        tampered_selection["predictionEvidenceSha256"] = (
            replay.canonical_sha256(pred_evidence))
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_tuning_selection_membership(
                tampered_selection, block, require_authoritative=False,
                evaluated_outcome_ids=[])
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_hash_mismatch")

        # Missing producerFit proof is a malformed/missing identity error.
        malformed = copy.deepcopy(cache)
        identity = malformed[1]["configs"][key]["predictionArtifactIdentity"]
        identity.pop("producerFit")
        malformed[1]["configs"][key]["fitIdentitySha256"] = (
            replay.canonical_sha256(identity))
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, malformed, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_evidence_missing")
        direct_identity = copy.deepcopy(
            cache[1]["configs"][key]["predictionArtifactIdentity"])
        del direct_identity["producerFit"]["scoringVersion"]
        direct_identity, direct_sha = _rehash_identity(direct_identity)
        with self.assertRaises(ValueError) as context:
            md.validate_producing_fit_identity(
                direct_identity, context="test",
                expected_identity_sha=direct_sha,
                prediction_origins=[TUNING_ORIGIN])
        self.assertIn("missing scoringVersion", str(context.exception))

        # Changed cached vectors without updating their retained content hash.
        vector_tampered = copy.deepcopy(cache)
        vector_tampered[1]["configs"][key]["predictions"][
            str(float(TUNING_Q[0]))][0] += 100.0
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, vector_tampered, store)
        self.assertEqual(context.exception.code,
                         "tuning_prediction_hash_mismatch")

    def test_genuine_earlier_fit_and_diagnostic_fallback_labels(self):
        row, store, actual, record, predictions, block = \
            _base_tuning_setup()
        valid_cache = _build_cache([record], predictions)
        selected, selection = _select(block, valid_cache, store)
        self.assertEqual(selection["selectionMode"],
                         "earlier_folds_pinball")
        self.assertTrue(selection["fitEvidenceValidation"][
            "allProducerFitsAuthoritative"])
        self.assertEqual(selection["fitEvidenceValidation"]
                         ["selectionFitEvidenceStatus"], "validated")
        self.assertFalse(selection["legacyDiagnosticFitEvidence"])
        self.assertIsNone(selection["diagnosticFallbackReason"])
        self.assertTrue(selection["diagnosticOnly"])
        self.assertTrue(selection["syntheticOnly"])
        self.assertFalse(selection["authoritativeTuningEvidence"])
        identity = valid_cache[1]["configs"][(2, 1)][
            "predictionArtifactIdentity"]
        summary = md.validate_producing_fit_identity(
            identity, context="test authoritative",
            expected_identity_sha=valid_cache[1]["configs"][(2, 1)][
                "fitIdentitySha256"],
            prediction_origins=[TUNING_ORIGIN],
            selecting_origin=block["cohortEntries"][0]["case"]["origin"],
            selecting_cutoff=CAL_ROW_CUTOFF, require_authoritative=True)
        self.assertTrue(summary["valid"])
        self.assertIs(summary["producerFitAuthoritative"], True)
        self.assertEqual(summary["scoringWeightsSha256"],
                         md.canonical_scoring_weights_sha256(WEIGHTS))

        # Non-authoritative producing fit is a labeled diagnostic fallback,
        # not silent authoritative tuning evidence.
        nonauth_cache = _build_cache(
            [record], predictions,
            manifests={1: _manifest(authoritative=False)})
        _, nonauth_selection = _select(
            block, nonauth_cache, store, evidence_kind="real")
        self.assertFalse(nonauth_selection["fitEvidenceValidation"][
            "allProducerFitsAuthoritative"])
        self.assertTrue(nonauth_selection["diagnosticOnly"])
        self.assertFalse(nonauth_selection["syntheticOnly"])
        self.assertFalse(nonauth_selection["notRealEvidence"])
        self.assertEqual(nonauth_selection["diagnosticFallbackReason"],
                         "non_authoritative_producing_fit_evidence")
        self.assertFalse(nonauth_selection["authoritativeTuningEvidence"])
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_tuning_selection_membership(
                nonauth_selection, block, require_authoritative=True,
                evaluated_outcome_ids=[])
        self.assertEqual(context.exception.code,
                         "non_authoritative_fit_evidence")
        self.assertTrue(oof._validate_tuning_selection_membership(
            nonauth_selection, block, require_authoritative=False,
            evaluated_outcome_ids=[]))

        # Legacy cache without producing-fit evidence: synthetic is labeled
        # diagnostic fallback; real evidence is rejected.
        legacy_cache = copy.deepcopy(valid_cache)
        for key, entry in legacy_cache[1]["configs"].items():
            legacy_identity = {
                "candidateId": md.CANDIDATE_ID,
                "candidateVersion": md.CANDIDATE_VERSION,
                "fold": 1,
                "modelConfigSha256": replay.canonical_sha256(entry["config"]),
                "tuningQuantiles": [float(q) for q in TUNING_Q],
            }
            entry["predictionArtifactIdentity"] = legacy_identity
            entry["fitIdentitySha256"] = replay.canonical_sha256(
                legacy_identity)
        _, legacy_selection = _select(block, legacy_cache, store)
        self.assertTrue(legacy_selection["legacyDiagnosticFitEvidence"])
        self.assertEqual(legacy_selection["diagnosticFallbackReason"],
                         "legacy_diagnostic_missing_producing_fit_evidence")
        self.assertEqual(legacy_selection["fitEvidenceValidation"]
                         ["selectionFitEvidenceStatus"],
                         "legacy_diagnostic_missing_producing_fit_evidence")
        self.assertTrue(legacy_selection["diagnosticOnly"])
        self.assertFalse(legacy_selection["authoritativeTuningEvidence"])
        self.assertTrue(oof._validate_tuning_selection_membership(
            legacy_selection, block, require_authoritative=False,
            evaluated_outcome_ids=[]))
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_tuning_selection_membership(
                legacy_selection, block, require_authoritative=True,
                evaluated_outcome_ids=[])
        self.assertEqual(context.exception.code,
                         "non_authoritative_fit_evidence")
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, legacy_cache, store, evidence_kind="real")
        self.assertEqual(context.exception.code,
                         "tuning_fit_evidence_missing")

    def test_quantile_order_weights_alternate_score_and_retained_arrays(self):
        row, store, actual, record, predictions, block = \
            _base_tuning_setup()
        cache = _build_cache([record], predictions)
        snapshot = {
            key: {
                label: np.asarray(values, dtype=np.float64).copy()
                for label, values in entry["predictions"].items()
            }
            for key, entry in cache[1]["configs"].items()
        }
        with mock.patch.object(
                md, "_fit_one_quantile",
                side_effect=AssertionError("no new fit during selection")):
            selected, selection = _select(block, cache, store)
        # Retained exact prediction arrays were neither mutated nor refitted.
        for key, entry in cache[1]["configs"].items():
            for label, original in snapshot[key].items():
                np.testing.assert_array_equal(
                    entry["predictions"][label], original)
            self.assertEqual(
                entry["predictionsContentSha256"],
                oof._tuning_predictions_hash(
                    cache[1]["predictionRecords"], entry["predictions"],
                    TUNING_Q))
        pred_evidence = selection["predictionEvidence"]
        self.assertEqual(
            selection["scoringWeightsSha256"],
            md.canonical_scoring_weights_sha256(WEIGHTS))
        self.assertEqual(
            pred_evidence["tuningQuantiles"], [float(q) for q in TUNING_Q])
        for name, entry in pred_evidence["configPredictions"].items():
            fold = entry["fold"]
            max_leaf = entry["maxLeafNodes"]
            min_leaf = entry["minSamplesLeaf"]
            self.assertEqual(name, f"fold{fold}:{max_leaf}x{min_leaf}")
            identity = entry["predictionArtifactIdentity"]
            self.assertEqual(
                identity["tuningQuantiles"], [float(q) for q in TUNING_Q])
            self.assertEqual(
                identity["quantileLabels"],
                [str(float(q)) for q in TUNING_Q])
            self.assertEqual(
                entry["predictionSetId"],
                f"tuningpred:{fold}:{max_leaf}x{min_leaf}:"
                f"{entry['predictionsContentSha256'][:16]}")
            self.assertEqual(
                identity["scoringWeightsSha256"],
                md.canonical_scoring_weights_sha256(WEIGHTS))
            self.assertEqual(entry["fitEvidenceStatus"], "validated")

        # Reordered quantile list in the producing-fit identity is rejected.
        key = (2, 1)
        order_tampered = copy.deepcopy(cache)
        identity = order_tampered[1]["configs"][key][
            "predictionArtifactIdentity"]
        identity["tuningQuantiles"] = list(
            reversed(identity["tuningQuantiles"]))
        identity, identity_sha = _rehash_identity(identity)
        order_tampered[1]["configs"][key][
            "predictionArtifactIdentity"] = identity
        order_tampered[1]["configs"][key]["fitIdentitySha256"] = identity_sha
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, order_tampered, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_mismatch")
        self.assertIn("tuningQuantiles", str(context.exception))

        # Quantile label order must match the numeric quantile order.
        label_tampered = copy.deepcopy(cache)
        identity = label_tampered[1]["configs"][key][
            "predictionArtifactIdentity"]
        identity["quantileLabels"] = list(
            reversed(identity["quantileLabels"]))
        identity, identity_sha = _rehash_identity(identity)
        label_tampered[1]["configs"][key][
            "predictionArtifactIdentity"] = identity
        label_tampered[1]["configs"][key]["fitIdentitySha256"] = identity_sha
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, label_tampered, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_mismatch")
        self.assertIn("quantileLabels", str(context.exception))

        # Evaluation weight change in the cached prediction record.
        weight_tampered = copy.deepcopy(cache)
        weight_tampered[1]["predictionRecords"][0]["weight"] = 2.5
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, weight_tampered, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_mismatch")
        self.assertIn("predictionRecordsSha256",
                      str(context.exception))

        # Alternate scoring identity must match the selector's exact weights.
        alt_weights = dict(WEIGHTS)
        alt_weights["pts"] = float(alt_weights["pts"]) + 1.0
        alt_sha = md.canonical_scoring_weights_sha256(alt_weights)
        score_tampered = copy.deepcopy(cache)
        identity = score_tampered[1]["configs"][key][
            "predictionArtifactIdentity"]
        identity["producerFit"]["scoringWeightsSha256"] = alt_sha
        identity["scoringWeightsSha256"] = alt_sha
        identity, identity_sha = _rehash_identity(identity)
        score_tampered[1]["configs"][key][
            "predictionArtifactIdentity"] = identity
        score_tampered[1]["configs"][key]["fitIdentitySha256"] = identity_sha
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, score_tampered, store)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_mismatch")
        self.assertIn("alternate scoring identity",
                      str(context.exception))

    def test_changed_later_label_revision_and_reused_outcome(self):
        earlier = _row(TUNING_PLAYER, TUNING_DAY, TUNING_GAME, points=20,
                       known_from=LABEL_AVAILABLE,
                       known_until="2026-11-10T10:00:00+00:00",
                       current=False)
        actual_earlier = _outcome_score(earlier)
        later = _row(TUNING_PLAYER, TUNING_DAY, TUNING_GAME, points=40,
                     known_from="2026-11-10T10:00:00+00:00", current=True)
        store = _store([earlier, later])
        record = _tuning_record(day=TUNING_DAY, origin=TUNING_ORIGIN,
                                game=TUNING_GAME, player=TUNING_PLAYER, fold=1)
        predictions = {
            "2x1": {str(float(q)): [actual_earlier] for q in TUNING_Q},
            "3x1": {str(float(q)): [actual_earlier + 6.0] for q in TUNING_Q},
        }
        block = _block(block_id="probe", fold=2,
                       origin="2026-11-01T12:00:00+00:00")
        cache = _build_cache([record], predictions)
        selected, selection = _select(block, cache, store)
        self.assertEqual(selected["max_leaf_nodes"], 2)
        evidence = selection["sourceLabelEvidence"]
        self.assertEqual(len(evidence), 1)
        self.assertAlmostEqual(evidence[0]["labelValue"], actual_earlier)
        self.assertTrue(evidence[0]["laterCorrectionExcluded"])
        self.assertTrue(evidence[0]["preservesEarlierRevision"])
        self.assertEqual(
            selection["sourceLabelEvidenceSha256"],
            replay.canonical_sha256(evidence))

        # A changed later label revision never alters the earlier selection.
        later_changed = _row(
            TUNING_PLAYER, TUNING_DAY, TUNING_GAME, points=5,
            known_from="2026-11-12T10:00:00+00:00", current=True)
        store_changed = _store([earlier, later_changed])
        selected_changed, selection_changed = _select(
            block, cache, store_changed)
        self.assertEqual(selected_changed, selected)
        self.assertEqual(selection_changed["predictionEvidenceSha256"],
                         selection["predictionEvidenceSha256"])
        self.assertEqual(
            selection_changed["sourceLabelEvidence"][0]["labelValue"],
            actual_earlier)
        self.assertEqual(
            selection_changed["sourceLabelEvidence"][0]["labelRevisionId"],
            selection["sourceLabelEvidence"][0]["labelRevisionId"])

        # An earlier label only available after the selection cutoff is
        # excluded and the predeclared default is retained.
        late_only = _row(
            TUNING_PLAYER, TUNING_DAY, TUNING_GAME, points=20,
            known_from="2026-11-05T10:00:00+00:00", current=True)
        store_late = _store([late_only])
        selected_late, selection_late = _select(block, cache, store_late)
        self.assertEqual(
            selection_late["selectionMode"],
            "predeclared_default_no_earlier_tuning_records")
        self.assertEqual(selection_late["sourceFolds"], [])
        self.assertEqual(selection_late["sourceCaseCount"], 0)
        self.assertEqual(selection_late["sourceLabelEvidence"], [])
        self.assertIn("label_known_after_information_cutoff",
                      selection_late["excludedLabelCounts"])

        # A reused source outcome overlapping block validation is rejected.
        block_overlap = copy.deepcopy(block)
        block_overlap["validationOutcomeIds"] = [record["outcomeId"]]
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block_overlap, cache, store)
        self.assertEqual(context.exception.code, "tuning_outcome_overlap")
        pred = _prediction_record(day=TUNING_DAY, origin=TUNING_ORIGIN,
                                  game=TUNING_GAME, player=TUNING_PLAYER,
                                  fold=1)
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._build_calibration_for_block(
                block_overlap, [pred], source_folds=[1], weights=WEIGHTS,
                revision_store=store, evidence_kind="synthetic_fixture",
                execution_timestamp=FIXED_TS)
        self.assertEqual(context.exception.code,
                         "calibration_outcome_overlap")

        # A repeated outcome across two prediction origins is normalized to
        # unit weight with D19 producing-fit evidence retained per record.
        valid_manifest = _manifest()
        pred1 = _prediction_record(
            day=TUNING_DAY, origin="2026-10-08T12:00:00+00:00",
            game=TUNING_GAME, player=TUNING_PLAYER, fold=1, weight=2.0)
        pred2 = _prediction_record(
            day=TUNING_DAY, origin=TUNING_ORIGIN,
            game=TUNING_GAME, player=TUNING_PLAYER, fold=1, weight=3.0)
        rec1 = _calibration_source_record(pred1, manifest=valid_manifest)
        rec2 = _calibration_source_record(pred2, manifest=valid_manifest)
        summary, cal_block = oof._build_calibration_for_block(
            block, [rec1, rec2], source_folds=[1], weights=WEIGHTS,
            revision_store=store, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        self.assertEqual(summary["sampleCaseCount"], 2)
        self.assertEqual(summary["distinctOutcomeCount"], 1)
        self.assertEqual(cal_block["weightSum"], 1.0)
        weights = sorted(
            round(item["weight"], 6)
            for item in cal_block["labelEvidence"]["labelRevisions"])
        self.assertEqual(weights, [0.4, 0.6])
        self.assertTrue(summary["producingFitEvidenceValidated"])
        self.assertTrue(summary["allProducingFitsAuthoritative"])

    def test_leading_trailing_source_folds_and_confirmation_boundaries(self):
        row1 = _row(TUNING_PLAYER, TUNING_DAY, TUNING_GAME, points=20,
                    known_from=LABEL_AVAILABLE)
        actual1 = _outcome_score(row1)
        day2, origin2, game2, player2 = (
            "2026-11-10", "2026-11-09T12:00:00+00:00", "0022600102", "92102")
        row2 = _row(player2, day2, game2, points=24,
                    known_from="2026-11-11T12:00:00+00:00")
        actual2 = _outcome_score(row2)
        store = _store([row1, row2])
        record1 = _tuning_record(
            day=TUNING_DAY, origin=TUNING_ORIGIN, game=TUNING_GAME,
            player=TUNING_PLAYER, fold=1)
        record2 = _tuning_record(
            day=day2, origin=origin2, game=game2, player=player2, fold=2)
        predictions = {
            "2x1": {str(float(q)): [actual1, actual2] for q in TUNING_Q},
            "3x1": {str(float(q)): [actual1 + 5.0, actual2 + 5.0]
                    for q in TUNING_Q},
        }
        manifests = {
            1: _manifest(),
            2: _manifest(cutoff="2026-11-01T12:00:00+00:00",
                         available_at="2026-10-31T12:00:00+00:00"),
        }
        cache = _build_cache(
            [record1, record2], predictions, manifests=manifests)
        block = _block(block_id="probe3", fold=3,
                       origin="2026-12-01T12:00:00+00:00",
                       day="2026-12-01")
        selected, selection = _select(
            block, cache, store, earlier_folds=[1, 2])
        self.assertEqual(selection["sourceFolds"], [1, 2])
        statuses = selection["fitEvidenceValidation"]["sourceFits"]
        self.assertEqual(
            sorted(statuses),
            ["fold1:2x1", "fold1:3x1", "fold2:2x1", "fold2:3x1"])
        self.assertTrue(all(item["status"] == "validated"
                            for item in statuses.values()))
        self.assertTrue(selection["fitEvidenceValidation"]
                        ["allProducerFitsAuthoritative"])
        self.assertTrue(oof._validate_tuning_selection_membership(
            selection, block, evaluated_outcome_ids=[]))
        # Both the leading (fold 1) and trailing (fold 2) source prediction
        # sets are validated, not only intermediate folds.
        for key in ("fold1:2x1", "fold2:2x1"):
            tampered = copy.deepcopy(cache)
            fold = 1 if key.startswith("fold1") else 2
            identity = tampered[fold]["configs"][(2, 1)][
                "predictionArtifactIdentity"]
            identity["producerFit"]["executionTimestamp"] = (
                "2026-10-02T12:00:00+00:00")
            with self.assertRaises(oof.DirectOOFError) as context:
                _select(block, tampered, store, earlier_folds=[1, 2])
            self.assertEqual(context.exception.code,
                             "tuning_fit_identity_hash_mismatch")
        for key in ("fold1:2x1", "fold2:2x1"):
            tampered_selection = copy.deepcopy(selection)
            pred_evidence = tampered_selection["predictionEvidence"]
            pred_evidence["configPredictions"][key][
                "predictionArtifactIdentity"]["producerFit"][
                "executionTimestamp"] = "2026-10-02T12:00:00+00:00"
            tampered_selection["predictionEvidenceSha256"] = (
                replay.canonical_sha256(pred_evidence))
            with self.assertRaises(oof.DirectOOFError) as context:
                oof._validate_tuning_selection_membership(
                    tampered_selection, block, require_authoritative=False,
                    evaluated_outcome_ids=[])
            self.assertEqual(context.exception.code,
                             "tuning_fit_identity_hash_mismatch")
        # A trailing fold whose producing fit postdates its prediction origin
        # is leakage even when the selecting block origin is later.
        leaky_fold2_manifest = _manifest(
            cutoff="2026-11-15T12:00:00+00:00",
            available_at="2026-11-14T12:00:00+00:00")
        leaky_cache = _build_cache(
            [record1, record2], predictions,
            manifests={1: manifests[1], 2: leaky_fold2_manifest})
        with self.assertRaises(oof.DirectOOFError) as context:
            _select(block, leaky_cache, store, earlier_folds=[1, 2])
        self.assertEqual(context.exception.code,
                         "tuning_fit_cutoff_leakage")

        # Leading/trailing confirmation-window cases cannot enter a
        # pre-confirmation block's calibration or tuning sources.
        self.assertEqual(mf.split_for_corrected_date("2026-12-16"),
                         "confirmation")
        self.assertEqual(mf.split_for_corrected_date("2027-01-31"),
                         "confirmation")
        conf_rows = [
            _row("92103", "2026-12-16", "0022600103", points=18,
                 known_from="2026-12-17T12:00:00+00:00"),
            _row("92104", "2027-01-31", "0022600104", points=18,
                 known_from="2027-02-01T12:00:00+00:00"),
        ]
        store_conf = _store([row1, row2, *conf_rows])
        dev_block = _block(block_id="dev_probe", fold=5,
                           origin="2026-12-01T12:00:00+00:00",
                           day="2026-12-01")
        conf_preds = [
            _prediction_record(
                day="2026-12-16", origin="2026-12-15T12:00:00+00:00",
                game="0022600103", player="92103", fold=4),
            _prediction_record(
                day="2027-01-31", origin="2027-01-30T12:00:00+00:00",
                game="0022600104", player="92104", fold=4),
        ]
        conf_summary, conf_block = oof._build_calibration_for_block(
            dev_block, conf_preds, source_folds=[1, 2, 4], weights=WEIGHTS,
            revision_store=store_conf, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        self.assertEqual(conf_summary["sourceCaseCount"], 0)
        self.assertEqual(
            conf_summary["excludedLabelCounts"].get(
                "target_date_not_strictly_before_evaluated_block"), 2)
        self.assertEqual(conf_block["mode"], md.CALIBRATION_MODE_NONE)


def _calibration_source_record(pred, *, manifest):
    """Enrich a calibration source prediction record with D19 identity."""
    enriched = dict(pred)
    enriched["blockId"] = "fold_1_probe"
    manifest_sha = replay.canonical_sha256(manifest)
    set_sha = replay.canonical_sha256({
        "syntheticCalibrationSet": pred["predictionContentSha256"]})
    enriched["predictionSetSha256"] = set_sha
    enriched["rawFitManifestSha256"] = manifest_sha
    enriched["sourceFitManifestSha256"] = manifest_sha
    identity = _identity(
        manifest, [enriched], set_sha, enriched["predictionSetId"],
        config=md.normalize_model_config({"max_iter": 1}),
        fold=int(enriched["fold"]), block_id="fold_1_probe",
        tuning_quantiles=None)
    enriched["predictionArtifactIdentity"] = identity
    enriched["predictionArtifactIdentitySha256"] = replay.canonical_sha256(
        identity)
    enriched["producerFitEvidenceVersion"] = (
        md.PRODUCING_FIT_EVIDENCE_VERSION)
    enriched["producerFitId"] = identity["producerFitId"]
    enriched["producerFitSha256"] = identity["producerFitSha256"]
    enriched["producerFitManifestSha256"] = identity[
        "producerFitManifestSha256"]
    enriched["producerFitAuthoritative"] = bool(
        identity["fitManifestAuthoritative"])
    enriched["producingFitInformationCutoff"] = identity[
        "fitInformationCutoff"]
    enriched["producingFitMaxInputAvailability"] = identity[
        "fitMaxInputAvailability"]
    return enriched


class D19ExportIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="d19-direct-oof-")
        cls.root = Path(cls.tmp.name)
        cls.data = build_synthetic_fixture()
        cls.cases = cls.data["cases"]
        cls.outcomes = cls.data["outcomes"]
        cls.manifest = cls.data["manifest"]
        cls.store = cls.data["store"]
        cls.features = cls.data["features"]
        cls.weights = cls.data["scoring_weights"]
        cls.scoring_version = model.scoring_version(cls.weights)
        cls.dataset_dir = cls.root / "dataset"
        mf.write_feature_dataset(
            cls.dataset_dir, cls.cases, cls.outcomes,
            manifest=cls.manifest)
        cls.read_dataset = mf.read_feature_dataset(cls.dataset_dir)
        cls.export_dir = cls.root / "export"
        cls.summary = oof.fit_and_export_corrected_oof(
            cls.read_dataset["cases"], cls.read_dataset["outcomes"],
            feature_matrix=cls.read_dataset["features"],
            dataset_manifest=cls.manifest,
            corrected_manifest=cls.manifest,
            output_dir=cls.export_dir,
            scoring_weights=cls.weights, draw_count=320,
            evidence_kind="synthetic_fixture",
            revision_store=cls.store,
            model_config_overrides={"max_iter": 1},
            execution_timestamp=FIXED_EXECUTION_TS)
        cls.loaded = oof.load_corrected_oof_export(cls.export_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_export_and_public_load_attach_producing_fit_evidence(self):
        payload = self.loaded["payload"]
        weights_sha = md.canonical_scoring_weights_sha256(self.weights)
        tuning = payload["tuningSelections"]
        self.assertEqual(len(tuning), len(payload["fitBlocks"]))
        for selection, block in zip(tuning, payload["fitBlocks"]):
            self.assertEqual(
                selection["producingFitEvidenceVersion"],
                md.PRODUCING_FIT_EVIDENCE_VERSION)
            self.assertFalse(selection["legacyDiagnosticFitEvidence"])
            self.assertIsNone(selection["diagnosticFallbackReason"])
            if selection["sourceFolds"]:
                self.assertTrue(selection["fitEvidenceValidation"]
                                ["allProducerFitsAuthoritative"])
                self.assertEqual(selection["selectionMode"],
                                 "earlier_folds_pinball")
                self.assertEqual(
                    selection["fitEvidenceValidation"]
                    ["selectionFitEvidenceStatus"], "validated")
                for name, entry in selection["predictionEvidence"][
                        "configPredictions"].items():
                    identity = entry["predictionArtifactIdentity"]
                    self.assertEqual(
                        identity["producerFitEvidenceVersion"],
                        md.PRODUCING_FIT_EVIDENCE_VERSION)
                    self.assertEqual(
                        identity["predictionContractVersion"],
                        oof.DIRECT_TUNING_PREDICTION_VERSION)
                    self.assertEqual(
                        identity["tuningQuantiles"],
                        [float(q) for q in md.TUNING_QUANTILES])
                    self.assertEqual(
                        identity["quantileLabels"],
                        [str(float(q)) for q in md.TUNING_QUANTILES])
                    self.assertEqual(
                        identity["scoringVersion"], self.scoring_version)
                    self.assertEqual(
                        identity["scoringWeightsSha256"], weights_sha)
                    for field in md.PRODUCING_FIT_REQUIRED_FIELDS:
                        self.assertIn(field, identity["producerFit"])
                    self.assertEqual(entry["fitEvidenceStatus"], "validated")
                    self.assertTrue(entry["producerFitAuthoritative"])
                    self.assertEqual(
                        entry["predictionSetId"],
                        f"tuningpred:{entry['fold']}:"
                        f"{entry['maxLeafNodes']}x{entry['minSamplesLeaf']}:"
                        f"{entry['predictionsContentSha256'][:16]}")
            self.assertTrue(oof._validate_tuning_selection_membership(
                selection, block, evaluated_outcome_ids=[],
                weights=self.weights))
        for cal_map in payload["calibrationMaps"]:
            if cal_map["mode"] == md.CALIBRATION_MODE_NONE:
                continue
            self.assertTrue(cal_map["producingFitEvidenceValidated"])
            self.assertFalse(cal_map["legacyDiagnosticFitEvidence"])
            self.assertTrue(cal_map["allProducingFitsAuthoritative"])
            cal_block = cal_map["calibrationBlock"]
            self.assertEqual(
                cal_block["legacyMissingProducingFitEvidenceCount"], 0)
            self.assertEqual(
                cal_block["producingFitEvidenceEntryCount"],
                cal_block["sampleCaseCount"])
            self.assertTrue(cal_block["allProducingFitsAuthoritative"])
            self.assertFalse(cal_block["authoritativeFitEligible"])
            self.assertTrue(cal_block["diagnosticOnly"])
            for revision in cal_block["labelEvidence"]["labelRevisions"]:
                self.assertEqual(
                    revision["producerFitEvidenceStatus"], "validated")
                self.assertIs(revision["producerFitAuthoritative"], True)
                self.assertEqual(
                    revision["producerFitEvidenceVersion"],
                    md.PRODUCING_FIT_EVIDENCE_VERSION)
                self.assertEqual(
                    revision["predictionArtifactIdentitySha256"],
                    replay.canonical_sha256(
                        revision["predictionArtifactIdentity"]))
        self.assertEqual(
            payload["prospectiveBlocks"]["prospectiveOutcomesEvaluated"], 0)
        conf_start, conf_end = mf.CORRECTED_CONFIRMATION_WINDOW
        targets = [str(item)[:10]
                   for item in self.loaded["arrays"]["targetDates"]]
        self.assertFalse(any(conf_start <= day <= conf_end
                             for day in targets))
        self.assertTrue(all(
            block.get("split") not in ("confirmation", "untouched_holdout")
            for block in payload["fitBlocks"]))

    def test_export_package_validation_rejects_tampered_identity(self):
        payload = self.loaded["payload"]
        arrays = self.loaded["arrays"]
        tunings = payload["tuningSelections"]
        cal_maps = payload["calibrationMaps"]
        blocks = payload["fitBlocks"]
        tuned_index = next(
            i for i, item in enumerate(tunings) if item["sourceFolds"])
        tampered = copy.deepcopy(tunings)
        selection = tampered[tuned_index]
        key = sorted(selection["predictionEvidence"]["configPredictions"])[0]
        selection["predictionEvidence"]["configPredictions"][key][
            "predictionArtifactIdentity"]["producerFit"][
            "executionTimestamp"] = "2026-12-23T00:00:00+00:00"
        selection["predictionEvidenceSha256"] = replay.canonical_sha256(
            selection["predictionEvidence"])
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_exported_arrays_and_membership(
                arrays, blocks, tampered, cal_maps, weights=self.weights)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_hash_mismatch")

        order_tampered = copy.deepcopy(tunings)
        order_selection = order_tampered[tuned_index]
        order_selection["tuningQuantiles"] = list(reversed(
            order_selection["tuningQuantiles"]))
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_exported_arrays_and_membership(
                arrays, blocks, order_tampered, cal_maps,
                weights=self.weights)
        self.assertEqual(context.exception.code,
                         "tuning_fit_identity_mismatch")

        cal_index = next(
            i for i, item in enumerate(cal_maps)
            if item["mode"] == md.CALIBRATION_MODE_PIT)
        bad_maps = copy.deepcopy(cal_maps)
        cal_map = bad_maps[cal_index]
        cal_block = cal_map["calibrationBlock"]
        revisions = cal_block["labelEvidence"]["labelRevisions"]
        revisions[0]["producingFitInformationCutoff"] = (
            "2026-02-01T12:00:00+00:00")
        evidence_sha = md.calibration_label_evidence_sha256(revisions)
        cal_block["labelEvidenceSha256"] = evidence_sha
        cal_block["labelEvidence"]["labelRevisionsSha256"] = evidence_sha
        cal_block["calibrationArtifactSha256"] = (
            md._calibration_artifact_hash(cal_block))
        cal_map["calibrationArtifactSha256"] = cal_block[
            "calibrationArtifactSha256"]
        cal_map["labelEvidenceSha256"] = evidence_sha
        cal_map["sourceLabelEvidenceSha256"] = evidence_sha
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_calibration_membership(
                cal_map, blocks[cal_index])
        self.assertEqual(context.exception.code,
                         "invalid_calibration_membership")

    def test_builder_rejects_overlapping_evaluated_outcome(self):
        cases = self.data["cases"]
        outcomes = self.data["outcomes"]
        features = self.data["features"]
        pred_case = copy.deepcopy(self.data["fold_cases"]["1"][0][0])
        x_selected = md._select_feature_matrix(cases, features)
        case_index = {str(case["caseId"]): idx
                      for idx, case in enumerate(cases)}
        training_case = copy.deepcopy(pred_case)
        training_case["targetDate"] = "2026-01-02"
        outcome_id = str(pred_case["outcomeId"])
        block = {
            "blockId": "fold_1_overlap_probe",
            "blockKind": "earlier_fold",
            "fold": 1,
            "fitCutoff": "2026-01-03T12:00:00+00:00",
            "cohortEntries": [{"case": pred_case, "weight": 1.0}],
            "validationOutcomeIds": [outcome_id],
        }
        prep = {
            "snapshot": {
                "inputs": [],
                "snapshotSha256": replay.canonical_sha256(
                    {"synthetic": "snapshot"}),
            },
            "snapshotIds": {outcome_id},
            "trainingCases": [training_case],
            "trainingOutcomes": {outcome_id: outcomes[outcome_id]},
            "trainingCaseIdsSha256": replay.canonical_sha256(
                [str(training_case["caseId"])]),
            "trainingExclusionCounts": {},
            "xSelected": x_selected,
            "caseIndex": case_index,
            "trainingFeatureMatrix": np.asarray(
                [x_selected[case_index[str(pred_case["caseId"])]]],
                dtype=np.float32),
        }
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._build_tuning_cache(
                [block], {block["blockId"]: prep}, outcomes, self.weights,
                ((2, 1),), md.TUNING_QUANTILES, {"max_iter": 1},
                evidence_kind="synthetic_fixture",
                require_authoritative=False,
                execution_timestamp=FIXED_EXECUTION_TS)
        self.assertEqual(context.exception.code,
                         "tuning_training_outcome_overlap")


if __name__ == "__main__":
    unittest.main()
