"""C21b acceptance tests: forest tuning uses label revisions known at cutoff.

All fixtures here are synthetic contract data explicitly labelled
``synthetic_fixture`` / non-authoritative.  No real tuning result, real
authority, activation or release-gate claim is produced.
"""
from __future__ import annotations

import copy
import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import ml_features as mf
from . import ml_forest as ff
from . import ml_forest_oof as fo
from . import ml_replay as mr
from . import replay_origin as replay
from .test_ml_forest_oof import (
    _build_fixture as _build_a08_fixture,
    _coherent_counts,
    _make_released_fixture_provider,
    _outcome_from_row,
    _row,
)


def _synthetic_disposition():
    return fo.forest_evidence_disposition(
        None, {}, evidence_kind="synthetic_fixture", synthetic_only=True)


def _fake_candidate(fit_key, *, fit_max="2025-12-01T12:00:00+00:00",
                    training_cutoff="2025-12-15T00:00:00+00:00"):
    return SimpleNamespace(
        fit_id=f"fake-fit:{fit_key}",
        training_cutoff=training_cutoff,
        fit_manifest={
            "authoritative": False,
            "maxInputAvailability": fit_max,
        })


def _pred_row(case_id, outcome_id, draws, *, target_date="2026-01-05",
              origin="2026-01-04T12:00:00+00:00", game_id=None,
              player_id=None, case_weight=1.0, usable=True, seed=7,
              status=None):
    draws_array = (np.asarray(draws, dtype=np.float64)
                   if usable else None)
    return {
        "caseId": str(case_id),
        "outcomeId": str(outcome_id),
        "origin": origin,
        "targetDate": target_date,
        "gameId": game_id if game_id is not None else f"g-{case_id}",
        "playerId": player_id if player_id is not None else f"p-{case_id}",
        "caseWeight": float(case_weight),
        "seed": int(seed),
        "featureDigest": "f" * 64,
        "status": status or ("usable" if usable else "excluded"),
        "reason": None if usable else "test_missing_prediction",
        "overrideApplied": False,
        "support": {},
        "scoreDraws": draws_array,
        "scoreDrawsDigest": (
            ff._array_sha256(draws_array, np.float64)
            if draws_array is not None else None),
        "usableForScoring": bool(usable),
        "captureStatus": "captured" if usable else "excluded_or_unavailable",
    }


def _engineered_tuning(configs, fold_predictions, *,
                       disposition=None, scoring_weights=None,
                       scoring_version=None, fit_max="2025-12-01T12:00:00+00:00",
                       fold_overrides=None, label_resolver=None,
                       revision_store=None, outcomes=None,
                       prediction_cache_root=None):
    """Build a C21b cutoff-bound tuning ledger from explicit prediction rows."""
    disposition = disposition or _synthetic_disposition()
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = scoring_version or mr.PRIMARY_SCORING_VERSION
    fold_overrides = fold_overrides or {}
    tuning = {
        "tuningEvidenceVersion": fo.FOREST_TUNING_EVIDENCE_VERSION,
        "cutoffBoundLedger": True,
        "scoringWeights": scoring_weights,
        "evidenceDisposition": disposition,
        "_configs": [dict(config) for config in configs],
        "_predictionsByConfigFold": {},
        "_foldContexts": {},
        "_gradeCache": {},
        "_cacheStats": {"gradeCacheHits": 0, "gradeCacheMisses": 0,
                        "regradesWithoutRefitCount": 0},
    }
    for fold, per_config in fold_predictions.items():
        override = fold_overrides.get(fold) or {}
        descriptor = {
            "blockId": f"fold_{fold}",
            "fitFold": int(fold),
            "validationStart": override.get("validationStart", "2026-01-01"),
            "validationEnd": override.get("validationEnd", "2026-01-12"),
            "fitCutoff": override.get(
                "fitCutoff", "2025-12-29T11:59:59.999999+00:00"),
            "earliestValidationOrigin": override.get(
                "earliestValidationOrigin", "2025-12-29T12:00:00+00:00"),
            "thresholds": list(override.get("thresholds", [10.0])),
        }
        tuning["_foldContexts"][int(fold)] = {
            "descriptor": descriptor,
            "validationCases": [],
            "outcomes": override.get("outcomes", outcomes),
            "revisionStore": override.get("revisionStore", revision_store),
            "labelResolver": override.get("labelResolver", label_resolver),
            "completionCheck": override.get("completionCheck"),
            "evidenceDisposition": disposition,
            "requireAuthoritative": False,
            "scoringWeights": scoring_weights,
            "validationStart": descriptor["validationStart"],
            "validationEnd": descriptor["validationEnd"],
            "thresholds": descriptor["thresholds"],
        }
        for config in configs:
            cfg_key = fo._config_key(config)
            rows = [dict(row) for row in per_config[cfg_key]]
            candidate = _fake_candidate(
                f"{cfg_key[0]}-{cfg_key[1]}-fold-{fold}", fit_max=fit_max,
                training_cutoff=descriptor["fitCutoff"])
            meta = fo._prediction_artifact_metadata(
                candidate, rows, config=config, fold=fold,
                block_id=descriptor["blockId"],
                draw_count=(len(rows[0]["scoreDraws"])
                            if rows and rows[0]["scoreDraws"] is not None
                            else 4),
                scoring_version=scoring_version,
                scoring_weights=scoring_weights)
            if prediction_cache_root is not None:
                meta = fo._persist_prediction_cache_entry(
                    meta, rows, prediction_cache_root)
            tuning["_predictionsByConfigFold"][(cfg_key, int(fold))] = {
                "metadata": meta, "rows": rows}
    return tuning


def _select(tuning, *, earlier, target_block="fold_2", target_fold=2,
            cutoff="2026-01-28T23:59:59.999999+00:00",
            origin="2026-01-29T12:00:00+00:00",
            evaluated_outcome_ids=None, validation_start="2026-01-29",
            validation_end="2026-02-12", require_authoritative=False,
            prediction_artifact_root=None, **kwargs):
    return fo.select_frozen_config_for_block(
        tuning, earlier_fold_numbers=earlier, target_block_id=target_block,
        target_fit_fold=target_fold, target_block_cutoff=cutoff,
        target_validation_origin=origin,
        target_evaluated_outcome_ids=evaluated_outcome_ids or [],
        target_validation_start=validation_start,
        target_validation_end=validation_end,
        require_authoritative=require_authoritative,
        prediction_artifact_root=prediction_artifact_root, **kwargs)


def _build_correction_fixture(*, x_pts=16, y_pts=47,
                              x_known_from=None, y_known_from=None,
                              retain_prior=True, outcomes_override=None):
    """Build A08 fixture with a fold-1 game corrected after fold-2 cutoff."""
    base = _build_a08_fixture()
    cases = base["cases"]
    outcomes = copy.deepcopy(outcomes_override
                             if outcomes_override is not None
                             else base["outcomes"])
    rows = copy.deepcopy(base["rows"])
    target = next(row for row in rows if row["date"] == "2026-01-05")
    day, game, player = target["date"], target["game"], target["player"]
    oid = mf.outcome_id(day, game, player)
    correction_known = y_known_from or "2026-02-01T12:00:00+00:00"
    original_known = x_known_from or "2026-01-06T12:00:00+00:00"
    original = _row(
        player, day, game, x_pts, team=target["team"],
        minutes=target["min"], starter=bool(target["starter"]),
        known_from=original_known)
    original["current"] = False
    original["known_until"] = correction_known
    correction = _row(
        player, day, game, y_pts, team=target["team"],
        minutes=target["min"], starter=bool(target["starter"]),
        known_from=correction_known)
    correction["current"] = True
    new_rows = []
    for row in rows:
        if (row["game"], row["player"], row["date"]) == (game, player, day):
            if retain_prior:
                new_rows.append(original)
            new_rows.append(correction)
        else:
            new_rows.append(row)
    store = mf._c25_engineering_sqlite_fixture_store(new_rows)
    outcomes[oid] = _outcome_from_row(correction)
    manifest = mr.build_corrected_split_manifest(
        copy.deepcopy(cases), outcomes, store=store,
        require_authoritative=True, include_membership_entries=True,
        include_outcome_ids=True,
        execution_timestamp="2026-12-21T00:00:00+00:00",
        generated_at_utc="2026-12-21T00:00:00Z",
        validate_each_case=False)
    return {
        "cases": cases,
        "outcomes": outcomes,
        "rows": new_rows,
        "store": store,
        "manifest": manifest,
        "outcomeId": oid,
        "gameId": game,
        "playerId": player,
        "targetDate": day,
        "originalKnownFrom": original_known,
        "correctionKnownFrom": correction_known,
        "originalRow": original,
        "correctionRow": correction,
    }


def _run_oof_on_fixture(fixture, root, *, target_blocks=("fold_2", "fold_3"),
                        grid=((1, 1), (2, 1)), require_authoritative=True,
                        evidence_kind="synthetic_fixture",
                        synthetic_only=True):
    return fo.run_corrected_forest_oof(
        fixture["cases"], fixture["outcomes"],
        corrected_manifest=fixture["manifest"],
        revision_store=fixture["store"], target_blocks=target_blocks,
        grid=grid,
        base_config={"nEstimators": 2, "maxFeatures": 1.0, "nJobs": 1},
        tuning_draw_count=4, export_draw_count=8,
        artifact_dir=Path(root) / "artifacts",
        export_dir=Path(root) / "export",
        evidence_kind=evidence_kind, synthetic_only=synthetic_only,
        require_authoritative=require_authoritative,
        execution_timestamp="2026-12-21T00:00:00+00:00",
        created_at_utc="2026-12-21T00:00:00Z",
        sample_limit_per_block=0)


class ForestTuningCutoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="c21b-tests-")
        cls.tmp = Path(cls._tmp.name)
        cls.fixture = _build_correction_fixture()
        cls.main_root = cls.tmp / "main"
        cls.result = _run_oof_on_fixture(
            cls.fixture, cls.main_root,
            target_blocks=fo.DEFAULT_OOF_TARGET_BLOCKS)
        cls.blocks = {
            block["blockId"]: block for block in cls.result["blocks"]}
        cutoff = "2026-01-28T23:59:59.999999+00:00"
        origin = "2026-01-29T12:00:00+00:00"
        x_resolution = cls.fixture["store"].resolve_as_of(
            cls.fixture["gameId"], cls.fixture["playerId"],
            cls.fixture["targetDate"], cutoff, require_authoritative=True)
        y_resolution = cls.fixture["store"].resolve_as_of(
            cls.fixture["gameId"], cls.fixture["playerId"],
            cls.fixture["targetDate"], "2026-02-25T23:59:59.999999+00:00",
            require_authoritative=True)
        cls.x_score = mf.score_outcome(x_resolution["outcome"], mr.PRIMARY_WEIGHTS)
        cls.y_score = mf.score_outcome(y_resolution["outcome"], mr.PRIMARY_WEIGHTS)
        cls.x_revision_id = x_resolution["selectedRevision"]["revisionId"]
        cls.y_revision_id = y_resolution["selectedRevision"]["revisionId"]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # ------------------------------------------------------------------
    # Defect reproduction / selection contract
    def test_select_rejects_aggregate_metrics_and_requires_bound_ledger(self):
        configs = [
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 1,
             "minSamplesLeaf": 1},
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 2,
             "minSamplesLeaf": 1},
        ]
        legacy = {
            "_configs": configs,
            "_byConfigFold": {
                ((1, 1), 1): {
                    "fold": 1,
                    "evaluation": {
                        "weightSum": 1.0,
                        "metrics": {"crps": 1.0, "strictBeatBrier": 0.1}}},
            },
        }
        with self.assertRaisesRegex(ValueError, "cutoff-bound"):
            _select(legacy, earlier=[1])
        # Real authority is impossible for fixture/diagnostic evidence.
        rows = [_pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])]
        tuning = _engineered_tuning(
            configs, {1: {fo._config_key(config): [dict(row) for row in rows]
                          for config in configs}},
            label_resolver=lambda row, cutoff, **kwargs: {
                "labelStatus": "authoritative", "eligibleForTuning": True,
                "labelValue": 20.0,
                "labelRevisionId": f"rev-{row['caseId']}",
                "labelRevisionHash": "a" * 64,
                "labelAvailableAt": "2026-01-04T00:00:00+00:00",
            })
        # Missing validation origin cannot be inferred from fold numbers/dates.
        with self.assertRaisesRegex(ValueError, "target validation origin"):
            fo.select_frozen_config_for_block(
                tuning, earlier_fold_numbers=[1], target_block_id="fold_2",
                target_fit_fold=2, target_block_cutoff="2026-01-28T00:00:00Z",
                target_validation_origin=None)
        with self.assertRaisesRegex(ValueError, "authoritative forest tuning"):
            _select(tuning, earlier=[1], require_authoritative=True)

    def test_cutoff_derivation_same_time_and_target_overlap_rejected(self):
        configs = [
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 1,
             "minSamplesLeaf": 1},
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 2,
             "minSamplesLeaf": 1},
        ]
        rows = [_pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])]
        tuning = _engineered_tuning(
            configs, {1: {fo._config_key(config): [dict(row) for row in rows]
                          for config in configs}},
            label_resolver=lambda row, cutoff, **kwargs: {
                "labelStatus": "authoritative", "eligibleForTuning": True,
                "labelValue": 20.0,
                "labelRevisionId": f"rev-{row['caseId']}",
                "labelRevisionHash": "a" * 64,
                "labelAvailableAt": "2026-01-04T00:00:00+00:00",
            })
        # Missing explicit cutoff derives the exact instant just before origin
        # (capped to the previous UTC day when validation starts that date).
        selected = fo.select_frozen_config_for_block(
            tuning, earlier_fold_numbers=[1], target_block_id="fold_2",
            target_fit_fold=2, target_block_cutoff=None,
            target_validation_origin="2026-01-29T12:00:00+00:00",
            target_validation_start="2026-01-29",
            target_validation_end="2026-02-12")
        self.assertEqual(
            selected["targetBlockCutoff"], "2026-01-28T23:59:59.999999+00:00")
        self.assertTrue(selected[
            "cutoffStrictlyBeforeEarliestEvaluatedOrigin"])
        selected_no_start = fo.select_frozen_config_for_block(
            tuning, earlier_fold_numbers=[1], target_block_id="fold_2",
            target_fit_fold=2, target_block_cutoff=None,
            target_validation_origin="2026-01-29T12:00:00+00:00")
        self.assertEqual(
            selected_no_start["targetBlockCutoff"],
            "2026-01-29T11:59:59.999999+00:00")
        # Same-time cutoff (boundary == origin) is rejected.
        with self.assertRaisesRegex(ValueError, "strictly before"):
            _select(tuning, earlier=[1],
                    cutoff="2026-01-29T12:00:00+00:00",
                    origin="2026-01-29T12:00:00+00:00")
        # Cutoff inside/after target validation window rejected.
        with self.assertRaisesRegex(ValueError, "validation start"):
            _select(tuning, earlier=[1],
                    cutoff="2026-01-30T00:00:00+00:00",
                    origin="2026-01-31T12:00:00+00:00",
                    validation_start="2026-01-29")
        # Earlier target date overlapping target validation window rejected.
        overlapping = _engineered_tuning(
            configs, {1: {fo._config_key(config): [
                _pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0],
                          target_date="2026-01-30")]
                for config in configs}},
            label_resolver=lambda row, cutoff, **kwargs: {
                "labelStatus": "authoritative", "eligibleForTuning": True,
                "labelValue": 20.0,
                "labelRevisionId": f"rev-{row['caseId']}",
                "labelRevisionHash": "a" * 64,
                "labelAvailableAt": "2026-01-04T00:00:00+00:00",
            })
        with self.assertRaisesRegex(ValueError, "overlaps target validation"):
            _select(overlapping, earlier=[1],
                    cutoff="2026-01-28T23:59:59.999999+00:00")
        # Overlapping evaluated outcome IDs rejected.
        with self.assertRaisesRegex(ValueError, "overlaps target"):
            _select(tuning, earlier=[1],
                    evaluated_outcome_ids=["2026-01-05|g1|p1"])

    def test_prediction_identity_digest_path_tamper_and_scoring_identity(self):
        configs = [
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 1,
             "minSamplesLeaf": 1},
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 2,
             "minSamplesLeaf": 1},
        ]
        rows_a = [_pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])]
        rows_b = [_pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])]
        cache_root = self.tmp / "cache_validation"
        tuning = _engineered_tuning(
            configs, {1: {
                fo._config_key(configs[0]): rows_a,
                fo._config_key(configs[1]): rows_b}},
            label_resolver=lambda row, cutoff, **kwargs: {
                "labelStatus": "authoritative", "eligibleForTuning": True,
                "labelValue": 20.0,
                "labelRevisionId": f"rev-{row['caseId']}",
                "labelRevisionHash": "a" * 64,
                "labelAvailableAt": "2026-01-04T00:00:00+00:00",
            }, prediction_cache_root=cache_root)
        selection = _select(tuning, earlier=[1],
                            prediction_artifact_root=cache_root)
        self.assertTrue(selection["labelEvidence"][
            "predictionCacheRootSupplied"])
        for artifact in selection["labelEvidence"]["predictionArtifacts"]:
            self.assertIn("path", artifact)
            self.assertEqual(artifact["pathValidation"],
                             "verified_against_root")
            self.assertTrue(Path(artifact["path"]).is_relative_to(
                Path("tuning_predictions")))
        # Tampering cached prediction bytes triggers path/digest rejection.
        artifact = selection["labelEvidence"]["predictionArtifacts"][0]
        target_file = cache_root / artifact["path"] / "scoreDraws.npy"
        original = target_file.read_bytes()
        target_file.write_bytes(original + b"tamper")
        with self.assertRaisesRegex(ValueError, "hash mismatch|size mismatch"):
            _select(tuning, earlier=[1],
                    prediction_artifact_root=cache_root)
        target_file.write_bytes(original)
        # Tampering live prediction draws changes the digest.
        tampered_rows = _engineered_tuning(
            configs, {1: {
                fo._config_key(configs[0]): [
                    _pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])],
                fo._config_key(configs[1]): [
                    _pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])]}},
            label_resolver=lambda row, cutoff, **kwargs: {
                "labelStatus": "authoritative", "eligibleForTuning": True,
                "labelValue": 20.0,
                "labelRevisionId": f"rev-{row['caseId']}",
                "labelRevisionHash": "a" * 64,
                "labelAvailableAt": "2026-01-04T00:00:00+00:00",
            })
        tampered_rows["_predictionsByConfigFold"][
            (fo._config_key(configs[0]), 1)]["rows"][0]["scoreDraws"] = \
            np.asarray([99.0, 99.0], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "digest|identity"):
            _select(tampered_rows, earlier=[1])
        # Wrong scoring identity in prediction metadata rejected.
        wrong_scoring = _engineered_tuning(
            configs, {1: {
                fo._config_key(configs[0]): [
                    _pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])],
                fo._config_key(configs[1]): [
                    _pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])]}},
            label_resolver=lambda row, cutoff, **kwargs: {
                "labelStatus": "authoritative", "eligibleForTuning": True,
                "labelValue": 20.0,
                "labelRevisionId": f"rev-{row['caseId']}",
                "labelRevisionHash": "a" * 64,
                "labelAvailableAt": "2026-01-04T00:00:00+00:00",
            }, scoring_version="alternate-scoring-test")
        with self.assertRaisesRegex(ValueError, "scoring identity|version"):
            _select(wrong_scoring, earlier=[1])
        # Tampered selection ledger self-hash rejected at consumer.
        tampered_selection = copy.deepcopy(selection)
        tampered_selection["selectedWeightedCrps"] = 999.0
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            fo.validate_forest_tuning_evidence(tampered_selection)

    # ------------------------------------------------------------------
    # Actual corrected OOF tuning path
    def test_actual_oof_tuning_uses_prior_revision_and_later_cutoff_y(self):
        fold2 = self.blocks["fold_2"]
        fold3 = self.blocks["fold_3"]
        oid = self.fixture["outcomeId"]
        selection2 = fold2["tuningSelection"]
        selection3 = fold3["tuningSelection"]
        self.assertEqual(selection2["selectionSource"],
                         "grid_selected_on_earlier_folds")
        self.assertEqual(selection2["earlierFoldsUsed"], [1])
        self.assertEqual(selection3["selectionSource"],
                         "grid_selected_on_earlier_folds")
        self.assertEqual(selection3["earlierFoldsUsed"], [1, 2])
        self.assertTrue(selection2["cutoffBoundLedger"])
        self.assertEqual(selection2["targetBlockCutoff"],
                         "2026-01-28T23:59:59.999999+00:00")
        self.assertTrue(selection2[
            "cutoffStrictlyBeforeEarliestEvaluatedOrigin"])
        # fold_2 cutoff is before correction Y: must use retained X revision.
        rec2 = [record for record in
                selection2["labelEvidence"]["byFold"]["1"][
                    "selectedLabelRecords"]
                if record["outcomeId"] == oid]
        self.assertEqual(len(rec2), 3)  # three origins for the same outcome
        self.assertTrue(all(record["labelRevisionId"] ==
                            self.x_revision_id for record in rec2))
        self.assertTrue(all(record["labelValue"] == self.x_score
                            for record in rec2))
        self.assertTrue(all(record["labelKnownFrom"] ==
                            "2026-01-06T12:00:00+00:00"
                            for record in rec2))
        self.assertTrue(all(record["laterCorrectionExcluded"]
                            for record in rec2))
        self.assertTrue(all(record["preservesEarlierRevision"]
                            for record in rec2))
        self.assertTrue(all(abs(record["normalizedWeight"] - 1 / 3) < 1e-9
                            for record in rec2))
        self.assertNotEqual(self.x_score, self.y_score)
        self.assertLessEqual(
            replay.parse_timestamp(selection2["labelEvidence"][
                "maxLabelAvailability"]),
            replay.parse_timestamp(selection2["targetBlockCutoffBoundary"]))
        # fold_3 cutoff is after correction Y: later cutoff grades Y.
        rec3 = [record for record in
                selection3["labelEvidence"]["byFold"]["1"][
                    "selectedLabelRecords"]
                if record["outcomeId"] == oid]
        self.assertEqual(len(rec3), 3)
        self.assertTrue(all(record["labelRevisionId"] ==
                            self.y_revision_id for record in rec3))
        self.assertTrue(all(record["labelValue"] == self.y_score
                            for record in rec3))
        self.assertTrue(all(record["labelKnownFrom"] ==
                            "2026-02-01T12:00:00+00:00"
                            for record in rec3))
        self.assertFalse(any(record["laterCorrectionExcluded"]
                             for record in rec3))
        # Fixture/diagnostic markers propagated through every output path.
        for selection in (selection2, selection3):
            self.assertEqual(selection["evidenceKind"], "synthetic_fixture")
            self.assertTrue(selection["syntheticOnly"])
            self.assertTrue(selection["diagnosticOnly"])
            self.assertTrue(selection["notRealEvidence"])
            self.assertFalse(selection["authoritativeEligible"])
            self.assertFalse(selection["realEvidenceBound"])
            self.assertFalse(selection["activationAllowed"])
        manifest = self.result["runManifest"]
        self.assertTrue(manifest["notRealEvidence"])
        self.assertFalse(manifest["authoritativePointInTime"])
        self.assertEqual(manifest["evidenceDisposition"]["evidenceKind"],
                         "synthetic_fixture")
        self.assertIn("fold_2", manifest["tuning"]["cutoffBoundSelections"])
        export_manifest = json.loads(
            (self.main_root / "export" / "manifest.json").read_text())
        self.assertTrue(export_manifest["notRealEvidence"])
        self.assertFalse(export_manifest["authoritativePointInTime"])
        self.assertEqual(export_manifest["evidenceDisposition"]["evidenceKind"],
                         "synthetic_fixture")
        # Fit artifact manifest records the exact tuning evidence ledger.
        artifact = mr.load_artifact(
            self.main_root / "artifacts" / "fold_2", read_only=True)
        fit_manifest = artifact["manifest"]["fitManifest"]
        self.assertEqual(fit_manifest["tuningSelection"],
                         selection2)
        self.assertEqual(fit_manifest["tuningSelectionSha256"],
                         selection2["tuningEvidenceSha256"])
        self.assertTrue(fit_manifest["tuningSelectionDiagnosticOnly"])
        self.assertFalse(fit_manifest["tuningSelectionAuthoritativeEligible"])
        self.assertEqual(fit_manifest["tuningSelectionMaxLabelAvailability"],
                         selection2["labelEvidence"]["maxLabelAvailability"])
        verified = ff.verify_development_export(self.main_root / "export")
        self.assertTrue(verified["verified"])
        self.assertTrue(verified["oofExtensions"]["tuningEvidenceValidated"])

    def test_late_label_mutation_is_invariant_for_earlier_block(self):
        # Mutate ONLY the late correction Y value; fold_2 selection, fitId,
        # metrics and artifact output must be identical.
        variant_y = _build_correction_fixture(y_pts=12)
        variant_root = self.tmp / "variant_y"
        variant = _run_oof_on_fixture(
            variant_y, variant_root, target_blocks=("fold_2", "fold_3"))
        main_fold2 = self.blocks["fold_2"]
        variant_fold2 = next(
            block for block in variant["blocks"]
            if block["blockId"] == "fold_2")
        self.assertEqual(variant_fold2["tuningSelection"],
                         main_fold2["tuningSelection"])
        self.assertEqual(variant_fold2["fitId"], main_fold2["fitId"])
        self.assertEqual(
            (variant_root / "artifacts" / "fold_2" / "payload.json").read_bytes(),
            (self.main_root / "artifacts" / "fold_2" / "payload.json").read_bytes())
        # Later fold_3 cutoff legitimately changes its graded label/metrics.
        main_fold3 = self.blocks["fold_3"]
        variant_fold3 = next(
            block for block in variant["blocks"]
            if block["blockId"] == "fold_3")
        self.assertNotEqual(
            variant_fold3["tuningSelection"]["labelEvidence"][
                "selectedLabelEvidenceSha256"],
            main_fold3["tuningSelection"]["labelEvidence"][
                "selectedLabelEvidenceSha256"])
        # Changing the earlier X revision changes fold_2 label evidence and
        # metrics, proving earlier selection grades X rather than Y.
        variant_x = _build_correction_fixture(x_pts=8, y_pts=47)
        variant_x_root = self.tmp / "variant_x"
        variant_x_result = _run_oof_on_fixture(
            variant_x, variant_x_root, target_blocks=("fold_2",))
        changed_fold2 = variant_x_result["blocks"][0]["tuningSelection"]
        self.assertNotEqual(
            changed_fold2["labelEvidence"]["selectedLabelEvidenceSha256"],
            main_fold2["tuningSelection"]["labelEvidence"][
                "selectedLabelEvidenceSha256"])
        changed_records = [record for record in
                           changed_fold2["labelEvidence"]["byFold"]["1"][
                               "selectedLabelRecords"]
                           if record["outcomeId"] == self.fixture["outcomeId"]]
        self.assertTrue(changed_records)
        self.assertTrue(all(record["labelRevisionId"] !=
                            self.y_revision_id for record in changed_records))
        self.assertTrue(all(record["labelRevisionId"].startswith(
            "appearance_revisions:") for record in changed_records))
        self.assertTrue(any(record["labelValue"] != self.x_score
                            for record in changed_records))

    # ------------------------------------------------------------------
    # Missing timestamps / wrong scoring / fair paired weighting
    def test_missing_timestamp_scoring_completion_and_no_retained_label(self):
        rows = [_pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0],
                          target_date="2026-01-05", game_id="g1",
                          player_id="p1")]
        disposition = _synthetic_disposition()
        cutoff = "2026-01-28T23:59:59.999999+00:00"
        # Blank known_from -> date-level diagnostic, never authoritative.
        blank_row = _row("p1", "2026-01-05", "g1", 16, known_from=None)
        blank_row.pop("known_from", None)
        blank_store = mf._c25_engineering_sqlite_fixture_store([blank_row])
        resolved = fo.resolve_forest_tuning_labels_for_cases(
            rows, cutoff=cutoff, revision_store=blank_store,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            evidence_disposition=disposition,
            target_validation_origin="2026-01-29T12:00:00+00:00")
        label = resolved["labelsByCase"]["c1"]
        self.assertFalse(label["eligibleForTuning"])
        self.assertIn("non_authoritative", label["eligibilityReason"])
        self.assertFalse(label["labelAuthoritative"])
        # Missing label timestamp outcomes-map fallback is also excluded.
        unbound = fo.resolve_forest_tuning_labels_for_cases(
            rows, cutoff=cutoff, revision_store=None,
            outcomes={"2026-01-05|g1|p1": {
                "outcomeId": "2026-01-05|g1|p1", "targetDate": "2026-01-05",
                "playedVerified": True}},
            scoring_weights=mr.PRIMARY_WEIGHTS,
            evidence_disposition=disposition,
            allow_unbound_outcome_diagnostic=True)
        unbound_label = unbound["labelsByCase"]["c1"]
        self.assertFalse(unbound_label["eligibleForTuning"])
        self.assertEqual(unbound_label["eligibilityReason"],
                         "missing_label_timestamp")
        strict_unbound = fo.resolve_forest_tuning_labels_for_cases(
            rows, cutoff=cutoff, revision_store=None,
            outcomes={}, scoring_weights=mr.PRIMARY_WEIGHTS,
            evidence_disposition=disposition)
        self.assertEqual(
            strict_unbound["labelsByCase"]["c1"]["eligibilityReason"],
            "frozen_revision_store_unavailable_for_label_resolution")
        # Wrong scoring evidence (unverified discipline under primary weights)
        # is provisional and excluded.
        unverified_row = _row("p1", "2026-01-05", "g1", 16,
                              known_from="2026-01-06T12:00:00+00:00",
                              discipline_verified=False)
        unverified_store = mf._c25_engineering_sqlite_fixture_store([unverified_row])
        unverified = fo.resolve_forest_tuning_labels_for_cases(
            rows, cutoff=cutoff, revision_store=unverified_store,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            evidence_disposition=disposition,
            target_validation_origin="2026-01-29T12:00:00+00:00")
        provisional = unverified["labelsByCase"]["c1"]
        self.assertEqual(provisional["labelStatus"], "provisional")
        self.assertEqual(provisional["eligibilityReason"],
                         "provisional_unverified_scoring_evidence")
        self.assertFalse(provisional["eligibleForTuning"])
        self.assertIsNone(provisional["labelValue"])
        # Completion-blocked label excluded with C09-style reason.
        good_row = _row("p1", "2026-01-05", "g1", 16,
                        known_from="2026-01-06T12:00:00+00:00")
        good_store = mf._c25_engineering_sqlite_fixture_store([good_row])
        blocked = fo.resolve_forest_tuning_labels_for_cases(
            rows, cutoff=cutoff, revision_store=good_store,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            evidence_disposition=disposition,
            target_validation_origin="2026-01-29T12:00:00+00:00",
            completion_check=lambda game, player, as_of: {
                "checked": True, "blocksScoring": True,
                "eligibleForGrading": False, "blockKind": "pending",
                "completionState": "pending_completion",
                "reason": "verified_completion_not_yet_observed"})
        pending = blocked["labelsByCase"]["c1"]
        self.assertEqual(pending["labelStatus"], "pending")
        self.assertIn("completion_blocked:verified_completion_not_yet_observed",
                      pending["eligibilityReason"])
        self.assertFalse(pending["eligibleForTuning"])
        # No retained earlier revision -> unavailable future label and default
        # config with precise blocker in normal selection.
        configs = [
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 1,
             "minSamplesLeaf": 1},
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 2,
             "minSamplesLeaf": 1},
        ]
        late_only_row = _row("p1", "2026-01-05", "g1", 16,
                             known_from="2026-02-01T12:00:00+00:00")
        late_store = mf._c25_engineering_sqlite_fixture_store([late_only_row])
        tuning = _engineered_tuning(
            configs, {1: {fo._config_key(config): [dict(rows[0])]
                          for config in configs}},
            revision_store=late_store, outcomes={})
        selection = _select(tuning, earlier=[1],
                            target_block="fold_2", target_fold=2,
                            cutoff=cutoff,
                            origin="2026-01-29T12:00:00+00:00",
                            validation_start="2026-01-29",
                            validation_end="2026-02-12")
        self.assertEqual(selection["selectionSource"],
                         "predeclared_default_no_earlier_evidence")
        self.assertEqual(selection["selectedConfig"],
                         fo.PREDECLARED_DEFAULT_CONFIG)
        self.assertIn("no_earlier_retained_labels_known_at_cutoff",
                      selection["blocker"])
        record = selection["labelEvidence"]["byFold"]["1"][
            "selectedLabelRecords"]
        self.assertEqual(record, [])
        by_fold = selection["labelEvidence"]["byFold"]["1"]
        self.assertIn("label_revision_not_known_at_cutoff",
                      by_fold["excludedReasonCounts"])
        self.assertTrue(any(
            label["labelEligibility"] == "future_after_fit_cutoff"
            for label in fo.resolve_forest_tuning_labels_for_cases(
                rows, cutoff=cutoff, revision_store=late_store,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                evidence_disposition=disposition,
                target_validation_origin="2026-01-29T12:00:00+00:00"
            )["labelsByCase"].values()))
        # Missing store blocks authoritative selection labels explicitly.
        tuning_no_store = _engineered_tuning(
            configs, {1: {fo._config_key(config): [dict(rows[0])]
                          for config in configs}})
        no_store = _select(tuning_no_store, earlier=[1])
        self.assertEqual(no_store["selectionSource"],
                         "predeclared_default_no_earlier_evidence")
        self.assertIn("frozen_revision_store_unavailable",
                      no_store["blocker"])

    def test_fair_paired_weighting_missing_cases_and_weight_normalization(self):
        configs = [
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 1,
             "minSamplesLeaf": 1},
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 2,
             "minSamplesLeaf": 1},
        ]
        cfg_a, cfg_b = [fo._config_key(config) for config in configs]
        # Outcome O1: two origins c1 (weight 0.3) and c2 (weight 0.7).
        # Outcome O2: c3 present only in config A.
        # Outcome O3: c4 present only in config B.
        # Outcome O4: c5 present in both configs.
        rows_a = [
            _pred_row("c1", "O1", [20.0, 20.0], case_weight=0.3,
                      target_date="2026-01-05"),
            _pred_row("c2", "O1", [20.0, 20.0], case_weight=0.7,
                      target_date="2026-01-05",
                      origin="2026-01-03T12:00:00+00:00"),
            _pred_row("c3", "O2", [20.0, 20.0], target_date="2026-01-06"),
            _pred_row("c5", "O4", [20.0, 20.0], target_date="2026-01-07"),
        ]
        rows_b = [
            _pred_row("c1", "O1", [25.0, 25.0], case_weight=0.3,
                      target_date="2026-01-05"),
            _pred_row("c2", "O1", [25.0, 25.0], case_weight=0.7,
                      target_date="2026-01-05",
                      origin="2026-01-03T12:00:00+00:00"),
            _pred_row("c4", "O3", [20.0, 20.0], target_date="2026-01-08"),
            _pred_row("c5", "O4", [25.0, 25.0], target_date="2026-01-07"),
        ]
        def resolver(row, cutoff, **kwargs):
            if row["caseId"] == "c2":
                return {
                    "labelStatus": "unavailable",
                    "labelEligibility": "future_after_fit_cutoff",
                    "eligibleForTuning": False,
                    "eligibilityReason": "label_revision_not_known_at_cutoff",
                    "labelAvailableAt": None,
                }
            return {
                "labelStatus": "authoritative",
                "eligibleForTuning": True,
                "labelValue": 20.0,
                "labelRevisionId": f"rev-{row['caseId']}",
                "labelRevisionHash": "b" * 64,
                "labelAvailableAt": "2026-01-01T00:00:00+00:00",
            }
        tuning = _engineered_tuning(
            configs, {1: {cfg_a: rows_a, cfg_b: rows_b}},
            label_resolver=resolver)
        selection = _select(tuning, earlier=[1])
        self.assertEqual(selection["selectionSource"],
                         "grid_selected_on_earlier_folds")
        self.assertEqual(selection["selectedConfig"]["maxDepth"], 1)
        cohort = selection["labelEvidence"]["byFold"]["1"]
        # c2 excluded (label), c3 missing in B, c4 missing in A; only c1+c5.
        self.assertEqual(cohort["matchedCaseIds"], ["c1", "c5"])
        self.assertEqual(cohort["matchedOutcomeIds"], ["O1", "O4"])
        self.assertEqual(cohort["outcomeCount"], 2)
        self.assertAlmostEqual(cohort["weightSum"], 2.0)
        self.assertEqual(cohort["normalizedWeights"],
                         {"c1": 1.0, "c5": 1.0})
        records = {record["caseId"]: record for record in
                   cohort["selectedLabelRecords"]}
        self.assertEqual(set(records), {"c1", "c5"})
        self.assertTrue(all(abs(record["normalizedWeight"] - 1.0) < 1e-9
                            for record in records.values()))
        self.assertIn("missing_prediction_in_one_or_more_configs",
                      cohort["excludedReasonCounts"])
        per_cfg = {entry["gridIndex"]: entry
                   for entry in selection["perConfigEarlierMetrics"]}
        self.assertEqual(per_cfg[0]["selectedCaseIds"], ["c1", "c5"])
        self.assertEqual(per_cfg[1]["selectedCaseIds"], ["c1", "c5"])
        self.assertEqual(per_cfg[0]["selectedOutcomeIds"], ["O1", "O4"])
        self.assertEqual(per_cfg[1]["selectedOutcomeIds"], ["O1", "O4"])
        self.assertAlmostEqual(per_cfg[0]["weightSum"], 2.0)
        self.assertAlmostEqual(per_cfg[1]["weightSum"], 2.0)
        self.assertAlmostEqual(per_cfg[0]["weightedCrps"], 0.0)
        self.assertAlmostEqual(per_cfg[1]["weightedCrps"], 5.0)

    # ------------------------------------------------------------------
    # Prediction/grade cache reuse
    def test_grade_cache_reuse_and_regrade_without_refit_or_simulation(self):
        fixture = _build_correction_fixture()
        descriptor = fo.describe_target_block(fixture["manifest"], "fold_1")
        context = fo.prepare_block_training_context(
            descriptor, fixture["cases"], fixture["outcomes"],
            revision_store=fixture["store"], require_authoritative=True,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        validation = fo.build_validation_cases(
            descriptor, fixture["cases"], fixture["outcomes"],
            require_authoritative=True)
        context["validationCases"] = validation["cases"]
        context["validationInfo"] = validation
        context["revisionStore"] = fixture["store"]
        context["evidenceDisposition"] = _synthetic_disposition()
        configs = [
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 1,
             "minSamplesLeaf": 1},
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 2,
             "minSamplesLeaf": 1},
        ]
        cache_root = self.tmp / "cache_reuse"
        tuning = fo.tune_forest_on_earlier_folds(
            {1: context}, grid=((1, 1), (2, 1)),
            base_config={"nEstimators": 2, "maxFeatures": 1.0,
                         "nJobs": 1},
            draw_count=4, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            execution_timestamp="2026-12-21T00:00:00+00:00",
            revision_store=fixture["store"],
            evidence_disposition=_synthetic_disposition(),
            require_authoritative=True, prediction_cache_root=cache_root)
        self.assertTrue(tuning["cutoffBoundLedger"])
        for result in tuning["results"]:
            self.assertIsNone(result["evaluation"])
            self.assertFalse(result["evaluationBoundToCutoff"])
            self.assertTrue(result["predictionArtifact"]["predictionDigest"])
        target = fo.describe_target_block(fixture["manifest"], "fold_2")
        evaluated_ids = [str(entry["outcomeId"])
                         for entry in target["entries"]]
        # Guard against refit/simulation during selection/regrade.
        original_fit = fo.fit_context_candidate
        original_collect = ff.collect_tuning_predictions
        calls = {"fit": 0, "collect": 0}
        def fail_fit(*args, **kwargs):
            calls["fit"] += 1
            raise AssertionError("fit must not run during tuning regrade")
        def fail_collect(*args, **kwargs):
            calls["collect"] += 1
            raise AssertionError("sampling must not rerun during regrade")
        fo.fit_context_candidate = fail_fit
        ff.collect_tuning_predictions = fail_collect
        try:
            kwargs = dict(
                earlier_fold_numbers=[1], target_block_id="fold_2",
                target_fit_fold=2,
                target_block_cutoff=target["fitCutoff"],
                target_validation_origin=target["earliestValidationOrigin"],
                target_evaluated_outcome_ids=evaluated_ids,
                target_validation_start=target["validationStart"],
                target_validation_end=target["validationEnd"],
                prediction_artifact_root=cache_root)
            first = fo.select_frozen_config_for_block(tuning, **kwargs)
            self.assertEqual(calls, {"fit": 0, "collect": 0})
            self.assertEqual(tuning["_cacheStats"]["gradeCacheHits"], 0)
            self.assertGreater(tuning["_cacheStats"]["gradeCacheMisses"], 0)
            stats_after_first = copy.deepcopy(tuning["_cacheStats"])
            second = fo.select_frozen_config_for_block(tuning, **kwargs)
            self.assertEqual(first["tuningEvidenceSha256"],
                             second["tuningEvidenceSha256"])
            self.assertGreater(tuning["_cacheStats"]["gradeCacheHits"], 0)
            self.assertEqual(
                tuning["_cacheStats"]["gradeCacheMisses"],
                stats_after_first["gradeCacheMisses"])
            # Mutating only the late correction keeps the selected evidence
            # identical and reuses the grade cache.
            late_only = copy.deepcopy(fixture["rows"])
            for row in late_only:
                if row.get("known_from") == "2026-02-01T12:00:00+00:00":
                    row["pts"] = 9
                    row["fgm"], row["fga"], row["fg3m"], row["fg3a"], \
                        row["ftm"], row["fta"] = _coherent_counts(9)
            late_store = mf._c25_engineering_sqlite_fixture_store(late_only)
            third = fo.select_frozen_config_for_block(
                tuning, revision_store=late_store, **kwargs)
            self.assertEqual(first["tuningEvidenceSha256"],
                             third["tuningEvidenceSha256"])
            # Mutating the earlier X revision invalidates the grade cache but
            # still regrades from the cached prediction distributions.
            early_mutated = copy.deepcopy(fixture["rows"])
            for row in early_mutated:
                if (row.get("date") == fixture["targetDate"]
                        and row.get("game") == fixture["gameId"]
                        and row.get("player") == fixture["playerId"]
                        and not row.get("current")):
                    row["pts"] = 8
                    row["fgm"], row["fga"], row["fg3m"], row["fg3a"], \
                        row["ftm"], row["fta"] = _coherent_counts(8)
            early_store = mf._c25_engineering_sqlite_fixture_store(early_mutated)
            before_miss = tuning["_cacheStats"]["gradeCacheMisses"]
            fourth = fo.select_frozen_config_for_block(
                tuning, revision_store=early_store, **kwargs)
            self.assertNotEqual(first["labelEvidence"][
                "selectedLabelEvidenceSha256"], fourth["labelEvidence"][
                    "selectedLabelEvidenceSha256"])
            self.assertGreater(tuning["_cacheStats"]["gradeCacheMisses"],
                               before_miss)
            self.assertEqual(calls, {"fit": 0, "collect": 0})
        finally:
            fo.fit_context_candidate = original_fit
            ff.collect_tuning_predictions = original_collect

    # ------------------------------------------------------------------
    # Manifest consumers / tamper rejection
    def test_manifest_records_and_consumer_validation(self):
        selection = self.blocks["fold_2"]["tuningSelection"]
        evidence = selection["labelEvidence"]
        self.assertTrue(evidence["revisionIds"])
        self.assertTrue(evidence["revisionHashes"])
        self.assertTrue(evidence["selectedCaseIds"])
        self.assertTrue(evidence["selectedOutcomeIds"])
        self.assertTrue(evidence["maxLabelAvailability"])
        self.assertTrue(evidence["maxInputAvailability"])
        self.assertTrue(evidence["predictionArtifacts"])
        for artifact in evidence["predictionArtifacts"]:
            self.assertTrue(artifact["predictionArtifactId"].startswith(
                fo.FOREST_TUNING_PREDICTION_VERSION))
            self.assertTrue(artifact["predictionDigest"])
            self.assertEqual(artifact["pathValidation"],
                             "verified_against_root")
            self.assertTrue(artifact["files"])
        validation = fo.validate_forest_tuning_evidence(
            selection, target_block_id="fold_2", target_fit_fold=2,
            target_validation_origin=self.blocks["fold_2"]["tuningSelection"][
                "targetValidationOrigin"],
            target_evaluated_outcome_ids=[
                str(entry["outcomeId"]) for entry in
                fo.describe_target_block(self.fixture["manifest"], "fold_2")[
                    "entries"]],
            prediction_artifact_root=self.main_root / "artifacts")
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["tuningEvidenceSha256"],
                         selection["tuningEvidenceSha256"])
        # Tampered tuning selection in a copied export is rejected.
        tampered_dir = self.tmp / "tampered_export"
        if tampered_dir.exists():
            shutil.rmtree(tampered_dir)
        shutil.copytree(self.main_root / "export", tampered_dir)
        manifest = json.loads(
            (tampered_dir / "manifest.json").read_text(encoding="utf-8"))
        fold_entry = next(item for item in manifest["folds"]
                          if item["blockId"] == "fold_2")
        fold_entry["tuningSelection"]["selectedConfig"]["maxDepth"] = 99
        manifest.pop("manifestSha256", None)
        manifest["manifestSha256"] = mr.canonical_sha256(manifest)
        (tampered_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest mismatch|mismatch"):
            ff.verify_development_export(tampered_dir)
        # Tampering only the embedded fit manifest selection is also rejected.
        tampered_dir2 = self.tmp / "tampered_export_fit"
        if tampered_dir2.exists():
            shutil.rmtree(tampered_dir2)
        shutil.copytree(self.main_root / "export", tampered_dir2)
        manifest2 = json.loads(
            (tampered_dir2 / "manifest.json").read_text(encoding="utf-8"))
        fold2 = next(item for item in manifest2["folds"]
                     if item["blockId"] == "fold_2")
        fold2["fitManifest"]["tuningSelection"]["selectedGridIndex"] = 99
        fold2["fitManifestSha256"] = mr.canonical_sha256(
            fold2["fitManifest"])
        manifest2.pop("manifestSha256", None)
        manifest2["manifestSha256"] = mr.canonical_sha256(manifest2)
        (tampered_dir2 / "manifest.json").write_text(
            json.dumps(manifest2, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest mismatch|mismatch|hash"):
            ff.verify_development_export(tampered_dir2)

    def test_a10_package_consumer_accepts_new_fit_manifests(self):
        # C23/A10/B04 consume fit manifests with additive tuningSelection
        # evidence; existing package builder must still validate fixture output.
        provider = _make_released_fixture_provider(
            self.main_root / "export", self.fixture["cases"], 8)
        cases_by_id = {str(case["caseId"]): case
                       for case in self.fixture["cases"]}
        rows = []
        with gzip.open(self.main_root / "export" / "cases.jsonl.gz", "rt",
                       encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        released_export = replay.build_comparator_export(
            [cases_by_id[str(row["caseId"])] for row in rows], provider,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS), draw_count=8,
            alternate_scoring_weights=dict(mr.ALTERNATE_WEIGHTS))
        package_dir = self.tmp / "a10_package"
        package = fo.build_forest_a10_package(
            self.main_root / "export", output_dir=package_dir,
            cases=self.fixture["cases"], outcomes=self.fixture["outcomes"],
            released_export=released_export,
            evidence_kind="synthetic_fixture", synthetic_only=True,
            validate=True)
        self.assertIsNone(package["blocker"])
        self.assertTrue(package["packageValidation"]["valid"])
        payload = json.loads(
            Path(package["a10InputPackage"]).read_text(encoding="utf-8"))
        self.assertEqual(payload["activationStatus"],
                         "experimental_not_activated")
        forest_component = payload["components"][fo.FOREST_A10_COMPONENT_ID]
        self.assertTrue(forest_component.get("fitManifestHashes") or
                        forest_component.get("cases"))


if __name__ == "__main__":
    unittest.main()
