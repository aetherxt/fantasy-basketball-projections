"""C21a direct quantile tuning/PIT actual earlier-known label cutoff tests.

All revision stores and outcomes here are synthetic fixture-only structures.
No real evidence is claimed and no candidate is activated.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_direct as md
from . import ml_direct_oof as oof
from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import replay_origin as replay
from .test_ml_direct_oof import build_synthetic_fixture, _played_row

WEIGHTS = dict(mr.PRIMARY_WEIGHTS)
SCORING_VERSION = model.scoring_version(WEIGHTS)
FIXED_TS = "2026-12-24T00:00:00+00:00"
FIT_SHA = "1" * 64
MODEL_SHA = "2" * 64
PRED_SET = "synthetic-prediction-set-1"
QGRID = md.QUANTILE_GRID
TUNING_Q = md.TUNING_QUANTILES
DEFAULT_RAW = [10.0 + i for i in range(len(QGRID))]


def _row(player, day, game, points=18, *, known_from=None, known_until=None,
         current=True):
    row = _played_row(player, day, game, points=points,
                      known_from=known_from)
    row["current"] = current
    if known_until is not None:
        row["known_until"] = known_until
    return row


def _outcome_score(row, weights=None):
    outcome = mf.build_outcome_record(
        {key: value for key, value in row.items()
         if key not in ("known_from", "known_until", "current")},
        league="fixture-league-primary", season=None)
    return float(mf.score_outcome(outcome, weights or WEIGHTS))


def _store(rows):
    return mf._c25_engineering_sqlite_fixture_store(rows)


def _prediction_record(day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
                       game="0022600101", player="92101", fold=1,
                       raw=None, weight=1.0, outcome_id=None, case_id=None):
    raw = list(DEFAULT_RAW if raw is None else raw)
    origin_iso = replay.canonical_origin(origin)
    target = str(day)[:10]
    game = str(game)
    player = str(player)
    case_id = case_id or replay.case_id(origin_iso, target, player, game)
    outcome_id = outcome_id or mf.outcome_id(target, game, player)
    content_hash = md.prediction_content_sha256(
        case_id=case_id, outcome_id=outcome_id, origin=origin_iso,
        raw_quantiles=raw, fold=int(fold), quantile_grid=QGRID)
    return {
        "fold": int(fold),
        "caseId": case_id,
        "outcomeId": outcome_id,
        "gameId": game,
        "playerId": player,
        "targetDate": target,
        "origin": origin_iso,
        "weight": float(weight),
        "rawQuantiles": [float(v) for v in raw],
        "scoringVersion": SCORING_VERSION,
        "predictionSetId": PRED_SET,
        "predictionContentSha256": content_hash,
        "rawFitManifestSha256": FIT_SHA,
        "sourceFitManifestSha256": FIT_SHA,
        "modelStateSha256": MODEL_SHA,
        "predictionBasis": oof.PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "reconstructionExecutionTimestamp": FIXED_TS,
    }


def _tuning_record(day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
                   game="0022600101", player="92101", fold=1, weight=1.0):
    origin_iso = replay.canonical_origin(origin)
    target = str(day)[:10]
    return {
        "fold": int(fold),
        "caseId": replay.case_id(origin_iso, target, str(player), str(game)),
        "outcomeId": mf.outcome_id(target, str(game), str(player)),
        "gameId": str(game),
        "playerId": str(player),
        "targetDate": target,
        "origin": origin_iso,
        "weight": float(weight),
    }


def _block(block_id="probe", fold=2, origin="2026-11-01T12:00:00+00:00",
           day="2026-11-01", game="0022600200", player="92200"):
    origin_iso = replay.canonical_origin(origin)
    target = str(day)[:10]
    outcome_id = mf.outcome_id(target, game, player)
    return {
        "blockId": block_id,
        "blockKind": "earlier_fold",
        "fold": int(fold),
        "cohortEntries": [{
            "case": {
                "caseId": replay.case_id(origin_iso, target, player, game),
                "outcomeId": outcome_id,
                "gameId": str(game),
                "playerId": str(player),
                "origin": origin_iso,
                "targetDate": target,
            },
            "weight": 1.0,
        }],
        "validationOutcomeIds": [outcome_id],
    }


def _attach_producing_fit_identity(record, *, weights=None):
    """Attach a D19 authoritative synthetic producing-fit identity (contract-only)."""
    scoring_weights = dict(weights or WEIGHTS)
    manifest = replay.make_fit_manifest(
        fit_information_cutoff="2026-10-01T12:00:00+00:00",
        training_outcome_ids=["2026-09-20|synthetic-game|synthetic-player"],
        training_outcome_date_range={"from": "2026-09-01", "to": "2026-09-30"},
        model_version=md.CANDIDATE_VERSION,
        preprocessing_version=oof.DEFAULT_PREPROCESSING_VERSION,
        feature_version=mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        retrospective=True,
        execution_timestamp=FIXED_TS,
        inputs=[{
            "source": "syntheticAppearances",
            "revisionId": "synthetic-rev-1",
            "availableAt": "2026-09-30T12:00:00+00:00",
            "evidenceQuality": "recorded_observation",
        }],
    )
    config = md.normalize_model_config({"max_iter": 1})
    prediction_set_sha = replay.canonical_sha256({
        "syntheticPredictionSet": record["predictionContentSha256"]})
    enriched = dict(record)
    enriched["predictionSetSha256"] = prediction_set_sha
    enriched["rawFitManifestSha256"] = replay.canonical_sha256(manifest)
    enriched["sourceFitManifestSha256"] = enriched["rawFitManifestSha256"]
    identity = oof._build_producing_fit_identity(
        manifest, model_config=config, weights=scoring_weights,
        scoring_version=SCORING_VERSION, evidence_kind="real",
        fold=int(record["fold"]), block_id="fold_1_synthetic",
        prediction_records=[enriched],
        predictions_content_sha256=prediction_set_sha,
        prediction_set_id=record["predictionSetId"],
        prediction_contract_version="d19-test-contract-1",
        training_membership={
            "trainingCaseIdsSha256": replay.canonical_sha256(["synthetic-case"]),
            "trainingCaseCount": 1,
            "snapshotSha256": replay.canonical_sha256({"synthetic": "snapshot"}),
            "snapshotOutcomeIdsSha256": replay.canonical_sha256([
                "synthetic-outcome"]),
            "snapshotOutcomeCount": 1,
        })
    enriched["predictionArtifactIdentity"] = identity
    enriched["predictionArtifactIdentitySha256"] = replay.canonical_sha256(identity)
    return enriched


def _strict_calibration_record(prediction_record, *, store, cutoff,
                               scoring_weights=None):
    weights = dict(scoring_weights or WEIGHTS)
    resolution = oof.resolve_earlier_label_for_cutoff(
        prediction_record, cutoff=cutoff, revision_store=store,
        scoring_weights=weights)
    if not resolution.get("eligible"):
        raise AssertionError(f"test setup label resolution failed: {resolution}")
    record = dict(prediction_record)
    revision_resolution = copy.deepcopy(resolution["revisionResolution"])
    revision_resolution["cutoff"] = resolution["informationCutoff"]
    record.update({
        "weight": float(prediction_record.get("weight", 1.0)),
        "actual": float(resolution["labelValue"]),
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
        "labelValue": float(resolution["labelValue"]),
        "labelResolutionCutoff": resolution["informationCutoff"],
        "revisionResolution": revision_resolution,
        "laterCorrectionExcluded": bool(
            resolution.get("laterCorrectionExcluded")),
        "preservesEarlierRevision": bool(
            resolution.get("preservesEarlierRevision")),
    })
    return _attach_producing_fit_identity(record, weights=weights)


def _make_tuning_cache(records, predictions_by_config, *,
                       tuning_configs=None, tuning_quantiles=TUNING_Q):
    configs = tuning_configs or oof._tuning_config_list(
        {"max_iter": 1}, ((2, 1), (3, 1)))
    cache = {}
    by_fold = {}
    for record in records:
        by_fold.setdefault(int(record["fold"]), []).append(record)
    for fold, fold_records in by_fold.items():
        entries = {}
        for config in configs:
            key = (int(config["max_leaf_nodes"]),
                   int(config["min_samples_leaf"]))
            source_predictions = predictions_by_config[
                f"{key[0]}x{key[1]}"]
            quantile_predictions = {}
            for quantile in tuning_quantiles:
                raw_values = source_predictions[str(float(quantile))]
                if len(raw_values) < len(fold_records):
                    raw_values = list(raw_values) * len(fold_records)
                quantile_predictions[str(float(quantile))] = np.asarray(
                    raw_values[:len(fold_records)], dtype=np.float64)
            content_hash = oof._tuning_predictions_hash(
                fold_records, quantile_predictions, tuning_quantiles)
            fit_identity = {
                "candidateId": md.CANDIDATE_ID,
                "candidateVersion": md.CANDIDATE_VERSION,
                "fold": fold,
                "modelConfigSha256": replay.canonical_sha256(config),
                "tuningQuantiles": [float(q) for q in tuning_quantiles],
            }
            entries[key] = {
                "config": copy.deepcopy(config),
                "predictions": quantile_predictions,
                "predictionsContentSha256": content_hash,
                "predictionSetId": (
                    f"tuningpred:{fold}:{key[0]}x{key[1]}:"
                    f"{content_hash[:16]}"),
                "fitIdentitySha256": replay.canonical_sha256(fit_identity),
                "predictionArtifactIdentity": fit_identity,
            }
        cache[fold] = {
            "fold": fold,
            "configs": entries,
            "configList": copy.deepcopy(configs),
            "predictionRecords": fold_records,
            "predictionCounts": {"predictionEligibleCases": len(fold_records)},
            "validationCounts": {"predictionEligibleCases": len(fold_records)},
            "trainingReady": True,
            "scoringVersion": SCORING_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
        }
    return cache


class DirectLabelCutoffTest(unittest.TestCase):
    def test_late_label_reproduction_excludes_record_and_never_uses_target_cutoff(self):
        block = _block()
        late_row = _row(
            "p1", "2026-10-10", "g1", points=20,
            known_from="2026-11-10T12:00:00+00:00")
        store = _store([late_row])
        record = _prediction_record(
            day="2026-10-10", game="g1", player="p1")
        cutoff = oof.latest_information_cutoff_before_origin(
            block["cohortEntries"][0]["case"]["origin"])
        self.assertEqual(cutoff["value"],
                         "2026-11-01T11:59:59.999999+00:00")
        summary, cal_block = oof._build_calibration_for_block(
            block, [record], source_folds=[1], weights=WEIGHTS,
            revision_store=store)
        self.assertEqual(summary["mode"], md.CALIBRATION_MODE_NONE)
        self.assertEqual(summary["sourceCaseCount"], 0)
        self.assertIsNone(summary["calibrationInformationCutoff"])
        self.assertIsNone(summary["maxConsumedLabelAvailableAt"])
        self.assertEqual(summary["sourceInformationCutoff"],
                         "2026-11-01T11:59:59.999999+00:00")
        self.assertEqual(
            summary["excludedLabelCounts"].get(
                "label_known_after_information_cutoff"), 1)
        self.assertEqual(cal_block, {"mode": md.CALIBRATION_MODE_NONE})
        # Record without prediction binding still reports label unavailability
        # (rather than declaring the Oct 10 target date as a valid cutoff).
        bare = {
            "fold": 1, "caseId": record["caseId"],
            "outcomeId": record["outcomeId"], "gameId": "g1",
            "playerId": "p1", "targetDate": "2026-10-10",
            "origin": record["origin"], "targetDate": "2026-10-10",
            "weight": 1.0, "actual": 20.0,
            "outcomeRevisionKnownFrom": "2026-11-10T12:00:00+00:00",
            "rawQuantiles": list(DEFAULT_RAW),
            "scoringVersion": SCORING_VERSION,
        }
        summary_bare, _ = oof._build_calibration_for_block(
            block, [bare], source_folds=[1], weights=WEIGHTS,
            revision_store=store)
        self.assertEqual(summary_bare["sourceCaseCount"], 0)
        self.assertIsNone(summary_bare["calibrationInformationCutoff"])
        self.assertIn("label_known_after_information_cutoff",
                      summary_bare["excludedLabelCounts"])
        # No frozen revision store: never fall back to current outcome scores.
        summary_no_store, _ = oof._build_calibration_for_block(
            block, [record], source_folds=[1], weights=WEIGHTS,
            revision_store=None)
        self.assertEqual(summary_no_store["sourceCaseCount"], 0)
        self.assertIsNone(summary_no_store["calibrationInformationCutoff"])
        self.assertIn("missing_frozen_revision_store",
                      summary_no_store["excludedLabelCounts"])
        # Tuning selection likewise uses only resolved earlier labels.
        # Cache records for tuning only need identity fields.
        tuning_records = [{key: record[key] for key in (
            "fold", "caseId", "outcomeId", "gameId", "playerId",
            "targetDate", "origin", "weight")}]
        cache = _make_tuning_cache(
            tuning_records,
            {"2x1": {str(float(q)): [20.0] for q in TUNING_Q},
             "3x1": {str(float(q)): [22.0] for q in TUNING_Q}})
        selected, membership = oof._select_tuning_for_block(
            block, [1], cache, TUNING_Q, {"max_iter": 1}, ((2, 1), (3, 1)),
            revision_store=store, weights=WEIGHTS,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        self.assertEqual(membership["selectionMode"],
                         "predeclared_default_no_earlier_tuning_records")
        self.assertEqual(membership["sourceFolds"], [])
        self.assertEqual(membership["sourceCaseCount"], 0)
        self.assertIsNone(membership["maxConsumedLabelAvailableAt"])
        self.assertEqual(
            membership["sourceInformationCutoff"],
            "2026-11-01T11:59:59.999999+00:00")
        self.assertIn("label_known_after_information_cutoff",
                      membership["excludedLabelCounts"])
        self.assertTrue(membership["diagnosticOnly"])

    def test_missing_timestamp_and_date_only_labels_not_authoritative(self):
        block = _block()
        bare_row = _row("p1", "2026-10-10", "g1", points=20)
        date_only_row = _row(
            "p2", "2026-10-10", "g2", points=22,
            known_from="2026-10-10")
        store = _store([bare_row, date_only_row])
        for row, game, player in (
                (bare_row, "g1", "p1"), (date_only_row, "g2", "p2")):
            record = _prediction_record(
                day="2026-10-10", game=game, player=player)
            resolution = oof.resolve_earlier_label_for_cutoff(
                record, cutoff="2026-11-01T11:59:59.999999+00:00",
                revision_store=store, scoring_weights=WEIGHTS)
            self.assertFalse(resolution["eligible"])
            self.assertIsNone(resolution["labelValue"])
            self.assertEqual(resolution["reason"],
                             "missing_label_timestamp_or_source_proof")
            self.assertFalse(resolution["authoritative"])
            self.assertTrue(resolution["diagnosticOnly"])
        summary, _ = oof._build_calibration_for_block(
            block,
            [_prediction_record(day="2026-10-10", game="g1", player="p1")],
            source_folds=[1], weights=WEIGHTS, revision_store=store)
        self.assertEqual(summary["sourceCaseCount"], 0)
        self.assertIsNone(summary["calibrationInformationCutoff"])
        # Strict fit_pit_calibration caller validation rejects missing observed
        # timestamp, date-only timestamp, missing revision/source/hash, stale
        # resolution cutoff, bad prediction content hash and future labels.
        valid_row = _row(
            "p3", "2026-10-10", "g3", points=20,
            known_from="2026-10-11T12:00:00+00:00")
        valid_store = _store([valid_row])
        pred = _prediction_record(day="2026-10-10", game="g3", player="p3")
        cutoff_value = "2026-11-01T11:59:59.999999+00:00"
        valid = _strict_calibration_record(
            pred, store=valid_store, cutoff=cutoff_value)
        valid_block = md.fit_pit_calibration(
            [valid], information_cutoff=cutoff_value,
            fit_metadata={"evidenceKind": "real",
                          "scoringVersion": SCORING_VERSION,
                          "executionTimestamp": FIXED_TS})
        self.assertTrue(valid_block["authoritativeFitEligible"])
        self.assertFalse(valid_block["diagnosticOnly"])
        self.assertEqual(valid_block["calibrationInformationCutoff"],
                         "2026-10-11T12:00:00+00:00")
        self.assertEqual(valid_block["labelResolutionInformationCutoff"],
                         cutoff_value)
        self.assertEqual(valid_block["maxConsumedLabelAvailableAt"],
                         "2026-10-11T12:00:00+00:00")
        invalid_mutations = [
            ("labelAvailableAt", None),
            ("labelAvailableAt", "2026-10-10"),
            ("labelRevisionId", ""),
            ("labelRevisionHash", ""),
            ("labelRevisionSource", ""),
            ("labelResolutionCutoff", "2026-10-31T00:00:00+00:00"),
            ("predictionSetId", ""),
            ("predictionContentSha256", "0" * 64),
            ("rawFitManifestSha256", ""),
            ("modelStateSha256", ""),
            ("labelStatus", "legacy_diagnostic"),
            ("authoritative", False),
            ("diagnosticOnly", True),
            ("labelValue", 999.0),
            ("issuedHistoricalForecast", True),
        ]
        for field, value in invalid_mutations:
            bad = copy.deepcopy(valid)
            bad[field] = value
            if field == "rawFitManifestSha256":
                bad["sourceFitManifestSha256"] = value
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    md.fit_pit_calibration(
                        [bad], information_cutoff=cutoff_value,
                        fit_metadata={"evidenceKind": "real",
                                      "scoringVersion": SCORING_VERSION})

    def test_later_correction_uses_retained_earlier_revision_and_late_cutoff_uses_correction(self):
        block = _block()
        earlier_row = _row(
            "p1", "2026-10-10", "g1", points=18,
            known_from="2026-10-11T12:00:00+00:00",
            known_until="2026-11-10T10:00:00+00:00", current=False)
        later_row = _row(
            "p1", "2026-10-10", "g1", points=25,
            known_from="2026-11-10T10:00:00+00:00", current=True)
        store = _store([earlier_row, later_row])
        record = _prediction_record(
            day="2026-10-10", game="g1", player="p1")
        cutoff = oof.latest_information_cutoff_before_origin(
            block["cohortEntries"][0]["case"]["origin"])
        resolution = oof.resolve_earlier_label_for_cutoff(
            record, cutoff=cutoff["value"], revision_store=store,
            scoring_weights=WEIGHTS,
            evaluated_origin=block["cohortEntries"][0]["case"]["origin"])
        self.assertTrue(resolution["eligible"])
        expected_earlier = _outcome_score(earlier_row)
        expected_later = _outcome_score(later_row)
        self.assertNotAlmostEqual(expected_earlier, expected_later)
        self.assertAlmostEqual(resolution["labelValue"], expected_earlier)
        self.assertEqual(resolution["labelAvailableAt"],
                         "2026-10-11T12:00:00+00:00")
        self.assertTrue(resolution["laterCorrectionExcluded"])
        self.assertTrue(resolution["preservesEarlierRevision"])
        early_rev_id = resolution["labelRevisionId"]
        later_resolution = oof.resolve_earlier_label_for_cutoff(
            record, cutoff="2026-11-10T10:00:00+00:00",
            revision_store=store, scoring_weights=WEIGHTS)
        self.assertTrue(later_resolution["eligible"])
        self.assertAlmostEqual(later_resolution["labelValue"], expected_later)
        self.assertNotEqual(later_resolution["labelRevisionId"], early_rev_id)
        summary, cal_block = oof._build_calibration_for_block(
            block, [record], source_folds=[1], weights=WEIGHTS,
            revision_store=store, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        self.assertEqual(summary["mode"], md.CALIBRATION_MODE_PIT)
        self.assertEqual(summary["sampleCaseCount"], 1)
        self.assertEqual(summary["calibrationInformationCutoff"],
                         "2026-10-11T12:00:00+00:00")
        self.assertEqual(summary["labelResolutionInformationCutoff"],
                         "2026-11-01T11:59:59.999999+00:00")
        self.assertEqual(summary["maxConsumedLabelAvailableAt"],
                         "2026-10-11T12:00:00+00:00")
        self.assertEqual(cal_block["labelEvidence"]["labelRevisionIds"],
                         [early_rev_id])
        self.assertEqual(
            cal_block["labelEvidence"]["laterCorrectionExcludedCount"], 1)
        self.assertEqual(
            cal_block["labelEvidence"]["preservedEarlierRevisionCount"], 1)
        self.assertEqual(
            cal_block["labelEvidence"]["labelRevisions"][0]["labelValue"],
            expected_earlier)
        pit = md.cdf_from_sorted_quantiles(
            expected_earlier, np.sort(np.asarray(DEFAULT_RAW, dtype=float)),
            QGRID)
        self.assertAlmostEqual(cal_block["pitSummary"]["min"], pit)
        self.assertAlmostEqual(cal_block["pitSummary"]["max"], pit)
        # Synthetic evidence is diagnostic only and never claims real authority.
        self.assertTrue(summary["diagnosticOnly"])
        self.assertTrue(summary["syntheticOnly"])
        self.assertTrue(summary["notRealEvidence"])
        self.assertFalse(summary["authoritativeFitEligible"])
        self.assertTrue(cal_block["diagnosticOnly"])
        self.assertFalse(cal_block["authoritativeFitEligible"])
        # Superseded earlier revision with no eligible replacement is excluded.
        gap_earlier = _row(
            "p2", "2026-10-10", "g2", points=18,
            known_from="2026-10-11T12:00:00+00:00",
            known_until="2026-10-20T00:00:00+00:00", current=False)
        gap_later = _row(
            "p2", "2026-10-10", "g2", points=25,
            known_from="2026-11-10T10:00:00+00:00", current=True)
        gap_store = _store([gap_earlier, gap_later])
        gap_record = _prediction_record(
            day="2026-10-10", game="g2", player="p2")
        gap_resolution = oof.resolve_earlier_label_for_cutoff(
            gap_record, cutoff=cutoff["value"], revision_store=gap_store,
            scoring_weights=WEIGHTS)
        self.assertFalse(gap_resolution["eligible"])
        self.assertEqual(gap_resolution["reason"],
                         "earlier_revision_expired_unavailable")
        self.assertIsNone(gap_resolution["labelValue"])

    def test_later_target_date_same_origin_equality_and_fold_overlap(self):
        block = _block()
        later_day_store = _store([_row(
            "p1", "2026-11-05", "g1", points=18,
            known_from="2026-10-11T12:00:00+00:00")])
        later_day_record = _prediction_record(
            day="2026-11-05", origin="2026-11-04T12:00:00+00:00",
            game="g1", player="p1")
        summary, _ = oof._build_calibration_for_block(
            block, [later_day_record], source_folds=[1], weights=WEIGHTS,
            revision_store=later_day_store)
        self.assertEqual(summary["sourceCaseCount"], 0)
        self.assertIn(
            "target_date_not_strictly_before_evaluated_block",
            summary["excludedLabelCounts"])
        # Same-origin equality: label observed exactly at evaluated origin.
        same_origin_row = _row(
            "p2", "2026-10-10", "g2", points=20,
            known_from="2026-11-01T12:00:00+00:00")
        same_store = _store([same_origin_row])
        same_record = _prediction_record(
            day="2026-10-10", game="g2", player="p2")
        same_summary, _ = oof._build_calibration_for_block(
            block, [same_record], source_folds=[1], weights=WEIGHTS,
            revision_store=same_store)
        self.assertEqual(same_summary["sourceCaseCount"], 0)
        self.assertIn("label_known_after_information_cutoff",
                      same_summary["excludedLabelCounts"])
        with self.assertRaises(oof.DirectOOFError) as context:
            oof.resolve_earlier_label_for_cutoff(
                same_record, cutoff="2026-11-01T12:00:00+00:00",
                revision_store=same_store, scoring_weights=WEIGHTS,
                evaluated_origin="2026-11-01T12:00:00+00:00")
        self.assertEqual(context.exception.code,
                         "information_cutoff_not_before_origin")
        # Fold overlap: same fold source is rejected; extra-fold records are
        # excluded when source folds are earlier-only.
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._build_calibration_for_block(
                block, [same_record], source_folds=[2], weights=WEIGHTS,
                revision_store=same_store)
        self.assertEqual(context.exception.code, "calibration_fold_leakage")
        fold_two_record = dict(same_record, fold=2)
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._build_calibration_for_block(
                block, [fold_two_record], source_folds=[1], weights=WEIGHTS,
                revision_store=same_store)
        self.assertEqual(context.exception.code, "calibration_fold_leakage")
        extra_fold_summary, _ = oof._build_calibration_for_block(
            _block(fold=3), [same_record], source_folds=[1], weights=WEIGHTS,
            revision_store=same_store)
        self.assertEqual(extra_fold_summary["sourceCaseCount"], 0)
        self.assertIn("label_known_after_information_cutoff",
                      extra_fold_summary["excludedLabelCounts"])
        # Tuning outcome overlap and fold leakage are explicit errors.
        valid_row = _row(
            "p9", "2026-10-10", "g9", points=18,
            known_from="2026-10-11T12:00:00+00:00")
        tuning_store = _store([valid_row])
        tuning_record = _tuning_record(
            day="2026-10-10", game="g9", player="p9")
        tuning_cache = _make_tuning_cache(
            [tuning_record],
            {"2x1": {str(float(q)): [18.0] for q in TUNING_Q},
             "3x1": {str(float(q)): [19.0] for q in TUNING_Q}})
        overlap_block = copy.deepcopy(block)
        overlap_block["validationOutcomeIds"] = [tuning_record["outcomeId"]]
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._select_tuning_for_block(
                overlap_block, [1], tuning_cache, TUNING_Q,
                {"max_iter": 1}, ((2, 1), (3, 1)),
                revision_store=tuning_store, weights=WEIGHTS,
                evidence_kind="synthetic_fixture",
                execution_timestamp=FIXED_TS)
        self.assertEqual(context.exception.code, "tuning_outcome_overlap")
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._select_tuning_for_block(
                block, [2], {2: dict(tuning_cache[1], fold=2)},
                TUNING_Q, {"max_iter": 1}, ((2, 1), (3, 1)),
                revision_store=tuning_store, weights=WEIGHTS)
        self.assertEqual(context.exception.code, "tuning_fold_leakage")

    def test_competing_tuning_configs_and_pit_unchanged_by_post_cutoff_label(self):
        block = _block()
        origin = block["cohortEntries"][0]["case"]["origin"]
        cutoff = oof.latest_information_cutoff_before_origin(origin)["value"]
        row_a = _row(
            "pa", "2026-10-10", "ga", points=18,
            known_from="2026-10-11T12:00:00+00:00", current=False)
        row_b = _row(
            "pb", "2026-10-10", "gb", points=28,
            known_from="2026-10-11T12:00:00+00:00", current=False)
        actual_a = _outcome_score(row_a)
        actual_b = _outcome_score(row_b)
        late_a = _row(
            "pa", "2026-10-10", "ga", points=40,
            known_from="2026-11-10T12:00:00+00:00", current=True)
        late_b = _row(
            "pb", "2026-10-10", "gb", points=5,
            known_from="2026-11-10T12:00:00+00:00", current=True)
        store_clean = _store([row_a, row_b])
        store_late = _store([row_a, row_b, late_a, late_b])
        rec_a = _tuning_record(day="2026-10-10", game="ga", player="pa")
        rec_b = _tuning_record(day="2026-10-10", game="gb", player="pb")
        predictions = {
            "2x1": {str(float(q)): [actual_a, actual_b] for q in TUNING_Q},
            "3x1": {str(float(q)): [actual_a + 7.0, actual_b - 7.0]
                    for q in TUNING_Q},
        }
        # With the earlier-known labels config 2x1 wins; using the late
        # corrections would flip the winner to 3x1 for the same predictions.
        cache_clean = _make_tuning_cache([rec_a, rec_b], predictions)
        cache_late = _make_tuning_cache(
            [rec_a, rec_b], predictions)
        selected_clean, membership_clean = oof._select_tuning_for_block(
            block, [1], cache_clean, TUNING_Q, {"max_iter": 1},
            ((2, 1), (3, 1)), revision_store=store_clean, weights=WEIGHTS,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        selected_late, membership_late = oof._select_tuning_for_block(
            block, [1], cache_late, TUNING_Q, {"max_iter": 1},
            ((2, 1), (3, 1)), revision_store=store_late, weights=WEIGHTS,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        self.assertEqual(selected_clean, selected_late)
        self.assertEqual(membership_clean["selectedConfig"],
                         membership_late["selectedConfig"])
        self.assertEqual(membership_clean["configs"], membership_late["configs"])
        self.assertEqual(membership_clean["predictionEvidenceSha256"],
                         membership_late["predictionEvidenceSha256"])
        evidence_clean = {
            (item["outcomeId"], item["labelRevisionId"],
             item["labelValue"], item["labelAvailableAt"])
            for item in membership_clean["sourceLabelEvidence"]}
        evidence_late = {
            (item["outcomeId"], item["labelRevisionId"],
             item["labelValue"], item["labelAvailableAt"])
            for item in membership_late["sourceLabelEvidence"]}
        self.assertEqual(evidence_clean, evidence_late)
        self.assertTrue(all(
            item["laterCorrectionExcluded"]
            for item in membership_late["sourceLabelEvidence"]))
        self.assertEqual(
            membership_clean["sourceLabelEvidence"][0]["labelValue"],
            actual_a)
        self.assertEqual(
            membership_clean["sourceLabelEvidence"][1]["labelValue"],
            actual_b)
        # PIT calibration uses the same retained earlier revisions, so knots
        # and deterministic draws stay identical when only late corrections
        # differ.
        pred_a = _prediction_record(day="2026-10-10", game="ga", player="pa")
        pred_b = _prediction_record(day="2026-10-10", game="gb", player="pb")
        summary_clean, cal_clean = oof._build_calibration_for_block(
            block, [pred_a, pred_b], source_folds=[1], weights=WEIGHTS,
            revision_store=store_clean, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        summary_late, cal_late = oof._build_calibration_for_block(
            block, [pred_a, pred_b], source_folds=[1], weights=WEIGHTS,
            revision_store=store_late, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        self.assertEqual(summary_clean["knotsSha256"],
                         summary_late["knotsSha256"])
        self.assertEqual(cal_clean["inversePitKnots"],
                         cal_late["inversePitKnots"])
        self.assertEqual(cal_clean["calibrationInformationCutoff"],
                         cal_late["calibrationInformationCutoff"])
        self.assertEqual(cal_clean["labelResolutionInformationCutoff"],
                         cutoff)
        self.assertEqual(cal_clean["labelResolutionInformationCutoff"],
                         cal_late["labelResolutionInformationCutoff"])
        draws_clean, _ = md.quantile_draws(
            DEFAULT_RAW, 32, calibration_block=cal_clean)
        draws_late, _ = md.quantile_draws(
            DEFAULT_RAW, 32, calibration_block=cal_late)
        np.testing.assert_array_equal(draws_clean, draws_late)
        self.assertEqual(summary_clean["sourceFolds"], [1])
        self.assertEqual(summary_late["sourceFolds"], [1])

    def test_membership_weight_normalization_and_frozen_artifact_hash(self):
        block = _block()
        row = _row(
            "p1", "2026-10-10", "g1", points=20,
            known_from="2026-10-11T12:00:00+00:00")
        store = _store([row])
        record_1 = _prediction_record(
            day="2026-10-10", origin="2026-10-08T12:00:00+00:00",
            game="g1", player="p1", weight=2.0)
        record_2 = _prediction_record(
            day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
            game="g1", player="p1", weight=3.0)
        summary, cal_block = oof._build_calibration_for_block(
            block, [record_1, record_2], source_folds=[1], weights=WEIGHTS,
            revision_store=store, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        self.assertEqual(summary["sampleCaseCount"], 2)
        self.assertEqual(summary["distinctOutcomeCount"], 1)
        self.assertEqual(summary["weightSum"], 1.0)
        groups = summary["weightNormalization"]["groups"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["originalWeightSum"], 5.0)
        self.assertAlmostEqual(groups[0]["normalizedWeightSum"], 1.0)
        revisions = cal_block["labelEvidence"]["labelRevisions"]
        self.assertEqual(len(revisions), 2)
        self.assertAlmostEqual(sum(r["weight"] for r in revisions), 1.0)
        self.assertEqual(sorted(round(r["weight"], 6) for r in revisions),
                         [0.4, 0.6])
        # Filtering a later fold leaves repeated-origin weights normalized to
        # one for the surviving outcome.
        record_3 = _prediction_record(
            day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
            game="g1", player="p1", fold=2, weight=5.0)
        block_fold_3 = _block(fold=3)
        summary_filtered, cal_filtered = oof._build_calibration_for_block(
            block_fold_3, [dict(record_1, weight=0.4),
                           dict(record_3, weight=0.6)],
            source_folds=[1], weights=WEIGHTS, revision_store=store,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        self.assertEqual(summary_filtered["sourceCaseCount"], 1)
        self.assertEqual(summary_filtered["weightSum"], 1.0)
        self.assertEqual(
            cal_filtered["labelEvidence"]["labelRevisions"][0]["weight"],
            1.0)
        # Tuning selection normalizes repeated-origin weights as well.
        tuning_a = _tuning_record(
            day="2026-10-10", origin="2026-10-08T12:00:00+00:00",
            game="g1", player="p1", weight=2.0)
        tuning_b = _tuning_record(
            day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
            game="g1", player="p1", weight=3.0)
        cache = _make_tuning_cache(
            [tuning_a, tuning_b],
            {"2x1": {str(float(q)): [20.0, 20.0] for q in TUNING_Q},
             "3x1": {str(float(q)): [21.0, 21.0] for q in TUNING_Q}})
        selected, membership = oof._select_tuning_for_block(
            block, [1], cache, TUNING_Q, {"max_iter": 1}, ((2, 1), (3, 1)),
            revision_store=store, weights=WEIGHTS,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        self.assertEqual(membership["weightNormalization"]["groupCount"], 1)
        self.assertEqual(membership["weightNormalization"][
            "repeatedOriginOutcomeCount"], 1)
        weights = sorted(round(item["weight"], 6)
                         for item in membership["sourceLabelEvidence"])
        self.assertEqual(weights, [0.4, 0.6])
        # Tampered cached predictions without updating the content hash are
        # rejected before selection.
        bad_cache = copy.deepcopy(cache)
        key = next(iter(bad_cache[1]["configs"]))
        bad_cache[1]["configs"][key]["predictions"][
            str(float(TUNING_Q[0]))][0] += 100.0
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._select_tuning_for_block(
                block, [1], bad_cache, TUNING_Q, {"max_iter": 1},
                ((2, 1), (3, 1)), revision_store=store, weights=WEIGHTS)
        self.assertEqual(context.exception.code,
                         "tuning_prediction_hash_mismatch")
        # Frozen calibration artifact hash and strict artifact validation.
        self.assertTrue(md._is_sha256_hex(cal_block["calibrationArtifactSha256"]))
        validated = md._validate_calibration_block(cal_block)
        self.assertEqual(validated["calibrationArtifactSha256"],
                         cal_block["calibrationArtifactSha256"])
        tampered = copy.deepcopy(cal_block)
        tampered["inversePitKnots"][0] = 0.5
        with self.assertRaises(ValueError):
            md._validate_calibration_block(tampered)
        tampered_hash = copy.deepcopy(cal_block)
        tampered_hash["calibrationArtifactSha256"] = "0" * 64
        with self.assertRaises(ValueError):
            md._validate_calibration_block(tampered_hash)
        # Exported-membership validation rejects tampered artifact hash and
        # label evidence hash.
        fake_block = {
            "blockId": block["blockId"],
            "blockKind": block["blockKind"],
            "fold": block["fold"],
            "cohortEntries": block["cohortEntries"],
            "earliestValidationOrigin":
                block["cohortEntries"][0]["case"]["origin"],
        }
        bad_cal_map = copy.deepcopy(summary)
        bad_cal_map["calibrationBlock"]["calibrationArtifactSha256"] = "0" * 64
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_calibration_membership(
                bad_cal_map, fake_block)
        self.assertEqual(context.exception.code,
                         "invalid_calibration_membership")

    def test_completion_check_blocks_pending_outcome_and_supports_verified_result(self):
        block = _block()
        row = _row(
            "p1", "2026-10-10", "g1", points=20,
            known_from="2026-10-11T12:00:00+00:00")
        store = _store([row])
        record = _prediction_record(
            day="2026-10-10", game="g1", player="p1")
        cutoff = oof.latest_information_cutoff_before_origin(
            block["cohortEntries"][0]["case"]["origin"])["value"]
        blocked = oof.resolve_earlier_label_for_cutoff(
            record, cutoff=cutoff, revision_store=store,
            scoring_weights=WEIGHTS,
            completion_check=lambda game, player, as_of: {
                "checked": True, "present": True, "verifiedFinal": False,
                "blocksScoring": True, "reason": "FINAL_COMPLETION_PENDING"})
        self.assertFalse(blocked["eligible"])
        self.assertIsNone(blocked["labelValue"])
        self.assertEqual(blocked["labelStatus"], "pending")
        self.assertEqual(blocked["labelEligibility"],
                         "pending_final_completion")
        self.assertEqual(blocked["reason"], "FINAL_COMPLETION_PENDING")
        summary, _ = oof._build_calibration_for_block(
            block, [record], source_folds=[1], weights=WEIGHTS,
            revision_store=store,
            completion_check=lambda game, player, as_of: {
                "checked": True, "present": True, "verifiedFinal": False,
                "blocksScoring": True, "reason": "FINAL_COMPLETION_PENDING"})
        self.assertEqual(summary["sourceCaseCount"], 0)
        self.assertEqual(
            summary["excludedLabelCounts"].get("FINAL_COMPLETION_PENDING"), 1)
        verified = oof.resolve_earlier_label_for_cutoff(
            record, cutoff=cutoff, revision_store=store,
            scoring_weights=WEIGHTS,
            completion_check=lambda game, player, as_of: {
                "checked": True, "present": True, "verifiedFinal": True,
                "blocksScoring": False})
        self.assertTrue(verified["eligible"])
        self.assertIsNotNone(verified["labelValue"])

    def test_legacy_date_only_calibration_cannot_claim_authority(self):
        knots = np.clip(np.linspace(0.0, 1.0, md.CALIBRATION_KNOT_COUNT) * 0.9,
                        0.0, 1.0)
        legacy = {
            "mode": md.CALIBRATION_MODE_PIT,
            "method": "legacy_linear_knots",
            "calibrationInformationCutoff": "2026-04-30",
            "calibrationVersion": "direct-pit-calibration-1",
            "inversePitKnots": [float(v) for v in knots],
            "knotsSha256": replay.canonical_sha256([float(v) for v in knots]),
            "sampleCaseCount": 4,
            "evaluationOutcomesUsed": False,
        }
        diagnostic = md._validate_calibration_block(legacy)
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertFalse(diagnostic["authoritativeFitEligible"])
        self.assertTrue(diagnostic["legacyCalibrationArtifact"])
        with self.assertRaises(ValueError):
            md._validate_calibration_block(legacy, require_authoritative=True)
        claiming = dict(legacy, authoritativeFitEligible=True)
        with self.assertRaises(ValueError):
            md._validate_calibration_block(claiming)
        with self.assertRaises(ValueError):
            md.fit_pit_calibration(
                [{"fold": 1, "targetDate": "2026-10-10", "actual": 1.0,
                  "weight": 1.0, "rawQuantiles": [0.0] * len(QGRID)}],
                allow_legacy_diagnostic=True)
        # Date-only v2 block cannot claim authority either.
        legacy_records = [{
            "fold": 1, "targetDate": "2026-10-10", "actual": 20.0,
            "weight": 1.0,
            "rawQuantiles": [10.0 + i for i in range(len(QGRID))]}]
        v2 = md.fit_pit_calibration(
            legacy_records, information_cutoff="2026-11-01",
            fit_metadata={"evidenceKind": "real",
                          "scoringVersion": SCORING_VERSION,
                          "executionTimestamp": FIXED_TS},
            allow_legacy_diagnostic=True)
        self.assertFalse(v2["authoritativeFitEligible"])
        self.assertTrue(v2["diagnosticOnly"])
        self.assertTrue(v2["calibrationInformationCutoffDateOnly"])
        with self.assertRaises(ValueError):
            md._validate_calibration_block(v2, require_authoritative=True)

    def test_normal_oof_export_grading_fixture_declares_no_real_authority(self):
        data = build_synthetic_fixture()
        with tempfile.TemporaryDirectory(prefix="c21a-oof-") as tmp:
            outdir = Path(tmp) / "export"
            summary = oof.fit_and_export_corrected_oof(
                data["cases"], data["outcomes"],
                feature_matrix=data["features"],
                dataset_manifest=data["manifest"],
                corrected_manifest=data["manifest"],
                output_dir=outdir, scoring_weights=data["scoring_weights"],
                draw_count=320, evidence_kind="synthetic_fixture",
                revision_store=data["store"],
                model_config_overrides={"max_iter": 1},
                execution_timestamp=FIXED_TS)
            self.assertTrue(summary["syntheticOnly"])
            self.assertTrue(summary["notRealEvidence"])
            loaded = oof.load_corrected_oof_export(outdir)
            payload = loaded["payload"]
            self.assertTrue(payload["syntheticOnly"])
            self.assertFalse(payload["authorization"]["mayClaimRealEvidence"])
            self.assertFalse(payload["authorization"]["activationAllowed"])
            self.assertFalse(payload["historicalIssuedForecastClaim"])
            self.assertEqual(payload["reconstructionExecutionTimestamp"],
                             FIXED_TS)
            calibration_by_id = {
                item["calibrationId"]: item
                for item in payload["calibrationMaps"]}
            tuning_by_id = {
                item["blockId"]: item for item in payload["tuningSelections"]}
            for block in payload["fitBlocks"]:
                cal = calibration_by_id[block["calibrationId"]]
                tuning = tuning_by_id[block["blockId"]]
                self.assertTrue(tuning["diagnosticOnly"])
                self.assertTrue(tuning["syntheticOnly"])
                self.assertTrue(tuning["notRealEvidence"])
                self.assertFalse(tuning["authoritativeTuningEvidence"])
                self.assertEqual(tuning["predictionEvidence"][
                    "issuedHistoricalForecast"], False)
                self.assertEqual(tuning["predictionEvidence"][
                    "reconstructionExecutionTimestamp"], FIXED_TS)
                if block["blockId"] == "fold_1":
                    self.assertEqual(cal["mode"], md.CALIBRATION_MODE_NONE)
                    self.assertIsNone(cal["calibrationInformationCutoff"])
                else:
                    self.assertEqual(cal["mode"], md.CALIBRATION_MODE_PIT)
                    self.assertEqual(cal["calibrationVersion"],
                                     md.CALIBRATION_VERSION)
                    self.assertTrue(cal["diagnosticOnly"])
                    self.assertTrue(cal["syntheticOnly"])
                    self.assertFalse(cal["authoritativeFitEligible"])
                    self.assertTrue(md._is_sha256_hex(
                        cal["calibrationArtifactSha256"]))
                    # Cutoff is actual consumed label availability, never a
                    # max target date or a late label.
                    self.assertEqual(cal["calibrationInformationCutoff"],
                                     cal["maxConsumedLabelAvailableAt"])
                    self.assertLess(
                        replay.parse_timestamp(
                            cal["labelResolutionInformationCutoff"]),
                        replay.parse_timestamp(
                            block["earliestValidationOrigin"]))
                    self.assertTrue(cal["sourceFolds"])
                    self.assertTrue(all(
                        int(src) < int(block["fold"])
                        for src in cal["sourceFolds"])
                        if block["fold"] else True)
                    for revision in cal["calibrationBlock"]["labelEvidence"][
                            "labelRevisions"]:
                        self.assertLessEqual(
                            replay.parse_timestamp(
                                revision["labelAvailableAt"]),
                            replay.parse_timestamp(
                                cal["labelResolutionInformationCutoff"]))
                self.assertFalse(block["predictionAvailability"][
                    "issuedHistoricalForecast"])
                self.assertEqual(block["predictionAvailability"][
                    "reconstructionExecutionTimestamp"], FIXED_TS)
                raw_manifest = block["rawFitManifest"]
                if block["blockId"] != "fold_1":
                    self.assertIsNotNone(raw_manifest[
                        "maxConsumedLabelAvailableAt"])
                    self.assertTrue(raw_manifest["tuningEvidence"][
                        "sourceLabelEvidence"])
                    self.assertTrue(raw_manifest["predictionAvailability"][
                        "tuningPredictionEvidenceSha256"])
                if block["calibrationMode"] == md.CALIBRATION_MODE_PIT:
                    calibrated_manifest = block["calibratedFitManifest"]
                    self.assertEqual(
                        calibrated_manifest["calibrationInformationCutoff"],
                        calibrated_manifest[
                            "calibrationMaxConsumedLabelAvailableAt"])
                    self.assertEqual(
                        calibrated_manifest["calibrationEvidence"][
                            "labelEvidence"]["labelRevisions"],
                        calibrated_manifest["calibrationEvidence"][
                            "labelEvidence"].get("labelRevisions"))
                    self.assertTrue(calibrated_manifest[
                        "calibrationEvidence"]["labelEvidence"][
                            "labelRevisions"])
                    self.assertTrue(calibrated_manifest[
                        "calibrationEvidence"]["predictionEvidence"][
                        "predictionSetIds"])
                # Tuning selection evidence records policy cutoff strictly
                # before block origin and actual max consumed label.
                self.assertLess(
                    replay.parse_timestamp(
                        tuning["sourceInformationCutoff"]),
                    replay.parse_timestamp(block["earliestValidationOrigin"]))
                if tuning["maxConsumedLabelAvailableAt"] is not None:
                    self.assertLess(
                        replay.parse_timestamp(
                            tuning["maxConsumedLabelAvailableAt"]),
                        replay.parse_timestamp(
                            block["earliestValidationOrigin"]))
            fold2_tuning = tuning_by_id["fold_2"]
            self.assertEqual(
                fold2_tuning["sourceInformationCutoff"],
                "2026-02-04T11:59:59.999999+00:00")
            self.assertEqual(
                fold2_tuning["maxConsumedLabelAvailableAt"],
                "2026-01-13T12:00:00+00:00")
            self.assertEqual(fold2_tuning["sourceDateRange"],
                             ["2026-01-05", "2026-01-12"])
            fold2_cal = calibration_by_id["calib_fold_2"]
            self.assertEqual(fold2_cal["calibrationInformationCutoff"],
                             "2026-01-13T12:00:00+00:00")
            self.assertEqual(
                fold2_cal["labelResolutionInformationCutoff"],
                "2026-02-04T11:59:59.999999+00:00")
            self.assertEqual(fold2_cal["sourceDateRange"],
                             ["2026-01-05", "2026-01-12"])
            # Synthetic export cannot request authoritative consumption.
            with self.assertRaises(oof.DirectOOFError) as context:
                oof.load_corrected_oof_export(
                    outdir, require_authoritative=True)
            self.assertEqual(context.exception.code,
                             "non_authoritative_fit_evidence")
            # Tampered label evidence membership fails validation.
            bad_maps = copy.deepcopy(payload["calibrationMaps"])
            for item in bad_maps:
                if item["mode"] == md.CALIBRATION_MODE_PIT:
                    item["calibrationBlock"]["labelEvidence"][
                        "labelRevisions"][0]["labelRevisionHash"] = "0" * 64
                    break
            with self.assertRaises(oof.DirectOOFError):
                oof._validate_exported_arrays_and_membership(
                    loaded["arrays"], payload["fitBlocks"],
                    payload["tuningSelections"], bad_maps,
                    weights=loaded["scoringWeights"],
                    require_authoritative=False)
            # Grading fixture still runs on the fixture-only export.
            grade = oof.grade_corrected_oof_export(
                outdir, bootstrap_replicates=4, recent_reference=False)
            self.assertEqual(
                grade["status"],
                "candidate_diagnostics_only_comparator_blocked")
            self.assertTrue(any(
                item["code"] == "released_comparator_package_blocked"
                for item in grade["blockers"]))
            # Real export remains blocked before fit/export on non-real
            # manifests and cannot use fixture revision rows as authority.
            with self.assertRaises(oof.DirectOOFError) as context:
                oof.fit_and_export_corrected_oof(
                    data["cases"], data["outcomes"],
                    feature_matrix=data["features"],
                    dataset_manifest=data["manifest"],
                    corrected_manifest=data["manifest"],
                    output_dir=Path(tmp) / "real-blocked",
                    scoring_weights=data["scoring_weights"], draw_count=320,
                    evidence_kind="real", revision_store=data["store"],
                    model_config_overrides={"max_iter": 1})
            self.assertEqual(context.exception.code,
                             "non_authoritative_or_unfrozen_dataset")
            # Without a frozen revision store, normal synthetic export still
            # fails closed to default tuning/no calibration with explicit
            # reasons instead of using current outcome scores.
            outdir_no_store = Path(tmp) / "export-no-store"
            summary_no_store = oof.fit_and_export_corrected_oof(
                data["cases"], data["outcomes"],
                feature_matrix=data["features"],
                dataset_manifest=data["manifest"],
                corrected_manifest=data["manifest"],
                output_dir=outdir_no_store,
                scoring_weights=data["scoring_weights"], draw_count=320,
                evidence_kind="synthetic_fixture", revision_store=None,
                model_config_overrides={"max_iter": 1},
                execution_timestamp=FIXED_TS)
            loaded_no_store = oof.load_corrected_oof_export(outdir_no_store)
            payload_no_store = loaded_no_store["payload"]
            for cal in payload_no_store["calibrationMaps"]:
                self.assertEqual(cal["mode"], md.CALIBRATION_MODE_NONE)
                self.assertIsNone(cal["calibrationInformationCutoff"])
                self.assertIn("no strictly earlier eligible OOF calibration",
                              cal.get("reason") or "")
                if cal["calibrationId"] != "calib_fold_1":
                    self.assertIn("no_eligible_earlier_known_labels",
                                  {item["code"] for item in (
                                      cal.get("blockers") or [])})
            for tuning in payload_no_store["tuningSelections"]:
                if tuning["blockId"] != "fold_1":
                    self.assertEqual(
                        tuning["selectionMode"],
                        "predeclared_default_no_earlier_tuning_records")
                    self.assertIn("missing_frozen_revision_store",
                                  tuning["excludedLabelCounts"])
            self.assertTrue(summary_no_store["syntheticOnly"])


if __name__ == "__main__":
    unittest.main()
