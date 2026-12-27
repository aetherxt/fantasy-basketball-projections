"""Offline tests for the Part II task 8 distribution ensemble optimizer/samplers."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_ensemble as me
from . import ml_features as mf
from . import ml_replay as mr
from . import model

ROOT = Path(__file__).resolve().parent.parent


def _subprocess_env():
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "JOBLIB_NUM_THREADS"):
        env[key] = "2"
    env["PYTHONPATH"] = str(ROOT)
    return env


def _identity(origin="2027-01-08T12:00:00+00:00", target_date="2027-01-10",
              game_id="9001", player_id="8001"):
    origin = me.replay.iso_timestamp(origin)
    return {
        "origin": origin, "targetDate": target_date,
        "gameId": str(game_id), "playerId": str(player_id),
        "caseId": me.replay.case_id(origin, target_date, str(player_id), str(game_id)),
        "outcomeId": mf.outcome_id(target_date, str(game_id), str(player_id)),
    }


def _case_identity_fields(origin="2027-01-08T12:00:00+00:00",
                          target_date="2027-01-10", game_id="9001",
                          player_id="8001"):
    fields = _identity(origin, target_date, game_id, player_id)
    return {
        "caseId": fields["caseId"], "outcomeId": fields["outcomeId"],
        "origin": fields["origin"], "targetDate": fields["targetDate"],
        "gameId": fields["gameId"], "playerId": fields["playerId"],
        "featureVersion": mf.FEATURE_VERSION,
        "league": mr.PRIMARY_LEAGUE["leagueId"], "seed": 999,
    }


class EnsembleNumericTests(unittest.TestCase):
    def test_hand_discrete_mixture_probabilities_and_crps(self):
        draws_a = np.array([0.0, 10.0])
        draws_b = np.array([6.0, 6.0])
        A = me.a_terms([draws_a, draws_b], 5.0)
        B = me.pair_expectation_matrix([draws_a, draws_b])
        np.testing.assert_allclose(A, [5.0, 1.0])
        # E|0-6|=6 and E|10-6|=4, so the pair expectation is their mean 5.
        np.testing.assert_allclose(B, [[5.0, 5.0], [5.0, 0.0]])
        # Brute-force pair expectations agree with sorted prefix method.
        for x in ([0.0, 10.0], [6.0, 6.0], [1.0, 3.0, 8.0, 12.5]):
            for y in ([0.0, 10.0], [6.0, 6.0], [-2.0, 4.0, 9.0]):
                brute = np.mean(np.abs(np.asarray(x)[:, None] - np.asarray(y)[None, :]))
                self.assertAlmostEqual(me.pair_expectation_sorted(x, y), brute, places=12)
                self.assertAlmostEqual(me.pair_expectation_batched(x, y, batch_size=2),
                                       brute, places=12)
        weights = np.array([0.5, 0.5])
        # w^T A - 0.5 w^T B w = 3 - 1.875 = 1.125.
        self.assertAlmostEqual(me.mean_crps_objective(weights, A, B), 1.125, places=12)
        self.assertAlmostEqual(mr.empirical_crps([0.0, 6.0, 6.0, 10.0], 5.0),
                               1.125, places=12)
        case = {
            "caseId": "hand", "outcomeId": "hand-outcome",
            "actual": 5.0, "officialZeroOverride": False, "caseWeight": 1.0,
            "components": {
                "A": {"available": True, "status": "usable", "scoreDraws": draws_a},
                "B": {"available": True, "status": "usable", "scoreDraws": draws_b},
            },
            "outcomeLine": None,
        }
        metrics = me.mixture_case_metrics(case, {"A": 0.5, "B": 0.5},
                                           thresholds=(5.0, 6.0))["metrics"]
        self.assertAlmostEqual(metrics["crps"], 1.125, places=12)
        self.assertAlmostEqual(metrics["strictBeatProbabilities"][5.0], 0.75, places=12)
        self.assertAlmostEqual(metrics["strictBeatProbabilities"][6.0], 0.25, places=12)
        # Strict > at threshold 5: actual=5 does not beat; Brier = .75^2 and .25^2.
        self.assertAlmostEqual(metrics["strictBeatBrier"], 0.3125, places=12)
        self.assertAlmostEqual(metrics["median"], 6.0, places=12)
        self.assertAlmostEqual(me.weighted_quantile([0.0, 10.0], [1.0, 1.0], 0.5), 5.0,
                               places=12)

    def test_optimizer_all_on_one_equal_and_grid(self):
        # A dominates when actual=10: all weight belongs on B.
        A = me.a_terms([[0.0, 0.0], [10.0, 10.0]], 10.0)
        B = me.pair_expectation_matrix([[0.0, 0.0], [10.0, 10.0]])
        solution = me.optimize_from_ab(A, B, 0.0)
        self.assertTrue(solution["success"])
        np.testing.assert_allclose(solution["weights"], [0.0, 1.0], atol=1e-6)
        self.assertAlmostEqual(solution["objective"], 0.0, places=8)
        # Mixture example actual=5: equal weights are optimal at CRPS 2.5.
        A2 = me.a_terms([[0.0, 0.0], [10.0, 10.0]], 5.0)
        B2 = me.pair_expectation_matrix([[0.0, 0.0], [10.0, 10.0]])
        equal = me.equal_weights(2)
        self.assertEqual(equal.tolist(), [0.5, 0.5])
        self.assertAlmostEqual(me.mean_crps_objective(equal, A2, B2), 2.5, places=12)
        solution2 = me.optimize_from_ab(A2, B2, 0.0)
        np.testing.assert_allclose(solution2["weights"], [0.5, 0.5], atol=1e-4)
        self.assertAlmostEqual(solution2["objective"], 2.5, places=8)
        grid = me.simplex_grid(2, step=0.05)
        grid_values = [me.mean_crps_objective(row, A2, B2) for row in grid]
        best_index = int(np.argmin(grid_values))
        np.testing.assert_allclose(grid[best_index], [0.5, 0.5], atol=1e-12)
        self.assertAlmostEqual(float(np.min(grid_values)), 2.5, places=12)
        self.assertLessEqual(solution2["objective"], float(np.min(grid_values)) + 1e-9)
        method_solution = me.optimize_from_ab(A2, B2, 0.0, method="projected_simplex")
        np.testing.assert_allclose(method_solution["weights"], [0.5, 0.5], atol=1e-6)
        # Penalty pulls a boundary optimum toward equal weights.
        penalized = me.optimize_from_ab(A, B, 10.0)
        self.assertGreater(penalized["weights"][0], 0.0)
        self.assertLess(penalized["weights"][0], 0.5)
        self.assertAlmostEqual(float(penalized["weights"].sum()), 1.0, places=12)
        self.assertAlmostEqual(
            penalized["objective"],
            me.penalized_objective(penalized["weights"], A, B, 10.0), places=12)
        # Single component and invalid inputs.
        one = me.optimize_from_ab([2.0], [[1.0]], 0.0)
        self.assertEqual(one["weights"].tolist(), [1.0])
        with self.assertRaises(ValueError):
            me.optimize_from_ab(A, B, -1.0)
        with self.assertRaises(ValueError):
            me._as_weights_dict({"a": 0.7, "b": 0.7})

    def test_crossing_quantiles_fractional_ties_and_score_box_fields(self):
        # Component medians cross but mixture median is computed from full draws.
        case = {
            "caseId": "cross", "outcomeId": "cross-outcome", "actual": 5.0,
            "officialZeroOverride": False, "caseWeight": 1.0,
            "components": {
                "A": {"available": True, "status": "usable",
                      "scoreDraws": np.array([0.0, 0.0, 10.0])},
                "B": {"available": True, "status": "usable",
                      "scoreDraws": np.array([0.0, 10.0, 10.0])},
            },
            "outcomeLine": None,
        }
        metrics = me.mixture_case_metrics(
            case, {"A": 0.5, "B": 0.5}, thresholds=(0.0, 5.0, 10.0))["metrics"]
        self.assertEqual(metrics["median"], 5.0)
        self.assertAlmostEqual(metrics["strictBeatProbabilities"][0.0], 0.5, places=12)
        # Strict > at exact fractional tie.
        strict = mr.threshold_probabilities(np.array([5.0, 5.0, 10.0]), [5.0], strict=True)
        non_strict = mr.threshold_probabilities(np.array([5.0, 5.0, 10.0]), [5.0],
                                                strict=False)
        self.assertAlmostEqual(strict[5.0], 1.0 / 3.0, places=12)
        self.assertEqual(non_strict[5.0], 1.0)
        # Vectorized scorer matches model.score including bonuses/dd/td/turnovers.
        lines = [
            me.canonical_box_line(),
            me.canonical_box_line(pts=40, fgm=14, fga=25, fg3m=4, fg3a=9,
                                  ftm=8, fta=9, oreb=3, dreb=12, ast=11, stl=2,
                                  blk=1, tov=4, pf=3, tf=1, ff=1),
            me.canonical_box_line(pts=0, fgm=0, fga=2, fg3m=0, fg3a=1,
                                  ftm=0, fta=0, oreb=0, dreb=0, ast=0, stl=0,
                                  blk=0, tov=0, pf=0, tf=0, ff=0),
        ]
        fields = me.box_fields_from_lines(lines)
        for weights in (mr.PRIMARY_WEIGHTS, mr.ALTERNATE_WEIGHTS):
            vectorized = me.score_box_fields(fields, weights)
            expected = np.asarray([model.score(line, weights) for line in lines])
            np.testing.assert_allclose(vectorized, expected, atol=1e-9)


class EnsembleContractTests(unittest.TestCase):
    def _bundle(self, component_id, rows, **kwargs):
        return me.make_synthetic_bundle(
            component_id, rows,
            scoring_weights=kwargs.pop("scoring_weights", mr.PRIMARY_WEIGHTS),
            **kwargs)

    def test_bundle_identity_duplicates_cutoff_and_scoring_version(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        row = {"origin": "2027-01-08T12:00:00+00:00",
               "targetDate": "2027-01-10", "gameId": "9001",
               "playerId": "8001", "actual": 5.0,
               "scoreDraws": [0.0, 10.0], "trainingCutoff": "2027-01-01"}
        bundle = self._bundle("A", [row], scoring_weights=weights)
        cohort = me.build_cohort([bundle], scoring_weights=weights,
                                 scoring_version=mr.PRIMARY_SCORING_VERSION,
                                 ensemble_kind="score_only")
        self.assertEqual(cohort["counts"]["eligiblePlayedCases"], 1)
        self.assertEqual(cohort["eligibleCases"][0]["caseId"],
                         _identity()["caseId"])
        # Duplicated case IDs inside one bundle.
        duplicate = self._bundle("A", [row, row], scoring_weights=weights)
        with self.assertRaisesRegex(ValueError, "duplicated caseId"):
            me.normalize_component_bundle(duplicate)
        # Non-canonical caseId/outcomeId rejected.
        bad_id = self._bundle("A", [dict(row, caseId="not-canonical")],
                              scoring_weights=weights)
        with self.assertRaisesRegex(ValueError, "canonical task 1 identity"):
            me.normalize_component_bundle(bad_id)
        bad_outcome = self._bundle("A", [dict(row, outcomeId="wrong")],
                                   scoring_weights=weights)
        with self.assertRaisesRegex(ValueError, "canonical task 1 outcomeId"):
            me.normalize_component_bundle(bad_outcome)
        # Fit cutoff leakage variants.
        for cutoff in ("2027-01-10", "2027-01-11"):
            leak = self._bundle("A", [dict(row, trainingCutoff=cutoff)],
                                scoring_weights=weights)
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                me.normalize_component_bundle(leak)
        not_oof = self._bundle("A", [row], scoring_weights=weights,
                               bundle_out_of_fold=False)
        not_oof["cases"][0].pop("outOfFold", None)
        with self.assertRaisesRegex(ValueError, "out-of-fold"):
            me.normalize_component_bundle(not_oof)
        fold_row = {"origin": "2026-03-04T12:00:00+00:00",
                    "targetDate": "2026-03-05", "gameId": "9002",
                    "playerId": "8002", "actual": 5.0,
                    "scoreDraws": [1.0, 2.0], "fold": 3,
                    "trainingCutoff": "2026-02-26"}
        fold_bundle = self._bundle("A", [fold_row], scoring_weights=weights)
        fold_bundle["cases"][0]["fold"] = 3
        fold_bundle["cases"][0].pop("foldInfo", None)
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            me.normalize_component_bundle(fold_bundle)
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            me.validate_fit_cohort_split([{"caseId": "x", "targetDate": "2026-10-01"}],
                                         before_date="2026-10-01")
        # Mixed scoring versions/leagues never combine.
        alternate = self._bundle("B", [row], scoring_weights=mr.ALTERNATE_WEIGHTS,
                                 league_id=mr.ALTERNATE_LEAGUE["leagueId"])
        with self.assertRaisesRegex(ValueError, "mixed scoring versions"):
            me.build_cohort([bundle, alternate], scoring_weights=weights,
                            scoring_version=mr.PRIMARY_SCORING_VERSION)
        # Record identity mismatch within cross-component case.
        mismatch_row = dict(row, playerId="8001", actual=6.0)
        mismatch = self._bundle("B", [mismatch_row], scoring_weights=weights)
        with self.assertRaisesRegex(ValueError, "outcome mismatch"):
            me.build_cohort([bundle, mismatch], scoring_weights=weights,
                            scoring_version=mr.PRIMARY_SCORING_VERSION)
        # Feature version mismatch.
        wrong_feature = self._bundle("A", [row], scoring_weights=weights)
        wrong_feature["featureVersion"] = "pit-ml-features-999"
        with self.assertRaisesRegex(ValueError, "featureVersion mismatch"):
            me.normalize_component_bundle(wrong_feature)
        # Bundle-level outOfFold=false is rejected even if records claim true.
        bundle_flag_false = self._bundle("A", [row], scoring_weights=weights,
                                         bundle_out_of_fold=False)
        with self.assertRaisesRegex(ValueError, "out-of-fold"):
            me.normalize_component_bundle(bundle_flag_false)

    def test_shared_origin_cutoff_validator_and_calibration_artifacts(self):
        # The ensemble validator keeps its signature but now requires origin
        # and delegates to the shared strict-before-origin cutoff primitive.
        with self.assertRaisesRegex(ValueError, "origin is required"):
            me.validate_cutoff("2027-01-07", "2027-01-10", origin=None)
        with self.assertRaisesRegex(ValueError, "origin is required"):
            me.validate_cutoff("2027-01-07", "2027-01-10", origin="")
        origin = "2027-01-08T12:00:00+00:00"
        self.assertEqual(
            me.validate_cutoff("2027-01-07", "2027-01-10", origin=origin),
            "2027-01-07")
        # Date-only same-day cutoff, exact timestamp equality (including
        # UTC-offset spellings), and a cutoff after origin are all rejected.
        for bad in ("2027-01-08", "2027-01-08T12:00:00+00:00",
                    "2027-01-08T07:00:00-05:00",
                    "2027-01-09T00:00:00+00:00"):
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                me.validate_cutoff(bad, "2027-01-10", origin=origin)
        # Date-only boundary equality at midnight UTC is ineligible.
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            me.validate_cutoff("2027-01-07", "2027-01-10",
                               origin="2027-01-08T00:00:00+00:00")
        self.assertEqual(
            me.validate_cutoff("2027-01-07", "2027-01-10",
                               origin="2027-01-08T00:00:01+00:00"),
            "2027-01-07")
        # Explicit UTC offset strictly before origin is canonicalized.
        self.assertEqual(
            me.validate_cutoff("2027-01-08T06:59:59-05:00", "2027-01-10",
                               origin=origin),
            "2027-01-08T11:59:59+00:00")
        # Target-date, evaluation-start and fold membership constraints remain
        # additional to the origin check.
        with self.assertRaisesRegex(ValueError, "targetDate"):
            me.validate_cutoff("2027-01-10", "2027-01-10",
                               origin="2027-01-11T12:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "evaluation block start"):
            me.validate_cutoff("2027-01-07", "2027-01-10", origin=origin,
                               evaluation_start="2027-01-07")
        self.assertEqual(
            me.validate_cutoff("2026-10-28", "2026-10-29",
                               origin="2026-10-29T12:00:00+00:00", fold=6),
            "2026-10-28")
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            me.validate_cutoff("2026-10-28", "2026-10-29",
                               origin="2026-10-24T12:00:00+00:00", fold=6)
        with self.assertRaisesRegex(ValueError, "outside fold 6 validation window"):
            me.validate_cutoff("2026-10-28", "2026-12-01",
                               origin="2026-12-01T12:00:00+00:00", fold=6)
        with self.assertRaisesRegex(ValueError, "exceeds fold 6 trainEnd"):
            me.validate_cutoff("2026-10-29T06:00:00+00:00", "2026-10-30",
                               origin="2026-10-29T12:00:00+00:00", fold=6)
        # Calibration artifact cutoff must also strictly precede origin.
        self.assertEqual(
            me.validate_cutoff("2027-01-07", "2027-01-10", origin=origin,
                               calibration_cutoff="2027-01-07T23:00:00+00:00"),
            "2027-01-07")
        for bad_calibration in ("2027-01-08", "2027-01-08T12:00:00+00:00",
                                "2027-01-08T07:00:00-05:00"):
            with self.assertRaisesRegex(
                    ValueError, "fit cutoff leakage: calibrationCutoff"):
                me.validate_cutoff("2027-01-07", "2027-01-10", origin=origin,
                                   calibration_cutoff=bad_calibration)

    def test_bundle_fit_manifest_artifact_cutoffs_and_repeated_leads(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        origin = "2027-01-08T12:00:00+00:00"
        row = {"origin": origin, "targetDate": "2027-01-10",
               "gameId": "9001", "playerId": "8001", "actual": 5.0,
               "scoreDraws": [0.0, 10.0], "trainingCutoff": "2027-01-07"}
        fit = me.replay.make_fit_manifest(
            fit_information_cutoff="2027-01-07",
            training_outcome_ids=["2027-01-05|9001|8001"],
            training_outcome_date_range={"from": "2027-01-01", "to": "2027-01-05"},
            model_version="pit-model-1", calibration_version="pit-cal-1",
            preprocessing_version="pit-prep-1",
            fit_type="retrospective_reconstruction",
            retrospective=True,
            execution_timestamp="2026-12-20T12:00:00+00:00",
            inputs=[{"source": "appearance_revisions", "revisionId": "rev-1",
                     "availableAt": "2027-01-06T22:00:00+00:00",
                     "evidenceQuality": "recorded_observation"}],
            calibration_information_cutoff="2027-01-07T12:00:00+00:00",
            artifact_cutoffs={"threshold_grid": "2027-01-07T10:00:00+00:00"})
        bundle = self._bundle("A", [row], scoring_weights=weights,
                              bundle_fit_manifest=fit)
        normalized = me.normalize_component_bundle(bundle)
        (only_case,) = normalized["cases"].values()
        self.assertEqual(only_case["identity"]["outcomeId"],
                         "2027-01-10|9001|8001")
        self.assertEqual(only_case["fitManifest"], me.replay.validate_fit_manifest(
            fit, origin=origin, target_date="2027-01-10",
            evaluated_outcome_ids=["2027-01-10|9001|8001"]))
        # Outcome overlap: the evaluated target outcome may not appear in fit
        # training outcomes, including through another lead origin.
        overlap_fit = copy.deepcopy(fit)
        overlap_fit["trainingOutcomeIds"] = ["2027-01-10|9001|8001"]
        overlap_bundle = self._bundle("A", [row], scoring_weights=weights,
                                      bundle_fit_manifest=overlap_fit)
        with self.assertRaisesRegex(ValueError, "evaluated outcome"):
            me.normalize_component_bundle(overlap_bundle)
        # Nested fit manifests are validated too (record/case/prediction slots).
        record_fit_bundle = self._bundle(
            "A", [dict(row, fitManifest=fit)], scoring_weights=weights)
        me.normalize_component_bundle(record_fit_bundle)
        leaky_fit = copy.deepcopy(fit)
        leaky_fit["artifactCutoffs"]["threshold_grid"] = origin
        leaky_fit_bundle = self._bundle(
            "A", [dict(row, fitManifest=leaky_fit)], scoring_weights=weights)
        with self.assertRaisesRegex(
                ValueError, "fit cutoff leakage: artifactCutoffs\\[threshold_grid\\]"):
            me.normalize_component_bundle(leaky_fit_bundle)
        # Top-level bundle artifactCutoffs cover all fitted-artifact roles.
        roles_bundle = self._bundle("A", [row], scoring_weights=weights)
        roles_bundle["artifactCutoffs"] = {
            "threshold_grid": "2027-01-07",
            "feature_imputer": "2027-01-07T10:00:00+00:00",
            "ensemble_weights": "2027-01-07T11:00:00+00:00"}
        me.normalize_component_bundle(roles_bundle)
        late_role_bundle = self._bundle("A", [row], scoring_weights=weights)
        late_role_bundle["artifactCutoffs"] = {
            "threshold_grid": "2027-01-08T12:00:00+00:00"}
        with self.assertRaisesRegex(
                ValueError, "fit cutoff leakage: artifactCutoffs\\[threshold_grid\\]"):
            me.normalize_component_bundle(late_role_bundle)
        unknown_role_bundle = self._bundle("A", [row], scoring_weights=weights)
        unknown_role_bundle["artifactCutoffs"] = {
            "not_a_role": "2027-01-07"}
        with self.assertRaisesRegex(ValueError, "unknown artifactCutoffs role"):
            me.normalize_component_bundle(unknown_role_bundle)
        # Calibration cutoffs on the row/record and nested calibration artifact
        # must strictly precede origin, while a strictly earlier one is kept.
        for bad_calibration in ("2027-01-08", "2027-01-08T12:00:00+00:00"):
            late_cal = self._bundle(
                "A", [dict(row, calibrationCutoff=bad_calibration)],
                scoring_weights=weights)
            with self.assertRaisesRegex(
                    ValueError, "fit cutoff leakage: calibrationCutoff"):
                me.normalize_component_bundle(late_cal)
        good_cal = self._bundle(
            "A", [dict(row, calibrationCutoff="2027-01-07T23:00:00+00:00")],
            scoring_weights=weights)
        normalized_cal = me.normalize_component_bundle(good_cal)
        self.assertEqual(
            normalized_cal["cases"][next(iter(
                normalized_cal["cases"]))]["calibrationCutoff"],
            "2027-01-07T23:00:00+00:00")
        # Repeated lead origins for the same target outcome are distinct cases;
        # a static fit cutoff must strictly precede the earliest lead origin.
        lead_rows = [
            {"origin": "2027-01-07T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "9001", "playerId": "8001", "actual": 5.0,
             "scoreDraws": [0.0, 10.0], "trainingCutoff": "2027-01-06"},
            {"origin": "2027-01-09T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "9001", "playerId": "8001", "actual": 5.0,
             "scoreDraws": [0.0, 10.0], "trainingCutoff": "2027-01-06"},
        ]
        leads = me.normalize_component_bundle(
            self._bundle("A", lead_rows, scoring_weights=weights))
        self.assertEqual(len(leads["cases"]), 2)
        self.assertEqual(
            {case["identity"]["outcomeId"] for case in leads["cases"].values()},
            {"2027-01-10|9001|8001"})
        self.assertEqual(
            len({case["identity"]["caseId"] for case in leads["cases"].values()}), 2)
        bad_leads = [
            {"origin": "2027-01-07T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "9001", "playerId": "8001", "actual": 5.0,
             "scoreDraws": [0.0, 10.0], "trainingCutoff": "2027-01-07"},
            {"origin": "2027-01-09T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "9001", "playerId": "8001", "actual": 5.0,
             "scoreDraws": [0.0, 10.0], "trainingCutoff": "2027-01-07"},
        ]
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            me.normalize_component_bundle(
                self._bundle("A", bad_leads, scoring_weights=weights))
        # Cross-fold outcome duplication: an earlier fold-fit outcome is valid
        # training evidence, but the evaluated fold-6 outcome itself is not.
        fold6_row = {"origin": "2026-10-29T12:00:00+00:00",
                     "targetDate": "2026-10-29", "gameId": "9001",
                     "playerId": "8001", "actual": 5.0,
                     "scoreDraws": [0.0, 10.0], "trainingCutoff": "2026-10-28",
                     "fold": 6}
        fold_fit = me.replay.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=["2026-10-15|9001|8001"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-15"},
            model_version="pit-model-6", preprocessing_version="pit-prep-6",
            execution_timestamp="2026-12-20T12:00:00+00:00",
            inputs=[{"source": "appearance_revisions", "revisionId": "rev-fold6",
                     "availableAt": "2026-10-27T22:00:00+00:00",
                     "evidenceQuality": "recorded_observation"}])
        fold_bundle = self._bundle(
            "A", [fold6_row], scoring_weights=weights,
            bundle_fold=6, bundle_fit_manifest=fold_fit)
        fold_bundle["cases"][0]["fold"] = 6
        fold_bundle["cases"][0].pop("foldInfo", None)
        me.normalize_component_bundle(fold_bundle)
        duplicate_fold_fit = copy.deepcopy(fold_fit)
        duplicate_fold_fit["trainingOutcomeIds"] = ["2026-10-29|9001|8001"]
        duplicate_bundle = self._bundle(
            "A", [fold6_row], scoring_weights=weights,
            bundle_fold=6, bundle_fit_manifest=duplicate_fold_fit)
        duplicate_bundle["cases"][0]["fold"] = 6
        duplicate_bundle["cases"][0].pop("foldInfo", None)
        with self.assertRaisesRegex(ValueError, "evaluated outcome"):
            me.normalize_component_bundle(duplicate_bundle)
        # Mutating the target outcome actual value does not change fit-cutoff
        # validation; outcome-strip cases keep identical fit identity checks.
        mutated = copy.deepcopy(fold_bundle)
        mutated["cases"][0]["outcome"]["actual"] = 31.0
        me.normalize_component_bundle(mutated)
        # Fold-cohort validation requires each case origin.
        cohort_cases = [{"caseId": "c1", "targetDate": "2026-10-29",
                         "trainingCutoff": "2026-10-28"}]
        with self.assertRaisesRegex(ValueError, "missing origin"):
            me._validate_fold_cohort("6", cohort_cases)
        cohort_cases[0]["origin"] = "2026-10-24T12:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            me._validate_fold_cohort("6", cohort_cases)
        cohort_cases[0]["origin"] = "2026-10-29T12:00:00+00:00"
        self.assertEqual(me._validate_fold_cohort("6", cohort_cases)["fold"], 6)

    def test_missing_component_policies_cohorts_and_evaluation(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        baseline_rows = [
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g1", "playerId": "p1", "actual": 5.0,
             "scoreDraws": [4.0, 6.0], "trainingCutoff": "2027-01-01"},
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g2", "playerId": "p2", "actual": 6.0,
             "scoreDraws": [4.0, 6.0], "trainingCutoff": "2027-01-01"},
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g3", "playerId": "p3", "actual": 7.0,
             "scoreDraws": [4.0, 6.0], "trainingCutoff": "2027-01-01"},
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g4", "playerId": "p4", "actual": None,
             "playedVerified": False, "scoreDraws": [4.0, 6.0],
             "trainingCutoff": "2027-01-01"},
        ]
        component_b_rows = [
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g1", "playerId": "p1", "actual": 5.0,
             "scoreDraws": [5.0, 5.0], "trainingCutoff": "2027-01-01"},
            # g2 omitted -> component missing entirely
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g3", "playerId": "p3", "actual": 7.0,
             "status": "fallback", "scoreDraws": [6.0, 8.0],
             "trainingCutoff": "2027-01-01"},
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g4", "playerId": "p4", "actual": None,
             "playedVerified": False, "scoreDraws": [5.0, 5.0],
             "trainingCutoff": "2027-01-01"},
        ]
        baseline_bundle = self._bundle("baseline", baseline_rows, scoring_weights=weights)
        component_bundle = self._bundle("component", component_b_rows,
                                        scoring_weights=weights)
        cohort = me.build_cohort(
            [baseline_bundle, component_bundle], scoring_weights=weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            ensemble_kind="score_only", baseline_component_id="baseline")
        self.assertEqual(cohort["counts"]["matchedCases"], 4)
        self.assertEqual(cohort["counts"]["eligiblePlayedCases"], 3)
        self.assertEqual(cohort["counts"]["ineligibleCases"], 1)
        self.assertEqual(cohort["counts"]["explicitFallbackCases"].get("component"), 1)
        configured = {"baseline": 0.6, "component": 0.4}
        decisions = {case["gameId"]: me.case_decision(
            case, configured, fallback_policy="renormalize",
            baseline_component_id="baseline") for case in cohort["eligibleCases"]}
        self.assertEqual(decisions["g2"]["reason"], "missing_component_renormalized")
        self.assertEqual(decisions["g2"]["effectiveWeights"], {"baseline": 1.0})
        self.assertTrue(decisions["g2"]["renormalized"])
        self.assertEqual(decisions["g3"]["reason"], "component_explicit_fallback")
        self.assertEqual(decisions["g3"]["effectiveWeights"], configured)
        baseline_fb = me.case_decision(
            cohort["eligibleCases"][1], configured,
            fallback_policy="baseline_fallback", baseline_component_id="baseline")
        self.assertEqual(baseline_fb["reason"], "missing_component_baseline_fallback")
        self.assertEqual(baseline_fb["effectiveWeights"], {"baseline": 1.0})
        common = me.evaluate_block(
            cohort["cases"], configured, component_ids=["baseline", "component"],
            baseline_component_id="baseline", cohort_kind="common_matched",
            bootstrap_replicates=30, block_name="synthetic_common")
        eligible = me.evaluate_block(
            cohort["cases"], configured, component_ids=["baseline", "component"],
            baseline_component_id="baseline", cohort_kind="all_eligible",
            bootstrap_replicates=30, block_name="synthetic_eligible")
        baseline_fb_eval = me.evaluate_block(
            cohort["cases"], configured, component_ids=["baseline", "component"],
            baseline_component_id="baseline", cohort_kind="all_eligible",
            fallback_policy="baseline_fallback", bootstrap_replicates=30,
            block_name="synthetic_baseline_fallback")
        self.assertEqual(common["cohort"]["pairedScoredCases"], 1)
        self.assertEqual(eligible["cohort"]["pairedScoredCases"], 3)
        self.assertEqual(eligible["fallbackAccounting"]["renormalizedCases"], 1)
        self.assertEqual(eligible["fallbackAccounting"]["explicitComponentFallbackCases"], 1)
        self.assertEqual(baseline_fb_eval["fallbackAccounting"]["baselineFallbackCases"], 1)
        self.assertEqual(baseline_fb_eval["cohort"]["pairedScoredCases"], 3)
        self.assertEqual(eligible["bootstrap"]["weekBlockBootstrap"]["blocks"], 1)
        self.assertEqual(eligible["bootstrap"]["seed"], me.BOOTSTRAP_SEED)
        self.assertIn("strict", eligible["baseline"]["lockInOdds"]["rule"])
        self.assertIn("widthEnsemble", eligible["comparisons"]["coverage"]["50"])
        self.assertIn("widthBaseline", eligible["comparisons"]["coverage"]["80"])
        self.assertIn("worstSubgroup", eligible["subgroups"])
        self.assertIn("excludedCases", eligible["cohort"])
        # No component available under both model and baseline -> excluded.
        only_excluded = self._bundle(
            "baseline", [{
                "origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
                "gameId": "g5", "playerId": "p5", "actual": 5.0,
                "scoreDraws": [5.0],
                "prediction": {
                    "candidateId": "baseline", "candidateVersion": "synthetic-1",
                    "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                    "outputKind": "score_only", "status": "excluded",
                    "reason": "synthetic_excluded", "trainingCutoff": "2027-01-01"},
                "trainingCutoff": "2027-01-01"}], scoring_weights=weights)
        excluded_cohort = me.build_cohort(
            [only_excluded], scoring_weights=weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            ensemble_kind="score_only", baseline_component_id="baseline")
        self.assertEqual(excluded_cohort["counts"]["eligiblePlayedCases"], 1)
        excluded_eval = me.evaluate_block(
            excluded_cohort["cases"], {"baseline": 1.0},
            component_ids=["baseline"], baseline_component_id="baseline",
            cohort_kind="all_eligible", bootstrap_replicates=10)
        self.assertEqual(excluded_eval["cohort"]["excludedCases"], 1)
        self.assertEqual(excluded_eval["cohort"]["pairedScoredCases"], 0)
        self.assertFalse(excluded_eval["primaryGatePass"])
        sample = me.sample_ensemble_case(
            excluded_cohort["eligibleCases"][0],
            {"baseline": only_excluded["cases"][0]["prediction"]},
            {"baseline": 1.0}, ensemble_kind="score_only",
            scoring_weights=weights, draw_count=8, seed=1,
            baseline_component_id="baseline", training_cutoff="2027-01-01")
        self.assertFalse(sample["available"])
        self.assertIsNone(sample["scoreDraws"])
        self.assertEqual(sample["coverage"]["reason"], "no_component_available")

    def test_sampling_coherent_box_score_only_and_task1_validation(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        line_a = me.canonical_box_line(pts=10, fgm=4, fga=8, fg3m=0, fg3a=0,
                                       ftm=2, fta=2, ast=0)
        line_b = me.canonical_box_line(pts=0, fgm=0, fga=0, fg3m=0, fg3a=0,
                                       ftm=0, fta=0, ast=10)
        rows_a = [{"origin": "2027-01-08T12:00:00+00:00",
                   "targetDate": "2027-01-10", "gameId": "9001",
                   "playerId": "8001", "actual": 5.0,
                   "boxLines": [line_a, line_a], "trainingCutoff": "2027-01-01"}]
        rows_b = [{"origin": "2027-01-08T12:00:00+00:00",
                   "targetDate": "2027-01-10", "gameId": "9001",
                   "playerId": "8001", "actual": 5.0,
                   "boxLines": [line_b, line_b], "trainingCutoff": "2027-01-01"}]
        bundle_a = self._bundle("forest", rows_a, scoring_weights=weights,
                                output_kind="rescoreable_box")
        bundle_b = self._bundle("boosted", rows_b, scoring_weights=weights,
                                output_kind="rescoreable_box")
        predictions = {"forest": bundle_a["cases"][0]["prediction"],
                       "boosted": bundle_b["cases"][0]["prediction"]}
        case = _case_identity_fields()
        case["coverage"] = {}
        output = me.sample_ensemble_case(
            case, predictions, {"forest": 0.25, "boosted": 0.75},
            ensemble_kind="rescoreable_box", scoring_weights=weights,
            draw_count=400, seed=4242, training_cutoff="2027-01-01")
        self.assertEqual(output["forecastBasis"], "ensemble_rescoreable_box")
        self.assertEqual(output["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        fields = output["boxScoreDraws"]
        forest_score = model.score(line_a, weights)
        boosted_score = model.score(line_b, weights)
        chosen = []
        for i in range(400):
            if (int(fields["pts"][i]) == 10 and int(fields["ast"][i]) == 0
                    and abs(float(output["scoreDraws"][i]) - forest_score) < 1e-9):
                chosen.append("forest")
            elif (int(fields["pts"][i]) == 0 and int(fields["ast"][i]) == 10
                  and abs(float(output["scoreDraws"][i]) - boosted_score) < 1e-9):
                chosen.append("boosted")
            else:
                self.fail("sampled draw mixed box-score fields from different lines")
        observed_forest = chosen.count("forest") / 400.0
        self.assertAlmostEqual(observed_forest, 0.25, delta=0.08)
        # Shared task 1 output contract accepts the sampled rescoreable output.
        validated = mr.validate_candidate_output(
            output, case, draw_count=400, scoring_weights=weights,
            expected_seed=4242, allow_rescore=True)
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["hasBoxScoreDraws"])
        self.assertAlmostEqual(validated["scoreDraws"].mean(),
                               output["scoreDraws"].mean(), places=12)
        # Alternate scoring rescores whole box lines and does not expose source
        # scores as if they were direct score-only draws.
        alt_output = me.sample_ensemble_case(
            case, predictions, {"forest": 0.25, "boosted": 0.75},
            ensemble_kind="rescoreable_box", scoring_weights=mr.ALTERNATE_WEIGHTS,
            draw_count=40, seed=4242, training_cutoff="2027-01-01")
        self.assertEqual(alt_output["scoringVersion"], mr.ALTERNATE_SCORING_VERSION)
        expected_alt = np.where(
            np.asarray(alt_output["boxScoreDraws"]["pts"]) == 10,
            model.score(line_a, mr.ALTERNATE_WEIGHTS),
            model.score(line_b, mr.ALTERNATE_WEIGHTS))
        np.testing.assert_allclose(alt_output["scoreDraws"], expected_alt, atol=1e-9)
        # Score-only ensemble accepts score and box-score components but never
        # exposes box draws; direct score-only rejects box payloads and rescore.
        score_bundle = self._bundle(
            "direct", [{"origin": "2027-01-08T12:00:00+00:00",
                        "targetDate": "2027-01-10", "gameId": "9001",
                        "playerId": "8001", "actual": 5.0,
                        "scoreDraws": [forest_score, boosted_score],
                        "trainingCutoff": "2027-01-01"}],
            scoring_weights=weights, output_kind="score_only")
        score_prediction = score_bundle["cases"][0]["prediction"]
        score_output = me.sample_ensemble_case(
            case, {"direct": score_prediction, "forest": predictions["forest"]},
            {"direct": 0.5, "forest": 0.5}, ensemble_kind="score_only",
            scoring_weights=weights, draw_count=60, seed=77,
            training_cutoff="2027-01-01")
        self.assertNotIn("boxScoreDraws", score_output)
        self.assertNotIn("minutesDraws", score_output)
        self.assertEqual(score_output["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertIn("componentRescoring", score_output["coverage"])
        direct_validated = mr.validate_candidate_output(
            score_output, case, draw_count=60, scoring_weights=weights,
            expected_seed=77, allow_rescore=False)
        self.assertFalse(direct_validated["hasBoxScoreDraws"])
        with self.assertRaisesRegex(ValueError, "rescoreable box ensemble"):
            me.sample_ensemble_case(
                case, {"direct": score_prediction}, {"direct": 1.0},
                ensemble_kind="rescoreable_box", scoring_weights=weights,
                draw_count=4, seed=1, training_cutoff="2027-01-01")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            me.sample_ensemble_case(
                case, {"direct": score_prediction}, {"direct": 1.0},
                ensemble_kind="score_only", scoring_weights=mr.ALTERNATE_WEIGHTS,
                draw_count=4, seed=1, training_cutoff="2027-01-01")
        # Missing component fallback with baseline vs renormalization.
        renorm = me.sample_ensemble_case(
            case, {"direct": score_prediction}, {"direct": 0.6, "forest": 0.4},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=20, seed=2, fallback_policy="renormalize",
            training_cutoff="2027-01-01")
        self.assertEqual(renorm["coverage"]["reason"], "missing_component_renormalized")
        self.assertEqual(renorm["modelWeights"], {"direct": 1.0})
        self.assertTrue(renorm["coverage"]["renormalized"])
        self.assertEqual(renorm["coverage"]["componentStatuses"]["forest"], "missing")
        baseline_fb = me.sample_ensemble_case(
            case, {"direct": score_prediction}, {"direct": 0.6, "forest": 0.4},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=20, seed=2, fallback_policy="baseline_fallback",
            baseline_component_id="direct", training_cutoff="2027-01-01")
        # direct is the configured baseline id here, so fallback selects it.
        self.assertEqual(baseline_fb["modelWeights"], {"direct": 1.0})
        self.assertEqual(baseline_fb["coverage"]["reason"],
                         "missing_component_baseline_fallback")
        no_component = me.sample_ensemble_case(
            case, {}, {"direct": 0.6, "forest": 0.4},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=3, training_cutoff="2027-01-01")
        self.assertFalse(no_component["available"])
        self.assertIsNone(no_component["scoreDraws"])

    def test_a01c_ensemble_cutoff_component_evidence_and_metadata_guards(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        origin_pass = "2026-10-29T12:00:00+00:00"
        origin_fail = "2026-10-24T12:00:00+00:00"
        row = {
            "origin": origin_pass, "targetDate": "2026-10-31",
            "gameId": "gA01c", "playerId": "pA01c", "actual": 5.0,
            "scoreDraws": [0.0, 10.0], "trainingCutoff": "2026-10-28",
        }
        bundle = self._bundle("forest", [row], scoring_weights=weights)
        prediction = bundle["cases"][0]["prediction"]
        case = {
            **{k: bundle["cases"][0]["prediction"].get(k)
               for k in ("league", "scoringVersion", "featureVersion")},
            "origin": origin_pass, "targetDate": "2026-10-31",
            "gameId": "gA01c", "playerId": "pA01c",
            "caseId": bundle["cases"][0]["prediction"].get("scenarioIds", ["x"])[0].split("::")[0],
            "outcomeId": mf.outcome_id("2026-10-31", "gA01c", "pA01c"),
            "coverage": {},
        }
        # Use the canonical bundle case identity fields when available.
        bundle_case = bundle["cases"][0]
        case = {
            "caseId": bundle_case.get("caseId") or case["caseId"],
            "outcomeId": bundle_case.get("outcomeId") or case["outcomeId"],
            "origin": origin_pass, "targetDate": "2026-10-31",
            "gameId": "gA01c", "playerId": "pA01c",
            "featureVersion": mf.FEATURE_VERSION,
            "league": mr.PRIMARY_LEAGUE["leagueId"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "seed": 99, "coverage": {}, "scoringWeights": weights,
        }
        usable = me.sample_ensemble_case(
            case, {"forest": prediction}, {"forest": 1.0},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=7, training_cutoff="2026-10-28")
        self.assertTrue(usable["available"])
        self.assertEqual(usable["coverage"]["status"], "usable")
        self.assertTrue(mr.validate_candidate_output(
            usable, case, draw_count=8, scoring_weights=weights,
            expected_seed=7, allow_rescore=True)["valid"])
        # Pre-fit origin (Oct 24) rejects the Oct 28 fit; the component is
        # structured-excluded and the ensemble emits no draws.
        early_case = dict(case, origin=origin_fail,
                          caseId=me.replay.case_id(
                              origin_fail, case["targetDate"],
                              case["playerId"], case["gameId"]))
        early = me.sample_ensemble_case(
            early_case, {"forest": prediction}, {"forest": 1.0},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=7, training_cutoff="2026-10-20")
        self.assertFalse(early["available"])
        self.assertIsNone(early["scoreDraws"])
        self.assertEqual(early["coverage"]["status"], "excluded")
        self.assertEqual(
            early["coverage"]["componentEvidenceErrors"]["forest"]["reason"],
            "fit_cutoff_not_before_origin")
        self.assertTrue(mr.validate_candidate_output(
            early, early_case, draw_count=8, scoring_weights=weights,
            expected_seed=7, allow_rescore=True)["excluded"])
        # Input availability equal to origin is rejected; strictly earlier is
        # accepted; calibration cutoff equal/after origin is rejected.
        late_input_pred = dict(prediction, inputAvailabilities=[{
            "source": "pregame", "revisionId": "r1",
            "availableAt": origin_pass,
            "evidenceQuality": "recorded_observation"}])
        late_input = me.sample_ensemble_case(
            case, {"forest": late_input_pred}, {"forest": 1.0},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=7, training_cutoff="2026-10-28")
        self.assertFalse(late_input["available"])
        self.assertEqual(
            late_input["coverage"]["componentEvidenceErrors"]["forest"]["reason"],
            "input_availability_not_before_origin")
        early_input_pred = dict(prediction, inputAvailabilities=[{
            "source": "pregame", "revisionId": "r1",
            "availableAt": "2026-10-29T11:59:59+00:00",
            "evidenceQuality": "recorded_observation"}])
        self.assertTrue(me.sample_ensemble_case(
            case, {"forest": early_input_pred}, {"forest": 1.0},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=7, training_cutoff="2026-10-28")["available"])
        late_cal = dict(prediction,
                        calibrationInformationCutoff=origin_pass)
        late_cal_out = me.sample_ensemble_case(
            case, {"forest": late_cal}, {"forest": 1.0},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=7, training_cutoff="2026-10-28")
        self.assertFalse(late_cal_out["available"])
        self.assertEqual(
            late_cal_out["coverage"]["componentEvidenceErrors"]["forest"]["reason"],
            "calibration_cutoff_not_before_origin")
        # Placeholder component cutoff, ensemble cutoff and after-origin
        # ensemble weights cutoff all fail closed with structured exclusions.
        placeholder_pred = dict(prediction, trainingCutoff="unspecified")
        placeholder_out = me.sample_ensemble_case(
            case, {"forest": placeholder_pred}, {"forest": 1.0},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=7, training_cutoff="2026-10-28")
        self.assertFalse(placeholder_out["available"])
        self.assertEqual(
            placeholder_out["coverage"]["componentEvidenceErrors"]["forest"]["reason"],
            "placeholder_cutoff")
        bad_weights = me.sample_ensemble_case(
            case, {"forest": prediction}, {"forest": 1.0},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=7, training_cutoff="unspecified")
        self.assertFalse(bad_weights["available"])
        self.assertIsNone(bad_weights["scoreDraws"])
        self.assertEqual(bad_weights["coverage"]["reasonCode"],
                         "placeholder_cutoff")
        late_weights = me.sample_ensemble_case(
            case, {"forest": prediction}, {"forest": 1.0},
            ensemble_kind="score_only", scoring_weights=weights,
            draw_count=8, seed=7, training_cutoff=origin_pass)
        self.assertFalse(late_weights["available"])
        self.assertEqual(late_weights["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertIsNone(late_weights["boxScoreDraws"])

    def test_a01c_metadata_placeholder_and_origin_validation(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        with tempfile.TemporaryDirectory(prefix="p2-t8-a01c-meta-") as tmp:
            path = Path(tmp) / "meta"
            payload = {
                "weights": {"weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
                            "evidenceKind": "synthetic_fixture",
                            "weights": {"baseline": 0.5, "forest": 0.5}},
                "calibration": {"calibrationMetadataVersion":
                                me.CALIBRATION_METADATA_VERSION,
                                "rawPredictiveDrawsRetained": False},
                "activationStatus": "experimental_not_activated",
                "activationAllowed": False,
            }
            with self.assertRaises(ValueError):
                me.save_ensemble_metadata(
                    Path(tmp) / "placeholder", payload,
                    scoring_version=mr.PRIMARY_SCORING_VERSION,
                    scoring_weights=weights,
                    component_ids=["baseline", "forest"],
                    training_cutoff="unspecified")
            manifest = me.save_ensemble_metadata(
                path, payload, scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=weights, component_ids=["baseline", "forest"],
                training_cutoff="2026-10-28", evidence_kind="synthetic_fixture",
                created_utc="2026-12-20T00:00:00Z")
            self.assertEqual(manifest["fitManifest"]["fitInformationCutoff"],
                             "2026-10-28")
            loaded = me.load_ensemble_metadata(path)
            self.assertEqual(loaded["manifest"]["manifestSha256"],
                             manifest["manifestSha256"])
            with self.assertRaises(ValueError):
                me.load_ensemble_metadata(
                    path, origin="2026-10-24T12:00:00+00:00",
                    target_date="2026-10-31")
            accepted = me.load_ensemble_metadata(
                path, origin="2026-10-29T00:00:01+00:00",
                target_date="2026-10-31")
            self.assertEqual(
                accepted["manifest"]["fitManifest"]["fitInformationCutoff"],
                "2026-10-28")
            # Placeholder artifacts are rejected for prediction/loading.
            placeholder_dir = Path(tmp) / "placeholder_artifact"
            mr.save_artifact(
                placeholder_dir, dict(payload),
                candidate_id="part2-task8_distribution_ensemble",
                candidate_version=me.ENSEMBLE_VERSION,
                training_cutoff="unspecified",
                feature_version=mf.FEATURE_VERSION,
                source_versions={"ensemble": me.ENSEMBLE_VERSION},
                scoring_version=mr.PRIMARY_SCORING_VERSION)
            with self.assertRaisesRegex(ValueError, "placeholder"):
                me.load_ensemble_metadata(placeholder_dir)
            # Legacy v1 artifact contract is explicitly rejected.
            legacy_dir = Path(tmp) / "legacy_artifact"
            shutil.copytree(path, legacy_dir)
            manifest_path = legacy_dir / "artifact_manifest.json"
            legacy_manifest = json.loads(manifest_path.read_text())
            legacy_manifest["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            manifest_path.write_text(json.dumps(legacy_manifest))
            with self.assertRaisesRegex(ValueError, "legacy artifact"):
                me.load_ensemble_metadata(legacy_dir)

    def test_official_zero_override_and_two_game_weekly_paths(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        zero_bundle = self._bundle(
            "component", [{
                "origin": "2027-01-08T12:00:00+00:00",
                "targetDate": "2027-01-10", "gameId": "g_zero",
                "playerId": "p_zero", "actual": None,
                "statusOverride": True, "scoreDraws": [1.0, 2.0],
                "trainingCutoff": "2027-01-01"}], scoring_weights=weights)
        cohort = me.build_cohort(
            [zero_bundle], scoring_weights=weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            ensemble_kind="score_only", baseline_component_id="component")
        zero_case = cohort["eligibleCases"][0]
        self.assertTrue(zero_case["officialZeroOverride"])
        self.assertEqual(zero_case["actual"], 0.0)
        zero_sample = me.sample_ensemble_case(
            zero_case, {"component": zero_bundle["cases"][0]["prediction"]},
            {"component": 1.0}, ensemble_kind="score_only",
            scoring_weights=weights, draw_count=8, seed=10,
            baseline_component_id="component", training_cutoff="2027-01-01")
        self.assertEqual(zero_sample["forecastBasis"], "official_status_zero")
        np.testing.assert_array_equal(zero_sample["scoreDraws"], np.zeros(8))
        zero_metrics = me.mixture_case_metrics(
            zero_case, {"component": 1.0}, thresholds=(5.0, 10.0))["metrics"]
        self.assertEqual(zero_metrics["crps"], 0.0)
        self.assertEqual(zero_metrics["coverage50"], 1.0)
        self.assertEqual(zero_metrics["coverage80"], 1.0)
        self.assertEqual(zero_metrics["width50"], 0.0)
        second_origin = "2027-01-11T12:00:00+00:00"
        second_bundle = self._bundle(
            "component", [{
                "origin": second_origin, "targetDate": "2027-01-13",
                "gameId": "g_played", "playerId": "p_zero", "actual": 5.0,
                "scoreDraws": [4.0, 6.0], "trainingCutoff": "2027-01-01"}],
            scoring_weights=weights)
        game_cases = {
            "g_zero": {
                "case": {"caseId": zero_case["caseId"], "origin": zero_case["origin"],
                         "targetDate": zero_case["targetDate"],
                         "gameId": "g_zero", "playerId": "p_zero",
                         "featureVersion": mf.FEATURE_VERSION,
                         "league": mr.PRIMARY_LEAGUE["leagueId"],
                         "coverage": {"statusOverride": True}, "seed": 20},
                "predictions": {"component": zero_bundle["cases"][0]["prediction"]},
            },
            "g_played": {
                "case": {"caseId": _identity(second_origin, "2027-01-13",
                                             "g_played", "p_zero")["caseId"],
                         "origin": second_origin, "targetDate": "2027-01-13",
                         "gameId": "g_played", "playerId": "p_zero",
                         "featureVersion": mf.FEATURE_VERSION,
                         "league": mr.PRIMARY_LEAGUE["leagueId"], "seed": 21},
                "predictions": {"component": second_bundle["cases"][0]["prediction"]},
            },
        }
        default_path = me.sample_weekly_path(
            game_cases, {"component": 1.0}, ensemble_kind="score_only",
            scoring_weights=weights, draw_count=16, seed=31,
            training_cutoff="2027-01-01")
        self.assertFalse(default_path["componentPersistence"])
        self.assertEqual(default_path["weeklyGate"]["defaultPolicy"],
                         "independent_played_game_component_draws")
        self.assertFalse(default_path["weeklyGate"]["reopenRequired"])
        self.assertEqual(default_path["gameIds"], ["g_played", "g_zero"])
        played_draws = default_path["perGame"]["g_played"]["scoreDraws"]
        np.testing.assert_array_equal(default_path["pathScoreDraws"], played_draws)
        np.testing.assert_array_equal(
            default_path["perGame"]["g_zero"]["scoreDraws"], np.zeros(16))
        self.assertEqual(default_path["perGame"]["g_zero"]["forecastBasis"],
                         "official_status_zero")
        persisted = me.sample_weekly_path(
            game_cases, {"component": 1.0}, ensemble_kind="score_only",
            scoring_weights=weights, draw_count=16, seed=31,
            component_persistence=True, training_cutoff="2027-01-01")
        self.assertTrue(persisted["componentPersistence"])
        self.assertTrue(persisted["weeklyGate"]["reopenRequired"])
        # Two available games under persistence choose the same component list
        # for every game and path (only one component here, and default still
        # keeps played games independent across games).
        self.assertEqual(persisted["perGame"]["g_played"]["chosenComponents"],
                         ["component"] * 16)
        # Same-game-set comparisons only; different game sets are refused.
        self.assertEqual(me.compare_weekly_game_sets(
            ["g_played", "g_zero"], ["g_zero", "g_played"]),
            ["g_played", "g_zero"])
        with self.assertRaisesRegex(ValueError, "different game sets"):
            me.compare_weekly_game_sets(["g_played", "g_zero"], ["g_played"])

    def test_weekly_rescoreable_persistence_and_independent_accounting(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        line_low = me.canonical_box_line(pts=8, ast=1, fgm=3, fga=8, fg3m=0,
                                         fg3a=0, ftm=2, fta=2, tov=0)
        line_high = me.canonical_box_line(pts=18, ast=3, fgm=7, fga=14, fg3m=1,
                                          fg3a=3, ftm=3, fta=4, tov=1)
        specs = [
            (date(2027, 1, 10).isoformat(), "w_game_1"),
            (date(2027, 1, 12).isoformat(), "w_game_2"),
        ]
        bundle_rows = {"forest": [], "boosted": []}
        for target_day, game_id in specs:
            origin = (date.fromisoformat(target_day) - timedelta(days=1)).isoformat() \
                + "T12:00:00+00:00"
            for cid, lines in (("forest", [line_low, line_low, line_high]),
                               ("boosted", [line_high, line_high, line_low])):
                bundle_rows[cid].append({
                    "origin": origin, "targetDate": target_day,
                    "gameId": game_id, "playerId": "w_player",
                    "actual": 12.0, "boxLines": lines,
                    "trainingCutoff": "2027-01-01",
                    "coverage": {},
                })
        bundles = {
            cid: self._bundle(cid, rows, scoring_weights=weights,
                              output_kind="rescoreable_box")
            for cid, rows in bundle_rows.items()
        }
        game_cases = {}
        for target_day, game_id in specs:
            predictions = {}
            anchors = []
            for cid, bundle in bundles.items():
                record = next(r for r in bundle["cases"] if r["gameId"] == game_id)
                predictions[cid] = record["prediction"]
                anchors.append(record)
            anchor = anchors[0]
            game_cases[game_id] = {
                "case": {
                    "caseId": anchor["caseId"], "origin": anchor["origin"],
                    "targetDate": anchor["targetDate"], "gameId": game_id,
                    "playerId": "w_player", "featureVersion": mf.FEATURE_VERSION,
                    "league": mr.PRIMARY_LEAGUE["leagueId"], "seed": 41,
                    "coverage": {},
                },
                "predictions": predictions,
            }
        configured = {"forest": 0.5, "boosted": 0.5}
        default_path = me.sample_weekly_path(
            game_cases, configured, ensemble_kind="rescoreable_box",
            scoring_weights=weights, draw_count=120, seed=51,
            training_cutoff="2027-01-01")
        self.assertFalse(default_path["componentPersistence"])
        self.assertEqual(default_path["componentChoiceMethod"],
                         "independent_played_game")
        expected_low = model.score(line_low, weights)
        expected_high = model.score(line_high, weights)
        for game_id in ("w_game_1", "w_game_2"):
            per_game = default_path["perGame"][game_id]
            fields = per_game["boxScoreDraws"]
            rescored = me.score_box_fields(fields, weights)
            np.testing.assert_allclose(per_game["scoreDraws"], rescored, atol=1e-9)
            self.assertTrue(all(value in (expected_low, expected_high)
                                for value in per_game["scoreDraws"]))
            self.assertEqual(fields["pts"][0] in (8, 18), True)
            counts = default_path["perGameSummary"][game_id]["componentCounts"]
            self.assertEqual(counts, {
                cid: count for cid, count in
                per_game["coverage"]["sampledComponentCounts"].items() if count > 0})
        self.assertEqual(
            sum(default_path["perGameSummary"][g]["componentCounts"].get("forest", 0)
                for g in default_path["gameIds"]),
            default_path["componentUsage"].get("forest", 0))
        np.testing.assert_allclose(
            default_path["pathScoreDraws"],
            default_path["perGame"]["w_game_1"]["scoreDraws"]
            + default_path["perGame"]["w_game_2"]["scoreDraws"], atol=1e-9)
        persisted = me.sample_weekly_path(
            game_cases, configured, ensemble_kind="rescoreable_box",
            scoring_weights=weights, draw_count=120, seed=51,
            component_persistence=True, training_cutoff="2027-01-01")
        self.assertTrue(persisted["componentPersistence"])
        self.assertEqual(persisted["componentChoiceMethod"],
                         "persisted_once_per_path")
        self.assertTrue(persisted["weeklyGate"]["reopenRequired"])
        chosen_1 = persisted["perGame"]["w_game_1"]["chosenComponents"]
        chosen_2 = persisted["perGame"]["w_game_2"]["chosenComponents"]
        self.assertEqual(chosen_1, chosen_2)
        self.assertEqual(len(chosen_1), 120)
        self.assertEqual(set(chosen_1), {"forest", "boosted"})
        self.assertEqual(persisted["componentUsage"]["forest"],
                         2 * chosen_1.count("forest"))
        self.assertEqual(persisted["componentUsage"]["boosted"],
                         2 * chosen_1.count("boosted"))
        for game_id in ("w_game_1", "w_game_2"):
            per_game = persisted["perGame"][game_id]
            np.testing.assert_allclose(
                per_game["scoreDraws"],
                me.score_box_fields(per_game["boxScoreDraws"], weights), atol=1e-9)
            self.assertEqual(per_game["coverage"]["componentChoiceMethod"],
                             "forced_component_choices")
            counts = persisted["perGameSummary"][game_id]["componentCounts"]
            self.assertEqual(sum(counts.values()), 120)


class EnsembleFitAndGateTests(unittest.TestCase):
    def _package(self, dev_count=24, conf_count=12, folds_count=3, seed=17,
                 include_holdout=False):
        rng = np.random.default_rng(seed)
        weights = dict(mr.PRIMARY_WEIGHTS)
        rows = {cid: [] for cid in ("baseline", "c2", "c3")}

        def add(target_day, split, fold=None, strata=None):
            mu = float(rng.uniform(8.0, 30.0))
            actual = float(np.round(mu + rng.normal(0, 4.0), 1))
            origin = (date.fromisoformat(target_day) - timedelta(days=1)).isoformat() \
                + "T12:00:00+00:00"
            index = len(rows["baseline"])
            base = {"origin": origin, "targetDate": target_day,
                    "gameId": f"synthetic_game_{index}",
                    "playerId": f"synthetic_player_{index}",
                    "actual": actual, "evaluationSplit": split}
            if fold is not None:
                base["fold"] = fold
                fold_spec = next(item for item in mf.ROLLING_FOLDS
                                 if item["fold"] == fold)
                # Static fold artifacts must use an evidence cutoff strictly
                # before the earliest origin (one day before each target).
                earliest_origin = date.fromisoformat(
                    fold_spec["validationStart"]) - timedelta(days=1)
                base["trainingCutoff"] = (
                    earliest_origin - timedelta(days=1)).isoformat()
            elif split == "development":
                # Earliest development origin is 2026-09-30T12:00Z (one day
                # before 2026-10-01); a date-only 2026-09-29 cutoff ends
                # before that origin.
                base["trainingCutoff"] = "2026-09-29"
            elif split in ("confirmation", "untouched_holdout"):
                base["trainingCutoff"] = "2026-12-15"
            if strata:
                base.update(strata)
            for cid, center, sd in (
                    ("baseline", mu, 10.0), ("c2", mu + 1.0, 4.0),
                    ("c3", mu - 1.0, 4.0)):
                draws = np.round(rng.normal(center, sd, size=16), 2).tolist()
                rows[cid].append(dict(base, scoreDraws=draws))

        for spec in mf.ROLLING_FOLDS[:folds_count]:
            start = date.fromisoformat(spec["validationStart"])
            end = date.fromisoformat(spec["validationEnd"])
            span = (end - start).days
            for i in range(10):
                day = start + timedelta(days=int(i * span / 9))
                add(day.isoformat(), "fold_validation", fold=spec["fold"])
        for i in range(dev_count):
            day = date(2026, 10, 1) + timedelta(days=int(i * 60 / max(1, dev_count - 1)))
            add(day.isoformat(), "development",
                strata={"roleBucket": "starter" if i % 2 == 0 else "bench",
                        "historyBucket": "history_3_9",
                        "leadBucket": "lead_0_48h"})
        for i in range(conf_count):
            # Four distinct ISO weeks (Jan 4, 11, 18, 25 2027).
            day = date(2027, 1, 4) + timedelta(days=(i % 4) * 7 + (i // 4) % 2)
            add(day.isoformat(), "confirmation")
        if include_holdout:
            for i in range(12):
                day = date(2027, 2, 1) + timedelta(days=(i % 4) * 7 + (i // 4) % 2)
                add(day.isoformat(), "untouched_holdout")
        bundles = [me.make_synthetic_bundle(
            cid, row_list, scoring_weights=weights,
            component_version="synthetic-1") for cid, row_list in rows.items()]
        return {
            "components": bundles, "scoringWeights": weights,
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
            "ensembleKind": "score_only", "baselineComponentId": "baseline",
            "evidenceKind": "synthetic_fixture",
        }

    def test_fit_weights_lambda_selection_comparisons_and_synthetic_gate(self):
        package = self._package(dev_count=36, conf_count=16, folds_count=4)
        result = me.run_package_pipeline(package, bootstrap_replicates=50)
        fit = result["weights"]
        self.assertEqual(fit["evidenceKind"], "synthetic_fixture")
        self.assertEqual(fit["activationStatus"], "experimental_not_activated")
        self.assertEqual(set(fit["weights"]), {"baseline", "c2", "c3"})
        self.assertAlmostEqual(sum(fit["weights"].values()), 1.0, places=12)
        self.assertTrue(all(value >= 0 for value in fit["weights"].values()))
        self.assertEqual([item["multiplier"] for item in
                          fit["penalty"]["selection"]["candidates"]],
                         [0.0, 0.01, 0.05, 0.10])
        for candidate in fit["penalty"]["selection"]["candidates"]:
            for fold_row in candidate["folds"]:
                self.assertEqual(set(fold_row["weights"]),
                                 {"baseline", "c2", "c3"})
                self.assertAlmostEqual(sum(fold_row["weights"].values()),
                                       1.0, places=10)
        self.assertGreater(fit["penalty"]["lambdaScale"], 0)
        self.assertTrue(fit["finalFit"]["fitOutOfFoldOnly"])
        self.assertLessEqual(fit["finalFit"]["fitTargetDateMax"], "2026-04-30")
        self.assertLess(fit["finalFit"]["fitTargetDateMax"],
                        fit["penalty"]["lambdaScaleSource"]["developmentTargetDateMin"])
        self.assertEqual(fit["penalty"]["selection"]["selectedMultiplier"],
                         fit["finalFit"]["selectedLambdaMultiplier"])
        self.assertAlmostEqual(
            fit["finalFit"]["lambda"],
            fit["penalty"]["lambdaScale"]
            * fit["finalFit"]["selectedLambdaMultiplier"], places=12)
        self.assertIn("trainingComponentCrps", fit["finalFit"])
        self.assertIn("bestSingleComponentOnTraining", fit["finalFit"])
        self.assertIn("meanCrpsEqualWeights", fit["finalFit"])
        # Activation must never happen on synthetic evidence.
        activation = result["activation"]
        self.assertFalse(activation["activationAllowed"])
        self.assertEqual(activation["activationStatus"],
                         "experimental_blocked_non_real_evidence")
        self.assertTrue(activation["defaultModelUnchanged"])
        self.assertTrue(activation["realConfirmationPending"])
        dev_common = activation["blocks"]["development"]["common_matched"]
        self.assertIn("common_matched", activation["blocks"]["development"])
        self.assertIn("all_eligible", activation["blocks"]["confirmation"])
        self.assertIn("widthEnsemble", dev_common["comparisons"]["coverage"]["50"])
        self.assertIn("widthBaseline", dev_common["comparisons"]["coverage"]["50"])
        self.assertIn("widthEnsemble", dev_common["comparisons"]["coverage"]["80"])
        self.assertIn("widthBaseline", dev_common["comparisons"]["coverage"]["80"])
        self.assertIn("meanCalibrationError", dev_common["ensemble"]["lockInOdds"])
        self.assertIn("worstSubgroup", dev_common["subgroups"])
        self.assertEqual(dev_common["bootstrap"]["seed"], me.BOOTSTRAP_SEED)
        self.assertEqual(dev_common["bootstrap"]["weekBlockBootstrap"]["replicates"], 50)
        # Synthetic package still evaluates holdout block when supplied.
        holdout_package = self._package(dev_count=20, conf_count=12,
                                        folds_count=4, include_holdout=True)
        holdout_result = me.run_package_pipeline(
            holdout_package, bootstrap_replicates=20)
        self.assertIn("untouchedHoldout",
                      holdout_result["activation"]["blocks"])

    def test_gate_logic_and_synthetic_vs_real_evidence_label(self):
        # B05: real gates enforce frozen predeclaration parameters, split
        # manifest binding and verified prospective weekly evidence.  Synthetic
        # diagnostics can exercise gate orchestration only with explicit
        # diagnostic options and can never activate.
        package = self._package(dev_count=60, conf_count=16, folds_count=4)
        result = me.run_package_pipeline(package, bootstrap_replicates=80)
        weights = result["weights"]["weights"]
        bundles = package["components"]
        cohort = me.build_cohort(
            bundles, scoring_weights=mr.PRIMARY_WEIGHTS,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            ensemble_kind="score_only", baseline_component_id="baseline")
        dev_cases = [case for case in cohort["cases"]
                     if case["split"] == "development"]
        conf_cases = [case for case in cohort["cases"]
                      if case["split"] == "confirmation"]
        diagnostic_minima = {
            "development": (50, 8), "confirmation": (12, 4),
            "untouchedHoldout": (12, 4)}
        synthetic = me.evaluate_activation_candidate(
            dev_cases, conf_cases, weights,
            component_ids=["baseline", "c2", "c3"],
            baseline_component_id="baseline",
            evidence_kind="synthetic_fixture",
            bootstrap_replicates=80,
            diagnostic_options={"minima": diagnostic_minima})
        self.assertTrue(synthetic["developmentGatePass"])
        self.assertTrue(synthetic["confirmationGatePass"])
        self.assertFalse(synthetic["activationAllowed"])
        self.assertTrue(synthetic["diagnosticMode"])
        self.assertEqual(synthetic["activationStatus"],
                         "experimental_blocked_non_real_evidence")
        # Real evidence rejects weakened caller parameters.
        with self.assertRaisesRegex(ValueError, "frozen bootstrapReplicates"):
            me.evaluate_activation_candidate(
                dev_cases, conf_cases, weights,
                component_ids=["baseline", "c2", "c3"],
                baseline_component_id="baseline", evidence_kind="real",
                bootstrap_replicates=80)
        with self.assertRaisesRegex(ValueError, "corrected split/"):
            me.evaluate_activation_candidate(
                dev_cases, conf_cases, weights,
                component_ids=["baseline", "c2", "c3"],
                baseline_component_id="baseline", evidence_kind="real",
                bootstrap_replicates=2000)
        # Per-block frozen threshold grids are recorded for diagnostic gate
        # results and calibration metadata; real evidence rejects deviations.
        per_block_cases = (
            [case for case in cohort["cases"] if case["split"] == "development"]
            + [case for case in cohort["cases"] if case["split"] == "confirmation"]
        )
        holdout_package = self._package(dev_count=60, conf_count=16,
                                        folds_count=4, include_holdout=True)
        holdout_cohort = me.build_cohort(
            holdout_package["components"], scoring_weights=mr.PRIMARY_WEIGHTS,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            ensemble_kind="score_only", baseline_component_id="baseline")
        holdout_cases = [case for case in holdout_cohort["cases"]
                         if case["split"] == "untouched_holdout"]
        per_block = me.evaluate_activation_candidate(
            dev_cases, conf_cases, weights,
            component_ids=["baseline", "c2", "c3"],
            baseline_component_id="baseline",
            evidence_kind="synthetic_fixture",
            untouched_holdout_cases=holdout_cases,
            block_thresholds={
                "confirmation": (10.5, 16.4, 19.8, 22.25),
                "untouchedHoldout": (11.0, 17.0, 20.0, 23.0),
            },
            bootstrap_replicates=20,
            diagnostic_options={"minima": diagnostic_minima})
        self.assertEqual(per_block["thresholdsByBlock"]["confirmation"],
                         [10.5, 16.4, 19.8, 22.25])
        self.assertEqual(per_block["thresholdsByBlock"]["untouchedHoldout"],
                         [11.0, 17.0, 20.0, 23.0])
        calibration = me.calibration_metadata_payload(
            per_block,
            threshold_provenance_by_block={
                "confirmation": {"source": "frozen_before_confirmation",
                                 "sourceThrough": "2026-12-15"},
                "untouchedHoldout": {"source": "frozen_before_holdout",
                                     "sourceThrough": "2027-01-31"},
            },
            created_utc="2026-12-20T00:00:00Z", evidence_kind="synthetic_fixture")
        self.assertEqual(
            calibration["thresholds"]["byBlock"]["confirmation"],
            [10.5, 16.4, 19.8, 22.25])
        self.assertEqual(
            calibration["thresholds"]["provenanceByBlock"][
                "untouchedHoldout"]["source"],
            "frozen_before_holdout")
        self.assertFalse(per_block["activationAllowed"])
        with self.assertRaisesRegex(ValueError, "frozen strict threshold grid"):
            me.evaluate_activation_candidate(
                dev_cases, conf_cases, weights,
                component_ids=["baseline", "c2", "c3"],
                baseline_component_id="baseline", evidence_kind="real",
                bootstrap_replicates=2000,
                block_thresholds={"confirmation": (1.0, 2.0, 3.0, 4.0)})
        # Cases outside a predeclared block span are rejected.
        with self.assertRaisesRegex(ValueError, "outside predeclared confirmation"):
            me.evaluate_activation_candidate(
                dev_cases, holdout_cases, weights,
                component_ids=["baseline", "c2", "c3"],
                baseline_component_id="baseline",
                evidence_kind="synthetic_fixture",
                bootstrap_replicates=10,
                diagnostic_options={"minima": diagnostic_minima})
        # Real evidence requires the predeclared minimum draws per component.
        with self.assertRaisesRegex(ValueError, "at least 320 draws"):
            me.run_package_pipeline(
                dict(package, evidenceKind="real", minDrawCount=16),
                bootstrap_replicates=10)
        # Empty confirmation cohort fails the gate with explicit counts.
        failed = me.evaluate_activation_candidate(
            dev_cases, [], weights, component_ids=["baseline", "c2", "c3"],
            baseline_component_id="baseline",
            evidence_kind="synthetic_fixture",
            bootstrap_replicates=20,
            diagnostic_options={"minima": diagnostic_minima})
        self.assertFalse(failed["confirmationGatePass"])
        self.assertFalse(failed["activationAllowed"])

    def test_subgroup_ablation_requires_enough_independent_development_cases(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        rows = {cid: [] for cid in ("baseline", "c2")}
        index = 0
        for role, count in (("starter", 50), ("bench", 6)):
            for i in range(count):
                # Spread 50 starter outcomes over four ISO weeks.
                week_offset = i % 4
                day = (date(2026, 10, 5) + timedelta(days=week_offset * 7)).isoformat()
                actual = float(5.0 + (i % 9))
                origin = (date.fromisoformat(day) - timedelta(days=1)).isoformat() \
                    + "T12:00:00+00:00"
                base = {"origin": origin, "targetDate": day,
                        "gameId": f"sub_game_{index}",
                        "playerId": f"sub_player_{index}",
                        "actual": actual, "evaluationSplit": "development",
                        "trainingCutoff": "2026-09-29", "roleBucket": role}
                for cid, offset in (("baseline", 1.5), ("c2", -0.5)):
                    draws = [actual + offset - 1.0, actual + offset + 1.0,
                             actual + offset - 0.5, actual + offset + 0.5]
                    rows[cid].append(dict(base, scoreDraws=draws))
                index += 1
        bundles = [me.make_synthetic_bundle(cid, row_list, scoring_weights=weights)
                   for cid, row_list in rows.items()]
        cohort = me.build_cohort(
            bundles, scoring_weights=weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            ensemble_kind="score_only", baseline_component_id="baseline")
        dev_cases = [case for case in cohort["cases"]
                     if case["split"] == "development"]
        global_weights = {"baseline": 0.6, "c2": 0.4}
        ablation = me.fit_subgroup_weights_ablation(
            dev_cases, global_weights=global_weights,
            component_ids=["baseline", "c2"], baseline_component_id="baseline",
            lambda_value=0.0, shrinkage_to_global=0.25)
        starter = ablation["groups"]["roleBucket"]["starter"]
        bench = ablation["groups"]["roleBucket"]["bench"]
        self.assertEqual(starter["status"], "fitted_ablation_only")
        self.assertTrue(starter["claimEligible"])
        self.assertEqual(starter["distinctOutcomes"], 50)
        self.assertEqual(starter["weeks"], 4)
        self.assertEqual(bench["status"], "descriptive_only_insufficient_cohort")
        self.assertFalse(bench["claimEligible"])
        self.assertIsNone(bench["weights"])
        self.assertAlmostEqual(sum(starter["weights"].values()), 1.0, places=12)
        for cid in ("baseline", "c2"):
            expected = 0.75 * starter["rawFitWeights"][cid] \
                + 0.25 * global_weights[cid]
            self.assertAlmostEqual(starter["weights"][cid], expected, places=12)
        self.assertEqual(ablation["status"], "ablation_only_never_default")

    def test_predeclaration_gate_constants_and_cli_validation(self):
        gate = me.PREDECLARED_GATE
        self.assertEqual(gate["developmentMinDistinctOutcomes"], 500)
        self.assertEqual(gate["developmentMinWeeks"], 8)
        self.assertEqual(gate["confirmationMinDistinctOutcomes"], 200)
        self.assertEqual(gate["confirmationMinWeeks"], 4)
        self.assertEqual(gate["minCrpsImprovementRelative"], 0.01)
        self.assertEqual(gate["maxMeanStrictBrierDeterioration"], 0.001)
        self.assertEqual(gate["maxCoverageErrorWorseThanBaseline"], 0.02)
        self.assertEqual(gate["bootstrapReplicates"], 2000)
        self.assertEqual(gate["bootstrapSeed"], me.BOOTSTRAP_SEED)
        self.assertEqual(gate["subgroupMinDistinctOutcomes"], 50)
        self.assertEqual(gate["subgroupMinWeeks"], 4)
        self.assertEqual(gate["untouchedHoldoutMinDistinctOutcomes"], 200)
        self.assertEqual(gate["untouchedHoldoutMinWeeks"], 4)
        self.assertEqual(gate["realEvidenceMinDrawsPerComponent"], 320)
        payload = me.predeclaration_payload("2026-12-20T00:00:00Z", code_sha256="abc")
        self.assertEqual(payload["status"],
                         "FROZEN_BEFORE_ANY_REAL_SELECTION_OR_HOLDOUT_INSPECTION")
        self.assertIn("revisionPolicy", payload)
        self.assertIn("lateChangePolicy", payload)
        self.assertIn("confirmation", payload["blocks"])
        self.assertIn("untouchedHoldout", payload["blocks"])
        self.assertGreater(payload["blocks"]["confirmation"]["start"],
                           "2026-12-15")
        self.assertGreater(payload["blocks"]["untouchedHoldout"]["start"],
                           payload["blocks"]["confirmation"]["end"])
        fixture = me.build_audit_fixture()
        self.assertTrue(fixture["synthetic"])
        self.assertFalse(fixture["realEvidence"])
        self.assertEqual(fixture["handMixture"]["expectedCrps"], 1.125)
        audit = me.run_fixture_audit()
        self.assertTrue(audit["allPassed"])
        self.assertGreaterEqual(audit["checkCount"], 12)


class EnsembleMetadataAndCLITests(unittest.TestCase):
    def test_metadata_save_load_tamper_and_compactness(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        with tempfile.TemporaryDirectory(prefix="p2-t8-test-meta-") as tmp:
            path = Path(tmp) / "metadata"
            payload = {
                "weights": {"weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
                            "evidenceKind": "synthetic_fixture",
                            "weights": {"baseline": 0.5, "forest": 0.5}},
                "calibration": {"calibrationMetadataVersion":
                                me.CALIBRATION_METADATA_VERSION,
                                "rawPredictiveDrawsRetained": False},
                "activationStatus": "experimental_not_activated",
                "activationAllowed": False,
            }
            manifest = me.save_ensemble_metadata(
                path, payload, scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=weights, component_ids=["baseline", "forest"],
                training_cutoff="2026-04-30", evidence_kind="synthetic_fixture",
                created_utc="2026-12-20T00:00:00Z")
            loaded = me.load_ensemble_metadata(path)
            self.assertEqual(loaded["manifest"]["manifestSha256"],
                             manifest["manifestSha256"])
            self.assertEqual(loaded["payload"]["weightMetadataVersion"],
                             me.WEIGHT_METADATA_VERSION)
            self.assertEqual(loaded["payload"]["calibrationMetadataVersion"],
                             me.CALIBRATION_METADATA_VERSION)
            self.assertFalse(loaded["payload"]["rawPredictiveDrawsRetained"])
            self.assertTrue(loaded["payload"]["defaultModelUnchanged"])
            raw = (path / "payload.json").read_bytes()
            self.assertNotIn(b"scoreDraws", raw)
            self.assertNotIn(b"boxScoreDraws", raw)
            # Tampering any metadata byte is detected by the hash manifest.
            payload_path = path / "payload.json"
            original = payload_path.read_bytes()
            payload_path.write_bytes(original.replace(b"0.5", b"0.6", 1))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                me.load_ensemble_metadata(path)
            payload_path.write_bytes(original)
            # Invalid versions are rejected even if hashes are recomputed.
            bad = copy.deepcopy(loaded["payload"])
            bad["weightMetadataVersion"] = "unknown-version"
            bad_path = Path(tmp) / "bad_metadata"
            me.save_ensemble_metadata(
                bad_path, bad, scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=weights, component_ids=["baseline", "forest"],
                training_cutoff="2026-04-30")
            # save_ensemble_metadata only sets default if missing; explicitly
            # overwrite payload after save to test loader version rejection.
            bad["weightMetadataVersion"] = "unknown-version"
            (bad_path / "payload.json").write_text(
                me.mr.canonical_json(me.to_json_safe(bad)), encoding="utf-8")
            import hashlib
            manifest_path = bad_path / "artifact_manifest.json"
            manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_doc["files"]["payload.json"] = hashlib.sha256(
                (bad_path / "payload.json").read_bytes()).hexdigest()
            manifest_doc["manifestSha256"] = me.mr.canonical_sha256(
                {key: value for key, value in manifest_doc.items()
                 if key != "manifestSha256"})
            manifest_path.write_text(json.dumps(manifest_doc, indent=2, sort_keys=True)
                                     + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported weight metadata"):
                me.load_ensemble_metadata(bad_path)

    def test_cli_additive_commands_and_existing_help_unchanged(self):
        with tempfile.TemporaryDirectory(prefix="p2-t8-test-cli-") as tmp:
            tmp_path = Path(tmp)
            # Existing ml help still lists existing commands and adds ensemble ones.
            help_run = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml", "--help"],
                cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True,
                timeout=60)
            self.assertEqual(help_run.returncode, 0, help_run.stderr)
            self.assertIn("replay-baseline", help_run.stdout)
            self.assertIn("ensemble-fixture-audit", help_run.stdout)
            self.assertIn("ensemble-fit", help_run.stdout)
            # Predeclare CLI.
            pre_path = tmp_path / "predeclare.json"
            pre_run = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "ensemble-predeclare", "--output", str(pre_path)],
                cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True,
                timeout=60)
            self.assertEqual(pre_run.returncode, 0, pre_run.stderr)
            pre_summary = json.loads(pre_run.stdout)
            self.assertEqual(pre_summary["action"], "ensemble-predeclare")
            self.assertTrue(pre_path.exists())
            self.assertTrue(Path(str(pre_path) + ".sha256").exists())
            pre_payload = json.loads(pre_path.read_text(encoding="utf-8"))
            self.assertIn("primaryGate", pre_payload)
            # Fixture audit CLI writes compact synthetic metadata/audit output.
            audit_path = tmp_path / "fixture_audit.json"
            audit_run = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "ensemble-fixture-audit", "--output", str(audit_path)],
                cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True,
                timeout=120)
            self.assertEqual(audit_run.returncode, 0, audit_run.stderr)
            audit_summary = json.loads(audit_run.stdout)
            self.assertTrue(audit_summary["allPassed"])
            self.assertFalse(audit_summary["realEvidence"])
            self.assertTrue(audit_path.exists())
            audit_file = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertTrue(audit_file["synthetic"])
            self.assertTrue(audit_file["audit"]["allPassed"])
            # Fit CLI on a compact synthetic package, then validate metadata CLI.
            rng = np.random.default_rng(31)
            weights = dict(mr.PRIMARY_WEIGHTS)
            rows = {cid: [] for cid in ("baseline", "component")}

            def add(day, split, fold=None):
                mu = float(rng.uniform(8, 30))
                actual = float(np.round(mu + rng.normal(0, 4), 1))
                origin = (date.fromisoformat(day) - timedelta(days=1)).isoformat() \
                    + "T12:00:00+00:00"
                idx = len(rows["baseline"])
                base = {"origin": origin, "targetDate": day,
                        "gameId": f"cli_game_{idx}", "playerId": f"cli_player_{idx}",
                        "actual": actual, "evaluationSplit": split}
                if fold is not None:
                    base["fold"] = fold
                    fold_spec = next(item for item in mf.ROLLING_FOLDS
                                     if item["fold"] == fold)
                    earliest_origin = date.fromisoformat(
                        fold_spec["validationStart"]) - timedelta(days=1)
                    base["trainingCutoff"] = (
                        earliest_origin - timedelta(days=1)).isoformat()
                elif split == "development":
                    base["trainingCutoff"] = "2026-09-29"
                elif split == "confirmation":
                    base["trainingCutoff"] = "2026-12-15"
                for cid, center, sd in (
                        ("baseline", mu, 9.0), ("component", mu, 4.0)):
                    rows[cid].append(dict(
                        base, scoreDraws=np.round(
                            rng.normal(center, sd, 8), 2).tolist()))

            for spec in mf.ROLLING_FOLDS[:4]:
                start = date.fromisoformat(spec["validationStart"])
                for i in range(3):
                    add((start + timedelta(days=i * 2)).isoformat(),
                        "fold_validation", fold=spec["fold"])
            for i in range(12):
                add((date(2026, 10, 1) + timedelta(days=i * 5)).isoformat(),
                    "development")
            for i in range(4):
                add((date(2027, 1, 4) + timedelta(days=i * 7)).isoformat(),
                    "confirmation")
            package = {
                "components": [
                    me.make_synthetic_bundle(cid, row_list,
                                             scoring_weights=weights,
                                             component_version="cli-synthetic-1")
                    for cid, row_list in rows.items()],
                "scoringWeights": weights,
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                "ensembleKind": "score_only",
                "baselineComponentId": "baseline",
                "evidenceKind": "synthetic_fixture",
            }
            package_path = tmp_path / "package.json"
            package_path.write_text(json.dumps(package), encoding="utf-8")
            metadata_dir = tmp_path / "metadata"
            fit_run = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "ensemble-fit", "--input", str(package_path),
                 "--output", str(metadata_dir), "--bootstrap-replicates", "20"],
                cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True,
                timeout=120)
            self.assertEqual(fit_run.returncode, 0, fit_run.stderr)
            fit_summary = json.loads(fit_run.stdout)
            self.assertEqual(fit_summary["action"], "ensemble-fit")
            self.assertEqual(fit_summary["activation"]["activationStatus"],
                             "experimental_blocked_non_real_evidence")
            self.assertFalse(fit_summary["activation"]["activationAllowed"])
            self.assertTrue(metadata_dir.exists())
            validate_run = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "ensemble-validate-metadata", "--artifact", str(metadata_dir)],
                cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True,
                timeout=60)
            self.assertEqual(validate_run.returncode, 0, validate_run.stderr)
            validate_summary = json.loads(validate_run.stdout)
            self.assertEqual(validate_summary["activationStatus"],
                             "experimental_blocked_non_real_evidence")
            self.assertFalse(validate_summary["activationAllowed"])
            self.assertFalse(validate_summary["rawPredictiveDrawsRetained"])
            self.assertTrue(validate_summary["defaultModelUnchanged"])
            self.assertEqual(validate_summary["defaultModelUnchanged"], True)
            self.assertEqual(validate_summary["ensembleVersion"],
                             me.ENSEMBLE_VERSION)


if __name__ == "__main__":
    unittest.main()
