"""Offline tests for the experimental Part II task 2 direct score quantile model."""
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

from . import ml_direct as md
from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import replay_origin as replay

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PACKAGE = (Path(__file__).resolve().parent / "fixtures" / "part2_task1"
                   / "feature_fixture.json")
FIXTURE_DATASET = (Path(__file__).resolve().parent / "fixtures" / "part2_task1"
                   / "datasets" / "fixture_primary")
FEATURE_COUNT = len(mf.FEATURE_COLUMNS)


def box_line(**overrides):
    line = {
        "pts": 12, "fgm": 5, "fga": 10, "fg3m": 1, "fg3a": 3,
        "ftm": 1, "fta": 2, "oreb": 1, "dreb": 3, "ast": 2,
        "stl": 1, "blk": 0, "tov": 1, "pf": 1, "tf": 0, "ff": 0,
    }
    line.update(overrides)
    return line


def box_line_for_points(points, **overrides):
    """Return a two-point-only line whose box-score points identity holds."""
    points = int(points)
    ftm = points % 2
    fgm = (points - ftm) // 2
    line = box_line(pts=points, fgm=fgm, fga=max(fgm, 3), fg3m=0, fg3a=0,
                    ftm=ftm, fta=ftm if ftm else 2)
    line.update(overrides)
    return line


def make_features(seed=0):
    features = [0.0] * FEATURE_COUNT
    indices = list(md.FEATURE_INDICES)
    features[indices[0]] = float(seed % 7) + 0.5
    features[indices[1]] = float((seed * 3) % 11) * 0.25
    features[indices[2]] = None
    return features


def make_case(day, pid="p1", game=None, *, split="training",
              league="fixture-league-primary", weight=1.0, override=False,
              scoring_version=None, scoring_weights=None,
              feature_version=mf.FEATURE_VERSION, features=None,
              origin=None, seed=None, strata=None, target_day=None):
    game = game or f"g-{day}-{pid}"
    target_day = target_day or day
    origin = origin or (
        (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        + "T12:00:00+00:00")
    scoring_version = scoring_version or mr.PRIMARY_SCORING_VERSION
    case = {
        "recordType": "preGameCase",
        "caseContractVersion": mf.CONTRACT_VERSION,
        "caseId": replay.case_id(origin, target_day, pid, game),
        "caseKey": {"gameId": game, "playerId": pid, "origin": origin,
                    "targetDate": target_day, "scoringVersion": scoring_version},
        "outcomeId": mf.outcome_id(target_day, game, pid),
        "league": league, "season": "2027", "scoringVersion": scoring_version,
        "scoringWeights": dict(scoring_weights or mr.PRIMARY_WEIGHTS),
        "featureVersion": feature_version,
        "featureColumnsVersion": mf.FEATURE_VERSION,
        "featureColumnsSha256": md.EXPECTED_FEATURE_COLUMNS_SHA256,
        "featureVectorLength": FEATURE_COUNT,
        "features": list(features if features is not None else make_features(0)),
        "origin": origin, "informationCutoff": origin,
        "knownDateBound": origin,
        "targetDate": target_day,
        "gameId": game, "playerId": pid,
        "team": "1610612738", "opponent": "1610612747",
        "homeAway": 1.0,
        "coverage": {"status": ("fallback" if override else "usable"),
                     "usableForPlayedModeling": True,
                     "statusOverride": bool(override),
                     "reasons": []},
        "knownStatus": {"reported": bool(override),
                        "category": "out" if override else None,
                        "override": bool(override)},
        "strata": dict(strata or {
            "roleBucket": "starter", "historyBucket": "established_20_plus",
            "leadBucket": "lead_0_48h"}),
        "caseWeight": float(weight),
        "seed": seed if seed is not None else mf.case_seed(
            origin, target_day, game, pid, scoring_version, mf.FEATURE_VERSION),
        "sourceVersions": {"featureVersion": mf.FEATURE_VERSION},
        "split": split,
    }
    return case


def make_outcome(day, pid="p1", game=None, *, line=None, played=True,
                 status="played", minutes=24.0):
    game = game or f"g-{day}-{pid}"
    oid = mf.outcome_id(day, game, pid)
    if not played:
        return {
            "recordType": "outcome", "outcomeVersion": mf.OUTCOME_VERSION,
            "outcomeId": oid, "gameId": game, "playerId": pid,
            "targetDate": day, "league": "fixture-league-primary",
            "season": "2027", "status": status, "playedVerified": False,
            "positiveMinutes": False, "minutes": None, "boxScore": None,
        }
    return {
        "recordType": "outcome", "outcomeVersion": mf.OUTCOME_VERSION,
        "outcomeId": oid, "gameId": game, "playerId": pid,
        "targetDate": day, "league": "fixture-league-primary",
        "season": "2027", "status": "played", "playedVerified": True,
        "positiveMinutes": True, "minutes": float(minutes),
        "boxScore": dict(line or box_line()),
        "disciplineVerified": True,
    }


def tiny_config(**overrides):
    config = {
        "learning_rate": 0.05,
        "max_iter": 2,
        "max_leaf_nodes": 3,
        "min_samples_leaf": 1,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": md.FIT_RANDOM_SEED,
    }
    config.update(overrides)
    return config


def tiny_fit(cases, outcomes, *, cutoff, config=None, calibration=None,
             feature_matrix=None, source_versions=None):
    candidate = md.DirectQuantileCandidate(
        model_config=config or tiny_config(), calibration=calibration)
    train_outcomes = {case["outcomeId"]: outcomes[case["outcomeId"]]
                      for case in cases if case["outcomeId"] in outcomes}
    candidate.fit(
        cases, train_outcomes, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        training_cutoff=cutoff, feature_matrix=feature_matrix,
        source_versions=source_versions)
    return candidate


class QuantileMathAuditTest(unittest.TestCase):
    def test_quantize_rounding_matches_half_up_and_tie_at_22(self):
        from decimal import Decimal, ROUND_HALF_UP
        values = [1.005, -1.005, 0.004, -0.004, 22.0, 22.005, -0.005,
                  7.125, 7.1249, 150.555]
        quantized = md.quantize_scores(values)
        for raw, result in zip(values, quantized):
            expected = float(Decimal(str(raw)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP))
            self.assertAlmostEqual(result, expected, places=9)
        self.assertEqual(md.quantize_scores([22.0])[0], 22.0)
        # Strict > convention: a 22.00 outcome/draw loses to threshold 22.
        self.assertFalse(22.0 > 22.0)
        self.assertTrue(md.quantize_scores([22.004])[0] == 22.0)
        self.assertTrue(md.quantize_scores([22.005])[0] == 22.01)
        metrics = mr.case_score_metrics(np.full(8, 22.0), 22.0, [22.0])
        self.assertEqual(metrics["strictBeatProbabilities"][22.0], 0.0)
        self.assertEqual(metrics["strictBeatBrier"], 0.0)
        win = mr.case_score_metrics(np.full(8, 22.01), 22.0, [22.0])
        self.assertEqual(win["strictBeatProbabilities"][22.0], 1.0)
        self.assertEqual(win["strictBeatBrier"], 1.0)
        self.assertEqual(mr.case_score_metrics(
            np.full(8, 22.0), 22.01, [22.0])["strictBeatBrier"], 1.0)

    def test_draw_grid_interpolation_flat_tails_and_crossing_diagnostics(self):
        grid = md.QUANTILE_GRID
        # Crossing values: p01=10, p025=5, ...; monotone rearrangement must sort.
        raw = []
        for index in range(len(grid)):
            raw.append(float((index % 4) - 3.5) * 2.0)
        raw[0] = 10.0
        raw[1] = 5.0
        draws, diagnostics = md.quantile_draws(raw, 200)
        self.assertEqual(diagnostics["crossingCount"],
                         int(np.sum(np.diff(raw) < 0.0)))
        self.assertTrue(diagnostics["hadCrossing"])
        self.assertGreater(diagnostics["maxAdjacentViolation"], 0.0)
        self.assertEqual(diagnostics["rawQuantiles"], raw)
        self.assertEqual(diagnostics["monotoneQuantiles"],
                         [float(v) for v in np.sort(raw)])
        self.assertEqual(len(draws), 200)
        self.assertTrue(np.all(np.isfinite(draws)))
        # Midpoint grid u_i=(i+.5)/N gives exact .01/.99 flat-tail plateaus.
        sorted_values = np.sort(raw)
        self.assertEqual(draws[0], md.quantize_scores([sorted_values[0]])[0])
        self.assertEqual(draws[-1], md.quantize_scores([sorted_values[-1]])[0])
        self.assertTrue(np.all(np.diff(draws) >= 0.0))
        self.assertTrue(np.allclose(draws * 100.0, np.rint(draws * 100.0),
                                    atol=1e-7))
        # Explicit linear interpolation at a midpoint probability.
        probabilities = (np.arange(200, dtype=float) + 0.5) / 200.0
        expected = md.quantize_scores(md.inverse_cdf_from_quantiles(
            probabilities, grid, sorted_values))
        np.testing.assert_allclose(draws, expected, atol=1e-12)
        # Equal predictions and all-equal grid diagnostics.
        equal_raw = [7.25] * len(grid)
        equal_draws, equal_diag = md.quantile_draws(equal_raw, 64)
        self.assertEqual(equal_diag["crossingCount"], 0)
        self.assertEqual(equal_diag["maxAdjacentViolation"], 0.0)
        self.assertEqual(equal_diag["equalAdjacentPairs"], len(grid) - 1)
        np.testing.assert_array_equal(equal_draws, np.full(64, 7.25))

    def test_negative_fractional_scores_kept_and_threshold_probabilities_monotone(self):
        grid = md.QUANTILE_GRID
        raw = np.linspace(-5.125, 3.375, len(grid))
        draws, diagnostics = md.quantile_draws(raw, 100)
        self.assertLess(float(np.min(draws)), 0.0)
        self.assertTrue(np.any(np.abs(draws - np.rint(draws)) > 1e-6))
        self.assertEqual(diagnostics["crossingCount"], 0)
        thresholds = sorted(set(float(v) for v in draws))
        probabilities = [mr.threshold_probabilities(draws, [t])[t]
                         for t in thresholds]
        self.assertTrue(all(probabilities[i] >= probabilities[i + 1]
                            for i in range(len(probabilities) - 1)))
        strict_tie = [22.0] * 16
        self.assertEqual(mr.threshold_probabilities(strict_tie, [22.0])[22.0], 0.0)
        self.assertEqual(mr.threshold_probabilities(
            strict_tie, [22.0], strict=False)[22.0], 1.0)
        self.assertEqual(mr.threshold_probabilities(
            strict_tie, [21.99])[21.99], 1.0)

    def test_cdf_from_sorted_quantiles_is_monotone_with_midpoint_plateaus(self):
        grid = md.QUANTILE_GRID
        values = np.sort(np.linspace(-2.0, 20.0, len(grid)))
        points = np.linspace(-4.0, 25.0, 301)
        cdf_values = [md.cdf_from_sorted_quantiles(y, values, grid)
                      for y in points]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in cdf_values))
        self.assertTrue(all(cdf_values[i] <= cdf_values[i + 1]
                            for i in range(len(cdf_values) - 1)))
        self.assertEqual(cdf_values[0], 0.0)
        self.assertEqual(cdf_values[-1], 1.0)
        # Exact interior quantile value returns its grid probability unless
        # repeated; a repeated value returns the midpoint of its plateau.
        interior = len(grid) // 2
        self.assertAlmostEqual(
            md.cdf_from_sorted_quantiles(values[interior], values, grid),
            float(grid[interior]))
        constant = np.full(len(grid), 12.5)
        self.assertAlmostEqual(
            md.cdf_from_sorted_quantiles(12.5, constant, grid), 0.5)
        self.assertEqual(
            md.cdf_from_sorted_quantiles(10.0, constant, grid), 0.0)
        self.assertEqual(
            md.cdf_from_sorted_quantiles(13.0, constant, grid), 1.0)
        crossed = np.asarray([5.0, 1.0] + list(np.linspace(2.0, 9.0, len(grid) - 2)))
        with self.assertRaises(ValueError):
            md.cdf_from_sorted_quantiles(5.0, crossed, grid)

    def test_pit_calibration_inverse_map_and_no_evaluation_leakage(self):
        rng = np.random.default_rng(7)
        records = []
        # Earlier-block OOF records with varied PIT values.
        for index in range(60):
            day = (date(2026, 1, 1) + timedelta(days=index % 50)).isoformat()
            center = float(rng.normal(0.0, 10.0))
            raw = list(center + np.linspace(-8.0, 8.0, len(md.QUANTILE_GRID)))
            actual = center + float(rng.normal(0.0, 5.0))
            records.append({
                "fold": 1, "caseId": f"c{index}", "outcomeId": f"o{index}",
                "targetDate": day, "actual": actual, "weight": 1.0 / 3.0,
                "rawQuantiles": raw,
            })
        baseline_block = md.fit_earlier_block_calibration(
            records, through_date="2026-04-30",
            evaluation_start_date="2026-10-01")
        self.assertEqual(baseline_block["evaluationOutcomesUsed"], False)
        self.assertEqual(baseline_block["fitMetadata"]["excludedEvaluationDateRecords"], 0)
        knots = np.asarray(baseline_block["inversePitKnots"])
        self.assertEqual(len(knots), md.CALIBRATION_KNOT_COUNT)
        self.assertTrue(np.all(np.diff(knots) >= 0.0))
        self.assertTrue(np.all((knots >= 0.0) & (knots <= 1.0)))
        # Add drastically different evaluation-fold records; calibration must
        # remain numerically identical and count exclusions.
        contaminated = list(records) + [{
            "fold": 5, "caseId": "eval", "outcomeId": "eval-outcome",
            "targetDate": "2026-10-20", "actual": 9999.0, "weight": 1.0,
            "rawQuantiles": [0.0] * len(md.QUANTILE_GRID),
        }, {
            "fold": 1, "caseId": "late", "outcomeId": "late-outcome",
            "targetDate": "2026-10-02", "actual": -9999.0, "weight": 1.0,
            "rawQuantiles": [100.0] * len(md.QUANTILE_GRID),
        }]
        second_block = md.fit_earlier_block_calibration(
            contaminated, through_date="2026-04-30",
            evaluation_start_date="2026-10-01")
        self.assertEqual(baseline_block["inversePitKnots"],
                         second_block["inversePitKnots"])
        self.assertEqual(second_block["fitMetadata"]["sourceFolds"], [1, 2, 3, 4])
        self.assertEqual(second_block["fitMetadata"]["excludedEvaluationDateRecords"], 1)
        self.assertEqual(second_block["fitMetadata"]["excludedOtherFoldRecords"], 1)
        self.assertEqual(second_block["fitMetadata"]["evaluationOutcomesUsed"], False)
        # Consistent inverse map Q_cal(u)=Q_raw(H^{-1}(u)) at grid and draws.
        raw_quantiles = np.linspace(-5.0, 15.0, len(md.QUANTILE_GRID))
        calibrated_draws, diagnostics = md.quantile_draws(
            raw_quantiles, 128, calibration_block=second_block)
        self.assertEqual(diagnostics["calibrationMode"], md.CALIBRATION_MODE_PIT)
        u = (np.arange(128, dtype=float) + 0.5) / 128.0
        transformed = np.interp(u, md.CALIBRATION_PROB_GRID, knots)
        expected = md.quantize_scores(md.inverse_cdf_from_quantiles(
            transformed, md.QUANTILE_GRID, np.sort(raw_quantiles)))
        np.testing.assert_allclose(calibrated_draws, expected, atol=1e-12)
        calibrated_quantiles = md.calibrated_quantile_values(
            raw_quantiles, second_block)
        expected_grid = md.inverse_cdf_from_quantiles(
            np.interp(np.asarray(md.QUANTILE_GRID), md.CALIBRATION_PROB_GRID, knots),
            md.QUANTILE_GRID, np.sort(raw_quantiles))
        np.testing.assert_allclose(calibrated_quantiles, expected_grid, atol=1e-12)
        # Invalid calibration blocks are rejected.
        bad = copy.deepcopy(second_block)
        bad["evaluationOutcomesUsed"] = True
        with self.assertRaises(ValueError):
            md._validate_calibration_block(bad)
        bad_knots = copy.deepcopy(second_block)
        bad_knots["inversePitKnots"][10] = 2.0
        with self.assertRaises(ValueError):
            md._validate_calibration_block(bad_knots)
        bad_hash = copy.deepcopy(second_block)
        bad_hash["knotsSha256"] = "deadbeef"
        with self.assertRaises(ValueError):
            md._validate_calibration_block(bad_hash)
        fit_direct = md.fit_pit_calibration(
            records + [{
                "fold": 1, "targetDate": "2026-12-01", "actual": 1.0,
                "weight": 1.0, "rawQuantiles": [0.0] * len(md.QUANTILE_GRID)}],
            through_date="2026-04-30", allow_legacy_diagnostic=True)
        self.assertEqual(fit_direct["ignoredAfterThroughDate"], 1)
        self.assertEqual(fit_direct["evaluationOutcomesUsed"], False)
        self.assertTrue(fit_direct["diagnosticOnly"])
        self.assertFalse(fit_direct["authoritativeFitEligible"])
        # Strict caller input rejects legacy records without observed label
        # timestamp/revision/prediction binding proof.
        with self.assertRaises(ValueError):
            md.fit_pit_calibration(records, through_date="2026-04-30")


class DirectCandidateFitPredictTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="p2-t2-direct-test-")
        fixture_dir = Path(cls.tmp.name) / "fixture_primary"
        mf.write_fixture_dataset_dir(
            fixture_dir, mf.load_fixture_package(FIXTURE_PACKAGE))
        cls.dataset = mf.read_feature_dataset(fixture_dir)
        cls.cases = cls.dataset["cases"]
        cls.outcomes = cls.dataset["outcomes"]
        cls.features = cls.dataset["features"]
        cls.candidate = tiny_fit(
            cls.cases, cls.outcomes, cutoff="2027-01-15",
            feature_matrix=cls.features)
        cls.artifact_path = Path(cls.tmp.name) / "artifact"
        cls.manifest = cls.candidate.save(cls.artifact_path)
        cls.base_case = copy.deepcopy(cls.cases[0])
        cls.base_case["targetDate"] = "2027-01-17"
        cls.base_case["origin"] = "2027-01-16T12:00:00+00:00"
        cls.base_case["informationCutoff"] = cls.base_case["origin"]
        cls.base_case["knownDateBound"] = cls.base_case["origin"]
        cls.base_case["caseId"] = replay.case_id(
            cls.base_case["origin"], cls.base_case["targetDate"],
            cls.base_case["playerId"], cls.base_case["gameId"])
        cls.base_case["caseKey"] = {
            "gameId": cls.base_case["gameId"],
            "playerId": cls.base_case["playerId"],
            "origin": cls.base_case["origin"],
            "targetDate": cls.base_case["targetDate"],
            "scoringVersion": cls.base_case["scoringVersion"],
        }
        cls.base_case["outcomeId"] = mf.outcome_id(
            cls.base_case["targetDate"], cls.base_case["gameId"],
            cls.base_case["playerId"])
        cls.base_case["seed"] = mf.case_seed(
            cls.base_case["origin"], cls.base_case["targetDate"],
            cls.base_case["gameId"], cls.base_case["playerId"],
            cls.base_case["scoringVersion"], cls.base_case["featureVersion"])
        cls.seed = int(cls.base_case["seed"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def predict(self, candidate=None, case=None, *, draw_count=32, seed=None,
                scoring_weights=None):
        candidate = candidate or self.candidate
        case = case if case is not None else self.base_case
        seed = self.seed if seed is None else seed
        weights = scoring_weights if scoring_weights is not None else mr.PRIMARY_WEIGHTS
        return candidate.predict(case, draw_count=draw_count, seed=seed,
                                 scoring_weights=weights)

    def test_fit_eligibility_outcome_weights_and_exclusions(self):
        summary = self.candidate.training_summary
        self.assertEqual(summary["inputCaseCount"], 15)
        self.assertEqual(summary["eligibleCaseCount"], 11)
        self.assertEqual(summary["eligibleDistinctOutcomeCount"], 4)
        self.assertEqual(summary["excludedCounts"].get("outcome_not_played"), 3)
        self.assertEqual(summary["excludedCounts"].get("status_override"), 1)
        outcome_weights = summary["outcomeWeightSummary"]
        self.assertEqual(outcome_weights["outcomes"], 4)
        self.assertAlmostEqual(outcome_weights["min"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(outcome_weights["max"], 1.0, places=9)
        self.assertEqual(outcome_weights["nearOneCount"], 3)
        self.assertLess(outcome_weights["maxAbsMinusOne"], 1.0 / 3.0 + 1e-9)
        self.assertIn("targetSummary", summary)
        self.assertEqual(summary["trainingCutoff"], "2027-01-15")
        self.assertEqual(self.candidate.calibration["mode"], md.CALIBRATION_MODE_NONE)
        self.assertTrue(self.candidate.serialization_check["passed"])
        self.assertLess(self.candidate.serialization_check["maxAbsDifference"], 1e-6)
        self.assertEqual(self.candidate.scoring_version, mr.PRIMARY_SCORING_VERSION)

    def test_prediction_output_contract_deterministic_and_no_box_or_minutes(self):
        output = self.predict(draw_count=40)
        validation = mr.validate_candidate_output(
            output, self.base_case, draw_count=40,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=self.seed,
            allow_rescore=False)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["hasScoreDraws"])
        self.assertFalse(validation["hasBoxScoreDraws"])
        self.assertFalse(validation["hasMinutesDraws"])
        self.assertNotIn("boxScoreDraws", output)
        self.assertNotIn("minutesDraws", output)
        self.assertEqual(output["candidateId"], md.CANDIDATE_ID)
        self.assertEqual(output["candidateVersion"], md.CANDIDATE_VERSION)
        self.assertEqual(output["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(output["featureVersion"], mf.FEATURE_VERSION)
        self.assertEqual(output["league"], self.base_case["league"])
        self.assertEqual(output["origin"], self.base_case["origin"])
        self.assertEqual(output["gameId"], self.base_case["gameId"])
        self.assertEqual(output["playerId"], self.base_case["playerId"])
        self.assertEqual(output["trainingCutoff"], "2027-01-15")
        self.assertEqual(output["seed"], self.seed)
        self.assertFalse(output["fallback"])
        self.assertEqual(output["coverage"]["status"], "usable")
        self.assertIn("direct_gbdt_quantile", output["forecastBasis"])
        diagnostics = output["diagnostics"]
        self.assertEqual(diagnostics["calibrationMode"], "none")
        self.assertIn("crossingCount", diagnostics)
        self.assertIn("rawQuantiles", diagnostics)
        self.assertIn("monotoneQuantiles", diagnostics)
        self.assertEqual(diagnostics["tieConvention"], "strict_greater_than")
        self.assertEqual(diagnostics["tailMethod"], "flat_clamp_p01_p99")
        self.assertEqual(len(diagnostics["rawQuantiles"]), len(md.QUANTILE_GRID))
        self.assertTrue(np.allclose(output["scoreDraws"],
                                    np.round(np.asarray(output["scoreDraws"]) * 100) / 100,
                                    atol=1e-9))
        # Deterministic draws for same case/seed/draw count; stream independent.
        again = self.predict(draw_count=40)
        self.assertEqual(output["scoreDraws"], again["scoreDraws"])
        self.assertEqual(output["diagnostics"]["rawQuantiles"],
                         again["diagnostics"]["rawQuantiles"])
        larger = self.predict(draw_count=80)
        self.assertEqual(len(larger["scoreDraws"]), 80)
        self.assertTrue(np.all(np.isfinite(larger["scoreDraws"])))

    def test_artifact_roundtrip_tamper_detection_and_read_only(self):
        loaded = md.load_candidate(self.artifact_path)
        output_original = self.predict(draw_count=24)
        output_loaded = self.predict(loaded, draw_count=24)
        self.assertEqual(output_original["scoreDraws"], output_loaded["scoreDraws"])
        self.assertEqual(output_original["diagnostics"]["rawQuantiles"],
                         output_loaded["diagnostics"]["rawQuantiles"])
        self.assertEqual(loaded.training_cutoff, "2027-01-15")
        self.assertEqual(loaded.scoring_version, mr.PRIMARY_SCORING_VERSION)
        payload = json.loads((self.artifact_path / "payload.json").read_text(
            encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON: {value}")))
        self.assertEqual(payload["featureLevel"], md.FEATURE_LEVEL)
        self.assertEqual(len(payload["featureColumns"]), len(md.FEATURE_INDICES))
        self.assertEqual(payload["requiredFeatureVectorLength"], FEATURE_COUNT)  # 283 full task 1 schema
        self.assertEqual(payload["quantileCount"], len(md.QUANTILE_GRID))
        self.assertEqual(payload["interpolation"]["tailHandling"],
                         "flat clamp at fitted .01/.99 quantile values")
        manifest = json.loads((self.artifact_path / "artifact_manifest.json").read_text())
        self.assertEqual(manifest["manifestSha256"], self.manifest["manifestSha256"])
        self.assertEqual(manifest["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        # Manifest URLs cannot escape directory, and tampering is detected.
        bad_dir = Path(self.tmp.name) / "bad"
        bad_dir.mkdir(exist_ok=True)
        for name in ("payload.json", "arrays.npz", "artifact_manifest.json"):
            (bad_dir / name).write_bytes((self.artifact_path / name).read_bytes())
        tampered_payload = json.loads((bad_dir / "payload.json").read_text())
        tampered_payload["training"]["eligibleCaseCount"] = 999
        (bad_dir / "payload.json").write_text(json.dumps(tampered_payload))
        with self.assertRaises(ValueError):
            md.load_candidate(bad_dir)
        bad_arrays = Path(self.tmp.name) / "bad_arrays"
        bad_arrays.mkdir(exist_ok=True)
        for name in ("payload.json", "artifact_manifest.json"):
            (bad_arrays / name).write_bytes((self.artifact_path / name).read_bytes())
        with np.load(self.artifact_path / "arrays.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["value"] = arrays["value"] + 1.0
        np.savez_compressed(bad_arrays / "arrays.npz", **arrays)
        with self.assertRaises(ValueError):
            md.load_candidate(bad_arrays)

    def test_rescore_rejection_alternate_weights_and_altered_league_rules(self):
        with self.assertRaises(ValueError):
            self.predict(scoring_weights=mr.ALTERNATE_WEIGHTS)
        altered_case = copy.deepcopy(self.base_case)
        altered_case["scoringWeights"] = dict(mr.ALTERNATE_WEIGHTS)
        altered_case["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        with self.assertRaises(ValueError):
            self.predict(case=altered_case)
        version_only = copy.deepcopy(self.base_case)
        version_only["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        with self.assertRaises(ValueError):
            self.predict(case=version_only)
        weights_only = copy.deepcopy(self.base_case)
        weights_only["scoringWeights"] = dict(mr.ALTERNATE_WEIGHTS)
        with self.assertRaises(ValueError):
            self.predict(case=weights_only)
        custom_case = copy.deepcopy(self.base_case)
        custom_weights = dict(mr.PRIMARY_WEIGHTS)
        custom_weights["pts"] = 1.0
        custom_case["scoringWeights"] = custom_weights
        custom_case["scoringVersion"] = model.scoring_version(custom_weights)
        with self.assertRaises(ValueError):
            self.predict(case=custom_case)
        # Training data under scrambled league rules is rejected, not blended.
        bad_training = copy.deepcopy(self.cases[0])
        bad_training["scoringWeights"] = dict(mr.ALTERNATE_WEIGHTS)
        bad_training["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        outcomes = {bad_training["outcomeId"]: self.outcomes[bad_training["outcomeId"]]}
        candidate = md.DirectQuantileCandidate(model_config=tiny_config())
        with self.assertRaises(ValueError):
            candidate.fit([bad_training], outcomes,
                          scoring_weights=mr.PRIMARY_WEIGHTS,
                          training_cutoff="2027-01-15")
        # Output under primary cannot validate under alternate weights without
        # rescore permission; score-only outputs are never rescoreable.
        output = self.predict(draw_count=8)
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                output, self.base_case, draw_count=8,
                scoring_weights=mr.ALTERNATE_WEIGHTS, allow_rescore=False)

    def test_future_cutoff_unavailable_unfitted_and_empty_training_unavailable(self):
        old_case = copy.deepcopy(self.base_case)
        old_case["targetDate"] = "2027-01-15"
        unavailable = self.predict(case=old_case, draw_count=8)
        self.assertFalse(unavailable["fallback"])
        self.assertNotIn("scoreDraws", unavailable)
        self.assertEqual(unavailable["coverage"]["status"], "unavailable")
        self.assertEqual(unavailable["coverage"]["reason"],
                         "target_date_not_after_training_cutoff")
        self.assertEqual(unavailable["forecastBasis"],
                         "direct_gbdt_quantile_unavailable")
        self.assertEqual(unavailable["trainingCutoff"], "2027-01-15")
        outcome = unavailable["predictionOutcome"]
        self.assertEqual(outcome["status"], "excluded")
        self.assertEqual(outcome["rawStatus"], "unavailable")
        self.assertEqual(outcome["usableDrawCount"], 0)
        self.assertIsNone(outcome["fallbackMetadata"])
        self.assertFalse(outcome["officialStatusZero"])
        self.assertEqual(outcome["scoringIdentity"]["scoringVersion"],
                         mr.PRIMARY_SCORING_VERSION)
        validation = mr.validate_candidate_output(
            unavailable, old_case, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(old_case["seed"]), allow_rescore=False)
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["contractStatus"], "excluded")
        self.assertEqual(validation["drawCount"], 0)
        self.assertIsNone(validation["scoreDraws"])
        # Fit rejects training rows dated after the supplied cutoff.
        candidate = md.DirectQuantileCandidate(model_config=tiny_config())
        with self.assertRaises(ValueError):
            candidate.fit(
                [self.cases[0]],
                {self.cases[0]["outcomeId"]:
                 self.outcomes[self.cases[0]["outcomeId"]]},
                scoring_weights=mr.PRIMARY_WEIGHTS, training_cutoff="2027-01-09")
        # Unfitted candidate emits structured unavailable with no draws.
        unfitted = md.DirectQuantileCandidate()
        out = unfitted.predict(self.base_case, draw_count=4, seed=1,
                               scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(out["fallback"])
        self.assertNotIn("scoreDraws", out)
        self.assertEqual(out["coverage"]["status"], "unavailable")
        self.assertEqual(out["coverage"]["reason"], "not_fitted")
        self.assertEqual(out["predictionOutcome"]["status"], "excluded")
        self.assertEqual(out["predictionOutcome"]["rawStatus"], "unavailable")
        self.assertEqual(out["predictionOutcome"]["usableDrawCount"], 0)
        # No eligible training rows returns an empty-fit unavailable candidate.
        missing = copy.deepcopy(self.cases[0])
        missing["features"] = [None] * FEATURE_COUNT
        empty = md.DirectQuantileCandidate(model_config=tiny_config())
        summary = empty.fit(
            [missing], {missing["outcomeId"]: self.outcomes[missing["outcomeId"]]},
            scoring_weights=mr.PRIMARY_WEIGHTS, training_cutoff="2027-01-15")
        self.assertTrue(summary["emptyFit"])
        empty_out = empty.predict(self.base_case, draw_count=4, seed=1,
                                  scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(empty_out["fallback"])
        self.assertNotIn("scoreDraws", empty_out)
        self.assertEqual(empty_out["coverage"]["status"], "unavailable")
        self.assertEqual(empty_out["coverage"]["reason"], "no_eligible_training_rows")
        with self.assertRaises(ValueError):
            empty.save(Path(self.tmp.name) / "empty-artifact")

    def test_missing_columns_invalid_features_override_and_unusable_coverage(self):
        variants = []
        truncated = copy.deepcopy(self.base_case)
        truncated["features"] = truncated["features"][:100]
        truncated["featureVectorLength"] = 100
        variants.append((truncated, "missing_feature_columns"))
        length_mismatch = copy.deepcopy(self.base_case)
        length_mismatch["featureVectorLength"] = 251
        variants.append((length_mismatch, "feature_vector_length_mismatch"))
        wrong_schema = copy.deepcopy(self.base_case)
        wrong_schema["featureColumnsSha256"] = "0" * 64
        variants.append((wrong_schema, "feature_schema_mismatch"))
        all_missing = copy.deepcopy(self.base_case)
        all_missing["features"] = [None] * FEATURE_COUNT
        variants.append((all_missing, "no_valid_features"))
        wrong_version = copy.deepcopy(self.base_case)
        wrong_version["featureVersion"] = "future-features-9"
        variants.append((wrong_version, "feature_version_mismatch"))
        unusable = copy.deepcopy(self.base_case)
        unusable["coverage"]["usableForPlayedModeling"] = False
        variants.append((unusable, "coverage_unusable_for_played_modeling"))
        for case, expected_reason in variants:
            output = self.predict(case=case, draw_count=6)
            self.assertFalse(output["fallback"], expected_reason)
            self.assertNotIn("scoreDraws", output, expected_reason)
            self.assertNotIn("boxScoreDraws", output)
            self.assertNotIn("minutesDraws", output)
            self.assertEqual(output["coverage"]["status"], "unavailable")
            self.assertIn(expected_reason, output["coverage"]["reason"])
            self.assertEqual(output["forecastBasis"],
                             "direct_gbdt_quantile_unavailable")
            self.assertEqual(output["predictionOutcome"]["status"], "excluded")
            self.assertEqual(output["predictionOutcome"]["rawStatus"],
                             "unavailable")
            self.assertEqual(output["predictionOutcome"]["usableDrawCount"], 0)
            self.assertIsNone(output["predictionOutcome"]["fallbackMetadata"])
            self.assertFalse(output["predictionOutcome"]["delegatedToReleased"])
        # Official Doubtful/Out override remains a valid zero outcome with
        # explicit official_status_zero identity and provenance.
        for mutate in ("coverage", "top"):
            case = copy.deepcopy(self.base_case)
            if mutate == "coverage":
                case["coverage"]["statusOverride"] = True
            else:
                case["statusOverride"] = True
            output = self.predict(case=case, draw_count=6)
            self.assertFalse(output["fallback"])
            self.assertEqual(output["scoreDraws"], [0.0] * 6)
            self.assertNotIn("boxScoreDraws", output)
            self.assertNotIn("minutesDraws", output)
            self.assertEqual(output["forecastBasis"], "official_status_zero")
            outcome = output["predictionOutcome"]
            self.assertEqual(outcome["status"], "official_status_zero")
            self.assertTrue(outcome["officialStatusZero"])
            self.assertEqual(outcome["usableDrawCount"], 6)
            self.assertIsNone(outcome["fallbackMetadata"])
            self.assertEqual(outcome["scoringIdentity"]["scoringVersion"],
                             mr.PRIMARY_SCORING_VERSION)
            self.assertIn(
                "official_status_override_outside_candidate",
                output["coverage"]["reason"])
            validation = mr.validate_candidate_output(
                output, case, draw_count=6,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(case["seed"]), allow_rescore=False)
            self.assertTrue(validation["valid"])
            self.assertEqual(validation["contractStatus"], "official_status_zero")
            self.assertEqual(validation["drawCount"], 6)
            np.testing.assert_array_equal(
                validation["scoreDraws"], np.zeros(6, dtype=float))
        # Coverage status fallback alone (usableForPlayedModeling=true) is not
        # a prediction fallback; sparse history is a supported feature regime.
        sparse = copy.deepcopy(self.base_case)
        sparse["coverage"]["status"] = "fallback"
        sparse["coverage"]["reasons"] = ["sparse_history_lt3"]
        sparse["strata"] = {"roleBucket": "bench",
                            "historyBucket": "sparse_1_4",
                            "leadBucket": "lead_0_48h"}
        output = self.predict(case=sparse, draw_count=6)
        self.assertFalse(output["fallback"])
        self.assertEqual(output["coverage"]["status"], "usable")

    def test_negative_fractional_targets_constant_target_and_tie_convention(self):
        # Each outcome has three origins with 1/3 weight; one is overridden.
        cases = []
        outcomes = {}
        day = "2027-02-10"
        negative_line = box_line(pts=0, fgm=0, fga=1, fg3m=0, fg3a=0,
                                 ftm=0, fta=0, oreb=0, dreb=0, ast=0,
                                 stl=0, blk=0, tov=1, pf=0, tf=0, ff=0)
        fractional_line = box_line(pts=2, fgm=1, fga=1, fg3m=0, fg3a=0,
                                   ftm=0, fta=0, oreb=0, dreb=0, ast=0,
                                   stl=0, blk=0, tov=0, pf=0, tf=0, ff=0)
        negative_score = mf.score_outcome(
            make_outcome(day, "neg", line=negative_line), mr.PRIMARY_WEIGHTS)
        fractional_score = mf.score_outcome(
            make_outcome(day, "frac", line=fractional_line), mr.PRIMARY_WEIGHTS)
        self.assertLess(negative_score, 0.0)
        self.assertNotEqual(negative_score, round(negative_score))
        self.assertGreater(fractional_score, 0.0)
        self.assertNotEqual(fractional_score, round(fractional_score))
        for player, line in (("neg", negative_line), ("frac", fractional_line)):
            game = f"g-{player}"
            outcome = make_outcome(day, player, game, line=line)
            outcomes[outcome["outcomeId"]] = outcome
            for offset in (1, 3, 5):
                origin_day = (date.fromisoformat(day) - timedelta(days=offset)).isoformat()
                case = make_case(
                    day, player, game, split="training", weight=1.0 / 3.0,
                    features=make_features(offset),
                    origin=origin_day + "T12:00:00+00:00")
                if player == "frac" and offset == 1:
                    case["coverage"]["statusOverride"] = True
                cases.append(case)
        candidate = tiny_fit(cases, outcomes, cutoff="2027-02-10")
        target = candidate.training_summary["targetSummary"]
        self.assertGreaterEqual(target["negativeCaseCount"], 1)
        self.assertGreaterEqual(target["fractionalCaseCount"], 1)
        self.assertGreaterEqual(target["distinctOutcomeNegativeCount"], 1)
        self.assertGreaterEqual(target["distinctOutcomeFractionalCount"], 1)
        self.assertAlmostEqual(
            candidate.training_summary["outcomeWeightSummary"]["maxAbsMinusOne"],
            1.0 / 3.0, places=9)
        # Predict on a future synthetic case; negative quantile values are not
        # truncated and equal quantile predictions are diagnosed explicitly.
        future = make_case("2027-02-11", "neg", "g-neg", split="development",
                           features=make_features(2),
                           origin="2027-02-11T12:00:00+00:00")
        out = candidate.predict(future, draw_count=24, seed=int(future["seed"]),
                                scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(out["fallback"])
        self.assertEqual(len(out["scoreDraws"]), 24)
        self.assertIn("equalAdjacentPairs", out["diagnostics"])
        self.assertGreaterEqual(out["diagnostics"]["equalAdjacentPairs"], 0)
        negative_draws, negative_diag = md.quantile_draws(
            [-4.0] * len(md.QUANTILE_GRID), 32)
        np.testing.assert_array_equal(negative_draws, np.full(32, -4.0))
        self.assertEqual(negative_diag["equalAdjacentPairs"], len(md.QUANTILE_GRID) - 1)
        self.assertLess(float(np.min(negative_draws)), 0.0)
        # All-constant training target fits without quantile crossings.
        const_cases, const_outcomes = [], {}
        const_line = box_line(pts=22, fgm=8, fga=16, fg3m=2, fg3a=4,
                              ftm=4, fta=4, oreb=0, dreb=5, ast=5,
                              stl=1, blk=0, tov=2, pf=2, tf=0, ff=0)
        const_output = make_outcome("2027-02-12", "const", "g-const",
                                    line=const_line)
        const_value = mf.score_outcome(const_output, mr.PRIMARY_WEIGHTS)
        const_outcomes[const_output["outcomeId"]] = const_output
        for offset in (1, 3, 5):
            origin_day = (date.fromisoformat("2027-02-12") - timedelta(days=offset)).isoformat()
            const_cases.append(make_case(
                "2027-02-12", "const", "g-const", split="training",
                weight=1.0 / 3.0, features=make_features(offset),
                origin=origin_day + "T12:00:00+00:00"))
        const_candidate = tiny_fit(const_cases, const_outcomes,
                                   cutoff="2027-02-12")
        self.assertEqual(const_candidate.training_summary["targetSummary"]["min"],
                         const_value)
        const_future = make_case("2027-02-13", "const", "g-const",
                                 split="development", features=make_features(4),
                                 origin="2027-02-13T12:00:00+00:00")
        const_pred = const_candidate.predict(
            const_future, draw_count=16, seed=int(const_future["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(const_pred["fallback"])
        self.assertEqual(const_pred["diagnostics"]["crossingCount"], 0)
        self.assertEqual(len(set(const_pred["diagnostics"]["rawQuantiles"])), 1)
        self.assertEqual(const_pred["diagnostics"]["equalAdjacentPairs"],
                         len(md.QUANTILE_GRID) - 1)
        quantiles = const_pred["diagnostics"]["monotoneQuantiles"]
        self.assertAlmostEqual(
            md.cdf_from_sorted_quantiles(const_value, quantiles), 0.5)
        # Strict tie convention at 22: constant 22.00 draws do not beat 22.
        tie_metrics = mr.case_score_metrics(
            const_pred["scoreDraws"], const_value, [float(const_value)])
        self.assertEqual(
            tie_metrics["strictBeatProbabilities"][float(const_value)], 0.0)
        self.assertEqual(tie_metrics["strictBeatBrier"], 0.0)

    def test_fit_shared_adapter_and_case_weight_validation(self):
        train_case = copy.deepcopy(self.cases[0])
        outcome = self.outcomes[train_case["outcomeId"]]
        train_case["outcomeId"] = mf.outcome_id(
            train_case["targetDate"], train_case["gameId"], train_case["playerId"])
        outcome = dict(outcome)
        outcome["outcomeId"] = train_case["outcomeId"]
        candidate = md.DirectQuantileCandidate(model_config=tiny_config())
        mr.validate_candidate_interface(candidate)
        mr.fit_candidate_shared(
            candidate, [train_case], {train_case["outcomeId"]: outcome},
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            feature_columns=list(mf.FEATURE_COLUMNS),
            training_cutoff=train_case["targetDate"])
        self.assertEqual(candidate.training_summary["eligibleCaseCount"], 1)
        self.assertEqual(candidate.training_summary["excludedCounts"].get(
            "coverage_unusable_for_played_modeling"), None)
        # Explicit zero weight skips rows; negative/nonfinite weights fail.
        candidate_zero = md.DirectQuantileCandidate(model_config=tiny_config())
        with self.assertRaises(ValueError):
            candidate_zero.fit(
                [train_case], {train_case["outcomeId"]: outcome},
                scoring_weights=mr.PRIMARY_WEIGHTS,
                training_cutoff=train_case["targetDate"],
                case_weights=[-1.0])
        with self.assertRaises(ValueError):
            candidate_zero.fit(
                [train_case], {train_case["outcomeId"]: outcome},
                scoring_weights=mr.PRIMARY_WEIGHTS,
                training_cutoff=train_case["targetDate"],
                case_weights=[float("nan")])
        summary = candidate_zero.fit(
            [train_case], {train_case["outcomeId"]: outcome},
            scoring_weights=mr.PRIMARY_WEIGHTS,
            training_cutoff=train_case["targetDate"],
            case_weights=[0.0])
        self.assertTrue(summary["emptyFit"])
        self.assertEqual(summary["training"]["excludedCounts"].get(
            "zero_case_weight"), 1)

    def test_tuning_selection_and_oof_calibration_helpers(self):
        # Tiny synthetic chronological dataset spanning fold 1 only.
        training_case, outcome = self._synthetic_fold_records()
        cases = [item["case"] for item in training_case]
        outcomes = {key: value for key, value in outcome.items()}
        tuning = md.tune_configurations(
            cases, outcomes, folds=(1,), model_config_overrides={"max_iter": 2})
        self.assertEqual(tuning["tuningProtocol"]["folds"], [1])
        self.assertEqual(len(tuning["configs"]), 4)
        self.assertEqual(sorted(entry["rank"] for entry in tuning["configs"]),
                         [1, 2, 3, 4])
        self.assertFalse(tuning["tuningProtocol"]["developmentFoldOutcomesUsed"])
        json.dumps(tuning, allow_nan=False)
        # OOF helper produces raw quantiles and earlier-block calibration.
        oof = md.build_oof_records(
            cases, outcomes, folds=(1,), config=tiny_config(max_iter=1))
        self.assertEqual(oof["recordCount"], len(oof["records"]))
        self.assertEqual(oof["records"][0]["rawQuantiles"].__len__(),
                         len(md.QUANTILE_GRID))
        block = md.fit_earlier_block_calibration(
            oof["records"], through_date="2026-04-30",
            evaluation_start_date="2026-10-01")
        self.assertEqual(block["evaluationOutcomesUsed"], False)
        self.assertEqual(block["sampleCaseCount"], len(oof["records"]))
        json.dumps(block, allow_nan=False)

    def _synthetic_fold_records(self):
        # Fold 1: training dates <= 2025-12-31, validation 2026-01-01..28.
        cases = []
        outcomes = {}
        for player in ("a", "b", "c"):
            game = f"g1-{player}"
            day = "2025-12-20"
            outcome = make_outcome(day, player, game)
            outcomes[outcome["outcomeId"]] = outcome
            for index, offset in enumerate((1, 3, 5)):
                origin = (date.fromisoformat(day) - timedelta(days=offset)).isoformat()
                case = make_case(day, player, game, split="training",
                                 weight=1.0 / 3.0,
                                 features=make_features(index),
                                 origin=origin + "T12:00:00+00:00")
                cases.append({"case": case})
        for player in ("d", "e"):
            game = f"g2-{player}"
            day = "2026-01-10"
            outcome = make_outcome(day, player, game,
                                   line=box_line_for_points(18, ast=4))
            outcomes[outcome["outcomeId"]] = outcome
            origin = "2026-01-09T12:00:00+00:00"
            cases.append({"case": make_case(
                day, player, game, split="training", weight=1.0 / 3.0,
                features=make_features(4), origin=origin)})
        return cases, outcomes

    def test_export_development_score_draws_compact_handoff(self):
        # Synthetic dev cases in folds 5 (Oct 20-28) and 6 (Oct 29-30).
        training_cases, training_outcomes = [], {}
        for index in range(8):
            day = (date(2026, 9, 1) + timedelta(days=index % 10)).isoformat()
            player = f"t{index}"
            game = f"gt-{index}"
            outcome = make_outcome(day, player, game,
                                   line=box_line_for_points(10 + index))
            training_outcomes[outcome["outcomeId"]] = outcome
            case = make_case(day, player, game, split="training",
                             weight=1.0 / 3.0, features=make_features(index),
                             origin=(date.fromisoformat(day) - timedelta(days=1)).isoformat()
                             + "T12:00:00+00:00")
            training_cases.append(case)
        raw5 = tiny_fit(training_cases, training_outcomes, cutoff="2026-09-30")
        raw6 = tiny_fit(training_cases, training_outcomes, cutoff="2026-10-28")
        dev_cases = []
        dev_outcomes = {}
        specs = [("2026-10-20", "d1", "gd1", True),
                 ("2026-10-28", "d2", "gd2", False),
                 ("2026-10-29", "d3", "gd3", True),
                 ("2026-10-30", "d4", "gd4", True)]
        for day, player, game, played in specs:
            outcome = make_outcome(
                day, player, game, played=played,
                line=box_line_for_points(14 if played else 0))
            if not played:
                outcome["status"] = "dnp"
                outcome["boxScore"] = None
            dev_outcomes[outcome["outcomeId"]] = outcome
            if day in ("2026-10-29", "2026-10-30"):
                origin = day + "T06:00:00+00:00"
            else:
                origin = ((date.fromisoformat(day) - timedelta(days=1)).isoformat()
                          + "T12:00:00+00:00")
            dev_cases.append(make_case(
                day, player, game, split="development", weight=1.0 / 3.0,
                features=make_features(6), origin=origin))
        # Fit an earlier-block calibration on a simple monotone knot grid.
        knots = np.clip(np.linspace(0.0, 1.0, md.CALIBRATION_KNOT_COUNT) * 0.9,
                        0.0, 1.0)
        calibration = {
            "mode": md.CALIBRATION_MODE_PIT,
            "method": "test_linear_knots",
            "calibrationInformationCutoff": "2026-04-30",
            "calibrationVersion": "direct-pit-calibration-1",
            "inversePitKnots": [float(v) for v in knots],
            "knotsSha256": mr.canonical_sha256([float(v) for v in knots]),
            "sampleCaseCount": 4,
            "evaluationOutcomesUsed": False,
        }
        calibrated5 = raw5.with_calibration(calibration)
        calibrated6 = raw6.with_calibration(calibration)
        # One development case is explicitly coverage-unusable, exercising
        # fallback status/reason codes without affecting played counts.
        dev_cases[3]["coverage"]["usableForPlayedModeling"] = False
        out_dir = Path(self.tmp.name) / "dev-draws"
        summary = md.export_development_score_draws(
            training_cases + dev_cases, dev_outcomes,
            fold_candidates={5: {"raw": raw5, "calibrated": calibrated5},
                             6: {"raw": raw6, "calibrated": calibrated6}},
            output_dir=out_dir, draw_count=8,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            calibration_block=calibration,
            fold_model_metadata={"fold5": {"cutoff": "2026-09-30"},
                                 "fold6": {"cutoff": "2026-10-28"}})
        self.assertTrue(summary["readBackVerified"])
        self.assertEqual(summary["caseCount"], 4)
        self.assertEqual(summary["playedVerifiedCaseCount"], 3)
        self.assertEqual(summary["distinctPlayedOutcomeCount"], 3)
        # The unavailable row carries the sentinel draw value, forcing int32.
        self.assertEqual(summary["drawDtype"], "int32")
        loaded = mr.load_artifact(out_dir, read_only=True)
        arrays = loaded["arrays"]
        payload = loaded["payload"]
        self.assertEqual(payload["caseCount"], 4)
        self.assertEqual(payload["playedVerifiedCaseCount"], 3)
        self.assertEqual(payload["distinctPlayedOutcomeCount"], 3)
        self.assertEqual(arrays["rawDrawsCents"].shape, (4, 8))
        self.assertEqual(arrays["calibratedDrawsCents"].shape, (4, 8))
        self.assertEqual(arrays["rawDrawsCents"].dtype, np.int32)
        self.assertEqual(arrays["calibratedDrawsCents"].dtype, np.int32)
        self.assertEqual(arrays["rawQuantiles"].shape,
                         (4, len(md.QUANTILE_GRID)))
        self.assertEqual(arrays["rawQuantileCrossingCount"].shape, (4,))
        usable_rows = [0, 1, 2]
        self.assertTrue(np.all(np.diff(
            arrays["rawQuantiles"][usable_rows], axis=1) >= 0))
        self.assertTrue(np.all(np.diff(
            arrays["calibratedQuantiles"][usable_rows], axis=1) >= 0))
        self.assertTrue(np.all(np.isnan(arrays["rawQuantiles"][3])))
        self.assertTrue(np.all(np.isnan(arrays["calibratedQuantiles"][3])))
        self.assertEqual(int(arrays["rawQuantileCrossingCount"][3]), 0)
        self.assertEqual(payload["quantileArrays"]["raw"], "rawQuantiles")
        self.assertEqual(payload["quantileArrays"]["crossingDiagnosticArray"],
                         "rawQuantileCrossingCount")
        self.assertIn("monotone rearrangement",
                      payload["quantileArrays"]["rawSemantics"])
        self.assertIn("unavailable rows are NaN",
                      payload["quantileArrays"]["rawSemantics"])
        self.assertEqual(list(arrays["caseIds"]),
                         [case["caseId"] for case in dev_cases])
        self.assertEqual(list(arrays["playedVerified"]), [1, 0, 1, 1])
        self.assertEqual(int(arrays["actualScoreCents"][1]),
                         md.ACTUAL_SCORE_SENTINEL)
        # Unavailable rows are encoded with sentinel draws, NaN quantiles and
        # status code 3; 1-based reason code is preserved and 0 is reserved
        # for non-unavailable/non-fallback rows.
        self.assertEqual(md.PREDICTION_STATUS_CODES["excluded"], 3)
        self.assertEqual(
            md.PREDICTION_STATUS_CODES["official_status_zero"], 4)
        self.assertEqual(int(arrays["rawPredictionStatusCode"][3]), 3)
        self.assertEqual(int(arrays["calibratedPredictionStatusCode"][3]), 3)
        self.assertEqual(int(arrays["rawFallbackReasonCode"][3]), 1)
        self.assertEqual(int(arrays["calibratedFallbackReasonCode"][3]), 1)
        self.assertEqual(int(arrays["rawFallbackReasonCode"][0]), 0)
        self.assertEqual(int(arrays["calibratedFallbackReasonCode"][0]), 0)
        self.assertTrue(np.all(
            arrays["rawDrawsCents"][3] == md.UNAVAILABLE_DRAW_SENTINEL))
        self.assertTrue(np.all(
            arrays["calibratedDrawsCents"][3] == md.UNAVAILABLE_DRAW_SENTINEL))
        self.assertEqual(payload["scoreEncoding"]["unavailableDrawSentinel"],
                         md.UNAVAILABLE_DRAW_SENTINEL)
        self.assertTrue(payload["scoreEncoding"]["noFabricatedZeroDraws"])
        self.assertEqual(payload["fallbackReasonLabels"][0],
                         "coverage_unusable_for_played_modeling")
        self.assertIn("0 means no fallback/unavailable reason",
                      payload["fallbackReasonCodeConvention"])
        self.assertIn("status code 3", payload["fallbackReasonCodeConvention"])
        self.assertIn("code 4",
                      payload["fallbackReasonCodeConvention"])
        for name in arrays:
            lowered = name.casefold()
            self.assertNotIn("box", lowered)
            self.assertNotIn("minute", lowered)
        # Raw draws decode to the same two-decimal values as direct prediction.
        first_case = dev_cases[0]
        raw_output = raw5.predict(first_case, draw_count=8,
                                  seed=int(first_case["seed"]),
                                  scoring_weights=mr.PRIMARY_WEIGHTS)
        expected_cents = np.rint(
            np.asarray(raw_output["scoreDraws"]) * 100.0).astype(int)
        np.testing.assert_array_equal(arrays["rawDrawsCents"][0], expected_cents)
        np.testing.assert_allclose(
            arrays["rawQuantiles"][0],
            np.sort(raw_output["diagnostics"]["rawQuantiles"]), rtol=0, atol=1e-5)
        self.assertEqual(
            int(arrays["rawQuantileCrossingCount"][0]),
            int(raw_output["diagnostics"]["crossingCount"]))
        calibrated_output = calibrated5.predict(
            first_case, draw_count=8, seed=int(first_case["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        expected_calibrated = np.rint(
            np.asarray(calibrated_output["scoreDraws"]) * 100.0).astype(int)
        np.testing.assert_array_equal(
            arrays["calibratedDrawsCents"][0], expected_calibrated)
        # Export rejects a candidate whose fit cutoff is not strictly earlier.
        bad_fold6 = tiny_fit(training_cases, training_outcomes, cutoff="2026-10-29")
        with self.assertRaises(ValueError):
            md.export_development_score_draws(
                training_cases + dev_cases, dev_outcomes,
                fold_candidates={5: {"raw": raw5, "calibrated": calibrated5},
                                 6: {"raw": bad_fold6,
                                     "calibrated": bad_fold6.with_calibration(calibration)}},
                output_dir=Path(self.tmp.name) / "bad-dev",
                draw_count=4, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                calibration_block=calibration)


    def test_a01c_calibration_cutoff_artifact_and_correction_guards(self):
        # Calibrated prediction requires both estimator and calibration cutoffs
        # strictly before origin (exact equality and same-day date-only reject).
        knots = np.clip(np.linspace(0.0, 1.0, md.CALIBRATION_KNOT_COUNT) * 0.95,
                        0.0, 1.0)
        block = {
            "mode": md.CALIBRATION_MODE_PIT,
            "method": "test_linear_knots",
            "calibrationInformationCutoff": "2026-04-30",
            "calibrationVersion": "direct-pit-calibration-1",
            "inversePitKnots": [float(v) for v in knots],
            "knotsSha256": mr.canonical_sha256([float(v) for v in knots]),
            "sampleCaseCount": 4,
            "evaluationOutcomesUsed": False,
        }
        calibrated = self.candidate.with_calibration(block)
        good = calibrated.predict(
            self.base_case, draw_count=8, seed=self.seed,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(good["coverage"]["status"], "usable")
        self.assertEqual(good["calibrationInformationCutoff"], "2026-04-30")
        for bad_cutoff in ("2027-01-16", "2027-01-16T12:00:00+00:00",
                           "2027-01-17T12:00:00+00:00"):
            bad_block = copy.deepcopy(block)
            bad_block["calibrationInformationCutoff"] = bad_cutoff
            bad_candidate = self.candidate.with_calibration(bad_block)
            excluded = bad_candidate.predict(
                self.base_case, draw_count=8, seed=self.seed,
                scoring_weights=mr.PRIMARY_WEIGHTS)
            self.assertTrue(excluded["excluded"])
            self.assertEqual(excluded["coverage"]["status"], "excluded")
            self.assertEqual(excluded["coverage"]["reasonCode"],
                             "calibration_cutoff_not_before_origin")
            self.assertNotIn("scoreDraws", excluded)
            bad_path = Path(self.tmp.name) / (
                "bad-calibration-" + bad_cutoff.replace(":", "-"))
            bad_candidate.save(bad_path)
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage: calibration"):
                md.load_candidate(
                    bad_path, origin=self.base_case["origin"],
                    target_date=self.base_case["targetDate"])
        # Placeholder artifact rejected for prediction; legacy v1 rejected.
        placeholder_dir = Path(self.tmp.name) / "placeholder-direct"
        mr.save_artifact(
            placeholder_dir, {"mock": True}, candidate_id=md.CANDIDATE_ID,
            candidate_version=md.CANDIDATE_VERSION,
            training_cutoff="unspecified", feature_version=mf.FEATURE_VERSION)
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            md.load_candidate(placeholder_dir)
        self.assertEqual(context.exception.reason, "placeholder_artifact")
        legacy_dir = Path(self.tmp.name) / "legacy-direct"
        shutil.copytree(self.artifact_path, legacy_dir)
        manifest_path = legacy_dir / "artifact_manifest.json"
        legacy = json.loads(manifest_path.read_text())
        legacy["artifactContractVersion"] = \
            mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
        manifest_path.write_text(json.dumps(legacy))
        with self.assertRaisesRegex(ValueError, "legacy artifact"):
            md.load_candidate(legacy_dir)
        # Load-time origin validation accepts after cutoff boundary and rejects
        # at/before the fit cutoff.  Input availability from the fit manifest
        # is strictly before origin.
        early = copy.deepcopy(self.base_case)
        early["origin"] = "2027-01-16T00:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            md.load_candidate(self.artifact_path, origin=early["origin"],
                              target_date=early["targetDate"])
        loaded = md.load_candidate(
            self.artifact_path, origin=self.base_case["origin"],
            target_date=self.base_case["targetDate"])
        self.assertEqual(loaded.fit_manifest["fitInformationCutoff"],
                         "2027-01-15")
        self.assertLess(
            replay.parse_timestamp(
                loaded.fit_manifest["maxInputAvailability"]),
            replay.parse_timestamp(self.base_case["origin"]))
        # Mutating a later outcome correction leaves earlier fit labels and
        # predictions invariant; a later fit sees changed labels only.
        original_out = self.candidate.predict(
            self.base_case, draw_count=16, seed=self.seed,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        mutated_outcomes = copy.deepcopy(self.outcomes)
        for outcome in mutated_outcomes.values():
            if isinstance(outcome.get("boxScore"), dict):
                outcome["boxScore"] = box_line_for_points(99)
        later = tiny_fit(
            self.cases, mutated_outcomes, cutoff="2027-01-15",
            feature_matrix=self.features)
        self.assertEqual(original_out["scoreDraws"],
                         self.candidate.predict(
                             self.base_case, draw_count=16, seed=self.seed,
                             scoring_weights=mr.PRIMARY_WEIGHTS)["scoreDraws"])
        self.assertEqual(self.candidate.fit_manifest["trainingOutcomeIds"],
                         loaded.fit_manifest["trainingOutcomeIds"])
        self.assertNotEqual(
            self.candidate.predict(self.base_case, draw_count=16,
                                   seed=self.seed,
                                   scoring_weights=mr.PRIMARY_WEIGHTS)["diagnostics"]["rawQuantiles"],
            later.predict(self.base_case, draw_count=16, seed=self.seed,
                          scoring_weights=mr.PRIMARY_WEIGHTS)["diagnostics"]["rawQuantiles"])

    def test_missingness_only_split_with_infinite_threshold_roundtrips(self):
        day = "2027-03-01"
        cases, outcomes = [], {}
        for index in range(60):
            player = f"miss-{index}"
            game = f"g-miss-{index}"
            features = [0.0] * FEATURE_COUNT
            if index % 2:
                features[md.FEATURE_INDICES[0]] = None
            line = box_line_for_points(25 if index % 2 else 5, ast=0, stl=0)
            outcome = make_outcome(day, player, game, line=line)
            outcomes[outcome["outcomeId"]] = outcome
            case = make_case(
                day, player, game, split="training", weight=1.0,
                features=features)
            if index % 2:
                case["features"][md.FEATURE_INDICES[0]] = None
            cases.append(case)
        candidate = tiny_fit(cases, outcomes, cutoff=day)
        self.assertTrue(np.any(np.isinf(candidate.arrays["threshold"])))
        self.assertFalse(np.any(np.isnan(candidate.arrays["threshold"])))
        self.assertTrue(candidate.serialization_check["passed"])
        target = make_case(
            "2027-03-02", "miss-target", "g-miss-target", split="development",
            features=[0.0] * FEATURE_COUNT,
            origin="2027-03-02T12:00:00+00:00")
        target["features"][md.FEATURE_INDICES[0]] = None
        original = candidate.predict(
            target, draw_count=16, seed=int(target["seed"]),
            scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        with tempfile.TemporaryDirectory(prefix="p2-t2-inf-threshold-") as tmp:
            path = Path(tmp) / "artifact"
            candidate.save(path)
            loaded = md.load_candidate(path)
            reloaded = loaded.predict(
                target, draw_count=16, seed=int(target["seed"]),
                scoring_weights=dict(mr.PRIMARY_WEIGHTS))
            self.assertEqual(original["scoreDraws"], reloaded["scoreDraws"])
            self.assertEqual(original["diagnostics"]["rawQuantiles"],
                             reloaded["diagnostics"]["rawQuantiles"])


class CliAndLazyTest(unittest.TestCase):
    def run_cli(self, *args):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        return subprocess.run(
            [sys.executable, "-m", "fantasy_projections", *args],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)

    def test_cli_help_new_commands_and_lazy_default_imports(self):
        help_result = self.run_cli("ml", "--help")
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("tune-direct", "calibrate-direct", "fit-direct",
                        "replay-direct", "export-dev-draws"):
            self.assertIn(command, help_result.stdout)
        lazy = subprocess.run(
            [sys.executable, "-c",
             "import sys; from fantasy_projections import model, form, replay_origin; "
             "assert 'fantasy_projections.ml_direct' not in sys.modules; "
             "assert 'fantasy_projections.ml_replay' not in sys.modules; "
             "assert 'fantasy_projections.ml_features' not in sys.modules; "
             "import fantasy_projections.ml_direct; "
             "assert 'sklearn' not in sys.modules; print('lazy')"],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True, text=True, timeout=60)
        self.assertEqual(lazy.returncode, 0, lazy.stderr)
        self.assertEqual(lazy.stdout.strip(), "lazy")
        main_source = (Path(__file__).resolve().parent / "__main__.py").read_text()
        self.assertNotIn("\nfrom . import ml_replay", main_source)
        self.assertNotIn("\nfrom . import ml_direct", main_source)
        self.assertGreaterEqual(main_source.count("from . import ml_replay"), 1)
        self.assertGreaterEqual(main_source.count("from . import ml_direct"), 1)

    def test_cli_fit_replay_direct_summary_only_and_finiteness(self):
        training_cases, dev_cases, outcomes = [], [], {}
        specs = [
            ("training", "2026-09-01", "tp1", "tg1", box_line_for_points(12)),
            ("training", "2026-09-02", "tp2", "tg2", box_line_for_points(18, ast=4)),
            ("training", "2026-09-03", "tp3", "tg3", box_line_for_points(8, stl=2)),
            ("development", "2026-10-20", "dp1", "dg1", box_line_for_points(15)),
            ("development", "2026-10-21", "dp2", "dg2", box_line_for_points(20)),
        ]
        for split, day, player, game, line in specs:
            outcome = make_outcome(day, player, game, line=line)
            outcomes[outcome["outcomeId"]] = outcome
            origin = (date.fromisoformat(day) - timedelta(days=1)).isoformat() \
                + "T12:00:00+00:00"
            case = make_case(day, player, game, split=split, weight=1.0 / 3.0,
                             features=make_features(len(training_cases)),
                             origin=origin)
            (training_cases if split == "training" else dev_cases).append(case)
        with tempfile.TemporaryDirectory(prefix="p2-t2-cli-") as tmp:
            dataset_dir = Path(tmp) / "dataset"
            mf.write_feature_dataset(
                dataset_dir, training_cases + dev_cases, outcomes, manifest={
                    "featureVersion": mf.FEATURE_VERSION,
                    "splits": {"training": {"start": "2025-10-21", "end": "2026-09-30"},
                               "development": {"start": "2026-10-01", "end": "2026-11-30"}},
                })
            artifact_dir = Path(tmp) / "artifact"
            fit_result = self.run_cli(
                "ml", "fit-direct", "--input", str(dataset_dir),
                "--output", str(artifact_dir), "--max-iter", "2",
                "--max-leaf-nodes", "3", "--min-samples-leaf", "1",
                "--training-cutoff", "2026-09-30")
            self.assertEqual(fit_result.returncode, 0, fit_result.stderr)
            fit_summary = json.loads(fit_result.stdout)
            self.assertEqual(fit_summary["artifactPath"], str(artifact_dir))
            self.assertFalse(fit_summary["fit"]["emptyFit"])
            self.assertNotIn("scoreDraws", fit_result.stdout)
            manifest = json.loads((artifact_dir / "artifact_manifest.json").read_text())
            self.assertEqual(manifest["manifestSha256"],
                             fit_summary["manifestSha256"])
            self.assertEqual(manifest["candidateId"], md.CANDIDATE_ID)
            self.assertEqual(manifest["arrayFile"], "arrays.npz")
            self.assertIn("arrays.npz", manifest["files"])
            payload = json.loads(
                (artifact_dir / "payload.json").read_text(),
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError(f"non-finite JSON: {value}")))
            self.assertEqual(payload["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
            self.assertEqual(payload["sourceVersions"]["trainingSplit"],
                             ["2025-10-21", "2026-09-30"])
            replay_result = self.run_cli(
                "ml", "replay-direct", "--input", str(dataset_dir),
                "--artifact", str(artifact_dir), "--split", "development",
                "--draw-count", "16", "--bootstrap-replicates", "10")
            self.assertEqual(replay_result.returncode, 0, replay_result.stderr)
            replay_summary = json.loads(replay_result.stdout)
            self.assertEqual(replay_summary["caseCounts"]["evaluationCases"], 2)
            self.assertEqual(replay_summary["rawStorage"]["mode"], "none_summary_only")
            self.assertNotIn("scoreDraws", replay_result.stdout)
            self.assertNotIn("candidateScoreDraws", replay_result.stdout)
            json.dumps(replay_summary, allow_nan=False)
            # An artifact with a future cutoff is rejected before replay.
            future_artifact = Path(tmp) / "future-artifact"
            fit_future = self.run_cli(
                "ml", "fit-direct", "--input", str(dataset_dir),
                "--output", str(future_artifact), "--max-iter", "2",
                "--max-leaf-nodes", "3", "--min-samples-leaf", "1",
                "--training-cutoff", "2026-10-20")
            self.assertEqual(fit_future.returncode, 0, fit_future.stderr)
            rejected = self.run_cli(
                "ml", "replay-direct", "--input", str(dataset_dir),
                "--artifact", str(future_artifact), "--split", "development",
                "--draw-count", "8", "--bootstrap-replicates", "5")
            self.assertEqual(rejected.returncode, 1)
            error_payload = json.loads(rejected.stderr)
            self.assertIn("strictly before", error_payload["error"])
        # Rolling-fold fit records its cutoff update in sourceVersions.
        fold_cases, fold_outcomes = [], {}
        for index, day in enumerate(
                ("2025-11-01", "2025-11-02", "2025-11-03")):
            player = f"fold-p{index}"
            game = f"fold-g{index}"
            outcome = make_outcome(day, player, game,
                                   line=box_line_for_points(10 + index))
            fold_outcomes[outcome["outcomeId"]] = outcome
            origin = (date.fromisoformat(day) - timedelta(days=1)).isoformat() \
                + "T12:00:00+00:00"
            fold_cases.append(make_case(
                day, player, game, split="training", weight=1.0 / 3.0,
                features=make_features(index), origin=origin))
        with tempfile.TemporaryDirectory(prefix="p2-t2-cli-fold-") as tmp:
            fold_dataset_dir = Path(tmp) / "dataset"
            mf.write_feature_dataset(
                fold_dataset_dir, fold_cases, fold_outcomes, manifest={
                    "featureVersion": mf.FEATURE_VERSION,
                })
            fold_artifact_dir = Path(tmp) / "fold-artifact"
            fold_fit = self.run_cli(
                "ml", "fit-direct", "--input", str(fold_dataset_dir),
                "--output", str(fold_artifact_dir), "--fold", "1",
                "--max-iter", "2", "--max-leaf-nodes", "3",
                "--min-samples-leaf", "1")
            self.assertEqual(fold_fit.returncode, 0, fold_fit.stderr)
            fold_payload = json.loads(
                (fold_artifact_dir / "payload.json").read_text())
            self.assertEqual(fold_payload["trainingCutoff"], "2025-12-31")
            self.assertEqual(fold_payload["sourceVersions"]["trainingSplit"],
                             ["2025-10-21", "2025-12-31"])
            self.assertEqual(fold_payload["sourceVersions"]["fold"], 1)


if __name__ == "__main__":
    unittest.main()
