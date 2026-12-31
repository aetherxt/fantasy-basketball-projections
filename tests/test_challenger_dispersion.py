"""Focused tests for the Part II.4 role/lead-aware minutes dispersion challenger.

Covers:
* lead / role-uncertainty / history-depth strata and source fallbacks,
  including the separation of forecast lead from ``rest_days_gap``;
* exact parity of the deterministic transform with the Task 2
  ``online_role_eval.dispersion_lines`` form, centre preservation, exposure
  bounds, post-bound median drift and zero-dispersion handling;
* coherent count re-simulation and exact league rescoring through
  ``model.scoring_line``;
* out-of-fold pooled per-stratum fit, shrinkage selection, sparse-cell
  pooling toward the pooled transform and deterministic replay;
* metric parity with the shared ``prospective_eval`` formulas, aggregation and
  the diagnostic audit helpers.
"""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import numpy as np

from model import challenger_dispersion as cd
from model import online_role_eval as oe
from model import prospective_eval as pe
from model import scoring_line as sl

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "model" / "fixtures" / "prospective-2027" / "dispersion"


def load_fixture(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def transform_fixture():
    payload = load_fixture("transform-example.json")
    base = payload["base"]
    base_lines = base["baseLines"]
    base_minutes = np.asarray(base["baseMinutes"], dtype=np.float64)
    base_scores = np.asarray(base["baseScores"], dtype=np.float64)
    profile = cd.profile_from_json(payload["profile"])
    return payload, base_lines, base_minutes, base_scores, profile


def fit_records():
    payload = load_fixture("fit-example.json")
    records = []
    for row in payload["records"]:
        item = dict(row)
        item["gridMetrics"] = {
            name: np.asarray(values, dtype=np.float64)
            for name, values in row["gridMetrics"].items()
        }
        records.append(item)
    return payload, records


class StrataTests(unittest.TestCase):
    def test_fixture_expected_strata_and_explicit_values(self):
        payload = load_fixture("cases.json")
        expected = {
            "near_tip_low_uncertainty_deep_history": {
                "leadHours": 36.0, "leadSource": "leadHours", "leadBin": "near",
                "roleUncertainty": 0.4375, "roleBin": "low",
                "roleSource": "relativeWidth", "historyDepth": 80.0,
                "historySource": "history_played_count", "historyBin": "deep",
                "restDaysGap": 3.0, "restGapBin": "short",
                "cell": "near|low|deep", "restCell": "short|low|deep",
            },
            "mid_lead_high_uncertainty_medium_history": {
                "leadBin": "mid", "roleBin": "high", "roleSource": "relativeWidth",
                "historyBin": "medium", "restGapBin": "medium",
                "cell": "mid|high|medium", "restCell": "medium|high|medium",
            },
            "far_lead_mid_uncertainty_thin_history": {
                "leadBin": "far", "roleBin": "mid", "roleSource": "relativeWidth",
                "historyBin": "thin", "restGapBin": "long",
                "cell": "far|mid|thin", "restCell": "long|mid|thin",
            },
            "near_tip_state_entropy_fallback_history_window_fallback": {
                "leadBin": "near", "roleBin": "high", "roleSource": "stateEntropy",
                "historyDepth": 6.0, "historySource": "hist_games_max",
                "historyBin": "thin", "restDaysGap": None, "restGapBin": None,
                "cell": "near|high|thin", "restCell": None,
            },
            "forecast_lead_feature_fallback": {
                "leadHours": 77.5, "leadSource": "forecast_lead_hours",
                "leadBin": "mid", "roleBin": "mid", "historyBin": "medium",
                "cell": "mid|mid|medium",
            },
            "lead_offset_days_fallback_hist_games_l20": {
                "leadHours": 168.0, "leadSource": "leadOffsetDays",
                "leadBin": "far", "roleBin": "high",
                "historyDepth": 12.0, "historySource": "hist_games_l20",
                "historyBin": "thin", "cell": "far|high|thin",
            },
            "missing_role_features_pooled_fallback": {
                "leadBin": "near", "roleBin": None, "roleSource": None,
                "roleUncertainty": None, "roleEntropy": None,
                "historyBin": "thin", "cell": None, "restCell": None,
            },
            "near_tip_long_rest_gap_return": {
                "leadBin": "near", "roleBin": "low", "historyBin": "deep",
                "restDaysGap": 9.0, "restGapBin": "long",
                "cell": "near|low|deep", "restCell": "long|low|deep",
            },
        }
        by_label = {item["label"]: item for item in payload["cases"]}
        self.assertEqual(set(by_label), set(expected))
        for label, fields in expected.items():
            item = by_label[label]
            strata = cd.strata_for(item["case"], item["features"])
            for key, value in fields.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(float(strata[key]), value, places=12,
                                           msg=f"{label}.{key}")
                else:
                    self.assertEqual(strata[key], value, msg=f"{label}.{key}")
            # The stored fixture expectation must agree with the live output.
            for key, value in item["expected"].items():
                if isinstance(value, float):
                    self.assertAlmostEqual(float(strata[key]), value, places=12)
                else:
                    self.assertEqual(strata[key], value)

    def test_forecast_lead_is_distinct_from_rest_days_gap(self):
        payload = load_fixture("cases.json")
        by_label = {item["label"]: item for item in payload["cases"]}
        returning = by_label["near_tip_long_rest_gap_return"]
        strata = cd.strata_for(returning["case"], returning["features"])
        # Near-tip lead but a long gap since the last played game: the primary
        # lead/role/history cell and the rest-gap sensitivity cell differ.
        self.assertEqual(strata["leadBin"], "near")
        self.assertEqual(strata["restGapBin"], "long")
        self.assertEqual(strata["cell"], "near|low|deep")
        self.assertEqual(strata["restCell"], "long|low|deep")
        # A long rest gap cannot be inferred from the lead bin alone: the
        # fixture also has a far-lead case with only a medium rest gap.
        far = by_label["forecast_lead_feature_fallback"]
        far_strata = cd.strata_for(far["case"], far["features"])
        self.assertEqual(far_strata["leadBin"], "mid")
        self.assertEqual(far_strata["restGapBin"], "medium")

    def test_lead_feature_preference_order(self):
        # leadHours wins over forecast_lead_hours when both are present.
        case = {"leadHours": 36.0, "leadOffsetDays": 1}
        features = {"forecast_lead_hours": 180.0}
        value, source = cd.lead_hours_for(case, features)
        self.assertEqual((value, source), (36.0, "leadHours"))
        # forecast_lead_hours wins over the leadOffsetDays fallback.
        value, source = cd.lead_hours_for({"leadOffsetDays": 7},
                                         {"forecast_lead_hours": 80.0})
        self.assertEqual((value, source), (80.0, "forecast_lead_hours"))
        value, source = cd.lead_hours_for({"leadOffsetDays": 7}, {})
        self.assertEqual((value, source), (168.0, "leadOffsetDays"))
        self.assertEqual(cd.lead_hours_for({}, {}), (None, None))

    def test_history_depth_preference_order(self):
        self.assertEqual(
            cd.history_depth_for({"history_played_count": 55.0,
                                  "hist_games_l20": 20.0}),
            (55.0, "history_played_count"))
        self.assertEqual(
            cd.history_depth_for({"hist_games_l20": 20.0, "hist_games_l8": 8.0}),
            (20.0, "hist_games_l20"))
        self.assertEqual(
            cd.history_depth_for({"hmm_evidence_games": 40.0}),
            (40.0, "hmm_evidence_games"))
        self.assertEqual(
            cd.history_depth_for({"hist_games_l3": 3.0, "hist_games_l20": 11.0}),
            (11.0, "hist_games_l20"))
        self.assertEqual(
            cd.history_depth_for({"hist_games_l3": 3.0, "hist_games_l8": 8.0}),
            (8.0, "hist_games_max"))
        self.assertEqual(cd.history_depth_for({}), (None, None))

    def test_overtime_flags(self):
        payload = load_fixture("cases.json")
        by_label = {item["label"]: item for item in payload["cases"]}
        mid = by_label["mid_lead_high_uncertainty_medium_history"]
        flags = cd.overtime_flags(mid["case"], mid["features"],
                                  base_minutes=[30.0, 46.0])
        self.assertTrue(flags["overtimeTrigger"])
        self.assertTrue(flags["originKnownOtTendency"])
        self.assertFalse(flags["baseMinutesAbove48"])
        flags = cd.overtime_flags(
            {"overtimeTrigger": False},
            {"quarter_ot_game_rate": 0.0, "quarter_ot_minutes_mean": 0.0},
            base_minutes=[30.0, 50.5])
        self.assertTrue(flags["baseMinutesAbove48"])
        self.assertEqual(flags["baseMinutesMax"], 50.5)
        self.assertFalse(flags["originKnownOtTendency"])

    def test_base_draw_diagnostics(self):
        diag = cd.base_draw_diagnostics([2.0, 3.0, 4.0])
        self.assertEqual(diag["baseMin"], 2.0)
        self.assertEqual(diag["baseMax"], 4.0)
        self.assertFalse(diag["zeroDispersion"])
        self.assertEqual(diag["baseLowerBoundDraws"], 0)
        self.assertEqual(diag["baseUpperBoundDraws"], 0)
        diag = cd.base_draw_diagnostics([10.0] * 6)
        self.assertTrue(diag["zeroDispersion"])
        diag = cd.base_draw_diagnostics([0.5, 58.0, 50.0, 49.0])
        self.assertEqual(diag["baseLowerBoundDraws"], 1)
        self.assertEqual(diag["baseUpperBoundDraws"], 1)
        self.assertEqual(diag["baseAbove48Draws"], 3)


class TransformTests(unittest.TestCase):
    def test_task2_parity_and_golden_transform(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        golden = payload["cases"]["task2_default_1p5"]
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 1.5, seed=payload["seed"],
            base_scores=base_scores)
        # Golden fixture output (deterministic).
        self.assertEqual(result["center"], golden["center"])
        self.assertEqual(result["baseMedian"], golden["baseMedian"])
        self.assertEqual(result["newMedian"], golden["newMedian"])
        self.assertEqual(result["medianShift"], golden["medianShift"])
        self.assertEqual(result["baseMin"], golden["baseMin"])
        self.assertEqual(result["baseMax"], golden["baseMax"])
        self.assertEqual(result["newMin"], golden["newMin"])
        self.assertEqual(result["newMax"], golden["newMax"])
        self.assertEqual(result["lowerBoundDraws"], golden["lowerBoundDraws"])
        self.assertEqual(result["upperBoundDraws"], golden["upperBoundDraws"])
        self.assertEqual(result["lowerClippedDraws"], golden["lowerClippedDraws"])
        self.assertEqual(result["upperClippedDraws"], golden["upperClippedDraws"])
        self.assertEqual(result["resimulated"], golden["resimulated"])
        self.assertEqual(result["drawCount"], oe.DRAW_COUNT)
        np.testing.assert_allclose(result["minutes"], golden["minutes"],
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(result["scores"], golden["scores"],
                                   rtol=0, atol=1e-12)
        for produced, wanted in zip(result["lines"], golden["lines"]):
            self.assertEqual(set(produced), set(wanted))
            for key, value in wanted.items():
                if key == "min":
                    self.assertAlmostEqual(produced[key], value, places=12)
                else:
                    self.assertEqual(produced[key], value)
        # Exact Task 2 parity: the copied re-simulation must reproduce
        # online_role_eval.dispersion_lines bit-for-bit.
        task2_lines, task2_minutes, task2_scores = oe.dispersion_lines(
            base_lines, base_minutes, profile, 1.5, seed=payload["seed"])
        np.testing.assert_array_equal(result["minutes"], task2_minutes)
        np.testing.assert_array_equal(result["scores"], task2_scores)
        self.assertEqual(result["lines"], task2_lines)

    def test_factor_one_is_identity(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        result = cd.transform_draws(base_lines, base_minutes, profile, 1.0,
                                    seed=payload["seed"],
                                    base_scores=base_scores)
        self.assertFalse(result["resimulated"])
        np.testing.assert_array_equal(result["minutes"], base_minutes)
        np.testing.assert_array_equal(result["scores"], base_scores)
        self.assertEqual(result["lines"], base_lines)
        self.assertEqual(result["medianShift"], 0.0)
        self.assertEqual(result["lowerBoundDraws"], 0)
        self.assertEqual(result["upperBoundDraws"], 0)
        # Task 2 also returns base draws unchanged for d == 1.
        t2_lines, t2_minutes, t2_scores = oe.dispersion_lines(
            base_lines, base_minutes, profile, 1.0, seed=payload["seed"])
        self.assertEqual(result["lines"], t2_lines)
        np.testing.assert_array_equal(result["minutes"], t2_minutes)

    def test_narrow_transform_preserves_center(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        golden = payload["cases"]["narrow_0p6"]
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 0.6, seed=payload["seed"],
            base_scores=base_scores)
        self.assertEqual(result["medianShift"], 0.0)
        self.assertEqual(result["newMedian"], golden["newMedian"])
        self.assertEqual(result["lowerBoundDraws"], 0)
        self.assertEqual(result["upperBoundDraws"], 0)
        self.assertAlmostEqual(result["newMin"], golden["newMin"], places=12)
        self.assertAlmostEqual(result["newMax"], golden["newMax"], places=12)
        self.assertLess(result["newMax"] - result["newMin"],
                        result["baseMax"] - result["baseMin"])

    def test_custom_exposure_bounds_and_lower_bound(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        golden = payload["cases"]["custom_bounds_2p0"]
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 2.0, seed=payload["seed"],
            bounds=(0.0, 60.0), base_scores=base_scores)
        self.assertEqual(result["bounds"], [0.0, 60.0])
        self.assertEqual(result["newMin"], golden["newMin"])
        self.assertEqual(result["newMax"], golden["newMax"])
        self.assertEqual(result["newMin"], 0.0)
        self.assertEqual(result["newMax"], 60.0)
        self.assertEqual(result["lowerBoundDraws"], golden["lowerBoundDraws"])
        self.assertEqual(result["upperBoundDraws"], golden["upperBoundDraws"])
        self.assertGreater(result["lowerBoundDraws"], 0)
        self.assertGreater(result["upperBoundDraws"], 0)
        # Task 2 form floors at 0.5 rather than 0.0.
        default = cd.transform_draws(
            base_lines, base_minutes, profile, 2.0, seed=payload["seed"],
            base_scores=base_scores)
        self.assertEqual(default["newMin"], 0.5)
        self.assertGreater(default["lowerBoundDraws"], 0)
        self.assertGreaterEqual(default["lowerBoundDraws"],
                                result["lowerBoundDraws"])
        # All draws stay inside both bounds.
        self.assertTrue(np.all(result["minutes"] >= 0.0))
        self.assertTrue(np.all(result["minutes"] <= 60.0))

    def test_zero_dispersion_is_stable(self):
        payload, _base_lines, _base_minutes, _base_scores, profile = transform_fixture()
        base_minutes = np.full(oe.DRAW_COUNT, 10.0)
        base_lines = [
            {"fgm": 3, "fga": 7, "fg3m": 1, "fg3a": 3, "ftm": 2, "fta": 2,
             "oreb": 0, "dreb": 2, "ast": 1, "stl": 0, "blk": 0, "tov": 1,
             "pf": 1, "tf": 0, "ff": 0, "pts": 9, "min": 10.0}
            for _ in range(oe.DRAW_COUNT)
        ]
        base_scores = oe.fast_score_lines(base_lines, oe.PRIMARY_WEIGHTS)
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 2.0, seed=7,
            base_scores=base_scores)
        self.assertTrue(result["zeroDispersion"])
        self.assertEqual(result["baseRange"], 0.0)
        self.assertEqual(result["medianShift"], 0.0)
        np.testing.assert_array_equal(result["minutes"], base_minutes)
        self.assertEqual(result["newMin"], 10.0)
        self.assertEqual(result["newMax"], 10.0)
        self.assertEqual(result["lowerBoundDraws"], 0)
        self.assertEqual(result["upperBoundDraws"], 0)
        # Zero-dispersion guard: d cannot move exposure, so the transform is
        # an identity and does not inject fresh score noise.
        self.assertFalse(result["resimulated"])
        self.assertTrue(result["zeroDispersionIdentity"])
        np.testing.assert_array_equal(result["scores"], base_scores)
        self.assertEqual(result["lines"], base_lines)
        self.assertTrue(np.all(np.isfinite(result["scores"])))
        check = cd.verify_rescoring(result["lines"], result["scores"])
        self.assertTrue(check["withinTolerance"])

    def test_explicit_center_and_post_bound_median_shift(self):
        profile = {"rates": np.zeros((5, 3)), "conversion": np.zeros((5, 3)),
                   "countParameters": {}}
        base_minutes = np.asarray([10.0, 10.0, 10.0, 30.0, 30.0])
        base_lines = [
            {"fgm": 1, "fga": 2, "fg3m": 0, "fg3a": 0, "ftm": 1, "fta": 1,
             "oreb": 0, "dreb": 1, "ast": 0, "stl": 0, "blk": 0, "tov": 0,
             "pf": 0, "tf": 0, "ff": 0, "pts": 3, "min": float(m)}
            for m in base_minutes
        ]
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 2.0, seed=11,
            bounds=(0.5, 58.0), center=20.0)
        self.assertEqual(result["center"], 20.0)
        self.assertEqual(result["baseMedian"], 10.0)
        # Raw values: 0, 0, 0, 40, 40 -> clipped to 0.5, 0.5, 0.5, 40, 40.
        self.assertEqual(result["center"], 20.0)
        np.testing.assert_allclose(result["minutes"],
                                   [0.5, 0.5, 0.5, 40.0, 40.0])
        self.assertEqual(result["lowerBoundDraws"], 3)
        self.assertEqual(result["lowerClippedDraws"], 3)
        self.assertEqual(result["newMedian"], 0.5)
        self.assertAlmostEqual(result["medianShift"], -9.5)
        self.assertAlmostEqual(result["absMedianShift"], 9.5)

    def test_invalid_inputs_rejected(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        with self.assertRaises(ValueError):
            cd.transform_draws(base_lines, base_minutes, profile, 1.5,
                               seed=1, bounds=(58.0, 0.5))
        with self.assertRaises(ValueError):
            cd.transform_draws(base_lines, base_minutes, profile, -1.0, seed=1)
        with self.assertRaises(ValueError):
            cd.transform_draws(base_lines, base_minutes, profile, float("nan"),
                               seed=1)

    def test_vector_count_parameter_branch_matches_task2(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        vector_profile = copy.deepcopy(profile)
        vector_profile["countParameters"]["oreb"] = (
            np.asarray([2.0, 2.0, 2.0, 2.0, 2.0]),
            np.asarray([40.0, 40.0, 40.0, 40.0, 40.0]))
        vector_profile["countParameters"]["dreb"] = (
            np.asarray([3.0, 3.0, 3.0, 3.0, 3.0]),
            np.asarray([14.0, 14.0, 14.0, 14.0, 14.0]))
        result = cd.transform_draws(base_lines, base_minutes, vector_profile,
                                    1.5, seed=payload["seed"],
                                    base_scores=base_scores)
        t2_lines, t2_minutes, t2_scores = oe.dispersion_lines(
            base_lines, base_minutes, vector_profile, 1.5,
            seed=payload["seed"])
        np.testing.assert_array_equal(result["scores"], t2_scores)
        np.testing.assert_array_equal(result["minutes"], t2_minutes)
        self.assertEqual(result["lines"], t2_lines)


class RescoringTests(unittest.TestCase):
    def test_coherent_lines_and_exact_rescoring(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 1.5, seed=payload["seed"],
            base_scores=base_scores)
        golden = payload["cases"]["task2_default_1p5"]
        self.assertEqual(golden["rescoreMaxAbsDiff"], 0.0)
        # Every transformed line validates through the canonical scoring line
        # contract and rescores to the exact released-score value.
        for line in result["lines"]:
            counts = {key: value for key, value in line.items() if key != "min"}
            sl.validate_scoring_line(counts, require_complete=True)
            self.assertEqual(counts["pts"],
                             2 * (counts["fgm"] - counts["fg3m"])
                             + 3 * counts["fg3m"] + counts["ftm"])
            self.assertLessEqual(counts["fgm"], counts["fga"])
            self.assertLessEqual(counts["fg3m"], counts["fg3a"])
            self.assertLessEqual(counts["fg3m"], counts["fgm"])
            self.assertEqual(line["min"], round(float(line["min"]), 3))
        rescued = cd.rescore_lines(result["lines"])
        np.testing.assert_allclose(rescued, result["scores"], rtol=0, atol=1e-9)
        check = cd.verify_rescoring(result["lines"], result["scores"])
        self.assertEqual(check["checkedDraws"], oe.DRAW_COUNT)
        self.assertEqual(check["invalidLines"], 0)
        self.assertEqual(check["outOfBoundsMinutes"], 0)
        self.assertEqual(check["maxAbsDiff"], 0.0)
        self.assertTrue(check["withinTolerance"])
        # Base raw draws also validate exactly.
        raw_check = cd.verify_rescoring(base_lines, base_scores)
        self.assertTrue(raw_check["withinTolerance"])
        self.assertEqual(raw_check["maxAbsDiff"], 0.0)

    def test_counts_track_transformed_exposure(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 1.6, seed=payload["seed"],
            base_scores=base_scores)
        fga = np.asarray([line["fga"] for line in result["lines"]], dtype=float)
        minutes = np.asarray(result["minutes"], dtype=float)
        self.assertGreater(np.corrcoef(fga, minutes)[0, 1], 0.7)
        # Wider exposure -> wider opportunity distribution than the base arm.
        base_fga = np.asarray([line["fga"] for line in base_lines], dtype=float)
        self.assertGreater(fga.mean(), base_fga.mean() * 0.8)

    def test_corrupt_line_and_mismatch_detected(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 1.5, seed=payload["seed"],
            base_scores=base_scores)
        lines = [dict(line) for line in result["lines"]]
        lines[0]["fgm"] = lines[0]["fga"] + 1
        check = cd.verify_rescoring(lines, result["scores"])
        self.assertGreaterEqual(check["invalidLines"], 1)
        self.assertFalse(check["withinTolerance"])
        self.assertTrue(check["failures"])
        with self.assertRaises(ValueError):
            cd.verify_rescoring(result["lines"], result["scores"][:-1])
        # A coherent line with a wrong claimed score is caught by tolerance.
        wrong = np.asarray(result["scores"], dtype=float) + 1.0
        check = cd.verify_rescoring(result["lines"], wrong)
        self.assertEqual(check["invalidLines"], 0)
        self.assertAlmostEqual(check["maxAbsDiff"], 1.0, places=9)
        self.assertFalse(check["withinTolerance"])


class FitTests(unittest.TestCase):
    def test_example_fit_golden_and_shrinkage(self):
        payload, records = fit_records()
        expected = payload["expected"]
        d_grid = np.asarray(expected["dGrid"], dtype=np.float64)
        params = cd.fit_dispersion(
            records, d_grid=d_grid, fold_split_date=expected["foldSplitDate"],
            cell_field="cell")
        self.assertEqual(params["pooledFactor"], expected["pooledFactor"])
        self.assertEqual(params["pooledFactor"], 1.45)
        self.assertEqual(params["pooledFactorFoldA"], 1.45)
        self.assertEqual(params["pooledFactorFoldB"], 1.45)
        self.assertEqual(params["selectedShrinkageK"], 10.0)
        # Zero-dispersion record excluded from learning.
        self.assertEqual(params["fit"]["allCases"], 21)
        self.assertEqual(params["fit"]["learningCases"], 20)
        self.assertEqual(params["fit"]["zeroDispersionExcluded"], 1)
        self.assertEqual(params["fit"]["foldA"]["cases"], 10)
        self.assertEqual(params["fit"]["foldB"]["cases"], 10)
        # Out-of-fold selection: k=10 minimises the fold-B objective and beats
        # both raw-cell (k=0) and near-full pooling.
        selection = params["oof"]["shrinkageSelection"]
        self.assertEqual([row["k"] for row in selection],
                         list(cd.DEFAULT_SHRINKAGE_GRID))
        best = min(selection, key=lambda row: (row["objective"], row["meanBrier"]))
        self.assertEqual(best["k"], 10.0)
        raw = next(row for row in selection if row["k"] == 0.0)
        pooled = params["oof"]["pooledFoldA"]
        self.assertLess(best["objective"], raw["objective"])
        self.assertLess(best["objective"], pooled["objective"])
        # Sparse/unsupported cell falls back to pooled in fold B OOF.
        self.assertEqual(params["oof"]["selected"]["fallbackCases"], 1)
        # Per-cell factors are shrunk toward the pooled factor with weight
        # n / (n + k), where n is the cell's distinct-outcome count.
        for cell, row in params["cellFactors"].items():
            n = row["nOutcomes"]
            weight = n / (n + params["selectedShrinkageK"])
            self.assertAlmostEqual(row["shrinkWeight"], weight, places=12)
            target = weight * row["rawFactor"] + (1.0 - weight) * params["pooledFactor"]
            self.assertAlmostEqual(row["factor"], target, places=12)
            self.assertGreaterEqual(row["factor"],
                                    min(row["rawFactor"], params["pooledFactor"]) - 1e-12)
            self.assertLessEqual(row["factor"],
                                 max(row["rawFactor"], params["pooledFactor"]) + 1e-12)
        near = params["cellFactors"]["near|low|deep"]
        self.assertEqual(near["nOutcomes"], 12)
        self.assertEqual(near["rawFactor"], 1.6)
        self.assertAlmostEqual(near["factor"], 1.5318181818181817, places=9)
        far = params["cellFactors"]["far|high|thin"]
        self.assertEqual(far["rawFactor"], 1.2)
        self.assertAlmostEqual(far["factor"], 1.3388888888888888, places=9)
        self.assertAlmostEqual(near["shrinkWeight"], 12.0 / 22.0, places=12)
        self.assertAlmostEqual(far["shrinkWeight"], 8.0 / 18.0, places=12)

    def test_rest_gap_sensitivity_fit(self):
        payload, records = fit_records()
        expected = payload["expected"]
        d_grid = np.asarray(expected["dGrid"], dtype=np.float64)
        rest = cd.fit_dispersion(
            records, d_grid=d_grid, fold_split_date=expected["foldSplitDate"],
            cell_field="restCell")
        self.assertEqual(rest["pooledFactor"], expected["restGap"]["pooledFactor"])
        self.assertEqual(rest["selectedShrinkageK"],
                         expected["restGap"]["selectedShrinkageK"])
        self.assertEqual(set(rest["cellFactors"]),
                         {"short|low|deep", "long|high|thin", "medium|mid|medium"})
        self.assertAlmostEqual(
            rest["cellFactors"]["short|low|deep"]["factor"],
            expected["restGap"]["cellFactors"]["short|low|deep"]["factor"],
            places=12)

    def test_fit_is_deterministic(self):
        payload, records = fit_records()
        d_grid = np.asarray(payload["expected"]["dGrid"], dtype=np.float64)
        first = cd.fit_dispersion(records, d_grid=d_grid,
                                  fold_split_date="2026-03-24", cell_field="cell")
        second = cd.fit_dispersion(records, d_grid=d_grid,
                                   fold_split_date="2026-03-24", cell_field="cell")
        self.assertEqual(first["pooledFactor"], second["pooledFactor"])
        self.assertEqual(first["selectedShrinkageK"], second["selectedShrinkageK"])
        self.assertEqual(first["cellFactors"], second["cellFactors"])
        self.assertEqual(first["oof"]["shrinkageSelection"],
                         second["oof"]["shrinkageSelection"])

    def test_fit_rejects_empty_fold(self):
        payload, records = fit_records()
        d_grid = np.asarray(payload["expected"]["dGrid"], dtype=np.float64)
        with self.assertRaises(ValueError):
            cd.fit_dispersion(records, d_grid=d_grid,
                              fold_split_date="2030-01-01", cell_field="cell")

    def test_fit_grid_for_case(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        actual_fpts, actual_minutes = 31.0, 27.0
        grid = cd.fit_grid_for_case(
            base_lines, base_minutes, profile, actual_fpts, actual_minutes,
            seed=payload["seed"], d_grid=(1.0, 1.5, 2.0),
            base_scores=base_scores)
        self.assertEqual(set(grid), {"fptsCrps", "minutesCrps", "meanBrier"})
        for values in grid.values():
            self.assertEqual(len(values), 3)
        raw = cd.fit_metrics_for_draws(base_scores, base_minutes,
                                       actual_fpts, actual_minutes)
        for name in raw:
            self.assertAlmostEqual(grid[name][0], raw[name], places=12)
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 1.5, seed=payload["seed"],
            base_scores=base_scores)
        expected = cd.fit_metrics_for_draws(
            result["scores"], result["minutes"], actual_fpts, actual_minutes)
        for name in expected:
            self.assertAlmostEqual(grid[name][1], expected[name], places=12)


class FactorLookupTests(unittest.TestCase):
    def setUp(self):
        payload, records = fit_records()
        expected = payload["expected"]
        d_grid = np.asarray(expected["dGrid"], dtype=np.float64)
        self.primary = cd.fit_dispersion(
            records, d_grid=d_grid, fold_split_date="2026-03-24",
            cell_field="cell")
        self.rest = cd.fit_dispersion(
            records, d_grid=d_grid, fold_split_date="2026-03-24",
            cell_field="restCell")
        self.strata = {
            item["label"]: cd.strata_for(item["case"], item["features"])
            for item in load_fixture("cases.json")["cases"]
        }

    def test_variants_and_fallback(self):
        near = self.strata["near_tip_low_uncertainty_deep_history"]
        self.assertEqual(
            cd.factor_for_strata(self.primary, near, variant="raw")["factor"], 1.0)
        self.assertEqual(
            cd.factor_for_strata(self.primary, near, variant="pooled")["factor"],
            1.45)
        self.assertEqual(
            cd.factor_for_strata(self.primary, near,
                                 variant="task2_fixed")["factor"], 1.5)
        partial = cd.factor_for_strata(self.primary, near,
                                       variant="partially_pooled")
        self.assertEqual(partial["source"], "cell")
        self.assertEqual(partial["cell"], "near|low|deep")
        self.assertAlmostEqual(partial["factor"], 1.5318181818181817, places=9)
        self.assertAlmostEqual(partial["shrinkWeight"], 12.0 / 22.0, places=12)
        # Unsupported cell -> pooled transform, explicitly labelled fallback.
        far = self.strata["far_lead_mid_uncertainty_thin_history"]
        fallback = cd.factor_for_strata(self.primary, far,
                                        variant="partially_pooled")
        self.assertEqual(fallback["source"], "pooled_fallback")
        self.assertEqual(fallback["factor"], 1.45)
        self.assertEqual(fallback["cell"], "far|mid|thin")
        # Missing role features -> no cell -> pooled fallback.
        missing = self.strata["missing_role_features_pooled_fallback"]
        self.assertIsNone(missing["cell"])
        fallback = cd.factor_for_strata(self.primary, missing,
                                        variant="partially_pooled")
        self.assertEqual(fallback["source"], "pooled_fallback")
        self.assertEqual(fallback["factor"], 1.45)
        with self.assertRaises(ValueError):
            cd.factor_for_strata(self.primary, near, variant="unknown")

    def test_rest_gap_variant_uses_rest_cell(self):
        returning = self.strata["near_tip_long_rest_gap_return"]
        lead_based = cd.factor_for_strata(self.primary, returning,
                                          variant="partially_pooled")
        rest_based = cd.factor_for_strata(self.rest, returning,
                                          variant="partially_pooled_rest_gap")
        self.assertEqual(lead_based["cell"], "near|low|deep")
        self.assertEqual(rest_based["cell"], "long|low|deep")
        # The synthetic fit only has short|low|deep and long|high|thin, so the
        # returning case's lead cell is supported while its rest cell falls
        # back to pooled in the rest-gap sensitivity fit.
        self.assertEqual(lead_based["source"], "cell")
        self.assertEqual(rest_based["source"], "pooled_fallback")
        self.assertEqual(rest_based["factor"], 1.45)
        # A far-lead long-rest case matches the rest-gap fit cell.
        far_thin = self.strata["far_lead_mid_uncertainty_thin_history"]
        rest_cell = cd.factor_for_strata(self.rest, far_thin,
                                         variant="partially_pooled_rest_gap")
        self.assertEqual(rest_cell["cell"], "long|mid|thin")
        self.assertEqual(rest_cell["source"], "pooled_fallback")


class MetricsAndAuditTests(unittest.TestCase):
    def test_metric_parity_with_shared_formulas(self):
        payload, base_lines, base_minutes, base_scores, profile = transform_fixture()
        result = cd.transform_draws(
            base_lines, base_minutes, profile, 1.5, seed=payload["seed"],
            base_scores=base_scores)
        scores = result["scores"]
        minutes = result["minutes"]
        actual_fpts, actual_minutes = 31.0, 27.0
        metrics = cd.full_metrics_for_draws(scores, minutes, actual_fpts,
                                            actual_minutes)
        ref_f = pe.fpts_flat_metrics(scores[None, :], np.asarray([actual_fpts]))
        ref_m = pe.minutes_flat_metrics(minutes[None, :], np.asarray([actual_minutes]))
        for name, values in ref_f.items():
            self.assertAlmostEqual(metrics[name], float(values[0]), places=12,
                                   msg=name)
        for name, values in ref_m.items():
            self.assertAlmostEqual(metrics[name], float(values[0]), places=12,
                                   msg=name)
        # Tail calibration indicators match direct quantile comparisons.
        q10, q90, q05, q95 = np.quantile(scores, [0.10, 0.90, 0.05, 0.95])
        self.assertEqual(metrics["fptsBelow10"], float(actual_fpts < q10))
        self.assertEqual(metrics["fptsAbove90"], float(actual_fpts > q90))
        self.assertEqual(metrics["fptsBelow05"], float(actual_fpts < q05))
        self.assertEqual(metrics["fptsAbove95"], float(actual_fpts > q95))
        mq10, mq90 = np.quantile(minutes, [0.10, 0.90])
        self.assertEqual(metrics["minutesBelow10"], float(actual_minutes < mq10))
        self.assertEqual(metrics["minutesAbove90"], float(actual_minutes > mq90))
        self.assertGreaterEqual(metrics["fptsWidth80"], metrics["fptsWidth50"])
        self.assertGreaterEqual(metrics["minutesWidth80"], metrics["minutesWidth50"])

    def test_aggregation_and_variant_diagnostics(self):
        rows = [
            {"fptsCrps": 3.0, "minutesCrps": 4.0, "meanBrier": 0.10},
            {"fptsCrps": 5.0, "minutesCrps": 6.0, "meanBrier": 0.12},
            {"fptsCrps": 7.0, "minutesCrps": 8.0, "meanBrier": 0.14},
        ]
        agg = cd.aggregate_metrics(rows, [0.5, 0.3, 0.2],
                                   names=["fptsCrps", "minutesCrps", "meanBrier"])
        self.assertEqual(agg["cases"], 3)
        self.assertAlmostEqual(agg["weightSum"], 1.0)
        self.assertAlmostEqual(agg["fptsCrps"], 0.5 * 3 + 0.3 * 5 + 0.2 * 7)
        self.assertAlmostEqual(agg["minutesCrps"], 0.5 * 4 + 0.3 * 6 + 0.2 * 8)
        self.assertAlmostEqual(agg["meanBrier"], 0.5 * 0.10 + 0.3 * 0.12 + 0.2 * 0.14)
        empty = cd.aggregate_metrics([], [])
        self.assertEqual(empty["cases"], 0)
        payload, base_lines, base_minutes, _scores, profile = transform_fixture()
        diags = []
        for factor in (1.5, 0.6):
            result = cd.transform_draws(base_lines, base_minutes, profile,
                                        factor, seed=payload["seed"])
            diags.append({
                "zeroDispersion": result["zeroDispersion"],
                "medianShift": result["medianShift"],
                "absMedianShift": result["absMedianShift"],
                "lowerBoundDraws": result["lowerBoundDraws"],
                "upperBoundDraws": result["upperBoundDraws"],
                "lowerClippedDraws": result["lowerClippedDraws"],
                "upperClippedDraws": result["upperClippedDraws"],
                "drawCount": result["drawCount"],
                "newMin": result["newMin"], "newMax": result["newMax"],
            })
        summary = cd.aggregate_variant_diagnostics(diags, [1.0, 1.0])
        self.assertEqual(summary["cases"], 2)
        self.assertEqual(summary["zeroDispersionCases"], 0)
        self.assertEqual(summary["lowerBoundDraws"], 6)
        self.assertEqual(summary["upperBoundDraws"], 0)
        self.assertEqual(summary["casesAnyLowerBoundDraw"], 1)
        self.assertEqual(summary["totalDraws"], 2 * oe.DRAW_COUNT)
        self.assertAlmostEqual(summary["maxAbsMedianShift"], 0.0)
        self.assertEqual(summary["maxNewMinutes"], diags[0]["newMax"])


if __name__ == "__main__":
    unittest.main()
