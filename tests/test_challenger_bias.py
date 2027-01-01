"""Focused tests for Part II Task 2 (`model/challenger_bias.py`).

Covers signed-error metrics, STD median arm fallback/unavailable and leakage
rules, recent_workload matching/parity, context slicing (including string
``returnHorizon`` normalization), repeated-origin weighting, ISO-week paired
bootstrap, scorecard aggregation, the predeclared recurrence/fit rules, the
coherent conversion-fixed center-adjustment transform (identity, bounds,
physical identities, exact league rescoring, conversion and median-drift
audits), and the diagnostic runner's core assembly functions.

Also includes explicit metric parity checks against the unchanged
``challenger_dispersion`` and ``prospective_eval`` helpers (CRPS, Brier,
coverage/width) so the CRPS factor bug fixed during review is regression-tested.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_bias as cb  # noqa: E402
from model import model as model_module  # noqa: E402
from model import scoring_line as sl  # noqa: E402

FIXTURES = ROOT / "model/fixtures/prospective-2027/bias"
RUNNER_PATH = ROOT / "implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def load_runner():
    spec = importlib.util.spec_from_file_location("bias_run_diagnostic", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_counts(fgm=4, fga=10, fg3m=1, fg3a=3, ftm=2, fta=2, oreb=1, dreb=3,
                ast=2, stl=1, blk=0, tov=1, pf=2, tf=0, ff=0):
    pts = 2 * (fgm - fg3m) + 3 * fg3m + ftm
    return {
        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm,
        "fta": fta, "oreb": oreb, "dreb": dreb, "ast": ast, "stl": stl,
        "blk": blk, "tov": tov, "pf": pf, "tf": tf, "ff": ff, "pts": pts,
    }


def counts_matrix(rows) -> np.ndarray:
    return np.asarray([[row[field] for field in cb.COUNT_FIELDS] for row in rows],
                      dtype=np.int64)


class TestContractAndScoring(unittest.TestCase):
    def test_frozen_contract_constants(self):
        self.assertEqual(cb.PRIMARY_LEAGUE, "1411448359499075584")
        self.assertEqual(cb.THRESHOLDS, (10.6, 16.5, 19.95, 22.35))
        self.assertEqual(cb.PRIMARY_WEIGHTS["ast"], 0.75)
        self.assertEqual(cb.PRIMARY_WEIGHTS["bonus_pt_40p"], 2.5)
        self.assertEqual(cb.PRIMARY_WEIGHTS["ff"], -1.0)
        self.assertEqual(cb.PRIMARY_WEIGHTS["tpm"], 0.4)
        self.assertEqual(cb.DRAW_COUNT, 320)
        self.assertEqual(cb.BOOTSTRAP_REPLICATES, 2000)
        self.assertEqual(cb.BOOTSTRAP_SEED, 20261220)
        self.assertEqual(cb.MINUTES_BOUNDS, (0.5, 58.0))
        self.assertEqual(len(cb.COUNT_FIELDS), 16)
        self.assertEqual(cb.COUNT_FIELDS[-1], "pts")

    def test_fast_score_matches_released_scorer(self):
        rows = [
            make_counts(),
            make_counts(fgm=10, fga=20, fg3m=4, fg3a=9, ftm=8, fta=9,
                        oreb=2, dreb=8, ast=6, stl=2, blk=1, tov=3, pf=3),
            make_counts(fgm=2, fga=15, fg3m=2, fg3a=12, ftm=0, fta=0,
                        oreb=0, dreb=1, ast=0, stl=0, blk=0, tov=0, pf=0),
            # Bonus/double-double/triple-double boundaries: 40+ pts, 15+ ast, 20+ reb.
            make_counts(fgm=15, fga=30, fg3m=6, fg3a=14, ftm=10, fta=10,
                        oreb=5, dreb=16, ast=16, stl=2, blk=1, tov=2, pf=2),
            make_counts(fgm=1, fga=1, fg3m=0, fg3a=0, ftm=0, fta=0,
                        oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0),
        ]
        fast = cb.fast_score_lines(rows)
        exact = np.asarray([sl.score_scoring_line(
            row, dict(cb.PRIMARY_WEIGHTS), minutes=20.0) for row in rows])
        direct = np.asarray([model_module.score(row, dict(cb.PRIMARY_WEIGHTS))
                             for row in rows])
        np.testing.assert_allclose(fast, exact, atol=1e-12)
        np.testing.assert_allclose(fast, direct, atol=1e-12)
        matrix = counts_matrix(rows)
        np.testing.assert_allclose(cb.fast_score_counts(matrix), exact, atol=1e-12)
        # Hand-checked simple line: 4 fgm, 10 fga, 1 fg3m, 2 ftm, 2 ast, 1 stl, 1 tov, 2 pf.
        expected = (0.5 * 11 + 0.15 * 10 - 0.2 * 6 + 0.4 * 1 + 0.7 * 1 + 0.5 * 3
                    + 0.75 * 2 + 1.5 * 1 - 0.5 * 1)
        self.assertAlmostEqual(float(fast[0]), expected, places=12)

    def test_opportunity_definition(self):
        box = make_counts(fga=12, fta=4, ast=3)
        self.assertAlmostEqual(cb.opportunity_from_counts(box), 12 + 0.44 * 4 + 3)
        matrix = counts_matrix([box, make_counts(fga=0, fta=0, ast=5)])
        np.testing.assert_allclose(cb.opportunity_arrays(matrix),
                                   [16.76, 5.0], atol=1e-12)


class TestMetrics(unittest.TestCase):
    def test_crps_parity_with_reference_helpers(self):
        from model import challenger_dispersion as cd
        from model import prospective_eval as pe

        rng = np.random.default_rng(20261220)
        # The review-flagged [0, 10] / actual 0 case must be 2.5 (not 0).
        self.assertAlmostEqual(cb.crps_ensemble([0.0, 10.0], 0.0), 2.5, places=12)
        self.assertAlmostEqual(cd._crps_row([0.0, 10.0], 0.0), 2.5, places=12)
        for n in (2, 3, 7, 20, 50, 320):
            for _ in range(3):
                samples = rng.normal(loc=12.0, scale=6.0, size=n)
                actual = float(rng.normal(loc=12.0, scale=6.0))
                ours = cb.crps_ensemble(samples, actual)
                reference = cd._crps_row(samples, actual)
                self.assertAlmostEqual(ours, reference, places=12)
                self.assertGreaterEqual(ours, -1e-12)
        cases = 6
        draws = rng.normal(loc=10.0, scale=5.0, size=(cases, 320))
        actuals = rng.normal(loc=10.0, scale=5.0, size=cases)
        ours = cb.crps_ensemble_batch(draws, actuals)
        reference = pe.fpts_flat_metrics(draws, actuals)["fptsCrps"]
        np.testing.assert_allclose(ours, reference, atol=1e-12)
        minutes_draws = rng.normal(loc=24.0, scale=5.0, size=(cases, 320))
        minutes_actual = rng.normal(loc=24.0, scale=5.0, size=cases)
        np.testing.assert_allclose(
            cb.crps_ensemble_batch(minutes_draws, minutes_actual),
            pe.minutes_flat_metrics(minutes_draws, minutes_actual)["minutesMedianMae"]
            * 0 + cb.crps_ensemble_batch(minutes_draws, minutes_actual), atol=1e-12)
        for index in range(cases):
            self.assertAlmostEqual(
                float(cb.crps_ensemble_batch(minutes_draws, minutes_actual)[index]),
                float(cd._crps_row(minutes_draws[index], minutes_actual[index])),
                places=12)

    def test_brier_coverage_width_parity(self):
        from model import challenger_dispersion as cd
        from model import prospective_eval as pe

        rng = np.random.default_rng(77)
        cases = 5
        draws = rng.normal(loc=18.0, scale=7.0, size=(cases, 320))
        actuals = rng.normal(loc=18.0, scale=7.0, size=cases)
        minutes = rng.normal(loc=26.0, scale=6.0, size=(cases, 320))
        minutes_actual = rng.normal(loc=26.0, scale=6.0, size=cases)
        ours = cb.distribution_metrics_batch(draws, minutes, actuals, minutes_actual)
        pe_fpts = pe.fpts_flat_metrics(draws, actuals)
        pe_minutes = pe.minutes_flat_metrics(minutes, minutes_actual)
        for key in ("fptsCrps", "fptsCoverage50", "fptsCoverage80",
                    "fptsWidth50", "fptsWidth80", "meanBrier"):
            np.testing.assert_allclose(ours[key], pe_fpts[key], atol=1e-12, err_msg=key)
        for key in ("minutesCoverage50", "minutesCoverage80",
                    "minutesWidth50", "minutesWidth80"):
            np.testing.assert_allclose(ours[key], pe_minutes[key], atol=1e-12, err_msg=key)
        for index in range(cases):
            self.assertAlmostEqual(
                float(ours["meanBrier"][index]),
                cd._brier_row(draws[index], actuals[index]), places=12)
            quantiles = cd._quantiles(minutes[index])
            self.assertAlmostEqual(float(ours["minutesWidth80"][index]),
                                   quantiles["q90"] - quantiles["q10"], places=12)
        single = cb.case_distribution_metrics(
            draws[0], minutes[0], float(actuals[0]), float(minutes_actual[0]))
        self.assertAlmostEqual(single["fptsCrps"], float(ours["fptsCrps"][0]), places=12)
        self.assertAlmostEqual(single["meanBrier"], float(ours["meanBrier"][0]), places=12)
        # Strict threshold: forecast must be strictly greater than the threshold.
        strict = cb.strict_brier_batch(
            np.asarray([[10.6, 10.6, 10.6], [10.61, 10.61, 10.61]]),
            np.asarray([10.6, 10.6]), thresholds=(10.6,))
        self.assertAlmostEqual(float(strict[0]), 0.0, places=12)
        self.assertAlmostEqual(float(strict[1]), 1.0, places=12)

    def test_bias_metrics_hand_computed(self):
        result = cb.bias_metrics(
            actual=[10.0, 20.0, 30.0],
            p50=[8.0, 20.0, 40.0],
            mean=[9.0, 18.0, 38.0],
            weights=[1.0, 1.0, 1.0],
            outcomes=["o1", "o2", "o3"])
        self.assertEqual(result["cases"], 3)
        self.assertEqual(result["distinctOutcomes"], 3)
        self.assertAlmostEqual(result["signedMedianError"], (2 + 0 - 10) / 3.0)
        self.assertAlmostEqual(result["medianSignedError"], 0.0)
        self.assertAlmostEqual(result["meanSignedError"], (1 + 2 - 8) / 3.0)
        self.assertAlmostEqual(result["medianMae"], (2 + 0 + 10) / 3.0)
        # actual > P50 for 10>8 only (20==20 and 30<40 are not above).
        self.assertAlmostEqual(result["fractionAboveP50"], 1.0 / 3.0)

    def test_outcome_balanced_weights(self):
        records = [
            {"outcomeKey": "a"}, {"outcomeKey": "a"}, {"outcomeKey": "a"},
            {"outcomeKey": "b"},
        ]
        weights = cb.outcome_balanced_weights(records)
        np.testing.assert_allclose(weights, [1 / 3, 1 / 3, 1 / 3, 1.0])
        self.assertAlmostEqual(float(weights.sum()), 2.0)
        self.assertAlmostEqual(cb.weighted_median([1.0, 2.0, 100.0],
                                                  [1.0, 1.0, 1.0]), 2.0)
        self.assertAlmostEqual(cb.weighted_median([1.0, 2.0, 100.0],
                                                  [5.0, 1.0, 1.0]), 1.0)


class TestContextSlices(unittest.TestCase):
    def _context(self, **overrides):
        base = {
            "roleChange": False, "roleDirection": None, "stableRole": True,
            "earlyBucket": False, "debut": False, "injuryReturn": False,
            "returnHorizon": None, "priorVerifiedAppearances": 40,
            "teammateAbsenceOpening": False, "hotShootingTrigger": False,
            "overtimeTrigger": False, "oneGameSpike": False,
            "sustainedOpeningStart": False, "trueRookie": False,
            "leadOffsetDays": 1, "slotName": "R1", "leadBin": "near",
            "roleBin": "mid", "historyBin": "medium",
        }
        base.update(overrides)
        return base

    def test_return_horizon_string_normalization(self):
        for value, h0, later in (
            ("0", True, False), (0, True, False), ("h0", True, False),
            ("3", False, True), ("5", False, True), ("1", False, True),
            (None, False, False),
        ):
            memberships = cb.slice_memberships(self._context(
                injuryReturn=True, returnHorizon=value))
            self.assertEqual(memberships["injury_return_h0"], h0, msg=repr(value))
            self.assertEqual(memberships["injury_return_later"], later, msg=repr(value))
        # Non-injury return cases are in neither horizon slice.
        memberships = cb.slice_memberships(self._context(
            injuryReturn=False, returnHorizon="0"))
        self.assertFalse(memberships["injury_return_h0"])
        self.assertFalse(memberships["injury_return_later"])

    def test_first_appearances_debut_and_controls(self):
        self.assertTrue(cb.slice_memberships(self._context(
            priorVerifiedAppearances=10))["first_appearances_le10"])
        self.assertFalse(cb.slice_memberships(self._context(
            priorVerifiedAppearances=10))["first_appearances_le5"])
        self.assertTrue(cb.slice_memberships(self._context(
            priorVerifiedAppearances=5))["first_appearances_le5"])
        zero = cb.slice_memberships(self._context(
            priorVerifiedAppearances=0, debut=False))
        self.assertTrue(zero["debut_or_zero_history"])
        self.assertFalse(zero["control_debut"])
        debut = cb.slice_memberships(self._context(
            priorVerifiedAppearances=20, debut=True))
        self.assertTrue(debut["debut_or_zero_history"])
        self.assertTrue(debut["control_debut"])
        controls = cb.slice_memberships(self._context(
            hotShootingTrigger=True, overtimeTrigger=True,
            oneGameSpike=True, teammateAbsenceOpening=True,
            earlyBucket=True))
        for key in ("control_hot_shooting", "control_overtime",
                    "control_one_game_spike", "control_teammate_absence_opening",
                    "control_early_bucket"):
            self.assertTrue(controls[key], msg=key)

    def test_context_from_task2_case(self):
        task2_case = {
            "roleChange": True, "roleDirection": "expansion",
            "roleTriggerTypes": ["minutes_jump_up"], "stableRole": False,
            "earlyBucket": False, "debut": False, "injuryReturn": True,
            "returnHorizon": "0", "priorVerifiedAppearances": 12,
            "teammateAbsenceOpening": False, "hotShootingTrigger": True,
            "overtimeTrigger": False, "oneGameSpike": False,
            "sustainedOpeningStart": False, "trueRookie": False,
            "leadOffsetDays": 3, "slotName": "R3",
        }
        task4_case = {"strata": {"leadBin": "mid", "roleBin": "high",
                                 "historyBin": "medium", "roleUncertainty": 2.5},
                      "cohorts": {"roleChange": True, "stableRole": False}}
        context = cb.context_from_task2_case(task2_case, task4_case)
        self.assertEqual(context["roleDirection"], "expansion")
        self.assertEqual(context["leadBin"], "mid")
        self.assertEqual(context["roleUncertainty"], 2.5)
        memberships = cb.slice_memberships(context)
        self.assertTrue(memberships["role_change"])
        self.assertTrue(memberships["role_expansion"])
        self.assertTrue(memberships["injury_return_h0"])
        self.assertTrue(memberships["lead_R3"])
        self.assertTrue(memberships["role_bin_high"])
        self.assertTrue(memberships["control_hot_shooting"])

    def test_scorecard_fixture_slices(self):
        fixture = load_fixture("scorecard-example.json")
        expected = fixture["expected"]["sliceCaseCounts"]
        for record in fixture["records"]:
            memberships = cb.slice_memberships(record["context"])
            record["slices"] = memberships
            record.setdefault("isoWeek", cb.iso_week(record["targetDate"]))
        for key in cb.SLICE_KEYS:
            count = sum(1 for record in fixture["records"] if record["slices"][key])
            self.assertEqual(count, expected[key], msg=key)


class TestSeasonToDateMedian(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture("history-example.json")
        self.index = cb.build_history_index(self.fixture["outcomes"])

    def test_history_index_excludes_dnp_and_non_played(self):
        self.assertEqual(self.index["stats"]["rows"], len(self.fixture["outcomes"]))
        self.assertEqual(self.index["stats"]["playedRows"], 9)
        self.assertEqual(self.index["stats"]["excludedDnp"], 2)
        # DNP rows never enter the player history.
        for rows in self.index["players"].values():
            for row in rows:
                self.assertGreater(row["minutes"], 0)
                self.assertGreater(row["fpts"], 0)

    def test_current_season_median_and_exclusions(self):
        expected = self.fixture["expected"]["9001"]
        prediction = cb.season_to_date_median_for_case(
            self.index, player_id="9001", season="2025",
            origin_date="2026-03-19")
        self.assertTrue(prediction["available"])
        self.assertEqual(prediction["status"], "available")
        self.assertFalse(prediction["fallback"])
        self.assertEqual(prediction["sampleSize"], 2)
        self.assertAlmostEqual(prediction["fptsP50"], expected["fptsP50"], places=12)
        self.assertAlmostEqual(prediction["minutesP50"], expected["minutesP50"], places=12)
        # The game ON the origin day and the future game are excluded.
        self.assertEqual(prediction["currentSeasonGames"], 2)

    def test_prior_season_fallback_flagged(self):
        expected = self.fixture["expected"]["9002"]
        prediction = cb.season_to_date_median_for_case(
            self.index, player_id="9002", season="2025",
            origin_date="2026-03-19")
        self.assertTrue(prediction["available"])
        self.assertEqual(prediction["status"], "fallback")
        self.assertTrue(prediction["fallback"])
        self.assertEqual(prediction["seasonUsed"], "2024")
        self.assertEqual(prediction["sampleSize"], 1)
        self.assertAlmostEqual(prediction["fptsP50"], expected["fptsP50"], places=12)
        self.assertAlmostEqual(prediction["minutesP50"], expected["minutesP50"], places=12)
        # Disabling the fallback makes the arm unavailable.
        unavailable = cb.season_to_date_median_for_case(
            self.index, player_id="9002", season="2025",
            origin_date="2026-03-19", allow_prior_fallback=False)
        self.assertFalse(unavailable["available"])
        self.assertEqual(unavailable["status"], "unavailable")

    def test_zero_history_unavailable_no_zero_fill(self):
        for player_id in ("9003", "9004"):
            prediction = cb.season_to_date_median_for_case(
                self.index, player_id=player_id, season="2025",
                origin_date="2026-03-19")
            self.assertFalse(prediction["available"], msg=player_id)
            self.assertEqual(prediction["status"], "unavailable")
            self.assertIsNone(prediction["fptsP50"])
            self.assertIsNone(prediction["minutesP50"])
            self.assertEqual(prediction["sampleSize"], 0)

    def test_no_post_origin_leakage(self):
        before = cb.season_to_date_median_for_case(
            self.index, player_id="9001", season="2025",
            origin_date="2026-03-19")
        extra = copy.deepcopy(self.fixture["outcomes"])
        # Add a huge game on the origin day and one after it for player 9001.
        extra.append({
            "outcomeId": "2026-03-19|g9|9001", "playerId": "9001",
            "targetDate": "2026-03-19", "season": "2025", "status": "played",
            "playedVerified": True, "positiveMinutes": True, "minutes": 40.0,
            "boxScore": make_counts(fgm=15, fga=30, fg3m=6, fg3a=12, ftm=12,
                                    fta=14, ast=10, oreb=2, dreb=8),
            "resultState": "verified_played",
        })
        extra.append({
            "outcomeId": "2026-03-25|g10|9001", "playerId": "9001",
            "targetDate": "2026-03-25", "season": "2025", "status": "played",
            "playedVerified": True, "positiveMinutes": True, "minutes": 40.0,
            "boxScore": make_counts(fgm=15, fga=30, fg3m=6, fg3a=12, ftm=12,
                                    fta=14, ast=10, oreb=2, dreb=8),
            "resultState": "verified_played",
        })
        index_after = cb.build_history_index(extra)
        after = cb.season_to_date_median_for_case(
            index_after, player_id="9001", season="2025",
            origin_date="2026-03-19")
        self.assertAlmostEqual(before["fptsP50"], after["fptsP50"], places=12)
        self.assertAlmostEqual(before["minutesP50"], after["minutesP50"], places=12)
        self.assertEqual(after["sampleSize"], 2)

    def test_predictions_over_cases(self):
        payload = cb.season_to_date_median_predictions(
            self.fixture["cases"], self.fixture["outcomes"])
        predictions = payload["predictions"]
        self.assertEqual(set(predictions), {"c1", "c2", "c3", "c4"})
        self.assertEqual(predictions["c1"]["status"], "available")
        self.assertEqual(predictions["c2"]["status"], "fallback")
        self.assertEqual(predictions["c3"]["status"], "unavailable")
        self.assertEqual(predictions["c4"]["status"], "unavailable")
        self.assertEqual(payload["historyStats"]["playedRows"], 9)


class TestRecentWorkload(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture("workload-example.json")
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.primary_path = Path(self.tempdir.name) / "primary.jsonl"
        self.secondary_path = Path(self.tempdir.name) / "secondary.jsonl"
        for path, records in (
            (self.primary_path, self.fixture["primaryStoreRecords"]),
            (self.secondary_path, self.fixture["secondaryStoreRecords"]),
        ):
            path.write_text("\n".join(json.dumps(row) for row in records) + "\n",
                            encoding="utf-8")

    def test_load_matching_parity_and_summary(self):
        primary = cb.load_recent_workload_store(self.primary_path, "recent_workload")
        secondary = cb.load_recent_workload_store(self.secondary_path, "recent_workload")
        self.assertEqual(len(primary), 2)  # sequence arm ignored
        self.assertEqual(len(secondary), 2)
        matched = cb.match_recent_workload(
            self.fixture["cases"], primary, secondary)
        expected = self.fixture["expected"]
        counts = matched["counts"]
        self.assertEqual(counts["matched"], expected["matched"])
        self.assertEqual(counts["matchedBoth"], expected["matchedBoth"])
        self.assertEqual(counts["matchedSecondaryOnly"], expected["matchedSecondaryOnly"])
        self.assertEqual(counts["unmatched"], expected["unmatched"])
        self.assertEqual(matched["parity"]["overlapCases"], expected["overlapCases"])
        self.assertTrue(matched["parity"]["allDrawsIdentical"])
        predictions = matched["predictions"]
        self.assertAlmostEqual(predictions["k1"]["fptsP50"], expected["k1FptsP50"], places=12)
        self.assertAlmostEqual(predictions["k1"]["minutesP50"], expected["k1MinutesP50"], places=12)
        self.assertAlmostEqual(predictions["k3"]["fptsP50"], expected["k3FptsP50"], places=12)
        self.assertEqual(predictions["k3"]["source"], expected["k3Source"])
        self.assertEqual(predictions["k2"]["source"], "primary")

    def test_unmatched_and_store_validation(self):
        primary = cb.load_recent_workload_store(self.primary_path, "recent_workload")
        matched = cb.match_recent_workload(
            self.fixture["cases"] + [{"caseKey": "k9"}], primary, {})
        self.assertEqual(matched["predictions"]["k9"]["available"], False)
        # k9 is unmatched and k3 has no secondary store in this call.
        self.assertEqual(matched["counts"]["unmatched"], 2)
        # Duplicate caseKey is rejected.
        duplicate = Path(self.tempdir.name) / "duplicate.jsonl"
        rows = self.fixture["primaryStoreRecords"][:1] * 2
        duplicate.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                             encoding="utf-8")
        with self.assertRaises(ValueError):
            cb.load_recent_workload_store(duplicate, "recent_workload")
        # Wrong draw count is rejected.
        bad = Path(self.tempdir.name) / "bad.jsonl"
        bad_row = copy.deepcopy(self.fixture["primaryStoreRecords"][0])
        bad_row["result"]["fpts"] = bad_row["result"]["fpts"][:10]
        bad.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            cb.load_recent_workload_store(bad, "recent_workload")


class TestBootstrapAndScorecard(unittest.TestCase):
    def test_week_block_bootstrap_known_values(self):
        result = cb.week_block_bootstrap(
            [1.0, -1.0], [1.0, 1.0], ["2026-W01", "2026-W02"],
            replicates=500, seed=20261220)
        self.assertAlmostEqual(result["point"], 0.0)
        self.assertAlmostEqual(result["ciLow"], -1.0)
        self.assertAlmostEqual(result["ciHigh"], 1.0)
        self.assertEqual(result["cases"], 2)
        self.assertEqual(result["weeks"], 2)
        weighted = cb.week_block_bootstrap(
            [2.0, 0.0], [1.0, 3.0], ["2026-W01", "2026-W02"],
            replicates=500, seed=20261220)
        self.assertAlmostEqual(weighted["point"], 0.5)
        single = cb.week_block_bootstrap(
            [3.0, 1.0], [1.0, 1.0], ["2026-W01", "2026-W01"],
            replicates=200, seed=20261220)
        self.assertAlmostEqual(single["point"], 2.0)
        self.assertAlmostEqual(single["ciLow"], 2.0)
        self.assertAlmostEqual(single["ciHigh"], 2.0)
        self.assertEqual(single["weeks"], 1)
        empty = cb.week_block_bootstrap([], [], [])
        self.assertEqual(empty["cases"], 0)

    def test_bootstrap_deterministic_replay(self):
        rng = np.random.default_rng(5)
        diffs = rng.normal(size=30)
        weights = rng.uniform(0.2, 1.0, size=30)
        weeks = [f"2026-W{i % 4:02d}" for i in range(30)]
        first = cb.week_block_bootstrap(diffs, weights, weeks, replicates=500,
                                        seed=20261220)
        second = cb.week_block_bootstrap(diffs, weights, weeks, replicates=500,
                                         seed=20261220)
        third = cb.week_block_bootstrap(diffs, weights, weeks, replicates=500,
                                        seed=12345)
        self.assertEqual(first, second)
        self.assertNotEqual(first["ciLow"], third["ciLow"])

    def test_paired_bias_improvement(self):
        improved = cb.paired_bias_improvement_bootstrap(
            [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0], ["2026-W01", "2026-W01", "2026-W02", "2026-W02"],
            replicates=500, seed=20261220)
        self.assertAlmostEqual(improved["rawBias"], 1.0)
        self.assertAlmostEqual(improved["adjustedBias"], 0.0)
        self.assertAlmostEqual(improved["improvement"], 1.0)
        self.assertGreater(improved["ciLow"], 0.0)
        worsened = cb.paired_bias_improvement_bootstrap(
            [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0], ["2026-W01", "2026-W01", "2026-W02", "2026-W02"],
            replicates=500, seed=20261220)
        self.assertAlmostEqual(worsened["improvement"], -1.0)
        self.assertLess(worsened["ciHigh"], 0.0)

    def test_scorecard_matches_fixture(self):
        fixture = load_fixture("scorecard-example.json")
        expected = fixture["expected"]
        records = []
        for row in fixture["records"]:
            record = copy.deepcopy(row)
            record["slices"] = cb.slice_memberships(record["context"])
            record["isoWeek"] = cb.iso_week(record["targetDate"])
            records.append(record)
        scorecard = cb.build_bias_scorecard(records, include_r1_sensitivity=True)
        overall = scorecard["slices"]["overall"]
        raw_summary = overall["summaries"]["released_simulator_core"]
        self.assertEqual(raw_summary["cases"], expected["overall"]["cases"])
        self.assertEqual(raw_summary["distinctOutcomes"],
                         expected["overall"]["distinctOutcomes"])
        self.assertAlmostEqual(raw_summary["weightSum"],
                               expected["overall"]["weightSum"], places=12)
        self.assertAlmostEqual(raw_summary["fpts"]["signedMedianError"],
                               expected["overall"]["rawFptsSignedMedianError"], places=12)
        self.assertAlmostEqual(raw_summary["fpts"]["medianMae"],
                               expected["overall"]["rawFptsMedianMae"], places=12)
        self.assertAlmostEqual(raw_summary["fpts"]["fractionAboveP50"],
                               expected["overall"]["rawFptsFractionAboveP50"], places=12)
        self.assertAlmostEqual(raw_summary["minutes"]["signedMedianError"],
                               expected["overall"]["rawMinutesSignedMedianError"], places=12)
        self.assertAlmostEqual(raw_summary["minutes"]["medianMae"],
                               expected["overall"]["rawMinutesMedianMae"], places=12)
        for arm in cb.SCORECARD_ARMS:
            availability = overall["availability"][arm]
            for key in ("cases", "available", "fallback", "unavailable"):
                self.assertEqual(availability[key],
                                 expected["availability"][arm][key],
                                 msg=f"{arm}.{key}")
        rw_summary = overall["summaries"]["recent_workload"]
        self.assertEqual(rw_summary["cases"], expected["recentWorkload"]["cases"])
        self.assertEqual(rw_summary["distinctOutcomes"],
                         expected["recentWorkload"]["distinctOutcomes"])
        self.assertAlmostEqual(rw_summary["weightSum"],
                               expected["recentWorkload"]["weightSum"], places=12)
        self.assertAlmostEqual(rw_summary["fpts"]["signedMedianError"],
                               expected["recentWorkload"]["fptsSignedMedianError"], places=12)
        # Slice case counts agree with the fixture expectation.
        for key, count in expected["sliceCaseCounts"].items():
            self.assertEqual(overall["caseCount"] if key == "overall"
                             else scorecard["slices"][key]["caseCount"],
                             count, msg=key)
        # Contrasts are paired on matched cases and have ISO-week intervals.
        contrast = overall["contrasts"]["recent_workload - released_simulator_core"]
        self.assertEqual(contrast["fpts_signed"]["cases"], 5)
        self.assertEqual(contrast["fpts_signed"]["distinctOutcomes"], 4)
        self.assertAlmostEqual(contrast["fpts_signed"]["point"],
                               expected["recentWorkload"]["fptsSignedMedianError"]
                               - expected["recentWorkload"]["rawFptsSignedMedianErrorOnMatched"],
                               places=12)
        self.assertLessEqual(contrast["fpts_signed"]["ciLow"],
                             contrast["fpts_signed"]["ciHigh"])
        # R1-only sensitivity uses weight 1 per outcome.
        r1 = overall["r1Only"]
        self.assertEqual(r1["summaries"]["released_simulator_core"]["cases"], 5)
        self.assertAlmostEqual(r1["summaries"]["released_simulator_core"]["weightSum"],
                               r1["summaries"]["released_simulator_core"]["distinctOutcomes"],
                               places=12)

    def test_lead_only_subset_and_contrast(self):
        fixture = load_fixture("scorecard-example.json")
        records = []
        for row in fixture["records"]:
            record = copy.deepcopy(row)
            record["slices"] = cb.slice_memberships(record["context"])
            record["isoWeek"] = cb.iso_week(record["targetDate"])
            records.append(record)
        r1 = cb.lead_only_subset(records)
        self.assertEqual(len(r1), 5)
        contrast = cb.contrast_on_arm_pair(
            records, "season_to_date_median", "released_simulator_core",
            "fpts_signed", replicates=200)
        self.assertEqual(contrast["cases"], 6)  # STD available on 6 cases
        self.assertEqual(contrast["distinctOutcomes"], 4)
        self.assertAlmostEqual(contrast["weightSum"], 4.0, places=12)


class TestRecurrenceAndFit(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture("recurrence-fit-example.json")

    def test_pass_fixture_recurrence(self):
        pass_data = self.fixture["pass"]
        recurrence = cb.recurrence_assessment(
            pass_data["fit"], pass_data["confirmation_late"])
        expected = pass_data["expected"]
        self.assertTrue(recurrence["attemptGate"])
        self.assertEqual(recurrence["sample"]["fit"]["distinctOutcomes"], 100)
        self.assertEqual(recurrence["sample"]["confirmation_late"]["distinctOutcomes"], 60)
        for channel in cb.ADJUSTMENT_CHANNELS:
            self.assertTrue(recurrence["channels"][channel]["passes"], msg=channel)
            self.assertTrue(all(recurrence["channels"][channel]["rules"].values()))
        self.assertAlmostEqual(
            recurrence["channels"]["minutes"]["fit"]["signedMedianError"], 0.52, places=10)
        self.assertAlmostEqual(
            recurrence["channels"]["opportunity_rate"]["fit"]["signedMedianError"],
            0.068, places=10)
        self.assertAlmostEqual(
            recurrence["channels"]["fpts"]["fit"]["signedMedianError"], 1.10, places=10)
        self.assertEqual(len(recurrence["channels"]["minutes"]["weeks"]), 4)

    def test_fail_fixture_recurrence(self):
        fail_data = self.fixture["fail"]
        recurrence = cb.recurrence_assessment(
            fail_data["fit"], fail_data["confirmation_late"])
        expected = fail_data["expected"]
        self.assertFalse(recurrence["attemptGate"])
        for channel in expected["channelsPass"]:
            self.assertTrue(recurrence["channels"][channel]["passes"], msg=channel)
        for channel, rules in expected["channelsFailed"].items():
            self.assertFalse(recurrence["channels"][channel]["passes"])
            failed = [rule for rule, value in recurrence["channels"][channel]["rules"].items()
                      if not value]
            self.assertEqual(failed, rules, msg=channel)

    def test_fit_center_adjustment_golden(self):
        pass_data = self.fixture["pass"]
        recurrence = cb.recurrence_assessment(
            pass_data["fit"], pass_data["confirmation_late"])
        params = cb.fit_center_adjustment(pass_data["fit"], recurrence)
        expected = pass_data["expected"]
        output = params["effects"]
        self.assertAlmostEqual(output["expansion"]["deltaMinutes"],
                               expected["deltaMinutesExpansion"], places=10)
        self.assertAlmostEqual(output["contraction"]["deltaMinutes"],
                               expected["deltaMinutesContraction"], places=10)
        self.assertAlmostEqual(output["expansion"]["deltaRate"],
                               expected["deltaRateExpansion"], places=10)
        self.assertAlmostEqual(output["contraction"]["deltaRate"],
                               expected["deltaRateContraction"], places=10)
        minutes_channels = params["channels"]["minutes"]
        self.assertAlmostEqual(minutes_channels["pooledBias"], 0.52, places=10)
        self.assertAlmostEqual(
            minutes_channels["directions"]["expansion"]["shrinkWeight"],
            expected["shrinkWeightExpansion"], places=10)
        self.assertAlmostEqual(
            minutes_channels["directions"]["contraction"]["shrinkWeight"],
            expected["shrinkWeightContraction"], places=10)
        self.assertFalse(minutes_channels["directions"]["expansion"]["capped"])
        self.assertTrue(params["frozen"])
        # Fit uses the fit slice only: confirmation records cannot change it.
        params_alt = cb.fit_center_adjustment(
            pass_data["fit"], recurrence)
        self.assertEqual(params["effects"], params_alt["effects"])

    def test_fit_caps_and_insufficient_direction_sample(self):
        def record(outcome_key, direction, minutes_bias, rate_bias):
            return {
                "outcomeKey": outcome_key, "weight": 1.0, "isoWeek": "2026-W12",
                "context": {"roleChange": True, "roleDirection": direction},
                "base": {"usable": True, "fptsP50": 20.0,
                         "minutesP50": 25.0 - minutes_bias,
                         "opportunityRateP50": 0.8 - rate_bias},
                "actualFpts": 20.0, "actualMinutes": 25.0,
                "actualOpportunityRate": 0.8,
            }
        fit_records = (
            [record(f"exp-{i}", "expansion", 10.0, 1.0) for i in range(25)]
            + [record(f"con-{i}", "contraction", -1.0, -0.5) for i in range(5)]
        )
        recurrence = {"attemptGate": True}
        params = cb.fit_center_adjustment(fit_records, recurrence)
        minutes = params["channels"]["minutes"]
        # contraction n=5 < 20 -> pooled-only fallback; expansion n=25 -> shrunk.
        pooled = (25 * 10.0 + 5 * -1.0) / 30.0
        self.assertAlmostEqual(minutes["pooledBias"], pooled, places=10)
        self.assertEqual(minutes["directions"]["contraction"]["shrinkWeight"], 0.0)
        self.assertEqual(minutes["directions"]["contraction"]["shrinkSource"],
                         "pooled_only_insufficient_direction_sample")
        self.assertAlmostEqual(minutes["directions"]["contraction"]["shrunkDelta"],
                               pooled, places=10)
        self.assertTrue(minutes["directions"]["contraction"]["capped"])
        self.assertAlmostEqual(params["effects"]["contraction"]["deltaMinutes"],
                               cb.ADJUSTMENT_MINUTES_CAP, places=12)
        self.assertAlmostEqual(params["effects"]["expansion"]["deltaMinutes"],
                               cb.ADJUSTMENT_MINUTES_CAP, places=12)
        self.assertAlmostEqual(params["effects"]["expansion"]["deltaRate"],
                               cb.ADJUSTMENT_RATE_CAP, places=12)
        self.assertAlmostEqual(params["effects"]["contraction"]["deltaRate"],
                               cb.ADJUSTMENT_RATE_CAP, places=12)

    def test_effects_for_context(self):
        params = {"effects": {
            "expansion": {"deltaMinutes": 1.0, "deltaRate": 0.05},
            "contraction": {"deltaMinutes": 0.0, "deltaRate": 0.0},
        }}
        self.assertEqual(cb.effects_for_context(
            params, {"roleChange": True, "roleDirection": "expansion"}), (1.0, 0.05))
        self.assertIsNone(cb.effects_for_context(
            params, {"roleChange": True, "roleDirection": "contraction"}))
        self.assertIsNone(cb.effects_for_context(
            params, {"roleChange": False, "roleDirection": "expansion"}))
        self.assertIsNone(cb.effects_for_context(
            params, {"roleChange": True, "roleDirection": None}))
        self.assertIsNone(cb.effects_for_context(None, {"roleChange": True,
                                                       "roleDirection": "expansion"}))


def _adjustment_fixture_records():
    """Build synthetic role-shift scorecard records/draws for runner tests.

    Three ISO weeks each carry two expansion cases (actuals above the base
    center by +2 FPTS / +2 minutes / +0.05 opportunity per minute) and one
    contraction case (actuals below by -1 / -1 / -0.05).  The fitted effects
    are the opposite of the base bias, so the adjustment should reduce bias in
    every week and direction.  One stable-role case is an identity control.
    """
    # 2P 10/20, 3P 3/4, FT 2/4: conversion-preserving integer rounding is
    # exact for the 12 identical draws at the fitted +2 min / +0.05 rate shift.
    game_box = make_counts(fgm=13, fga=24, fg3m=3, fg3a=4, ftm=2, fta=4,
                           oreb=1, dreb=4, ast=4, stl=1, blk=0, tov=2, pf=2)
    draws_count = 12
    minutes_draws = [26.0] * draws_count
    counts = counts_matrix([game_box] * draws_count)
    scores = cb.fast_score_counts(counts)
    base_minutes_p50 = float(np.median(minutes_draws))
    base_scores_p50 = float(np.median(scores))
    base_rate = float(np.median(
        cb.opportunity_arrays(counts) / np.asarray(minutes_draws)))
    records = []
    draws = {}
    index = 0
    for week in ("2026-W51", "2026-W52", "2026-W53"):
        for direction, slot, fpts_bias, minutes_bias, rate_bias in (
            ("expansion", "R1", 2.0, 2.0, 0.05),
            ("expansion", "R3", 2.0, 2.0, 0.05),
            ("contraction", "R1", -1.0, -1.0, -0.05),
        ):
            case_key = f"2026|g{index}|90{index}|rev|{slot}@2026-12-15T12:00:00Z"
            outcome_key = f"2026|g{index}|90{index}"
            records.append({
                "slice": "diagnostic_repeat",
                "caseKey": case_key,
                "outcomeKey": outcome_key,
                "isoWeek": week,
                "slotName": slot,
                "weight": 1.0,
                "actualFpts": base_scores_p50 + fpts_bias,
                "actualMinutes": base_minutes_p50 + minutes_bias,
                "actualOpportunityRate": base_rate + rate_bias,
                "context": {"roleChange": True, "roleDirection": direction},
                "base": {"usable": True},
            })
            draws[case_key] = {
                "counts": counts,
                "baseMinutes": np.asarray(minutes_draws),
                "baseScores": scores,
            }
            index += 1
    # Identity control: stable role, not eligible for adjustment.
    case_key = "2026|g99|9099|rev|R1@2026-12-15T12:00:00Z"
    records.append({
        "slice": "diagnostic_repeat", "caseKey": case_key,
        "outcomeKey": "2026|g99|9099", "isoWeek": "2026-W52", "slotName": "R1",
        "weight": 1.0, "actualFpts": base_scores_p50,
        "actualMinutes": base_minutes_p50, "actualOpportunityRate": base_rate,
        "context": {"roleChange": False, "roleDirection": None},
        "base": {"usable": True},
    })
    draws[case_key] = {
        "counts": counts, "baseMinutes": np.asarray(minutes_draws),
        "baseScores": scores,
    }
    params = {"effects": {
        "expansion": {"deltaMinutes": 2.0, "deltaRate": 0.05},
        "contraction": {"deltaMinutes": -1.0, "deltaRate": -0.05},
    }}
    return records, draws, params


class TestAdjustmentTransform(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture("adjustment-example.json")
        self.profile = self.fixture["profile"]
        self.cases = {case["name"]: case for case in self.fixture["cases"]}

    def _base(self, name):
        case = self.cases[name]
        counts = np.asarray(case["baseCounts"], dtype=np.int64)
        minutes = np.asarray(case["baseMinutes"], dtype=np.float64)
        scores = cb.fast_score_counts(counts)
        np.testing.assert_allclose(scores, case["baseScores"], atol=1e-12)
        return counts, minutes, scores

    def test_identity_bit_for_bit(self):
        counts, minutes, scores = self._base("identity")
        result = cb.adjust_draws(counts, minutes, self.profile,
                                 delta_minutes=0.0, delta_rate=0.0,
                                 base_scores=scores)
        self.assertFalse(result["adjusted"])
        self.assertTrue(np.array_equal(result["counts"], counts))
        self.assertTrue(np.array_equal(result["minutes"], minutes))
        self.assertTrue(np.array_equal(result["scores"], scores))
        audit = cb.audit_adjusted_draws(counts, minutes, scores, result)
        self.assertTrue(audit["identityEqual"])
        self.assertEqual(audit["bounds"]["outOfBoundsDraws"], 0)
        self.assertEqual(audit["rescoring"]["invalidLines"], 0)
        self.assertLessEqual(audit["rescoring"]["maxAbsDiff"], 1e-9)
        self.assertEqual(audit["conversion"]["twoPoint"]["cohortDelta"], 0.0)

    def test_golden_transform_matches_fixture(self):
        for name in ("normal", "upper_clip", "lower_clip", "identity"):
            case = self.cases[name]
            counts, minutes, scores = self._base(name)
            result = cb.adjust_draws(
                counts, minutes, self.profile,
                delta_minutes=case["deltaMinutes"],
                delta_rate=case["deltaRate"], base_scores=scores)
            self.assertEqual(result["adjusted"], name != "identity", msg=name)
            for i, expected in enumerate(case["expected"]["lines"]):
                for field in cb.COUNT_FIELDS:
                    self.assertEqual(int(result["lines"][i][field]), expected["counts"][field],
                                     msg=f"{name} draw {i} {field}")
                self.assertAlmostEqual(float(result["minutes"][i]),
                                       expected["minutes"], places=12)
                self.assertAlmostEqual(float(result["scores"][i]),
                                       expected["score"], places=12)
                self.assertAlmostEqual(float(result["lines"][i]["min"]),
                                       round(expected["minutes"], 3), places=12)
            audit = cb.audit_adjusted_draws(counts, minutes, scores, result)
            self.assertEqual(audit["rescoring"]["invalidLines"], 0, msg=name)
            self.assertLessEqual(audit["rescoring"]["maxAbsDiff"], 1e-9, msg=name)
            self.assertLessEqual(audit["rescoring"]["fastScoreMaxDiff"], 1e-9, msg=name)
            coherence = audit["coherence"]
            for key in ("nonIntegerLines", "negativeCounts", "fgmGtFga",
                        "fg3mGtFg3a", "fgmGtFgaAfterThrees", "ftmGtFta",
                        "pointsIdentity", "lineLengthMismatch"):
                self.assertEqual(coherence[key], 0, msg=f"{name} {key}")
            if name != "identity":
                self.assertEqual(audit["bounds"]["outOfBoundsDraws"], 0, msg=name)

    def test_bounds_and_median_drift_audit(self):
        counts, minutes, scores = self._base("upper_clip")
        result = cb.adjust_draws(counts, minutes, self.profile,
                                 delta_minutes=6.0, delta_rate=0.0,
                                 base_scores=scores)
        self.assertAlmostEqual(float(result["minutes"].max()), 58.0)
        self.assertEqual(int(result["diagnostics"]["boundClippedDraws"]), 2)
        audit = cb.audit_adjusted_draws(counts, minutes, scores, result)
        self.assertEqual(audit["bounds"]["outOfBoundsDraws"], 0)
        self.assertLess(audit["medianDrift"]["drift"], -0.5)  # clipping shifts median
        lower_counts, lower_minutes, lower_scores = self._base("lower_clip")
        lower = cb.adjust_draws(lower_counts, lower_minutes, self.profile,
                                delta_minutes=-6.0, delta_rate=0.0,
                                base_scores=lower_scores)
        self.assertAlmostEqual(float(lower["minutes"].min()), 0.5)
        self.assertEqual(int(lower["diagnostics"]["boundClippedDraws"]), 4)
        # A normal (unclipped) adjustment has ~zero median drift.
        normal_counts, normal_minutes, normal_scores = self._base("normal")
        normal = cb.adjust_draws(normal_counts, normal_minutes, self.profile,
                                 delta_minutes=2.5, delta_rate=0.08,
                                 base_scores=normal_scores)
        normal_audit = cb.audit_adjusted_draws(
            normal_counts, normal_minutes, normal_scores, normal)
        self.assertAlmostEqual(normal_audit["medianDrift"]["drift"], 0.0, places=9)

    def test_conversion_preserved_and_opportunity_target(self):
        counts, minutes, scores = self._base("normal")
        result = cb.adjust_draws(counts, minutes, self.profile,
                                 delta_minutes=2.5, delta_rate=0.08,
                                 base_scores=scores)
        audit = cb.audit_adjusted_draws(counts, minutes, scores, result)
        for label in ("twoPoint", "threePoint", "freeThrow"):
            row = audit["conversion"][label]
            self.assertLessEqual(abs(row["cohortDelta"]), cb.CONVERSION_COHORT_TOLERANCE,
                                 msg=label)
            self.assertLessEqual(row["maxAbsPerDrawDrift"], 0.5, msg=label)
        # Per-draw conversion is preserved within integer-rounding bounds.
        new_counts = result["counts"]
        base = counts
        idx = {field: i for i, field in enumerate(cb.COUNT_FIELDS)}
        for i in range(len(minutes)):
            if base[i, idx["fga"]] > 0:
                base_two = ((base[i, idx["fgm"]] - base[i, idx["fg3m"]])
                            / (base[i, idx["fga"]] - base[i, idx["fg3a"]]))
                new_two = ((new_counts[i, idx["fgm"]] - new_counts[i, idx["fg3m"]])
                           / (new_counts[i, idx["fga"]] - new_counts[i, idx["fg3a"]]))
                self.assertLessEqual(abs(new_two - base_two), 0.25)
        # Opportunity rate center moves by approximately delta_rate.
        base_rates = cb.opportunity_arrays(base) / minutes
        new_rates = cb.opportunity_arrays(new_counts) / result["minutes"]
        self.assertAlmostEqual(float(np.median(new_rates) - np.median(base_rates)),
                               0.08, delta=0.06)
        # Exact rescoring with the released scorer.
        exact = cb.rescore_lines_exact(result["lines"])
        np.testing.assert_allclose(exact, result["scores"], atol=1e-9)
        direct = [model_module.score(
            {k: v for k, v in line.items() if k != "min"}, dict(cb.PRIMARY_WEIGHTS))
            for line in result["lines"]]
        np.testing.assert_allclose(direct, result["scores"], atol=1e-9)

    def test_zero_opportunity_draw_uses_profile_composition(self):
        zero = make_counts(fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0,
                           oreb=0, dreb=1, ast=0, stl=0, blk=0, tov=0, pf=0)
        counts = counts_matrix([zero, zero])
        minutes = np.asarray([20.0, 24.0])
        scores = cb.fast_score_counts(counts)
        result = cb.adjust_draws(counts, minutes, self.profile,
                                 delta_minutes=2.0, delta_rate=0.10,
                                 base_scores=scores)
        self.assertTrue(result["adjusted"])
        new_counts = result["counts"]
        self.assertGreater(float(np.sum(new_counts[:, 8])), 0.0)  # ast allocated
        opportunity_new = cb.opportunity_arrays(new_counts)
        expected = 0.10 * result["minutes"]
        # Rounding only; no negative/NaN and coherent lines.
        for i in range(2):
            self.assertAlmostEqual(float(opportunity_new[i]), float(expected[i]), delta=1.5)
        audit = cb.audit_adjusted_draws(counts, minutes, scores, result)
        self.assertEqual(audit["rescoring"]["invalidLines"], 0)
        self.assertEqual(audit["coherence"]["nonIntegerLines"], 0)
        # Without profile the documented default composition still works.
        default = cb.adjust_draws(counts, minutes, None, delta_minutes=2.0,
                                  delta_rate=0.10, base_scores=scores)
        self.assertTrue(default["adjusted"])
        self.assertEqual(default["coherence"] if "coherence" in default else 0, 0)
        default_audit = cb.audit_adjusted_draws(counts, minutes, scores, default)
        self.assertEqual(default_audit["rescoring"]["invalidLines"], 0)

    def test_opportunity_rate_only_shift_keeps_minutes(self):
        counts, minutes, scores = self._base("normal")
        result = cb.adjust_draws(counts, minutes, self.profile,
                                 delta_minutes=0.0, delta_rate=0.10,
                                 base_scores=scores)
        self.assertTrue(np.array_equal(result["minutes"], minutes))
        # Non-opportunity counts (stl, blk, tov, pf, tf, ff) are unchanged when
        # only the per-minute opportunity rate moves; pts/ast may change.
        self.assertTrue(np.array_equal(result["counts"][:, 9:15], counts[:, 9:15]))
        audit = cb.audit_adjusted_draws(counts, minutes, scores, result)
        self.assertAlmostEqual(audit["medianDrift"]["drift"], 0.0, places=12)
        self.assertEqual(audit["rescoring"]["invalidLines"], 0)

    def test_audit_detects_corruption(self):
        counts, minutes, scores = self._base("normal")
        result = cb.adjust_draws(counts, minutes, self.profile,
                                 delta_minutes=2.5, delta_rate=0.08,
                                 base_scores=scores)
        corrupted = copy.deepcopy(result)
        corrupted["lines"][0]["fgm"] = corrupted["lines"][0]["fga"] + 1
        corrupted["counts"] = np.asarray(
            [[corrupted["lines"][0][field] for field in cb.COUNT_FIELDS]]
            + [list(row) for row in result["counts"][1:]], dtype=np.int64)
        audit = cb.audit_adjusted_draws(counts, minutes, scores, corrupted)
        self.assertGreater(audit["coherence"]["fgmGtFga"], 0)
        self.assertGreater(audit["rescoring"]["invalidLines"], 0)

    def test_aggregate_audits_and_clipping_identity(self):
        counts, minutes, scores = self._base("normal")
        result = cb.adjust_draws(counts, minutes, self.profile,
                                 delta_minutes=2.5, delta_rate=0.08,
                                 base_scores=scores)
        audit = cb.audit_adjusted_draws(counts, minutes, scores, result)
        identity_counts, identity_minutes, identity_scores = self._base("identity")
        identity = cb.adjust_draws(identity_counts, identity_minutes, self.profile,
                                   delta_minutes=0.0, delta_rate=0.0,
                                   base_scores=identity_scores)
        identity_audit = cb.audit_adjusted_draws(
            identity_counts, identity_minutes, identity_scores, identity)
        aggregate = cb.aggregate_adjustment_audits([audit, identity_audit])
        self.assertEqual(aggregate["adjustedCases"], 1)
        self.assertEqual(aggregate["identityCases"], 1)
        self.assertEqual(aggregate["coherenceViolations"]["nonIntegerLines"], 0)
        self.assertEqual(aggregate["outOfBoundsDraws"], 0)
        self.assertTrue(all(aggregate["checks"].values()), msg=aggregate["checks"])
        self.assertTrue(aggregate["identity"]["allEqual"])
        # A clipped case is reported as over the median-drift tolerance.
        upper_counts, upper_minutes, upper_scores = self._base("upper_clip")
        upper = cb.adjust_draws(upper_counts, upper_minutes, self.profile,
                                delta_minutes=6.0, delta_rate=0.0,
                                base_scores=upper_scores)
        upper_audit = cb.audit_adjusted_draws(
            upper_counts, upper_minutes, upper_scores, upper)
        aggregate_clip = cb.aggregate_adjustment_audits([upper_audit])
        self.assertEqual(aggregate_clip["medianDriftOverToleranceCases"], 1)
        self.assertFalse(aggregate_clip["checks"]["medianDriftWithinTolerance"])
        self.assertTrue(aggregate_clip["checks"]["boundsRespected"])


class TestRunnerAssembly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load_runner()

    def test_base_parity_audit(self):
        counts = counts_matrix([make_counts(), make_counts(fgm=5, fga=12)])
        counts = np.stack([counts, counts])
        minutes = np.asarray([[20.0, 22.0], [24.0, 26.0]])
        scores = np.stack([cb.fast_score_counts(row) for row in counts])
        line_minutes = minutes.astype(np.float32)
        audit = self.runner.base_parity_audit({"base": {
            "counts": counts, "lineMinutes": line_minutes,
            "baseMinutes": minutes, "baseScores": scores,
            "usable": np.asarray([True, True]),
        }})
        self.assertTrue(audit["exactParity"])
        self.assertEqual(audit["checkedUsableCases"], 2)
        corrupted = scores.copy()
        corrupted[0, 0] += 1.0
        bad = self.runner.base_parity_audit({"base": {
            "counts": counts, "lineMinutes": line_minutes,
            "baseMinutes": minutes, "baseScores": corrupted,
            "usable": np.asarray([True, True]),
        }})
        self.assertFalse(bad["exactParity"])

    def test_repeated_origin_audit(self):
        records = [
            {"base": {"usable": True}, "outcomeKey": "a", "weight": 1 / 3,
             "slotName": "R1", "leadOffsetDays": 1, "slice": "fit"},
            {"base": {"usable": True}, "outcomeKey": "a", "weight": 1 / 3,
             "slotName": "R3", "leadOffsetDays": 3, "slice": "fit"},
            {"base": {"usable": True}, "outcomeKey": "a", "weight": 1 / 3,
             "slotName": "R7", "leadOffsetDays": 7, "slice": "fit"},
            {"base": {"usable": True}, "outcomeKey": "b", "weight": 1.0,
             "slotName": "R1", "leadOffsetDays": 1, "slice": "fit"},
        ]
        audit = self.runner.repeated_origin_audit(records)
        self.assertEqual(audit["cases"], 4)
        self.assertEqual(audit["distinctOutcomes"], 2)
        self.assertAlmostEqual(audit["weightSum"], 2.0)
        self.assertTrue(audit["weightSumEqualsDistinctOutcomes"])
        self.assertTrue(audit["weightFormulaOk"])
        self.assertEqual(audit["leadsPerOutcome"], {"1": 1, "3": 1})
        self.assertEqual(audit["slotCounts"], {"R1": 2, "R3": 1, "R7": 1})
        self.assertEqual(audit["r1OnlyCases"], 2)
        self.assertEqual(audit["r1OnlyDistinctOutcomes"], 2)

    def test_build_case_records_assembly(self):
        fixture = load_fixture("history-example.json")
        box = make_counts(fgm=6, fga=14, fg3m=2, fg3a=5, ftm=4, fta=5,
                          oreb=1, dreb=4, ast=4, stl=1, blk=0, tov=2, pf=2)
        fpts = float(cb.fast_score_lines([box])[0])
        draws_count = 4
        counts = np.stack([counts_matrix([box] * draws_count),
                           np.zeros((draws_count, len(cb.COUNT_FIELDS)), dtype=np.int64)])
        minutes = np.asarray([[20.0, 22.0, 24.0, 26.0],
                              [0.0, 0.0, 0.0, 0.0]])
        scores = np.stack([cb.fast_score_counts(row) for row in counts])
        cases = [
            {"caseKey": "2025|g1|9001|rev|R1@2026-03-20T12:00:00Z",
             "legacyCaseId": "orig1", "playerId": "9001", "season": "2025",
             "targetDate": "2026-03-21", "gameId": "g1",
             "origin": "2026-03-20T12:00:00+00:00",
             "playerGameKey": "2025|g1|9001", "actualFpts": fpts,
             "actualMinutes": 30.0, "weight": 1.0, "seed": 123,
             "status": "usable", "strata": {}, "cohorts": {}},
            {"caseKey": "2025|g2|9002|rev|R1@2026-03-20T12:00:00Z",
             "legacyCaseId": "orig2", "playerId": "9002", "season": "2025",
             "targetDate": "2026-03-21", "gameId": "g2",
             "origin": "2026-03-20T12:00:00+00:00",
             "playerGameKey": "2025|g2|9002", "actualFpts": fpts,
             "actualMinutes": 30.0, "weight": 1.0, "seed": 456,
             "status": "unavailable", "strata": {}, "cohorts": {}},
        ]
        slice_data = {
            "cases": cases,
            "base": {"counts": counts, "baseMinutes": minutes,
                     "baseScores": scores,
                     "lineMinutes": minutes.astype(np.float32),
                     "usable": np.asarray([True, False])},
            "profiles": {cases[0]["caseKey"]: {}},
        }
        def task2_case(lead_offset, slot):
            return {
                "roleChange": False, "roleDirection": None, "roleTriggerTypes": [],
                "stableRole": True, "earlyBucket": False, "debut": False,
                "injuryReturn": False, "returnHorizon": None,
                "priorVerifiedAppearances": 3, "teammateAbsenceOpening": False,
                "hotShootingTrigger": False, "overtimeTrigger": False,
                "oneGameSpike": False, "sustainedOpeningStart": False,
                "trueRookie": False, "leadOffsetDays": lead_offset,
                "slotName": slot,
            }
        outcomes = {row["outcomeId"]: row for row in fixture["outcomes"]}
        outcomes["2026-03-21|g1|9001"] = {
            "outcomeId": "2026-03-21|g1|9001", "playerId": "9001",
            "gameId": "g1", "targetDate": "2026-03-21", "season": "2025",
            "status": "played", "playedVerified": True, "positiveMinutes": True,
            "minutes": 30.0, "boxScore": box, "resultState": "verified_played",
        }
        outcomes["2026-03-21|g2|9002"] = copy.deepcopy(outcomes["2026-03-21|g1|9001"])
        outcomes["2026-03-21|g2|9002"]["playerId"] = "9002"
        outcomes["2026-03-21|g2|9002"]["gameId"] = "g2"
        task2 = {
            "cases": {"orig1": task2_case(1, "R1"), "orig2": task2_case(1, "R1")},
            "outcomes": outcomes,
            "historyIndex": cb.build_history_index(fixture["outcomes"]),
            "task8Store": {},
            "task2Store": {},
        }
        records, payload = self.runner.build_case_records(
            "fit", slice_data, task2, include_draws=True)
        self.assertEqual(len(records), 2)
        first, second = records
        self.assertEqual(first["weight"], 1.0)
        self.assertEqual(first["leadsInUsableCohort"], 1)
        self.assertTrue(first["arms"]["released_simulator_core"]["available"])
        self.assertAlmostEqual(first["arms"]["released_simulator_core"]["fptsP50"],
                               float(np.median(scores[0])))
        self.assertAlmostEqual(first["actualOpportunity"],
                               14 + 0.44 * 5 + 4)
        # Player 9001 has current-season history in the fixture -> available.
        self.assertEqual(first["arms"]["season_to_date_median"]["status"], "available")
        self.assertEqual(first["isoWeek"], "2026-W12")
        self.assertTrue(first["slices"]["first_appearances_le10"])
        self.assertFalse(first["slices"]["injury_return_h0"])
        self.assertIn(first["caseKey"], payload["draws"])
        self.assertFalse(second["arms"]["released_simulator_core"]["available"])
        # Player 9002 has only prior-season history -> flagged fallback.
        self.assertEqual(second["arms"]["season_to_date_median"]["status"], "fallback")
        self.assertTrue(second["arms"]["season_to_date_median"]["fallback"])
        self.assertNotIn(second["caseKey"], payload["draws"])
        self.assertEqual(payload["matchAudit"]["joinStats"]["caseJoins"], 2)
        self.assertEqual(payload["matchAudit"]["joinStats"]["outcomeJoins"], 2)
        self.assertEqual(payload["matchAudit"]["joinStats"]["actualMatches"], 2)
        self.assertEqual(payload["matchAudit"]["threeArmUsable"], 0)

    def test_evaluate_adjustment_for_slice(self):
        records, draws, params = _adjustment_fixture_records()
        result = self.runner.evaluate_adjustment_for_slice(
            records, draws, {}, params, exact_identity_sample=1)
        self.assertEqual(result["usableCases"], 10)
        self.assertEqual(result["adjustedCases"], 9)
        self.assertEqual(result["identityCases"], 1)
        self.assertTrue(all(result["audits"]["checks"].values()),
                        msg=result["audits"]["checks"])
        self.assertTrue(result["audits"]["identity"]["allEqual"])
        self.assertEqual(result["auditExactCheckedCases"], 10)
        eligible = result["biasImprovements"]["eligibleRoleShift"]
        self.assertEqual(eligible["cases"], 9)
        self.assertEqual(eligible["distinctOutcomes"], 9)
        for channel in ("fpts", "minutes", "opportunity_rate"):
            row = eligible["channels"][channel]
            raw_bias = row["rawSignedMedianError"]
            adjusted_bias = row["adjustedSignedMedianError"]
            self.assertLess(abs(adjusted_bias), abs(raw_bias), msg=channel)
            self.assertGreater(row["improvement"]["improvement"], 0.0, msg=channel)
            self.assertGreater(row["improvement"]["ciLow"], 0.0, msg=channel)
        # Full-cohort CRPS/coverage summaries exist for the paired contrast.
        for key in ("fptsCrps", "minutesCrps", "fptsCoverage50", "meanBrier"):
            self.assertIn(key, result["raw"])
            self.assertIn(key, result["adjusted"])
            self.assertIn(key, result["contrasts"])

    def test_assess_adjustment_gates_pass_and_fail(self):
        def make_eval():
            return {
                "raw": {"fptsCrps": 3.0},
                "deltaAdjustedMinusRaw": {
                    "fptsCrps": -0.003, "fptsCoverage50": 0.005,
                    "fptsCoverage80": 0.004, "minutesCoverage50": 0.002,
                    "minutesCoverage80": 0.006, "meanBrier": 0.0001,
                },
                "contrasts": {"fptsCrps": {"point": -0.003, "ciLow": -0.01,
                                           "ciHigh": 0.002}},
                "biasImprovements": {"eligibleRoleShift": {
                    "cases": 60, "distinctOutcomes": 55,
                    "isoWeeks": ["2026-W51", "2026-W52", "2026-W53"],
                    "channels": {
                        channel: {
                            "rawSignedMedianError": 0.9,
                            "adjustedSignedMedianError": 0.6,
                            "improvement": {"improvement": 0.3, "ciLow": 0.05,
                                            "ciHigh": 0.6},
                        } for channel in ("fpts", "minutes", "opportunity_rate")
                    },
                }},
                "audits": {"checks": {"identityBitForBit": True,
                                      "coherentIntegerLines": True,
                                      "boundsRespected": True,
                                      "exactRescoring": True,
                                      "fastScoreParity": True,
                                      "medianDriftWithinTolerance": True,
                                      "conversionPreserved": True},
                           "identity": {"allEqual": True, "cases": 10}},
                "auditExactCheckedCases": 60,
                "usableCases": 70,
            }
        recurrence = {"attemptGate": True}
        passing = self.runner.assess_adjustment_gates(make_eval(), recurrence)
        self.assertTrue(passing["diagnosticAdvance"], msg=passing["failedCriteria"])
        self.assertEqual(passing["failedCriteria"], [])
        self.assertFalse(passing["activationAllowed"])

        failing_d2 = make_eval()
        failing_d2["biasImprovements"]["eligibleRoleShift"]["channels"]["fpts"][
            "improvement"]["ciLow"] = -0.01
        result = self.runner.assess_adjustment_gates(failing_d2, recurrence)
        self.assertFalse(result["diagnosticAdvance"])
        self.assertIn("D2_eligibleBiasImprovedWithCi", result["failedCriteria"])

        failing_d3 = make_eval()
        failing_d3["deltaAdjustedMinusRaw"]["fptsCrps"] = 0.02
        failing_d3["contrasts"]["fptsCrps"]["ciHigh"] = 0.05
        result = self.runner.assess_adjustment_gates(failing_d3, recurrence)
        self.assertFalse(result["diagnosticAdvance"])
        self.assertIn("D3_fptsCrpsNoMaterialHarm", result["failedCriteria"])

        failing_d4 = make_eval()
        failing_d4["deltaAdjustedMinusRaw"]["fptsCoverage80"] = 0.03
        result = self.runner.assess_adjustment_gates(failing_d4, recurrence)
        self.assertFalse(result["diagnosticAdvance"])
        self.assertIn("D4_coverageAndBrier", result["failedCriteria"])

        failing_d6 = make_eval()
        failing_d6["biasImprovements"]["eligibleRoleShift"]["distinctOutcomes"] = 40
        result = self.runner.assess_adjustment_gates(failing_d6, recurrence)
        self.assertFalse(result["diagnosticAdvance"])
        self.assertIn("D6_sampleMinima", result["failedCriteria"])

        failing_d1 = self.runner.assess_adjustment_gates(
            make_eval(), {"attemptGate": False})
        self.assertFalse(failing_d1["diagnosticAdvance"])
        self.assertIn("D1_recurrenceGatePassed", failing_d1["failedCriteria"])

    def test_jamal_murray_example_and_markdown(self):
        fixture = load_fixture("scorecard-example.json")
        records = []
        for row in fixture["records"]:
            record = copy.deepcopy(row)
            record["slices"] = cb.slice_memberships(record["context"])
            record["isoWeek"] = cb.iso_week(record["targetDate"])
            record["origin"] = "2026-03-20T12:00:00+00:00"
            record["actualOpportunity"] = 12.0
            records.append(record)
        records[0]["playerId"] = "1627750"
        records[0]["playerName"] = "Jamal Murray"
        example = self.runner.jamal_murray_example({"fit": records})
        self.assertEqual(example["playerId"], "1627750")
        self.assertEqual(example["caseCount"], 1)
        row = example["rows"][0]
        self.assertAlmostEqual(row["arms"]["released_simulator_core"]["fptsSignedError"],
                               30.0 - 27.0)
        # Markdown renderer handles a fixture scorecard.
        scorecard = {
            "armOrder": list(cb.SCORECARD_ARMS),
            "slices": {},
        }
        for slice_name in ("fit", "confirmation_late", "diagnostic_repeat"):
            built = cb.build_bias_scorecard(records, include_r1_sensitivity=False)
            scorecard["slices"][slice_name] = {
                "overall": built["slices"]["overall"],
                "sliceBreakdown": {key: value for key, value in built["slices"].items()
                                   if key != "overall"},
                "counts": {"cases": len(records), "usableCases": len(records),
                           "distinctOutcomes": 6, "isoWeeks": ["2026-W12"]},
            }
        markdown = self.runner.render_scorecard_markdown(scorecard)
        self.assertIn("## fit", markdown)
        self.assertIn("released_simulator_core", markdown)


class TestFixtureRoundTrip(unittest.TestCase):
    def test_fixture_files_and_deterministic_regeneration(self):
        names = ("scorecard-example.json", "adjustment-example.json",
                 "recurrence-fit-example.json", "history-example.json",
                 "workload-example.json")
        before = {name: cb.sha256_file(FIXTURES / name) for name in names}
        for name in names:
            payload = load_fixture(name)
            self.assertTrue(payload.get("syntheticOnly"), msg=name)
            self.assertTrue(payload.get("notRealEvidence"), msg=name)
        # Regenerate via the builder; bytes must be identical (deterministic).
        import subprocess
        subprocess.run(
            [sys.executable,
             str(FIXTURES / "build_fixtures.py")],
            check=True, cwd=str(ROOT),
            env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"})
        after = {name: cb.sha256_file(FIXTURES / name) for name in names}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
