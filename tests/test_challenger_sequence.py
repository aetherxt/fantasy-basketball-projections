"""Focused tests for the Part II.8 shared sequence minutes benchmark.

Covers the fixture history/feature builder (DNP handling, absence/return,
teammate and rest context), the bounded quantile head and pooled-prior
fallback, parity of the paired minutes evaluator with the shared runner,
the coherent downstream simulator subset, the bounded retrospective contract
store, the II.1 prior-control fallback, and the inventory counts on a
synthetic read-only coverage database.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model import challenger_sequence as cs
from model import online_role_eval as oe
from model import prospective_contract as pc
from model import prospective_eval as pe

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/sequence"
MINI_DB = FIXTURE_DIR / "mini_coverage.sqlite3"
FIXTURE = json.loads((FIXTURE_DIR / "fixture.json").read_text("utf-8"))


def _close_or_nan(test, actual, expected, label):
    if expected is None:
        test.assertTrue(math.isnan(actual), f"{label}: expected NaN, got {actual}")
    else:
        test.assertAlmostEqual(float(actual), float(expected), places=6,
                               msg=label)


def _prior_pool(rows):
    return {
        "priors": {
            "league": {
                "rates": {"fga2": 0.10, "fga3": 0.08, "fta": 0.08,
                          "ast": 0.02, "oreb": 0.02, "dreb": 0.06,
                          "stl": 0.01, "blk": 0.01, "tov": 0.02},
                "conversion": {"fg2": 0.50, "fg3": 0.35, "ft": 0.80},
            },
        },
        "pools": {
            None: {"minutesMean": 22.0, "minutesStd": 10.0,
                   "rows": list(rows), "weights": None},
        },
        "rookiePool": None,
    }


def _head_draws(seed=7, n=320):
    rng = np.random.default_rng(seed)
    knots = np.array([8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 22.0, 25.0,
                      28.0, 30.0, 33.0, 36.0, 38.0])
    qmat = np.tile(knots, (1, 1)).astype(np.float32)
    return cs.sample_minutes_draws(
        qmat, block_priors=[_prior_pool([])], n_prior=[2], seeds=[seed],
        n=n)


class SequenceHistoryFixtureTests(unittest.TestCase):
    """Date-cutoff features on the mini coverage fixture."""

    @classmethod
    def setUpClass(cls):
        cls.seq = cs.SequenceData(MINI_DB)

    def _check(self, group, target, origin, player):
        feats = self.seq.features_for(player, "100", target, origin)
        for column, expected in group.items():
            _close_or_nan(self, feats[column], expected,
                          f"{player} {column}")

    def test_dnp_rows_are_not_played_zero_minutes(self):
        # pA missed G3 (DNP, min=0); lag1 must be 35 from G2, not 0.
        feats = self.seq.features_for("pA", "100", "2026-01-08",
                                      "2026-01-07T12:00:00+00:00")
        self.assertEqual(feats["seq_lag1"], 35.0)
        self.assertEqual(feats["seq_lag2"], 32.0)
        self.assertEqual(feats["seq_n_prior"], 2.0)
        self.assertEqual(feats["seq_missed_run"], 1.0)
        self.assertEqual(len(self.seq.history_rows(
            "pA", "2026-01-07T12:00:00+00:00")), 2)
        played = {r["_game"]: r["min"] for r in self.seq.played["pA"]}
        self.assertNotIn("G3", played)
        self.assertEqual(played["G1"], 32.0)

    def test_absence_return_and_teammate_context(self):
        origin = FIXTURE["origin"]
        target = FIXTURE["targetDate"]
        for player in ("pA", "pB", "pD", "pF"):
            self._check(FIXTURE[player], target, origin, player)

    def test_return_check_before_previous_game_known(self):
        check = FIXTURE["returnCheck"]
        for player in ("pA", "pB"):
            self._check(check[player], check["targetDate"],
                        check["origin"], player)

    def test_zero_history_player_has_missing_lags_and_no_missed_run(self):
        feats = self.seq.features_for("pF", "100", "2026-01-08",
                                      "2026-01-07T12:00:00+00:00")
        for column in ("seq_lag1", "seq_lag2", "seq_ewma_3g",
                       "seq_days_since_last_played"):
            self.assertTrue(math.isnan(feats[column]), column)
        self.assertEqual(feats["seq_n_prior"], 0.0)
        self.assertEqual(feats["seq_missed_run"], 0.0)
        self.assertEqual(feats["seq_team_games_before"], 0.0)

    def test_pooled_prior_fallback_weight_rule(self):
        self.assertEqual(cs._fallback_weight(0), 1.0)
        self.assertEqual(cs._fallback_weight(1), 0.5)
        self.assertAlmostEqual(cs._fallback_weight(2), 1.0 / 3.0)
        self.assertAlmostEqual(cs._fallback_weight(5), 1.0 / 6.0)
        self.assertEqual(cs._fallback_weight(6), 0.0)
        self.assertEqual(cs._fallback_weight(30), 0.0)


class InventoryFixtureTests(unittest.TestCase):
    """Inventory counts and legacy-vs-verified observation coverage."""

    @classmethod
    def setUpClass(cls):
        cls.summary = cs._db_provenance(MINI_DB)
        cls.seq = cs.SequenceData(MINI_DB)

    def test_coverage_counts_match_fixture(self):
        expected = FIXTURE["inventory"]
        app = self.summary["appearances"]
        for key, value in expected["appearances"].items():
            self.assertEqual(app[key], value, key)
        for key, value in expected["teamGames"].items():
            self.assertEqual(self.summary["teamGames"][key], value, key)
        for key, value in expected["finalGameCoverage"].items():
            self.assertEqual(self.summary["finalGameCoverage"][key], value,
                             key)

    def test_legacy_blank_known_from_vs_nonblank_revisions(self):
        expected = FIXTURE["inventory"]["appearanceRevisions"]
        revisions = self.summary["appearanceRevisions"]
        self.assertEqual(
            revisions["legacyBlankKnownFrom"]["rows"],
            expected["legacyBlankKnownFrom"]["rows"])
        self.assertEqual(revisions["nonblankKnownFrom"]["rows"],
                         expected["nonblankKnownFrom"]["rows"])
        self.assertEqual(revisions["revisionsOnOrAfter2026_12_16"],
                         expected["revisionsOnOrAfter2026_12_16"])
        # Every current appearance row carries the snapshot import known_from;
        # archive injury editions carry published_at but a single observed_at.
        self.assertEqual(
            self.summary["appearanceCurrentKnownFrom"],
            [{"knownFrom": "2026-01-12T00:00:00+00:00", "rows": 16,
              "dateRange": ["2026-01-01", "2026-01-07"]}])
        sources = {item["observedAtSource"]
                   for item in self.summary["injuryReportEditions"]}
        self.assertEqual(sources, {"archive_import_cutoff",
                                   "refresh_observation"})

    def test_team_game_coverage_legacy_and_live(self):
        observed = {(item["firstKnownFrom"], item["rows"])
                    for item in self.summary["teamGameCoverage"]}
        self.assertEqual(observed, {("2026-01-10", 4), ("BLANK", 4)})

    def test_player_depth(self):
        depth = cs._player_depth(self.seq)
        self.assertEqual(depth["playersWithAnyAppearanceRow"], 5)
        self.assertEqual(depth["playersWithPlayedAppearance"], 5)
        self.assertEqual(depth["depthBuckets"]["0"], 0)  # pF has no DB rows
        self.assertEqual(depth["depthBuckets"]["2-5"], 5)
        self.assertEqual(depth["playersWithAtLeast"]["1"], 5)
        self.assertEqual(depth["playersWithAtLeast"]["5"], 0)

    def test_held_out_player_rule_is_deterministic_and_bounded(self):
        flags = [cs._is_held_out(str(player)) for player in range(500)]
        self.assertTrue(any(flags) and not all(flags))
        self.assertEqual(flags, [cs._is_held_out(str(p)) for p in range(500)])
        share = sum(flags) / len(flags)
        self.assertGreater(share, 0.10)
        self.assertLess(share, 0.32)
        self.assertEqual(cs._history_bucket(0), "0_debut")
        self.assertEqual(cs._history_bucket(5), "1_5_early")
        self.assertEqual(cs._history_bucket(6), "6_20")
        self.assertEqual(cs._history_bucket(21), "21_plus")


class HeadModelTests(unittest.TestCase):
    """Bounded, monotone quantile head and fallback draws."""

    def _data(self, n=160, seed=11):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 6)).astype(np.float32)
        y = np.clip(18.0 + 4.0 * X[:, 0] + 2.0 * X[:, 1]
                    + rng.normal(scale=3.0, size=n), 1.0, 55.0)
        weights = np.full(n, 1.0 / 3.0)
        return X, y, weights

    def test_fit_predict_is_bounded_and_monotone(self):
        X, y, weights = self._data()
        model = cs.fit_sequence_model(
            X, y, weights, quantiles=(0.1, 0.5, 0.9),
            params={"max_iter": 15, "min_samples_leaf": 20})
        preds = cs.predict_quantiles(model, X[:20])
        self.assertEqual(preds.shape, (20, 3))
        self.assertTrue(np.isfinite(preds).all())
        self.assertGreaterEqual(float(preds.min()), cs.MINUTES_MIN)
        self.assertLessEqual(float(preds.max()), cs.MINUTES_MAX)
        self.assertTrue((np.diff(preds, axis=1) >= 0).all())
        self.assertTrue((preds[:, 0] <= preds[:, 1]).all())
        self.assertTrue((preds[:, 1] <= preds[:, 2]).all())

    def test_fit_is_deterministic_and_rejects_non_played_targets(self):
        X, y, weights = self._data()
        params = {"max_iter": 12, "min_samples_leaf": 20}
        first = cs.fit_sequence_model(
            X, y, weights, quantiles=(0.2, 0.5, 0.8), params=params)
        second = cs.fit_sequence_model(
            X, y, weights, quantiles=(0.2, 0.5, 0.8), params=params)
        np.testing.assert_allclose(cs.predict_quantiles(first, X),
                                   cs.predict_quantiles(second, X),
                                   rtol=0, atol=0)
        bad = y.copy()
        bad[0] = 0.0  # a DNP-as-played zero must never enter fit targets
        with self.assertRaises(ValueError):
            cs.fit_sequence_model(X, bad, weights,
                                  quantiles=(0.2, 0.5, 0.8), params=params)

    def test_sampling_bounds_fallback_and_seed_determinism(self):
        prior = {"pools": {None: {"minutesMean": 22.0, "minutesStd": 10.0}},
                 "rookiePool": {"minutesMean": 12.0, "minutesStd": 8.0}}
        quantiles = np.tile(np.array([15, 18, 20, 22, 24, 26, 28, 30, 32,
                                      34, 36, 38, 40], dtype=np.float32),
                            (3, 1))
        seeds = [101, 102, 103]
        # 0 = unseen (pure prior), 2 = thin mixture, 8 = model only.
        draws = cs.sample_minutes_draws(
            quantiles, block_priors=[prior] * 3, n_prior=[0, 2, 8],
            seeds=seeds, n=320)
        self.assertEqual(draws.shape, (3, 320))
        self.assertTrue(np.isfinite(draws).all())
        self.assertGreaterEqual(float(draws.min()), cs.MINUTES_MIN)
        self.assertLessEqual(float(draws.max()), cs.MINUTES_MAX)
        # Debut (unseen) uses the pooled rookie prior: median near 12, not 27.
        self.assertLess(float(np.median(draws[0])), 16.0)
        self.assertGreater(float(np.median(draws[0])), 8.0)
        # Established player is model-only: median near the central knot.
        self.assertAlmostEqual(float(np.median(draws[2])), 28.0, delta=1.5)
        # Thin-history player is a mixture: median between prior and model.
        self.assertGreater(float(np.median(draws[1])), 13.0)
        self.assertLess(float(np.median(draws[1])), 27.0)
        again = cs.sample_minutes_draws(
            quantiles, block_priors=[prior] * 3, n_prior=[0, 2, 8],
            seeds=seeds, n=320)
        np.testing.assert_array_equal(draws, again)
        other = cs.sample_minutes_draws(
            quantiles, block_priors=[prior] * 3, n_prior=[0, 2, 8],
            seeds=[201, 202, 203], n=320)
        self.assertFalse(np.array_equal(draws[0], other[0]))


class CaseMetaTests(unittest.TestCase):
    """Case metadata keeps nested light-loader cohorts and top-level fields."""

    def _case(self, nested):
        case = {
            "caseKey": "2027|G1|9001|rev|R1@2026-01-16T12:00:00Z",
            "playerGameKey": "2027|G1|9001",
            "playerId": "9001", "team": "T1", "block": "confirmation",
            "targetDate": "2026-01-17",
            "origin": "2026-01-16T12:00:00+00:00", "leadOffsetDays": 1,
            "caseWeight": 1.0 / 3.0, "outcomeState": "authoritative_played",
            "actualMinutes": 24.0, "actualFpts": 20.0, "seed": 77,
        }
        if nested:
            case["cohorts"] = {**{field: False
                                  for field in cs.COHORT_FIELDS},
                               "debut": True, "earlyRookie": True}
        else:
            case["debut"] = True
            case["trueRookie"] = True
        return case

    def test_nested_and_flat_cohorts_both_supported(self):
        X = np.zeros((2, len(cs.FEATURE_NAMES)), dtype=np.float32)
        col = cs._feature_index()
        X[:, col["seq_n_prior"]] = 0.0
        X[:, col["seq_return_flag"]] = 0.0
        meta = cs.build_case_meta(
            None, [self._case(True), self._case(False)], X)
        self.assertTrue(meta[0]["cohorts"]["debut"])
        self.assertTrue(meta[0]["cohorts"]["earlyRookie"])
        self.assertTrue(meta[1]["cohorts"]["debut"])
        self.assertTrue(meta[1]["cohorts"]["trueRookie"])
        self.assertEqual(meta[0]["historyBucket"], "0_debut")
        self.assertEqual(meta[0]["fold"], "fold1_dev_to_confirmation")
        self.assertTrue(meta[0]["heldOut"] in (True, False))


class MinutesEvaluatorParityTests(unittest.TestCase):
    """Paired minutes metrics must match the shared runner formulas."""

    def _fixture(self, seed=5):
        rng = np.random.default_rng(seed)
        meta = []
        shared_cases = []
        outcomes = {}
        states = ["authoritative_played"] * 18 + ["verified_dnp"] * 3 + \
            ["provisional_played"] * 3
        for index, state in enumerate(states):
            target = (["2026-01-17", "2026-01-24", "2026-01-31"][index % 3])
            case_key = f"2027|G{index // 3}|P{index % 5}|"
            player_game_key = f"2027|G{index // 3}|P{index % 5}"
            weight = 1.0 / 3.0
            actual_minutes = None
            actual_fpts = None
            if state == "authoritative_played":
                actual_minutes = float(rng.uniform(8.0, 38.0))
                # fpts is set equal to minutes so the shared fptsCrps identity
                # is directly comparable to the minutes CRPS.
                actual_fpts = actual_minutes
            meta.append({
                "caseKey": case_key,
                "playerGameKey": player_game_key,
                "playerId": f"P{index % 5}",
                "team": "T1",
                "block": "confirmation",
                "fold": "fold1_dev_to_confirmation",
                "targetDate": target,
                "origin": "2026-01-16T12:00:00+00:00",
                "leadOffsetDays": 1,
                "caseWeight": weight,
                "outcomeState": state,
                "actualMinutes": actual_minutes,
                "actualFpts": actual_fpts,
                "seed": 1000 + index,
                "cohorts": {field: False for field in cs.COHORT_FIELDS},
                "nPrior": 10,
                "historyBucket": "6_20",
                "heldOut": index % 4 == 0,
                "returnFlag": False,
                "missCoreHistory": False,
                "missRole": False,
                "missMatchup": False,
                "missQuarter": False,
                "missAdvanced": False,
                "missSchedule": False,
                "missTeamContext": False,
            })
            shared_cases.append({
                "caseKey": case_key, "playerGameKey": player_game_key,
                "block": "confirmation", "targetDate": target,
                "caseWeight": weight,
            })
            if state == "authoritative_played":
                outcomes[player_game_key] = {
                    "playerGameKey": player_game_key,
                    "outcomeState": pc.OUTCOME_VERIFIED_PLAYED,
                    "actualFpts": actual_fpts,
                    "actualMinutes": actual_minutes,
                }
            elif state == "verified_dnp":
                outcomes[player_game_key] = {
                    "playerGameKey": player_game_key,
                    "outcomeState": pc.OUTCOME_VERIFIED_DNP,
                    "actualFpts": None, "actualMinutes": None,
                }
            else:
                outcomes[player_game_key] = {
                    "playerGameKey": player_game_key,
                    "outcomeState": pc.OUTCOME_UNVERIFIED,
                    "actualFpts": None, "actualMinutes": None,
                }
        draws = {
            "sequence": rng.uniform(10.0, 40.0, size=(len(meta), 320)),
            "recent_workload": rng.uniform(9.0, 42.0, size=(len(meta), 320)),
        }
        return meta, shared_cases, outcomes, draws

    def test_metrics_match_shared_evaluate_forecasts(self):
        meta, shared_cases, outcomes, draws = self._fixture()
        result = cs.evaluate_minutes(
            meta, draws, arms=["sequence", "recent_workload"],
            control="recent_workload", replicates=200, seed=20261220)
        forecasts = {}
        for arm, arrays in draws.items():
            forecasts[arm] = {}
            for index, item in enumerate(meta):
                # fpts = minutes draws so the shared fptsCrps identity equals
                # the minutes CRPS computed by the sequence evaluator.
                forecasts[arm][item["caseKey"]] = {
                    "status": "issued", "diagnostic": True,
                    "provenanceKind": "retrospective_diagnostic",
                    "fpts": arrays[index], "minutes": arrays[index],
                }
        shared = pe.evaluate_forecasts(
            shared_cases, forecasts, outcomes,
            control_arm="recent_workload", candidate_arms=["sequence"],
            arms=["sequence", "recent_workload"],
            bootstrap_replicates=200, bootstrap_seed=20261220,
            include_blocks=False)
        self.assertEqual(shared["metadata"]["authoritativeCases"], 18)
        self.assertEqual(result["metadata"]["authoritativeCases"], 18)
        for arm in ("sequence", "recent_workload"):
            ours = result["arms"][arm]["all"]
            theirs = shared["arms"][arm]["standalone"]["metrics"]
            self.assertAlmostEqual(ours["minutesCrps"], theirs["fptsCrps"],
                                   places=10)
            for name in ("minutesMedianMae", "minutesCoverage50",
                         "minutesCoverage80", "minutesWidth50",
                         "minutesWidth80"):
                self.assertAlmostEqual(ours[name], theirs[name], places=10,
                                       msg=f"{arm} {name}")
        ours = result["contrasts"]["sequence - recent_workload"]["all"]
        theirs = shared["contrasts"]["sequence - recent_workload"]
        self.assertAlmostEqual(ours["point"]["minutesCrps"],
                               theirs["point"]["fptsCrps"], places=10)
        self.assertAlmostEqual(ours["point"]["minutesMedianMae"],
                               theirs["point"]["minutesMedianMae"],
                               places=10)
        our_ci = ours["bootstrap"]["weekBlock"]["metrics"]
        their_ci = theirs["bootstrap"]["weekBlock"]["metrics"]
        # Shared runner contrasts carry fptsCrps / minutesMedianMae; our
        # minutesCrps uses the identical fptsCrps formula on minutes draws.
        for our_name, their_name in (("minutesCrps", "fptsCrps"),
                                     ("minutesMedianMae", "minutesMedianMae")):
            self.assertAlmostEqual(our_ci[our_name]["point"],
                                   their_ci[their_name]["point"], places=10)
            self.assertAlmostEqual(our_ci[our_name]["lower95"],
                                   their_ci[their_name]["lower95"], places=10)
            self.assertAlmostEqual(our_ci[our_name]["upper95"],
                                   their_ci[their_name]["upper95"], places=10)
        # Player-cluster sensitivity is included for the pooled contrast.
        self.assertIn("playerCluster", ours["bootstrap"])
        self.assertTrue(ours["bootstrap"]["playerClusterIncluded"])

    def test_heldout_by_depth_cross_strata_are_present(self):
        """Reviewer F4: cold-start credit must disclose held-out x depth."""
        meta, _cases, _outcomes, draws = self._fixture(seed=9)
        for index, item in enumerate(meta):
            depth = ("0_debut" if index < 4 else "1_5_early" if index < 8
                     else "6_20" if index < 12 else "21_plus")
            item["historyBucket"] = depth
            item["nPrior"] = {"0_debut": 0, "1_5_early": 2, "6_20": 10,
                              "21_plus": 30}[depth]
        result = cs.evaluate_minutes(
            meta, draws, arms=["sequence", "recent_workload"],
            control="recent_workload", replicates=50, seed=20261220)
        strata = result["arms"]["sequence"]["strata"]
        for slice_name in ("held_out", "in_fit_players"):
            for depth in ("0_debut", "1_5_early", "6_20", "21_plus"):
                self.assertIn(f"heldout_depth:{slice_name}|{depth}", strata)
        contrast = result["contrasts"]["sequence - recent_workload"]["strata"]
        for key in ("heldout_depth:held_out|0_debut",
                    "heldout_depth:in_fit_players|0_debut",
                    "heldout_depth:held_out|1_5_early",
                    "heldout_depth:in_fit_players|1_5_early"):
            self.assertIn(key, contrast)
        # Held-out 0-debut and non-held-out 0-debut partition the zero-history
        # authoritative cases; their case counts sum to the depth stratum.
        held = strata["heldout_depth:held_out|0_debut"]["counts"]
        fit = strata["heldout_depth:in_fit_players|0_debut"]["counts"]
        self.assertEqual(
            held["authoritativeCases"] + fit["authoritativeCases"],
            strata["history_depth:0_debut"]["counts"]["authoritativeCases"])

    def test_dnp_and_provisional_are_excluded_from_accuracy_not_zero_filled(self):
        meta, _cases, _outcomes, draws = self._fixture()
        result = cs.evaluate_minutes(
            meta, draws, arms=["sequence", "recent_workload"],
            control="recent_workload", replicates=50, seed=20261220)
        self.assertEqual(result["metadata"]["authoritativeCases"], 18)
        self.assertEqual(result["metadata"]["authoritativeOutcomes"],
                         len({item["playerGameKey"] for item in meta
                              if item["outcomeState"]
                              == "authoritative_played"}))
        coverage = result["coverage"]
        self.assertEqual(coverage["outcomeStates"]["verified_dnp"], 3)
        self.assertEqual(coverage["outcomeStates"]["provisional_played"], 3)
        self.assertEqual(
            coverage["excludedFromAccuracy"]["verifiedDnpCases"], 3)
        self.assertEqual(
            coverage["excludedFromAccuracy"]["provisionalPlayedCases"], 3)
        # Forecasts are still issued for every eligible case (coverage), and
        # every DNP/provisional row keeps actualMinutes = None.
        self.assertEqual(coverage["arms"]["sequence"]["categories"],
                         {"diagnostic": len(meta)})
        for item in meta:
            if item["outcomeState"] != "authoritative_played":
                self.assertIsNone(item["actualMinutes"])
        # A DNP's forecast contributes nothing to accuracy: mutate its draws
        # and the authoritative metrics must not change.
        changed = {arm: arrays.copy() for arm, arrays in draws.items()}
        dnp_index = next(i for i, item in enumerate(meta)
                         if item["outcomeState"] == "verified_dnp")
        changed["sequence"][dnp_index] = 0.0
        again = cs.evaluate_minutes(
            meta, changed, arms=["sequence", "recent_workload"],
            control="recent_workload", replicates=50, seed=20261220)
        self.assertAlmostEqual(
            result["arms"]["sequence"]["all"]["minutesCrps"],
            again["arms"]["sequence"]["all"]["minutesCrps"], places=12)
        self.assertAlmostEqual(
            result["arms"]["sequence"]["all"]["minutesMedianMae"],
            again["arms"]["sequence"]["all"]["minutesMedianMae"], places=12)


class CoherentSimulatorTests(unittest.TestCase):
    """Same Task 2 simulator with the sequence minute grid."""

    @classmethod
    def setUpClass(cls):
        cls.seq = cs.SequenceData(MINI_DB)
        cls.rows = cls.seq.history_rows("pA", "2026-01-07T12:00:00+00:00")
        cls.pool = _prior_pool(cls.rows)
        cls.case = {
            "caseKey": "fixture|pA", "playerId": "pA", "team": "100",
            "gameId": "G5", "targetDate": "2026-01-08",
            "origin": "2026-01-07T12:00:00+00:00", "seed": 20260108,
        }

    def test_minute_grid_is_bounded_and_normalized(self):
        rows, weights = cs.sequence_minute_grid(
            _head_draws()[0], self.rows, self.pool, "2026-01-08", "100")
        self.assertGreater(len(rows), 0)
        self.assertAlmostEqual(float(sum(weights)), 1.0, places=9)
        for row in rows[:10]:
            self.assertEqual(len(row["quarter"]), 5)
            minutes = sum(cell["seconds"] for cell in row["quarter"]) / 60.0
            self.assertGreater(minutes, 0.0)
            self.assertLessEqual(minutes, 58.0 + 1e-6)

    def test_extent_aggregates_all_cases_for_ranges(self):
        """Regression for reviewer F1: ranges span all cases, not position 0."""
        # Case 0 has the old first-case-only range [6.5, 58.0] / [1.8, 46.65];
        # later cases widen both extents. Ranges must aggregate all cases.
        minutes = [np.array([6.5, 58.0]), np.array([0.5, 12.0]),
                   np.array([40.0, 47.5])]
        fpts = [np.array([1.8, 46.65]), np.array([-2.7, 109.15]),
                np.array([0.0, 20.0])]
        minutes_extent = cs._extent_over_cases(minutes)
        fpts_extent = cs._extent_over_cases(fpts)
        self.assertEqual(minutes_extent,
                         {"min": 0.5, "max": 58.0, "count": 6})
        self.assertEqual(fpts_extent,
                         {"min": -2.7, "max": 109.15, "count": 6})
        first_minutes_only = cs._extent_over_cases([minutes[0]])
        first_fpts_only = cs._extent_over_cases([fpts[0]])
        self.assertEqual(first_minutes_only,
                         {"min": 6.5, "max": 58.0, "count": 2})
        self.assertEqual(first_fpts_only,
                         {"min": 1.8, "max": 46.65, "count": 2})
        # The buggy behaviour (first case only) differs from the aggregate.
        self.assertNotEqual(minutes_extent["min"],
                            first_minutes_only["min"])
        self.assertNotEqual(fpts_extent["max"], first_fpts_only["max"])
        self.assertEqual(cs._extent_over_cases([]),
                         {"min": None, "max": None, "count": 0})
        self.assertEqual(cs._extent_from_array(np.array([3.0, 4.0])),
                         {"min": 3.0, "max": 4.0, "count": 2})

    def test_coherent_simulation_and_stat_identities(self):
        draws = _head_draws()[0]
        sim = cs.simulate_sequence_case(
            self.seq, self.pool, draws, case=self.case)
        checks = sim["checks"]
        self.assertEqual(sim["fpts"].shape, (320,))
        self.assertEqual(sim["minutes"].shape, (320,))
        self.assertTrue(checks["finiteFpts"] and checks["finiteMinutes"])
        self.assertTrue(checks["minutesInContractBounds"])
        self.assertTrue(checks["fptsRescoreCoherent"])
        self.assertTrue(checks["lineMinutesCoherent"])
        self.assertEqual(checks["statIdentityViolations"], 0)
        self.assertLessEqual(float(sim["minutes"].max()), 58.0 + 1e-6)
        self.assertGreaterEqual(float(sim["minutes"].min()), 0.5 - 1e-6)
        # The simulated minute distribution tracks the head draws (grid
        # discretization only): same ballpark mean, not the EWMA prior mean.
        self.assertAlmostEqual(float(sim["minutes"].mean()),
                               float(draws.mean()), delta=1.5)
        # Deterministic for the same case seed.
        again = cs.simulate_sequence_case(
            self.seq, self.pool, draws, case=self.case)
        np.testing.assert_array_equal(sim["fpts"], again["fpts"])
        np.testing.assert_array_equal(sim["minutes"], again["minutes"])


class PriorControlTests(unittest.TestCase):
    """II.1 prior control fallback and multi-cutoff selection."""

    def _meta(self):
        return [{
            "caseKey": f"case{k}", "playerId": "1628989", "origin": origin,
            "seed": 900 + k, "nPrior": n_prior, "returnFlag": False,
            "block": ["confirmation", "final_validation",
                      "diagnostic_repeat"][k],
        } for k, (origin, n_prior) in enumerate([
            ("2026-01-09T12:00:00+00:00", 0),
            ("2026-10-14T12:00:00+00:00", 12),
            ("2026-12-10T12:00:00+00:00", 30),
        ])]

    def test_missing_artifact_falls_back_to_pooled_prior(self):
        fallback = np.full((3, 320), 21.5, dtype=np.float32)
        draws, info = cs.build_ii1_prior_minutes(
            self._meta(), fallback_minutes=fallback,
            artifact_path="/nonexistent/prior-artifact.json",
            artifact_dir="/nonexistent/priors")
        self.assertEqual(info["source"], "pooled_prior_fallback")
        self.assertEqual(info["usedArtifactCases"], 0)
        self.assertEqual(info["fallbackCases"], 3)
        np.testing.assert_array_equal(draws, fallback)

    def test_real_artifact_if_present_is_used_and_bounded(self):
        if not cs.II1_PRIOR_PATH.exists():
            self.skipTest("II.1 prior artifact not delivered in this checkout")
        fallback = np.full((3, 320), 21.5, dtype=np.float32)
        draws, info = cs.build_ii1_prior_minutes(
            self._meta(), fallback_minutes=fallback,
            artifact_path=cs.II1_PRIOR_PATH, artifact_dir=cs.II1_PRIORS_DIR)
        self.assertTrue(info["artifactPresent"])
        self.assertGreater(info["usedArtifactCases"], 0)
        self.assertTrue(np.isfinite(draws).all())
        self.assertGreaterEqual(float(draws.min()), cs.MINUTES_MIN)
        self.assertLessEqual(float(draws.max()), cs.MINUTES_MAX)
        # Origins before the latest artifact use earlier fold artifacts.
        self.assertEqual(info["usedArtifactCases"] + info["fallbackCases"], 3)
        if info["usedByArtifact"]:
            self.assertIn("dev_late", info["usedByArtifact"])
            self.assertEqual(
                sum(info["usedByArtifactByBlock"].values()),
                info["usedArtifactCases"])
            self.assertIn("dev_late|confirmation",
                          info["usedByArtifactByBlock"])
            # Origins after 2026-12-09 use the 2026-12-09 cutoff artifact
            # (prior-artifact.json or its identical diagnostic_repeat copy).
            self.assertTrue(
                "diagnostic_repeat" in info["usedByArtifact"]
                or "prior_artifact" in info["usedByArtifact"])
        # Deterministic given the case seeds.
        again, _ = cs.build_ii1_prior_minutes(
            self._meta(), fallback_minutes=fallback,
            artifact_path=cs.II1_PRIOR_PATH, artifact_dir=cs.II1_PRIORS_DIR)
        np.testing.assert_array_equal(draws, again)


class StoreAndSubsetTests(unittest.TestCase):
    """Bounded coherent subset + retrospective contract store round trip."""

    def _meta(self, n=12):
        rows = []
        for index in range(n):
            rows.append({
                "caseKey": f"case-{index}", "playerGameKey": f"pg-{index}",
                "playerId": f"P{index}", "team": "T1",
                "block": ["confirmation", "final_validation"][index % 2],
                "fold": "fold1_dev_to_confirmation", "targetDate": "2026-01-17",
                "origin": "2026-01-16T12:00:00+00:00", "leadOffsetDays": 1,
                "caseWeight": 1.0 / 3.0,
                "outcomeState": "authoritative_played",
                "actualMinutes": 20.0, "actualFpts": 18.0, "seed": index,
                "cohorts": {field: False for field in cs.COHORT_FIELDS},
                "nPrior": 10, "historyBucket": "6_20", "heldOut": False,
                "returnFlag": False,
            })
        rows[0]["cohorts"]["debut"] = True
        rows[0]["nPrior"] = 0
        rows[0]["historyBucket"] = "0_debut"
        rows[1]["cohorts"]["debut"] = True
        rows[1]["nPrior"] = 0
        rows[1]["historyBucket"] = "0_debut"
        return rows

    def test_subset_is_deterministic_bounded_and_keeps_all_debuts(self):
        meta = self._meta(30)
        first, info = cs.select_coherent_subset(meta, total=12, seed="t")
        second, _ = cs.select_coherent_subset(meta, total=12, seed="t")
        self.assertEqual(first, second)
        self.assertLessEqual(len(first), 12)
        self.assertEqual(len(first), 12)
        self.assertEqual(info["debutCases"], 2)
        for index in (0, 1):
            self.assertIn(index, first)
        self.assertEqual(info["selectedCases"], len(first))

    def test_largest_remainder_is_exact(self):
        allocation = cs._largest_remainder(10, {"a": 5, "b": 3, "c": 2},
                                          ["a", "b", "c"])
        self.assertEqual(sum(allocation.values()), 10)
        self.assertEqual(allocation, {"a": 5, "b": 3, "c": 2})

    def _case(self, index, block, target, origin, state="authoritative_played",
              minutes=None, fpts=None):
        player_id = f"1629{index:03d}"
        canonical = pc.build_case(
            season="2027", gameId=f"00226000{index:02d}",
            playerId=player_id, slotName="R1",
            scheduledOriginUtc=origin.replace("+00:00", "Z"),
            scheduledTipoffUtc=f"{target}T23:00:00Z",
            targetDate=target)
        case = dict(canonical)
        case.update({
            "canonicalCase": canonical,
            "playerGameKey": pc.player_game_key("2027",
                                                f"00226000{index:02d}",
                                                player_id),
            "block": block, "outcomeState": state,
            "actualMinutes": minutes, "actualFpts": fpts,
            "caseWeight": 1.0 / 3.0,
            "targetDate": target, "origin": origin,
            "leadOffsetDays": 1, "seed": 500 + index,
        })
        return case

    def test_retrospective_store_round_trip_and_idempotent_replay(self):
        cases = []
        outcomes = {}
        specs = [
            ("confirmation", "2026-01-17", "2026-01-16T12:00:00+00:00"),
            ("confirmation", "2026-01-24", "2026-01-23T12:00:00+00:00"),
            ("confirmation", "2026-01-31", "2026-01-30T12:00:00+00:00"),
            ("confirmation", "2026-02-04", "2026-02-03T12:00:00+00:00"),
            ("final_validation", "2026-10-22", "2026-10-21T12:00:00+00:00"),
            ("final_validation", "2026-11-05", "2026-11-04T12:00:00+00:00"),
            ("final_validation", "2026-11-12", "2026-11-11T12:00:00+00:00"),
            ("final_validation", "2026-11-19", "2026-11-18T12:00:00+00:00"),
        ]
        dnp_indices = {3, 7}
        rng = np.random.default_rng(3)
        arms = ["sequence", "recent_workload", "pooled_prior"]
        for index, (block, target, origin) in enumerate(specs):
            state = "verified_dnp" if index in dnp_indices \
                else "authoritative_played"
            minutes = float(rng.uniform(12, 36)) if state == "authoritative_played" else None
            fpts = float(minutes * 0.8) if minutes is not None else None
            case = self._case(index, block, target, origin, state=state,
                              minutes=minutes, fpts=fpts)
            cases.append(case)
            outcomes[case["playerGameKey"]] = {
                "playerGameKey": case["playerGameKey"],
                "outcomeState": pc.OUTCOME_VERIFIED_PLAYED if state ==
                "authoritative_played" else pc.OUTCOME_VERIFIED_DNP,
                "actualMinutes": minutes, "actualFpts": fpts,
            }
        manifest = pe.retrospective_manifest(
            arms,
            artifact_versions={arm: "fixture-1" for arm in arms},
            source_hashes={"fixture": "0" * 64},
            fit_hashes={arm: {"sha256": "1" * 64,
                              "cutoffUtc": "2026-01-09T12:00:00Z"}
                        for arm in arms})
        records = []
        for index, case in enumerate(cases):
            for arm in arms:
                draws = rng.uniform(10, 40, size=320)
                records.append(pe.build_retrospective_record(
                    manifest, case, arm, draws, draws,
                    model_version=arm, source="fixture"))
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            first = pc.append_forecast_records(store, records,
                                               manifest=manifest)
            self.assertEqual(first["appended"], len(records))
            second = pc.append_forecast_records(store, records,
                                                manifest=manifest)
            self.assertEqual(second["replayed"], len(records))
            validation = pc.validate_store(store)
            self.assertTrue(validation.get("valid", True))
            scorecard = pe.evaluate_store(
                store, cases, outcomes, control_arm="recent_workload",
                candidate_arms=["sequence", "pooled_prior"])
            self.assertEqual(scorecard["metadata"]["caseCount"], len(specs))
            self.assertEqual(scorecard["metadata"]["authoritativeCases"],
                             len(specs) - len(dnp_indices))
            self.assertGreater(
                scorecard["contrasts"]["sequence - recent_workload"][
                    "counts"]["cases"], 0)
            written = pe.write_scorecard(
                scorecard, directory=Path(tmp) / "scorecard")
            self.assertTrue(Path(written["scorecardJson"]).exists())
            self.assertTrue(Path(written["scorecardTables"]).exists())


if __name__ == "__main__":
    unittest.main()
