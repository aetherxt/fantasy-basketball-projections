"""A19b exact independent weekly probability and maximum distribution tests.

All inputs, snapshots and temporary databases in this module are synthetic.
The tests exercise the published independent weekly path (product empirical
CDF, no Monte Carlo sampling), path versioning and quantile conventions,
public comparison/saved-decision/weekly-evaluator parity, and preservation of
immutable saved decision odds.  Game-set coverage assertions run when the A19a
contract module is present in the integrated tree.
"""
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import form_replay as fr, lock_in, model, service, weekly, weekly_validation
from .service import connect, pack
from .test_projections import (
    lock_game, lock_save_snapshot, lock_snapshot)

try:  # A19a dependency; the isolated A19b track may not carry it yet.
    from . import game_sets
except ImportError:  # pragma: no cover - exercised in the isolated track
    game_sets = None


EXACT_GAMES = [
    {"gameId": "g1", "draws": [10, 20, 20, 30]},
    {"gameId": "g2", "draws": [20, 40]},
]


def _player_snapshot(*, players=("p1",), draws_by_game=None):
    stamp = "2026-12-10T10:00:00+00:00"
    draws_by_game = draws_by_game or {
        "g1": [10, 20, 20, 30],
        "g2": [20, 40],
    }
    forecasts = {}
    people = {}
    roster = []
    for index, pid in enumerate(players):
        people[pid] = {
            "id": pid, "name": f"Test Player {index + 1}", "team": "DEN",
            "nbaTeamId": "1610612743",
        }
        roster.append({"playerId": pid, "sleeperId": str(index + 1),
                       "name": f"Test Player {index + 1}"})
        forecasts[pid] = []
        for game_id, date_text in (("g1", "2026-12-11"),
                                   ("g2", "2026-12-12")):
            forecasts[pid].append({
                "gameId": game_id, "date": date_text, "week": 8,
                "tipoff": date_text + "T23:00:00+00:00",
                "forecastBasis": "assumes_playing",
                "forecastId": f"f-{pid}-{game_id}", "issuedAt": stamp,
                "_draws": list(draws_by_game[game_id]),
                "projectedFpts": {"p10": 10, "p25": 15, "p50": 20,
                                  "p75": 25, "p90": 30},
            })
    return {
        "schemaVersion": 1, "modelVersion": "m1", "scoringVersion": "s1",
        "issuedAt": stamp, "dataThrough": "2026-12-09", "leagueId": "1",
        "leagueName": "Test", "rosterId": "7", "username": "u",
        "currentWeek": 8, "sources": {}, "state": "complete", "validation": None,
        "scoringWeights": {"pts": 1.0},
        "scheduleWeeksByDate": {"2026-12-11": 8, "2026-12-12": 8},
        "people": people, "forecasts": forecasts, "results": {}, "forms": {},
        "roster": roster,
    }


class ExactWeeklyProbabilityTest(unittest.TestCase):
    def test_audit_example_probability_formula_and_public_paths(self):
        expected = 1.0 - (0.75 * 0.5)
        self.assertEqual(weekly.strict_beat_probability(EXACT_GAMES, 20), expected)
        self.assertEqual(weekly.strict_beat_probability(EXACT_GAMES, 20), 0.625)
        self.assertAlmostEqual(weekly.maximum_cdf_at(EXACT_GAMES, 20), 0.375)

        result = weekly.simulate_weekly_paths(EXACT_GAMES, 20)
        self.assertEqual(result["pBeats"], 0.625)
        self.assertEqual(result["pathModelVersion"], "weekly-lockin-independent-2")
        self.assertEqual(result["probabilityMethod"], "exact_empirical_cdf")
        self.assertEqual(result["quantileConvention"],
                         "max_empirical_cdf_left_inverse")
        self.assertEqual(result["pathDraws"], 0)
        self.assertEqual(len(result["samples"]), 0)
        self.assertFalse(result["singleGame"])
        self.assertIsNone(result["roleCorrelation"])

        games = [
            {"gameId": "g1", "week": 8, "forecastBasis": "assumes_playing",
             "_draws": [10, 20, 20, 30]},
            {"gameId": "g2", "week": 8, "forecastBasis": "assumes_playing",
             "_draws": [20, 40]},
        ]
        item = model.comparisons(games, 20, 8)[0]
        self.assertEqual(item["pBeatsScoreIfPlaysSelectedGames"], 0.625)
        self.assertEqual(item["pathModelVersion"], "weekly-lockin-independent-2")
        self.assertEqual(item["probabilityMethod"], "exact_empirical_cdf")
        self.assertEqual(item["weeklyBestQuantileConvention"],
                         "max_empirical_cdf_left_inverse")
        self.assertEqual(item["weeklyBestIfPlays"], result["weeklyBest"])

        # Saved Lock-In decision odds use the same exact implementation.
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "exact.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                snapshot = lock_snapshot(stamp, {"p1": [
                    lock_game("g1", week=8, day="2026-12-11",
                              tipoff="2026-12-12T00:00:00Z",
                              draws=(10, 20, 20, 30), issued_at=stamp),
                    lock_game("g2", week=8, day="2026-12-12",
                              tipoff="2026-12-13T00:00:00Z",
                              draws=(20, 40), issued_at=stamp),
                ]})
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="g1,g2",
                    eligibility_source="sleeper_verified")
                self.assertEqual(
                    decision["odds"]["pBeatsScoreIfPlaysSelectedGames"], 0.625)
                self.assertEqual(decision["odds"]["pathModelVersion"],
                                 "weekly-lockin-independent-2")
                self.assertEqual(decision["odds"]["probabilityMethod"],
                                 "exact_empirical_cdf")
                self.assertEqual(decision["odds"]["weeklyBestIfPlays"],
                                 result["weeklyBest"])
            finally:
                db.close()

    def test_ties_negative_scores_zero_and_duplicate_draws(self):
        # Ties never beat: count(draw <= score) includes every equal draw.
        self.assertEqual(weekly.strict_beat_probability(
            [{"gameId": "g", "draws": [20, 20, 30]}], 20), 1.0 / 3.0)
        self.assertEqual(weekly.strict_beat_probability(
            [{"gameId": "g", "draws": [20, 20, 20]}], 20), 0.0)
        two_ties = [
            {"gameId": "a", "draws": [20, 20, 40]},
            {"gameId": "b", "draws": [20, 20, 40]},
        ]
        # F_a(20)=2/3 and F_b(20)=2/3 => strict P(max > 20) = 1 - 4/9 = 5/9.
        self.assertAlmostEqual(
            weekly.strict_beat_probability(two_ties, 20), 5.0 / 9.0, places=12)

        # Negative scores use the same strict > rule.
        negative = [{"gameId": "g", "draws": [-10, -5, 0]}]
        self.assertAlmostEqual(
            weekly.strict_beat_probability(negative, -5), 1.0 / 3.0)
        self.assertEqual(
            weekly.simulate_weekly_paths(negative, -5)["pBeats"], 1.0 / 3.0)

        # Zero-valued draws are real draws (duplicates count in N); empty draws
        # are not a usable distribution and are rejected explicitly.
        zero_valued = [{"gameId": "g", "draws": [0, 0, 10]}]
        self.assertAlmostEqual(
            weekly.strict_beat_probability(zero_valued, 0), 1.0 / 3.0)
        self.assertEqual(
            weekly.simulate_weekly_paths(zero_valued, 0)["pBeats"], 1.0 / 3.0)
        with self.assertRaises(ValueError):
            weekly.strict_beat_probability(
                [{"gameId": "g", "draws": []}], 0)
        with self.assertRaises(ValueError):
            weekly.strict_beat_probability(
                [{"gameId": "g", "draws": None}], 0)
        with self.assertRaises(ValueError):
            weekly.strict_beat_probability(
                [{"gameId": "g", "draws": [1.0, float("nan")]}], 0)
        with self.assertRaises(ValueError):
            weekly.strict_beat_probability(
                [{"gameId": "g", "draws": [1.0]},
                 {"gameId": "g", "draws": [2.0]}], 0)
        with self.assertRaises(ValueError):
            weekly.strict_beat_probability(EXACT_GAMES, float("inf"))

    def test_no_usable_games_null_and_one_game_inherits_marginal(self):
        empty = weekly.simulate_weekly_paths([], 20)
        self.assertIsNone(empty["pBeats"])
        self.assertIsNone(empty["weeklyBest"])
        self.assertIsNone(weekly.strict_beat_probability([], 20))
        self.assertIsNone(weekly.maximum_cdf_at([], 20))
        self.assertEqual(empty["pathModelVersion"], "weekly-lockin-independent-2")
        self.assertEqual(empty["pathModelVersion"], weekly.INDEPENDENT_PATH_VERSION)
        self.assertEqual(empty["pathDraws"], 0)
        self.assertFalse(empty["singleGame"])
        self.assertEqual(len(empty["maxDistribution"]["support"]), 0)

        single_draws = [10, 20, 20, 30]
        single = weekly.simulate_weekly_paths(
            [{"gameId": "g1", "draws": single_draws}], 20)
        self.assertTrue(single["singleGame"])
        self.assertEqual(single["pBeats"], 0.25)
        self.assertEqual(single["weeklyBest"], weekly.quantiles(single_draws))
        self.assertEqual(single["weeklyBest"], {
            "p10": 13.0, "p25": 17.5, "p50": 20.0,
            "p75": 22.5, "p90": 27.0})
        self.assertEqual(single["quantileConvention"], "linear_type7_marginal")
        self.assertEqual(single["pathDraws"], len(single_draws))
        self.assertEqual(single["pathModelVersion"], "weekly-lockin-independent-2")
        np.testing.assert_allclose(single["samples"], np.asarray(single_draws))

        games = [
            {"gameId": "g1", "week": 8, "forecastBasis": "assumes_playing",
             "_draws": single_draws},
            {"gameId": "g2", "week": 8, "forecastBasis": "unavailable",
             "_draws": None},
            {"gameId": "g3", "week": 8, "forecastBasis": "official_status_zero"},
        ]
        no_usable = model.comparisons(games[1:], 20, 8)[0]
        self.assertIsNone(no_usable["pBeatsScoreIfPlaysSelectedGames"])
        self.assertIsNone(no_usable["weeklyBestIfPlays"])
        self.assertEqual(no_usable["selectedGameIds"], [])
        self.assertEqual(no_usable["pathModelVersion"], "weekly-lockin-independent-2")
        self.assertIsNone(no_usable["weeklyBestQuantileConvention"])
        single_item = model.comparisons(games[:1], 20, 8)[0]
        self.assertEqual(single_item["weeklyBestIfPlays"],
                         weekly.quantiles(single_draws))
        self.assertEqual(single_item["weeklyBestQuantileConvention"],
                         "linear_type7_marginal")
        self.assertEqual(single_item["pBeatsScoreIfPlaysSelectedGames"], 0.25)

    def test_exact_probability_matches_seeded_monte_carlo_within_tolerance(self):
        # Deterministic reproduction of the prior independent Monte Carlo
        # convention (uniform index per game/path) compared with the exact CDF.
        rng = np.random.default_rng(20261221)
        n_paths = 20000
        best = None
        for game in EXACT_GAMES:
            draws = np.sort(np.asarray(game["draws"], dtype=float))
            positions = rng.integers(0, len(draws), size=n_paths)
            scores = draws[positions]
            best = scores if best is None else np.maximum(best, scores)
        monte_carlo = float(np.mean(best > 20))
        exact = weekly.strict_beat_probability(EXACT_GAMES, 20)
        self.assertEqual(exact, 0.625)
        self.assertLess(abs(monte_carlo - exact), 0.015)
        # Exact outputs are invariant to the legacy n_paths parameter.
        for n_paths_argument in (1, 100, 5000):
            result = weekly.simulate_weekly_paths(
                EXACT_GAMES, 20, n_paths=n_paths_argument)
            self.assertEqual(result["pBeats"], exact)
            self.assertEqual(result["weeklyBest"], {
                "p10": 20.0, "p25": 20.0, "p50": 30.0,
                "p75": 40.0, "p90": 40.0})
            self.assertEqual(result["pathDraws"], 0)

    def test_exact_max_support_cdf_and_quantile_convention(self):
        distribution = weekly.max_distribution(EXACT_GAMES)
        self.assertEqual(distribution["gameIds"], ["g1", "g2"])
        np.testing.assert_allclose(
            distribution["support"], [10.0, 20.0, 30.0, 40.0])
        np.testing.assert_allclose(
            distribution["cdf"], [0.0, 0.375, 0.5, 1.0])
        np.testing.assert_allclose(
            distribution["pmf"], [0.0, 0.375, 0.125, 0.5])
        self.assertEqual(distribution["drawCounts"], {"g1": 4, "g2": 2})
        # F_max endpoint and strict endpoints.
        for score, expected_cdf in ((-100, 0.0), (9.9, 0.0), (10, 0.0),
                                    (19.9, 0.0), (20, 0.375), (30, 0.5),
                                    (39.9, 0.5), (40, 1.0), (100, 1.0)):
            self.assertEqual(weekly.maximum_cdf_at(EXACT_GAMES, score),
                             expected_cdf)
        self.assertEqual(weekly.strict_beat_probability(EXACT_GAMES, -100), 1.0)
        self.assertEqual(weekly.strict_beat_probability(EXACT_GAMES, 100), 0.0)

        # Multi-game quantiles: lower generalized inverse of the product CDF,
        # i.e. the smallest support value with F_max(x) >= p.
        result = weekly.simulate_weekly_paths(EXACT_GAMES, 20)
        support = distribution["support"]
        cdf = distribution["cdf"]
        expected_quantiles = {}
        expected_raw = []
        for level, name in zip(weekly.QUANTILE_LEVELS, weekly.QUANTILE_NAMES):
            index = int(np.searchsorted(cdf, level, side="left"))
            value = float(support[index])
            expected_raw.append(value)
            expected_quantiles[name] = round(value, 2)
        self.assertEqual(result["weeklyBest"], expected_quantiles)
        self.assertEqual(result["weeklyBest"], {
            "p10": 20.0, "p25": 20.0, "p50": 30.0,
            "p75": 40.0, "p90": 40.0})
        self.assertEqual(result["weeklyBestQuantileValues"], expected_raw)
        self.assertEqual(
            weekly.max_distribution_quantiles(distribution), expected_raw)

    def test_many_games_log_stability_and_exact_endpoints(self):
        # Many independent games with probability 1/1000 of beating at score 0.
        games = [
            {"gameId": f"g{index:04d}", "draws": [0] * 999 + [1]}
            for index in range(50)
        ]
        expected = -math.expm1(50 * math.log(0.999))
        probability = weekly.strict_beat_probability(games, 0)
        self.assertAlmostEqual(probability, expected, places=15)
        self.assertEqual(
            weekly.simulate_weekly_paths(games, 0)["pBeats"], probability)
        # Log product avoids underflow for extremely small individual F_i.
        many = [
            {"gameId": f"g{index:04d}", "draws": [0] * 9 + [10]}
            for index in range(200)
        ]
        expected_many = -math.expm1(200 * math.log(0.9))
        self.assertAlmostEqual(
            weekly.strict_beat_probability(many, 5), expected_many, places=14)
        self.assertAlmostEqual(
            weekly.simulate_weekly_paths(many, 5)["pBeats"],
            expected_many, places=14)
        # Exact endpoints for any number of games.
        self.assertEqual(weekly.strict_beat_probability(games, -1), 1.0)
        self.assertEqual(weekly.strict_beat_probability(games, 1), 0.0)
        self.assertEqual(weekly.strict_beat_probability(games, 100), 0.0)
        # Distribution support and CDF stay sorted, monotone and end at 1.
        distribution = weekly.simulate_weekly_paths(games, 0)["maxDistribution"]
        self.assertTrue(np.all(np.diff(distribution["support"]) >= 0))
        self.assertTrue(np.all(np.diff(distribution["cdf"]) >= -1e-15))
        self.assertEqual(distribution["cdf"][-1], 1.0)
        self.assertEqual(distribution["support"][-1], 1.0)

    def test_determinism_no_sampling_and_shared_role_unchanged(self):
        calls = []
        original = np.random.default_rng

        def guard(*args, **kwargs):
            calls.append(args)
            raise AssertionError("independent exact path must not sample RNG")

        with mock.patch.object(np.random, "default_rng", side_effect=guard):
            first = weekly.simulate_weekly_paths(EXACT_GAMES, 20, n_paths=7)
            second = weekly.simulate_weekly_paths(
                list(reversed(EXACT_GAMES)), 20, n_paths=9999, seed=12345)
            self.assertEqual(calls, [])
        self.assertEqual(first["pBeats"], second["pBeats"])
        self.assertEqual(first["weeklyBest"], second["weeklyBest"])
        np.testing.assert_allclose(
            first["maxDistribution"]["cdf"], second["maxDistribution"]["cdf"])
        self.assertEqual(first["pathDraws"], 0)
        self.assertEqual(len(first["samples"]), 0)
        # n_paths validation is preserved for the multi-game API.
        with self.assertRaises(ValueError):
            weekly.simulate_weekly_paths(EXACT_GAMES, 20, n_paths=0)

        # Shared-role challenger still uses its seeded simulation and separate
        # path version; repeated calls are bit-for-bit identical.
        with mock.patch.object(np.random, "default_rng", side_effect=original):
            shared = weekly.simulate_weekly_paths(
                EXACT_GAMES, 20, path_model="shared_role", n_paths=500, seed=3)
            repeated = weekly.simulate_weekly_paths(
                EXACT_GAMES, 20, path_model="shared_role", n_paths=500, seed=3)
        self.assertEqual(shared["pathModelVersion"], weekly.SHARED_ROLE_PATH_VERSION)
        self.assertEqual(shared["pathModelVersion"], "weekly-lockin-shared-role-1")
        self.assertEqual(shared["pBeats"], repeated["pBeats"])
        self.assertEqual(shared["weeklyBest"], repeated["weeklyBest"])
        self.assertEqual(shared["pathDraws"], 500)
        self.assertEqual(len(shared["samples"]), 500)
        self.assertEqual(shared["roleCorrelation"], weekly.SHARED_ROLE_CORRELATION)
        self.assertNotIn("probabilityMethod", shared)
        # Independent exact probability differs from a finite seeded shared
        # simulation but shared-role remains the experimental challenger.
        self.assertNotEqual(shared["pathModelVersion"],
                            weekly.INDEPENDENT_PATH_VERSION)

    def test_weekly_validation_independent_arm_is_exact(self):
        week = 8
        from datetime import date
        from .context import TeamHistory
        from .test_form_replay import (
            TEAM_NUMERIC, _played_row, _schedule, _scheduled_game)
        g1, g2 = "0022600801", "0022600802"
        game1, teams = _scheduled_game(g1, day="2026-12-08", week=week)
        game2, _ = _scheduled_game(g2, day="2026-12-09", week=week)
        schedule = _schedule([game1, game2], teams=teams,
                             week_starts={week: date(2026, 12, 7)})
        case = {
            "playerId": "p1", "week": week, "weekStart": "2026-12-07",
            "targetRows": [
                _played_row(g1, "2026-12-08", player="p1"),
                _played_row(g2, "2026-12-09", player="p1"),
            ],
            "priorPlayed": [],
        }
        forecasts = {
            g1: {"forecastBasis": "assumes_playing",
                 "_draws": [10.0, 20.0, 20.0, 30.0]},
            g2: {"forecastBasis": "assumes_playing", "_draws": [20.0, 40.0]},
        }
        from . import replay_origin

        def fake_identity(_evidence, *, player_id, game_id, target_date):
            return {
                "version": replay_origin.ORIGIN_IDENTITY_VERSION,
                "playerId": player_id, "gameId": game_id,
                "targetDate": target_date,
                "origin": "2026-12-07T12:00:00+00:00",
                "team": "10", "opponent": "20", "homeAway": 1,
                "confirmed": True, "scheduleAuthoritative": True,
                "scheduledTipoff": "2026-12-08T23:00:00+00:00",
                "reasons": [],
            }

        with mock.patch.object(
                replay_origin, "resolve_origin_identity",
                side_effect=fake_identity), mock.patch.object(
                replay_origin, "resolve_grading_target",
                return_value={"usable": True}), mock.patch.object(
                replay_origin, "production_forecast",
                side_effect=lambda _e, *, player_id, game, **kwargs: forecasts[game["id"]]):
            evaluated = weekly_validation._evaluate_case(
                case, schedule, {"pts": 0.5}, {}, TeamHistory([]),
                [20.0, 22.0], {}, evidence={})
        self.assertTrue(evaluated["usable"])
        independent = evaluated["arms"]["independent"]
        self.assertEqual(independent["pathModelVersion"],
                         "weekly-lockin-independent-2")
        self.assertEqual(independent["probabilityMethod"], "exact_empirical_cdf")
        self.assertEqual(independent["weeklyBestQuantileConvention"],
                         "max_empirical_cdf_left_inverse")
        self.assertEqual(independent["pBeatsByThreshold"]["20.0"], 0.625)
        self.assertEqual(independent["weeklyBestIfPlays"], {
            "p10": 20.0, "p25": 20.0, "p50": 30.0,
            "p75": 40.0, "p90": 40.0})
        self.assertEqual(independent["pathDraws"], 0)
        # Shared-role arm remains seeded simulation at its own path version.
        shared = evaluated["arms"]["shared_role"]
        self.assertEqual(shared["pathModelVersion"], "weekly-lockin-shared-role-1")
        self.assertEqual(shared["pathDraws"], weekly_validation.WEEKLY_GATE[
            "weeklyPathDraws"])
        self.assertEqual(shared["roleCorrelation"], 0.40)

    def test_player_roster_record_and_replay_parity(self):
        snapshot = _player_snapshot(players=("p1", "p2"))
        selected = ["g1", "g2"]
        player = service.player_view(
            snapshot, "p1", threshold=20, week=8, selected_ids=selected)
        player_item = player["lockInComparisons"][0]
        self.assertEqual(player_item["pBeatsScoreIfPlaysSelectedGames"], 0.625)
        self.assertEqual(player_item["selectedGameIds"], selected)
        self.assertEqual(player_item["pathModelVersion"],
                         "weekly-lockin-independent-2")

        roster = service.roster_view(
            snapshot, threshold=20, week=8, selected_ids=selected)
        by_player = {row["playerId"]: row for row in roster["players"]}
        for pid in ("p1", "p2"):
            item = by_player[pid]["lockInComparisons"][0]
            self.assertEqual(item["pBeatsScoreIfPlaysSelectedGames"], 0.625)
            self.assertEqual(item["selectedGameIds"], selected)
            self.assertEqual(item["weeklyBestIfPlays"],
                             player_item["weeklyBestIfPlays"])

        # Saved decision record uses the same game set/odds.
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "parity.db")
            try:
                stamp = snapshot["issuedAt"]
                lock_snapshot_value = {
                    key: snapshot[key]
                    for key in ("leagueId", "rosterId", "issuedAt",
                                "modelVersion", "scoringVersion",
                                "scoringWeights", "roster", "forecasts")
                }
                db.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?)",
                    ("1", "7", stamp, pack(lock_snapshot_value)))
                db.commit()
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="g1,g2",
                    eligibility_source="sleeper_verified")
                odds = decision["odds"]
                self.assertEqual(odds["selectedGameIds"], selected)
                self.assertEqual(odds["pBeatsScoreIfPlaysSelectedGames"], 0.625)
                self.assertEqual(odds["weeklyBestIfPlays"],
                                 player_item["weeklyBestIfPlays"])
                self.assertEqual(odds["pathModelVersion"],
                                 "weekly-lockin-independent-2")
                replay = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="g1,g2",
                    eligibility_source="sleeper_verified")
                self.assertTrue(replay["idempotentReplay"])
                self.assertEqual(replay["decisionId"], decision["decisionId"])
                self.assertEqual(replay["odds"], odds)
            finally:
                db.close()

        # Weekly replay arms use the same exact distribution for the same
        # two-game set (per-game conditional draws).
        per_game = {
            gid: {arm: {"available": True, "source": "synthetic",
                        "draws": np.asarray(draws, dtype=float)}
                   for arm in fr.ARMS}
            for gid, draws in (
                ("g1", [10.0, 20.0, 20.0, 30.0]),
                ("g2", [20.0, 40.0]),
            )
        }
        arm = fr._build_weekly_arm_paths(
            arm="deployedProduction", per_game_arms=per_game,
            selected_game_ids=selected, week=8, week_seed_value=99)
        self.assertTrue(arm["available"])
        self.assertEqual(arm["pathModelVersion"], "weekly-lockin-independent-2")
        self.assertAlmostEqual(arm["pBeats"], 0.625)
        self.assertEqual(arm["weeklyBestIfPlays"],
                         player_item["weeklyBestIfPlays"])
        self.assertIsNone(arm["draws"])
        self.assertEqual(arm["pathDraws"], 0)
        metrics = fr.arm_draw_metrics(
            arm["maxDistribution"], 25.0, [20.0, 22.0])
        self.assertAlmostEqual(metrics["predictedBeatByThreshold"]["20.0"],
                               0.625)
        self.assertEqual(metrics["probabilityMethod"], "exact_empirical_cdf")

    def test_saved_decision_odds_remain_immutable_and_saved_probability_graded(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "immutable.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                snapshot = lock_snapshot(stamp, {"p1": [
                    lock_game("g1", week=8, day="2026-12-11",
                              tipoff="2026-12-12T00:00:00Z",
                              draws=(10, 20, 20, 30), issued_at=stamp),
                    lock_game("g2", week=8, day="2026-12-12",
                              tipoff="2026-12-13T00:00:00Z",
                              draws=(20, 40), issued_at=stamp),
                ]})
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="g1,g2",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                decision_id = decision["decisionId"]
                self.assertEqual(
                    decision["odds"]["pBeatsScoreIfPlaysSelectedGames"], 0.625)

                # Simulate a legacy saved decision issued by the previous
                # Monte Carlo independent path: its immutable odds/distribution
                # (0.5) must be graded as saved, never recomputed to 0.625.
                legacy_odds = dict(decision["odds"])
                legacy_odds["pBeatsScoreIfPlaysSelectedGames"] = 0.5
                legacy_odds["pathModelVersion"] = "weekly-lockin-independent-1"
                legacy_odds.pop("probabilityMethod", None)
                legacy_odds["weeklyBestIfPlays"] = {
                    "p10": 15.0, "p25": 20.0, "p50": 25.0,
                    "p75": 30.0, "p90": 35.0,
                }
                stored_text = json.dumps(legacy_odds, sort_keys=True)
                db.execute(
                    "UPDATE lock_in_decisions SET odds=? WHERE decision_id=?",
                    (stored_text, decision_id))
                db.commit()

                def resolver(_db, _decision, game_input, _now):
                    game_id = game_input["gameId"]
                    return {
                        "status": "played", "played": True,
                        "realizedFpts": 25.0 if game_id == "g1" else 15.0,
                        "realizedRawFpts": 25.0 if game_id == "g1" else 15.0,
                        "beat": game_id == "g1",
                        "appearanceStatus": "played",
                        "appearanceDate": game_input["date"],
                        "verifiedTipoff": game_input["tipoff"],
                        "actualWeek": 8, "timingVerified": True,
                        "weekAssignmentVerified": True,
                        "source": "synthetic_resolver",
                        "reschedulePendingVerification": False,
                    }

                graded = lock_in.finalize(
                    db, decision_id, resolver=resolver,
                    now="2026-12-14T00:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertEqual(
                    graded["weekly"]["pBeatsScoreIfPlaysSelectedGames"], 0.5)
                self.assertEqual(graded["weekly"]["pathModelVersion"],
                                 "weekly-lockin-independent-1")
                self.assertEqual(
                    graded["weekly"]["provenance"]["savedProbabilitySource"],
                    "saved_decision_odds")
                self.assertEqual(
                    graded["weekly"]["provenance"]["savedProbabilityPathVersion"],
                    "weekly-lockin-independent-1")
                # Stored odds and distributions are unchanged by finalization.
                stored = json.loads(db.execute(
                    "SELECT odds FROM lock_in_decisions WHERE decision_id=?",
                    (decision_id,)).fetchone()[0])
                self.assertEqual(stored, legacy_odds)
                # New comparisons for the same request use exact probability.
                games = [
                    {"gameId": "g1", "week": 8,
                     "forecastBasis": "assumes_playing",
                     "_draws": [10, 20, 20, 30]},
                    {"gameId": "g2", "week": 8,
                     "forecastBasis": "assumes_playing",
                     "_draws": [20, 40]},
                ]
                fresh = model.comparisons(games, 20, 8)[0]
                self.assertEqual(
                    fresh["pBeatsScoreIfPlaysSelectedGames"], 0.625)
                self.assertEqual(fresh["pathModelVersion"],
                                 "weekly-lockin-independent-2")
            finally:
                db.close()

    def test_missing_and_unavailable_inputs_are_explicit(self):
        games = [
            {"gameId": "g1", "week": 8, "forecastBasis": "assumes_playing",
             "_draws": [10, 20, 20, 30]},
            {"gameId": "g2", "week": 8, "forecastBasis": "unavailable",
             "_draws": None},
            {"gameId": "g3", "week": 8, "forecastBasis": "official_status_zero"},
        ]
        items = model.comparisons(games, 20, 8, ["g1", "g2", "g3", "g999"],
                                  game_set_context={} if game_sets else None) \
            if game_sets else model.comparisons(games, 20, 8,
                                                ["g1", "g2", "g3"])
        if not items:
            # Baseline explicit unknown-only request drops unknown tokens.
            items = model.comparisons(games, 20, 8, ["g1", "g2", "g3"])
        item = items[0]
        self.assertEqual(item["selectedGameIds"], ["g1"])
        self.assertEqual(item["pBeatsScoreIfPlaysSelectedGames"], 0.25)
        self.assertEqual(item["pathModelVersion"], "weekly-lockin-independent-2")
        if game_sets is not None:
            self.assertEqual(item["requestedGameIds"],
                             ["g1", "g2", "g3", "g999"])
            self.assertEqual(item["usableGameIds"], ["g1"])
            self.assertEqual(item["unavailableGameIds"], ["g2"])
            self.assertEqual(item["officialStatusZeroGameIds"], ["g3"])
            self.assertEqual(item["unrecognizedGameIds"], ["g999"])
            self.assertEqual(item["coverageStatus"], "partial")
            self.assertEqual(item["probabilityStatus"], "available")
            self.assertEqual(item["probabilityGameIds"], ["g1"])
            self.assertIn("g999", item["missingGameIds"])
            # An absent-draw assumed-playing row is explicit too.
            absent = dict(games[0], gameId="g4")
            absent.pop("_draws")
            absent_item = model.comparisons(
                [games[0], absent], 20, 8, ["g1", "g4"])[0]
            self.assertEqual(absent_item["absentDrawGameIds"], ["g4"])
            self.assertEqual(absent_item["missingGameIds"], ["g4"])
            self.assertEqual(absent_item["coverageStatus"], "partial")
            self.assertEqual(absent_item["pBeatsScoreIfPlaysSelectedGames"], 0.25)
            zero_only = model.comparisons(
                [games[2]], -5, 8, ["g3"])[0]
            self.assertIsNone(zero_only["pBeatsScoreIfPlaysSelectedGames"])
            self.assertIsNone(zero_only["weeklyBestIfPlays"])
            self.assertEqual(zero_only["coverageStatus"], "unavailable")
            self.assertEqual(zero_only["probabilityStatus"], "unavailable")
            self.assertEqual(zero_only["officialStatusZeroGameIds"], ["g3"])
        else:
            self.assertEqual(item["missingGameIds"], ["g2"])

    def test_a19b_synthetic_fixture_cases_and_hashes(self):
        fixture_path = (Path(__file__).parent / "fixtures" / "a19b"
                        / "exact_weekly_probability_fixture.json")
        fixture = json.loads(fixture_path.read_text())
        self.assertTrue(fixture["syntheticOnly"])
        self.assertTrue(fixture["notRealEvidence"])
        self.assertEqual(fixture["fixtureVersion"],
                         "a19b-exact-weekly-probability-fixture-1")
        contract = fixture["contract"]
        self.assertEqual(contract["pathModelVersion"],
                         weekly.INDEPENDENT_PATH_VERSION)
        self.assertEqual(contract["probabilityMethod"],
                         weekly.INDEPENDENT_PROBABILITY_METHOD)
        self.assertEqual(contract["singleGameQuantileConvention"],
                         weekly.INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION)
        self.assertEqual(contract["multiGameQuantileConvention"],
                         weekly.INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION)
        self.assertEqual(contract["sharedRolePathModelVersion"],
                         weekly.SHARED_ROLE_PATH_VERSION)
        for case in fixture["cases"]:
            with self.subTest(case=case["name"]):
                result = weekly.simulate_weekly_paths(
                    case["games"], case["scoreToBeat"])
                expected = case["expected"]
                if "pBeats" in expected:
                    if expected["pBeats"] is None:
                        self.assertIsNone(result["pBeats"])
                    else:
                        self.assertAlmostEqual(result["pBeats"],
                                               expected["pBeats"], places=12)
                if "weeklyBest" in expected:
                    if expected["weeklyBest"] is None:
                        self.assertIsNone(result["weeklyBest"])
                    else:
                        self.assertEqual(result["weeklyBest"],
                                         expected["weeklyBest"])
                for key in ("pathModelVersion", "probabilityMethod",
                            "pathDraws", "singleGame", "quantileConvention"):
                    if key in expected:
                        self.assertEqual(result[key], expected[key])
                distribution = result["maxDistribution"]
                for key, target in (("support", "support"), ("cdf", "cdf"),
                                    ("pmf", "pmf")):
                    if target in expected:
                        np.testing.assert_allclose(
                            distribution[key], expected[target], rtol=0, atol=1e-12)
        legacy = fixture["legacySavedDecisionDistinction"]
        self.assertEqual(legacy["savedProbability"], 0.5)
        self.assertEqual(legacy["newExactComparisonProbability"], 0.625)
        self.assertEqual(legacy["gradedProbabilityMustEqualSaved"], 0.5)
        self.assertEqual(legacy["gradedProbabilitySource"],
                         "saved_decision_odds")

    def test_openapi_and_docs_record_path_version_and_convention(self):
        root = Path(__file__).resolve().parent
        spec = json.loads((root / "openapi.json").read_text())
        schema = spec["components"]["schemas"]["WeeklyPathComparison"]
        self.assertIn("weekly-lockin-independent-2",
                      schema["properties"]["pathModelVersion"]["enum"])
        self.assertIn("probabilityMethod", schema["properties"])
        self.assertIn("weeklyBestQuantileConvention", schema["properties"])
        convention = schema["properties"]["weeklyBestQuantileConvention"]["enum"]
        self.assertIn("linear_type7_marginal", convention)
        self.assertIn("max_empirical_cdf_left_inverse", convention)
        description = schema["description"]
        self.assertIn("weekly-lockin-independent-2", description)
        self.assertIn("no Monte Carlo sampling", description)
        runbook = (root.parent / "plan" / "runbook.md").read_text()
        usage = (root.parent / "usage.md").read_text()
        for text in (runbook, usage):
            self.assertIn("weekly-lockin-independent-2", text)
            self.assertIn("max_empirical_cdf_left_inverse", text)
            self.assertIn("0.625", text)


@unittest.skipUnless(game_sets is not None,
                     "requires integrated A19a game_sets coverage contract")
class IntegratedA19aParityTest(unittest.TestCase):
    def test_comparison_record_and_replay_share_game_set_and_coverage(self):
        snapshot = _player_snapshot(players=("p1", "p2"))
        # p2 lacks g2 forecast so a shared roster request commits usable odds
        # only for each player's applicable games and reports omissions.
        snapshot["forecasts"]["p2"] = [
            game for game in snapshot["forecasts"]["p2"]
            if game["gameId"] == "g1"
        ]
        # p1 has an explicit unavailable forecast for g3; g999 is unknown.
        snapshot["forecasts"]["p1"].append({
            "gameId": "g3", "date": "2026-12-13", "week": 8,
            "tipoff": "2026-12-13T23:00:00+00:00",
            "forecastBasis": "unavailable", "forecastId": "f-p1-g3",
            "issuedAt": snapshot["issuedAt"], "_draws": None,
            "projectedFpts": None,
        })
        requested = ["g1", "g2", "g3", "g999"]
        player = service.player_view(
            snapshot, "p1", threshold=20, week=8, selected_ids=requested)
        item = player["lockInComparisons"][0]
        self.assertEqual(item["requestedGameIds"], requested)
        self.assertEqual(item["usableGameIds"], ["g1", "g2"])
        self.assertEqual(item["unavailableGameIds"], ["g3"])
        self.assertEqual(item["unrecognizedGameIds"], ["g999"])
        self.assertEqual(item["coverageStatus"], "partial")
        self.assertEqual(item["pBeatsScoreIfPlaysSelectedGames"], 0.625)
        roster = service.roster_view(
            snapshot, threshold=20, week=8, selected_ids=requested)
        by_player = {row["playerId"]: row for row in roster["players"]}
        p1_item = by_player["p1"]["lockInComparisons"][0]
        p2_item = by_player["p2"]["lockInComparisons"][0]
        self.assertEqual(p1_item["usableGameIds"], ["g1", "g2"])
        self.assertEqual(p1_item["pBeatsScoreIfPlaysSelectedGames"], 0.625)
        self.assertEqual(p2_item["usableGameIds"], ["g1"])
        self.assertEqual(p2_item["notApplicableGameIds"], ["g2", "g3"])
        self.assertEqual(p2_item["unrecognizedGameIds"], ["g999"])
        self.assertEqual(p2_item["coverageStatus"], "partial")
        self.assertEqual(
            p2_item["pBeatsScoreIfPlaysSelectedGames"],
            round(float(np.mean(np.asarray([10, 20, 20, 30]) > 20)), 5))
        self.assertEqual(p1_item["pathModelVersion"],
                         "weekly-lockin-independent-2")

        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "integrated.db")
            try:
                stamp = snapshot["issuedAt"]
                lock_value = {
                    key: snapshot[key]
                    for key in ("leagueId", "rosterId", "issuedAt",
                                "modelVersion", "scoringVersion",
                                "scoringWeights", "roster", "forecasts")
                }
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "7", stamp, pack(lock_value)))
                db.commit()
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="g1,g2,g3",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                odds = decision["odds"]
                self.assertEqual(odds["requestedGameIds"],
                                 ["g1", "g2", "g3"])
                self.assertEqual(odds["usableGameIds"], ["g1", "g2"])
                self.assertEqual(odds["unavailableGameIds"], ["g3"])
                self.assertEqual(odds["coverageStatus"], "partial")
                self.assertEqual(odds["pBeatsScoreIfPlaysSelectedGames"], 0.625)
                self.assertEqual(odds["pathModelVersion"],
                                 "weekly-lockin-independent-2")
                # Replay grading keeps the same saved coverage and odds.
                def resolver(_db, _decision, game_input, _now):
                    return {
                        "status": "played", "played": True,
                        "realizedFpts": 25.0, "realizedRawFpts": 25.0,
                        "beat": True, "appearanceStatus": "played",
                        "appearanceDate": game_input["date"],
                        "verifiedTipoff": game_input["tipoff"],
                        "actualWeek": 8, "timingVerified": True,
                        "weekAssignmentVerified": True,
                        "source": "synthetic_resolver",
                        "reschedulePendingVerification": False,
                    }
                graded = lock_in.finalize(
                    db, decision["decisionId"], resolver=resolver,
                    now="2026-12-14T00:00:00+00:00")
                self.assertEqual(graded["requestedGameIds"],
                                 ["g1", "g2", "g3"])
                self.assertEqual(graded["usableGameIds"], ["g1", "g2"])
                self.assertEqual(graded["unavailableGameIds"], ["g3"])
                self.assertEqual(graded["coverageStatus"], "partial")
                self.assertEqual(
                    graded["weekly"]["pBeatsScoreIfPlaysSelectedGames"], 0.625)
                self.assertEqual(graded["weekly"]["pathModelVersion"],
                                 "weekly-lockin-independent-2")
                replay = fr.grade_decision(
                    db, {**decision, "results": decision.get("results") or []},
                    now="2026-12-14T00:00:00+00:00",
                    final_resolver=resolver)
                self.assertEqual(replay["gradeStatus"], "graded")
                self.assertEqual(replay["requestedGameIds"],
                                 ["g1", "g2", "g3"])
                self.assertEqual(replay["usableGameIds"], ["g1", "g2"])
                self.assertEqual(replay["coverageStatus"], "partial")
                self.assertEqual(
                    replay["weekly"]["pBeatsScoreIfPlaysSelectedGames"], 0.625)
                self.assertEqual(replay["weekly"]["pathModelVersion"],
                                 "weekly-lockin-independent-2")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
