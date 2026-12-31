"""Focused tests for Part II.2 robust online workload update.

Fixtures live in ``model/fixtures/prospective-2027/robust_workload/`` and are
synthetic (hand-built rows with verified quarter cells and counts); no outcome
data is read here except the tiny synthetic episode-grade fixture.  The audit
injections cover persistent minutes/opportunity increases and decreases, an
isolated overtime game, an early exit, a hot-shooting game, missing attempts,
verified zero attempts, duplicate/late/corrected finals, the simulator adapter
and the real Part I.2 episode grade.
"""
from __future__ import annotations

import copy
import json
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from model import challenger_robust_workload as rw
from model import episode_grade as eg
from model import online_role_eval as oe
from model import prospective_contract as pc

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "model/fixtures/prospective-2027/robust_workload/injections.json"
TEAM = "1610612746"
PLAYER = "p1"


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _pool(fx: dict) -> dict:
    return {"priors": fx["priorPriors"], "pools": {None: fx["leaguePool"]}}


def _params(fx: dict, **overrides) -> dict:
    params = rw.normalize_params(fx["params"])
    params["robust"].update(overrides)
    return params


def _scan(fx: dict, name: str, **overrides) -> dict:
    scenario = fx["scenarios"][name]
    params = _params(fx, **overrides)
    target_day = scenario["targetDay"]
    rows = rw._played_rows(scenario["rows"], target_day)
    baseline = rw._baseline(rows, rw._date(target_day), TEAM, _pool(fx), params)
    return rw.scan_state(rows, baseline, target_day, TEAM, params)


def _no_clear(**overrides) -> dict:
    base = {"persistence": 999, "evidenceThreshold": 999.0}
    base.update(overrides)
    return base


class RobustTriggerInjectionTests(unittest.TestCase):
    def test_persistent_minutes_increase_triggers_fast_forgetting(self):
        fx = _fixture()
        state = _scan(fx, "persistent_minutes_up")
        slow_only = _scan(fx, "persistent_minutes_up", **_no_clear())
        no_clip = _scan(fx, "persistent_minutes_up", clip=1e9)
        trigger = state["triggers"]["minutes"]
        self.assertTrue(trigger["triggered"])
        self.assertEqual(trigger["mode"], "fast")
        self.assertGreaterEqual(trigger["fastRows"], 3)
        # Fast forgetting moves the level toward the sustained 32-minute level
        # more than a slow-only update; clipping bounds each game's influence
        # so an unclipped update overshoots less/more in either direction.
        self.assertGreater(state["mHat"], slow_only["mHat"] + 0.5)
        self.assertGreater(state["mHat"], 24.0)
        self.assertNotEqual(round(state["mHat"], 3), round(no_clip["mHat"], 3))

    def test_persistent_minutes_decrease_triggers_fast_forgetting(self):
        fx = _fixture()
        state = _scan(fx, "persistent_minutes_down")
        slow_only = _scan(fx, "persistent_minutes_down", **_no_clear())
        trigger = state["triggers"]["minutes"]
        self.assertTrue(trigger["triggered"])
        self.assertEqual(trigger["mode"], "fast")
        self.assertGreaterEqual(trigger["fastRows"], 3)
        self.assertLess(state["mHat"], slow_only["mHat"] - 0.5)
        self.assertLess(state["mHat"], 28.0)

    def test_isolated_overtime_is_isolated_from_minutes_trigger(self):
        fx = _fixture()
        state = _scan(fx, "isolated_overtime")
        trigger = state["triggers"]["minutes"]
        # A 31-minute game (24 regulation + 7 overtime) after eight 24-minute
        # games must not look like a workload shift.
        self.assertFalse(trigger["triggered"])
        self.assertEqual(trigger["fastRows"], 0)
        self.assertEqual(trigger["run"], 0)
        self.assertEqual(state["ot"]["verifiedRows"], 9)
        self.assertAlmostEqual(state["mRegHat"], 23.99, delta=0.15)
        self.assertAlmostEqual(state["otHat"], 0.70, delta=0.15)
        self.assertLess(state["mHat"], 26.0)

    def test_overtime_unverified_is_flagged_and_cannot_trigger(self):
        fx = _fixture()
        state = _scan(fx, "overtime_unverified")
        trigger = state["triggers"]["minutes"]
        self.assertEqual(state["ot"]["unverifiedRows"], 1)
        self.assertEqual(state["ot"]["verifiedRows"], 8)
        self.assertFalse(trigger["triggered"])
        self.assertEqual(trigger["run"], 0)
        # The unverified 31-minute row is clipped and only enters at slow rate.
        unclipped = _scan(fx, "overtime_unverified", clip=1e9)
        self.assertLess(state["mRegHat"], unclipped["mRegHat"])

    def test_early_exit_is_clipped_and_does_not_trigger(self):
        fx = _fixture()
        state = _scan(fx, "early_exit")
        no_clip = _scan(fx, "early_exit", clip=1e9)
        trigger = state["triggers"]["minutes"]
        self.assertFalse(trigger["triggered"])
        self.assertEqual(trigger["run"], 1)
        self.assertEqual(trigger["fastRows"], 0)
        self.assertGreater(state["mHat"], no_clip["mHat"] + 1.5)
        self.assertGreater(state["mHat"], 27.0)

    def test_hot_shooting_game_is_clipped_and_keeps_conversion_slow(self):
        fx = _fixture()
        hot = _scan(fx, "hot_shooting")
        calm = _scan(fx, "hot_shooting_calm")
        hot_unclipped = _scan(fx, "hot_shooting", clip=1e9)
        # One hot game must not trigger fast opportunity forgetting.
        self.assertFalse(hot["triggers"]["minutes"]["triggered"])
        for channel in hot["triggers"]["rates"].values():
            self.assertFalse(channel["triggered"])
        # fga2 count (fga - fg3a) is unchanged by the hot shooting game.
        self.assertAlmostEqual(hot["rates"]["fga2"], calm["rates"]["fga2"], delta=1e-9)
        # fga3 per-minute rate moves only the clipped amount.
        self.assertGreater(hot["rates"]["fga3"], calm["rates"]["fga3"])
        self.assertLess(hot["rates"]["fga3"] - calm["rates"]["fga3"], 0.03)
        # Clipping limits the fga2 influence compared with an unclipped update.
        self.assertGreater(hot["rates"]["fga2"], hot_unclipped["rates"]["fga2"])
        # Slow exposure-weighted conversion moves at most a few percentage
        # points; the shooting percentage is not chased as a fast state.
        conversion_delta = [a - b for a, b in zip(hot["conversion"], calm["conversion"])]
        self.assertAlmostEqual(conversion_delta[0], 0.0, delta=0.02)
        self.assertLess(abs(conversion_delta[1]), 0.06)
        self.assertAlmostEqual(conversion_delta[2], 0.0, delta=0.01)

    def test_missing_opportunities_leave_state_untouched_but_minutes_update(self):
        fx = _fixture()
        state = _scan(fx, "missing_opportunities")
        scenario = fx["scenarios"]["missing_opportunities"]
        prefix_rows = rw._played_rows(scenario["rows"][:8], scenario["targetDay"])
        params = _params(fx)
        baseline = rw._baseline(prefix_rows, rw._date(scenario["targetDay"]),
                                TEAM, _pool(fx), params)
        prefix = rw.scan_state(prefix_rows, baseline, scenario["targetDay"],
                               TEAM, params)
        self.assertEqual(state["rowsUsed"], 9)
        # ast/oreb channels: same rate state, same exposure, same observed rows.
        for key in ("ast", "oreb"):
            self.assertAlmostEqual(state["rates"][key], prefix["rates"][key], delta=1e-12)
            self.assertAlmostEqual(state["rateStates"][key]["E"],
                                   prefix["rateStates"][key]["E"], delta=1e-12)
            self.assertAlmostEqual(state["rateStates"][key]["S"],
                                   prefix["rateStates"][key]["S"], delta=1e-12)
        # fga fields were present in the 28-minute game, so those channels moved.
        self.assertNotAlmostEqual(state["rates"]["fga2"], prefix["rates"]["fga2"], delta=1e-6)
        # Minutes channels are evidence channels; the 28-minute game updates them.
        self.assertGreater(state["mHat"], prefix["mHat"] + 0.1)

    def test_verified_zero_attempts_are_zero_events_with_actual_exposure(self):
        fx = _fixture()
        zero = _scan(fx, "verified_zero_attempts")
        missing = _scan(fx, "missing_attempts")
        inspect = {"fga": 0, "fg3a": 0, "fta": 0, "ast": 0, "oreb": 0, "dreb": 0,
                   "stl": 0, "blk": 0, "tov": 0}
        for key in rw.RATE_STATS:
            self.assertEqual(rw.stat_observation(inspect, key), 0.0)
        # Present zeros are observed: 4 extra zero-attempt games add actual
        # exposure and pull the fga2 rate down.
        self.assertEqual(zero["rowsUsed"], 10)
        self.assertEqual(missing["rowsUsed"], 10)
        self.assertLess(zero["rates"]["fga2"], missing["rates"]["fga2"])
        # Fast forgetting after four verified zero games shrinks effective
        # exposure; with clearing disabled the same four games add exposure
        # that missing rows never add.
        clear_default = _scan(fx, "verified_zero_attempts", **_no_clear())
        self.assertGreater(clear_default["rateExposures"]["fga2"],
                           missing["rateExposures"]["fga2"] + 30.0)
        self.assertAlmostEqual(missing["rateStates"]["fga2"]["E"], 88.59339, delta=1e-4)
        # Missing fga leaves the channel completely untouched.
        scenario = fx["scenarios"]["missing_attempts"]
        prefix_rows = rw._played_rows(scenario["rows"][:6], scenario["targetDay"])
        params = _params(fx)
        baseline = rw._baseline(prefix_rows, rw._date(scenario["targetDay"]),
                                TEAM, _pool(fx), params)
        prefix = rw.scan_state(prefix_rows, baseline, scenario["targetDay"],
                               TEAM, params)
        self.assertAlmostEqual(missing["rates"]["fga2"], prefix["rates"]["fga2"], delta=1e-12)
        self.assertAlmostEqual(missing["rateStates"]["fga2"]["E"],
                               prefix["rateStates"]["fga2"]["E"], delta=1e-12)
        self.assertEqual(rw.stat_observation({"fga": None, "fg3a": 0}, "fga2"), None)
        self.assertEqual(rw.stat_observation({"fga": 8, "fg3a": None}, "fga2"), None)

    def test_minutes_parts_and_quarter_evidence(self):
        fx = _fixture()
        ot_row = fx["scenarios"]["isolated_overtime"]["rows"][-1]
        reg, ot, verified = rw.minutes_parts(ot_row, 31.0)
        self.assertTrue(verified)
        self.assertAlmostEqual(reg, 24.0, delta=1e-6)
        self.assertAlmostEqual(ot, 7.0, delta=1e-6)
        bad = fx["scenarios"]["overtime_unverified"]["rows"][-1]
        reg2, ot2, verified2 = rw.minutes_parts(bad, 31.0)
        self.assertFalse(verified2)
        self.assertIsNone(ot2)
        self.assertAlmostEqual(reg2, 31.0)
        reg3, ot3, verified3 = rw.minutes_parts({"min": 30.0, "quarter": []}, 30.0)
        self.assertFalse(verified3)
        self.assertIsNone(ot3)


class RobustStateAndSimulatorTests(unittest.TestCase):
    def test_minutes_and_rate_channels_are_separate(self):
        fx = _fixture()
        state = _scan(fx, "persistent_minutes_up")
        # Minutes shift fast, but per-minute rates stay at the shared prior.
        self.assertTrue(state["triggers"]["minutes"]["triggered"])
        self.assertFalse(any(item["triggered"] for item in state["triggers"]["rates"].values()))
        self.assertAlmostEqual(state["rates"]["fga2"], 0.557, delta=0.02)

    def test_robust_state_reduces_to_recent_workload_when_clearing_disabled(self):
        fx = _fixture()
        scenario = fx["scenarios"]["persistent_minutes_up"]
        rows = scenario["rows"]
        target_day = scenario["targetDay"]
        pool = _pool(fx)
        # Match the base rate half-life (45 days) with a single slow half-life
        # and disable clipping/clearing; both arms must then be identical.
        params = rw.normalize_params(fx["params"])
        params["base"]["rateHalfLifeDays"] = 14
        params["robust"].update({"slowHalfLifeDays": 14, "clip": 1e9,
                                 "persistence": 999, "evidenceThreshold": 999,
                                 "otPriorMean": 0.0})
        base = rw.build_base_profile(rows, target_day, TEAM, pool, params)
        robust = rw.build_robust_profile(rows, target_day, TEAM, pool, params)
        bm = base["onlineRoleMetadata"]
        rm = robust["onlineRoleMetadata"]
        self.assertAlmostEqual(bm["mHat"], rm["mHat"], delta=1e-9)
        self.assertAlmostEqual(bm["sigma"], rm["sigma"], delta=1e-9)
        np.testing.assert_allclose(base["rates"], robust["rates"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(base["conversion"], robust["conversion"],
                                   rtol=0, atol=1e-12)
        for key in rw.COUNT_STATS:
            bshape, bbeta = base["countParameters"][key]
            rshape, rbeta = robust["countParameters"][key]
            self.assertAlmostEqual(bshape, rshape, delta=1e-9)
            self.assertAlmostEqual(bbeta, rbeta, delta=1e-9)
        # Same simulator and seed -> identical aligned draws.
        game = {"gameId": "g1", "targetDate": target_day}
        a = rw.forecast_profile(base, player_id=PLAYER, team=TEAM, game=game, seed=7)
        b = rw.forecast_profile(robust, player_id=PLAYER, team=TEAM, game=game, seed=7)
        self.assertTrue(a["usable"] and b["usable"])
        np.testing.assert_allclose(a["fpts"], b["fpts"], atol=1e-12)
        np.testing.assert_allclose(a["minutes"], b["minutes"], atol=1e-12)

    def test_both_arms_run_through_same_simulator_with_320_aligned_draws(self):
        fx = _fixture()
        scenario = fx["scenarios"]["persistent_minutes_up"]
        rows = scenario["rows"]
        target_day = scenario["targetDay"]
        pool = _pool(fx)
        params = _params(fx)
        case = {"caseId": "case-1", "playerId": PLAYER, "team": TEAM,
                "gameId": "g1", "targetDate": target_day, "origin": "2026-01-28T12:00:00+00:00",
                "leadOffsetDays": 1, "block": "fixture", "season": "2026",
                "seed": 12345, "roleForecastIndex": None}
        base = rw.forecast_case(case, rows, pool, params, arm=rw.ARM_BASE_REBUILT)
        robust = rw.forecast_case(case, rows, pool, params, arm=rw.ARM_ROBUST)
        for forecast in (base, robust):
            self.assertTrue(forecast["usable"])
            self.assertEqual(len(forecast["fpts"]), oe.DRAW_COUNT)
            self.assertEqual(len(forecast["minutes"]), oe.DRAW_COUNT)
            self.assertEqual(forecast["forecastBasis"], "assumes_playing")
            self.assertTrue(np.all(np.isfinite(forecast["fpts"])))
            self.assertTrue(np.all(np.isfinite(forecast["minutes"])))
            self.assertIsNotNone(forecast["meanOpportunity"])
        # Paired draws differ only because the workload state differs; a rerun
        # with the same case seed reproduces the same draws exactly.
        repeated = rw.forecast_case(case, rows, pool, params, arm=rw.ARM_ROBUST)
        np.testing.assert_allclose(robust["fpts"], repeated["fpts"], atol=1e-12)
        np.testing.assert_allclose(robust["minutes"], repeated["minutes"], atol=1e-12)
        self.assertFalse(np.allclose(base["fpts"], robust["fpts"]))
        row = rw.episode_forecast_row(case, rw.ARM_ROBUST, robust)
        for field in ("caseId", "arm", "playerId", "targetDate", "origin",
                      "originDate", "leadOffsetDays", "block", "season",
                      "minutesMedian", "meanOpportunity", "usable"):
            self.assertIn(field, row)
        self.assertTrue(row["usable"])
        self.assertAlmostEqual(row["minutesMedian"], float(np.median(robust["minutes"])))


class StreamingAuditTests(unittest.TestCase):
    def _tracker(self, fx: dict):
        params = _params(fx)
        return rw.WorkloadTracker(prior_pool=_pool(fx), params=params), params

    def test_duplicate_final_is_idempotent(self):
        fx = _fixture()
        scenario = fx["scenarios"]["tracker"]
        tracker, params = self._tracker(fx)
        for row in scenario["rows"]:
            self.assertEqual(tracker.add_final(row), "inserted")
        tracker.add_final(scenario["game9"])
        rows_before = copy.deepcopy(tracker.rows)
        f_before = tracker.forecast(PLAYER, TEAM, scenario["targetDay"],
                                    scenario["originEarly"], seed=99)
        # Replaying the same final changes nothing: state, rows and draws.
        self.assertEqual(tracker.add_final(scenario["game9"]), "unchanged")
        self.assertEqual(tracker.rows, rows_before)
        f_after = tracker.forecast(PLAYER, TEAM, scenario["targetDay"],
                                   scenario["originEarly"], seed=99)
        np.testing.assert_allclose(f_before["fpts"], f_after["fpts"], atol=1e-12)
        np.testing.assert_allclose(f_before["minutes"], f_after["minutes"], atol=1e-12)

    def test_late_final_leaves_earlier_issued_forecasts_unchanged(self):
        fx = _fixture()
        scenario = fx["scenarios"]["tracker"]
        tracker, _ = self._tracker(fx)
        for row in scenario["rows"]:
            tracker.add_final(row)
        tracker.add_final(scenario["game9"])
        early = tracker.forecast(PLAYER, TEAM, scenario["targetDay"],
                                 scenario["originEarly"], seed=5)
        # The game-10 final arrives after the early origin was issued.
        tracker.add_final(scenario["game10"])
        reissued = tracker.forecast(PLAYER, TEAM, scenario["targetDay"],
                                    scenario["originEarly"], seed=5)
        np.testing.assert_allclose(early["fpts"], reissued["fpts"], atol=1e-12)
        np.testing.assert_allclose(early["minutes"], reissued["minutes"], atol=1e-12)
        self.assertEqual(early["rowsUsed"], reissued["rowsUsed"])
        # At the later origin the late final is known and changes the state.
        late = tracker.forecast(PLAYER, TEAM, scenario["targetDay"],
                                scenario["originLate"], seed=5)
        self.assertGreater(late["rowsUsed"], early["rowsUsed"])

    def test_correction_matches_prefix_rebuild(self):
        fx = _fixture()
        scenario = fx["scenarios"]["tracker"]
        tracker, _ = self._tracker(fx)
        for row in scenario["rows"]:
            tracker.add_final(row)
        tracker.add_final(scenario["game9"])
        tracker.add_final(scenario["game10"])
        old = tracker.forecast(PLAYER, TEAM, scenario["targetDay"],
                               scenario["originCorrected"], seed=11)
        # Late correction of game 9 (20 -> 34 minutes), known the next morning.
        self.assertEqual(tracker.add_final(scenario["game9Corrected"]), "corrected")
        self.assertEqual(tracker.add_final(scenario["game9Corrected"]), "unchanged")
        corrected = tracker.forecast(PLAYER, TEAM, scenario["targetDay"],
                                     scenario["originCorrected"], seed=11)
        # Prefix rebuild from the corrected history must give the same state.
        rebuilt = rw.WorkloadTracker(prior_pool=_pool(fx), params=_params(fx))
        rebuilt.add_final(scenario["game9Corrected"])
        for row in scenario["rows"]:
            rebuilt.add_final(row)
        rebuilt.add_final(scenario["game10"])
        rebuilt_forecast = rebuilt.forecast(PLAYER, TEAM, scenario["targetDay"],
                                            scenario["originCorrected"], seed=11)
        np.testing.assert_allclose(corrected["fpts"], rebuilt_forecast["fpts"], atol=1e-12)
        np.testing.assert_allclose(corrected["minutes"], rebuilt_forecast["minutes"], atol=1e-12)
        self.assertEqual(corrected["rowsUsed"], rebuilt_forecast["rowsUsed"])
        self.assertFalse(np.allclose(old["fpts"], corrected["fpts"]))
        # The correction came after the earlier origin: earlier issue unchanged.
        early_before = None
        tracker2, _ = self._tracker(fx)
        for row in scenario["rows"]:
            tracker2.add_final(row)
        tracker2.add_final(scenario["game9"])
        early_before = tracker2.forecast(PLAYER, TEAM, scenario["targetDay"],
                                         scenario["originEarly"], seed=11)
        tracker2.add_final(scenario["game9Corrected"])
        early_after = tracker2.forecast(PLAYER, TEAM, scenario["targetDay"],
                                        scenario["originEarly"], seed=11)
        np.testing.assert_allclose(early_before["fpts"], early_after["fpts"], atol=1e-12)


class ChronologicalFitTests(unittest.TestCase):
    def test_fit_uses_earlier_fold_for_selection_and_enforces_persistence(self):
        fx = _fixture()
        scenario = fx["scenarios"]["tracker"]
        origin = "2026-01-19T12:00:00+00:00"
        rows = scenario["rows"] + [scenario["game9"]]
        histories = {origin: {PLAYER: rows}}
        cases = [
            {"caseId": "f1", "playerId": PLAYER, "gameId": "t09", "targetDate": "2026-01-17",
             "origin": origin, "team": TEAM, "season": "2026"},
            {"caseId": "f2", "playerId": PLAYER, "gameId": "t10", "targetDate": "2026-01-19",
             "origin": origin, "team": TEAM, "season": "2026"},
        ]
        outcomes = {
            "2026-01-17|t09|p1": {"playedVerified": True, "minutes": 20.0,
                                  "boxScore": {"fga": 16, "fta": 4, "ast": 4}},
            "2026-01-19|t10|p1": {"playedVerified": True, "minutes": 26.0,
                                  "boxScore": {"fga": 21, "fta": 5, "ast": 5}},
        }
        grid = {"clip": (0.75, 1.5), "persistence": (2, 3),
                "fastHalfLifeDays": (4,), "slowHalfLifeDays": (14,),
                "evidenceThreshold": (1.0, 1.5)}
        fit = rw.fit_workload_parameters(
            cases, cases, histories, outcomes, _pool(fx), fx["params"]["base"],
            grid=grid)
        robust = fit["robust"]
        self.assertIn(robust["persistence"], (2, 3))
        self.assertGreaterEqual(robust["persistence"], 2)
        self.assertIn(robust["clip"], (0.75, 1.5))
        self.assertIn(robust["evidenceThreshold"], (1.0, 1.5))
        self.assertEqual(len(fit["fit"]["gridResults"]), 8)
        self.assertGreater(robust["scales"]["minutes"], 0.0)
        # Selection must not depend on the validation fold: mutating validation
        # outcomes (and cases) leaves the selected parameters unchanged.
        mutated = {
            key: {"playedVerified": True, "minutes": 40.0,
                  "boxScore": {"fga": 1, "fta": 1, "ast": 1}}
            for key in outcomes}
        fit2 = rw.fit_workload_parameters(
            cases, cases, histories, mutated, _pool(fx), fx["params"]["base"],
            grid=grid)
        for key in ("clip", "persistence", "fastHalfLifeDays",
                    "slowHalfLifeDays", "evidenceThreshold", "scales"):
            self.assertEqual(robust[key], fit2["robust"][key])
        # The fitted payload round-trips through normalize_params/load_params.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "robust-params.json"
            path.write_text(json.dumps(fit), encoding="utf-8")
            loaded = rw.load_params(path)
        self.assertEqual(loaded["robust"]["clip"], robust["clip"])
        self.assertEqual(loaded["robust"]["persistence"], robust["persistence"])


class HistoryLoaderTests(unittest.TestCase):
    def _db(self, path: Path) -> None:
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE appearances (game TEXT, player TEXT, date TEXT, body BLOB, known_from TEXT)")
        conn.execute("CREATE TABLE appearance_revisions (game TEXT, player TEXT, date TEXT, known_from TEXT, known_until TEXT, body BLOB)")
        from model import revision_store
        legacy = {"game": "g1", "player": "p1", "date": "2026-01-01", "min": 20.0,
                  "fga": 10, "fg3a": 3, "fgm": 4, "fg3m": 1, "fta": 2, "ftm": 2,
                  "ast": 3, "oreb": 1, "dreb": 4, "stl": 1, "blk": 0, "tov": 2,
                  "quarter": [{"seconds": 300}] * 4}
        corrected = dict(legacy, min=30.0, fga=15)
        later = dict(legacy, game="g2", date="2026-01-10", min=24.0)
        current = dict(legacy, game="g1", min=30.0, fga=15)
        conn.execute("INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                     ("g1", "p1", "2026-01-01", "", "2026-01-12T00:00:00+00:00",
                      revision_store.pack(legacy)))
        conn.execute("INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                     ("g1", "p1", "2026-01-01", "2026-01-12T00:00:00+00:00",
                      "2026-01-20T00:00:00+00:00", revision_store.pack(corrected)))
        conn.execute("INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                     ("g2", "p1", "2026-01-10", "", None,
                      revision_store.pack(later)))
        conn.execute("INSERT INTO appearances VALUES (?,?,?,?,?)",
                     ("g1", "p1", "2026-01-01", revision_store.pack(current),
                      "2026-01-20T00:00:00+00:00"))
        conn.commit()
        conn.close()

    def test_origin_known_revision_selection_and_no_lookahead(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "coverage.sqlite3"
            self._db(db)
            origins = {
                "2026-01-05T12:00:00+00:00": {"p1"},
                "2026-01-13T12:00:00+00:00": {"p1"},
                "2026-01-21T12:00:00+00:00": {"p1"},
            }
            histories, stats = rw.load_origin_histories(db, origins)
            early = histories["2026-01-05T12:00:00+00:00"]["p1"]
            self.assertEqual([(r["game"], r["min"]) for r in early], [("g1", 20.0)])
            mid = histories["2026-01-13T12:00:00+00:00"]["p1"]
            # g2 (Jan 10) is known by Jan 13; g1 uses the corrected Jan-12 revision.
            self.assertEqual([(r["game"], r["min"]) for r in mid],
                             [("g1", 30.0), ("g2", 24.0)])
            late = histories["2026-01-21T12:00:00+00:00"]["p1"]
            self.assertEqual([(r["game"], r["min"]) for r in late],
                             [("g1", 30.0), ("g2", 24.0)])
            self.assertEqual(stats["originPlayerPairs"], 3)
            for origin, mapping in histories.items():
                bound = rw.known_date_bound(origin, None, policy="strict")
                for rows in mapping.values():
                    for row in rows:
                        self.assertLess(row["date"], bound)
            # A row dated on the origin day is excluded (strict noon-UTC rule).
            histories2, _ = rw.load_origin_histories(
                db, {"2026-01-10T12:00:00+00:00": {"p1"}})
            self.assertEqual([(r["game"], r["min"]) for r in
                              histories2["2026-01-10T12:00:00+00:00"]["p1"]],
                             [("g1", 20.0)])


class EpisodeGradeHandoffTests(unittest.TestCase):
    def test_real_episode_grade_endpoint_is_wired(self):
        episodes = [
            {"episodeId": "role|p1|2026-01-10|gtrigger", "playerId": "p1",
             "triggerDate": "2026-01-10", "triggerGameId": "gtrigger",
             "direction": "expansion", "triggerTypes": ["minutes_jump_up"],
             "trailingMinutesMean": 20.0, "trailingOpportunityMean": 8.0,
             "block": "confirmation", "season": "2025"},
            {"episodeId": "role|p1|2026-01-12|gtrigger2", "playerId": "p1",
             "triggerDate": "2026-01-12", "triggerGameId": "gtrigger2",
             "direction": "contraction", "triggerTypes": ["minutes_jump_down"],
             "trailingMinutesMean": 32.0, "trailingOpportunityMean": 14.0,
             "block": "confirmation", "season": "2025"},
        ]
        cases = []
        for i, target_day in enumerate(("2026-01-13", "2026-01-15", "2026-01-17")):
            origin_day = (date.fromisoformat(target_day) - timedelta(days=1)).isoformat()
            cases.append({"caseId": f"c{i}", "playerId": "p1", "targetDate": target_day,
                          "origin": f"{origin_day}T12:00:00+00:00",
                          "leadOffsetDays": 1, "block": "confirmation",
                          "season": "2025"})
        forecast_rows = []
        for case in cases:
            for arm in ("recent_workload", "robust_workload"):
                forecast_rows.append({
                    "caseId": case["caseId"], "arm": arm,
                    "playerId": "p1", "targetDate": case["targetDate"],
                    "origin": case["origin"], "originDate": case["origin"][:10],
                    "leadOffsetDays": 1, "block": "confirmation",
                    "season": "2025", "usable": True,
                    "minutesMedian": 26.0, "meanOpportunity": 11.0,
                })
        outcomes = []
        for day, minutes in (("2026-01-14", 26.0), ("2026-01-16", 27.0),
                             ("2026-01-18", 26.0), ("2026-01-20", 28.0),
                             ("2026-01-22", 26.0)):
            outcomes.append({"playerId": "p1", "gameId": f"g{day}",
                             "targetDate": day, "season": "2025",
                             "outcomeState": "authoritative_played",
                             "authoritative": True, "minutes": minutes,
                             "opportunities": 11.0, "fga": 8.0, "fta": 2.0,
                             "ast": 3.0, "fpts": 28.0})
        result = rw.run_episode_grade(episodes, forecast_rows, outcomes,
                                      arms=["recent_workload", "robust_workload"])
        self.assertEqual(result["engine"], "model.episode_grade")
        self.assertIn(eg.SCHEMA_VERSION, result["schemaVersion"])
        self.assertEqual(len(result["alerts"]), 4)  # 2 episodes x 2 arms
        summary = rw.summarize_episode_metrics(result)
        self.assertEqual(summary["engine"], "model.episode_grade")
        self.assertEqual(summary["episodes"], 2)
        for arm in ("recent_workload", "robust_workload"):
            group = summary["arms"][arm]["byEventType"]["roleExpansion"]
            self.assertEqual(group["episodes"], 1)
            self.assertGreaterEqual(group["alerts"], 1)
            self.assertGreaterEqual(group["episodesWithUsableForecast"], 1)
            self.assertIsNotNone(group["responseDelay"]["ordinalMedian"])
            self.assertIn("roleContraction", summary["arms"][arm]["byEventType"])


if __name__ == "__main__":
    unittest.main()
