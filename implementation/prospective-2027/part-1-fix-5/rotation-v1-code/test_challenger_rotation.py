"""Audit tests for the Part II.5 shared team rotation / feasible minutes challenger.

Covers the audit cases required by the task brief:

* two players competing for the same open minutes;
* a confirmed teammate absence (official Out and declared absence);
* a bench player missing from the feed (residual rotation bucket, including
  residual bounds and residual absorption of availability zeros);
* infeasible caps / floors / negative bounds / missing team / missing profile
  (structured failure or structured abstention);
* no overtime and shared overtime (the same game-level OT draw is passed to
  both teams and both teams hit the 240 + 25*OT budget);
* aligned team draw IDs and the Part II.6 fixture round trip;
* the realized-lineup upper-bound diagnostic kept separate from the main arm.
"""
from __future__ import annotations

import hashlib
import json
import math
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import challenger_rotation as cr
from . import model
from . import online_role_eval as oe

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-5"


# ---------------------------------------------------------------------------
# Synthetic donor histories / profiles shared by the audit cases


def _quarter_for(minutes):
    cells = []
    remaining = float(minutes)
    for _ in range(4):
        value = max(0.0, min(remaining, 12.0))
        cells.append({"seconds": round(value * 60.0, 3),
                      "attempts": [0, 0, 0], "makes": [0, 0, 0]})
        remaining -= value
    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    return cells


def _played_row(day, *, player="p1", team="T1", minutes=28.0, fga=12,
                fg3a=4, fgm=6, fg3m=2, fta=4, ftm=3, ast=4, oreb=1,
                dreb=5, stl=1, blk=0, tov=2, game=None):
    game = game or f"g{day.isoformat()}"
    return {
        "player": player, "team": team, "game": game, "date": day.isoformat(),
        "status": "played", "min": float(minutes), "fga": fga, "fg3a": fg3a,
        "fgm": fgm, "fg3m": fg3m, "fta": fta, "ftm": ftm,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
        "ast": ast, "oreb": oreb, "dreb": dreb, "stl": stl, "blk": blk,
        "tov": tov, "pf": 2, "tf": 0, "ff": 0,
        "quarter": _quarter_for(minutes), "disciplineVerified": True,
    }


def _rows_for(player, *, team="T1", minutes=30.0, count=14,
               start=date(2025, 11, 20)):
    rows = []
    for index in range(count):
        day = start + timedelta(days=index)
        rows.append(_played_row(
            day, player=player, team=team,
            minutes=minutes + ((index % 3) - 1),
            fga=12 + (index % 4), fg3a=4, fgm=5 + (index % 2),
            fg3m=1 + (index % 2), fta=4, ftm=3,
            ast=3 + (index % 3), oreb=1, dreb=4 + (index % 3),
            stl=1, blk=index % 2, tov=2, game=f"{player}-g{index}"))
    return rows


def _profile_for(player, *, team="T1", minutes=30.0):
    rows = _rows_for(player, team=team, minutes=minutes)
    return model.make_profile(rows, team, date(2025, 12, 10))


def _repeat(values, n=cr.DRAW_COUNT):
    if isinstance(values, (int, float)):
        return [float(values)] * n
    values = [float(value) for value in values]
    if len(values) == n:
        return values
    if len(values) == 1:
        return values * n
    repeats = (n + len(values) - 1) // len(values)
    return (values * repeats)[:n]


def _player(pid, target, *, status="available", bounds=(0.0, 48.0),
            play_probability=1.0, weight=1.0, n=cr.DRAW_COUNT, **extra):
    if isinstance(target, (int, float)):
        target_minutes = [float(target)] * int(n)
    else:
        target_minutes = [float(value) for value in target]
    payload = {
        "playerId": pid,
        "status": status,
        "bounds": list(bounds),
        "targetMinutes": target_minutes,
        "playProbability": float(play_probability),
        "weight": float(weight),
    }
    payload.update(extra)
    return payload


def _spec(team="T1", game="0022500999", season="2025", players=None, *,
          n=cr.DRAW_COUNT, seed=20261231, residual=None,
          competition_groups=None, ot_probabilities=None, ot_periods=None,
          **extra):
    spec = {
        "teamGameId": f"{season}|{game}|{team}",
        "season": season,
        "gameId": game,
        "team": team,
        "opponent": "T2",
        "targetDate": "2025-12-20",
        "originSlot": "E1@2025-12-19T23:45:00Z",
        "drawCount": n,
        "seed": seed,
        "players": list(players or []),
        "residual": dict(residual or {"mean": 0.0, "sd": 0.0}),
    }
    if competition_groups:
        spec["competitionGroups"] = list(competition_groups)
    if ot_periods is not None:
        spec["otPeriods"] = list(ot_periods)
    elif ot_probabilities is not None:
        spec["otProbabilities"] = list(ot_probabilities)
    spec.update(extra)
    return spec


def _profiles(*player_ids, team="T1", minutes=30.0):
    return {pid: _profile_for(pid, team=team, minutes=minutes) for pid in player_ids}


class ProjectionTests(unittest.TestCase):
    def test_budget_and_cap_helpers(self):
        self.assertEqual(cr.budget_for_ot(0), 240.0)
        self.assertEqual(cr.budget_for_ot(1), 265.0)
        self.assertEqual(cr.budget_for_ot(2), 290.0)
        self.assertEqual(cr.player_effective_cap(48.0, 0), 48.0)
        self.assertEqual(cr.player_effective_cap(48.0, 1), 48.0)
        self.assertEqual(cr.player_effective_cap(58.0, 1), 53.0)
        self.assertEqual(cr.player_effective_cap(40.0, 1), 40.0)
        self.assertEqual(cr.player_effective_cap(60.0, 1), 53.0)
        self.assertEqual(cr.is_official_zero("Out"), True)
        self.assertEqual(cr.is_official_zero(" DOUBTFUL "), True)
        self.assertEqual(cr.is_official_zero("questionable"), False)
        self.assertEqual(cr.is_official_zero("available"), False)
        self.assertEqual(cr.is_official_zero(None), False)

    def test_ot_probabilities_are_origin_known_and_shrunk(self):
        team = [0] * 9 + [1]
        league = [0] * 92 + [1] * 7 + [2]
        probabilities = cr.estimate_ot_probabilities(team, league_histories=league,
                                                     prior_strength=8.0)
        self.assertEqual(len(probabilities), 3)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=12)
        # Team history is mostly regulation; league prior keeps 1OT/2OT mass.
        self.assertGreater(probabilities[1], 0.04)
        self.assertGreater(probabilities[2], 0.0)
        self.assertLess(probabilities[2], probabilities[1])
        # More true OT games shifts the team mass toward overtime.
        more = cr.estimate_ot_probabilities([0] * 4 + [1] * 5 + [2],
                                            league_histories=league,
                                            prior_strength=4.0)
        self.assertGreater(more[1], probabilities[1])

    def test_play_probability_uses_appearance_rate_and_status_factor(self):
        self.assertAlmostEqual(cr.estimate_play_probability(10, 10), 1.0)
        self.assertAlmostEqual(cr.estimate_play_probability(9, 10), 10.0 / 11.0)
        self.assertAlmostEqual(cr.estimate_play_probability(4, 10), 5.0 / 11.0)
        self.assertAlmostEqual(cr.estimate_play_probability(10, 10, status="questionable"),
                               0.5)
        self.assertAlmostEqual(cr.estimate_play_probability(10, 10, status="probable"),
                               0.85)
        self.assertEqual(cr.estimate_play_probability(10, 10, status="out"), 0.0)
        self.assertEqual(cr.estimate_play_probability(10, 10, status="doubtful"), 0.0)
        self.assertEqual(cr.estimate_play_probability(10, 10, absence=True), 0.0)

    def test_project_exposures_equal_weights_and_caps(self):
        x, info = cr.project_exposures(
            [30, 30, 30, 30, 30, 20], [0] * 6, [48] * 6, 240)
        self.assertAlmostEqual(float(x.sum()), 240.0, places=9)
        # Total target is 170, so the 70-minute shortfall is shared equally.
        for value in x:
            self.assertGreater(value, 0.0)
            self.assertLessEqual(value, 48.0)
        np.testing.assert_allclose(x, np.asarray([30, 30, 30, 30, 30, 20]) + 70.0 / 6.0,
                                   atol=1e-8)
        self.assertLess(info["absTotalError"], 1e-9)
        # Caps bind: [40, 40, 10, 10] capped at [30, 30, 40, 40] with budget 100.
        y, _ = cr.project_exposures([40, 40, 10, 10], [0, 0, 0, 0],
                                    [30, 30, 40, 40], 100)
        np.testing.assert_allclose(y, [30, 30, 20, 20], atol=1e-7)
        self.assertAlmostEqual(float(y.sum()), 100.0, places=9)

    def test_project_exposures_respects_lower_bounds(self):
        x, _ = cr.project_exposures([10, 10, 10], [20, 0, 0], [48, 48, 48], 60)
        self.assertGreaterEqual(x[0], 20.0 - 1e-9)
        self.assertAlmostEqual(float(x.sum()), 60.0, places=9)
        np.testing.assert_allclose(x, [20, 20, 20], atol=1e-7)

    def test_projection_weights_pull_high_weight_buckets_less(self):
        x, _ = cr.project_exposures([10, 10, 10], [0] * 3, [60] * 3, 60,
                                    weights=[1.0, 1.0, 100.0])
        self.assertAlmostEqual(float(x.sum()), 60.0, places=9)
        self.assertGreater(x[0], 20.0)
        self.assertLess(x[2], 15.0)
        self.assertLess(abs(x[2] - 10.0), abs(x[0] - 10.0))

    def test_projection_infeasible_reasons(self):
        with self.assertRaises(cr.RotationInfeasibleError) as caught:
            cr.project_exposures([10, 10], [0, 0], [20, 20], 100)
        self.assertEqual(caught.exception.code, cr.REASON_CAPS_BELOW_BUDGET)
        self.assertEqual(caught.exception.detail["capSum"], 40.0)
        self.assertEqual(caught.exception.detail["budget"], 100.0)
        with self.assertRaises(cr.RotationInfeasibleError) as caught:
            cr.project_exposures([10, 10], [30, 30], [48, 48], 50)
        self.assertEqual(caught.exception.code, cr.REASON_FLOORS_ABOVE_BUDGET)
        with self.assertRaises(cr.RotationError) as caught:
            cr.project_exposures([10, 10], [-1, 0], [48, 48], 60)
        self.assertEqual(caught.exception.code, cr.REASON_NEGATIVE_BOUNDS)
        with self.assertRaises(cr.RotationError) as caught:
            cr.project_exposures([10, 10], [0, 30], [48, 20], 60)
        self.assertEqual(caught.exception.code, cr.REASON_BOUNDS_INVERTED)


class RegenerationTests(unittest.TestCase):
    def test_lines_are_coherent_and_exactly_rescored(self):
        profile = _profile_for("p1", minutes=32)
        exposures = [0.0, 3.5, 12.0, 24.0, 36.0, 47.5, 55.0]
        lines, scores = cr.regenerate_lines(profile, exposures, player_id="p1",
                                            seed=20261231)
        self.assertEqual(len(lines), len(exposures))
        self.assertEqual(len(scores), len(exposures))
        for exposure, line, score in zip(exposures, lines, scores):
            self.assertAlmostEqual(line["min"], round(exposure, 6), places=9)
            validated = cr.validate_rotation_line(line)
            self.assertEqual(validated["fpts"], model.score(line, oe.PRIMARY_WEIGHTS))
            self.assertAlmostEqual(float(score), validated["fpts"], places=12)
            self.assertEqual(
                line["pts"],
                2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"] + line["ftm"])
            self.assertLessEqual(line["fgm"], line["fga"])
            self.assertLessEqual(line["fg3m"], line["fg3a"])
            self.assertLessEqual(line["fg3m"], line["fgm"])
            self.assertLessEqual(line["ftm"], line["fta"])
            self.assertGreaterEqual(line["fgm"] - line["fg3m"], 0)
            self.assertGreaterEqual(line["fga"] - line["fg3a"], 0)
            for key in model.COUNTS:
                self.assertIsInstance(line[key], int)
                self.assertGreaterEqual(line[key], 0)
        zero = lines[0]
        self.assertEqual(zero["min"], 0.0)
        self.assertEqual(zero["pts"], 0)
        self.assertEqual(zero["fga"], 0)
        self.assertEqual(float(scores[0]), 0.0)

    def test_regeneration_is_deterministic_and_player_keyed(self):
        profile = _profile_for("p1", minutes=32)
        exposures = [28.0, 28.0, 28.0, 28.0, 28.0]
        first, scores_first = cr.regenerate_lines(profile, exposures, player_id="p1",
                                                  seed=77)
        second, scores_second = cr.regenerate_lines(profile, exposures, player_id="p1",
                                                    seed=77)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(scores_first, scores_second)
        other, _ = cr.regenerate_lines(profile, exposures, player_id="p2", seed=77)
        self.assertNotEqual(first, other)
        other_seed, _ = cr.regenerate_lines(profile, exposures, player_id="p1", seed=78)
        self.assertNotEqual(first, other_seed)

    def test_exposure_changes_count_draws(self):
        profile = _profile_for("p1", minutes=32)
        n = 120
        low, low_scores = cr.regenerate_lines(profile, [8.0] * n, player_id="p1",
                                              seed=5)
        high, high_scores = cr.regenerate_lines(profile, [36.0] * n, player_id="p1",
                                                seed=5)
        # Same seed and same draw index: the pace shock is shared, but the
        # exposure-dependent attempts scale with minutes.
        self.assertGreater(float(np.mean(high_scores)), 2.0 * float(np.mean(low_scores)))
        self.assertLess(float(np.mean([line["fga"] for line in low])),
                        float(np.mean([line["fga"] for line in high])))
        for line in low:
            self.assertEqual(line["min"], 8.0)
        for line in high:
            self.assertEqual(line["min"], 36.0)

    def test_per_period_count_parameters_are_used(self):
        rows = _rows_for("p1", minutes=34)
        profile = {
            "rows": rows,
            "weights": np.ones(len(rows), dtype=float) / len(rows),
            "rates": np.asarray([[0.10, 0.025, 0.05]] * 5),
            "conversion": np.asarray([[0.50, 0.36, 0.78]] * 5),
            "countParameters": {
                "oreb": (np.full(5, 2.0), np.full(5, 0.08)),
                "dreb": (np.full(5, 4.0), np.full(5, 0.12)),
                "ast": (np.full(5, 3.0), np.full(5, 0.08)),
                "stl": (np.full(5, 1.0), np.full(5, 0.03)),
                "blk": (np.full(5, 1.0), np.full(5, 0.02)),
                "tov": (np.full(5, 2.0), np.full(5, 0.04)),
            },
        }
        lines, scores = cr.regenerate_lines(profile, [30.0] * 80, player_id="p1",
                                            seed=11)
        self.assertTrue(all(line["min"] == 30.0 for line in lines))
        for line, score in zip(lines, scores):
            self.assertEqual(score, model.score(line, oe.PRIMARY_WEIGHTS))
            self.assertEqual(
                line["pts"],
                2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"] + line["ftm"])
        self.assertGreater(float(np.mean([line["ast"] for line in lines])), 1.0)

    def test_missing_profile_only_allowed_for_zero_exposure(self):
        lines, scores = cr.regenerate_lines(None, [0.0, 0.0, 0.0], player_id="p1",
                                            seed=1)
        self.assertEqual(len(lines), 3)
        self.assertEqual(float(scores.sum()), 0.0)
        self.assertTrue(all(line["fga"] == 0 and line["min"] == 0.0 for line in lines))
        with self.assertRaises(cr.RotationError) as caught:
            cr.regenerate_lines(None, [0.0, 12.0], player_id="p1", seed=1)
        self.assertEqual(caught.exception.code, cr.REASON_MISSING_PROFILE)

    def test_bad_line_is_rejected(self):
        good = cr.regenerate_lines(_profile_for("p1"), [24.0], player_id="p1",
                                   seed=3)[0][0]
        bad = dict(good)
        bad["pts"] = good["pts"] + 1
        with self.assertRaises(cr.RotationError) as caught:
            cr.validate_rotation_line(bad)
        self.assertEqual(caught.exception.code, "INVALID_BOX_LINE")
        bad = dict(good)
        bad["fgm"] = good["fga"] + 2
        with self.assertRaises(cr.RotationError) as caught:
            cr.validate_rotation_line(bad)
        self.assertEqual(caught.exception.code, "INVALID_BOX_LINE")


class AuditCompetitionTests(unittest.TestCase):
    """Two players competing for the same open minutes."""

    def _competing_result(self, *, play_a=1.0, play_b=1.0):
        players = [
            _player("core1", 35.0), _player("core2", 35.0),
            _player("core3", 30.0), _player("core4", 30.0),
            _player("compA", 12.0, play_probability=play_a),
            _player("compB", 12.0, play_probability=play_b),
            _player("wingC", 8.0),
        ]
        spec = _spec(
            players=players,
            residual={"mean": 8.0, "sd": 0.0, "bounds": [0.0, None]},
            competition_groups=[{
                "id": "open-wing-slot", "players": ["compA", "compB"],
                "weights": [0.6, 0.4], "openMinutes": 30.0,
            }],
            ot_probabilities=[1.0, 0.0, 0.0],
        )
        profiles = _profiles("core1", "core2", "core3", "core4", "compA",
                             "compB", "wingC")
        return cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=8)

    def test_open_minutes_go_to_the_scenario_winner(self):
        result = self._competing_result()
        self.assertEqual(result["status"], cr.ISSUED_STATUS)
        players = {player["playerId"]: player for player in result["players"]}
        a = np.asarray(players["compA"]["minutes"])
        b = np.asarray(players["compB"]["minutes"])
        # In each draw the winner gets base + open minutes (+ the shared
        # shortfall adjustment) and the loser only the shared adjustment.
        self.assertTrue(np.allclose(a + b, 64.0, atol=1e-6))
        self.assertTrue(np.allclose(np.where(a > b, a, b), 47.0, atol=1e-6))
        self.assertTrue(np.allclose(np.where(a > b, b, a), 17.0, atol=1e-6))
        a_wins = a > b
        self.assertGreater(int(a_wins.sum()), 140)
        self.assertLess(int(a_wins.sum()), 240)
        self.assertLess(float(np.corrcoef(a, b)[0, 1]), -0.99)
        # Minutes transfers: A and B each carry 12 independent minutes and the
        # 30 open minutes plus 10 shared shortfall minutes are split by the
        # scenario draw.
        self.assertAlmostEqual(float(a.mean()), 0.6 * 47.0 + 0.4 * 17.0, delta=1.5)
        self.assertAlmostEqual(float(b.mean()), 0.4 * 47.0 + 0.6 * 17.0, delta=1.5)
        transfers_a = players["compA"]["transfers"]
        transfers_b = players["compB"]["transfers"]
        self.assertAlmostEqual(transfers_a["meanSignedTransfer"], float(a.mean()) - 12.0,
                               places=6)
        self.assertAlmostEqual(transfers_b["meanSignedTransfer"], float(b.mean()) - 12.0,
                               places=6)
        self.assertGreater(transfers_a["meanSignedTransfer"] + transfers_b["meanSignedTransfer"],
                           29.0)
        # Team constraints.
        constraints = result["constraints"]
        self.assertEqual(constraints["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
        self.assertEqual(constraints["boundsRespectedRate"], 1.0)
        self.assertLessEqual(constraints["teamTotalMaxAbsError"], 1e-6)
        totals = np.asarray(result["residual"]["minutes"])
        for player in result["players"]:
            totals = totals + np.asarray(player["minutes"])
        self.assertTrue(np.allclose(totals, 240.0, atol=1e-6))

    def test_competition_respects_availability(self):
        result = self._competing_result(play_a=0.5, play_b=1.0)
        players = {player["playerId"]: player for player in result["players"]}
        a = np.asarray(players["compA"]["minutes"])
        b = np.asarray(players["compB"]["minutes"])
        b_active = np.asarray(players["compB"]["active"], dtype=bool)
        a_active = np.asarray(players["compA"]["active"], dtype=bool)
        self.assertTrue(bool(np.any(~a_active)))
        self.assertTrue(bool(np.all(b_active)))
        # B is always active and wins the open slot whenever A is inactive.
        self.assertTrue(np.all(b[~a_active] >= 47.5))
        self.assertGreater(float(b.mean()), float(a.mean()) + 15.0)


class AuditAbsenceTests(unittest.TestCase):
    """A confirmed teammate absence frees minutes that are reallocated."""

    def _absence_result(self, absent_player):
        players = [
            _player("A", 32.0), _player("B", 32.0), _player("C", 24.0),
            _player("D", 18.0), _player("E", 12.0), _player("F", 8.0),
            _player("G", 6.0), absent_player,
        ]
        spec = _spec(
            players=players,
            residual={"mean": 20.0, "sd": 0.0, "bounds": [0.0, None]},
            ot_probabilities=[1.0, 0.0, 0.0],
        )
        profiles = _profiles("A", "B", "C", "D", "E", "F", "G", "T")
        return cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=8)

    def _assert_absence(self, result, absent_id):
        players = {player["playerId"]: player for player in result["players"]}
        absent = players[absent_id]
        self.assertTrue(absent["officialZero"])
        self.assertFalse(absent["eligible"])
        self.assertEqual(absent["status"], "out" if absent_id == "T_out" else "available")
        # Official status policy unchanged: zeros in both arms.
        self.assertEqual(set(absent["minutes"]), {0.0})
        self.assertEqual(set(absent["fpts"]), {0.0})
        self.assertEqual(set(absent["independentMinutes"]), {0.0})
        for line in absent["boxLines"]:
            self.assertEqual(line["pts"], 0)
            self.assertEqual(line["fga"], 0)
            self.assertEqual(line["min"], 0.0)
        # The absent player's 32 independent minutes are not counted in the
        # independent total; the feasible arm redistributes the open minutes
        # plus the shared shortfall to the remaining active players/residual.
        independent_mean = sum(
            float(np.mean(players[pid]["independentMinutes"]))
            for pid in ("A", "B", "C", "D", "E", "F", "G"))
        feasible_mean = sum(
            float(np.mean(players[pid]["minutes"]))
            for pid in ("A", "B", "C", "D", "E", "F", "G"))
        independent_total = independent_mean + float(np.mean(result["residual"]["target"]))
        feasible_total = feasible_mean + float(np.mean(result["residual"]["minutes"]))
        self.assertAlmostEqual(independent_total, 152.0, places=6)
        self.assertAlmostEqual(feasible_total, 240.0, places=6)
        # Targets sum to 152; the 88-minute shortfall is shared equally over
        # the 7 active players and the residual bucket (+11 each).
        expected = {"A": 43.0, "B": 43.0, "C": 35.0, "D": 29.0,
                    "E": 23.0, "F": 19.0, "G": 17.0}
        for pid, value in expected.items():
            np.testing.assert_allclose(players[pid]["minutes"], value, atol=1e-6)
            self.assertAlmostEqual(
                players[pid]["transfers"]["meanSignedTransfer"], value - float(
                    players[pid]["independentMinutes"][0]), places=6)
        np.testing.assert_allclose(result["residual"]["minutes"], 31.0, atol=1e-6)
        self.assertEqual(result["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
        self.assertTrue(result["constraints"]["officialZeroPlayersExactlyZero"])
        self.assertIn(absent_id, result["audit"]["officialZeroPlayers"])

    def test_official_out_teammate_absence(self):
        absent = _player("T_out", 32.0, status="Out")
        self._assert_absence(self._absence_result(absent), "T_out")

    def test_declared_absence_teammate(self):
        absent = _player("T_abs", 32.0, status="available", absence=True)
        self._assert_absence(self._absence_result(absent), "T_abs")

    def test_doubtful_is_official_zero_but_questionable_is_not(self):
        players = [
            _player("A", 36.0), _player("B", 36.0),
            _player("Q", 30.0, status="questionable", play_probability=0.5),
            _player("D", 24.0, status="Doubtful"),
        ]
        spec = _spec(players=players, residual={"mean": 0.0, "sd": 0.0},
                     ot_probabilities=[1.0, 0.0, 0.0])
        profiles = _profiles("A", "B", "Q", "D")
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=4)
        players_out = {player["playerId"]: player for player in result["players"]}
        self.assertTrue(players_out["D"]["officialZero"])
        self.assertEqual(set(players_out["D"]["minutes"]), {0.0})
        self.assertFalse(players_out["Q"]["officialZero"])
        self.assertTrue(players_out["Q"]["eligible"])
        q_active = np.asarray(players_out["Q"]["active"], dtype=bool)
        # Questionable player is active in roughly half of the draws and their
        # minutes are zero in the inactive draws.
        self.assertGreater(int(q_active.sum()), 80)
        self.assertLess(int(q_active.sum()), 240)
        q_minutes = np.asarray(players_out["Q"]["minutes"])
        self.assertTrue(np.all(q_minutes[~q_active] == 0.0))
        self.assertTrue(np.all(q_minutes[q_active] > 0.0))
        totals = np.asarray(result["residual"]["minutes"])
        for player in result["players"]:
            totals = totals + np.asarray(player["minutes"])
        self.assertTrue(np.allclose(totals, 240.0, atol=1e-6))


class AuditResidualTests(unittest.TestCase):
    """Unmodelled bench minutes live in the residual rotation bucket."""

    def test_bench_missing_from_feed_goes_to_residual(self):
        players = [_player(f"p{index}", 40.0) for index in range(5)]
        spec = _spec(
            players=players,
            residual={"mean": 40.0, "sd": 0.0, "bounds": [0.0, 60.0]},
            ot_probabilities=[1.0, 0.0, 0.0],
        )
        profiles = _profiles(*(player["playerId"] for player in players))
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=4)
        players_out = {player["playerId"]: player for player in result["players"]}
        for index in range(5):
            np.testing.assert_allclose(players_out[f"p{index}"]["minutes"], 40.0,
                                       atol=1e-6)
        residual = result["residual"]
        self.assertEqual(residual["bounds"], [0.0, 60.0])
        np.testing.assert_allclose(residual["minutes"], 40.0, atol=1e-6)
        self.assertAlmostEqual(residual["transfers"]["meanSignedTransfer"], 0.0, places=6)
        self.assertEqual(result["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
        self.assertEqual(result["constraints"]["residualBoundsRespectedRate"], 1.0)
        totals = np.asarray(residual["minutes"])
        for player in result["players"]:
            totals = totals + np.asarray(player["minutes"])
        self.assertTrue(np.allclose(totals, 240.0, atol=1e-6))

    def test_residual_absorbs_availability_zeros(self):
        players = [_player(f"p{index}", 40.0) for index in range(5)]
        players[0] = _player("p0", 40.0, play_probability=0.5)
        spec = _spec(
            players=players,
            residual={"mean": 40.0, "sd": 0.0, "bounds": [0.0, None]},
            ot_probabilities=[1.0, 0.0, 0.0],
        )
        profiles = _profiles(*(player["playerId"] for player in players))
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=4)
        players_out = {player["playerId"]: player for player in result["players"]}
        active = np.asarray(players_out["p0"]["active"], dtype=bool)
        self.assertTrue(bool(np.any(~active)))
        p0 = np.asarray(players_out["p0"]["minutes"])
        others = [np.asarray(players_out[f"p{index}"]["minutes"]) for index in range(1, 5)]
        residual = np.asarray(result["residual"]["minutes"])
        self.assertTrue(np.all(p0[~active] == 0.0))
        # In draws where p0 is inactive, the 40 freed minutes are shared
        # equally by the four active teammates and the residual bucket.
        for draw in np.flatnonzero(~active):
            for values in others:
                self.assertAlmostEqual(float(values[draw]), 48.0, places=5)
            self.assertAlmostEqual(float(residual[draw]), 48.0, places=5)
        totals = residual.copy()
        for player in result["players"]:
            totals = totals + np.asarray(player["minutes"])
        self.assertTrue(np.allclose(totals, 240.0, atol=1e-6))

    def test_residual_cap_binds(self):
        players = [_player(f"p{index}", 40.0) for index in range(5)]
        spec = _spec(
            players=players,
            residual={"mean": 30.0, "sd": 0.0, "bounds": [0.0, 20.0]},
            ot_probabilities=[1.0, 0.0, 0.0],
        )
        profiles = _profiles(*(player["playerId"] for player in players))
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=1)
        # The residual target 30 is capped at 20 (effective target sum 220),
        # so the 20-minute shortfall is absorbed equally by the five players
        # (+4 each).
        np.testing.assert_allclose(result["residual"]["minutes"], 20.0, atol=1e-6)
        for player in result["players"]:
            np.testing.assert_allclose(player["minutes"], 44.0, atol=1e-6)
        self.assertEqual(result["constraints"]["residualBoundsRespectedRate"], 1.0)

    def test_residual_floor_binds(self):
        players = [_player(f"p{index}", 46.0) for index in range(5)]
        spec = _spec(
            players=players,
            residual={"mean": 0.0, "sd": 0.0, "bounds": [10.0, 60.0]},
            ot_probabilities=[1.0, 0.0, 0.0],
        )
        profiles = _profiles(*(player["playerId"] for player in players))
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=1)
        np.testing.assert_allclose(result["residual"]["minutes"], 10.0, atol=1e-6)
        for player in result["players"]:
            np.testing.assert_allclose(player["minutes"], 46.0, atol=1e-6)
        self.assertEqual(result["constraints"]["residualBoundsRespectedRate"], 1.0)


class AuditInfeasibleTests(unittest.TestCase):
    """Infeasible or invalid inputs fail/abstain with a structured reason."""

    def _players_for_caps(self):
        return [_player("A", [20.0] * 8, bounds=(0.0, 30.0)),
                _player("B", [20.0] * 8, bounds=(0.0, 30.0))]

    def test_caps_below_budget_raises_and_abstains(self):
        spec = _spec(players=self._players_for_caps(),
                     residual={"mean": 0.0, "sd": 0.0, "bounds": [0.0, 10.0]},
                     n=8, ot_probabilities=[1.0, 0.0, 0.0])
        with self.assertRaises(cr.RotationInfeasibleError) as caught:
            cr.simulate_team_rotation(spec)
        error = caught.exception
        self.assertEqual(error.code, cr.REASON_CAPS_BELOW_BUDGET)
        self.assertEqual(error.detail["capSum"], 70.0)
        self.assertEqual(error.detail["budget"], 240.0)
        self.assertEqual(error.detail["shortfall"], 170.0)
        abstained = cr.simulate_team_rotation(spec, on_infeasible="abstain")
        self.assertEqual(abstained["status"], cr.ABSTAIN_STATUS)
        self.assertEqual(abstained["reason"], cr.REASON_CAPS_BELOW_BUDGET)
        self.assertEqual(abstained["reasonDetail"]["detail"]["budget"], 240.0)
        self.assertEqual(abstained["teamGameId"], spec["teamGameId"])

    def test_floors_above_budget(self):
        players = [_player(f"p{index}", 30.0, bounds=(40.0, 48.0), n=8)
                   for index in range(7)]
        spec = _spec(players=players, residual={"mean": 0.0, "sd": 0.0},
                     n=8, ot_probabilities=[1.0, 0.0, 0.0])
        with self.assertRaises(cr.RotationInfeasibleError) as caught:
            cr.simulate_team_rotation(spec)
        self.assertEqual(caught.exception.code, cr.REASON_FLOORS_ABOVE_BUDGET)
        self.assertEqual(caught.exception.detail["floorSum"], 280.0)
        abstained = cr.simulate_team_rotation(spec, on_infeasible="abstain")
        self.assertEqual(abstained["reason"], cr.REASON_FLOORS_ABOVE_BUDGET)

    def test_negative_bounds_negative_targets_and_missing_team(self):
        negative = _spec(players=[_player("A", 20.0, bounds=(-2.0, 30.0), n=8),
                                  _player("B", 20.0, n=8)], n=8)
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(negative)
        self.assertEqual(caught.exception.code, cr.REASON_NEGATIVE_BOUNDS)
        negative_residual = _spec(players=[_player("A", 20.0, n=8), _player("B", 20.0, n=8)],
                                  residual={"mean": 0.0, "sd": 0.0, "bounds": [-1.0, 10.0]},
                                  n=8)
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(negative_residual)
        self.assertEqual(caught.exception.code, cr.REASON_NEGATIVE_BOUNDS)
        inverted = _spec(players=[_player("A", 20.0, bounds=(30.0, 20.0), n=8),
                                  _player("B", 20.0, n=8)], n=8)
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(inverted)
        self.assertEqual(caught.exception.code, cr.REASON_BOUNDS_INVERTED)
        negative_target = _spec(players=[_player("A", [-1.0] * 8),
                                         _player("B", 20.0, n=8)], n=8)
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(negative_target)
        self.assertEqual(caught.exception.code, cr.REASON_NEGATIVE_TARGET)
        wrong_length = _spec(players=[_player("A", [20.0] * 7), _player("B", 20.0, n=8)],
                             n=8)
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(wrong_length)
        self.assertEqual(caught.exception.code, cr.REASON_INVALID_TARGET)
        missing_team = _spec(players=[_player("A", 20.0, n=8), _player("B", 20.0, n=8)], n=8)
        missing_team["team"] = "  "
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(missing_team)
        self.assertEqual(caught.exception.code, cr.REASON_MISSING_TEAM)
        abstained = cr.simulate_team_rotation(missing_team, on_infeasible="abstain")
        self.assertEqual(abstained["status"], cr.ABSTAIN_STATUS)
        self.assertEqual(abstained["reason"], cr.REASON_MISSING_TEAM)

    def test_floor_above_physical_cap(self):
        players = [_player(f"p{index}", 40.0, bounds=(50.0, 60.0), n=8)
                   for index in range(4)]
        spec = _spec(players=players, residual={"mean": 0.0, "sd": 0.0},
                     n=8, ot_probabilities=[1.0, 0.0, 0.0])
        with self.assertRaises(cr.RotationInfeasibleError) as caught:
            cr.simulate_team_rotation(spec)
        self.assertEqual(caught.exception.code, cr.REASON_FLOOR_ABOVE_CAP)
        self.assertEqual(caught.exception.detail["cap"], 48.0)

    def test_availability_can_make_a_draw_infeasible(self):
        players = [_player("A", [100.0] * 32, bounds=(0.0, 48.0), play_probability=0.5),
                   _player("B", [100.0] * 32, bounds=(0.0, 48.0), play_probability=0.5)]
        spec = _spec(players=players,
                     residual={"mean": 0.0, "sd": 0.0, "bounds": [0.0, 150.0]},
                     n=32, ot_probabilities=[1.0, 0.0, 0.0])
        # All-active caps are 246 >= 240, so the static check passes; a draw
        # where a player is inactive drops the cap to 198 < 240.
        with self.assertRaises(cr.RotationInfeasibleError) as caught:
            cr.simulate_team_rotation(spec)
        error = caught.exception
        self.assertEqual(error.code, cr.REASON_CAPS_BELOW_BUDGET)
        self.assertIsNotNone(error.draw_index)
        self.assertIn("availability", error.detail)
        self.assertEqual(error.detail["capSum"], 198.0)
        abstained = cr.simulate_team_rotation(spec, on_infeasible="abstain")
        self.assertEqual(abstained["status"], cr.ABSTAIN_STATUS)
        self.assertEqual(abstained["reason"], cr.REASON_CAPS_BELOW_BUDGET)
        self.assertIn("drawIndex", abstained["reasonDetail"])

    def test_empty_roster_and_invalid_ot(self):
        all_out = _spec(players=[_player("A", 20.0, status="out", n=8),
                                 _player("B", 20.0, status="Doubtful", n=8)], n=8)
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(all_out)
        self.assertEqual(caught.exception.code, cr.REASON_ROSTER_EMPTY)
        bad_ot = _spec(players=[_player("A", 20.0, n=8), _player("B", 20.0, n=8)],
                       n=8, ot_periods=[0, 1, -1, 0, 0, 0, 0, 0])
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(bad_ot)
        self.assertEqual(caught.exception.code, cr.REASON_INVALID_OT)
        bad_prob = _spec(players=[_player("A", 20.0, n=8), _player("B", 20.0, n=8)],
                         n=8, ot_probabilities=[0.5, -0.1, 0.6])
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(bad_prob)
        self.assertEqual(caught.exception.code, cr.REASON_INVALID_OT)

    def test_missing_profile_abstains_on_nonzero_draws(self):
        spec = _spec(players=[_player("A", 20.0, n=8), _player("B", 20.0, n=8)],
                     n=8, ot_probabilities=[1.0, 0.0, 0.0])
        with self.assertRaises(cr.RotationError) as caught:
            cr.simulate_team_rotation(spec, profiles={})
        self.assertEqual(caught.exception.code, cr.REASON_MISSING_PROFILE)
        abstained = cr.simulate_team_rotation(spec, profiles={}, on_infeasible="abstain")
        self.assertEqual(abstained["reason"], cr.REASON_MISSING_PROFILE)


class OvertimeAndIdTests(unittest.TestCase):
    def _players(self, prefix="p"):
        return [_player(f"{prefix}{index}", 40.0) for index in range(6)]

    def test_no_overtime_budget_is_240(self):
        players = self._players()
        spec = _spec(players=players, residual={"mean": 0.0, "sd": 0.0},
                     ot_probabilities=[1.0, 0.0, 0.0])
        profiles = _profiles(*(player["playerId"] for player in players))
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=2)
        self.assertEqual(result["otSource"], "drawn")
        self.assertEqual(set(result["otPeriods"]), {0})
        self.assertEqual(set(result["budgetByDraw"]), {240.0})
        totals = np.asarray(result["residual"]["minutes"])
        for player in result["players"]:
            totals = totals + np.asarray(player["minutes"])
        self.assertTrue(np.allclose(totals, 240.0, atol=1e-6))
        self.assertEqual(result["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)

    def test_explicit_no_overtime_periods(self):
        players = self._players()
        spec = _spec(players=players, residual={"mean": 0.0, "sd": 0.0},
                     ot_periods=[0] * cr.DRAW_COUNT)
        profiles = _profiles(*(player["playerId"] for player in players))
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=1)
        self.assertEqual(result["otSource"], "explicit")
        self.assertEqual(set(result["budgetByDraw"]), {240.0})
        self.assertEqual(result["otProbabilities"], None)

    def test_shared_overtime_is_one_game_level_draw_for_both_teams(self):
        home_players = self._players("h")
        away_players = self._players("a")
        home_spec = _spec(team="T1", game="0022501000", players=home_players,
                          residual={"mean": 0.0, "sd": 0.0}, seed=111)
        away_spec = _spec(team="T2", game="0022501000", players=away_players,
                          residual={"mean": 0.0, "sd": 0.0}, seed=222)
        profiles = _profiles(*(player["playerId"] for player in home_players + away_players))
        game = cr.simulate_game_rotation(
            home_spec, away_spec, profiles=profiles,
            ot_probabilities=[0.6, 0.3, 0.1], seed=99, draw_count=cr.DRAW_COUNT,
            keep_box_lines=2)
        self.assertEqual(game["status"], cr.ISSUED_STATUS)
        self.assertEqual(game["otSource"], "shared_game_draw")
        home, away = game["home"], game["away"]
        self.assertEqual(home["otPeriods"], away["otPeriods"])
        self.assertEqual(home["budgetByDraw"], away["budgetByDraw"])
        self.assertEqual(home["gameDrawIds"], away["gameDrawIds"])
        self.assertNotEqual(home["teamDrawIds"], away["teamDrawIds"])
        self.assertEqual(game["otPeriods"], home["otPeriods"])
        self.assertEqual(set(game["otPeriods"]), {0, 1, 2})
        self.assertGreater(game["otPeriods"].count(0), 100)
        for team_result in (home, away):
            totals = np.asarray(team_result["residual"]["minutes"])
            for player in team_result["players"]:
                totals = totals + np.asarray(player["minutes"])
            budgets = np.asarray(team_result["budgetByDraw"])
            self.assertTrue(np.allclose(totals, budgets, atol=1e-6))
            self.assertTrue(np.allclose(budgets, 240.0 + 25.0 * np.asarray(
                team_result["otPeriods"]), atol=1e-9))
            self.assertEqual(
                team_result["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
            self.assertEqual(team_result["constraints"]["boundsRespectedRate"], 1.0)
            for draw in range(cr.DRAW_COUNT):
                self.assertEqual(team_result["teamDrawIds"][draw],
                                 f"{team_result['teamGameId']}|d{draw:03d}")
                self.assertEqual(team_result["gameDrawIds"][draw],
                                 f"2025|0022501000|d{draw:03d}")

    def test_explicit_shared_overtime_periods(self):
        home_players = self._players("h")
        away_players = self._players("a")
        shared = ([0] * 10 + [1] * 10 + [2] * 5) * 13
        shared = shared[:cr.DRAW_COUNT]
        home_spec = _spec(team="T1", game="0022501001", players=home_players,
                          residual={"mean": 0.0, "sd": 0.0})
        away_spec = _spec(team="T2", game="0022501001", players=away_players,
                          residual={"mean": 0.0, "sd": 0.0})
        profiles = _profiles(*(player["playerId"] for player in home_players + away_players))
        game = cr.simulate_game_rotation(home_spec, away_spec, profiles=profiles,
                                         ot_periods=shared, keep_box_lines=1)
        self.assertEqual(game["otSource"], "explicit_shared")
        self.assertEqual(game["otPeriods"], shared)
        self.assertEqual(game["home"]["budgetByDraw"][10], 265.0)
        self.assertEqual(game["home"]["budgetByDraw"][20], 290.0)
        self.assertEqual(game["home"]["budgetByDraw"][20], game["away"]["budgetByDraw"][20])

    def test_team_draw_ids_align_players_and_flow_summary(self):
        players = self._players("x")[:5]
        spec = _spec(players=players, residual={"mean": 40.0, "sd": 0.0},
                     ot_probabilities=[1.0, 0.0, 0.0])
        profiles = _profiles(*(player["playerId"] for player in players))
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=3)
        self.assertEqual(len(result["teamDrawIds"]), cr.DRAW_COUNT)
        self.assertEqual(len(set(result["teamDrawIds"])), cr.DRAW_COUNT)
        self.assertEqual(result["teamDrawIds"][0], f"{result['teamGameId']}|d000")
        self.assertEqual(result["gameDrawIds"][17], "2025|0022500999|d017")
        for player in result["players"]:
            self.assertEqual(len(player["minutes"]), cr.DRAW_COUNT)
            self.assertEqual(len(player["fpts"]), cr.DRAW_COUNT)
            self.assertEqual(len(player["boxLines"]), 3)
            self.assertEqual(len(player["independentMinutes"]), cr.DRAW_COUNT)
        flow = cr.team_game_flow(result)
        self.assertEqual(flow["draws"], cr.DRAW_COUNT)
        self.assertEqual(flow["teamTotalEqualsBudgetRate"], 1.0)
        self.assertAlmostEqual(flow["feasibleModeledMean"] + flow["residualMean"], 240.0,
                               places=5)
        self.assertAlmostEqual(flow["residualMean"], 40.0, places=5)


class RealizedLineupDiagnosticTests(unittest.TestCase):
    """The realized-lineup simulation is a separate upper-bound diagnostic."""

    def test_realized_lineup_reproduces_actual_exposure(self):
        players = [_player(f"p{index}", 40.0) for index in range(6)]
        base = _spec(players=players, residual={"mean": 0.0, "sd": 0.0},
                     ot_probabilities=[1.0, 0.0, 0.0])
        realized = {"p0": 40.0, "p1": 38.0, "p2": 36.0, "p3": 32.0,
                    "p4": 30.0, "p5": 26.0, "benchX": 38.0}
        self.assertEqual(sum(realized.values()), 240.0)
        spec = cr.realized_lineup_spec(base, realized_minutes=realized,
                                       realized_ot_periods=0)
        self.assertEqual(set(spec["otPeriods"]), {0})
        profiles = _profiles("p0", "p1", "p2", "p3", "p4", "p5", "benchX")
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=4)
        players_out = {player["playerId"]: player for player in result["players"]}
        self.assertEqual(set(players_out), set(realized))
        for pid, value in realized.items():
            np.testing.assert_allclose(players_out[pid]["minutes"], value, atol=1e-6)
            self.assertEqual(players_out[pid]["status"], "realized_participant")
        self.assertEqual(set(result["residual"]["minutes"]), {0.0})
        self.assertEqual(result["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
        # Coherent lines at the realized exposures, exact primary rescoring.
        for player in result["players"]:
            for line, fpts in zip(player["boxLines"], player["fpts"][:4]):
                self.assertEqual(fpts, model.score(line, oe.PRIMARY_WEIGHTS))
                self.assertAlmostEqual(line["min"], float(
                    np.mean(player["minutes"])), places=6)

    def test_realized_lineup_ot_budget_and_nonidentity_when_budget_differs(self):
        players = [_player(f"p{index}", 40.0) for index in range(6)]
        base = _spec(players=players, residual={"mean": 0.0, "sd": 0.0})
        realized = {"p0": 40.0, "p1": 40.0, "p2": 40.0,
                    "p3": 40.0, "p4": 40.0, "p5": 40.0}
        spec = cr.realized_lineup_spec(base, realized_minutes=realized,
                                       realized_ot_periods=1)
        self.assertEqual(set(spec["otPeriods"]), {1})
        profiles = _profiles(*(f"p{index}" for index in range(6)))
        result = cr.simulate_team_rotation(spec, profiles=profiles, keep_box_lines=2)
        totals = np.asarray(result["residual"]["minutes"])
        for player in result["players"]:
            totals = totals + np.asarray(player["minutes"])
        self.assertTrue(np.allclose(totals, 265.0, atol=1e-6))
        self.assertTrue(all(set(player["minutes"]) != {40.0} for player in result["players"]))
        for player in result["players"]:
            self.assertTrue(np.all(np.asarray(player["minutes"]) <= 53.0 + 1e-9))


class FixtureTests(unittest.TestCase):
    """Round-trip checks for the Part II.6 feasible-rotation fixture."""

    @classmethod
    def setUpClass(cls):
        manifest_path = cr.FIXTURE_ROOT / "manifest.json"
        if not manifest_path.exists():
            raise unittest.SkipTest("rotation fixture not generated yet")
        cls.fixture = cr.load_rotation_fixture()
        cls.manifest = cls.fixture["manifest"]
        cls.manifest_sha = cr._sha256_file(cr.FIXTURE_ROOT / "manifest.json")
        cls.team_games = {item["teamGameId"]: item for item in cls.fixture["teamGames"]}
        cls.draws = cls.fixture["drawsByTeamGame"]

    def test_manifest_identity_and_hashes(self):
        manifest = self.manifest
        self.assertEqual(manifest["fixtureId"], cr.FIXTURE_ID)
        self.assertEqual(manifest["fixtureVersion"], cr.FIXTURE_VERSION)
        self.assertEqual(manifest["drawCount"], cr.DRAW_COUNT)
        self.assertEqual(manifest["scoringRevision"], "37f110a6426b573b")
        self.assertEqual(manifest["primaryWeights"], oe.PRIMARY_WEIGHTS)
        self.assertEqual(manifest["budgetPolicy"]["regulationMinutes"], 240.0)
        self.assertEqual(manifest["budgetPolicy"]["otMinutesPerPeriod"], 25.0)
        expected = self.fixture["expected"]
        self.assertEqual(expected["manifestSha256"],
                         cr._sha256_file(cr.FIXTURE_ROOT / "manifest.json"))
        self.assertEqual(expected["fixtureDataSha256"],
                         cr.compute_fixture_checksums()["fixtureDataSha256"])
        self.assertEqual(set(manifest["auditCaseTeamGames"]),
                         {"competing_open_minutes", "confirmed_teammate_absence",
                          "bench_missing_residual", "no_ot", "shared_ot"})

    def test_aligned_ids_and_constraints_for_every_team_game(self):
        for team_game_id, team_game in self.team_games.items():
            players = team_game["players"]
            draw_count = team_game["drawCount"]
            self.assertEqual(draw_count, cr.DRAW_COUNT)
            self.assertEqual(len(team_game["teamDrawIds"]), draw_count)
            self.assertEqual(len(team_game["gameDrawIds"]), draw_count)
            self.assertEqual(team_game["teamDrawIds"][0], f"{team_game_id}|d000")
            for draw in range(draw_count):
                self.assertEqual(team_game["teamDrawIds"][draw], f"{team_game_id}|d{draw:03d}")
                self.assertEqual(
                    team_game["gameDrawIds"][draw],
                    f"{team_game['season']}|{team_game['gameId']}|d{draw:03d}")
            for player in players:
                self.assertEqual(len(player["teamDrawIds"]), draw_count)
                self.assertEqual(player["teamDrawIds"], team_game["teamDrawIds"])
                self.assertEqual(player["gameDrawIds"], team_game["gameDrawIds"])
                self.assertEqual(len(player["minutes"]), draw_count)
                self.assertEqual(len(player["fpts"]), draw_count)
                self.assertEqual(len(player["independentMinutes"]), draw_count)
                self.assertAlmostEqual(player["asIssuedMedianMinutes"],
                                       float(np.median(player["minutes"])), places=5)
                self.assertAlmostEqual(player["asIssuedMedianFpts"],
                                       float(np.median(player["fpts"])), places=5)
                self.assertEqual(player["playerGameKey"],
                                 f"{team_game['season']}|{team_game['gameId']}|{player['playerId']}")
                if player["officialZero"]:
                    self.assertEqual(set(player["minutes"]), {0.0})
                    self.assertEqual(set(player["fpts"]), {0.0})
                    self.assertEqual(set(player["independentMinutes"]), {0.0})
            constraints = team_game["constraints"]
            self.assertEqual(constraints["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
            self.assertEqual(constraints["boundsRespectedRate"], 1.0)
            self.assertEqual(constraints["residualBoundsRespectedRate"], 1.0)
            self.assertEqual(constraints["nonnegativeRate"], 1.0)
            self.assertLessEqual(constraints["teamTotalMaxAbsError"], 1e-6)
            # Per-draw team total including the residual bucket equals budget.
            residual = np.asarray(team_game["residualBucket"]["minutes"])
            for draw in range(draw_count):
                total = float(residual[draw])
                for player in players:
                    total += float(player["minutes"][draw])
                budget = 240.0 + 25.0 * float(team_game["otPeriods"][draw])
                # Serialized fixture: minutes/residual are stored at 6 dp, so
                # re-summed totals carry up to 5.0e-6 rounding deviation.  The
                # documented serialized tolerance is 1e-5; in-memory constraints
                # are pre-rounding at 1e-6 (max ~1.4e-13).
                self.assertLessEqual(abs(total - budget), 1e-5)
                self.assertAlmostEqual(float(team_game["budgetByDraw"][draw]), budget,
                                       places=6)
                # Bounds respected.
                for player in players:
                    value = float(player["minutes"][draw])
                    lower, upper = player["bounds"]
                    self.assertGreaterEqual(value, lower - 1e-6)
                    cap = min(float(upper), 48.0 + 5.0 * float(team_game["otPeriods"][draw]))
                    self.assertLessEqual(value, cap + 1e-6)

    def test_shared_ot_fixture_game_pairs_teams_on_game_draw_ids(self):
        shared_ids = self.manifest["auditCaseTeamGames"]["shared_ot"]
        self.assertEqual(len(shared_ids), 2)
        first, second = (self.team_games[team_id] for team_id in shared_ids)
        self.assertEqual(first["gameId"], second["gameId"])
        self.assertEqual(first["teamDrawIds"] != second["teamDrawIds"], True)
        self.assertEqual(first["gameDrawIds"], second["gameDrawIds"])
        self.assertEqual(first["otPeriods"], second["otPeriods"])
        self.assertEqual(set(first["otPeriods"]), {0, 1, 2})
        self.assertEqual(first["otSource"], "shared_game_draw")

    def test_draw_rows_and_box_lines_are_coherent(self):
        checked = 0
        for team_game_id, team_game in self.team_games.items():
            rows = self.draws[team_game_id]
            self.assertEqual(len(rows), cr.DRAW_COUNT)
            players = {player["playerId"]: player for player in team_game["players"]}
            for draw_index, row in enumerate(rows):
                self.assertEqual(row["drawIndex"], draw_index)
                self.assertEqual(row["teamDrawId"], team_game["teamDrawIds"][draw_index])
                self.assertEqual(row["gameDrawId"], team_game["gameDrawIds"][draw_index])
                self.assertEqual(row["otPeriods"], team_game["otPeriods"][draw_index])
                self.assertAlmostEqual(row["budgetTotal"],
                                       team_game["budgetByDraw"][draw_index], places=6)
                self.assertAlmostEqual(row["residualMinutes"],
                                       team_game["residualBucket"]["minutes"][draw_index],
                                       places=6)
                self.assertEqual(len(row["players"]), len(players))
                for entry in row["players"]:
                    player = players[entry["playerId"]]
                    self.assertAlmostEqual(entry["minutes"],
                                           player["minutes"][draw_index], places=6)
                    self.assertAlmostEqual(entry["fpts"], player["fpts"][draw_index],
                                           places=6)
                    line = entry["boxLine"]
                    self.assertAlmostEqual(line["min"], entry["minutes"], places=5)
                    self.assertEqual(entry["fpts"], model.score(line, oe.PRIMARY_WEIGHTS))
                    self.assertEqual(
                        line["pts"],
                        2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"] + line["ftm"])
                    validated = cr.validate_rotation_line(line)
                    self.assertEqual(validated["fpts"], entry["fpts"])
                    # Canonical line key set.
                    self.assertEqual(set(line), set(model.COUNTS) | {"min"})
                    checked += 1
                    if checked > 2500:
                        break
                if checked > 2500:
                    break
            if checked > 2500:
                break
        self.assertGreater(checked, 1000)

    def test_player_game_draws_loader_matches_fixture(self):
        team_game_id = self.manifest["teamGameIds"][0]
        team_game = self.team_games[team_game_id]
        for player in team_game["players"][:3]:
            loaded = cr.player_game_draws(self.fixture, player["playerGameKey"])
            self.assertEqual(loaded["teamDrawIds"], team_game["teamDrawIds"])
            self.assertEqual(loaded["gameDrawIds"], team_game["gameDrawIds"])
            self.assertEqual(loaded["minutes"], player["minutes"])
            self.assertEqual(loaded["fpts"], player["fpts"])
            self.assertEqual(loaded["asIssuedMedianFpts"], player["asIssuedMedianFpts"])
            self.assertEqual(len(loaded["boxLines"]), cr.DRAW_COUNT)
            line = loaded["boxLines"][0]
            self.assertEqual(loaded["fpts"][0], model.score(line, oe.PRIMARY_WEIGHTS))
        with self.assertRaises(KeyError):
            cr.player_game_draws(self.fixture, "2025|9999999999|0000000")

    def test_audit_probes_reproduce_structured_failures(self):
        probes = self.fixture["expected"]["auditProbes"]
        expected_reasons = {
            "infeasible_caps": cr.REASON_CAPS_BELOW_BUDGET,
            "floors_above_budget": cr.REASON_FLOORS_ABOVE_BUDGET,
            "negative_bounds": cr.REASON_NEGATIVE_BOUNDS,
            "missing_team": cr.REASON_MISSING_TEAM,
        }
        self.assertEqual(set(probes), set(expected_reasons))
        for name, reason in expected_reasons.items():
            probe = probes[name]
            self.assertEqual(probe["expectedReason"], reason)
            result = cr.simulate_team_rotation(probe["spec"], on_infeasible="abstain")
            self.assertEqual(result["status"], cr.ABSTAIN_STATUS)
            self.assertEqual(result["reason"], reason)
            with self.assertRaises(cr.RotationError) as caught:
                cr.simulate_team_rotation(probe["spec"])
            self.assertEqual(caught.exception.code, reason)
            if name == "infeasible_caps":
                self.assertEqual(probe["spec"]["residual"]["bounds"], [0.0, 10.0])

    def test_audit_case_semantics_in_fixture(self):
        cases = self.manifest["auditCaseTeamGames"]
        # Competing players: the two players share exactly 64 minutes and one
        # of them receives the open slot in each draw.
        comp_id = cases["competing_open_minutes"][0]
        comp = self.team_games[comp_id]
        by_id = {player["playerId"]: player for player in comp["players"]}
        a = np.asarray(by_id["compA"]["minutes"])
        b = np.asarray(by_id["compB"]["minutes"])
        self.assertTrue(np.allclose(a + b, 64.0, atol=1e-6))
        self.assertTrue(np.allclose(np.sort(np.stack([a, b]), axis=0)[1], 47.0, atol=1e-6))
        self.assertTrue(np.allclose(np.sort(np.stack([a, b]), axis=0)[0], 17.0, atol=1e-6))
        # Exact 320-draw means: 34.8125 / 29.1875 (weight expectations 35.0 / 29.0;
        # transfers +22.8125 / +17.1875).
        self.assertAlmostEqual(float(a.mean()), 34.8125, places=9)
        self.assertAlmostEqual(float(b.mean()), 29.1875, places=9)
        self.assertAlmostEqual(float(a.mean()) - 12.0, 22.8125, places=9)
        self.assertAlmostEqual(float(b.mean()) - 12.0, 17.1875, places=9)
        # Confirmed absence: absent teammate is an official zero yet is listed
        # in the team-game, and the team still reaches its 240-minute budget.
        absent_ids = cases["confirmed_teammate_absence"]
        self.assertGreaterEqual(len(absent_ids), 2)
        for team_game_id in absent_ids:
            team_game = self.team_games[team_game_id]
            absent = [player for player in team_game["players"] if player["officialZero"]]
            self.assertEqual(len(absent), 1)
            self.assertEqual(set(absent[0]["minutes"]), {0.0})
            self.assertEqual(team_game["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
        # Bench player missing from the feed: residual bucket carries minutes
        # while the residual target equals mean 40 (modeled sum 200).
        residual_id = cases["bench_missing_residual"][0]
        residual_game = self.team_games[residual_id]
        residual = residual_game["residualBucket"]
        self.assertEqual(residual["bounds"], [0.0, 60.0])
        self.assertAlmostEqual(float(np.mean(residual["minutes"])), 40.0, places=5)
        # No-OT case: budget exactly 240 on every draw.
        no_ot_id = cases["no_ot"][0]
        no_ot = self.team_games[no_ot_id]
        self.assertEqual(set(no_ot["otPeriods"]), {0})
        self.assertEqual(set(no_ot["budgetByDraw"]), {240.0})
        # Real replay team-games are present with season=2025 metadata.
        real_ids = self.manifest["metadata"]["realTeamGameIds"]
        self.assertGreaterEqual(len(real_ids), 2)
        for team_game_id in real_ids:
            team_game = self.team_games[team_game_id]
            self.assertEqual(team_game["season"], "2025")
            self.assertRegex(team_game["gameId"], r"^\d{10}$")
            self.assertTrue(team_game["team"])
            self.assertTrue(team_game["targetDate"])
            self.assertEqual(team_game["originSlot"][:2], "E1")
            self.assertEqual(team_game["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)


    # --- reviewer corrections (2026-12-31): F1, F2, F3, F4, F5, F7, F9, F11 ---

    def test_real_fixture_team_games_use_game_level_shared_ot(self):
        """F1: the real fixture team-games share one game-level OT draw."""
        real_ids = self.manifest["metadata"]["realTeamGameIds"]
        by_game: dict[str, list[dict]] = {}
        for team_game_id in real_ids:
            team_game = self.team_games[team_game_id]
            by_game.setdefault(team_game["gameId"], []).append(team_game)
        expected_counts = {"0022500318": {0: 294, 2: 26}, "0022500320": {0: 318, 2: 2}}
        self.assertEqual(set(by_game), set(expected_counts))
        for game_id, teams in by_game.items():
            self.assertEqual(len(teams), 2)
            first, second = teams
            self.assertEqual(first["otSource"], "shared_game_draw")
            self.assertEqual(second["otSource"], "shared_game_draw")
            self.assertEqual(first["otPeriods"], second["otPeriods"])
            self.assertEqual(first["gameDrawIds"], second["gameDrawIds"])
            values, counts = np.unique(first["otPeriods"], return_counts=True)
            observed = {int(value): int(count) for value, count in zip(values, counts)}
            self.assertEqual(observed, expected_counts[game_id])
            # Budget follows the shared OT draw on both teams.
            for team_game in teams:
                for draw, ot in enumerate(team_game["otPeriods"]):
                    self.assertAlmostEqual(float(team_game["budgetByDraw"][draw]),
                                           240.0 + 25.0 * float(ot), places=6)
        # Synthetic shared-OT audit game also shares the game-level draw.
        shared = [self.team_games[team_id]
                  for team_id in self.manifest["auditCaseTeamGames"]["shared_ot"]]
        self.assertEqual(shared[0]["otPeriods"], shared[1]["otPeriods"])
        self.assertEqual(shared[0]["otSource"], "shared_game_draw")
        self.assertEqual(shared[1]["otSource"], "shared_game_draw")

    def test_serialized_fixture_budget_tolerance_is_documented(self):
        """F2: serialized 6-dp rounding gives <=5e-6 deviation; tolerance 1e-5."""
        deviations: list[float] = []
        for team_game in self.fixture["teamGames"]:
            residual = [float(value) for value in team_game["residualBucket"]["minutes"]]
            players = [[float(value) for value in player["minutes"]]
                       for player in team_game["players"]]
            for draw in range(team_game["drawCount"]):
                total = math.fsum([residual[draw]] + [values[draw] for values in players])
                budget = 240.0 + 25.0 * float(team_game["otPeriods"][draw])
                deviations.append(abs(total - budget))
        self.assertEqual(len(deviations), 11 * 320)
        self.assertLessEqual(max(deviations), 1e-5)
        self.assertGreater(max(deviations), 1e-6)
        self.assertEqual(sum(1 for value in deviations if value >= 5e-7), 1332)
        self.assertEqual(sum(1 for value in deviations if value >= 1e-6), 782)
        summary = json.loads((EVIDENCE_DIR / "diagnostic-summary.json").read_text(
            encoding="utf-8"))
        serialized = summary["constraints"]["serializedFixture"]
        self.assertEqual(serialized["serializedPrecisionDecimals"], 6)
        self.assertEqual(serialized["serializedToleranceMinutes"], 1e-5)
        self.assertEqual(serialized["inMemoryToleranceMinutes"], 1e-6)
        self.assertEqual(serialized["draws"], 11 * 320)
        self.assertAlmostEqual(serialized["maxAbsBudgetDeviation"], max(deviations),
                               places=12)
        self.assertEqual(serialized["drawsAtLeastHalfRoundingUnit"], 1332)
        self.assertEqual(serialized["drawsAtLeast1e-6"], 782)
        # The in-memory/pre-rounding constraints remain at 1e-6 / ~1e-13.
        self.assertEqual(
            summary["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
        self.assertLessEqual(summary["constraints"]["teamTotalMaxAbsError"], 1e-6)
        for team_game in self.fixture["teamGames"]:
            self.assertEqual(
                team_game["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"], 1.0)
            self.assertLessEqual(team_game["constraints"]["teamTotalMaxAbsError"], 1e-6)
        for name, payload in summary["fixture"]["serialized"].items():
            if name == "note":
                self.assertIn("1e-5", str(payload))
        self.assertIn("1e-5", summary["fixture"]["serialized"]["note"])

    def test_oracle_coverage_artifact_and_predictions_float64(self):
        """F3/F4: oracle coverage artifact is footnoted; npz draws are float64."""
        summary = json.loads((EVIDENCE_DIR / "diagnostic-summary.json").read_text(
            encoding="utf-8"))
        artifact = summary["realizedLineupUpperBound"]["oracleCoverageArtifact"]
        self.assertEqual(artifact["cases"], 217)
        self.assertEqual(artifact["actualMinutesAtMost6dp"], 78)
        self.assertAlmostEqual(artifact["rate"], 0.359447, places=6)
        self.assertIn("rounding artifact", artifact["note"])
        self.assertIn("78/217", artifact["note"])
        self.assertEqual(summary["predictions"]["dtype"], "float64")
        npz = np.load(EVIDENCE_DIR / "predictions.npz")
        for name in ("independent_fpts", "independent_minutes",
                     "feasible_fpts", "feasible_minutes",
                     "realized_fpts", "realized_minutes"):
            self.assertEqual(str(npz[name].dtype), "float64", name)
        self.assertEqual(npz["drawIds"].tolist(), list(range(cr.DRAW_COUNT)))

    def test_predictions_npz_float64_reproduces_scorecard_brier(self):
        """F4: float64 npz reproduces strict-threshold Brier exactly."""
        summary = json.loads((EVIDENCE_DIR / "scorecard-summary.json").read_text(
            encoding="utf-8"))
        cases = [json.loads(line) for line in
                 (EVIDENCE_DIR / "cases.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        outcomes = {row["playerGameKey"]: row for row in
                    (json.loads(line) for line in
                     (EVIDENCE_DIR / "outcomes.jsonl").read_text(
                         encoding="utf-8").splitlines() if line.strip())}
        npz = np.load(EVIDENCE_DIR / "predictions.npz")
        self.assertEqual(list(npz["caseKeys"]), [case["caseKey"] for case in cases])
        played = [index for index, case in enumerate(cases)
                  if outcomes[case["playerGameKey"]]["outcomeState"] == "verified_played"]
        self.assertEqual(len(played), 217)
        actual = np.asarray([outcomes[cases[index]["playerGameKey"]]["actualFpts"]
                             for index in played], dtype=float)

        def brier(draws: np.ndarray) -> float:
            values = []
            for threshold in (10.6, 16.5, 19.95, 22.35):
                probability = (draws > threshold).mean(axis=1)
                hit = (actual > threshold).astype(float)
                values.append(float(np.mean((probability - hit) ** 2)))
            return float(np.mean(values))

        for arm, key in (("independent_exposure", "independent_fpts"),
                         ("feasible_rotation", "feasible_fpts")):
            expected = summary["main"]["arms"][arm]["metrics"]["meanBrier"]
            self.assertAlmostEqual(brier(npz[key][played].astype(float)), expected,
                                   places=12, msg=arm)
        realized_expected = summary["realizedLineupUpperBound"]["arms"][
            "realized_lineup_oracle"]["metrics"]["meanBrier"]
        self.assertAlmostEqual(brier(npz["realized_fpts"][played].astype(float)),
                               realized_expected, places=12)
        # The realized oracle point mass sits at round(actual, 6); strict
        # equality against actual minutes is a rounding artifact (78/217).
        realized_minutes = npz["realized_minutes"][played].astype(float)
        actual_minutes = np.asarray(
            [outcomes[cases[index]["playerGameKey"]]["actualMinutes"]
             for index in played], dtype=float)
        # The oracle is a point mass at round(actual, 6); the interval contains
        # the actual only when its 6-dp value equals the actual exactly.
        lower = np.quantile(realized_minutes, 0.25, axis=1)
        upper = np.quantile(realized_minutes, 0.75, axis=1)
        coverage = np.mean((lower <= actual_minutes) & (actual_minutes <= upper))
        self.assertAlmostEqual(float(coverage), 0.359447, places=6)
        self.assertEqual(int(np.sum(actual_minutes == realized_minutes[:, 0])), 78)

    def test_artifact_checksum_manifest_covers_evidence_and_fixture(self):
        """F11: SHA256SUMS + hashes.json cover evidence, fixture, code, report."""
        evidence_sums: dict[str, str] = {}
        for line in (EVIDENCE_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                evidence_sums[name.strip()] = digest
        self.assertIn("hashes.json", evidence_sums)
        self.assertIn("diagnostic-summary.json", evidence_sums)
        self.assertIn("handoff.md", evidence_sums)
        for name, digest in evidence_sums.items():
            self.assertEqual(cr._sha256_file(EVIDENCE_DIR / name), digest, name)

        fixture_sums: dict[str, str] = {}
        for line in (cr.FIXTURE_ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                fixture_sums[name.strip()] = digest
        for expected_name in ("manifest.json", "team-games.json", "draws.jsonl",
                              "expected.json", "README.md"):
            self.assertIn(expected_name, fixture_sums)
        for name, digest in fixture_sums.items():
            self.assertEqual(cr._sha256_file(cr.FIXTURE_ROOT / name), digest, name)

        payload = json.loads((EVIDENCE_DIR / "hashes.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["manifestVersion"], "part2-task5-artifact-hashes-1")
        self.assertEqual(payload["fixtureManifestSha256"], self.manifest_sha)
        self.assertEqual(payload["fixtureDataSha256"], self.manifest["fixtureDataSha256"])
        for group in ("evidence", "fixture", "code", "reports"):
            self.assertTrue(payload["groups"][group], group)
        self.assertIn("model/challenger_rotation.py", payload["groups"]["code"])
        self.assertIn("tests/test_challenger_rotation.py", payload["groups"]["code"])
        self.assertIn(
            "implementation/part-2-task-5-team-rotation-20261230-211358.md",
            payload["groups"]["reports"])
        for relative, meta in payload["entries"].items():
            self.assertEqual(cr._sha256_file(ROOT / relative), meta["sha256"], relative)
            self.assertGreater(meta["bytes"], 0)
        digest = hashlib.sha256(json.dumps(
            payload["entries"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(payload["artifactDigest"], digest)

    def test_diagnostic_status_and_line_audit_accounting(self):
        """F5/F7/F9: cohort status counts, line-audit breakdown, subgroup FPTS."""
        summary = json.loads((EVIDENCE_DIR / "diagnostic-summary.json").read_text(
            encoding="utf-8"))
        counts = summary["counts"]
        self.assertEqual(counts["modelledInjuryStatusCounts"],
                         {"out": 65, "doubtful": 1, "questionable": 12,
                          "probable": 8, "available": 2, "unknown": 250})
        self.assertEqual(counts["reportListedInjuryStatusCounts"],
                         {"available": 3, "doubtful": 1, "out": 65,
                          "probable": 8, "questionable": 13})
        self.assertEqual(counts["inReportPlayerGames"], 88)
        self.assertEqual(counts["playProbabilityInOpenIntervalPlayerGames"], 272)
        self.assertEqual(counts["officialZeroPlayProbabilityZeroPlayerGames"], 66)
        self.assertEqual(counts["appearanceRateLt1PlayerGames"], 272)
        self.assertEqual(counts["officialZeroPlayerGames"], 66)
        self.assertEqual(counts["playerGames"], 338)
        breakdown = summary["lineAudit"]["breakdown"]
        self.assertEqual(breakdown["realFixturePlayerGames"], 68)
        self.assertEqual(breakdown["realFixtureLinesChecked"], 21760)
        self.assertEqual(breakdown["realFixtureOfficialZeroBlankLines"], 2560)
        self.assertEqual(breakdown["regeneratedValidatedPlayerGames"], 272)
        self.assertEqual(breakdown["regeneratedValidatedLines"], 87040)
        self.assertEqual(breakdown["officialZeroBlankLines"], 21120)
        self.assertEqual(breakdown["independentIssuedPlayerGames"], 272)
        self.assertEqual(breakdown["independentLinesChecked"], 87040)
        self.assertEqual(breakdown["syntheticFixturePlayerGames"], 46)
        self.assertEqual(breakdown["syntheticFixtureLines"], 14720)
        self.assertEqual(breakdown["syntheticFixtureValidatedAtGeneration"], 14080)
        self.assertEqual(breakdown["syntheticFixtureOfficialZeroBlankLines"], 640)
        self.assertEqual(breakdown["allFixtureLines"], 36480)
        self.assertEqual(summary["lineAudit"]["feasibleRotation"]["linesChecked"], 21760)
        self.assertEqual(summary["lineAudit"]["independentExposure"]["linesChecked"], 87040)
        self.assertEqual(summary["lineAudit"]["feasibleRotation"]["scoreMismatches"], 0)
        # F9: unreported subgroup FPTS cov80 0.7706 -> 0.8312 (0.77 -> 0.83).
        unreported = summary["subgroups"]["unreported"]
        self.assertEqual(unreported["cases"], 231)
        self.assertAlmostEqual(unreported["independent"]["fptsCoverage80"], 0.7706,
                               places=4)
        self.assertAlmostEqual(unreported["feasible"]["fptsCoverage80"], 0.8312,
                               places=4)
        self.assertAlmostEqual(unreported["independent"]["fptsCoverage50"], 0.4372,
                               places=4)
        self.assertAlmostEqual(unreported["feasible"]["fptsCoverage50"], 0.5671,
                               places=4)


if __name__ == "__main__":
    unittest.main()
