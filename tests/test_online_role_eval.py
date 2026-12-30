"""Regression tests for the Task 2 online-role evaluation module."""
from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import model
from . import online_role_eval as oe


def _quarter_for(minutes):
    cells = []
    remaining = float(minutes)
    for index in range(4):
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


def _prior_pool(rows):
    league_rates = {
        "fga2": 0.16, "fga3": 0.06, "fta": 0.06, "ast": 0.07, "oreb": 0.05,
        "dreb": 0.11, "stl": 0.03, "blk": 0.02, "tov": 0.04,
        "pf": 0.09, "tf": 0.0, "ff": 0.0,
    }
    return {
        "priors": {
            "version": "role-cohorts-1", "cohorts": [],
            "league": {"rates": league_rates,
                       "conversion": {"fg2": 0.5, "fg3": 0.35, "ft": 0.78}},
            "through": "2026-01-09",
        },
        "pools": {
            None: {
                "rows": list(rows),
                "weights": np.ones(len(rows), dtype=float) / len(rows),
                "minutesMean": 24.0, "minutesStd": 8.0,
                "trainingPlayers": 5,
            }
        },
        "rookiePool": None,
        "rookiePoolStatus": "fallback_league_pool",
    }


PARAMS = {
    "minutesHalfLifeDays": 14, "minutesPriorGames": 4,
    "rateHalfLifeDays": 28, "ratePriorMinutes": 120,
    "conversionHalfLifeDays": 300, "conversionPriorAttempts": 50,
    "sigmaS0": 3, "sigmaS1": 15,
    "returnHalfLifeMultiplier": 3.0, "returnExtraSigma": 2.5,
    "returnSigmaDecay": 0.6,
}


def _played_rows(start=date(2025, 12, 1), count=12, minutes=28.0):
    rows = []
    for index in range(count):
        day = start + timedelta(days=index)
        value = minutes + (index % 3) - 1
        rows.append(_played_row(day, minutes=value, game=f"g{index}"))
    return rows


class OnlineRoleEvalTests(unittest.TestCase):
    def test_fast_scorer_matches_model_score(self):
        lines = [
            _played_row(date(2026, 1, 1), minutes=30),
            {**_played_row(date(2026, 1, 2), minutes=38, fga=24, fgm=15,
                           fg3a=9, fg3m=5, fta=8, ftm=6, ast=15, oreb=4,
                           dreb=9, stl=2, blk=1, tov=2)},
        ]
        fast = oe.fast_score_lines(lines, oe.PRIMARY_WEIGHTS)
        slow = np.asarray([model.score(line, oe.PRIMARY_WEIGHTS)
                           for line in lines])
        np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-9)

    def test_profile_forecast_is_coherent_and_online_moves_after_anchor(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        fixed_rows = rows[:10]
        anchor = rows[9]["date"]
        fixed_profile = oe.build_pooled_profile(
            fixed_rows, "2026-01-16", "T1", pool, PARAMS,
            as_of_date=anchor, arm_label="pooled_fixed")
        updated = rows + [
            _played_row(date(2026, 1, 13), minutes=38, game="late1"),
            _played_row(date(2026, 1, 15), minutes=41, game="late2"),
        ]
        online_profile = oe.build_pooled_profile(
            updated, "2026-01-16", "T1", pool, PARAMS,
            as_of_date="2026-01-16", arm_label="online_update")
        self.assertIsNotNone(fixed_profile)
        self.assertIsNotNone(online_profile)
        self.assertGreater(
            online_profile["onlineRoleMetadata"]["mHat"],
            fixed_profile["onlineRoleMetadata"]["mHat"])
        result = oe.simulate_profile(
            online_profile, player_id="p1", team="T1",
            game={"gameId": "target", "targetDate": "2026-01-16"},
            weights=oe.PRIMARY_WEIGHTS, seed=17)
        self.assertEqual(result["forecastBasis"], "assumes_playing")
        self.assertEqual(len(result["_draws"]), oe.DRAW_COUNT)
        self.assertEqual(len(result["_minutesDraws"]), oe.DRAW_COUNT)
        lines = result["_research"]["lines"]
        self.assertEqual(len(lines), oe.DRAW_COUNT)
        for line in lines[:20]:
            self.assertLessEqual(line["fgm"], line["fga"])
            self.assertLessEqual(line["fg3m"], line["fg3a"])
            self.assertLessEqual(line["ftm"], line["fta"])
            self.assertEqual(
                line["pts"],
                2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"]
                + line["ftm"])
        summary = oe.opportunity_summary(lines)
        self.assertIn("fgaMean", summary)
        self.assertGreaterEqual(summary["fgaMean"], 0.0)

    def test_recent_profile_forecasts(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        params = {
            "minutesHalfLifeDays": 14, "minutesPriorGames": 4,
            "rateHalfLifeDays": 14, "ratePriorMinutes": 60,
            "conversionHalfLifeDays": 300, "conversionPriorAttempts": 25,
            "sigmaS0": 3, "sigmaS1": 15,
            "longRunHalfLifeDays": 365.0,
            "longRunMinutesPriorGames": 4.0,
            "longRunRatePriorMinutes": 120.0,
            "longRunConversionPriorAttempts": 50.0,
        }
        profile = oe.build_recent_profile(
            rows, "2026-01-16", "T1", pool, params)
        self.assertIsNotNone(profile)
        result = oe.simulate_profile(
            profile, player_id="p1", team="T1",
            game={"gameId": "target", "targetDate": "2026-01-16"},
            weights=oe.PRIMARY_WEIGHTS, seed=19)
        self.assertEqual(result["forecastBasis"], "assumes_playing")
        self.assertEqual(len(result["_draws"]), oe.DRAW_COUNT)

    def test_dispersion_transform_is_paired_at_one_and_widens(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        profile = oe.build_pooled_profile(
            rows, "2026-01-16", "T1", pool, PARAMS,
            as_of_date="2026-01-16", arm_label="online_update")
        result = oe.simulate_profile(
            profile, player_id="p1", team="T1",
            game={"gameId": "target", "targetDate": "2026-01-16"},
            weights=oe.PRIMARY_WEIGHTS, seed=23)
        base_lines = result["_research"]["lines"]
        base_minutes = np.asarray(result["_minutesDraws"], dtype=float)
        same_lines, same_minutes, same_scores = oe.dispersion_lines(
            base_lines, base_minutes, profile, 1.0, seed=23)
        np.testing.assert_allclose(same_minutes, base_minutes)
        np.testing.assert_allclose(same_scores, result["_draws"])
        lines, minutes, scores = oe.dispersion_lines(
            base_lines, base_minutes, profile, 1.4, seed=23)
        self.assertGreater(float(np.std(minutes)), float(np.std(base_minutes)))
        self.assertAlmostEqual(float(np.median(minutes)),
                               float(np.median(base_minutes)), delta=1.5)
        self.assertEqual(len(scores), oe.DRAW_COUNT)
        self.assertTrue(np.all(np.isfinite(scores)))
        for line in lines[:20]:
            self.assertEqual(
                line["pts"],
                2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"]
                + line["ftm"])

    def test_bios_from_year_fallback_and_season_year(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bios.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "playerId": "a", "firstSeasonYear": 2025,
                    "fromYear": 2025}) + "\n")
                handle.write(json.dumps({
                    "playerId": "b", "firstSeasonYear": None,
                    "fromYear": 2026}) + "\n")
                handle.write(json.dumps({
                    "playerId": "c", "error": "missing"}) + "\n")
            bios = oe.load_bios(path)
            self.assertEqual(bios, {"a": 2025, "b": 2026})
        self.assertEqual(oe.season_year("2025-10-21"), 2025)
        self.assertEqual(oe.season_year("2026-04-15"), 2025)
        self.assertEqual(oe.season_year("2026-10-21"), 2026)

    def test_rookie_pool_selection_uses_first_career_games_only(self):
        bios = {}
        final_rows = {}
        for index in range(12):
            pid = f"r{index}"
            bios[pid] = 2025
            first = date(2025, 10, 21 + index % 5)
            rows = []
            for game in range(12):
                day = first + timedelta(days=game * 2)
                rows.append(_played_row(day, player=pid,
                                        minutes=22.0 + game, game=f"{pid}-{game}"))
            final_rows[pid] = rows
        pool = oe.fit_rookie_pool(
            final_rows, bios, date(2026, 1, 9),
            league_rates={"fga2": 0.16, "fga3": 0.06, "fta": 0.06,
                          "ast": 0.07, "oreb": 0.05, "dreb": 0.11,
                          "stl": 0.03, "blk": 0.02, "tov": 0.04},
            league_conversion={"fg2": 0.5, "fg3": 0.35, "ft": 0.78},
            max_games=10, minimum_rows=50)
        self.assertIsNotNone(pool)
        self.assertEqual(pool["trainingPlayers"], 12)
        self.assertLessEqual(pool["rowCount"], 120)


if __name__ == "__main__":
    unittest.main()
