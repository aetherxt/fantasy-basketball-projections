import copy
import http.client
import importlib
import io
import json
import os
import sqlite3
import sys
import threading
import unittest
from contextlib import redirect_stdout
from datetime import date
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import player_outputs, retention, service, thresholds
from .backtest import _attainment_summary
from .evaluation import evaluate
from .model import forecast, history, score, scoring_version
from .scorecard import scorecard, update_scorecard
from .service import _save_appearances, connect, pack, player_view, roster_view, unpack


def appearance_row(game, day, *, player="p1", team="DEN", minutes=30.0, pts=20,
                   starter=True, status="played"):
    # Keep the canonical shooting/points identity coherent for the C18 donor
    # validator while preserving the requested fantasy points total.
    fgm = pts // 2
    ftm = pts % 2
    return {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": "LAL", "min": minutes, "starter": starter, "status": status,
        "pts": pts, "fgm": fgm, "fga": fgm + 4, "fg3m": 0, "fg3a": 1,
        "ftm": ftm, "fta": ftm, "oreb": 1, "dreb": 4, "ast": 3, "stl": 1,
        "blk": 0, "tov": 2, "pf": 1, "tf": 0, "ff": 0,
    }


def dnp_row(game, day, *, player="p1", team="DEN", status="dnp"):
    return {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": "LAL", "min": 0, "status": status,
    }


def team_game_row(game, day, team="DEN"):
    return {"game": game, "date": day, "team": team, "pace": 99.0,
            "off_rating": 112.0, "def_rating": 110.0,
            "opp_tov_per100": 14.0, "opp_misses_per100": 44.0,
            "opp_fta_per100": 21.0}


def save_team_games(db, rows):
    for row in rows:
        db.execute("INSERT OR REPLACE INTO team_games VALUES (?,?,?)",
                   (str(row["game"]), str(row["team"]), pack(row)))


def test_snapshot(league="1", roster="7", issued="2026-12-10T12:00:00+00:00",
                  forecasts=None, people=None, roster_rows=None, weights=None,
                  model="quarter-role-closing-6", scoring=None,
                  schedule_weeks=None):
    weights = {"pts": 1} if weights is None else weights
    forecasts = forecasts or {}
    people = people or {}
    if roster_rows is None:
        roster_rows = [{"playerId": pid, "sleeperId": f"s{pid}", "name": f"Player {pid}"}
                       for pid in sorted(forecasts)]
    return {
        "schemaVersion": 1, "modelVersion": model,
        "scoringVersion": scoring or scoring_version(weights),
        "issuedAt": issued, "dataThrough": issued[:10],
        "leagueId": league, "leagueName": "Test League", "rosterId": roster,
        "currentWeek": 9, "sources": {}, "state": {},
        "scoringWeights": weights,
        "scheduleWeeksByDate": schedule_weeks or {},
        "people": people, "forecasts": forecasts, "results": {},
        "roster": roster_rows, "forms": {}, "weekSchedule": {},
    }


def saved_forecast(game_id, day, *, draws, minutes_draws=None, issued_at=None,
                   week=9, tipoff="2026-12-12T00:00:00+00:00",
                   basis="assumes_playing", scoring_version_value="s1",
                   model_version="m1", threshold_stats=None, projected=None):
    game = {
        "gameId": game_id, "date": day, "week": week,
        "tipoff": tipoff, "forecastBasis": basis,
        "issuedAt": issued_at, "forecastId": f"f-{game_id}",
    }
    if draws is not None:
        game["_draws"] = list(draws)
    if minutes_draws is not None:
        game["_minutesDraws"] = list(minutes_draws)
    if projected is not None:
        game["projectedFpts"] = projected
    if threshold_stats is not None:
        game["thresholdStats"] = threshold_stats
    else:
        if basis == "official_status_zero":
            game["thresholdStats"] = thresholds.official_zero_statistics(
                scoring_version=scoring_version_value, model_version=model_version,
                issued_at=issued_at or "2026-12-10T12:00:00+00:00")
        elif basis == "assumes_playing" and draws is not None:
            game["thresholdStats"] = thresholds.forecast_statistics(
                draws, minutes_draws or [], scoring_version=scoring_version_value,
                model_version=model_version,
                issued_at=issued_at or "2026-12-10T12:00:00+00:00")
    return game


def insert_snapshot(db, snapshot, league=None, roster=None):
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (league or snapshot["leagueId"], roster or snapshot["rosterId"],
                snapshot["issuedAt"], pack(snapshot)))
    db.commit()


class ThresholdParsingAndForecastUnitTest(unittest.TestCase):
    def test_defaults_validation_dedupe_negative_and_fractional_thresholds(self):
        self.assertEqual(thresholds.parse_fpts_thresholds(None), [20.0, 22.0, 25.0, 30.0])
        self.assertEqual(thresholds.parse_minutes_thresholds(None), [25.0, 30.0])
        self.assertEqual(thresholds.parse_fpts_thresholds("20, 22,22,25.5"),
                         [20.0, 22.0, 25.5])
        self.assertEqual(thresholds.parse_fpts_thresholds(["-5", 0, -5.0, 21.5]),
                         [-5.0, 0.0, 21.5])
        self.assertEqual(thresholds.parse_minutes_thresholds("24.5, 30"), [24.5, 30.0])
        self.assertEqual(thresholds.parse_minutes_thresholds("0,-0,0"), [0.0])
        for raw, parser in (
            ("nan", thresholds.parse_fpts_thresholds),
            ("inf", thresholds.parse_fpts_thresholds),
            ([float("nan")], thresholds.parse_fpts_thresholds),
            ([float("inf")], thresholds.parse_fpts_thresholds),
            (True, thresholds.parse_fpts_thresholds),
            ("", thresholds.parse_fpts_thresholds),
            ([], thresholds.parse_fpts_thresholds),
            ("20,,22", thresholds.parse_fpts_thresholds),
            ("-1", thresholds.parse_minutes_thresholds),
            ([-0.1], thresholds.parse_minutes_thresholds),
            ([float("nan")], thresholds.parse_minutes_thresholds),
            (list(range(51)), thresholds.parse_fpts_thresholds),
        ):
            with self.subTest(raw=raw, parser=parser.__name__):
                with self.assertRaises(ValueError):
                    parser(raw)

    def test_inclusive_attainment_ties_negative_and_fractional_thresholds(self):
        result = thresholds.forecast_statistics(
            [20, 22, 22, 25], [10, 25, 30],
            fpts_thresholds=[22, 21.5, -5, 25.1],
            minutes_thresholds=[25, 24.5, 30, 0, 25.1],
            scoring_version="s1", model_version="m1",
            issued_at="2026-12-10T12:00:00+00:00")
        self.assertEqual(result["version"], thresholds.VERSION)
        self.assertEqual(result["operator"], ">=")
        self.assertEqual(result["basis"], "full_game_conditional_if_plays")
        self.assertEqual(result["scoringVersion"], "s1")
        self.assertEqual(result["modelVersion"], "m1")
        self.assertEqual(result["issuedAt"], "2026-12-10T12:00:00+00:00")
        self.assertEqual(result["source"], "final_weighted_resampled_draws")
        self.assertEqual(result["coverage"], "available")
        fpts = {entry["threshold"]: entry for entry in result["fpts"]["thresholds"]}
        self.assertEqual(fpts[22.0]["hits"], 3)
        self.assertEqual(fpts[22.0]["draws"], 4)
        self.assertAlmostEqual(fpts[22.0]["probability"], 0.75)
        self.assertAlmostEqual(fpts[22.0]["rate"], 0.75)
        self.assertTrue(fpts[22.0]["available"])
        self.assertAlmostEqual(fpts[21.5]["probability"], 0.75)
        self.assertAlmostEqual(fpts[-5.0]["probability"], 1.0)
        self.assertAlmostEqual(fpts[25.1]["probability"], 0.0)
        minutes = {entry["threshold"]: entry for entry in result["minutes"]["thresholds"]}
        self.assertEqual(minutes[25.0]["hits"], 2)
        self.assertEqual(minutes[25.0]["sampleSize"], 3)
        self.assertAlmostEqual(minutes[25.0]["probability"], 2 / 3, places=6)
        self.assertAlmostEqual(minutes[24.5]["probability"], 2 / 3, places=6)
        self.assertAlmostEqual(minutes[30.0]["probability"], 1 / 3, places=6)
        self.assertAlmostEqual(minutes[0.0]["probability"], 1.0)
        self.assertAlmostEqual(minutes[25.1]["probability"], 1 / 3, places=6)
        self.assertEqual(result["distributionEvidence"]["fpts"]["draws"], 4)
        self.assertEqual(result["distributionEvidence"]["fpts"]["min"], 20.0)
        self.assertEqual(result["distributionEvidence"]["fpts"]["max"], 25.0)
        self.assertEqual(result["distributionEvidence"]["minutes"]["sampleSize"], 3)
        self.assertEqual(result["fpts"]["quantiles"], result["fpts"]["p10"] and
                         result["fpts"]["quantiles"])
        self.assertIn("separateFromStrictLockIn", result)
        self.assertEqual(result["fixedThresholds"]["fpts"], [20.0, 22.0, 25.0, 30.0])
        self.assertEqual(result["fixedThresholds"]["minutes"], [25.0, 30.0])

    def test_one_draw_exact_quantiles_and_probabilities(self):
        result = thresholds.forecast_statistics(
            [22], [30], scoring_version="s1",
            fpts_thresholds=[22, 22.1, 0, -1],
            minutes_thresholds=[30, 30.1, 0])
        self.assertEqual(result["coverage"], "available")
        self.assertEqual(result["draws"], 1)
        self.assertEqual(result["distributionEvidence"]["fpts"]["draws"], 1)
        self.assertEqual(result["distributionEvidence"]["fpts"]["p10"], 22.0)
        self.assertEqual(result["distributionEvidence"]["fpts"]["p90"], 22.0)
        fpts = {entry["threshold"]: entry["probability"]
                for entry in result["fpts"]["thresholds"]}
        self.assertEqual(fpts, {22.0: 1.0, 22.1: 0.0, 0.0: 1.0, -1.0: 1.0})
        minutes = {entry["threshold"]: entry["probability"]
                   for entry in result["minutes"]["thresholds"]}
        self.assertEqual(minutes, {30.0: 1.0, 30.1: 0.0, 0.0: 1.0})

    def test_official_zero_unavailable_unknown_and_legacy_snapshots(self):
        zero = thresholds.forecast_view_statistics(
            {"forecastBasis": "official_status_zero",
             "issuedAt": "2026-12-10T12:00:00+00:00"},
            scoring_version="s1", fpts_thresholds=[-1, 0, 0.01, 22],
            minutes_thresholds=[25, 30])
        self.assertEqual(zero["basis"], "official_status_zero")
        self.assertEqual(zero["coverage"], "partial")
        self.assertEqual(zero["coverageReason"], "OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE")
        self.assertEqual(zero["draws"], 0)
        fpts = {entry["threshold"]: entry["probability"]
                for entry in zero["fpts"]["thresholds"]}
        self.assertEqual(fpts, {-1.0: 1.0, 0.0: 1.0, 0.01: 0.0, 22.0: 0.0})
        for entry in zero["minutes"]["thresholds"]:
            self.assertIsNone(entry["probability"])
            self.assertFalse(entry["available"])
            self.assertEqual(entry["reason"],
                             "OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE")
        self.assertFalse(zero["minutes"]["available"])
        self.assertEqual(zero["fpts"]["deterministicValue"], 0.0)

        unavailable = thresholds.forecast_view_statistics(
            {"forecastBasis": "unavailable"}, scoring_version="s1")
        self.assertEqual(unavailable["coverage"], "unavailable")
        self.assertEqual(unavailable["coverageReason"], "FORECAST_UNAVAILABLE")
        self.assertTrue(all(entry["probability"] is None
                            for entry in unavailable["fpts"]["thresholds"]))
        unknown = thresholds.forecast_view_statistics(
            {"forecastBasis": "future_basis"}, scoring_version="s1")
        self.assertEqual(unknown["coverageReason"], "UNKNOWN_FORECAST_BASIS")

        old = thresholds.forecast_view_statistics(
            {"forecastBasis": "assumes_playing"}, scoring_version="s1")
        self.assertEqual(old["coverage"], "unavailable")
        self.assertEqual(old["coverageReason"], "FORECAST_THRESHOLD_EVIDENCE_UNAVAILABLE")
        self.assertTrue(all(entry["probability"] is None
                            for entry in old["fpts"]["thresholds"]))
        self.assertTrue(all(entry["probability"] is None
                            for entry in old["minutes"]["thresholds"]))

        legacy_draws = thresholds.forecast_view_statistics(
            {"forecastBasis": "assumes_playing", "_draws": [20, 22, 22, 25]},
            scoring_version="s1", fpts_thresholds=[22], minutes_thresholds=[25, 30])
        self.assertEqual(legacy_draws["coverage"], "partial")
        self.assertEqual(legacy_draws["coverageReason"], "MINUTES_DRAWS_NOT_SAVED")
        self.assertAlmostEqual(legacy_draws["fpts"]["thresholds"][0]["probability"], 0.75)
        for entry in legacy_draws["minutes"]["thresholds"]:
            self.assertIsNone(entry["probability"])
            self.assertEqual(entry["reason"], "MINUTES_DRAWS_NOT_SAVED")
        legacy_both = thresholds.forecast_view_statistics(
            {"forecastBasis": "assumes_playing", "_draws": [20, 22, 22, 25],
             "_minutesDraws": [10, 25, 30, 25]},
            scoring_version="s1", fpts_thresholds=[22], minutes_thresholds=[25])
        self.assertEqual(legacy_both["coverage"], "available")
        self.assertAlmostEqual(legacy_both["fpts"]["thresholds"][0]["probability"], 0.75)
        self.assertAlmostEqual(legacy_both["minutes"]["thresholds"][0]["probability"], 0.75)

    def test_compact_evidence_preserves_fixed_thresholds_and_flags_expired_custom(self):
        draws = [20, 22, 22, 25]
        minutes = [10, 25, 30, 25]
        stats = thresholds.forecast_statistics(
            draws, minutes, scoring_version="s1", model_version="m1",
            issued_at="2026-12-10T12:00:00+00:00")
        compact = thresholds.compact_evidence(stats)
        encoded = json.dumps(compact, allow_nan=False, separators=(",", ":"))
        self.assertNotIn('"_draws"', encoded)
        self.assertNotIn('"_minutesDraws"', encoded)
        self.assertIn("distributionEvidence", compact)
        self.assertEqual(compact["distributionEvidence"]["fpts"]["draws"], 4)
        expired_game = {
            "forecastBasis": "assumes_playing",
            "issuedAt": "2026-12-10T12:00:00+00:00",
            "thresholdStats": json.loads(encoded),
        }
        served = thresholds.forecast_view_statistics(expired_game, scoring_version="s1")
        self.assertEqual(served["coverage"], "available")
        self.assertTrue(served["fixedThresholdEvidenceOnly"])
        self.assertEqual(served["source"], "stored_fixed_thresholds")
        self.assertEqual(served["draws"], 4)
        self.assertEqual(served["distributionEvidence"]["fpts"]["sampleSize"], 4)
        self.assertEqual(served["fpts"]["coverage"], "available")
        self.assertEqual(served["minutes"]["coverage"], "available")
        fpts = {entry["threshold"]: entry for entry in served["fpts"]["thresholds"]}
        self.assertAlmostEqual(fpts[22.0]["probability"], 0.75)
        self.assertEqual(fpts[22.0]["source"], "stored_fixed_thresholds")
        minutes_entries = {entry["threshold"]: entry
                           for entry in served["minutes"]["thresholds"]}
        self.assertAlmostEqual(minutes_entries[25.0]["probability"], 0.75)

        custom = thresholds.forecast_view_statistics(
            expired_game, scoring_version="s1", fpts_thresholds=[22, 99],
            minutes_thresholds=[25, 30])
        self.assertEqual(custom["coverage"], "partial")
        self.assertEqual(custom["coverageReason"], "DRAWS_EXPIRED_FIXED_THRESHOLD_EVIDENCE_ONLY")
        fpts_custom = {entry["threshold"]: entry
                       for entry in custom["fpts"]["thresholds"]}
        self.assertAlmostEqual(fpts_custom[22.0]["probability"], 0.75)
        self.assertIsNone(fpts_custom[99.0]["probability"])
        self.assertFalse(fpts_custom[99.0]["available"])
        self.assertEqual(fpts_custom[99.0]["coverage"], "expired")
        self.assertEqual(fpts_custom[99.0]["reason"],
                         "THRESHOLD_NOT_IN_STORED_FIXED_EVIDENCE_DRAWS_EXPIRED")
        self.assertEqual(custom["fpts"]["coverage"], "partial")
        self.assertEqual(custom["minutes"]["coverage"], "available")

        all_custom = thresholds.forecast_view_statistics(
            expired_game, scoring_version="s1", fpts_thresholds=[99],
            minutes_thresholds=[99])
        self.assertEqual(all_custom["coverage"], "expired")
        self.assertEqual(all_custom["coverageReason"],
                         "THRESHOLD_NOT_IN_STORED_FIXED_EVIDENCE_DRAWS_EXPIRED")
        self.assertEqual(all_custom["fpts"]["coverage"], "expired")
        self.assertEqual(all_custom["minutes"]["coverage"], "expired")
        self.assertTrue(all(entry["probability"] is None
                            for entry in all_custom["fpts"]["thresholds"]))

        # Stored evidence may be served with draws still present only when the
        # full aligned draws are absent; exact draws always take precedence.
        with_draws = dict(expired_game, _draws=[20, 30], _minutesDraws=[20, 31])
        exact = thresholds.forecast_view_statistics(
            with_draws, scoring_version="s1", fpts_thresholds=[22],
            minutes_thresholds=[25])
        self.assertEqual(exact["source"], "saved_simulated_draws")
        self.assertAlmostEqual(exact["fpts"]["thresholds"][0]["probability"], 0.5)
        self.assertAlmostEqual(exact["minutes"]["thresholds"][0]["probability"], 0.5)

    def test_calibration_resampling_and_forecast_issue_metadata(self):
        rows = [appearance_row(f"h{i}", f"2026-12-{i + 1:02d}",
                               minutes=24 + (i % 5) * 3,
                               pts=12 + (i % 6) * 3)
                for i in range(1, 13)]
        game = {"id": "target", "week": 9, "date": "2026-12-20",
                "home": "DEN", "away": "LAL",
                "tipoff": "2026-12-21T02:00:00+00:00"}
        player = {"id": "test", "team": "DEN"}
        issued = "2026-12-19T12:00:00+00:00"
        result = forecast(player, game, rows, {"pts": 1, "reb": 1}, None,
                          n=24, issued_at=issued)
        self.assertEqual(result["thresholdStats"]["issuedAt"], issued)
        self.assertEqual(result["thresholdStats"]["scoringVersion"],
                         scoring_version({"pts": 1, "reb": 1}))
        self.assertEqual(result["thresholdStats"]["modelVersion"], "quarter-role-closing-6")
        self.assertEqual(result["thresholdStats"]["fpts"]["quantiles"],
                         {key: result["projectedFpts"][key]
                          for key in ("p10", "p25", "p50", "p75", "p90")})
        self.assertEqual(result["thresholdStats"]["minutes"]["quantiles"],
                         {key: result["minutesIfPlays"][key]
                          for key in ("p10", "p25", "p50", "p75", "p90")})
        for entry in result["thresholdStats"]["fpts"]["thresholds"]:
            expected = np.mean(np.asarray(result["_draws"]) >= entry["threshold"])
            self.assertAlmostEqual(entry["probability"], round(float(expected), 6))
        for entry in result["thresholdStats"]["minutes"]["thresholds"]:
            expected = np.mean(np.asarray(result["_minutesDraws"]) >= entry["threshold"])
            self.assertAlmostEqual(entry["probability"], round(float(expected), 6))

        # Calibration resampling is applied to whole draws and minutes together
        # before threshold statistics are computed.
        with mock.patch("fantasy_projections.calibration.weighted_draws",
                        return_value=[0] * 24):
            resampled = forecast(player, game, rows, {"pts": 1, "reb": 1}, None,
                                 n=24, issued_at=issued,
                                 calibration={"cdf": object()})
        self.assertEqual(len(resampled["_draws"]), 24)
        self.assertEqual(len(set(resampled["_draws"])), 1)
        self.assertEqual(len(set(resampled["_minutesDraws"])), 1)
        self.assertEqual(resampled["thresholdStats"]["draws"], 24)
        self.assertTrue(all(entry["draws"] == 24 and entry["sampleSize"] == 24
                            for entry in resampled["thresholdStats"]["fpts"]["thresholds"]))
        self.assertTrue(all(entry["draws"] == 24 and entry["sampleSize"] == 24
                            for entry in resampled["thresholdStats"]["minutes"]["thresholds"]))
        for entry in resampled["thresholdStats"]["fpts"]["thresholds"]:
            expected = np.mean(np.asarray(resampled["_draws"]) >= entry["threshold"])
            self.assertAlmostEqual(entry["probability"], round(float(expected), 6))
        for entry in resampled["thresholdStats"]["minutes"]["thresholds"]:
            expected = np.mean(np.asarray(resampled["_minutesDraws"]) >= entry["threshold"])
            self.assertAlmostEqual(entry["probability"], round(float(expected), 6))

    def test_forecast_official_zero_unavailable_and_one_draw(self):
        game = {"id": "g1", "week": 9, "date": "2026-12-20",
                "home": "DEN", "away": "LAL",
                "tipoff": "2026-12-21T02:00:00+00:00"}
        player = {"id": "p1", "team": "DEN"}
        zero = forecast(player, game, [], {"pts": 1}, {"status": "Doubtful"},
                        issued_at="2026-12-19T12:00:00+00:00")
        self.assertEqual(zero["forecastBasis"], "official_status_zero")
        self.assertEqual(zero["thresholdStats"]["basis"], "official_status_zero")
        self.assertEqual(zero["thresholdStats"]["coverage"], "partial")
        self.assertTrue(all(entry["probability"] == 0.0
                            for entry in zero["thresholdStats"]["fpts"]["thresholds"]))
        self.assertTrue(all(entry["probability"] is None
                            for entry in zero["thresholdStats"]["minutes"]["thresholds"]))
        missing = forecast(player, game, [], {"pts": 1}, None)
        self.assertEqual(missing["forecastBasis"], "unavailable")
        self.assertEqual(missing["thresholdStats"]["coverage"], "unavailable")
        self.assertEqual(missing["thresholdStats"]["coverageReason"],
                         "FORECAST_UNAVAILABLE")
        rows = [appearance_row("h1", "2026-12-01", minutes=30, pts=21)]
        one = forecast(player, game, rows, {"pts": 1}, None, n=1,
                       issued_at="2026-12-19T12:00:00+00:00")
        self.assertEqual(one["thresholdStats"]["draws"], 1)
        self.assertEqual(len(one["_draws"]), 1)
        self.assertEqual(len(one["_minutesDraws"]), 1)
        self.assertTrue(all(entry["probability"] in {0.0, 1.0}
                            for entry in one["thresholdStats"]["fpts"]["thresholds"]))
        self.assertTrue(all(entry["probability"] in {0.0, 1.0}
                            for entry in one["thresholdStats"]["minutes"]["thresholds"]))
        odds = __import__("fantasy_projections.model", fromlist=["comparisons"]).comparisons(
            [one], 21, 9)[0]
        self.assertEqual(odds["games"][0]["pBeatsScoreIfPlays"],
                         1.0 if one["_draws"][0] > 21 else 0.0)


class ThresholdHistoryUnitTest(unittest.TestCase):
    def test_appearance_and_team_game_denominators_dnp_short_zero_and_restrictions(self):
        rows = [
            appearance_row("g1", "2026-11-01", minutes=32, pts=25),
            dnp_row("g2", "2026-11-02"),
            appearance_row("g3", "2026-11-03", minutes=10, pts=0, starter=False),
            appearance_row("g5", "2026-11-05", minutes=30, pts=20),
            appearance_row("g6", "2026-11-06", minutes=12, pts=30, starter=False),
            appearance_row("future", "2026-11-08", minutes=35, pts=40),
        ]
        team_games = [team_game_row("g1", "2026-11-01"),
                      team_game_row("g2", "2026-11-02"),
                      team_game_row("g3", "2026-11-03"),
                      team_game_row("g4", "2026-11-04"),
                      team_game_row("g5", "2026-11-05"),
                      team_game_row("g6", "2026-11-06"),
                      team_game_row("future", "2026-11-08")]
        restrictions = player_outputs.normalize_restrictions([{
            "type": "minutes_cap", "effectiveDate": "2026-11-03",
            "knownFrom": "2026-11-02T12:00:00+00:00", "team": "DEN",
        }], as_of="2026-11-07T12:00:00+00:00")
        result = thresholds.history_statistics(
            rows, {"pts": 1}, 10, "teamGames", cutoff_date=date(2026, 11, 7),
            score_fn=score, scoring_version="s1",
            team_game_rows=team_games, team="DEN",
            as_of="2026-11-07T12:00:00+00:00",
            normalized_restrictions=restrictions,
            restriction_for_day=player_outputs.restriction_for_day)
        self.assertEqual(result["version"], thresholds.HISTORY_VERSION)
        self.assertEqual(result["operator"], ">=")
        self.assertEqual(result["cutoffDate"], "2026-11-07")
        self.assertEqual(result["asOf"], "2026-11-07T12:00:00+00:00")
        self.assertEqual(result["fptsThresholds"], [20.0, 22.0, 25.0, 30.0])
        self.assertEqual(result["minutesThresholds"], [25.0, 30.0])
        self.assertEqual(result["selectedWindow"], "teamGames")
        appearance = result["appearanceWindow"]
        self.assertEqual(appearance["sampleSize"], 4)
        self.assertEqual(appearance["totalMinutes"], 84.0)
        self.assertEqual(appearance["shortAppearances"], 2)
        self.assertTrue(appearance["sampleIncludesShortAppearances"])
        self.assertEqual(appearance["restrictedAppearances"], 3)
        self.assertEqual(appearance["restrictedGameIds"], ["g3", "g5", "g6"])
        self.assertEqual(appearance["restrictionTypes"], ["minutes_cap"])
        self.assertEqual(appearance["starts"], 2)
        self.assertEqual(appearance["starterLabelsKnown"], 4)
        fpts = {entry["threshold"]: entry for entry in appearance["fpts"]["thresholds"]}
        self.assertEqual(fpts[20.0]["hits"], 3)
        self.assertEqual(fpts[20.0]["sampleSize"], 4)
        self.assertAlmostEqual(fpts[20.0]["rate"], 0.75)
        self.assertAlmostEqual(fpts[22.0]["rate"], 0.5)
        self.assertAlmostEqual(fpts[25.0]["rate"], 0.5)
        self.assertAlmostEqual(fpts[30.0]["rate"], 0.25)
        self.assertEqual(fpts[20.0]["denominator"],
                         "authoritative_scored_appearances")
        self.assertEqual(fpts[20.0]["attendanceSampleSize"], 4)
        self.assertEqual(appearance["authoritativeSampleSize"], 4)
        self.assertEqual(appearance["provisionalSampleSize"], 0)
        self.assertEqual(appearance["minutesSampleSize"], 4)
        minutes = {entry["threshold"]: entry
                   for entry in appearance["minutes"]["thresholds"]}
        self.assertEqual(minutes[25.0]["hits"], 2)
        self.assertAlmostEqual(minutes[25.0]["rate"], 0.5)
        self.assertAlmostEqual(minutes[30.0]["rate"], 0.5)
        self.assertIsNotNone(appearance["fpts"]["p10"])
        self.assertIsNotNone(appearance["fpts"]["p90"])
        self.assertEqual(appearance["fpts"]["quantiles"]["p50"], 22.5)

        team = result["teamGameWindow"]
        self.assertTrue(team["available"])
        self.assertEqual(team["denominator"], "verified_team_games_with_known_outcome")
        self.assertEqual(team["windowGames"], 6)
        self.assertEqual(team["verifiedTeamGames"], 6)
        self.assertEqual(team["membershipVerifiedGames"], 6)
        self.assertEqual(team["sampleSize"], 5)
        self.assertEqual(team["appearanceSampleSize"], 4)
        self.assertEqual(team["played"], 4)
        self.assertEqual(team["verifiedDnp"], 1)
        self.assertEqual(team["missingFinal"], 1)
        self.assertEqual(team["missingOutcome"], 0)
        self.assertEqual(team["unknownTeamMembership"], 0)
        self.assertEqual(team["coverage"], "partial")
        self.assertEqual(team["coverageReason"], "MISSING_FINAL")
        self.assertEqual(team["restrictedAppearances"], 3)
        self.assertEqual(team["restrictedGameIds"], ["g3", "g5", "g6"])
        self.assertEqual(team["restrictionTypes"], ["minutes_cap"])
        team_fpts = {entry["threshold"]: entry for entry in team["fpts"]["thresholds"]}
        self.assertEqual(team_fpts[20.0]["hits"], 3)
        self.assertEqual(team_fpts[20.0]["sampleSize"], 4)
        self.assertAlmostEqual(team_fpts[20.0]["teamGameRate"], 0.75)
        self.assertAlmostEqual(team_fpts[20.0]["appearanceRate"], 0.75)
        self.assertAlmostEqual(team_fpts[20.0]["rate"], 0.75)
        self.assertEqual(team_fpts[20.0]["appearanceSampleSize"], 4)
        self.assertEqual(team_fpts[20.0]["teamGameSampleSize"], 5)
        self.assertEqual(team_fpts[20.0]["verifiedDnpSampleSize"], 1)
        self.assertEqual(team_fpts[20.0]["denominator"],
                         "authoritative_scored_appearances")
        self.assertAlmostEqual(team_fpts[22.0]["teamGameRate"], 0.5)
        self.assertAlmostEqual(team_fpts[30.0]["teamGameRate"], 0.25)
        team_minutes = {entry["threshold"]: entry
                        for entry in team["minutes"]["thresholds"]}
        self.assertAlmostEqual(team_minutes[25.0]["teamGameRate"], 0.5)
        self.assertAlmostEqual(team_minutes[25.0]["appearanceRate"], 0.5)
        self.assertAlmostEqual(team_minutes[30.0]["teamGameRate"], 0.5)
        self.assertAlmostEqual(team_minutes[30.0]["appearanceRate"], 0.5)
        self.assertEqual(team["fpts"]["sampleSize"], 4)
        self.assertEqual(team["fpts"]["denominator"],
                         "authoritative_scored_appearances")
        self.assertEqual(team["fpts"]["quantilesBasis"],
                         "authoritative_scored_appearances")
        self.assertIsNotNone(team["fpts"]["p10"])
        self.assertIsNotNone(team["fpts"]["p90"])
        self.assertEqual(result["outcomes"], {
            "played": 4, "verifiedDnp": 1, "missingFinal": 1,
            "missingOutcome": 0, "unknownTeamMembership": 0,
            "appearanceDenominator": 4, "teamGameDenominator": 5,
            "source": "verified_team_game_window",
        })
        self.assertTrue(result["restrictions"]["present"])
        self.assertEqual(result["restrictions"]["restrictedAppearances"], 3)
        self.assertEqual(result["restrictions"]["restrictedAppearancesInTeamGameWindow"], 3)
        self.assertEqual(result["restrictions"]["types"], ["minutes_cap"])
        self.assertTrue(result["restrictions"]["includedInSample"])
        self.assertEqual(result["coverage"], "partial")
        self.assertIn("TEAM_GAMES:MISSING_FINAL", result["coverageReasons"])

    def test_known_dnp_only_missing_outcome_unknown_membership_and_empty(self):
        dnp_only = thresholds.history_statistics(
            [dnp_row("g1", "2026-11-01")], {"pts": 1}, 1, "appearances",
            cutoff_date=date(2026, 11, 2), score_fn=score, scoring_version="s1",
            team_game_rows=[team_game_row("g1", "2026-11-01")], team="DEN")
        self.assertEqual(dnp_only["appearanceWindow"]["coverage"], "empty")
        self.assertEqual(dnp_only["appearanceWindow"]["coverageReason"],
                         "NO_PLAYED_APPEARANCES_WITHIN_WINDOW")
        team = dnp_only["teamGameWindow"]
        self.assertTrue(team["available"])
        self.assertEqual(team["verifiedDnp"], 1)
        self.assertEqual(team["sampleSize"], 1)
        self.assertEqual(team["appearanceSampleSize"], 0)
        entry = team["fpts"]["thresholds"][0]
        self.assertEqual(entry["hits"], 0)
        # Verified DNP is excluded from the FPTS rate denominator (never a
        # zero score) and reported separately from the team-game outcome count.
        self.assertEqual(entry["sampleSize"], 0)
        self.assertIsNone(entry["rate"])
        self.assertFalse(entry["available"])
        self.assertFalse(entry["appearanceAvailable"])
        self.assertIsNone(entry["appearanceRate"])
        self.assertEqual(entry["teamGameSampleSize"], 1)
        self.assertEqual(entry["verifiedDnpSampleSize"], 1)
        self.assertEqual(entry["excludedVerifiedDnp"], 1)
        self.assertEqual(entry["attendanceSampleSize"], 0)
        self.assertEqual(dnp_only["outcomes"]["verifiedDnp"], 1)
        self.assertEqual(dnp_only["outcomes"]["teamGameDenominator"], 1)
        self.assertEqual(dnp_only["coverage"], "partial")

        missing_outcome = thresholds.history_statistics(
            [dict(dnp_row("g1", "2026-11-01"), status="played"),
             appearance_row("g2", "2026-11-02", minutes=20, pts=25)],
            {"pts": 1}, 10, "teamGames", cutoff_date=date(2026, 11, 3),
            score_fn=score, scoring_version="s1",
            team_game_rows=[team_game_row("g1", "2026-11-01"),
                            team_game_row("g2", "2026-11-02")], team="DEN")
        team = missing_outcome["teamGameWindow"]
        self.assertEqual(team["missingOutcome"], 1)
        self.assertEqual(team["sampleSize"], 1)
        self.assertEqual(team["appearanceSampleSize"], 1)
        self.assertEqual(team["coverage"], "partial")
        self.assertIn("MISSING_OUTCOME", team["coverageReason"])
        self.assertEqual(missing_outcome["outcomes"]["missingOutcome"], 1)

        # Saved team disagrees with verified team metadata.
        mismatch = thresholds.history_statistics(
            [appearance_row("g1", "2026-11-01", team="DEN", minutes=30, pts=25),
             appearance_row("g2", "2026-11-02", team="DEN", minutes=30, pts=25)],
            {"pts": 1}, 10, "teamGames", cutoff_date=date(2026, 11, 3),
            score_fn=score, scoring_version="s1",
            team_game_rows=[team_game_row("g1", "2026-11-01", team="DEN"),
                            team_game_row("g2", "2026-11-02", team="LAL")],
            team="DEN")
        team = mismatch["teamGameWindow"]
        self.assertEqual(team["windowGames"], 2)
        self.assertEqual(team["verifiedTeamGames"], 1)
        self.assertEqual(team["unknownTeamMembership"], 1)
        self.assertEqual(team["played"], 1)
        self.assertEqual(team["sampleSize"], 1)
        self.assertEqual(team["coverage"], "partial")
        self.assertIn("UNKNOWN_TEAM_MEMBERSHIP", team["coverageReason"])
        self.assertEqual(mismatch["outcomes"]["unknownTeamMembership"], 1)

        # A trade gap makes the missing team on the middle appearance ambiguous.
        trade_rows = [
            appearance_row("g1", "2026-11-01", team="DEN", minutes=30, pts=25),
            dict(appearance_row("g2", "2026-11-02", minutes=30, pts=25), team=None),
            appearance_row("g3", "2026-11-03", team="LAL", minutes=30, pts=25),
        ]
        trade_games = [
            team_game_row("g1", "2026-11-01", team="DEN"),
            team_game_row("g2", "2026-11-02", team="DEN"),
            team_game_row("g2", "2026-11-02", team="LAL"),
            team_game_row("g3", "2026-11-03", team="LAL"),
        ]
        trade = thresholds.history_statistics(
            trade_rows, {"pts": 1}, 10, "teamGames",
            cutoff_date=date(2026, 11, 4), score_fn=score,
            scoring_version="s1", team_game_rows=trade_games)
        team = trade["teamGameWindow"]
        self.assertEqual(team["unknownTeamMembership"], 1)
        self.assertEqual(team["played"], 2)
        self.assertEqual(team["sampleSize"], 2)
        self.assertEqual(team["verifiedTeamGames"], 2)
        self.assertEqual(team["windowGames"], 3)

        empty = thresholds.history_statistics(
            [], {"pts": 1}, 10, "appearances", cutoff_date=date(2026, 11, 4),
            score_fn=score, scoring_version="s1", team_game_rows=[])
        self.assertEqual(empty["appearanceWindow"]["coverage"], "empty")
        self.assertEqual(empty["teamGameWindow"]["coverage"], "unavailable")
        self.assertEqual(empty["teamGameWindow"]["coverageReason"],
                         "UNKNOWN_TEAM_MEMBERSHIP")
        self.assertEqual(empty["coverage"], "empty")
        self.assertEqual(empty["outcomes"]["source"], "player_rows_only")

        no_team_rows = thresholds.history_statistics(
            [appearance_row("g1", "2026-11-01")], {"pts": 1}, 10, "appearances",
            cutoff_date=date(2026, 11, 2), score_fn=score, scoring_version="s1",
            team_game_rows=None, team="DEN")
        self.assertEqual(no_team_rows["teamGameWindow"]["coverageReason"],
                         "TEAM_GAMES_UNAVAILABLE")
        self.assertEqual(no_team_rows["coverage"], "partial")
        empty_team_table = thresholds.history_statistics(
            [appearance_row("g1", "2026-11-01")], {"pts": 1}, 10, "appearances",
            cutoff_date=date(2026, 11, 2), score_fn=score, scoring_version="s1",
            team_game_rows=[], team="DEN")
        self.assertEqual(empty_team_table["teamGameWindow"]["coverage"], "empty")
        self.assertEqual(empty_team_table["teamGameWindow"]["coverageReason"],
                         "NO_VERIFIED_TEAM_GAMES_AT_CUTOFF")
        self.assertEqual(empty_team_table["outcomes"]["source"], "player_rows_only")

    def test_one_usable_game_exact_ties_fractional_and_league_bonuses(self):
        one = thresholds.history_statistics(
            [appearance_row("g1", "2026-11-01", minutes=25, pts=22)],
            {"pts": 1}, 10, "appearances",
            cutoff_date=date(2026, 11, 2), score_fn=score,
            scoring_version="s1",
            fpts_thresholds=[22, 21.5, 22.5],
            minutes_thresholds=[25, 24.5, 25.5],
            team_game_rows=[team_game_row("g1", "2026-11-01")], team="DEN")
        appearance = one["appearanceWindow"]
        self.assertEqual(appearance["sampleSize"], 1)
        fpts = {entry["threshold"]: entry["rate"]
                for entry in appearance["fpts"]["thresholds"]}
        self.assertEqual(fpts, {22.0: 1.0, 21.5: 1.0, 22.5: 0.0})
        minutes = {entry["threshold"]: entry["rate"]
                   for entry in appearance["minutes"]["thresholds"]}
        self.assertEqual(minutes, {25.0: 1.0, 24.5: 1.0, 25.5: 0.0})
        team = one["teamGameWindow"]
        self.assertEqual(team["sampleSize"], 1)
        self.assertEqual(team["coverage"], "available")
        self.assertEqual(one["coverage"], "available")
        team_fpts = {entry["threshold"]: entry["rate"]
                     for entry in team["fpts"]["thresholds"]}
        self.assertEqual(team_fpts, {22.0: 1.0, 21.5: 1.0, 22.5: 0.0})
        team_minutes = {entry["threshold"]: entry["rate"]
                        for entry in team["minutes"]["thresholds"]}
        self.assertEqual(team_minutes, {25.0: 1.0, 24.5: 1.0, 25.5: 0.0})

        bonus_row = appearance_row("bonus", "2026-11-04", minutes=32, pts=40)
        bonus_row.update(reb=10, oreb=2, dreb=8, ast=10)
        bonus_weights = {"pts": 1, "reb": 1, "ast": 1, "dd": 2, "td": 3,
                         "bonus_pt_40p": 2}
        realized = score(bonus_row, bonus_weights)
        self.assertEqual(realized, 67.0)
        bonus = thresholds.history_statistics(
            [bonus_row], bonus_weights, 10, "appearances",
            cutoff_date=date(2026, 11, 5), score_fn=score,
            scoring_version=scoring_version(bonus_weights),
            fpts_thresholds=[67, 66.5, 67.5],
            minutes_thresholds=[30],
            team_game_rows=[team_game_row("bonus", "2026-11-04")], team="DEN")
        rates = {entry["threshold"]: entry["rate"]
                 for entry in bonus["appearanceWindow"]["fpts"]["thresholds"]}
        self.assertEqual(rates, {67.0: 1.0, 66.5: 1.0, 67.5: 0.0})
        self.assertEqual(bonus["appearanceWindow"]["fpts"]["p50"], 67.0)

    def test_history_cutoff_excludes_later_rows_and_team_games(self):
        rows = [appearance_row("g1", "2026-11-01", minutes=30, pts=25),
                appearance_row("g2", "2026-11-06", minutes=30, pts=10)]
        team_games = [team_game_row("g1", "2026-11-01"),
                      team_game_row("g2", "2026-11-06")]
        early = thresholds.history_statistics(
            rows, {"pts": 1}, 10, "appearances",
            cutoff_date=date(2026, 11, 4), score_fn=score,
            scoring_version="s1", team_game_rows=team_games, team="DEN",
            as_of="2026-11-04T12:00:00+00:00")
        self.assertEqual(early["appearanceWindow"]["sampleSize"], 1)
        self.assertAlmostEqual(
            early["appearanceWindow"]["fpts"]["thresholds"][0]["rate"], 1.0)
        self.assertEqual(early["teamGameWindow"]["windowGames"], 1)
        self.assertEqual(early["teamGameWindow"]["sampleSize"], 1)
        self.assertEqual(early["cutoffDate"], "2026-11-04")
        later = thresholds.history_statistics(
            rows, {"pts": 1}, 10, "appearances",
            cutoff_date=date(2026, 11, 7), score_fn=score,
            scoring_version="s1", team_game_rows=team_games, team="DEN")
        self.assertEqual(later["appearanceWindow"]["sampleSize"], 2)
        self.assertEqual(later["teamGameWindow"]["sampleSize"], 2)

    def test_history_wrapper_today_clamp_and_defaults_preserve_existing_fields(self):
        rows = [appearance_row("g1", "2026-11-01", minutes=30, pts=25),
                appearance_row("g2", "2026-11-02", minutes=10, pts=0,
                               starter=False)]
        result = history(rows, {"pts": 1}, 10, "appearances",
                         date(2026, 11, 4), {},
                         cutoff_date=date(2026, 11, 20))
        self.assertEqual(result["thresholdStats"]["cutoffDate"], "2026-11-03")
        self.assertEqual(result["thresholdStats"]["appearanceWindow"]["sampleSize"], 2)
        self.assertIn("summary", result)
        self.assertIn("weeklyHighs", result)
        self.assertIn("roleComparison", result)
        self.assertIn("games", result)
        self.assertEqual(result["games"][0]["fpts"], 0.0)
        self.assertEqual(result["games"][1]["fpts"], 25.0)

    def test_reliability_entries_and_family_summary_sparse_available_missing(self):
        entries = thresholds.reliability_entries(
            [{"actualFpts": 22.0, "p": {22.0: 0.75}},
             {"actualFpts": 21.99, "p": {22.0: 0.75}},
             {"actualFpts": 30.0, "p": {22.0: None}},
             {"actualFpts": float("nan"), "p": {22.0: 0.75}}],
            [22.0], actual_key="actualFpts", probability_key="p")[0]
        self.assertEqual(entries["n"], 2)
        self.assertEqual(entries["hits"], 1)
        self.assertEqual(entries["observedRate"], 0.5)
        self.assertEqual(entries["meanPredicted"], 0.75)
        self.assertEqual(entries["brier"], 0.3125)
        self.assertLessEqual(entries["ece"], 0.25)
        self.assertEqual(entries["status"], "sparse")
        self.assertFalse(entries["adequateSample"])

        no_evidence = thresholds.attainment_family_summary(
            [{"actualFpts": 22, "p": {}}], [20, 22], family="fpts",
            actual_key="actualFpts", probability_key="p")
        self.assertEqual(no_evidence["coverage"], "unavailable")
        self.assertEqual(no_evidence["coverageReason"],
                         "ATTAINMENT_EVIDENCE_UNAVAILABLE")
        self.assertTrue(all(entry["status"] == "evidence_unavailable"
                            for entry in no_evidence["thresholds"]))

        partial = thresholds.attainment_family_summary(
            [{"actualFpts": 22, "p": {22.0: 0.75}},
             {"actualFpts": 20, "p": {22.0: None}}],
            [22], family="fpts", actual_key="actualFpts", probability_key="p")
        self.assertEqual(partial["coverage"], "partial")
        self.assertEqual(partial["recordsWithEvidence"], 1)
        self.assertEqual(partial["thresholds"][0]["n"], 1)

        records = [{"actualFpts": 25.0, "p": {22.0: 0.75}}
                   for _ in range(thresholds.MIN_RELIABILITY_SAMPLE)]
        adequate = thresholds.attainment_family_summary(
            records, [22], family="fpts", actual_key="actualFpts",
            probability_key="p")
        self.assertEqual(adequate["coverage"], "available")
        self.assertEqual(adequate["thresholds"][0]["status"], "available")
        self.assertTrue(adequate["thresholds"][0]["adequateSample"])
        self.assertEqual(adequate["thresholds"][0]["n"],
                         thresholds.MIN_RELIABILITY_SAMPLE)
        self.assertEqual(adequate["thresholds"][0]["hits"],
                         thresholds.MIN_RELIABILITY_SAMPLE)

    def test_backtest_attainment_summary_inclusive_and_sparse(self):
        records = [{
            "actualFpts": 22.0, "actualMinutes": 30.0,
            "fptsAttainmentProbabilities": {20.0: 1.0, 22.0: 0.75,
                                            25.0: 0.25, 30.0: 0.0},
            "minutesAttainmentProbabilities": {25.0: 1.0, 30.0: 0.5},
        }]
        summary = _attainment_summary(records)
        self.assertEqual(summary["operator"], ">=")
        fpts = {entry["threshold"]: entry for entry in summary["fpts"]["thresholds"]}
        self.assertEqual(fpts[22.0]["hits"], 1)
        self.assertEqual(fpts[22.0]["observedRate"], 1.0)
        self.assertEqual(fpts[25.0]["hits"], 0)
        self.assertEqual(fpts[22.0]["status"], "sparse")
        minutes = {entry["threshold"]: entry
                   for entry in summary["minutes"]["thresholds"]}
        self.assertEqual(minutes[25.0]["hits"], 1)
        self.assertEqual(minutes[30.0]["hits"], 1)
        self.assertEqual(summary["coverage"], "available")
        empty = _attainment_summary([])
        self.assertEqual(empty["coverage"], "unavailable")
        self.assertTrue(all(entry["n"] == 0
                            for entry in empty["fpts"]["thresholds"]))


class ThresholdServiceApiCliTest(unittest.TestCase):
    def _fixture(self, tmp):
        path = Path(tmp) / "thresholds.db"
        db = connect(path)
        weights = {"pts": 1}
        stamp = "2026-12-10T12:00:00+00:00"
        scoring = scoring_version(weights)
        pid = "1627750"
        mins_draws = [10, 25, 30, 25]
        draws = [20, 22, 22, 25]
        stats = thresholds.forecast_statistics(
            draws, mins_draws, scoring_version=scoring,
            model_version="quarter-role-closing-6", issued_at=stamp)
        game = saved_forecast(
            "g1", "2026-12-12", draws=draws, minutes_draws=mins_draws,
            issued_at=stamp, scoring_version_value=scoring,
            model_version="quarter-role-closing-6", threshold_stats=stats,
            projected={"p10": 20, "p25": 21, "p50": 22, "p75": 23.5, "p90": 25},
            tipoff="2026-12-12T12:00:00+00:00")
        snapshot = test_snapshot(
            issued=stamp, weights=weights, scoring=scoring,
            people={pid: {"id": pid, "name": "Test Player", "team": "DEN"}},
            forecasts={pid: [game]},
            roster_rows=[{"playerId": pid, "sleeperId": "s1", "name": "Test Player"}])
        insert_snapshot(db, snapshot)
        return path, db, snapshot, pid, scoring

    def test_roster_player_lookup_cli_http_parity_and_strict_separation(self):
        with TemporaryDirectory() as tmp:
            path, db, snapshot, pid, scoring = self._fixture(tmp)
            try:
                params = {"fpts_thresholds": [22], "minutes_thresholds": [25, 30],
                          "threshold": 22}
                roster = roster_view(snapshot, **params)
                player = service.player_view(snapshot, pid, **params)
                roster_ts = roster["players"][0]["games"][0]["thresholdStats"]
                player_ts = player["games"][0]["thresholdStats"]
                self.assertEqual(roster_ts, player_ts)
                self.assertNotIn("_draws", player["games"][0])
                self.assertNotIn("_minutesDraws", player["games"][0])
                fpts = {entry["threshold"]: entry["probability"]
                        for entry in player_ts["fpts"]["thresholds"]}
                self.assertAlmostEqual(fpts[22.0], 0.75)
                self.assertAlmostEqual(
                    player_ts["minutes"]["thresholds"][0]["probability"], 0.75)
                strict = player["lockInComparisons"][0]["games"][0]["pBeatsScoreIfPlays"]
                self.assertAlmostEqual(strict, 0.25)
                self.assertNotEqual(strict, fpts[22.0])

                cli_main = importlib.import_module("fantasy_projections.__main__")
                commands = {
                    "roster": [
                        "fantasy_projections", "--db", str(path), "projections",
                        "--league", "1", "--roster", "7",
                        "--fpts-thresholds", "22", "--minutes-thresholds", "25,30"],
                    "lookup": [
                        "fantasy_projections", "--db", str(path), "player-lookup",
                        "--league", "1", "--roster", "7", "--player", pid,
                        "--fpts-thresholds", "22", "--minutes-thresholds", "25,30",
                        "--score-to-beat", "22"],
                }
                outputs = {}
                for name, command in commands.items():
                    buffer = io.StringIO()
                    with mock.patch.object(sys, "argv", command), redirect_stdout(buffer):
                        cli_main.cli()
                    outputs[name] = json.loads(buffer.getvalue())
                cli_roster_ts = outputs["roster"]["players"][0]["games"][0]["thresholdStats"]
                cli_lookup_ts = outputs["lookup"]["games"][0]["thresholdStats"]
                self.assertEqual(cli_roster_ts, roster_ts)
                self.assertEqual(cli_lookup_ts, player_ts)
                self.assertAlmostEqual(
                    outputs["lookup"]["lockInComparisons"][0]["games"][0][
                        "pBeatsScoreIfPlays"], 0.25)

                server = ThreadingHTTPServer(("127.0.0.1", 0), cli_main.handler(str(path)))
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
                try:
                    def get(path_value):
                        connection.request("GET", path_value)
                        response = connection.getresponse()
                        payload = json.loads(response.read())
                        return response.status, payload

                    status, http_roster = get(
                        "/api/v1/leagues/1/rosters/7/projections"
                        "?fptsThresholds=22&minutesThresholds=25,30")
                    self.assertEqual(status, 200)
                    status, http_player = get(
                        f"/api/v1/leagues/1/players/{pid}/projections"
                        "?rosterId=7&fptsThresholds=22&minutesThresholds=25,30"
                        "&scoreToBeat=22")
                    self.assertEqual(status, 200)
                    status, http_default = get(
                        f"/api/v1/leagues/1/players/{pid}/projections?rosterId=7")
                    self.assertEqual(status, 200)
                    self.assertEqual(
                        http_roster["players"][0]["games"][0]["thresholdStats"], roster_ts)
                    self.assertEqual(http_player["games"][0]["thresholdStats"], player_ts)
                    self.assertEqual(
                        http_player["games"][0]["forecastBasis"], "assumes_playing")
                    self.assertAlmostEqual(
                        http_player["lockInComparisons"][0]["games"][0][
                            "pBeatsScoreIfPlays"], 0.25)
                    default_thresholds = [
                        entry["threshold"] for entry in
                        http_default["games"][0]["thresholdStats"]["fpts"]["thresholds"]]
                    self.assertEqual(default_thresholds, [20.0, 22.0, 25.0, 30.0])
                    for bad in (
                        f"/api/v1/leagues/1/players/{pid}/projections?rosterId=7&minutesThresholds=-1",
                        f"/api/v1/leagues/1/players/{pid}/projections?rosterId=7&fptsThresholds=NaN",
                        f"/api/v1/leagues/1/players/{pid}/projections?rosterId=7&fptsThresholds=inf",
                        "/api/v1/leagues/1/rosters/7/projections?minutesThresholds=25,,30",
                    ):
                        status, payload = get(bad)
                        self.assertEqual(status, 400)
                        self.assertIn("error", payload)
                finally:
                    connection.close()
                    server.shutdown()
                    server.server_close()

                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path), "projections",
                        "--league", "1", "--roster", "7",
                        "--minutes-thresholds=-1"]):
                    with self.assertRaises(ValueError):
                        cli_main.cli()
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path), "player-lookup",
                        "--league", "1", "--player", pid,
                        "--fpts-thresholds=nan"]):
                    with self.assertRaises(ValueError):
                        cli_main.cli()
                with self.assertRaises(ValueError):
                    player_view(snapshot, pid, minutes_thresholds=[-0.5])
                with self.assertRaises(ValueError):
                    player_view(snapshot, pid, fpts_thresholds=[float("nan")])
                self.assertEqual(player_ts["scoringVersion"], scoring)
                self.assertEqual(player_ts["issuedAt"], "2026-12-10T12:00:00+00:00")
            finally:
                db.close()

    def test_service_views_for_expired_official_zero_and_old_snapshots(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "views.db"
            db = connect(path)
            try:
                stamp = "2026-12-10T12:00:00+00:00"
                scoring = scoring_version({"pts": 1})
                expired_stats = thresholds.forecast_statistics(
                    [20, 22, 22, 25], [10, 25, 30, 25],
                    scoring_version=scoring, model_version="m1",
                    issued_at=stamp)
                compact = thresholds.compact_evidence(expired_stats)
                forecasts = {
                    "p_zero": [saved_forecast(
                        "z1", "2026-12-12", draws=None, basis="official_status_zero",
                        issued_at=stamp, scoring_version_value=scoring,
                        model_version="m1")],
                    "p_old": [saved_forecast(
                        "o1", "2026-12-12", draws=[20, 22, 22, 25],
                        minutes_draws=None, issued_at=stamp,
                        scoring_version_value=scoring, model_version="m1")],
                    "p_legacy": [{
                        "gameId": "l1", "date": "2026-12-12", "week": 9,
                        "forecastBasis": "assumes_playing",
                        "issuedAt": stamp, "forecastId": "f-l1"}],
                    "p_expired": [{
                        "gameId": "e1", "date": "2026-12-12", "week": 9,
                        "tipoff": "2026-12-12T12:00:00+00:00",
                        "forecastBasis": "assumes_playing",
                        "issuedAt": stamp, "forecastId": "f-e1",
                        "thresholdStats": compact}],
                }
                people = {pid: {"id": pid, "name": pid, "team": "DEN"}
                          for pid in forecasts}
                snapshot = test_snapshot(
                    issued=stamp, scoring=scoring, people=people,
                    forecasts=forecasts)
                # Zero player sees requested custom thresholds computed from
                # the deterministic official zero without any draws.
                zero = player_view(
                    snapshot, "p_zero", fpts_thresholds=[-1, 0, 22],
                    minutes_thresholds=[25])["games"][0]["thresholdStats"]
                self.assertEqual(zero["coverage"], "partial")
                fpts = {entry["threshold"]: entry["probability"]
                        for entry in zero["fpts"]["thresholds"]}
                self.assertEqual(fpts, {-1.0: 1.0, 0.0: 1.0, 22.0: 0.0})
                self.assertIsNone(zero["minutes"]["thresholds"][0]["probability"])
                self.assertEqual(zero["minutes"]["thresholds"][0]["reason"],
                                 "OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE")

                old = player_view(
                    snapshot, "p_old", fpts_thresholds=[22],
                    minutes_thresholds=[25])["games"][0]["thresholdStats"]
                self.assertEqual(old["coverage"], "partial")
                self.assertEqual(old["coverageReason"], "MINUTES_DRAWS_NOT_SAVED_OR_EXPIRED")
                self.assertAlmostEqual(old["fpts"]["thresholds"][0]["probability"], 0.75)
                self.assertIsNone(old["minutes"]["thresholds"][0]["probability"])

                legacy = player_view(snapshot, "p_legacy")["games"][0]["thresholdStats"]
                self.assertEqual(legacy["coverage"], "unavailable")
                self.assertEqual(legacy["coverageReason"],
                                 "FORECAST_THRESHOLD_EVIDENCE_UNAVAILABLE")
                self.assertTrue(all(entry["probability"] is None
                                    for entry in legacy["fpts"]["thresholds"]))

                expired = player_view(
                    snapshot, "p_expired", fpts_thresholds=[22, 99],
                    minutes_thresholds=[25])["games"][0]["thresholdStats"]
                self.assertEqual(expired["coverage"], "partial")
                self.assertEqual(expired["coverageReason"],
                                 "DRAWS_EXPIRED_FIXED_THRESHOLD_EVIDENCE_ONLY")
                fpts = {entry["threshold"]: entry
                        for entry in expired["fpts"]["thresholds"]}
                self.assertAlmostEqual(fpts[22.0]["probability"], 0.75)
                self.assertIsNone(fpts[99.0]["probability"])
                self.assertEqual(fpts[99.0]["coverage"], "expired")
                self.assertAlmostEqual(
                    expired["minutes"]["thresholds"][0]["probability"], 0.75)
            finally:
                db.close()

    def test_service_history_point_in_time_team_games_restrictions_and_cli_http(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.db"
            db = connect(path)
            try:
                pid = "1627750"
                weights = {"pts": 1}
                scoring = scoring_version(weights)
                old_stamp = "2026-12-10T12:00:00+00:00"
                new_stamp = "2026-12-13T12:00:00+00:00"
                initial_rows = [
                    appearance_row("g1", "2026-12-01", player=pid, minutes=32, pts=25),
                    dnp_row("g2", "2026-12-02", player=pid),
                    appearance_row("g3", "2026-12-03", player=pid, minutes=10,
                                   pts=0, starter=False),
                    appearance_row("g5", "2026-12-05", player=pid, minutes=30, pts=20),
                    appearance_row("g6", "2026-12-06", player=pid, minutes=12,
                                   pts=30, starter=False),
                ]
                _save_appearances(db, initial_rows, "2026-12-08T12:00:00+00:00")
                _save_appearances(db, [appearance_row(
                    "g7", "2026-12-11", player=pid, minutes=35, pts=28)],
                    "2026-12-11T23:00:00+00:00")
                _save_appearances(db, [appearance_row(
                    "g5", "2026-12-05", player=pid, minutes=30, pts=30)],
                    "2026-12-12T12:00:00+00:00")
                save_team_games(db, [
                    team_game_row("g1", "2026-12-01"),
                    team_game_row("g2", "2026-12-02"),
                    team_game_row("g3", "2026-12-03"),
                    team_game_row("g4", "2026-12-04"),
                    team_game_row("g5", "2026-12-05"),
                    team_game_row("g6", "2026-12-06"),
                    team_game_row("g7", "2026-12-11"),
                ])
                service.add_role_event(
                    db, player=pid, event_type="minutes_cap",
                    effective_date="2026-12-03",
                    known_from="2026-12-02T12:00:00+00:00",
                    note="documented cap")
                people = {pid: {"id": pid, "name": "Test Player", "team": "DEN"}}
                old_snapshot = test_snapshot(
                    issued=old_stamp, scoring=scoring, weights=weights,
                    people=people,
                    forecasts={pid: [saved_forecast(
                        "future", "2026-12-15", draws=[20, 22],
                        minutes_draws=[25, 30], issued_at=old_stamp,
                        scoring_version_value=scoring, model_version="m1")]})
                new_snapshot = test_snapshot(
                    issued=new_stamp, scoring=scoring, weights=weights,
                    people=people,
                    forecasts={pid: [saved_forecast(
                        "future", "2026-12-15", draws=[20, 22],
                        minutes_draws=[25, 30], issued_at=new_stamp,
                        scoring_version_value=scoring, model_version="m1")]})
                insert_snapshot(db, old_snapshot)
                insert_snapshot(db, new_snapshot)

                old = service.player_history(
                    db, old_snapshot, pid, 10, "teamGames",
                    fpts_thresholds="20,22.5,30",
                    minutes_thresholds="25,30")
                self.assertEqual(old["thresholdStats"]["cutoffDate"], "2026-12-10")
                self.assertEqual(old["thresholdStats"]["asOf"], old_stamp)
                self.assertEqual(old["thresholdStats"]["scoringVersion"], scoring)
                self.assertEqual(old["thresholdStats"]["fptsThresholds"],
                                 [20.0, 22.5, 30.0])
                self.assertEqual(old["thresholdStats"]["minutesThresholds"],
                                 [25.0, 30.0])
                appearance = old["thresholdStats"]["appearanceWindow"]
                self.assertEqual(appearance["sampleSize"], 4)
                fpts = {entry["threshold"]: entry
                        for entry in appearance["fpts"]["thresholds"]}
                self.assertEqual(fpts[20.0]["hits"], 3)
                self.assertAlmostEqual(fpts[20.0]["rate"], 0.75)
                self.assertEqual(fpts[22.5]["hits"], 2)
                self.assertAlmostEqual(fpts[22.5]["rate"], 0.5)
                self.assertAlmostEqual(fpts[30.0]["rate"], 0.25)
                minutes = {entry["threshold"]: entry
                           for entry in appearance["minutes"]["thresholds"]}
                self.assertAlmostEqual(minutes[25.0]["rate"], 0.5)
                self.assertAlmostEqual(minutes[30.0]["rate"], 0.5)
                self.assertEqual(appearance["restrictedAppearances"], 3)
                self.assertEqual(appearance["restrictedGameIds"], ["g3", "g5", "g6"])
                self.assertEqual(appearance["restrictionTypes"], ["minutes_cap"])
                team = old["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["windowGames"], 6)
                self.assertEqual(team["sampleSize"], 5)
                self.assertEqual(team["played"], 4)
                self.assertEqual(team["verifiedDnp"], 1)
                self.assertEqual(team["missingFinal"], 1)
                self.assertEqual(team["coverage"], "partial")
                self.assertIn("MISSING_FINAL", team["coverageReason"])
                team_fpts = {entry["threshold"]: entry
                             for entry in team["fpts"]["thresholds"]}
                self.assertEqual(team_fpts[20.0]["sampleSize"], 4)
                self.assertEqual(team_fpts[20.0]["teamGameSampleSize"], 5)
                self.assertEqual(team_fpts[20.0]["verifiedDnpSampleSize"], 1)
                self.assertAlmostEqual(team_fpts[20.0]["teamGameRate"], 0.75)
                self.assertAlmostEqual(team_fpts[20.0]["appearanceRate"], 0.75)
                game_rows = {row["gameId"]: row for row in old["games"]}
                self.assertEqual(game_rows["g5"]["fpts"], 20.0)
                self.assertTrue(game_rows["g3"]["minutesRestricted"])
                self.assertEqual(game_rows["g3"]["restriction"]["types"],
                                 ["minutes_cap"])

                # Later corrections/rows remain hidden from the old snapshot
                # and are visible to the later snapshot revision.
                later = service.player_history(
                    db, new_snapshot, pid, 10, "teamGames",
                    fpts_thresholds=[20, 22.5, 30],
                    minutes_thresholds=[25, 30])
                later_rows = {row["gameId"]: row for row in later["games"]}
                self.assertEqual(later_rows["g5"]["fpts"], 30.0)
                self.assertIn("g7", later_rows)
                self.assertEqual(later["thresholdStats"]["appearanceWindow"]["sampleSize"], 5)
                later_fpts = {entry["threshold"]: entry for entry in
                              later["thresholdStats"]["appearanceWindow"]["fpts"][
                                  "thresholds"]}
                self.assertEqual(later_fpts[20.0]["hits"], 4)
                self.assertEqual(later_fpts[30.0]["hits"], 2)
                old_again = service.player_history(
                    db, old_snapshot, pid, 10, "teamGames",
                    fpts_thresholds="20,22.5,30",
                    minutes_thresholds="25,30")
                self.assertEqual(old_again["thresholdStats"], old["thresholdStats"])

                cli_main = importlib.import_module("fantasy_projections.__main__")
                buffer = io.StringIO()
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "player-history", "--league", "1", "--roster", "7",
                        "--player", pid, "--last-n", "10", "--window", "teamGames",
                        "--as-of", old_stamp, "--fpts-thresholds", "20,22.5,30",
                        "--minutes-thresholds", "25,30"]), redirect_stdout(buffer):
                    cli_main.cli()
                cli_history = json.loads(buffer.getvalue())
                self.assertEqual(cli_history["thresholdStats"], old["thresholdStats"])

                server = ThreadingHTTPServer(("127.0.0.1", 0), cli_main.handler(str(path)))
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
                try:
                    connection.request(
                        "GET",
                        f"/api/v1/leagues/1/players/{pid}/history?rosterId=7"
                        "&lastN=10&window=teamGames"
                        f"&asOf={old_stamp.replace('+', '%2B')}"
                        "&fptsThresholds=20,22.5,30&minutesThresholds=25,30")
                    response = connection.getresponse()
                    http_history = json.loads(response.read())
                    self.assertEqual(response.status, 200)
                    self.assertEqual(http_history["thresholdStats"],
                                     old["thresholdStats"])
                    connection.request(
                        "GET",
                        f"/api/v1/leagues/1/players/{pid}/history?rosterId=7"
                        "&minutesThresholds=-1")
                    response = connection.getresponse()
                    payload = json.loads(response.read())
                    self.assertEqual(response.status, 400)
                    self.assertIn("error", payload)
                finally:
                    connection.close()
                    server.shutdown()
                    server.server_close()
                with self.assertRaises(ValueError):
                    service.player_history(db, old_snapshot, pid, 10, "appearances",
                                           minutes_thresholds="25,-1")
                with self.assertRaises(ValueError):
                    service.player_history(db, old_snapshot, pid, 10, "appearances",
                                           fpts_thresholds="nan")
            finally:
                db.close()


class ThresholdScorecardRetentionTest(unittest.TestCase):
    def test_scorecard_retention_preserves_threshold_evidence_and_strict_brier(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scorecard-thresholds.db"
            db = connect(path)
            try:
                history_rows = [
                    dict(appearance_row(f"h{i}", "2026-11-29", player=f"h{i}",
                                        pts=pts))
                    for i, pts in enumerate((10, 20, 30, 40))
                ]
                _save_appearances(db, history_rows, "2026-11-29T12:00:00+00:00")
                final = appearance_row("g1", "2026-12-03", player="p1",
                                       minutes=26, pts=22)
                _save_appearances(db, [final], "2026-12-04T12:00:00+00:00")
                stamp = "2026-12-02T12:00:00+00:00"
                scoring = scoring_version({"pts": 1})
                stats = thresholds.forecast_statistics(
                    [20, 22, 22, 25], [10, 25, 30, 25],
                    scoring_version=scoring, model_version="m1",
                    issued_at=stamp)
                snapshot = test_snapshot(
                    issued=stamp, scoring=scoring, weights={"pts": 1},
                    model="m1",
                    people={"p1": {"id": "p1", "name": "Player One", "team": "DEN"}},
                    forecasts={"p1": [saved_forecast(
                        "g1", "2026-12-03", draws=[20, 22, 22, 25],
                        minutes_draws=[10, 25, 30, 25], issued_at=stamp,
                        scoring_version_value=scoring, model_version="m1",
                        threshold_stats=stats,
                        projected={"p10": 20, "p25": 21, "p50": 22,
                                   "p75": 23.5, "p90": 25},
                        tipoff="2026-12-03T12:00:00+00:00")]},
                    roster_rows=[{"playerId": "p1", "sleeperId": "s1",
                                  "name": "Player One"}])
                insert_snapshot(db, snapshot)
                written = update_scorecard(db, "1", now=service.utc())
                self.assertEqual(written["written"], 1)
                stored = db.execute(
                    "SELECT threshold_stats FROM scorecard_inputs").fetchone()[0]
                self.assertIsNotNone(stored)
                before = scorecard(db, "1")
                self.assertEqual(before["recordCount"], 1)
                model = before["models"][0]
                self.assertEqual(model["attainment"]["coverage"], "available")
                fpts = {entry["threshold"]: entry
                        for entry in model["attainment"]["fpts"]["thresholds"]}
                self.assertEqual(fpts[22.0]["n"], 1)
                self.assertEqual(fpts[22.0]["hits"], 1)
                self.assertEqual(fpts[22.0]["observedRate"], 1.0)
                self.assertEqual(fpts[22.0]["meanPredicted"], 0.75)
                self.assertEqual(fpts[22.0]["brier"], 0.0625)
                self.assertEqual(fpts[22.0]["status"], "sparse")
                self.assertFalse(fpts[22.0]["adequateSample"])
                minutes = {entry["threshold"]: entry
                           for entry in model["attainment"]["minutes"]["thresholds"]}
                self.assertEqual(minutes[25.0]["n"], 1)
                self.assertEqual(minutes[25.0]["hits"], 1)
                self.assertEqual(minutes[30.0]["hits"], 0)
                self.assertEqual(minutes[25.0]["brier"], 0.0625)
                self.assertEqual(model["attainment"]["fpts"]["operator"], ">=")
                self.assertIn("FPTS > scoreToBeat", before["rule"])

                evaluated = evaluate(db, "1", threshold=22)
                eval_model = evaluated["models"][0]
                self.assertEqual(eval_model["attainment"]["coverage"], "available")
                strict = next(entry for entry in eval_model["beatOdds"]
                              if entry["scoreToBeat"] == 22)
                # Inclusive P(FPTS >= 22) is 0.75, but strict P(FPTS > 22) is
                # 0.25; the realized score 22 is not strictly greater.
                self.assertEqual(strict["brier"], 0.0625)
                eval_fpts = {entry["threshold"]: entry for entry in
                             eval_model["attainment"]["fpts"]["thresholds"]}
                self.assertEqual(eval_fpts[22.0]["meanPredicted"], 0.75)

                maintenance = retention.run_maintenance(
                    db, retention_days=7, now="2026-12-20T00:00:00+00:00",
                    league="1", roster="7")
                self.assertEqual(maintenance["expiredInputs"], 1)
                db.execute("DELETE FROM snapshots")
                after_evidence = db.execute(
                    "SELECT threshold_stats, draws, draws_expired_at "
                    "FROM scorecard_inputs").fetchone()
                self.assertEqual(after_evidence[0], stored)
                self.assertEqual(unpack(after_evidence[1]), [])
                self.assertIsNotNone(after_evidence[2])

                after = scorecard(db, "1")
                self.assertEqual(after["expiredDrawInputs"], 1)
                self.assertFalse(after["drawsComplete"])
                self.assertEqual(after["models"], before["models"])
                self.assertEqual(after["thresholds"], before["thresholds"])
                evaluated_after = evaluate(db, "1", threshold=22)
                self.assertEqual(evaluated_after["expiredDraws"], 1)
                self.assertEqual(evaluated_after["expiredDrawByModel"], {"m1": 1})
                self.assertFalse(evaluated_after["drawsComplete"])
                self.assertEqual(evaluated_after["metricsStatus"], "available")
                self.assertEqual(evaluated_after["histogramEvaluated"], 1)
                self.assertEqual(evaluated_after["unavailableDraws"], 0)
                custom_after = evaluated_after["customThreshold"]
                self.assertEqual(custom_after["status"], "available")
                self.assertTrue(custom_after["evaluable"])
                self.assertEqual(custom_after["brier"], 0.0625)
                self.assertEqual(custom_after["brierByModel"], {"m1": 0.0625})
                # Retained compact histogram evidence keeps draw-backed
                # evaluation available with exact strict Brier after every
                # revision's draws have expired; preserved attainment remains
                # in scorecard.
                self.assertEqual(len(evaluated_after["models"]), 1)
                after_model = evaluated_after["models"][0]
                self.assertEqual(after_model["metricsStatus"], "available")
                self.assertEqual(after_model["expiredDrawRevisions"], 1)
                self.assertEqual(after_model["histogramEvaluatedRevisions"], 1)
                self.assertEqual(after_model["thresholdBrier"], 0.0625)
                self.assertEqual(after_model["thresholdBrierStatus"], "available")
                self.assertEqual(after_model["attainment"]["coverage"], "available")

                # Recreating the snapshot and grading again after expiry keeps
                # the original fixed-threshold evidence and empty draws.
                insert_snapshot(db, snapshot)
                update_scorecard(db, "1", now=service.utc())
                guarded = db.execute(
                    "SELECT threshold_stats, draws FROM scorecard_inputs").fetchone()
                self.assertEqual(guarded[0], stored)
                self.assertEqual(unpack(guarded[1]), [])
                second = retention.run_maintenance(
                    db, retention_days=7, now="2026-12-20T00:00:00+00:00",
                    league="1", roster="7")
                self.assertEqual(second["expiredInputs"], 0)
                self.assertEqual(second["alreadyExpiredInputs"], 1)
            finally:
                db.close()

    def test_ensure_schema_idempotent_adds_threshold_stats_without_touching_rows(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.db"
            db = sqlite3.connect(path)
            try:
                db.execute("""CREATE TABLE scorecard_inputs (
                    league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
                    game TEXT NOT NULL, date TEXT, week INTEGER,
                    scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
                    forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
                    lead_hours REAL NOT NULL, forecast_basis TEXT NOT NULL,
                    scoring_weights TEXT NOT NULL, quantiles TEXT NOT NULL,
                    draws BLOB NOT NULL, recorded_at TEXT NOT NULL,
                    PRIMARY KEY(league, roster, player, game, scoring_version,
                                model_version, issued_at)) WITHOUT ROWID""")
                draws = pack([20, 22, 25])
                db.execute(
                    "INSERT INTO scorecard_inputs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("1", "7", "p1", "g1", "2026-12-01", 8, "s1", "m1", "f1",
                     "2026-11-30T12:00:00+00:00",
                     "2026-12-01T12:00:00+00:00", 24.0, "assumes_playing",
                     '{"pts":1}', "[20,22,25]", draws,
                     "2026-12-02T00:00:00+00:00"))
                db.commit()
                retention.ensure_schema(db)
                retention.ensure_schema(db)
                columns = {row[1] for row in
                           db.execute("PRAGMA table_info(scorecard_inputs)")}
                self.assertTrue({"draws_expired_at", "threshold_stats"}.issubset(columns))
                row = db.execute(
                    "SELECT draws, draws_expired_at, threshold_stats "
                    "FROM scorecard_inputs").fetchone()
                self.assertEqual(unpack(row[0]), [20, 22, 25])
                self.assertIsNone(row[1])
                self.assertIsNone(row[2])
                db.execute("UPDATE scorecard_inputs SET threshold_stats=?",
                           (json.dumps({"version": "threshold-stats-1"}),))
                db.commit()
                retention.ensure_schema(db)
                self.assertEqual(
                    db.execute("SELECT threshold_stats FROM scorecard_inputs").fetchone()[0],
                    '{"version": "threshold-stats-1"}')
            finally:
                db.close()


class ThresholdOpenApiDocumentationTest(unittest.TestCase):
    def test_openapi_documents_threshold_parameters_and_schemas(self):
        spec_path = Path(__file__).with_name("openapi.json")
        spec = json.loads(spec_path.read_text())
        for path in (
            "/api/v1/leagues/{leagueId}/rosters/{rosterId}/projections",
            "/api/v1/leagues/{leagueId}/players/{nbaPlayerId}/projections",
            "/api/v1/leagues/{leagueId}/players/{nbaPlayerId}/history",
        ):
            parameters = {
                parameter["name"]: parameter
                for parameter in spec["paths"][path]["get"]["parameters"]
            }
            self.assertIn("fptsThresholds", parameters)
            self.assertIn("minutesThresholds", parameters)
            for name in ("fptsThresholds", "minutesThresholds"):
                self.assertEqual(parameters[name]["in"], "query")
                self.assertFalse(parameters[name]["required"])
                self.assertEqual(parameters[name]["schema"]["type"], "string")
        schemas = spec["components"]["schemas"]
        for name in ("ThresholdProbability", "ThresholdFamily",
                     "ThresholdForecastStats", "ThresholdHistoryWindow",
                     "ThresholdHistoryStats", "AttainmentFamilySummary",
                     "AttainmentSummary"):
            self.assertIn(name, schemas)
        self.assertEqual(
            schemas["Forecast"]["properties"]["thresholdStats"]["$ref"],
            "#/components/schemas/ThresholdForecastStats")
        self.assertEqual(
            schemas["History"]["properties"]["thresholdStats"]["$ref"],
            "#/components/schemas/ThresholdHistoryStats")
        self.assertIn("thresholdStats", schemas["History"]["properties"])


if __name__ == "__main__":
    unittest.main()
