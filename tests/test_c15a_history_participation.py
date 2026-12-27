"""C15a acceptance tests: participation, scorable outcomes and denominators.

Synthetic temp-SQLite fixtures only; never real evidence.
"""
from __future__ import annotations

import http.client
import io
import json
import math
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from datetime import date, datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from . import final_coverage as fc
from . import final_resolution as fr
from . import history_window, model, service, thresholds
from .service import _save_appearances, _save_team_games, connect, pack

WEIGHTS = {"pts": 1.0, "tf": -0.5}
DISCIPLINE_WEIGHTS = {"pts": 1.0, "tf": -0.5, "ff": -1.0}


def _tempdir():
    return tempfile.TemporaryDirectory(prefix="c15a-")


def _row(game, day, *, player="p1", team="DEN", status="played",
         minutes=32.5, pts=24, starter=True, discipline=True, tf=1, ff=1):
    from .test_projections import consistent_shooting_counts
    played = status == "played"
    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
        pts, fgm=8, fg3m=3, ftm=5, fga=17, fg3a=8, fta=6)
    return {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": "OPP", "min": minutes, "starter": starter, "status": status,
        "pts": pts if played else 0,
        "fgm": fgm if played else 0, "fga": fga if played else 0,
        "fg3m": fg3m if played else 0, "fg3a": fg3a if played else 0,
        "ftm": ftm if played else 0, "fta": fta if played else 0,
        "oreb": 2 if played else 0, "dreb": 6 if played else 0,
        "ast": 7 if played else 0, "stl": 2 if played else 0,
        "blk": 1 if played else 0, "tov": 3 if played else 0,
        "pf": 2 if played else 0,
        "tf": tf if played else 0, "ff": ff if played else 0,
        "disciplineVerified": bool(discipline),
    }


def _zero_row(game, day, *, player="p1", team="DEN", minutes=20.0):
    return {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": "OPP", "min": minutes, "starter": True, "status": "played",
        "pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0, "ftm": 0,
        "fta": 0, "oreb": 0, "dreb": 0, "ast": 0, "stl": 0, "blk": 0,
        "tov": 0, "pf": 0, "tf": 0, "ff": 0, "disciplineVerified": True,
    }


def _team_game(game, day, team="DEN"):
    return {"game": game, "date": day, "team": team, "pace": 99.0,
            "off_rating": 112.0, "def_rating": 110.0,
            "opp_tov_per100": 14.0, "opp_misses_per100": 44.0,
            "opp_fta_per100": 21.0}


def _snapshot(pid="p1", team="DEN", issued="2026-12-10T12:00:00+00:00",
              weights=None, league="L", roster="7", season="2026",
              current_week=9):
    weights = dict(weights or WEIGHTS)
    return {
        "schemaVersion": 1, "leagueId": league, "rosterId": roster,
        "issuedAt": issued, "currentWeek": current_week, "season": season,
        "scoringVersion": model.scoring_version(weights),
        "scoringWeights": weights,
        "scheduleWeeksByDate": {},
        "people": {pid: {"id": pid, "name": "Test Player", "team": team,
                         "nbaTeamId": team}},
        "forecasts": {pid: []}, "results": {pid: []},
        "roster": [{"playerId": pid}], "weekSchedule": {},
    }


def _insert_snapshot(db, snapshot):
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (snapshot["leagueId"], snapshot["rosterId"],
                snapshot["issuedAt"], pack(snapshot)))
    db.commit()


def _json_safe(value):
    json.dumps(value, allow_nan=False)
    return value


class AppearanceMembershipAndScoreSeparationTest(unittest.TestCase):
    def test_missing_required_score_keeps_last_n_identity_and_denominators(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "probe1.db")
            try:
                r1 = _row("g1", "2026-12-01")
                r2 = _row("g2", "2026-12-02")
                r2.pop("tf")
                _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                      _team_game("g2", "2026-12-02")],
                                 "2026-12-03T12:00:00+00:00")
                _save_appearances(db, [r1, r2],
                                  "2026-12-03T12:00:00+00:00")
                db.commit()
                snap = _snapshot(weights=WEIGHTS,
                                 issued="2026-12-04T12:00:00+00:00")
                result = service.player_history(
                    db, snap, "p1", 2, "appearances",
                    fpts_thresholds="20,25", minutes_thresholds="30,32.5")
                _json_safe(result)
                self.assertEqual(result["selectedGameIds"], ["g2", "g1"])
                self.assertEqual(result["selectedGameIdsChronological"],
                                 ["g1", "g2"])
                games = {row["gameId"]: row for row in result["games"]}
                self.assertEqual(games["g2"]["outcome"], "played")
                self.assertTrue(games["g2"]["played"])
                self.assertEqual(games["g2"]["participationStatus"],
                                 "verified_played")
                self.assertEqual(games["g2"]["scoreStatus"], "unavailable")
                self.assertFalse(games["g2"]["scoreAvailable"])
                self.assertEqual(games["g2"]["minutes"], 32.5)
                self.assertTrue(games["g2"]["starter"])
                self.assertIsNone(games["g2"]["fpts"])
                self.assertIsNone(games["g2"]["authoritativeFpts"])
                self.assertIsNone(games["g2"]["provisionalFpts"])
                self.assertIsNone(games["g2"]["fptsSource"])
                self.assertFalse(games["g2"]["provisionalScore"])
                self.assertEqual(games["g2"]["boxScore"]["pts"], 24)
                self.assertEqual(games["g2"]["boxScore"]["ast"], 7)
                self.assertIn("tf", games["g2"]["missingScoringInputs"])
                self.assertIn("MISSING_REQUIRED_SCORING_EVIDENCE",
                              games["g2"]["reasons"])
                self.assertEqual(games["g1"]["scoreStatus"], "authoritative")
                self.assertEqual(games["g1"]["fpts"], 23.5)
                self.assertEqual(games["g1"]["fptsSource"], "authoritative")

                summary = result["summary"]
                self.assertEqual(summary["games"], 2)
                self.assertEqual(summary["appearances"], 2)
                self.assertEqual(summary["totalMinutes"], 65.0)
                self.assertEqual(summary["minutesSampleSize"], 2)
                self.assertEqual(summary["authoritativeScoreSampleSize"], 1)
                self.assertEqual(summary["provisionalScoreSampleSize"], 0)
                self.assertEqual(summary["unscorableAppearanceCount"], 1)
                self.assertEqual(summary["scoredSampleSize"], 1)
                self.assertEqual(summary["fptsPer36"], 26.03)
                self.assertEqual(summary["authoritativeFptsPer36"], 26.03)
                self.assertIsNone(summary["provisionalFptsPer36"])
                self.assertEqual(summary["combinedFptsPer36"], 26.03)
                self.assertEqual(summary["authoritativeMinutes"], 32.5)
                self.assertEqual(summary["unscorableMinutes"], 32.5)
                self.assertEqual(summary["scoredMinutes"], 32.5)
                self.assertEqual(summary["scoreCoverage"], "partial")
                self.assertEqual(
                    summary["scoreCoverageReason"],
                    "SOME_PLAYED_APPEARANCES_NOT_AUTHORITATIVE")
                self.assertEqual(summary["scoreDenominators"], {
                    "attendanceAppearances": 2,
                    "minutesSampleSize": 2,
                    "totalMinutes": 65.0,
                    "authoritativeScoredAppearances": 1,
                    "provisionalScoredAppearances": 0,
                    "unscorablePlayedAppearances": 1,
                    "scoredAppearances": 1,
                    "authoritativeMinutes": 32.5,
                    "provisionalMinutes": 0.0,
                    "unscorableMinutes": 32.5,
                    "scoredMinutes": 32.5,
                })

                stats = result["thresholdStats"]
                appearance = stats["appearanceWindow"]
                self.assertEqual(appearance["sampleSize"], 2)
                self.assertEqual(appearance["authoritativeSampleSize"], 1)
                self.assertEqual(appearance["provisionalSampleSize"], 0)
                self.assertEqual(appearance["unscorablePlayedAppearances"], 1)
                self.assertEqual(appearance["minutesSampleSize"], 2)
                self.assertEqual(appearance["totalMinutes"], 65.0)
                self.assertEqual(appearance["scoreCoverage"], "partial")
                fpts = {entry["threshold"]: entry
                        for entry in appearance["fpts"]["thresholds"]}
                self.assertEqual(fpts[20.0]["hits"], 1)
                self.assertEqual(fpts[20.0]["sampleSize"], 1)
                self.assertEqual(fpts[20.0]["rate"], 1.0)
                self.assertEqual(fpts[20.0]["attendanceSampleSize"], 2)
                self.assertEqual(fpts[20.0]["unscorableSampleSize"], 1)
                self.assertEqual(fpts[25.0]["hits"], 0)
                self.assertEqual(fpts[25.0]["sampleSize"], 1)
                self.assertEqual(appearance["provisionalFpts"]["coverage"],
                                 "unavailable")
                self.assertEqual(
                    appearance["provisionalFpts"]["thresholds"][0]
                    ["sampleSize"], 0)
                minutes = {entry["threshold"]: entry
                           for entry in appearance["minutes"]["thresholds"]}
                self.assertEqual(minutes[30.0]["hits"], 2)
                self.assertEqual(minutes[30.0]["sampleSize"], 2)
                self.assertEqual(minutes[32.5]["hits"], 2)
                self.assertEqual(minutes[32.5]["sampleSize"], 2)

                team = stats["teamGameWindow"]
                self.assertEqual(team["windowGames"], 2)
                self.assertEqual(team["sampleSize"], 2)
                self.assertEqual(team["appearanceSampleSize"], 2)
                self.assertEqual(team["played"], 2)
                self.assertEqual(team["authoritativeSampleSize"], 1)
                self.assertEqual(team["provisionalSampleSize"], 0)
                self.assertEqual(team["unscorablePlayedAppearances"], 1)
                self.assertEqual(team["minutesSampleSize"], 2)
                team_fpts = {entry["threshold"]: entry
                             for entry in team["fpts"]["thresholds"]}
                self.assertEqual(team_fpts[20.0]["hits"], 1)
                self.assertEqual(team_fpts[20.0]["sampleSize"], 1)
                self.assertEqual(team_fpts[20.0]["attendanceSampleSize"], 2)
                self.assertEqual(team_fpts[20.0]["teamGameSampleSize"], 2)
                team_minutes = {entry["threshold"]: entry
                                for entry in team["minutes"]["thresholds"]}
                self.assertEqual(team_minutes[30.0]["sampleSize"], 2)
                self.assertEqual(stats["outcomes"]["played"], 2)
                self.assertEqual(stats["outcomes"]["missingOutcome"], 0)
                self.assertEqual(stats["outcomes"]["appearanceDenominator"], 2)
                self.assertEqual(stats["outcomes"]["teamGameDenominator"], 2)

                counts = result["evidenceCounts"]
                self.assertEqual(counts["authoritativePlayed"], 1)
                self.assertEqual(counts["unscorablePlayed"], 1)
                self.assertEqual(counts["provisionalUnverifiedPlayed"], 0)
                self.assertEqual(counts["minutesSampleSize"], 2)

                # Direct shared resolver and thresholds helper agree on the
                # same selected identities and sample counts.
                rows = [r1, r2]
                team_rows = [_team_game("g1", "2026-12-01"),
                             _team_game("g2", "2026-12-02")]
                resolution = history_window.resolve_history_window(
                    rows, n=2, window="appearances", weights=WEIGHTS,
                    cutoff_date="2026-12-04",
                    as_of="2026-12-04T12:00:00+00:00",
                    team_game_rows=team_rows)
                self.assertEqual(resolution["selectedGameIds"], ["g2", "g1"])
                self.assertEqual(
                    resolution["appearanceWindow"]["sampleCounts"]
                    ["authoritativeScoredAppearances"], 1)
                self.assertEqual(
                    resolution["appearanceWindow"]["sampleCounts"]
                    ["unscorablePlayedAppearances"], 1)
                direct = thresholds.history_statistics(
                    rows, WEIGHTS, 2, "appearances",
                    cutoff_date="2026-12-04",
                    score_fn=model.score,
                    scoring_version=model.scoring_version(WEIGHTS),
                    fpts_thresholds="20,25", minutes_thresholds="30,32.5",
                    team_game_rows=team_rows,
                    as_of="2026-12-04T12:00:00+00:00")
                self.assertEqual(direct["selectedGameIds"], ["g2", "g1"])
                self.assertEqual(direct["appearanceWindow"]["sampleSize"], 2)
                self.assertEqual(
                    direct["appearanceWindow"]["fpts"]["sampleSize"], 1)
                self.assertEqual(
                    direct["appearanceWindow"]["minutes"]["sampleSize"], 2)
                direct_model = model.history(
                    rows, WEIGHTS, 2, "appearances", date(2026, 12, 4), {},
                    current_week=9, as_of="2026-12-04T12:00:00+00:00")
                self.assertEqual(direct_model["selectedGameIds"], ["g2", "g1"])
                self.assertEqual(direct_model["summary"]["appearances"], 2)
                self.assertEqual(direct_model["summary"]["fptsPer36"], 26.03)
                self.assertEqual(
                    direct_model["summary"]["authoritativeScoreSampleSize"], 1)
            finally:
                db.close()

    def test_missing_fgm_partial_box_does_not_crash_or_zero_fill(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "fgm.db")
            try:
                row = _row("g1", "2026-12-01")
                row.pop("fgm")
                _save_team_games(db, [_team_game("g1", "2026-12-01")],
                                 "2026-12-02T12:00:00+00:00")
                _save_appearances(db, [row], "2026-12-02T12:00:00+00:00")
                db.commit()
                snap = _snapshot(weights=WEIGHTS,
                                 issued="2026-12-03T12:00:00+00:00")
                for window in ("appearances", "teamGames"):
                    result = service.player_history(
                        db, snap, "p1", 2, window,
                        fpts_thresholds="20", minutes_thresholds="30")
                    _json_safe(result)
                    self.assertEqual(result["selectedGameIds"], ["g1"])
                    game = result["games"][0]
                    self.assertEqual(game["outcome"], "played")
                    self.assertTrue(game["played"])
                    self.assertEqual(game["participationStatus"],
                                     "verified_played")
                    self.assertEqual(game["scoreStatus"], "unavailable")
                    self.assertIsNone(game["fpts"])
                    self.assertEqual(game["minutes"], 32.5)
                    self.assertTrue(game["starter"])
                    self.assertIsNone(game["boxScore"]["fgm"])
                    self.assertEqual(game["boxScore"]["pts"], 24)
                    self.assertEqual(game["boxScore"]["ast"], 7)
                    self.assertEqual(game["boxScoreStatus"], "partial")
                    self.assertIn("fgm", game["boxMissingFields"])
                    self.assertIn("fgm", game["missingScoringInputs"])
                    self.assertIn("pts", game["verifiedBoxFields"])
                    self.assertEqual(result["summary"]["appearances"], 1)
                    self.assertEqual(result["summary"]["minutesSampleSize"], 1)
                    self.assertEqual(
                        result["summary"]["unscorableAppearanceCount"], 1)
                    self.assertIsNone(result["summary"]["fpts"])
                    self.assertIsNone(result["summary"]["fptsPer36"])
                    self.assertEqual(result["summary"]["scoreCoverage"],
                                     "unavailable")
                    appearance = result["thresholdStats"]["appearanceWindow"]
                    self.assertEqual(appearance["sampleSize"], 1)
                    self.assertEqual(appearance["fpts"]["sampleSize"], 0)
                    self.assertEqual(appearance["fpts"]["coverage"],
                                     "unavailable")
                    self.assertFalse(
                        appearance["fpts"]["thresholds"][0]["available"])
                    self.assertIsNone(appearance["fpts"]["thresholds"][0]["rate"])
                    self.assertEqual(
                        appearance["minutes"]["thresholds"][0]["sampleSize"], 1)
                    self.assertEqual(
                        appearance["minutes"]["thresholds"][0]["hits"], 1)
                    self.assertEqual(appearance["minutes"]["sampleSize"], 1)
                    self.assertEqual(
                        result["weeklyHighs"]["scoreEvidenceGaps"]
                        ["unscorablePlayedExcluded"], 1)
                    self.assertEqual(
                        result["roleComparison"]["scoreEvidenceGaps"]
                        ["unscorablePlayedExcluded"], 1)
                    self.assertEqual(
                        result["weeklyHighs"]["scoreEvidenceGaps"]
                        ["unscorableGameIds"], ["g1"])
                direct_model = model.history(
                    [row], WEIGHTS, 2, "appearances", date(2026, 12, 3), {},
                    current_week=9)
                _json_safe(direct_model)
                self.assertEqual(direct_model["games"][0]["outcome"], "played")
                self.assertIsNone(direct_model["games"][0]["fpts"])
                self.assertEqual(direct_model["summary"]["appearances"], 1)
                self.assertEqual(
                    direct_model["summary"]["authoritativeScoreSampleSize"], 0)
                self.assertEqual(
                    direct_model["summary"]["unscorableAppearanceCount"], 1)
                self.assertEqual(
                    direct_model["weeklyHighs"]["scoreEvidenceGaps"]
                    ["unscorableGameIds"], ["g1"])
                # C15b wider weekly highs semantics: an incomplete-score
                # qualifying week remains as an explicit incomplete record
                # with high=None rather than disappearing/being zero-filled.
                highs = direct_model["weeklyHighs"]["highs"]
                self.assertEqual(len(highs), 1)
                self.assertIsNone(highs[0]["high"])
                self.assertFalse(highs[0]["weeklyHighComplete"])
                self.assertEqual(highs[0]["weeklyHighReason"],
                                 "SCORE_EVIDENCE_UNAVAILABLE")
                self.assertIsNone(direct_model["weeklyHighs"]["median"])
            finally:
                db.close()

    def test_invalid_negative_nan_minutes_and_dnp_participation_unknown(self):
        rows = [
            _row("g0", "2026-12-01"),
            _row("g1", "2026-12-02", minutes=-2),
            _row("g2", "2026-12-03", minutes=float("nan")),
            _row("g3", "2026-12-04", status="dnp", minutes=30),
            _row("g4", "2026-12-05", minutes=0),
            {"game": "g5", "date": "2026-12-06", "player": "p1",
             "team": "DEN", "min": 0, "status": "dnp"},
        ]
        team_rows = [_team_game(f"g{i}", f"2026-12-0{i}") for i in range(6)]
        resolution = history_window.resolve_history_window(
            rows, n=10, window="appearances", weights={"pts": 1.0},
            cutoff_date="2026-12-07", as_of="2026-12-07T12:00:00+00:00",
            team_game_rows=team_rows)
        self.assertEqual(resolution["selectedGameIds"], ["g0"])
        self.assertEqual(resolution["appearanceWindow"]["sampleSize"], 1)
        # Team window is the exact verified team-game set.
        team_games = {entry["gameId"]: entry
                      for entry in resolution["teamGameWindow"]["_entries"]}
        self.assertEqual(team_games["g0"]["outcome"], "played")
        for game_id in ("g1", "g2", "g3", "g4"):
            entry = team_games[game_id]
            self.assertEqual(entry["outcome"], "missing_outcome", game_id)
            self.assertEqual(entry["participationStatus"],
                             "pending_missing_unknown", game_id)
            self.assertFalse(entry["played"], game_id)
            self.assertIsNone(entry["minutes"], game_id)
            self.assertIsNone(entry["fpts"], game_id)
            self.assertNotEqual(entry["outcome"], "verified_dnp", game_id)
        self.assertEqual(team_games["g5"]["outcome"], "verified_dnp")
        self.assertIsNone(team_games["g5"]["fpts"])
        counts = resolution["teamGameWindow"]["sampleCounts"]
        self.assertEqual(counts["playedAppearances"], 1)
        self.assertEqual(counts["verifiedDnp"], 1)
        self.assertEqual(counts["missingOutcome"], 4)
        self.assertEqual(counts["scoredAppearances"], 1)

        for bad in (rows[1], rows[2]):
            classified = history_window.classify_history_row(
                bad, {"pts": 1.0})
            self.assertEqual(classified["resultState"],
                             "corrupt_contradictory")
            self.assertIn("INVALID_MINUTES", classified["reasons"])
            self.assertEqual(classified["participationStatus"],
                             "pending_missing_unknown")
            self.assertEqual(classified["scoreStatus"],
                             "pending_missing_unknown")
            self.assertFalse(classified["played"])
            self.assertIsNone(classified["minutes"])
            self.assertIsNone(classified["fpts"])

        with _tempdir() as tmp:
            db = connect(Path(tmp) / "minutes.db")
            try:
                with self.assertRaises(ValueError):
                    _save_appearances(
                        db, [rows[2]], "2026-12-07T12:00:00+00:00")
                stored_rows = [rows[0], rows[1], rows[3], rows[4], rows[5]]
                _save_team_games(db, team_rows, "2026-12-07T12:00:00+00:00")
                _save_appearances(db, stored_rows,
                                  "2026-12-07T12:00:00+00:00")
                db.commit()
                snap = _snapshot(weights={"pts": 1.0},
                                 issued="2026-12-08T12:00:00+00:00")
                result = service.player_history(
                    db, snap, "p1", 10, "teamGames",
                    fpts_thresholds="20", minutes_thresholds="30")
                _json_safe(result)
                self.assertEqual(result["selectedGameIds"],
                                 ["g5", "g4", "g3", "g2", "g1", "g0"])
                games = {row["gameId"]: row for row in result["games"]}
                self.assertEqual(games["g0"]["outcome"], "played")
                self.assertEqual(games["g5"]["outcome"], "verified_dnp")
                self.assertEqual(games["g2"]["outcome"], "missing_final")
                for game_id in ("g1", "g3", "g4"):
                    self.assertEqual(games[game_id]["outcome"],
                                     "missing_outcome")
                    self.assertIsNone(games[game_id]["minutes"])
                    self.assertIsNone(games[game_id]["fpts"])
                self.assertEqual(result["summary"]["appearances"], 1)
                self.assertEqual(result["summary"]["minutesSampleSize"], 1)
                self.assertEqual(result["evidenceCounts"]["verifiedDnp"], 1)
                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["played"], 1)
                self.assertEqual(team["verifiedDnp"], 1)
                self.assertEqual(team["missingOutcome"], 3)
                self.assertEqual(team["missingFinal"], 1)
                self.assertEqual(team["fpts"]["sampleSize"], 1)
                self.assertEqual(team["minutes"]["sampleSize"], 1)
                self.assertEqual(team["fpts"]["thresholds"][0]["hits"], 1)
            finally:
                db.close()

    def test_documented_dnp_not_scored_zero_or_in_metric_denominators(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "dnp.db")
            try:
                _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                      _team_game("g2", "2026-12-02")],
                                 "2026-12-03T12:00:00+00:00")
                _save_appearances(db, [
                    _row("g1", "2026-12-01", pts=24),
                    {"game": "g2", "date": "2026-12-02", "player": "p1",
                     "team": "DEN", "min": 0, "status": "dnp"},
                ], "2026-12-03T12:00:00+00:00")
                db.commit()
                snap = _snapshot(weights={"pts": 1.0},
                                 issued="2026-12-04T12:00:00+00:00")
                result = service.player_history(
                    db, snap, "p1", 10, "teamGames",
                    fpts_thresholds="20,25", minutes_thresholds="30")
                _json_safe(result)
                games = {row["gameId"]: row for row in result["games"]}
                self.assertEqual(games["g2"]["outcome"], "verified_dnp")
                self.assertFalse(games["g2"]["played"])
                self.assertIsNone(games["g2"]["minutes"])
                self.assertIsNone(games["g2"]["fpts"])
                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["windowGames"], 2)
                self.assertEqual(team["sampleSize"], 2)
                self.assertEqual(team["played"], 1)
                self.assertEqual(team["verifiedDnp"], 1)
                self.assertEqual(team["appearanceSampleSize"], 1)
                self.assertEqual(team["minutesSampleSize"], 1)
                fpts = {entry["threshold"]: entry
                        for entry in team["fpts"]["thresholds"]}
                self.assertEqual(fpts[20.0]["hits"], 1)
                self.assertEqual(fpts[20.0]["sampleSize"], 1)
                self.assertEqual(fpts[20.0]["rate"], 1.0)
                self.assertEqual(fpts[20.0]["teamGameSampleSize"], 2)
                self.assertEqual(fpts[20.0]["attendanceSampleSize"], 1)
                self.assertEqual(fpts[20.0]["verifiedDnpSampleSize"], 1)
                self.assertEqual(fpts[20.0]["excludedVerifiedDnp"], 1)
                self.assertEqual(fpts[25.0]["hits"], 0)
                self.assertEqual(fpts[25.0]["sampleSize"], 1)
                self.assertEqual(fpts[25.0]["rate"], 0.0)
                minutes = {entry["threshold"]: entry
                           for entry in team["minutes"]["thresholds"]}
                self.assertEqual(minutes[30.0]["sampleSize"], 1)
                self.assertEqual(minutes[30.0]["hits"], 1)
                self.assertEqual(minutes[30.0]["rate"], 1.0)
                self.assertEqual(result["summary"]["playedZeroAppearances"], 0)
                self.assertEqual(
                    result["thresholdStats"]["appearanceWindow"]["sampleSize"],
                    1)
            finally:
                db.close()

        with _tempdir() as tmp:
            db = connect(Path(tmp) / "dnp-only.db")
            try:
                _save_team_games(db, [_team_game("g2", "2026-12-02")],
                                 "2026-12-03T12:00:00+00:00")
                _save_appearances(db, [{
                    "game": "g2", "date": "2026-12-02", "player": "p1",
                    "team": "DEN", "min": 0, "status": "dnp"}],
                    "2026-12-03T12:00:00+00:00")
                db.commit()
                result = service.player_history(
                    db, _snapshot(weights={"pts": 1.0},
                                  issued="2026-12-04T12:00:00+00:00"),
                    "p1", 10, "teamGames")
                _json_safe(result)
                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["sampleSize"], 1)
                self.assertEqual(team["played"], 0)
                self.assertEqual(team["verifiedDnp"], 1)
                entry = team["fpts"]["thresholds"][0]
                self.assertEqual(entry["sampleSize"], 0)
                self.assertIsNone(entry["rate"])
                self.assertFalse(entry["available"])
                self.assertEqual(entry["teamGameSampleSize"], 1)
                self.assertEqual(entry["verifiedDnpSampleSize"], 1)
                self.assertEqual(result["summary"]["appearances"], 0)
                self.assertIsNone(result["summary"]["fpts"])
                self.assertIsNone(result["summary"]["fptsPer36"])
                self.assertEqual(result["summary"]["playedZeroAppearances"], 0)
            finally:
                db.close()

    def test_provisional_authoritative_and_unscorable_cohorts_with_minutes(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "cohorts.db")
            try:
                auth1 = _row("g1", "2026-12-01", minutes=30, pts=24)
                prov = _row("g2", "2026-12-02", minutes=40, pts=40,
                            discipline=False)
                auth2 = _row("g3", "2026-12-03", minutes=32.5, pts=24)
                missing = _row("g4", "2026-12-04", minutes=20, pts=10)
                missing.pop("tf")
                rows = [auth1, prov, auth2, missing]
                _save_team_games(db, [_team_game(f"g{i}",
                                                 f"2026-12-0{i}")
                                      for i in range(1, 5)],
                                 "2026-12-05T12:00:00+00:00")
                _save_appearances(db, rows, "2026-12-05T12:00:00+00:00")
                db.commit()
                snap = _snapshot(weights=DISCIPLINE_WEIGHTS,
                                 issued="2026-12-06T12:00:00+00:00")
                result = service.player_history(
                    db, snap, "p1", 4, "appearances",
                    fpts_thresholds="20,24,38",
                    minutes_thresholds="30,40")
                _json_safe(result)
                self.assertEqual(result["selectedGameIds"],
                                 ["g4", "g3", "g2", "g1"])
                games = {row["gameId"]: row for row in result["games"]}
                self.assertEqual(games["g1"]["scoreStatus"], "authoritative")
                self.assertEqual(games["g1"]["fpts"], 22.5)
                self.assertEqual(games["g2"]["scoreStatus"], "provisional")
                self.assertEqual(games["g2"]["fpts"], 38.5)
                self.assertEqual(games["g2"]["fptsSource"], "provisional")
                self.assertTrue(games["g2"]["provisionalScore"])
                self.assertIsNone(games["g2"]["authoritativeFpts"])
                self.assertEqual(games["g2"]["provisionalFpts"], 38.5)
                self.assertEqual(games["g2"]["gradeAvailability"],
                                 "provisional_summary_only")
                self.assertEqual(games["g3"]["scoreStatus"], "authoritative")
                self.assertEqual(games["g4"]["scoreStatus"], "unavailable")
                self.assertIsNone(games["g4"]["fpts"])
                self.assertEqual(games["g4"]["minutes"], 20.0)
                summary = result["summary"]
                self.assertEqual(summary["appearances"], 4)
                self.assertEqual(summary["authoritativeScoreSampleSize"], 2)
                self.assertEqual(summary["provisionalScoreSampleSize"], 1)
                self.assertEqual(summary["unscorableAppearanceCount"], 1)
                self.assertEqual(summary["authoritativeMinutes"], 62.5)
                self.assertEqual(summary["provisionalMinutes"], 40.0)
                self.assertEqual(summary["unscorableMinutes"], 20.0)
                self.assertEqual(summary["scoredMinutes"], 102.5)
                self.assertEqual(summary["totalMinutes"], 122.5)
                self.assertEqual(summary["fptsPer36"], round(
                    36 * (22.5 + 22.5) / 62.5, 2))
                self.assertEqual(summary["provisionalFptsPer36"], round(
                    36 * 38.5 / 40.0, 2))
                self.assertEqual(summary["combinedFptsPer36"], round(
                    36 * (22.5 + 38.5 + 22.5) / 102.5, 2))
                self.assertEqual(summary["fpts"]["p50"], 22.5)
                self.assertEqual(summary["provisionalFpts"]["p50"], 38.5)
                self.assertEqual(summary["scoreCoverage"], "partial")
                self.assertEqual(summary["scoreEvidenceCoverage"], "partial")

                stats = result["thresholdStats"]
                appearance = stats["appearanceWindow"]
                self.assertEqual(appearance["sampleSize"], 4)
                self.assertEqual(appearance["authoritativeSampleSize"], 2)
                self.assertEqual(appearance["provisionalSampleSize"], 1)
                self.assertEqual(appearance["unscorableSampleSize"], 1)
                self.assertEqual(appearance["minutesSampleSize"], 4)
                auth_fpts = {entry["threshold"]: entry
                             for entry in appearance["fpts"]["thresholds"]}
                self.assertEqual(auth_fpts[20.0]["hits"], 2)
                self.assertEqual(auth_fpts[20.0]["sampleSize"], 2)
                self.assertEqual(auth_fpts[24.0]["hits"], 0)
                self.assertEqual(auth_fpts[24.0]["sampleSize"], 2)
                self.assertEqual(auth_fpts[20.0]["provisionalSampleSize"], 1)
                self.assertEqual(auth_fpts[20.0]["unscorableSampleSize"], 1)
                prov_fpts = {entry["threshold"]: entry
                             for entry in appearance["provisionalFpts"]
                             ["thresholds"]}
                self.assertEqual(prov_fpts[20.0]["hits"], 1)
                self.assertEqual(prov_fpts[20.0]["sampleSize"], 1)
                self.assertEqual(prov_fpts[38.0]["hits"], 1)
                self.assertEqual(prov_fpts[20.0]["authoritative"], False)
                minute_entries = {entry["threshold"]: entry
                                  for entry in appearance["minutes"]
                                  ["thresholds"]}
                self.assertEqual(minute_entries[30.0]["hits"], 3)
                self.assertEqual(minute_entries[30.0]["sampleSize"], 4)
                self.assertEqual(minute_entries[40.0]["hits"], 1)
                self.assertEqual(stats["provisionalWindow"]
                                 ["appearanceSampleSize"], 1)
                self.assertEqual(stats["provisionalWindow"]["games"][0]
                                 ["gameId"], "g2")
                self.assertEqual(stats["provisionalWindow"]["games"][0]
                                 ["provisionalFpts"], 38.5)
                self.assertEqual(stats["authoritativeWindow"]["sampleSize"], 2)
                self.assertEqual(
                    {game["gameId"]
                     for game in stats["authoritativeWindow"]["games"]},
                    {"g1", "g3"})
                self.assertEqual(stats["evidenceCounts"]
                                 ["provisionalUnverifiedAppearances"], 1)
                self.assertEqual(stats["evidenceCounts"]
                                 ["unscorablePlayedAppearances"], 1)
                self.assertEqual(stats["evidenceCounts"]
                                 ["authoritativeAppearances"], 2)
                team = stats["teamGameWindow"]
                self.assertEqual(team["authoritativeSampleSize"], 2)
                self.assertEqual(team["provisionalSampleSize"], 1)
                self.assertEqual(team["unscorablePlayedAppearances"], 1)
                self.assertEqual(team["minutesSampleSize"], 4)
                self.assertEqual(team["minutes"]["thresholds"][0]["sampleSize"],
                                 4)
                self.assertEqual(team["fpts"]["sampleSize"], 2)
                self.assertEqual(team["provisionalFpts"]["sampleSize"], 1)
            finally:
                db.close()

    def test_zero_score_played_valid_and_empty_null(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "zero.db")
            try:
                _save_team_games(db, [_team_game("g1", "2026-12-01")],
                                 "2026-12-02T12:00:00+00:00")
                _save_appearances(db, [_zero_row("g1", "2026-12-01")],
                                  "2026-12-02T12:00:00+00:00")
                db.commit()
                result = service.player_history(
                    db, _snapshot(weights={"pts": 1.0},
                                  issued="2026-12-03T12:00:00+00:00"),
                    "p1", 5, "appearances",
                    fpts_thresholds="0,1", minutes_thresholds="20,25")
                _json_safe(result)
                game = result["games"][0]
                self.assertEqual(game["outcome"], "played")
                self.assertEqual(game["scoreStatus"], "authoritative")
                self.assertEqual(game["fpts"], 0.0)
                self.assertEqual(game["minutes"], 20.0)
                self.assertEqual(result["summary"]["playedZeroAppearances"], 1)
                self.assertEqual(result["summary"]["authoritativeScoreSampleSize"],
                                 1)
                self.assertEqual(result["summary"]["fpts"]["p50"], 0.0)
                self.assertEqual(result["summary"]["fptsPer36"], 0.0)
                fpts = {entry["threshold"]: entry for entry in
                        result["thresholdStats"]["appearanceWindow"]["fpts"]
                        ["thresholds"]}
                self.assertEqual(fpts[0.0]["hits"], 1)
                self.assertEqual(fpts[0.0]["sampleSize"], 1)
                self.assertEqual(fpts[0.0]["rate"], 1.0)
                self.assertEqual(fpts[1.0]["hits"], 0)
                self.assertEqual(fpts[1.0]["rate"], 0.0)
                self.assertEqual(result["thresholdStats"]["appearanceWindow"]
                                 ["minutes"]["thresholds"][0]["sampleSize"], 1)
            finally:
                db.close()

        empty = thresholds.history_statistics(
            [], {"pts": 1.0}, 5, "appearances",
            cutoff_date="2026-12-03", score_fn=model.score,
            scoring_version="s1", fpts_thresholds="20",
            minutes_thresholds="30", team_game_rows=[])
        self.assertEqual(empty["appearanceWindow"]["sampleSize"], 0)
        self.assertEqual(empty["appearanceWindow"]["fpts"]["sampleSize"], 0)
        self.assertIsNone(empty["appearanceWindow"]["fpts"]["p50"])
        self.assertIsNone(empty["appearanceWindow"]["fpts"]["thresholds"][0]
                          ["rate"])
        self.assertFalse(empty["appearanceWindow"]["fpts"]["thresholds"][0]
                         ["available"])
        self.assertEqual(empty["appearanceWindow"]["minutes"]["sampleSize"], 0)
        self.assertIsNone(empty["appearanceWindow"]["minutes"]["p50"])

    def test_trade_and_single_game_windows_keep_verified_identities(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "trade.db")
            try:
                team_games = [
                    _team_game("d1", "2026-12-01", "DEN"),
                    _team_game("d2", "2026-12-02", "DEN"),
                    _team_game("l5", "2026-12-05", "LAL"),
                    _team_game("l6", "2026-12-06", "LAL"),
                ]
                _save_team_games(db, team_games, "2026-12-09T12:00:00+00:00")
                d2 = _row("d2", "2026-12-02", player="1001", team="DEN")
                d2.pop("tf")
                l6 = _row("l6", "2026-12-06", player="1001", team="LAL")
                l6.pop("fgm")
                _save_appearances(db, [
                    _row("d1", "2026-12-01", player="1001", team="DEN"),
                    d2,
                    _row("l5", "2026-12-05", player="1001", team="LAL"),
                    l6,
                ], "2026-12-09T12:00:00+00:00")
                service.add_role_event(
                    db, player="1001", event_type="trade",
                    effective_date="2026-12-04",
                    known_from="2026-12-03T12:00:00+00:00",
                    team="LAL", note="trade DEN to LAL")
                db.commit()
                snap = _snapshot(pid="1001", team="DEN", weights=WEIGHTS,
                                 issued="2026-12-10T12:00:00+00:00")
                result = service.player_history(
                    db, snap, "1001", 10, "teamGames",
                    fpts_thresholds="20", minutes_thresholds="30")
                _json_safe(result)
                self.assertEqual(result["selectedGameIdsChronological"],
                                 ["d1", "d2", "l5", "l6"])
                self.assertEqual(result["selectedOutcomes"],
                                 {"d1": "played", "d2": "played",
                                  "l5": "played", "l6": "played"})
                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["windowGames"], 4)
                self.assertEqual(team["played"], 4)
                self.assertEqual(team["authoritativeSampleSize"], 2)
                self.assertEqual(team["unscorablePlayedAppearances"], 2)
                self.assertEqual(team["fpts"]["sampleSize"], 2)
                self.assertEqual(team["minutes"]["sampleSize"], 4)
                self.assertEqual(result["summary"]["appearances"], 4)
                self.assertEqual(result["summary"]["fptsPer36"], 26.03)

                # lastN=1 must retain the latest identity even when its score
                # is unavailable, never replacing it with an older scored game.
                one = service.player_history(
                    db, snap, "1001", 1, "appearances",
                    fpts_thresholds="20", minutes_thresholds="30")
                self.assertEqual(one["selectedGameIds"], ["l6"])
                self.assertEqual(one["games"][0]["outcome"], "played")
                self.assertTrue(one["games"][0]["played"])
                self.assertIsNone(one["games"][0]["fpts"])
                self.assertEqual(one["games"][0]["minutes"], 32.5)
                self.assertEqual(one["summary"]["appearances"], 1)
                self.assertEqual(one["summary"]["authoritativeScoreSampleSize"],
                                 0)
                self.assertEqual(one["summary"]["unscorableAppearanceCount"], 1)
                # teamGames lastN=1 keeps the exact latest team game identity
                # even though that played game's score is unavailable.
                team_one = service.player_history(
                    db, snap, "1001", 1, "teamGames",
                    fpts_thresholds="20", minutes_thresholds="30")
                self.assertEqual(team_one["selectedGameIds"], ["l6"])
                self.assertEqual(team_one["games"][0]["outcome"], "played")
                self.assertTrue(team_one["games"][0]["played"])
                self.assertIsNone(team_one["games"][0]["fpts"])
                self.assertEqual(team_one["games"][0]["minutes"], 32.5)
            finally:
                db.close()
        # Explicit single-game team window missing final (no row) is not
        # replaced by an older played/scored game.
        resolution = history_window.resolve_history_window(
            [_row("g1", "2026-12-01")], n=1, window="teamGames",
            weights={"pts": 1.0}, cutoff_date="2026-12-04",
            as_of="2026-12-04T12:00:00+00:00",
            team_game_rows=[_team_game("g1", "2026-12-01"),
                            _team_game("g3", "2026-12-03")])
        self.assertEqual(resolution["selectedGameIds"], ["g3"])
        self.assertEqual(resolution["selectedOutcomes"], {"g3": "missing_final"})
        self.assertIsNone(resolution["selectedGames"][0]["fpts"])
        self.assertIsNone(resolution["selectedGames"][0]["minutes"])

    def test_no_schedule_explicit_coverage_and_unavailable_team_fallback(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "nosched.db")
            try:
                r2 = _row("g2", "2026-12-02")
                r2.pop("tf")
                _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                      _team_game("g2", "2026-12-02")],
                                 "2026-12-03T12:00:00+00:00")
                _save_appearances(db, [_row("g1", "2026-12-01"), r2],
                                  "2026-12-03T12:00:00+00:00")
                db.commit()
                result = service.player_history(
                    db, _snapshot(weights=WEIGHTS,
                                  issued="2026-12-04T12:00:00+00:00"),
                    "p1", 2, "appearances",
                    fpts_thresholds="20", minutes_thresholds="30")
                _json_safe(result)
                self.assertEqual(result["selectedGameIds"], ["g2", "g1"])
                self.assertFalse(result["historySource"]["schedule"]["available"])
                self.assertIn("SCHEDULE_REVISION_UNAVAILABLE",
                              result["thresholdStats"]["teamGameWindow"]
                              ["coverageGaps"])
                self.assertIn("TEAM_GAME_TIMING_UNVERIFIED",
                              result["thresholdStats"]["teamGameWindow"]
                              ["coverageGaps"])
                self.assertFalse(result["weekScheduleCoverage"]["available"])
                for week in result["weekCounts"]:
                    self.assertIsNone(week.get("scheduled"))
                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["windowGames"], 2)
                self.assertEqual(team["played"], 2)
                self.assertEqual(team["authoritativeSampleSize"], 1)
                self.assertEqual(team["unscorablePlayedAppearances"], 1)
                self.assertEqual(team["fpts"]["sampleSize"], 1)
                self.assertEqual(team["minutes"]["sampleSize"], 2)
                self.assertTrue(result["provisional"])
            finally:
                db.close()
        fallback = history_window.resolve_history_window(
            [_row("g1", "2026-12-01")], n=10, window="appearances",
            weights={"pts": 1.0}, cutoff_date="2026-12-04",
            as_of="2026-12-04T12:00:00+00:00", team_game_rows=None)
        team = fallback["teamGameWindow"]
        self.assertEqual(team["coverageReason"], "TEAM_GAMES_UNAVAILABLE")
        self.assertTrue(team["source"]["fallback"])
        self.assertTrue(team["provisional"])
        self.assertEqual(team["source"]["fallback"], fallback["provisional"])
        self.assertEqual(fallback["selectedGameIds"], ["g1"])
        self.assertEqual(fallback["selectedOutcomes"], {"g1": "played"})

    def test_later_correction_and_earlier_asof_history(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "asof.db")
            try:
                r1 = _row("g1", "2026-12-01")
                r2 = _row("g2", "2026-12-02", discipline=False)
                r2.pop("tf")
                _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                      _team_game("g2", "2026-12-02")],
                                 "2026-12-03T12:00:00+00:00")
                _save_appearances(db, [r1, r2],
                                  "2026-12-03T12:00:00+00:00")
                db.commit()
                old_snap = _snapshot(weights=WEIGHTS,
                                     issued="2026-12-04T12:00:00+00:00")
                old = service.player_history(
                    db, old_snap, "p1", 2, "appearances",
                    fpts_thresholds="20", minutes_thresholds="30")
                self.assertEqual(old["games"][0]["gameId"], "g2")
                self.assertEqual(old["games"][0]["scoreStatus"], "unavailable")
                self.assertIsNone(old["games"][0]["fpts"])
                self.assertEqual(old["summary"]["authoritativeScoreSampleSize"],
                                 1)
                old_json = json.dumps(old, sort_keys=True)

                corrected = _row("g2", "2026-12-02", pts=30)
                _save_appearances(db, [corrected],
                                  "2026-12-05T12:00:00+00:00")
                db.commit()
                old_again = service.player_history(
                    db, old_snap, "p1", 2, "appearances",
                    fpts_thresholds="20", minutes_thresholds="30")
                self.assertEqual(json.dumps(old_again, sort_keys=True),
                                 old_json)
                new_snap = _snapshot(weights=WEIGHTS,
                                     issued="2026-12-06T12:00:00+00:00")
                new = service.player_history(
                    db, new_snap, "p1", 2, "appearances",
                    fpts_thresholds="20", minutes_thresholds="30")
                self.assertEqual(new["games"][0]["gameId"], "g2")
                self.assertEqual(new["games"][0]["scoreStatus"], "authoritative")
                self.assertEqual(new["games"][0]["fpts"], 29.5)
                self.assertEqual(new["summary"]["authoritativeScoreSampleSize"],
                                 2)
                self.assertEqual(new["summary"]["fptsPer36"],
                                 round(36 * (23.5 + 29.5) / 65.0, 2))
                self.assertEqual(new["summary"]["unscorableAppearanceCount"], 0)
                # Re-reading the earlier snapshot after the correction remains
                # the same historical view; it never leaks the later revision.
                old_final = service.player_history(
                    db, old_snap, "p1", 2, "appearances",
                    fpts_thresholds="20", minutes_thresholds="30")
                self.assertEqual(json.dumps(old_final, sort_keys=True),
                                 old_json)
            finally:
                db.close()

    def test_pending_final_coverage_and_c09_completion_handoff(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "pending.db")
            try:
                game_id = "g_part"
                service._save_team_games(
                    db, [_team_game(game_id, "2026-12-01", "1")],
                    "2026-12-02T10:00:00+00:00")
                service._save_appearances(db, [{
                    "game": game_id, "player": "p1", "date": "2026-12-01",
                    "team": "1", "opponent": "2", "min": 30.0,
                    "status": "played", "pts": 24, "fgm": 8, "fga": 17,
                    "fg3m": 3, "fg3a": 8, "ftm": 5, "fta": 6, "oreb": 2,
                    "dreb": 6, "ast": 7, "stl": 2, "blk": 1, "tov": 3,
                    "pf": 2, "tf": 1, "ff": 1, "disciplineVerified": True,
                }, {
                    "game": game_id, "player": "p2", "date": "2026-12-01",
                    "team": "2", "opponent": "1", "min": 0,
                    "status": "unknown", "statusSource": "player_game_logs",
                }], "2026-12-02T10:00:00+00:00")
                archive_row = {
                    "game": game_id, "player": "p1", "date": "2026-12-01",
                    "team": "1", "opponent": "2", "min": 30.0,
                    "status": "played", "statusSource": "player_game_logs",
                    "statusRaw": "played", "pts": 24, "fgm": 8, "fga": 17,
                    "fg3m": 3, "fg3a": 8, "ftm": 5, "fta": 6, "oreb": 2,
                    "dreb": 6, "ast": 7, "stl": 2, "blk": 1, "tov": 3,
                    "pf": 2, "tf": 1, "ff": 1, "disciplineVerified": True,
                }
                fc.validate_archive_rows([archive_row])
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                fc.record_archive_success(
                    db, season=2027, rows=[archive_row], team_rows=[],
                    closing_evidence=[], now=t2,
                    available_partitions=["player_game_logs",
                                          "team_game_logs"],
                    required_partitions=["player_game_logs",
                                         "team_game_logs"],
                    missing_partitions=[])
                db.commit()
                cutoff = "2026-12-03T12:00:00+00:00"
                resolution = history_window.resolve_history_window(
                    [_row("g_part", "2026-12-01", player="p2", team="2")],
                    n=10, window="teamGames",
                    weights={"pts": 1.0}, cutoff_date="2026-12-03",
                    as_of=cutoff,
                    team_game_rows=[_team_game(game_id, "2026-12-01", "2")],
                    db=db, player_id="p2")
                entry = resolution["games"][0]
                self.assertNotEqual(entry["outcome"], "played")
                self.assertNotEqual(entry["outcome"], "verified_dnp")
                self.assertEqual(entry["outcome"], "missing_outcome")
                self.assertFalse(entry["played"])
                self.assertIsNone(entry["minutes"])
                self.assertIsNone(entry["fpts"])
                self.assertEqual(entry["participationStatus"],
                                 "pending_missing_unknown")
                self.assertEqual(entry["scoreStatus"], "pending_missing_unknown")
                self.assertEqual(entry["completionState"],
                                 "pending_player_coverage")
                self.assertFalse(entry["completionEligible"])
                self.assertTrue(entry["finalCoverage"]["verifiedFinal"])
                self.assertIn("PLAYER_COVERAGE_UNAVAILABLE",
                              entry["coverageGaps"])
                self.assertEqual(resolution["selectedGameIds"], [game_id])
                # The known-good player still has verified played evidence.
                p1_row = _row("g_part", "2026-12-01", player="p1", team="1")
                p1_resolution = history_window.resolve_history_window(
                    [p1_row], n=10, window="teamGames",
                    weights={"pts": 1.0}, cutoff_date="2026-12-03",
                    as_of=cutoff,
                    team_game_rows=[_team_game(game_id, "2026-12-01", "1")],
                    db=db, player_id="p1")
                self.assertEqual(p1_resolution["games"][0]["outcome"], "played")
                self.assertEqual(p1_resolution["games"][0]["fpts"], 24.0)
                self.assertEqual(
                    p1_resolution["games"][0]["completionState"], "complete")

                # C09 shared completion hook handshake: when
                # final_resolution.completion_check_at is available it is
                # consumed for stale/unavailable and revision-mismatch gating.
                snap = _snapshot(weights=WEIGHTS,
                                 issued="2026-12-04T12:00:00+00:00")
                stale = {
                    "contractVersion": "c09-final-completion-grading-1",
                    "checked": True, "present": True, "verifiedFinal": True,
                    "blocksScoring": False, "eligibleForGrading": False,
                    "blockKind": "unavailable", "completionState": "stale",
                    "reason": "verified_final_stale", "completionReason": None,
                    "finalKnownFrom": "2026-12-02T12:00:00+00:00",
                    "finalRevision": "final-rev",
                    "stateRevision": "state-rev", "coverageStatus": "stale",
                    "playerCoverage": {"available": True, "status": "played",
                                       "statusCanonical": "played"},
                    "legacy": False, "legacyAbsent": False,
                    "knownAtCutoff": True, "futureKnown": False,
                    "stale": True, "surfaceRevision": {},
                }
                with mock.patch.object(fr, "completion_check_at",
                                       return_value=stale, create=True):
                    stale_result = service.player_history(
                        db, snap, "p1", 2, "teamGames",
                        fpts_thresholds="20", minutes_thresholds="30")
                stale_game = stale_result["games"][0]
                self.assertEqual(stale_game["outcome"], "missing_outcome")
                self.assertIsNone(stale_game["minutes"])
                self.assertIsNone(stale_game["fpts"])
                self.assertEqual(stale_game["completionState"], "stale")
                self.assertEqual(stale_game["completionBlockKind"], "unavailable")
                self.assertFalse(stale_game["completionEligible"])
                self.assertEqual(stale_game["completionReason"],
                                 "verified_final_stale")
                self.assertEqual(
                    stale_game["finalCoverage"]["completionSource"],
                    "final_resolution.completion_check_at")
                self.assertIn("FINAL_COVERAGE_STALE",
                              stale_game["coverageGaps"])
                self.assertEqual(stale_result["thresholdStats"]
                                 ["appearanceWindow"]["sampleSize"], 0)

                mismatch = {
                    **stale, "eligibleForGrading": True, "blockKind": "none",
                    "completionState": "complete", "reason": None,
                    "coverageStatus": "complete", "stale": False,
                    "playerCoverage": {"available": True, "status": "played",
                                       "statusCanonical": "played"},
                    "finalKnownFrom": "2026-12-01T12:00:00+00:00",
                }
                with mock.patch.object(fr, "completion_check_at",
                                       return_value=mismatch, create=True):
                    mismatch_result = service.player_history(
                        db, snap, "p1", 2, "teamGames",
                        fpts_thresholds="20", minutes_thresholds="30")
                mismatch_game = mismatch_result["games"][0]
                self.assertEqual(mismatch_game["outcome"], "missing_outcome")
                self.assertFalse(mismatch_game["completionEligible"])
                self.assertEqual(mismatch_game["completionReason"],
                                 "coverage_appearance_revision_mismatch")
                self.assertEqual(mismatch_game["completionMismatch"]["reason"],
                                 "coverage_appearance_revision_mismatch")
                self.assertIn("COVERAGE_APPEARANCE_REVISION_MISMATCH",
                              mismatch_game["coverageGaps"])
                self.assertIsNone(mismatch_game["minutes"])
                self.assertIsNone(mismatch_game["fpts"])
            finally:
                db.close()

    def test_http_cli_service_last_n_team_games_share_identity_and_thresholds(self):
        with _tempdir() as tmp:
            db_path = Path(tmp) / "api.db"
            db = connect(db_path)
            try:
                weights = WEIGHTS
                pid = "900001"
                r2 = _row("g2", "2026-12-02", player=pid)
                r2.pop("tf")
                _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                      _team_game("g2", "2026-12-02"),
                                      _team_game("g3", "2026-12-03")],
                                 "2026-12-04T12:00:00+00:00")
                _save_appearances(db, [
                    _row("g1", "2026-12-01", player=pid),
                    r2,
                    _row("g3", "2026-12-03", player=pid),
                ], "2026-12-04T12:00:00+00:00")
                db.commit()
                snap = _snapshot(pid=pid, weights=weights, league="1",
                                 issued="2026-12-05T12:00:00+00:00")
                _insert_snapshot(db, snap)
                service_result = service.player_history(
                    db, snap, pid, 2, "appearances",
                    fpts_thresholds="20,25",
                    minutes_thresholds="30,32.5")
                self.assertEqual(service_result["selectedGameIds"],
                                 ["g3", "g2"])
                self.assertEqual(service_result["summary"]["appearances"], 2)
                self.assertEqual(
                    service_result["summary"]["authoritativeScoreSampleSize"], 1)
                self.assertEqual(
                    service_result["summary"]["unscorableAppearanceCount"], 1)
                team_service = service.player_history(
                    db, snap, pid, 2, "teamGames",
                    fpts_thresholds="20,25",
                    minutes_thresholds="30,32.5")
                self.assertEqual(team_service["selectedGameIds"], ["g3", "g2"])
                self.assertEqual(team_service["summary"]["appearances"], 2)
                self.assertEqual(team_service["thresholdStats"]
                                 ["teamGameWindow"]["fpts"]["sampleSize"], 1)
                self.assertEqual(team_service["thresholdStats"]
                                 ["teamGameWindow"]["minutes"]["sampleSize"], 2)
            finally:
                db.close()

            cli_main = __import__("fantasy_projections.__main__",
                                  fromlist=["cli"])
            for window, expected in (("appearances", service_result),
                                     ("teamGames", team_service)):
                buffer = io.StringIO()
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(db_path),
                        "player-history", "--league", "1", "--roster", "7",
                        "--player", pid, "--last-n", "2",
                        "--window", window,
                        "--as-of", "2026-12-05T12:00:00+00:00",
                        "--fpts-thresholds", "20,25",
                        "--minutes-thresholds", "30,32.5", "--json"]):
                    with redirect_stdout(buffer):
                        cli_main.cli()
                cli_result = json.loads(buffer.getvalue())
                self.assertEqual(cli_result["selectedGameIds"], ["g3", "g2"])
                self.assertEqual(cli_result["summary"], expected["summary"])
                self.assertEqual(cli_result["thresholdStats"],
                                 expected["thresholdStats"])
                self.assertEqual(cli_result["games"], expected["games"])

            server = ThreadingHTTPServer(
                ("127.0.0.1", 0), cli_main.handler(str(db_path)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = http.client.HTTPConnection(
                "127.0.0.1", server.server_port)
            try:
                for window, expected in (("appearances", service_result),
                                         ("teamGames", team_service)):
                    path = (
                        "/api/v1/leagues/1/players/" + pid + "/history"
                        "?rosterId=7&lastN=2&window=" + window +
                        "&asOf=2026-12-05T12%3A00%3A00%2B00%3A00"
                        "&fptsThresholds=20,25&minutesThresholds=30,32.5")
                    connection.request("GET", path)
                    response = connection.getresponse()
                    body = json.loads(response.read())
                    self.assertEqual(response.status, 200)
                    self.assertEqual(body["selectedGameIds"], ["g3", "g2"])
                    self.assertEqual(body["summary"], expected["summary"])
                    self.assertEqual(body["thresholdStats"],
                                     expected["thresholdStats"])
                    self.assertEqual(body["games"], expected["games"])
            finally:
                connection.close()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
