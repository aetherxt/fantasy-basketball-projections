"""Acceptance tests for the shared point-in-time history game window (A15)."""
from __future__ import annotations

import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from . import history_window, schedule, service
from .service import _save_appearances, _save_team_games, connect, pack

LEAGUE = "1411448359499075584"
ROSTER = "7"
MURRAY = "1627750"
REAL_ASOF = "2026-12-17T23:59:59+00:00"
MURRAY_TEAM_GAME_IDS_CHRONOLOGICAL = [
    "0022600283", "0022600054", "0022600072", "0022600308", "0022600313",
    "0022600328", "0022601211", "0022601223", "0022600347", "0022600367",
]
MURRAY_TEAM_GAME_IDS_NEWEST_FIRST = list(
    reversed(MURRAY_TEAM_GAME_IDS_CHRONOLOGICAL))
MURRAY_APPEARANCE_IDS_NEWEST_FIRST = [
    "0022600367", "0022600347", "0022601223", "0022601211", "0022600328",
    "0022600308", "0022600072", "0022600054", "0022600283", "0022600050",
]


def _tempdir():
    return tempfile.TemporaryDirectory(prefix="a15-")


def _baseline_db_path():
    for key in ("A15_BASELINE_DB", "FANTASY_PROJECTIONS_TEST_DB"):
        value = os.environ.get(key)
        if value and Path(value).is_file():
            return Path(value)
    candidate = Path(__file__).resolve().parents[1] / "data" / "player-projections.sqlite3"
    if candidate.is_file():
        return candidate
    return None


def _row(pid, game, day, team, *, minutes=30.0, pts=20, status="played",
         starter=True):
    played = status == "played"
    fgm = max(0, pts // 2) if played else 0
    ftm = max(0, pts - 2 * fgm) if played else 0
    return {
        "game": game, "date": day, "player": pid, "team": team,
        "opponent": "OPP", "min": minutes, "pts": pts if played else 0,
        "fgm": fgm, "fga": (fgm + 4) if played else 0,
        "fg3m": 0, "fg3a": 1 if played else 0,
        "ftm": ftm, "fta": ftm, "oreb": 1 if played else 0,
        "dreb": 4 if played else 0, "ast": 3 if played else 0,
        "stl": 1 if played else 0, "blk": 0,
        "tov": 2 if played else 0, "pf": 1 if played else 0,
        "tf": 0, "ff": 0,
        "status": status, "starter": starter, "disciplineVerified": True,
    }


def _team_game(game, day, team):
    return {"game": game, "date": day, "team": team, "pace": 99.0,
            "off_rating": 112.0, "def_rating": 110.0,
            "opp_tov_per100": 14.0, "opp_misses_per100": 44.0,
            "opp_fta_per100": 21.0}


def _snapshot(pid="p1", team="DEN", issued="2026-12-10T12:00:00+00:00",
              *, league="L", roster="7", season="2026", current_week=9,
              schedule_version=None, boundary_revision_id=None):
    value = {
        "schemaVersion": 1, "leagueId": league, "rosterId": roster,
        "issuedAt": issued, "currentWeek": current_week, "season": season,
        "scoringVersion": "s1", "scoringWeights": {"pts": 1.0},
        "scheduleWeeksByDate": {},
        "people": {pid: {"id": pid, "name": "Test Player", "team": team,
                         "nbaTeamId": team}},
        "forecasts": {pid: []}, "results": {pid: []},
        "roster": [{"playerId": pid}], "weekSchedule": {},
    }
    if schedule_version is not None:
        value["scheduleVersion"] = schedule_version
    if boundary_revision_id is not None:
        value["boundaryRevisionId"] = boundary_revision_id
    return value


class RealHistoryWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = _baseline_db_path()
        if source is None:
            raise unittest.SkipTest("baseline restored database not available")
        cls.tmp = _tempdir()
        cls.db_path = Path(cls.tmp.name) / "restored.sqlite3"
        shutil.copy2(source, cls.db_path)
        os.chmod(cls.db_path, 0o644)
        cls.db = connect(cls.db_path)
        cls.value = service.snapshot(cls.db, LEAGUE, ROSTER, REAL_ASOF)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "db"):
            cls.db.close()
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_murray_real_snapshot_shared_window_and_denominators(self):
        result = service.player_history(
            self.db, self.value, MURRAY, 10, "teamGames",
            fpts_thresholds="20,22.5,25,30", minutes_thresholds="25,30")
        games = result["games"]
        self.assertEqual([row["gameId"] for row in games],
                         MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
        missing = next(row for row in games if row["gameId"] == "0022600313")
        self.assertEqual(missing["outcome"], "missing_final")
        self.assertEqual(missing["status"], "missing_final")
        self.assertIsNone(missing["minutes"])
        self.assertIsNone(missing["fpts"])
        self.assertIsNone(missing["boxScore"])
        self.assertFalse(missing["played"])
        self.assertEqual(sum(1 for row in games if row["outcome"] == "played"), 9)

        summary = result["summary"]
        self.assertEqual(summary["games"], 10)
        self.assertEqual(summary["appearances"], 9)
        self.assertEqual(summary["playedZeroAppearances"], 0)
        self.assertEqual(summary["windowCounts"], {
            "played": 9, "verifiedDnp": 0, "missingFinal": 1,
            "missingOutcome": 0, "unknownTeamMembership": 0})
        self.assertEqual(summary["denominators"], {
            "selectedGames": 10,
            "playedAppearances": 9,
            "playedZeroAppearances": 0,
            "verifiedKnownOutcomeTeamGames": 9,
            "playedAppearancesInTeamGameWindow": 9,
            "teamGamesInWindow": 10,
        })
        self.assertEqual(summary["selectedWindow"], "teamGames")
        self.assertEqual(summary["selectedGameIds"],
                         MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
        self.assertEqual(summary["selectedGameIdsChronological"],
                         MURRAY_TEAM_GAME_IDS_CHRONOLOGICAL)
        self.assertEqual(result["selectedGameIds"],
                         MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
        self.assertEqual(result["historyWindow"]["selectedGameIds"],
                         MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
        self.assertEqual(result["asOf"], self.value["issuedAt"])
        self.assertEqual(result["cutoffDate"], "2026-12-17")
        self.assertTrue(result["provisional"])
        source = result["historySource"]
        self.assertEqual(source["teamGameRows"], "revision_store.TeamGameResolver")
        self.assertFalse(source["schedule"]["available"])
        self.assertEqual(source["teamGameCoverage"]["legacyBlankCount"], 3224)
        self.assertIsNone(source["teamGameCoverage"]["knownFromRange"])
        self.assertTrue(result["historyWindow"]["provisional"])
        self.assertEqual(result["unknownCounts"], {
            "missingFinal": 1, "missingOutcome": 0,
            "unknownTeamMembership": 0})

        thresholds = result["thresholdStats"]
        appearance = thresholds["appearanceWindow"]
        self.assertEqual(appearance["sampleSize"], 10)
        self.assertEqual(appearance["selectedGameIds"],
                         MURRAY_APPEARANCE_IDS_NEWEST_FIRST)
        self.assertIn("0022600050", appearance["selectedGameIds"])
        team = thresholds["teamGameWindow"]
        self.assertTrue(team["available"])
        self.assertEqual(team["windowGames"], 10)
        self.assertEqual(team["verifiedTeamGames"], 10)
        self.assertEqual(team["membershipVerifiedGames"], 10)
        self.assertEqual(team["sampleSize"], 9)
        self.assertEqual(team["appearanceSampleSize"], 9)
        self.assertEqual(team["played"], 9)
        self.assertEqual(team["verifiedDnp"], 0)
        self.assertEqual(team["missingFinal"], 1)
        self.assertEqual(team["missingOutcome"], 0)
        self.assertEqual(team["unknownTeamMembership"], 0)
        self.assertEqual(team["coverage"], "partial")
        self.assertEqual(team["coverageReason"], "MISSING_FINAL")
        self.assertEqual(team["selectedGameIds"],
                         MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
        self.assertEqual(team["selectedGameIdsChronological"],
                         MURRAY_TEAM_GAME_IDS_CHRONOLOGICAL)
        self.assertEqual(team["gameOutcomes"]["0022600313"], "missing_final")
        self.assertEqual(team["unknownCounts"], {
            "missingFinal": 1, "missingOutcome": 0,
            "unknownTeamMembership": 0})
        self.assertEqual(thresholds["outcomes"], {
            "played": 9, "verifiedDnp": 0, "missingFinal": 1,
            "missingOutcome": 0, "unknownTeamMembership": 0,
            "appearanceDenominator": 9, "teamGameDenominator": 9,
            "source": "verified_team_game_window"})
        self.assertEqual(thresholds["coverage"], "partial")
        self.assertIn("TEAM_GAMES:MISSING_FINAL", thresholds["coverageReasons"])
        self.assertEqual(thresholds["selectedGameIds"],
                         MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
        self.assertEqual(team["authoritativeSampleSize"], 4)
        self.assertEqual(team["provisionalSampleSize"], 5)
        self.assertEqual(team["minutesSampleSize"], 9)
        self.assertEqual(team["scoreCoverage"], "partial")
        self.assertEqual(team["scoreCoverageReason"],
                         "SOME_PLAYED_APPEARANCES_NOT_AUTHORITATIVE")
        for entry in team["fpts"]["thresholds"]:
            self.assertEqual(entry["sampleSize"], 4)
            self.assertEqual(entry["appearanceSampleSize"], 9)
            self.assertEqual(entry["attendanceSampleSize"], 9)
            self.assertEqual(entry["teamGameSampleSize"], 9)
            self.assertEqual(entry["provisionalSampleSize"], 5)
        for entry in team["provisionalFpts"]["thresholds"]:
            self.assertEqual(entry["sampleSize"], 5)
            self.assertEqual(entry["attendanceSampleSize"], 9)
        for entry in team["minutes"]["thresholds"]:
            self.assertEqual(entry["sampleSize"], 9)
        self.assertEqual(thresholds["asOf"], self.value["issuedAt"])
        self.assertEqual(thresholds["cutoffDate"], "2026-12-17")
        self.assertEqual(result["weeklyHighs"]["historyScope"],
                         "wider_all_cutoff_played_appearances")
        self.assertEqual(result["weeklyHighs"]["asOf"], self.value["issuedAt"])
        self.assertEqual(result["weeklyHighs"]["cutoffDate"], "2026-12-17")
        self.assertEqual(result["roleComparison"]["historyScope"],
                         "wider_all_cutoff_played_appearances")
        self.assertEqual(result["roleComparison"]["asOf"], self.value["issuedAt"])
        self.assertEqual(result["roleComparison"]["cutoffDate"], "2026-12-17")

        # The appearance window stays a distinct last-N played-appearance list.
        appearances = service.player_history(
            self.db, self.value, MURRAY, 10, "appearances")
        self.assertEqual([row["gameId"] for row in appearances["games"]],
                         MURRAY_APPEARANCE_IDS_NEWEST_FIRST)
        self.assertEqual(appearances["summary"]["games"], 10)
        self.assertEqual(appearances["summary"]["appearances"], 10)
        self.assertEqual(
            appearances["thresholdStats"]["appearanceWindow"]["selectedGameIds"],
            MURRAY_APPEARANCE_IDS_NEWEST_FIRST)
        self.assertEqual(
            appearances["thresholdStats"]["teamGameWindow"]["selectedGameIds"],
            MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
        self.assertEqual(
            appearances["thresholdStats"]["teamGameWindow"]["appearanceSampleSize"],
            9)
        self.assertEqual(
            appearances["thresholdStats"]["teamGameWindow"]["missingFinal"], 1)
        appearances_with_thresholds = service.player_history(
            self.db, self.value, MURRAY, 10, "appearances",
            fpts_thresholds="20,22.5,25,30", minutes_thresholds="25,30")
        self.assertEqual(
            appearances_with_thresholds["thresholdStats"]["teamGameWindow"],
            team)

    def test_http_cli_history_and_week_count_links(self):
        cli_main = __import__("fantasy_projections.__main__", fromlist=["cli"])
        buffer = io.StringIO()
        with mock.patch.object(sys, "argv", [
                "fantasy_projections", "--db", str(self.db_path),
                "player-history", "--league", LEAGUE, "--roster", ROSTER,
                "--player", MURRAY, "--last-n", "10", "--window", "teamGames",
                "--as-of", REAL_ASOF, "--fpts-thresholds", "20,22.5,25,30",
                "--minutes-thresholds", "25,30", "--json"]):
            with redirect_stdout(buffer):
                cli_main.cli()
        cli_result = json.loads(buffer.getvalue())
        self.assertEqual(cli_result["selectedGameIds"],
                         MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
        self.assertEqual(cli_result["summary"]["games"], 10)
        self.assertEqual(cli_result["summary"]["appearances"], 9)
        self.assertEqual(
            cli_result["thresholdStats"]["teamGameWindow"]["appearanceSampleSize"],
            9)
        self.assertEqual(
            cli_result["thresholdStats"]["teamGameWindow"]["coverage"], "partial")
        self.assertIn("TEAM_GAMES:MISSING_FINAL",
                      cli_result["thresholdStats"]["coverageReasons"])
        self.assertEqual(cli_result["historyWindow"]["asOf"],
                         self.value["issuedAt"])
        self.assertEqual(cli_result["historyWindow"]["cutoffDate"],
                         "2026-12-17")

        lookup = io.StringIO()
        with mock.patch.object(sys, "argv", [
                "fantasy_projections", "--db", str(self.db_path),
                "player-lookup", "--league", LEAGUE, "--roster", ROSTER,
                "--player", MURRAY, "--as-of", REAL_ASOF, "--json"]):
            with redirect_stdout(lookup):
                cli_main.cli()
        cli_lookup = json.loads(lookup.getvalue())
        self.assertEqual(cli_lookup["weekCounts"], cli_result["weekCounts"])
        self.assertEqual(cli_lookup["weekScheduleCoverage"],
                         cli_result["weekScheduleCoverage"])

        projections = io.StringIO()
        with mock.patch.object(sys, "argv", [
                "fantasy_projections", "--db", str(self.db_path),
                "projections", "--league", LEAGUE, "--roster", ROSTER,
                "--as-of", REAL_ASOF, "--json"]):
            with redirect_stdout(projections):
                cli_main.cli()
        cli_roster = json.loads(projections.getvalue())
        roster_murray = next(
            row for row in cli_roster["players"]
            if row.get("playerId") == MURRAY)
        self.assertEqual(roster_murray["weekCounts"], cli_result["weekCounts"])
        self.assertEqual(roster_murray["weekScheduleCoverage"],
                         cli_result["weekScheduleCoverage"])

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), cli_main.handler(str(self.db_path)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.server_port)
        try:
            path = (
                f"/api/v1/leagues/{LEAGUE}/players/{MURRAY}/history"
                f"?rosterId={ROSTER}&lastN=10&window=teamGames"
                f"&asOf={REAL_ASOF.replace('+', '%2B')}"
                "&fptsThresholds=20,22.5,25,30&minutesThresholds=25,30")
            connection.request("GET", path)
            response = connection.getresponse()
            http_history = json.loads(response.read())
            self.assertEqual(response.status, 200)
            self.assertEqual(http_history["selectedGameIds"],
                             MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
            self.assertEqual(http_history["summary"], cli_result["summary"])
            self.assertEqual(http_history["thresholdStats"],
                             cli_result["thresholdStats"])
            self.assertEqual(http_history["historyWindow"],
                             cli_result["historyWindow"])
            connection.request(
                "GET",
                f"/api/v1/leagues/{LEAGUE}/players/{MURRAY}/history"
                f"?rosterId={ROSTER}&lastN=10&window=appearances"
                f"&asOf={REAL_ASOF.replace('+', '%2B')}")
            response = connection.getresponse()
            http_appearances = json.loads(response.read())
            self.assertEqual(response.status, 200)
            self.assertEqual(http_appearances["summary"]["appearances"], 10)
            self.assertEqual(
                http_appearances["thresholdStats"]["teamGameWindow"]
                ["selectedGameIds"], MURRAY_TEAM_GAME_IDS_NEWEST_FIRST)
            self.assertEqual(http_appearances["weekCounts"],
                             http_history["weekCounts"])
        finally:
            connection.close()
            server.shutdown()
            server.server_close()


class SyntheticHistoryWindowTest(unittest.TestCase):
    def test_dnp_missing_outcome_played_zero_and_distinct_windows(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "dnp-missing.db")
            try:
                team_games = [
                    _team_game("g0", "2026-11-30", "DEN"),
                    _team_game("g1", "2026-12-01", "DEN"),
                    _team_game("g2", "2026-12-02", "DEN"),
                    _team_game("g3", "2026-12-03", "DEN"),
                    _team_game("g4", "2026-12-04", "DEN"),
                    _team_game("g5", "2026-12-05", "DEN"),
                ]
                _save_team_games(db, team_games, "2026-12-09T12:00:00+00:00")
                rows = [
                    _row("p1", "g0", "2026-11-30", "DEN", minutes=31, pts=14),
                    _row("p1", "g1", "2026-12-01", "DEN", minutes=30, pts=25),
                    _row("p1", "g2", "2026-12-02", "DEN", minutes=28, pts=0),
                    {"game": "g3", "date": "2026-12-03", "player": "p1",
                     "team": "DEN", "min": 0, "status": "dnp",
                     "reason": "coach decision"},
                    {"game": "g4", "date": "2026-12-04", "player": "p1",
                     "team": "DEN", "min": 0, "status": "played"},
                ]
                _save_appearances(db, rows, "2026-12-09T12:00:00+00:00")
                db.commit()
                snapshot = _snapshot()
                result = service.player_history(
                    db, snapshot, "p1", 5, "teamGames",
                    fpts_thresholds="1,20,25", minutes_thresholds="28,30")
                games = {row["gameId"]: row for row in result["games"]}
                self.assertEqual(
                    [row["gameId"] for row in result["games"]],
                    ["g5", "g4", "g3", "g2", "g1"])
                self.assertNotIn("g0", games)
                self.assertEqual(games["g5"]["outcome"], "missing_final")
                self.assertIsNone(games["g5"]["minutes"])
                self.assertIsNone(games["g5"]["fpts"])
                self.assertEqual(games["g4"]["outcome"], "missing_outcome")
                self.assertIsNone(games["g4"]["minutes"])
                self.assertIsNone(games["g4"]["fpts"])
                self.assertEqual(games["g3"]["outcome"], "verified_dnp")
                self.assertEqual(games["g3"]["status"], "dnp")
                self.assertIsNone(games["g3"]["minutes"])
                self.assertIsNone(games["g3"]["fpts"])
                self.assertEqual(games["g2"]["outcome"], "played")
                self.assertEqual(games["g2"]["fpts"], 0.0)
                self.assertEqual(games["g2"]["minutes"], 28.0)
                self.assertIsNotNone(games["g2"]["boxScore"])
                self.assertEqual(games["g1"]["fpts"], 25.0)

                summary = result["summary"]
                self.assertEqual(summary["games"], 5)
                self.assertEqual(summary["appearances"], 2)
                self.assertEqual(summary["totalMinutes"], 58.0)
                self.assertEqual(summary["playedZeroAppearances"], 1)
                self.assertEqual(summary["windowCounts"], {
                    "played": 2, "verifiedDnp": 1, "missingFinal": 1,
                    "missingOutcome": 1, "unknownTeamMembership": 0})
                self.assertEqual(summary["denominators"], {
                    "selectedGames": 5,
                    "playedAppearances": 2,
                    "playedZeroAppearances": 1,
                    "verifiedKnownOutcomeTeamGames": 3,
                    "playedAppearancesInTeamGameWindow": 2,
                    "teamGamesInWindow": 5,
                })
                self.assertEqual(summary["selectedGameIds"],
                                 ["g5", "g4", "g3", "g2", "g1"])

                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["windowGames"], 5)
                self.assertEqual(team["sampleSize"], 3)
                self.assertEqual(team["appearanceSampleSize"], 2)
                self.assertEqual(team["played"], 2)
                self.assertEqual(team["playedZero"], 1)
                self.assertEqual(team["verifiedDnp"], 1)
                self.assertEqual(team["missingFinal"], 1)
                self.assertEqual(team["missingOutcome"], 1)
                self.assertEqual(team["unknownTeamMembership"], 0)
                self.assertEqual(team["coverage"], "partial")
                self.assertEqual(team["coverageReason"],
                                 "MISSING_FINAL,MISSING_OUTCOME")
                thresholds = {
                    entry["threshold"]: entry
                    for entry in team["fpts"]["thresholds"]
                }
                self.assertEqual(thresholds[1.0]["hits"], 1)
                # FPTS rate denominator is valid authoritative scored rows: the
                # verified DNP is excluded and reported separately, never
                # counted as a zero score.
                self.assertEqual(thresholds[1.0]["sampleSize"], 2)
                self.assertAlmostEqual(thresholds[1.0]["rate"], 0.5, places=5)
                self.assertAlmostEqual(thresholds[1.0]["teamGameRate"], 0.5,
                                       places=5)
                self.assertAlmostEqual(thresholds[1.0]["appearanceRate"], 0.5)
                self.assertEqual(thresholds[1.0]["attendanceSampleSize"], 2)
                self.assertEqual(thresholds[1.0]["teamGameSampleSize"], 3)
                self.assertEqual(thresholds[1.0]["verifiedDnpSampleSize"], 1)
                self.assertEqual(thresholds[1.0]["excludedVerifiedDnp"], 1)
                self.assertEqual(thresholds[20.0]["hits"], 1)
                self.assertEqual(thresholds[25.0]["hits"], 1)
                minute_entries = {
                    entry["threshold"]: entry
                    for entry in team["minutes"]["thresholds"]
                }
                self.assertEqual(minute_entries[28.0]["hits"], 2)
                self.assertEqual(minute_entries[28.0]["sampleSize"], 2)
                self.assertAlmostEqual(
                    minute_entries[28.0]["teamGameRate"], 1.0, places=5)
                self.assertAlmostEqual(
                    minute_entries[28.0]["appearanceRate"], 1.0)
                self.assertEqual(result["thresholdStats"]["outcomes"], {
                    "played": 2, "verifiedDnp": 1, "missingFinal": 1,
                    "missingOutcome": 1, "unknownTeamMembership": 0,
                    "appearanceDenominator": 2, "teamGameDenominator": 3,
                    "source": "verified_team_game_window"})

                # Appearance window keeps all last-5 verified played rows (g0
                # included) and excludes DNP/missing rows.
                appearance = result["thresholdStats"]["appearanceWindow"]
                self.assertEqual(appearance["sampleSize"], 3)
                self.assertEqual(appearance["selectedGameIds"],
                                 ["g2", "g1", "g0"])

                second = service.player_history(
                    db, snapshot, "p1", 5, "appearances",
                    fpts_thresholds="1,20,25", minutes_thresholds="28,30")
                self.assertEqual([row["gameId"] for row in second["games"]],
                                 ["g2", "g1", "g0"])
                self.assertEqual(second["summary"]["games"], 3)
                self.assertEqual(second["summary"]["appearances"], 3)
                self.assertEqual(second["summary"]["selectedGameIds"],
                                 ["g2", "g1", "g0"])
                self.assertEqual(
                    second["thresholdStats"]["teamGameWindow"],
                    team)
            finally:
                db.close()

    def test_zero_appearances_and_dnp_only_never_score_missing_zero(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "zero.db")
            try:
                _save_team_games(db, [
                    _team_game("m1", "2026-12-01", "DEN"),
                    _team_game("m2", "2026-12-02", "DEN"),
                ], "2026-12-09T12:00:00+00:00")
                db.commit()
                zero = service.player_history(
                    db, _snapshot(), "p1", 10, "teamGames")
                self.assertEqual(
                    [row["outcome"] for row in zero["games"]],
                    ["missing_final", "missing_final"])
                self.assertTrue(all(row["minutes"] is None
                                    and row["fpts"] is None
                                    for row in zero["games"]))
                self.assertEqual(zero["summary"]["games"], 2)
                self.assertEqual(zero["summary"]["appearances"], 0)
                self.assertEqual(zero["summary"]["totalMinutes"], 0)
                self.assertIsNone(zero["summary"]["fpts"])
                self.assertIsNone(zero["summary"]["fptsPer36"])
                self.assertEqual(zero["summary"]["playedZeroAppearances"], 0)
                team = zero["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["windowGames"], 2)
                self.assertEqual(team["sampleSize"], 0)
                self.assertEqual(team["appearanceSampleSize"], 0)
                self.assertEqual(team["missingFinal"], 2)
                self.assertEqual(team["coverage"], "unavailable")
                self.assertEqual(team["coverageReason"], "MISSING_FINALS_ONLY")
                self.assertEqual(zero["thresholdStats"]["appearanceWindow"]
                                 ["sampleSize"], 0)
                self.assertEqual(zero["thresholdStats"]["outcomes"], {
                    "played": 0, "verifiedDnp": 0, "missingFinal": 2,
                    "missingOutcome": 0, "unknownTeamMembership": 0,
                    "appearanceDenominator": 0, "teamGameDenominator": 0,
                    "source": "verified_team_game_window"})
                self.assertEqual(zero["thresholdStats"]["coverage"], "empty")
                for entry in team["fpts"]["thresholds"]:
                    self.assertFalse(entry["available"])
                    self.assertEqual(entry["hits"], 0)
                    self.assertIsNone(entry["rate"])

                # Documented DNP only: known team-game outcome denominator 1,
                # played appearance denominator 0, never scored as zero.
                _save_appearances(db, [{
                    "game": "m2", "date": "2026-12-02", "player": "p1",
                    "team": "DEN", "min": 0, "status": "dnp",
                }], "2026-12-09T12:00:00+00:00")
                db.commit()
                dnp = service.player_history(
                    db, _snapshot(), "p1", 10, "teamGames")
                games = {row["gameId"]: row for row in dnp["games"]}
                self.assertEqual(games["m2"]["outcome"], "verified_dnp")
                self.assertIsNone(games["m2"]["minutes"])
                self.assertIsNone(games["m2"]["fpts"])
                self.assertEqual(games["m1"]["outcome"], "missing_final")
                team = dnp["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["sampleSize"], 1)
                self.assertEqual(team["appearanceSampleSize"], 0)
                self.assertEqual(team["verifiedDnp"], 1)
                self.assertEqual(team["playedZero"], 0)
                entry = team["fpts"]["thresholds"][0]
                self.assertEqual(entry["hits"], 0)
                # A verified DNP is excluded from the FPTS denominator; it is
                # not scored as a zero.  The team-game outcome denominator
                # still reports the DNP.
                self.assertEqual(entry["sampleSize"], 0)
                self.assertIsNone(entry["rate"])
                self.assertFalse(entry["available"])
                self.assertFalse(entry["appearanceAvailable"])
                self.assertIsNone(entry["appearanceRate"])
                self.assertEqual(entry["teamGameSampleSize"], 1)
                self.assertEqual(entry["verifiedDnpSampleSize"], 1)
                self.assertEqual(entry["excludedVerifiedDnp"], 1)
                self.assertEqual(entry["attendanceSampleSize"], 0)
                self.assertEqual(
                    dnp["thresholdStats"]["outcomes"]["teamGameDenominator"], 1)
                self.assertEqual(
                    dnp["thresholdStats"]["outcomes"]["appearanceDenominator"], 0)
            finally:
                db.close()

    def test_trade_prior_season_former_team_excluded(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "trade.db")
            try:
                team_games = [
                    _team_game("old1", "2025-11-01", "DEN"),
                    _team_game("d1", "2026-12-01", "DEN"),
                    _team_game("d2", "2026-12-02", "DEN"),
                    _team_game("d3", "2026-12-03", "DEN"),
                    _team_game("d4", "2026-12-04", "DEN"),
                    _team_game("l5", "2026-12-05", "LAL"),
                    _team_game("l6", "2026-12-06", "LAL"),
                ]
                _save_team_games(db, team_games, "2026-12-09T12:00:00+00:00")
                rows = [
                    _row("1001", "old1", "2025-11-01", "DEN"),
                    _row("1001", "d1", "2026-12-01", "DEN"),
                    _row("1001", "d2", "2026-12-02", "DEN"),
                    _row("1001", "d3", "2026-12-03", "DEN"),
                    _row("1001", "l5", "2026-12-05", "LAL"),
                    _row("1001", "l6", "2026-12-06", "LAL"),
                ]
                _save_appearances(db, rows, "2026-12-09T12:00:00+00:00")
                service.add_role_event(
                    db, player="1001", event_type="trade",
                    effective_date="2026-12-04",
                    known_from="2026-12-03T12:00:00+00:00",
                    team="LAL", note="trade DEN to LAL")
                db.commit()
                snapshot = _snapshot(pid="1001", team="DEN")
                result = service.player_history(
                    db, snapshot, "1001", 10, "teamGames")
                selected = [row["gameId"] for row in result["games"]]
                self.assertNotIn("d4", selected)
                self.assertIn("old1", selected)
                self.assertIn("l5", selected)
                self.assertIn("l6", selected)
                self.assertEqual(
                    result["selectedGameIdsChronological"],
                    ["old1", "d1", "d2", "d3", "l5", "l6"])
                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["windowGames"], 6)
                self.assertEqual(team["played"], 6)
                excluded = {item["gameId"]: item
                            for item in team["excludedGames"]}
                self.assertEqual(excluded["d4"]["reason"], "NOT_PLAYER_TEAM")
                self.assertEqual(team["excludedCounts"],
                                 {"NOT_PLAYER_TEAM": 1})
                self.assertEqual(result["summary"]["appearances"], 6)

                # Prior-season history remains available and team spell aware.
                prior = service.player_history(
                    db, snapshot, "1001", 1, "teamGames")
                self.assertEqual([row["gameId"] for row in prior["games"]],
                                 ["l6"])
                self.assertEqual(
                    prior["thresholdStats"]["teamGameWindow"]["played"], 1)
            finally:
                db.close()

    def test_trade_gap_missing_membership_is_unknown(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "trade-gap.db")
            try:
                _save_team_games(db, [
                    _team_game("g1", "2026-12-01", "DEN"),
                    _team_game("g2", "2026-12-02", "DEN"),
                    _team_game("g3", "2026-12-03", "DEN"),
                    _team_game("g4", "2026-12-05", "LAL"),
                ], "2026-12-09T12:00:00+00:00")
                _save_appearances(db, [
                    _row("p1", "g1", "2026-12-01", "DEN"),
                    _row("p1", "g2", "2026-12-02", "DEN"),
                    _row("p1", "g4", "2026-12-05", "LAL"),
                ], "2026-12-09T12:00:00+00:00")
                db.commit()
                result = service.player_history(
                    db, _snapshot(), "p1", 10, "teamGames")
                games = {row["gameId"]: row for row in result["games"]}
                self.assertEqual(games["g3"]["outcome"],
                                 "unknown_team_membership")
                self.assertIsNone(games["g3"]["minutes"])
                self.assertIsNone(games["g3"]["fpts"])
                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["unknownTeamMembership"], 1)
                self.assertEqual(team["played"], 3)
                self.assertEqual(team["windowGames"], 4)
                self.assertEqual(team["sampleSize"], 3)
                self.assertIn("UNKNOWN_TEAM_MEMBERSHIP",
                              team["coverageReason"])
            finally:
                db.close()

    def test_postponed_game_excluded_and_true_one_game_week(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "postponed.db")
            try:
                raw_schedule = {
                    "season": "2026",
                    "teams": {"DEN": "DEN", "LAL": "LAL"},
                    "games": [
                        {"gameId": "p1", "week": 9, "date": "2026-12-01",
                         "tipoff": "2026-12-01T18:00:00+00:00",
                         "verifiedTipoff": "2026-12-01T18:00:00+00:00",
                         "status": 3, "homeTeamId": "DEN",
                         "awayTeamId": "LAL"},
                        {"gameId": "p2", "week": 9, "date": "2026-12-02",
                         "tipoff": "2026-12-02T18:00:00+00:00",
                         "status": 1, "postponedStatus": "P",
                         "homeTeamId": "DEN", "awayTeamId": "LAL"},
                        {"gameId": "p3", "week": 9, "date": "2026-12-03",
                         "tipoff": "2026-12-03T18:00:00+00:00",
                         "verifiedTipoff": "2026-12-03T18:00:00+00:00",
                         "status": 3, "homeTeamId": "DEN",
                         "awayTeamId": "LAL"},
                        {"gameId": "p4", "week": 9, "date": "2026-12-04",
                         "tipoff": "2026-12-04T18:00:00+00:00",
                         "status": 1, "homeTeamId": "DEN",
                         "awayTeamId": "LAL"},
                    ],
                }
                stored = schedule.store_schedule_revision(
                    db, raw_schedule, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00+00:00", season="2026")
                boundary = schedule.import_boundaries(
                    db, league="L", season="2026",
                    known_from="2026-12-01T00:00:00+00:00",
                    source="sleeper_matchup_calendar", verified=True,
                    boundaries=[{"week": 9,
                                 "startAt": "2026-12-01T05:00:00+00:00",
                                 "endAt": "2026-12-08T05:00:00+00:00"}])
                _save_team_games(db, [
                    _team_game("p1", "2026-12-01", "DEN"),
                    _team_game("p2", "2026-12-02", "DEN"),
                    _team_game("p3", "2026-12-03", "DEN"),
                    _team_game("p4", "2026-12-04", "DEN"),
                ], "2026-12-04T06:00:00+00:00")
                _save_appearances(db, [
                    _row("p1", "p1", "2026-12-01", "DEN"),
                    _row("p1", "p3", "2026-12-03", "DEN"),
                ], "2026-12-04T06:00:00+00:00")
                db.commit()
                snapshot = _snapshot(
                    issued="2026-12-04T12:00:00+00:00",
                    schedule_version=stored["revisionId"],
                    boundary_revision_id=boundary["revisionId"])
                result = service.player_history(
                    db, snapshot, "p1", 10, "teamGames")
                self.assertEqual(
                    [row["gameId"] for row in result["games"]],
                    ["p3", "p1"])
                team = result["thresholdStats"]["teamGameWindow"]
                excluded = {item["gameId"]: item
                            for item in team["excludedGames"]}
                self.assertEqual(excluded["p2"]["reason"], "POSTPONED")
                self.assertEqual(excluded["p4"]["reason"], "FUTURE")
                self.assertEqual(team["excludedCounts"],
                                 {"FUTURE": 1, "POSTPONED": 1})
                self.assertIn("POSTPONED_GAMES_EXCLUDED",
                              team["coverageGaps"])
                self.assertIn("NON_COMPLETED_GAMES_EXCLUDED",
                              team["coverageGaps"])
                self.assertTrue(team["source"]["schedule"]["available"])
                self.assertEqual(
                    team["source"]["schedule"]["boundaryRevisionId"],
                    boundary["revisionId"])
                self.assertTrue(team["source"]["schedule"]["boundaryVerified"])
                self.assertTrue(all(
                    entry["timingVerified"] and entry["membershipVerified"]
                    and entry["provisional"] is False
                    for entry in result["games"]
                    if entry["gameId"] in ("p1", "p3")))
            finally:
                db.close()

        with _tempdir() as tmp:
            db = connect(Path(tmp) / "one-game-week.db")
            try:
                raw_schedule = {
                    "season": "2026",
                    "teams": {"DEN": "DEN", "LAL": "LAL"},
                    "games": [
                        {"gameId": "w91", "week": 9, "date": "2026-12-02",
                         "tipoff": "2026-12-02T18:00:00+00:00",
                         "verifiedTipoff": "2026-12-02T18:00:00+00:00",
                         "status": 3, "homeTeamId": "DEN",
                         "awayTeamId": "LAL"},
                    ],
                }
                stored = schedule.store_schedule_revision(
                    db, raw_schedule, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00+00:00", season="2026")
                boundary = schedule.import_boundaries(
                    db, league="L", season="2026",
                    known_from="2026-12-01T00:00:00+00:00",
                    source="sleeper_matchup_calendar", verified=True,
                    boundaries=[{"week": 9,
                                 "startAt": "2026-12-01T05:00:00+00:00",
                                 "endAt": "2026-12-08T05:00:00+00:00"}])
                _save_team_games(db, [
                    _team_game("w91", "2026-12-02", "DEN")],
                    "2026-12-03T12:00:00+00:00")
                _save_appearances(db, [
                    _row("p1", "w91", "2026-12-02", "DEN")],
                    "2026-12-03T12:00:00+00:00")
                db.commit()
                snapshot = _snapshot(
                    issued="2026-12-04T12:00:00+00:00",
                    current_week=10,
                    schedule_version=stored["revisionId"],
                    boundary_revision_id=boundary["revisionId"])
                result = service.player_history(
                    db, snapshot, "p1", 10, "teamGames")
                week = next(row for row in result["weekCounts"]
                            if str(row["week"]) == "9")
                self.assertEqual(week["scheduled"], 1)
                self.assertTrue(week["teamScheduledOneGame"])
                self.assertEqual(week["completed"], 1)
                self.assertEqual(week["played"], 1)
                high = next(row for row in result["weeklyHighs"]["highs"]
                            if str(row["week"]) == "9")
                self.assertEqual(high["high"], 20.0)
                self.assertTrue(high["tentative"])
                self.assertEqual(high["qualifyingGames"], 1)
                self.assertTrue(high["teamScheduledOneGame"])
                self.assertEqual(result["selectedGameIds"], ["w91"])
                self.assertEqual(result["summary"]["games"], 1)
                self.assertEqual(result["summary"]["appearances"], 1)
                self.assertEqual(
                    result["thresholdStats"]["teamGameWindow"]["windowGames"], 1)
                self.assertEqual(
                    result["thresholdStats"]["teamGameWindow"]["sampleSize"], 1)
                view = service.player_view(snapshot, "p1", db=db)
                self.assertEqual(view["weekCounts"], result["weekCounts"])
                self.assertEqual(view["weekScheduleCoverage"],
                                 result["weekScheduleCoverage"])
            finally:
                db.close()

    def test_same_day_order_stable_and_missing_not_replaced_by_older(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "same-day.db")
            try:
                team_games = [
                    _team_game("g0", "2026-12-01", "DEN"),
                    _team_game("gB", "2026-12-05", "DEN"),
                    _team_game("gA", "2026-12-05", "DEN"),
                ]
                _save_team_games(db, team_games, "2026-12-09T12:00:00+00:00")
                _save_appearances(db, [
                    _row("p1", "g0", "2026-12-01", "DEN"),
                    _row("p1", "gB", "2026-12-05", "DEN"),
                ], "2026-12-09T12:00:00+00:00")
                db.commit()
                result = service.player_history(
                    db, _snapshot(), "p1", 2, "teamGames")
                self.assertEqual(result["selectedGameIdsChronological"],
                                 ["gA", "gB"])
                self.assertEqual(result["selectedGameIds"], ["gB", "gA"])
                self.assertEqual([row["gameId"] for row in result["games"]],
                                 ["gB", "gA"])
                self.assertEqual(result["summary"]["games"], 2)
                self.assertEqual(result["summary"]["appearances"], 1)
                missing = next(row for row in result["games"]
                               if row["gameId"] == "gA")
                self.assertEqual(missing["outcome"], "missing_final")
                self.assertIsNone(missing["minutes"])
                self.assertIsNone(missing["fpts"])
                self.assertNotIn("g0", {row["gameId"]
                                        for row in result["games"]})
                repeated = service.player_history(
                    db, _snapshot(), "p1", 2, "teamGames")
                self.assertEqual(repeated["thresholdStats"],
                                 result["thresholdStats"])
                self.assertEqual(repeated["summary"], result["summary"])
                direct = history_window.resolve_history_window(
                    [_row("p1", "g0", "2026-12-01", "DEN"),
                     _row("p1", "gB", "2026-12-05", "DEN")],
                    n=2, window="teamGames", weights={"pts": 1.0},
                    cutoff_date="2026-12-06",
                    as_of="2026-12-09T12:00:00+00:00",
                    team_game_rows=list(reversed(team_games)))
                self.assertEqual(direct["selectedGameIdsChronological"],
                                 ["gA", "gB"])
            finally:
                db.close()

    def test_snapshot_preserves_previous_read_after_corrections(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "preserve.db")
            try:
                _save_team_games(db, [
                    _team_game("g1", "2026-12-01", "DEN"),
                    _team_game("g2", "2026-12-02", "DEN"),
                ], "2026-12-02T12:00:00+00:00")
                _save_appearances(db, [
                    _row("p1", "g1", "2026-12-01", "DEN", pts=20),
                    _row("p1", "g2", "2026-12-02", "DEN", pts=15),
                ], "2026-12-02T18:00:00+00:00")
                db.commit()
                old_snapshot = _snapshot(issued="2026-12-03T12:00:00+00:00")
                old = service.player_history(
                    db, old_snapshot, "p1", 10, "teamGames")
                old_serialized = json.dumps(old, sort_keys=True)

                # Later final correction, new appearance row, team-game date
                # correction and newly known team game + final coverage row.
                _save_appearances(db, [
                    _row("p1", "g1", "2026-12-01", "DEN", pts=40),
                    _row("p1", "g3", "2026-12-03", "DEN", pts=22),
                ], "2026-12-04T12:00:00+00:00")
                _save_team_games(db, [
                    _team_game("g2", "2026-12-04", "DEN"),
                    _team_game("g3", "2026-12-03", "DEN"),
                ], "2026-12-04T12:00:00+00:00")
                if db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='final_game_coverage'").fetchone():
                    db.execute(
                        "INSERT OR REPLACE INTO final_game_coverage "
                        "(game, coverage_status, final_known_from, verified_final) "
                        "VALUES ('g1','complete','2026-12-04T12:00:00+00:00',1)")
                db.commit()
                again = service.player_history(
                    db, old_snapshot, "p1", 10, "teamGames")
                self.assertEqual(json.dumps(again, sort_keys=True),
                                 old_serialized)
                self.assertEqual([row["gameId"] for row in again["games"]],
                                 ["g2", "g1"])
                self.assertEqual(again["games"][1]["fpts"], 20.0)
                self.assertNotIn("g3", again["selectedGameIds"])
                team_rows = history_window.team_game_rows_at(
                    db, "2026-12-03T12:00:00+00:00",
                    cutoff_date="2026-12-03")
                self.assertEqual([row["game"] for row in team_rows["rows"]],
                                 ["g1", "g2"])
                self.assertEqual(team_rows["rows"][1]["date"], "2026-12-02")

                new_snapshot = _snapshot(issued="2026-12-05T12:00:00+00:00")
                later = service.player_history(
                    db, new_snapshot, "p1", 10, "teamGames")
                later_games = {row["gameId"]: row for row in later["games"]}
                self.assertEqual(later_games["g1"]["fpts"], 40.0)
                self.assertEqual(later_games["g2"]["date"], "2026-12-04")
                self.assertEqual(later_games["g3"]["outcome"], "played")
                self.assertEqual(later_games["g3"]["fpts"], 22.0)
            finally:
                db.close()

    def test_unknown_membership_counts_are_explicit_and_nullable(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "unknown.db")
            try:
                _save_team_games(db, [
                    _team_game("g1", "2026-12-01", "DEN"),
                    _team_game("g2", "2026-12-02", "LAL"),
                ], "2026-12-09T12:00:00+00:00")
                _save_appearances(db, [
                    _row("p1", "g1", "2026-12-01", "DEN", pts=20),
                    _row("p1", "g2", "2026-12-02", "DEN", pts=25),
                ], "2026-12-09T12:00:00+00:00")
                db.commit()
                result = service.player_history(
                    db, _snapshot(), "p1", 10, "teamGames")
                team = result["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["windowGames"], 2)
                self.assertEqual(team["verifiedTeamGames"], 1)
                self.assertEqual(team["unknownTeamMembership"], 1)
                self.assertEqual(team["unknownCounts"], {
                    "missingFinal": 0, "missingOutcome": 0,
                    "unknownTeamMembership": 1})
                self.assertEqual(team["coverage"], "partial")
                self.assertIn("UNKNOWN_TEAM_MEMBERSHIP",
                              team["coverageReason"])
                # Team rows unavailable: counts are nullable and the fallback
                # is explicitly provisional/represented-results-only.
                unresolved = history_window.resolve_history_window(
                    [_row("p1", "g1", "2026-12-01", "DEN", pts=20)],
                    n=10, window="teamGames", weights={"pts": 1.0},
                    cutoff_date="2026-12-03",
                    as_of="2026-12-09T12:00:00+00:00",
                    team_game_rows=None)
                team = unresolved["teamGameWindow"]
                self.assertEqual(team["coverage"], "unavailable")
                self.assertEqual(team["coverageReason"], "TEAM_GAMES_UNAVAILABLE")
                self.assertIsNone(team["unknownCounts"]["missingFinal"])
                self.assertIsNone(team["unknownCounts"]["missingOutcome"])
                self.assertIsNone(team["unknownCounts"]["unknownTeamMembership"])
                self.assertTrue(team["provisional"])
                self.assertTrue(team["source"]["fallback"])
                self.assertTrue(unresolved["provisional"])
            finally:
                db.close()


class FinalCoverageHistoryWindowTest(unittest.TestCase):
    def test_ten_team_game_history_stable_after_refetch_and_dnp_correction(self):
        from datetime import datetime, timezone
        from . import final_coverage as fc
        from .test_final_coverage import (
            _dnp_player, _payload, _played_player,
        )
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "ten-hist.db")
            try:
                game_ids = [f"g{i}" for i in range(1, 11)]
                dates = [f"2026-11-{20 + i:02d}" for i in range(10)]
                _save_team_games(
                    db,
                    [_team_game(game, day, "DEN")
                     for game, day in zip(game_ids, dates)],
                    "2026-11-30T12:00:00+00:00")
                _save_appearances(
                    db,
                    [_row("p1", game, day, "DEN", pts=20)
                     for game, day in zip(game_ids[:9], dates[:9])],
                    "2026-11-30T12:00:00+00:00")
                db.commit()
                payload_dec2 = _payload(
                    "g1", home_team="DEN", away_team="OPP",
                    home_players=[_played_player(
                        "p1", points=20, fgm=10, fga=14, fg3m=0, fg3a=1,
                        ftm=0, fta=0, oreb=1, dreb=4, ast=3, stl=1, blk=0,
                        tov=2, pf=1, minutes="PT30M")],
                    away_players=[_dnp_player("p2")])
                scheduled = {
                    "gameId": "g1", "date": dates[0],
                    "tipoff": f"{dates[0]}T23:00:00Z", "status": 3,
                    "homeTeamId": "DEN", "awayTeamId": "OPP",
                    "home": "DEN", "away": "OPP",
                    "source": "nba_official_schedule",
                }
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                first = fc.catch_up_finals(
                    db, [scheduled], t2,
                    fetch=lambda game: payload_dec2)
                self.assertEqual(first["status"], "ok")
                snap_dec3 = _snapshot(
                    pid="p1", team="DEN",
                    issued="2026-12-03T12:00:00+00:00")
                dec3_before = service.player_history(
                    db, snap_dec3, "p1", 10, "teamGames")
                self.assertEqual(
                    [row["gameId"] for row in dec3_before["games"]],
                    list(reversed(game_ids)))
                self.assertEqual(dec3_before["summary"]["games"], 10)
                self.assertEqual(dec3_before["summary"]["appearances"], 9)
                self.assertEqual(
                    dec3_before["thresholdStats"]["teamGameWindow"]
                    ["sampleSize"], 9)
                self.assertEqual(
                    dec3_before["thresholdStats"]["teamGameWindow"]
                    ["missingFinal"], 1)
                missing = next(
                    row for row in dec3_before["games"]
                    if row["gameId"] == "g10")
                self.assertEqual(missing["outcome"], "missing_final")
                self.assertIsNone(missing["fpts"])
                self.assertIsNone(missing["minutes"])
                g1_dec3 = next(
                    row for row in dec3_before["games"]
                    if row["gameId"] == "g1")
                self.assertEqual(g1_dec3["outcome"], "played")
                self.assertEqual(g1_dec3["fpts"], 20.0)
                self.assertEqual(
                    g1_dec3["finalCoverage"]["finalKnownFrom"],
                    "2026-12-02T12:00:00+00:00")
                g1_state_dec3 = g1_dec3["finalCoverage"]["stateRevision"]
                dec3_before_json = json.dumps(dec3_before, sort_keys=True)
                self.assertEqual(
                    history_window._final_coverage_lookup(
                        db, "2026-12-01T12:00:00+00:00", {"g1"}), {})
                lookup_dec3 = history_window._final_coverage_lookup(
                    db, "2026-12-03T12:00:00+00:00", {"g1"})["g1"]
                self.assertEqual(lookup_dec3["finalKnownFrom"],
                                 "2026-12-02T12:00:00+00:00")
                self.assertEqual(lookup_dec3["stateRevision"], g1_state_dec3)
                # Direct threshold history caller can supply the DB for the
                # same as-of coverage lookup.
                from . import thresholds
                direct = thresholds.history_statistics(
                    [_row("p1", "g1", dates[0], "DEN", pts=20)],
                    {"pts": 1.0}, 10, "teamGames",
                    cutoff_date="2026-12-03",
                    score_fn=lambda row, weights: row.get("pts", 0),
                    scoring_version="s1",
                    team_game_rows=[_team_game("g1", dates[0], "DEN")],
                    as_of="2026-12-03T12:00:00+00:00", db=db)
                self.assertEqual(direct["outcomes"]["played"], 1)
                self.assertEqual(direct["outcomes"]["verifiedDnp"], 0)

                t4 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                again = fc.catch_up_finals(
                    db, [scheduled], t4,
                    fetch=lambda game: payload_dec2)
                self.assertEqual(again["status"], "ok")
                self.assertEqual(again["corrections"], 0)
                dec3_after = service.player_history(
                    db, snap_dec3, "p1", 10, "teamGames")
                self.assertEqual(
                    json.dumps(dec3_after, sort_keys=True),
                    dec3_before_json)
                lookup_after = history_window._final_coverage_lookup(
                    db, "2026-12-03T12:00:00+00:00", {"g1"})["g1"]
                self.assertEqual(lookup_after["finalKnownFrom"],
                                 "2026-12-02T12:00:00+00:00")
                self.assertEqual(lookup_after["stateRevision"],
                                 g1_state_dec3)

                t5 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
                corrected = _payload(
                    "g1", home_team="DEN", away_team="OPP",
                    home_players=[_dnp_player("p1", "Coach's Decision")],
                    away_players=[_played_player(
                        "p2", points=5, fgm=2, fga=4, fg3m=1, fg3a=2,
                        ftm=0, fta=0, minutes="PT20M")])
                changed = fc.catch_up_finals(
                    db, [scheduled], t5,
                    fetch=lambda game: corrected)
                self.assertEqual(changed["status"], "ok")
                self.assertEqual(changed["corrections"], 1)
                snap_dec6 = _snapshot(
                    pid="p1", team="DEN",
                    issued="2026-12-06T12:00:00+00:00")
                dec6 = service.player_history(
                    db, snap_dec6, "p1", 10, "teamGames")
                self.assertEqual(dec6["summary"]["games"], 10)
                self.assertEqual(dec6["summary"]["appearances"], 8)
                team = dec6["thresholdStats"]["teamGameWindow"]
                self.assertEqual(team["sampleSize"], 9)
                self.assertEqual(team["verifiedDnp"], 1)
                self.assertEqual(team["missingFinal"], 1)
                self.assertEqual(team["played"], 8)
                g1_dec6 = next(
                    row for row in dec6["games"] if row["gameId"] == "g1")
                self.assertEqual(g1_dec6["outcome"], "verified_dnp")
                self.assertIsNone(g1_dec6["fpts"])
                self.assertIsNone(g1_dec6["minutes"])
                self.assertEqual(
                    g1_dec6["finalCoverage"]["finalKnownFrom"],
                    "2026-12-05T12:00:00+00:00")
                self.assertNotEqual(
                    g1_dec6["finalCoverage"]["stateRevision"],
                    g1_state_dec3)
                self.assertEqual(
                    dec6["historyWindow"]["finalCoverage"]["states"]["g1"]
                    ["stateRevision"],
                    g1_dec6["finalCoverage"]["stateRevision"])
                self.assertEqual(
                    history_window._final_coverage_lookup(
                        db, "2026-12-06T12:00:00+00:00", {"g1"})["g1"]
                    ["finalKnownFrom"],
                    "2026-12-05T12:00:00+00:00")
                self.assertEqual(
                    history_window._final_coverage_lookup(
                        db, "2026-12-03T12:00:00+00:00", {"g1"})["g1"]
                    ["stateRevision"], g1_state_dec3)
                direct_dnp = thresholds.history_statistics(
                    [_row("p1", "g1", dates[0], "DEN", pts=0, minutes=0,
                          status="dnp")],
                    {"pts": 1.0}, 10, "teamGames",
                    cutoff_date="2026-12-06",
                    score_fn=lambda row, weights: row.get("pts", 0),
                    scoring_version="s1",
                    team_game_rows=[_team_game("g1", dates[0], "DEN")],
                    as_of="2026-12-06T12:00:00+00:00", db=db)
                self.assertEqual(direct_dnp["outcomes"]["played"], 0)
                self.assertEqual(direct_dnp["outcomes"]["verifiedDnp"], 1)
                # Earlier Dec 3 window remains byte-identical after the real
                # correction as well as after the identical re-fetch.
                dec3_final = service.player_history(
                    db, snap_dec3, "p1", 10, "teamGames")
                self.assertEqual(
                    json.dumps(dec3_final, sort_keys=True),
                    dec3_before_json)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
