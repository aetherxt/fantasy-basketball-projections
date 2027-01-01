"""Regression tests for api contract."""
from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.parse import quote
import contextlib
import copy
import email.message
import http.client
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import unittest

from . import __main__ as cli_main
from . import calibration
from . import service
from . import sources
from . import test_injury_report_history as refresh_fixture
from .model import scoring_version


# Sleeper season

SLEEPER = "https://api.sleeper.app/v1"
STATE_URL = f"{SLEEPER}/state/nba"
USER_URL = f"{SLEEPER}/user/tester"
LEAGUES_URL = f"{SLEEPER}/user/u1/leagues/nba"
NBA_SCHEDULE_URL = f"{sources.NBA}/staticData/scheduleLeagueV2_1.json"
CONTRACT = "nba-season-resolution-1"
WEIGHTS = {
    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
    "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8,
}
STATE_2026 = {
    "season": "2026", "season_type": "regular", "week": 12,
    "previous_season": "2025", "league_season": "2026",
    "league_create_season": "2026", "season_start_date": "2026-10-20",
    "display_week": 12,
}
LEAGUE_2026 = {
    "league_id": "L2026", "name": "Dynasty 2026",
    "season": "2026", "sport": "nba",
}


def _moment(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _fetch(fixtures, calls):
    def fetch(url):
        calls.append(url)
        if url not in fixtures:
            raise OSError(f"unexpected offline Sleeper fixture URL: {url}")
        value = fixtures[url]
        if isinstance(value, Exception):
            raise value
        return copy.deepcopy(value)
    return fetch


def _discovery_fixtures(*, state=STATE_2026, leagues=None, include_user=True):
    fixtures = {}
    if include_user:
        fixtures[USER_URL] = {"username": "tester", "user_id": "u1"}
    if state is not None:
        fixtures[STATE_URL] = state
    for season, rows in (leagues if leagues is not None
                         else {"2026": [LEAGUE_2026]}).items():
        fixtures[f"{LEAGUES_URL}/{season}"] = rows
    return fixtures


def _nba_schedule():
    team_id, opponent_id = "1610612743", "1610612747"
    return {
        "leagueSchedule": {
            "seasonYear": "2026-27",
            "gameDates": [
                {"gameDate": "2026-12-05", "games": [{
                    "gameId": "0022600901",
                    "gameDateEst": "2026-12-05T00:00:00",
                    "gameDateTimeUTC": "2026-12-05T00:30:00Z",
                    "gameStatus": 3, "weekNumber": 8,
                    "homeTeam": {"teamId": int(team_id), "teamTricode": "DEN",
                                 "teamCity": "Denver", "teamName": "Nuggets"},
                    "awayTeam": {"teamId": int(opponent_id), "teamTricode": "LAL",
                                 "teamCity": "Los Angeles", "teamName": "Lakers"},
                }]},
                {"gameDate": "2026-12-11", "games": [{
                    "gameId": "0022600902",
                    "gameDateEst": "2026-12-11T00:00:00",
                    "gameDateTimeUTC": "2026-12-11T00:30:00Z",
                    "gameStatus": 1, "weekNumber": 8,
                    "homeTeam": {"teamId": int(team_id), "teamTricode": "DEN",
                                 "teamCity": "Denver", "teamName": "Nuggets"},
                    "awayTeam": {"teamId": int(opponent_id), "teamTricode": "LAL",
                                 "teamCity": "Los Angeles", "teamName": "Lakers"},
                }]},
            ],
        },
    }


class SeasonResolutionTest(unittest.TestCase):
    def test_calendar_fallback_frozen_october_january_and_rollover_sides(self):
        self.assertEqual(
            sources.calendar_nba_season(_moment("2026-10-15T12:00:00Z")),
            "2026")
        self.assertEqual(
            sources.calendar_nba_season(_moment("2027-01-12T15:00:00Z")),
            "2026")
        self.assertEqual(
            sources.calendar_nba_season(_moment("2027-06-30T23:59:59Z")),
            "2026")
        self.assertEqual(
            sources.calendar_nba_season(_moment("2027-07-01T00:00:00Z")),
            "2027")
        self.assertEqual(
            sources.calendar_nba_season(_moment("2027-09-30T23:59:59Z")),
            "2027")
        self.assertEqual(
            sources.calendar_nba_season(_moment("2027-10-01T00:00:00Z")),
            "2027")
        # UTC offsets cross the documented July 1 rollover in UTC, not local
        # wall time.  Naive datetimes are interpreted as UTC.
        self.assertEqual(
            sources.calendar_nba_season(
                _moment("2027-07-01T00:30:00+02:00")), "2026")
        self.assertEqual(
            sources.calendar_nba_season(
                _moment("2027-06-30T23:30:00-02:00")), "2027")
        self.assertEqual(
            sources.calendar_nba_season(datetime(2027, 1, 12, 12, 0)), "2026")
        self.assertEqual(
            sources.calendar_nba_season(date(2027, 7, 1)), "2027")

    def test_resolve_trusts_valid_sleeper_state_with_bounded_nearby_window(self):
        now = _moment("2027-01-12T15:00:00Z")
        resolved = sources.resolve_nba_season(state=STATE_2026, now=now)
        self.assertEqual(resolved["resolvedSeason"], "2026")
        self.assertEqual(resolved["source"], "sleeper_state")
        self.assertEqual(resolved["contractVersion"], CONTRACT)
        self.assertEqual(resolved["requestedSeason"], None)
        self.assertEqual(resolved["calendarFallbackSeason"], "2026")
        self.assertEqual(resolved["sleeperStateSeason"], "2026")
        self.assertEqual(resolved["sleeperStateSeasonType"], "regular")
        self.assertIsNone(resolved["fallbackReason"])
        self.assertEqual(resolved["rolloverMonth"], 7)
        self.assertEqual(resolved["rolloverRule"],
                         sources.NBA_SEASON_ROLLOVER_RULE)
        self.assertEqual(resolved["offseasonBehavior"],
                         sources.NBA_OFFSEASON_BEHAVIOR)
        # Numeric labels normalize to the four-digit string contract.
        numeric = sources.resolve_nba_season(
            state={"season": 2026, "season_type": "regular"}, now=now)
        self.assertEqual(numeric["resolvedSeason"], "2026")
        self.assertEqual(numeric["source"], "sleeper_state")
        # The validated state signal is trusted across the offseason and on
        # both nearby seasons within the +/-1 acceptance bound.
        offseason = _moment("2027-07-15T12:00:00Z")
        prior = sources.resolve_nba_season(
            state={"season": "2026", "season_type": "off"}, now=offseason)
        self.assertEqual(prior["resolvedSeason"], "2026")
        self.assertEqual(prior["source"], "sleeper_state")
        self.assertEqual(prior["sleeperStateSeasonType"], "off")
        upcoming = sources.resolve_nba_season(
            state={"season": "2027", "season_type": "pre"}, now=offseason)
        self.assertEqual(upcoming["resolvedSeason"], "2027")
        self.assertEqual(upcoming["source"], "sleeper_state")
        next_year = sources.resolve_nba_season(
            state={"season": "2028", "season_type": "pre"}, now=offseason)
        self.assertEqual(next_year["resolvedSeason"], "2028")
        self.assertEqual(next_year["source"], "sleeper_state")

    def test_resolve_rejects_out_of_bounds_or_malformed_sleeper_state(self):
        now = _moment("2027-01-12T15:00:00Z")
        for bad in ("2099", "2019", "0000"):
            resolved = sources.resolve_nba_season(
                state={"season": bad, "season_type": "regular"}, now=now)
            self.assertEqual(resolved["resolvedSeason"], "2026", bad)
            self.assertEqual(resolved["source"], "calendar_fallback", bad)
            self.assertEqual(resolved["sleeperStateSeason"], bad)
            self.assertIn("sleeper_state_season_out_of_bounds",
                          resolved["fallbackReason"])
        missing = sources.resolve_nba_season(
            state={"season_type": "regular"}, now=now)
        self.assertEqual(missing["resolvedSeason"], "2026")
        self.assertEqual(missing["source"], "calendar_fallback")
        self.assertEqual(missing["fallbackReason"],
                         "sleeper_state_missing_or_invalid_season")
        invalid = sources.resolve_nba_season(
            state={"season": "twenty", "season_type": "regular"}, now=now)
        self.assertEqual(invalid["resolvedSeason"], "2026")
        self.assertEqual(invalid["source"], "calendar_fallback")
        self.assertEqual(invalid["fallbackReason"],
                         "sleeper_state_missing_or_invalid_season")
        payload = sources.resolve_nba_season(state=["not", "a", "mapping"], now=now)
        self.assertEqual(payload["resolvedSeason"], "2026")
        self.assertEqual(payload["source"], "calendar_fallback")
        self.assertEqual(payload["fallbackReason"],
                         "sleeper_state_invalid_payload")

    def test_resolve_falls_back_without_failing_when_state_unavailable(self):
        now = _moment("2027-01-12T15:00:00Z")
        for error in (OSError("offline"), ValueError("invalid json"),
                      TimeoutError("timed out")):
            with mock.patch.object(sources, "http_json", side_effect=error):
                resolved = sources.resolve_nba_season(now=now)
            self.assertEqual(resolved["resolvedSeason"], "2026")
            self.assertEqual(resolved["source"], "calendar_fallback")
            self.assertIn("sleeper_state_unavailable",
                          resolved["fallbackReason"])
            self.assertIn(type(error).__name__, resolved["fallbackReason"])

    def test_explicit_season_override_is_preserved_without_state_request(self):
        now = _moment("2027-01-12T15:00:00Z")
        with mock.patch.object(
                sources, "http_json",
                side_effect=AssertionError("state endpoint must not be called")):
            for explicit, expected in (("2025", "2025"), ("2028", "2028"),
                                       (2026, "2026")):
                resolved = sources.resolve_nba_season(explicit, now=now)
                self.assertEqual(resolved["resolvedSeason"], expected)
                self.assertEqual(resolved["source"], "explicit")
                self.assertEqual(resolved["requestedSeason"], expected)
                self.assertEqual(resolved["calendarFallbackSeason"], "2026")
                self.assertIsNone(resolved["sleeperStateSeason"])
                self.assertIsNone(resolved["fallbackReason"])
            for bad in ("26", "abcd", " 2026", "2026 ", True, "2026-27"):
                with self.assertRaisesRegex(
                        ValueError,
                        "season must be a four-digit Sleeper season"):
                    sources.resolve_nba_season(bad, now=now)


class SleeperDiscoveryIntegrationTest(unittest.TestCase):
    def _run_cli(self, fixtures, now, *args):
        calls = []
        output = io.StringIO()
        with mock.patch.object(sources, "utc", return_value=now), \
                mock.patch.object(sources, "http_json",
                                  side_effect=_fetch(fixtures, calls)), \
                mock.patch.object(
                    sys, "argv",
                    ["model", "leagues", *args]), \
                contextlib.redirect_stdout(output):
            cli_main.cli()
        return json.loads(output.getvalue()), calls

    def _api_get(self, path, fixtures, now):
        calls = []
        with TemporaryDirectory(prefix="d11-api-") as tmp:
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                cli_main.handler(str(Path(tmp) / "api.sqlite3")))
            thread = threading.Thread(
                target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with mock.patch.object(sources, "utc", return_value=now), \
                        mock.patch.object(
                            sources, "http_json",
                            side_effect=_fetch(fixtures, calls)):
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", server.server_port, timeout=10)
                    connection.request(
                        "GET", path, headers={"Host": "127.0.0.1"})
                    response = connection.getresponse()
                    status = response.status
                    body = json.loads(response.read().decode())
                    connection.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
        return status, body, calls

    def test_january_default_cli_and_api_resolve_2026_from_local_fixture(self):
        now = _moment("2027-01-12T15:00:00Z")
        fixtures = _discovery_fixtures(
            leagues={"2026": [LEAGUE_2026], "2027": []})
        result, calls = self._run_cli(fixtures, now, "--username", "tester")
        self.assertEqual(
            result["leagues"],
            [{"id": "L2026", "name": "Dynasty 2026", "season": "2026"}])
        self.assertEqual(result["season"], "2026")
        self.assertEqual(result["seasonSource"], "sleeper_state")
        resolution = result["seasonResolution"]
        self.assertEqual(resolution["contractVersion"], CONTRACT)
        self.assertEqual(resolution["requestedSeason"], None)
        self.assertEqual(resolution["resolvedSeason"], "2026")
        self.assertEqual(resolution["source"], "sleeper_state")
        self.assertEqual(resolution["calendarFallbackSeason"], "2026")
        self.assertEqual(resolution["sleeperStateSeason"], "2026")
        self.assertEqual(resolution["sleeperStateSeasonType"], "regular")
        self.assertIsNone(resolution["fallbackReason"])
        self.assertEqual(calls, [
            USER_URL, STATE_URL, f"{LEAGUES_URL}/2026"])
        self.assertNotIn(f"{LEAGUES_URL}/2027", calls)

        status, body, api_calls = self._api_get(
            "/api/v1/leagues?username=tester", fixtures, now)
        self.assertEqual(status, 200)
        self.assertEqual(body, result)
        self.assertEqual(api_calls, [
            USER_URL, STATE_URL, f"{LEAGUES_URL}/2026"])

        # Explicit override through the API preserves 2026 without a state
        # call even on the same January date.
        status, explicit, explicit_calls = self._api_get(
            "/api/v1/leagues?username=tester&season=2026", fixtures, now)
        self.assertEqual(status, 200)
        self.assertEqual(explicit["season"], "2026")
        self.assertEqual(explicit["seasonSource"], "explicit")
        self.assertEqual(explicit["seasonResolution"]["requestedSeason"],
                         "2026")
        self.assertEqual(explicit_calls,
                         [USER_URL, f"{LEAGUES_URL}/2026"])

    def test_october_and_january_same_season_and_fallback(self):
        fixtures = _discovery_fixtures(leagues={"2026": [LEAGUE_2026]})
        for now in (_moment("2026-10-15T12:00:00Z"),
                    _moment("2027-01-12T15:00:00Z")):
            result, calls = self._run_cli(
                fixtures, now, "--username", "tester")
            self.assertEqual(result["season"], "2026")
            self.assertEqual(result["seasonSource"], "sleeper_state")
            self.assertEqual(result["seasonResolution"]
                             ["calendarFallbackSeason"], "2026")
            self.assertEqual(result["leagues"][0]["season"], "2026")
            self.assertIn(f"{LEAGUES_URL}/2026", calls)
        unavailable = _discovery_fixtures(
            state=OSError("state endpoint unavailable"),
            leagues={"2026": [LEAGUE_2026]})
        for now in (_moment("2026-10-15T12:00:00Z"),
                    _moment("2027-01-12T15:00:00Z")):
            result, calls = self._run_cli(
                unavailable, now, "--username", "tester")
            self.assertEqual(result["season"], "2026")
            self.assertEqual(result["seasonSource"], "calendar_fallback")
            resolution = result["seasonResolution"]
            self.assertEqual(resolution["calendarFallbackSeason"], "2026")
            self.assertIn("sleeper_state_unavailable",
                          resolution["fallbackReason"])
            self.assertEqual(result["leagues"][0]["season"], "2026")
            self.assertIn(f"{LEAGUES_URL}/2026", calls)

    def test_rollover_sides_and_offseason_behavior(self):
        fixtures = _discovery_fixtures(
            state=OSError("state endpoint unavailable"),
            leagues={"2026": [LEAGUE_2026],
                     "2027": [{"league_id": "L2027",
                               "name": "Dynasty 2027",
                               "season": "2027", "sport": "nba"}]})
        before, before_calls = self._run_cli(
            fixtures, _moment("2027-06-30T23:59:59Z"),
            "--username", "tester")
        after, after_calls = self._run_cli(
            fixtures, _moment("2027-07-01T00:00:00Z"),
            "--username", "tester")
        self.assertEqual(before["season"], "2026")
        self.assertEqual(before["seasonResolution"]["source"],
                         "calendar_fallback")
        self.assertEqual(before["leagues"][0]["id"], "L2026")
        self.assertIn(f"{LEAGUES_URL}/2026", before_calls)
        self.assertEqual(after["season"], "2027")
        self.assertEqual(after["seasonResolution"]["source"],
                         "calendar_fallback")
        self.assertEqual(after["leagues"][0]["id"], "L2027")
        self.assertIn(f"{LEAGUES_URL}/2027", after_calls)
        # Offseason July 15 2027: a validated Sleeper state signal is trusted
        # (prior season during transition or the upcoming season), while the
        # documented fallback maps to the upcoming starting year 2027.
        offseason = _moment("2027-07-15T12:00:00Z")
        for state, expected in (
                ({"season": "2026", "season_type": "off"}, "2026"),
                ({"season": "2027", "season_type": "pre"}, "2027")):
            fixtures = _discovery_fixtures(
                state=state,
                leagues={"2026": [LEAGUE_2026],
                         "2027": [{"league_id": "L2027",
                                   "name": "Dynasty 2027",
                                   "season": "2027", "sport": "nba"}]})
            result, calls = self._run_cli(
                fixtures, offseason, "--username", "tester")
            self.assertEqual(result["season"], expected)
            self.assertEqual(result["seasonSource"], "sleeper_state")
            self.assertEqual(result["seasonResolution"]
                             ["calendarFallbackSeason"], "2027")
            self.assertIn(f"{LEAGUES_URL}/{expected}", calls)
        fallback = _discovery_fixtures(
            state=OSError("state endpoint unavailable"),
            leagues={"2026": [LEAGUE_2026],
                     "2027": [{"league_id": "L2027",
                               "name": "Dynasty 2027",
                               "season": "2027", "sport": "nba"}]})
        result, _ = self._run_cli(
            fallback, offseason, "--username", "tester")
        self.assertEqual(result["season"], "2027")
        self.assertEqual(result["seasonSource"], "calendar_fallback")

    def test_explicit_past_and_future_overrides_preserved(self):
        now = _moment("2027-01-12T15:00:00Z")
        fixtures = _discovery_fixtures(
            leagues={
                "2025": [{"league_id": "L2025", "name": "Past League",
                          "season": "2025", "sport": "nba"}],
                "2026": [LEAGUE_2026],
                "2028": [{"league_id": "L2028", "name": "Future League",
                          "season": "2028", "sport": "nba"}],
            })
        for season, league_id in (("2025", "L2025"), ("2028", "L2028")):
            result, calls = self._run_cli(
                fixtures, now, "--username", "tester", "--season", season)
            self.assertEqual(result["season"], season)
            self.assertEqual(result["seasonSource"], "explicit")
            self.assertEqual(result["seasonResolution"]["requestedSeason"],
                             season)
            self.assertEqual(result["leagues"][0]["id"], league_id)
            self.assertEqual(result["leagues"][0]["season"], season)
            self.assertEqual(calls, [USER_URL, f"{LEAGUES_URL}/{season}"])
            self.assertNotIn(STATE_URL, calls)
        status, api_past, api_past_calls = self._api_get(
            "/api/v1/leagues?username=tester&season=2025", fixtures, now)
        self.assertEqual(status, 200)
        self.assertEqual(api_past["leagues"][0]["id"], "L2025")
        self.assertEqual(api_past["seasonSource"], "explicit")
        self.assertEqual(api_past_calls,
                         [USER_URL, f"{LEAGUES_URL}/2025"])
        status, api_future, _ = self._api_get(
            "/api/v1/leagues?username=tester&season=2028", fixtures, now)
        self.assertEqual(status, 200)
        self.assertEqual(api_future["leagues"][0]["id"], "L2028")
        self.assertEqual(api_future["seasonSource"], "explicit")

    def test_invalid_explicit_season_rejected_by_cli_and_api(self):
        now = _moment("2027-01-12T15:00:00Z")
        fixtures = _discovery_fixtures()
        with self.assertRaisesRegex(
                ValueError, "season must be a four-digit Sleeper season"):
            self._run_cli(fixtures, now, "--username", "tester",
                          "--season", "26")
        status, body, calls = self._api_get(
            "/api/v1/leagues?username=tester&season=abcd", fixtures, now)
        self.assertEqual(status, 400)
        self.assertIn("season must be a four-digit Sleeper season",
                      body["error"])
        self.assertEqual(calls, [])
        # Empty season query parameter keeps the existing default behavior.
        status, defaulted, default_calls = self._api_get(
            "/api/v1/leagues?username=tester&season=", fixtures, now)
        self.assertEqual(status, 200)
        self.assertEqual(defaulted["season"], "2026")
        self.assertEqual(defaulted["seasonSource"], "sleeper_state")
        self.assertIn(STATE_URL, default_calls)

    def test_out_of_bounds_state_falls_back_in_discovery_response(self):
        now = _moment("2027-01-12T15:00:00Z")
        fixtures = _discovery_fixtures(
            state={"season": "2099", "season_type": "regular"},
            leagues={"2026": [LEAGUE_2026]})
        result, calls = self._run_cli(fixtures, now, "--username", "tester")
        self.assertEqual(result["season"], "2026")
        self.assertEqual(result["seasonSource"], "calendar_fallback")
        resolution = result["seasonResolution"]
        self.assertEqual(resolution["sleeperStateSeason"], "2099")
        self.assertIn("sleeper_state_season_out_of_bounds",
                      resolution["fallbackReason"])
        self.assertEqual(result["leagues"][0]["id"], "L2026")
        self.assertIn(f"{LEAGUES_URL}/2026", calls)

    def test_per_league_season_identity_preserved_when_listing(self):
        now = _moment("2027-01-12T15:00:00Z")
        rows = [
            {"league_id": 111, "name": "Current", "season": "2026",
             "sport": "nba"},
            {"league_id": "222", "name": "Prior", "season": 2025,
             "sport": "nba"},
            {"league_id": "333", "name": "Missing season",
             "sport": "nba"},
            {"league_id": "444", "name": "Other sport",
             "season": "2026", "sport": "nfl"},
        ]
        fixtures = _discovery_fixtures(
            leagues={"2025": rows, "2026": rows})
        result, _ = self._run_cli(fixtures, now, "--username", "tester")
        self.assertEqual(result["season"], "2026")
        self.assertEqual(result["leagues"], [
            {"id": "111", "name": "Current", "season": "2026"},
            {"id": "222", "name": "Prior", "season": "2025"},
            {"id": "333", "name": "Missing season", "season": "2026"},
        ])
        # Explicit past override fills only leagues that omit their own season.
        status, explicit, _ = self._api_get(
            "/api/v1/leagues?username=tester&season=2025", fixtures, now)
        self.assertEqual(status, 200)
        self.assertEqual(explicit["leagues"], [
            {"id": "111", "name": "Current", "season": "2026"},
            {"id": "222", "name": "Prior", "season": "2025"},
            {"id": "333", "name": "Missing season", "season": "2025"},
        ])


class LeagueSelectionRefreshValidationTest(unittest.TestCase):
    @staticmethod
    def _seed_history(db):
        team_id, opponent_id = "1610612743", "1610612747"
        save_time = "2026-12-01T00:00:00+00:00"
        for i in range(16):
            day = (date(2026, 11, 1)
                   + timedelta(days=i * 2)).isoformat()
            game = f"h{i}"
            row = {
                "game": game, "date": day, "player": "12345",
                "team": team_id, "opponent": opponent_id, "min": 30.0,
                "starter": True, "status": "played", "fga": 16, "fgm": 7,
                "fg3a": 5, "fg3m": 2, "fta": 4, "ftm": 3, "oreb": 1,
                "dreb": 5, "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2,
                "tf": 0, "ff": 0, "pts": 19,
            }
            service._save_appearances(db, [row], save_time)
            team_rows = []
            for team, opponent, off in ((team_id, opponent_id, 114.0),
                                        (opponent_id, team_id, 112.0)):
                team_rows.append({
                    "game": game, "date": day, "team": team,
                    "opponent": opponent, "pace": 100.0, "off_rating": off,
                    "def_rating": 108.0, "opp_tov_per100": 14.0,
                    "opp_misses_per100": 45.0, "opp_fta_per100": 20.0,
                })
            service._save_team_games(db, team_rows, save_time)
        service._put(db, "schedule",
                     [_nba_schedule(), "2026-12-10T17:00:00+00:00"])
        db.commit()

    @staticmethod
    def _refresh_fixtures(*, settings_season="2026", scoring=None):
        settings = {
            "sport": "nba", "season": settings_season, "name": "Dynasty 2026",
            "scoring_settings": dict(scoring or WEIGHTS),
        }
        rosters = [{
            "roster_id": 7, "owner_id": "u1",
            "players": ["sleeper1"], "starters": ["sleeper1"],
        }]
        directory = {"sleeper1": {
            "full_name": "Test Player", "team": "DEN", "active": True}}
        fixtures = _discovery_fixtures(leagues={"2026": [LEAGUE_2026]})
        fixtures.update({
            f"{SLEEPER}/league/L2026": settings,
            f"{SLEEPER}/league/L2026/rosters": rosters,
            f"{SLEEPER}/players/nba": directory,
            NBA_SCHEDULE_URL: _nba_schedule(),
        })
        return fixtures

    def _run_refresh(self, league, fixtures, *, now_text, username="tester"):
        calls = []
        real_inputs = sources.league_inputs

        def online_inputs_for_offline_builder(league_id, user, offline):
            return real_inputs(league_id, user, False)

        with TemporaryDirectory(prefix="d11-refresh-") as tmp:
            db = service.connect(Path(tmp) / "refresh.sqlite3")
            try:
                self._seed_history(db)
                with mock.patch.object(
                        sources, "http_json",
                        side_effect=_fetch(fixtures, calls)), \
                        mock.patch.object(
                            sources, "league_inputs",
                            side_effect=online_inputs_for_offline_builder), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={"12345": "Test Player"}), \
                        mock.patch.object(
                            calibration, "fit_release", return_value=None):
                    response = service._refresh(
                        db, league, username, offline=True, archive_dir=None,
                        pdf=None, roster="7",
                        now=_moment(now_text), retention_days=None)
                snapshot = service.snapshot(db, league, "7")
                snapshot_count = db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0]
                return response, snapshot, snapshot_count, calls
            finally:
                db.close()

    def test_discovery_selection_and_refresh_validate_same_season_and_scoring(self):
        now = _moment("2027-01-12T15:00:00Z")
        fixtures = self._refresh_fixtures()
        # Discovery default resolves 2026 and returns the league with its own
        # 2026 season identity.
        discovery_calls = []
        with mock.patch.object(sources, "utc", return_value=now), \
                mock.patch.object(
                    sources, "http_json",
                    side_effect=_fetch(fixtures, discovery_calls)):
            discovered = sources.discover("tester")
        self.assertEqual(discovered["season"], "2026")
        self.assertEqual(discovered["seasonSource"], "sleeper_state")
        selected = discovered["leagues"][0]
        self.assertEqual(selected["id"], "L2026")
        self.assertEqual(selected["season"], "2026")
        # Refreshing the selected league reads the same fixture season and
        # scoring weights and validates them against the NBA schedule season.
        _, snapshot, count, refresh_calls = self._run_refresh(
            selected["id"], fixtures, now_text="2026-12-10T18:00:00Z")
        self.assertEqual(count, 1)
        self.assertEqual(snapshot["leagueId"], "L2026")
        self.assertEqual(snapshot["rosterId"], "7")
        self.assertEqual(snapshot["season"], selected["season"])
        self.assertEqual(snapshot["scoringWeights"], WEIGHTS)
        self.assertEqual(snapshot["scoringVersion"], scoring_version(WEIGHTS))
        self.assertTrue(snapshot["forecasts"]["12345"])
        self.assertIn(f"{SLEEPER}/league/L2026", refresh_calls)
        self.assertIn(f"{SLEEPER}/league/L2026/rosters", refresh_calls)
        self.assertIn(f"{SLEEPER}/players/nba", refresh_calls)

    def test_refresh_rejects_mismatched_league_season_and_unsupported_scoring(self):
        # Discovery selected season 2026, but the league settings claim 2025.
        mismatch = self._refresh_fixtures(settings_season="2025")
        with self.assertRaisesRegex(
                ValueError,
                "NBA schedule and Sleeper league are from different seasons"):
            self._run_refresh("L2026", mismatch,
                              now_text="2026-12-10T18:00:00Z")
        scoring = self._refresh_fixtures(
            scoring={**WEIGHTS, "bonus_unknown": 2.5})
        with self.assertRaisesRegex(
                ValueError,
                "Unsupported nonzero Sleeper scoring rules: bonus_unknown"):
            self._run_refresh("L2026", scoring,
                              now_text="2026-12-10T18:00:00Z")
        # Non-NBA league settings are still refused by the shared input loader.
        non_nba = self._refresh_fixtures()
        non_nba[f"{SLEEPER}/league/L2026"] = {
            **non_nba[f"{SLEEPER}/league/L2026"], "sport": "nfl"}
        calls = []
        with mock.patch.object(
                sources, "http_json", side_effect=_fetch(non_nba, calls)):
            with self.assertRaisesRegex(
                    ValueError, "Sleeper NBA league not found"):
                sources.league_inputs("L2026", "tester", False)


# Openapi contract

VALIDATOR_SCRIPT = r"""
import json, sys
from jsonschema import Draft202012Validator, FormatChecker

data = json.load(sys.stdin)
components = data["components"]
failures = {}
for item in data["items"]:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$ref": "#/components/schemas/" + item["schema"],
        "components": components,
    }
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    found = sorted(validator.iter_errors(item["payload"]),
                   key=lambda error: list(error.absolute_path))
    if found:
        failures[item["label"]] = [
            {
                "path": "/".join(map(str, error.absolute_path)) or "<root>",
                "message": error.message,
            }
            for error in found[:10]
        ]
print(json.dumps(failures))
"""


def _tempdir():
    return TemporaryDirectory(prefix="d14-")


def _validator_python():
    try:
        import jsonschema  # noqa: F401
        return sys.executable, True
    except Exception:
        pass
    candidates = [os.environ.get("D14_JSONSCHEMA_PYTHON"), "/usr/bin/python3",
                  shutil.which("python3"), shutil.which("python")]
    for candidate in candidates:
        if not candidate or not Path(candidate).exists():
            continue
        probe = subprocess.run([candidate, "-c", "import jsonschema"],
                               capture_output=True, text=True)
        if probe.returncode == 0:
            return candidate, False
    return None, False


def schema_failures(components, items):
    """Return {label: [error...]} using a standards-compliant validator."""
    interpreter, in_process = _validator_python()
    if interpreter is None:
        raise unittest.SkipTest(
            "jsonschema Draft 2020-12 validator is unavailable in this environment")
    normalized = [item if isinstance(item, dict) else
                  {"label": item[0], "schema": item[1], "payload": item[2]}
                  for item in items]
    request = {"components": components, "items": normalized}
    if in_process:
        import jsonschema
        failures = {}
        for item in normalized:
            schema = {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$ref": "#/components/schemas/" + item["schema"],
                "components": components,
            }
            validator = jsonschema.Draft202012Validator(
                schema, format_checker=jsonschema.FormatChecker())
            found = sorted(validator.iter_errors(item["payload"]),
                           key=lambda error: list(error.absolute_path))
            if found:
                failures[item["label"]] = [
                    {"path": "/".join(map(str, error.absolute_path)) or "<root>",
                     "message": error.message}
                    for error in found[:10]
                ]
        return failures
    proc = subprocess.run([interpreter, "-c", VALIDATOR_SCRIPT],
                          input=json.dumps(request), capture_output=True,
                          text=True, timeout=120)
    if proc.returncode != 0:
        raise AssertionError(
            f"JSON Schema validator failed ({proc.returncode}): {proc.stderr[:500]}")
    return json.loads(proc.stdout)


def _make_snapshot(league, roster, issued, model, players, *,
                   include_legacy_missing=True):
    people, forecasts, results, roster_rows = {}, {}, {}, []
    for pid, name, team, games, res in players:
        people[pid] = {
            "id": pid, "name": name, "team": team,
            "nbaTeamId": "1610612762", "sleeperId": f"s{pid}",
            "fantasyRosterId": roster,
        }
        normalised_games = []
        for game in games:
            item = dict(game)
            item.setdefault("playerId", pid)
            normalised_games.append(item)
        forecasts[pid] = normalised_games
        results[pid] = list(res)
        roster_rows.append({
            "playerId": pid, "sleeperId": f"s{pid}", "name": name,
            "snapshotStarter": True,
        })
    snapshot = {
        "schemaVersion": 1, "modelVersion": model, "scoringVersion": "s1",
        "scoringWeights": {"pts": 1.0}, "issuedAt": issued,
        "dataThrough": "2026-12-15", "leagueId": league,
        "leagueName": "Test League", "rosterId": roster,
        "currentWeek": 9, "people": people, "forecasts": forecasts,
        "results": results, "roster": roster_rows,
        "scheduleWeeksByDate": {"2026-12-14": 9},
        "sources": {"sleeper": {"status": "ok"}}, "state": "complete",
    }
    if not include_legacy_missing:
        snapshot.update({
            "forecastWeeks": [9], "weekOrder": [9],
            "scheduleCalendar": {
                "available": False, "reason": "NO_MATCHUP_BOUNDARY_REVISION",
                "revisionId": None, "boundaries": [], "verified": False,
                "provisional": True, "weekOrder": [],
            },
        })
    return snapshot


def _start_server(path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), cli_main.handler(str(path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _get(server, url):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
    try:
        connection.request("GET", url)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


class D14OpenApiContractTest(unittest.TestCase):
    _make_row = staticmethod(refresh_fixture.RefreshEntrypointTest._make_row)
    _seed_refresh_fixture = refresh_fixture.RefreshEntrypointTest._seed_refresh_fixture
    _layout = refresh_fixture.RefreshEntrypointTest._layout

    def setUp(self):
        self._tmp = _tempdir()
        self.tmp = Path(self._tmp.name)
        self.path = self.tmp / "legacy.sqlite3"
        db = service.connect(self.path)
        try:
            snap7 = _make_snapshot(
                "1", "7", "2026-12-16T11:00:00+00:00", "legacy-model-7", [
                    ("1001", "Test Player", "DEN", [
                        {"gameId": "g2", "date": "2026-12-18", "week": 9,
                         "tipoff": "2026-12-19T00:00:00Z",
                         "forecastBasis": "assumes_playing",
                         "availability": {"status": "unknown"},
                         "projectedFpts": {"p10": 1, "p25": 2, "p50": 3,
                                           "p75": 4, "p90": 5}},
                    ], [
                        {"gameId": "g1", "date": "2026-12-09", "fpts": 15.0,
                         "minutes": 33.0, "status": "played",
                         "scoringStatus": "scored"},
                    ]),
                    ("1002", "No Games", "DEN", [], []),
                ])
            snap7["people"]["2001"] = {
                "id": "2001", "name": "Opponent Player", "team": "DEN",
                "sleeperId": "3001", "fantasyRosterId": "8",
            }
            snap7["forecasts"]["2001"] = [{
                **snap7["forecasts"]["1001"][0], "playerId": "2001",
                "forecastId": "opponent-current", "_draws": [1.0, 3.0, 5.0],
                "_roleScenarioDraws": [2.0, 4.0, 6.0],
            }]
            role_scenario = {
                "gameId": "g2", "sourceForecastId": "opponent-current",
                "forecastBasis": "assumes_playing",
                "scenarios": {"currentRoleBaselineConversion": {
                    "projectedFpts": {"p10": 2, "p25": 3, "p50": 4, "p75": 5, "p90": 6},
                }},
            }
            snap7["forms"] = {
                "2001": {"scenarios": [role_scenario]},
                "1001": {"scenarios": [role_scenario]},
            }
            snap8 = _make_snapshot(
                "1", "8", "2026-12-16T12:00:00+00:00", "legacy-model-8", [
                    ("1001", "Test Player Eight", "LAL", [
                        {"gameId": "g9", "date": "2026-12-18", "week": 9,
                         "tipoff": "2026-12-19T00:00:00Z",
                         "forecastBasis": "assumes_playing",
                         "availability": {"status": "unknown"},
                         "projectedFpts": {"p10": 2, "p25": 3, "p50": 4,
                                           "p75": 5, "p90": 6}},
                    ], []),
                    ("2001", "Other Player", "LAL", [], []),
                ])
            for roster, snapshot in (("7", snap7), ("8", snap8)):
                db.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?)",
                    ("1", roster, snapshot["issuedAt"], service.pack(snapshot)))
            db.commit()
        finally:
            db.close()
        self.server, self.thread = _start_server(self.path)
        status, self.spec = _get(self.server, "/api/v1/openapi.json")
        self.assertEqual(status, 200)
        self.components = self.spec["components"]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def _validate(self, cases):
        failures = schema_failures(self.components, cases)
        self.assertEqual(failures, {}, json.dumps(failures, indent=1)[:4000])

    def test_served_openapi_documents_endpoints_and_query_parameters(self):
        paths = self.spec["paths"]
        expected = {
            "/api/v1/leagues/{leagueId}/rosters/{rosterId}/projections": "Roster",
            "/api/v1/leagues/{leagueId}/players/search": "PlayerSearch",
            "/api/v1/leagues/{leagueId}/players/{nbaPlayerId}/projections": "Player",
            "/api/v1/leagues/{leagueId}/players/{nbaPlayerId}/history": "History",
            "/api/v1/leagues/{leagueId}/evaluation": "EvaluationResponse",
            "/api/v1/leagues/{leagueId}/scorecard": "ScorecardResponse",
        }
        for path, schema_name in expected.items():
            ref = paths[path]["get"]["responses"]["200"]["content"][
                "application/json"]["schema"]["$ref"]
            self.assertEqual(ref, f"#/components/schemas/{schema_name}")
            self.assertNotEqual(ref, "#/components/schemas/Object")
        refresh_ref = paths["/api/v1/leagues/{leagueId}/refresh"]["post"][
            "responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
        self.assertEqual(refresh_ref, "#/components/schemas/Roster")
        for path in (
            "/api/v1/leagues/{leagueId}/players/search",
            "/api/v1/leagues/{leagueId}/players/{nbaPlayerId}/projections",
            "/api/v1/leagues/{leagueId}/players/{nbaPlayerId}/history",
        ):
            params = {p["name"]: p for p in paths[path]["get"]["parameters"]}
            self.assertIn("rosterId", params)
            self.assertEqual(params["rosterId"]["in"], "query")
            self.assertFalse(params["rosterId"]["required"])
            self.assertEqual(params["rosterId"]["schema"]["type"], "string")
        closing = {p["name"]: p
                   for p in paths["/api/v1/leagues/{leagueId}/closing"]["get"]["parameters"]}
        self.assertIn("asOf", closing)
        self.assertEqual(closing["asOf"]["in"], "query")
        self.assertEqual(closing["asOf"]["schema"]["format"], "date-time")
        # Schemas are present and not broad generic objects.
        for name in ("SnapshotMeta", "PlayerSearch", "PlayerIdentity",
                     "AdvancedContext", "RosterPlayer", "EvaluationResponse",
                     "ScorecardResponse", "VersionedCoverageEntry",
                     "ExclusionDetail", "MatchedComparison"):
            self.assertIn(name, self.components["schemas"])
        roster_props = self.components["schemas"]["Roster"]["properties"]
        self.assertEqual(roster_props["forecastWeeks"]["type"], ["array", "null"])
        self.assertEqual(roster_props["weekOrder"]["type"], ["array", "null"])
        self.assertIn("anyOf", roster_props["scheduleCalendar"])

    def test_matchup_player_selection_uses_one_snapshot(self):
        path = "/api/v1/leagues/1/rosters/7/projections"
        status, roster = _get(self.server, path)
        self.assertEqual(status, 200)
        self.assertEqual([row["playerId"] for row in roster["players"]], ["1001", "1002"])

        status, selected = _get(self.server, f"{path}?sleeperPlayerIds=3001,9999,3001")
        self.assertEqual(status, 200)
        self.assertEqual(selected["issuedAt"], roster["issuedAt"])
        self.assertEqual(selected["scoringWeights"], {"pts": 1.0})
        self.assertEqual(selected["unsupportedScoringKeys"], [])
        opponent, unresolved = selected["players"]
        self.assertEqual(opponent["player"]["name"], "Opponent Player")
        self.assertEqual(opponent["games"][0]["projectedFpts"]["p50"], 3)
        self.assertNotIn("roleScenarioFpts", opponent["games"][0])
        self.assertNotIn("matchupDraws", opponent["games"][0])
        self.assertNotIn("roleScenarioDraws", opponent["games"][0])
        self.assertNotIn("_roleScenarioDraws", opponent["games"][0])
        self.assertEqual(unresolved["sleeperId"], "9999")
        self.assertEqual(unresolved["coverage"], "unresolved_nba_identity")
        self.assertEqual(unresolved["games"], [])
        self.assertEqual(_get(self.server, f"{path}?sleeperPlayerIds=3001,bad")[0], 400)
        self._validate([("matchup-selection", "Roster", selected)])
        status, comparison = _get(
            self.server, f"{path}?sleeperPlayerIds=3001&includeRoleScenario=true&includeMatchupDraws=true")
        self.assertEqual(status, 200)
        game = comparison["players"][0]["games"][0]
        self.assertEqual(game["projectedFpts"]["p50"], 3)
        self.assertEqual(game["roleScenarioFpts"]["p50"], 4)
        self.assertEqual(game["matchupDraws"], [1.0, 3.0, 5.0])
        self.assertEqual(game["roleScenarioDraws"], [2.0, 4.0, 6.0])
        self._validate([("matchup-role-scenario", "Roster", comparison)])
        for flag in ("includeRoleScenario", "includeMatchupDraws"):
            status, single_opt_in = _get(self.server, f"{path}?sleeperPlayerIds=3001&{flag}=true")
            self.assertEqual(status, 200)
            self.assertNotIn("roleScenarioDraws", single_opt_in["players"][0]["games"][0])
        status, roster_with_role = _get(self.server, f"{path}?includeRoleScenario=true")
        self.assertEqual(status, 200)
        self.assertNotIn("roleScenarioFpts", roster_with_role["players"][0]["games"][0])
        self.assertEqual(_get(self.server, f"{path}?includeRoleScenario=bad")[0], 400)
        self.assertEqual(_get(self.server, f"{path}?includeMatchupDraws=bad")[0], 400)

    def test_legacy_snapshot_http_payloads_validate_and_select_roster(self):
        status, roster = _get(
            self.server, "/api/v1/leagues/1/rosters/7/projections")
        self.assertEqual(status, 200)
        self.assertIsNone(roster["forecastWeeks"])
        self.assertIsNone(roster["weekOrder"])
        self.assertIsNone(roster["scheduleCalendar"])
        self.assertEqual(roster["modelVersion"], "legacy-model-7")

        status, player = _get(
            self.server,
            "/api/v1/leagues/1/players/1001/projections?rosterId=7")
        self.assertEqual(status, 200)
        self.assertEqual(player["modelVersion"], "legacy-model-7")
        self.assertNotIn("advancedContext", player)
        weeks = player["weekCounts"]
        self.assertTrue(any(isinstance(w["week"], str) for w in weeks))
        self.assertTrue(any(w["scheduled"] is None and
                            w["provisionalScheduled"] is None and
                            w["provisionalScheduledGames"] is None and
                            w["scheduleVerified"] is None and
                            w["teamScheduledOneGame"] is None for w in weeks))

        status, empty = _get(
            self.server,
            "/api/v1/leagues/1/players/1002/projections?rosterId=7")
        self.assertEqual(status, 200)
        self.assertEqual(empty["coverage"], "no_upcoming_forecast")
        self.assertEqual(empty["games"], [])

        status, history_app = _get(
            self.server,
            "/api/v1/leagues/1/players/1001/history?lastN=10&window=appearances&rosterId=7")
        self.assertEqual(status, 200)
        status, history_team = _get(
            self.server,
            "/api/v1/leagues/1/players/1001/history?lastN=10&window=teamGames&rosterId=7")
        self.assertEqual(status, 200)
        self.assertEqual(history_app["window"], "appearances")
        self.assertEqual(history_team["window"], "teamGames")

        status, search7 = _get(
            self.server, "/api/v1/leagues/1/players/search?q=Test&rosterId=7")
        self.assertEqual(status, 200)
        status, search8 = _get(
            self.server, "/api/v1/leagues/1/players/search?q=Test&rosterId=8")
        self.assertEqual(status, 200)
        status, search_latest = _get(
            self.server, "/api/v1/leagues/1/players/search?q=Test")
        self.assertEqual(status, 200)
        self.assertEqual(search7["modelVersion"], "legacy-model-7")
        self.assertEqual(search8["modelVersion"], "legacy-model-8")
        self.assertEqual(search_latest["modelVersion"], "legacy-model-8")
        self.assertEqual([m["id"] for m in search7["matches"]], ["1001"])

        # Player projections and history honour roster selection too.
        status, player8 = _get(
            self.server,
            "/api/v1/leagues/1/players/1001/projections?rosterId=8")
        self.assertEqual(status, 200)
        self.assertEqual(player8["modelVersion"], "legacy-model-8")
        status, history8 = _get(
            self.server,
            "/api/v1/leagues/1/players/1001/history?rosterId=8")
        self.assertEqual(status, 200)
        self.assertEqual(history8["modelVersion"], "legacy-model-8")

        status, evaluation = _get(
            self.server, "/api/v1/leagues/1/evaluation?rosterId=7")
        self.assertEqual(status, 200)
        status, scorecard = _get(
            self.server, "/api/v1/leagues/1/scorecard?rosterId=7")
        self.assertEqual(status, 200)
        closing_as_of = quote("2026-12-16T11:00:00+00:00", safe="")
        status, closing = _get(
            self.server,
            f"/api/v1/leagues/1/closing?asOf={closing_as_of}")
        self.assertEqual(status, 200)
        self.assertEqual(closing["asOf"], "2026-12-16T11:00:00+00:00")

        self._validate([
            ("roster", "Roster", roster),
            ("player", "Player", player),
            ("player-empty", "Player", empty),
            ("player-roster8", "Player", player8),
            ("history-appearances", "History", history_app),
            ("history-teamGames", "History", history_team),
            ("search-roster7", "PlayerSearch", search7),
            ("search-roster8", "PlayerSearch", search8),
            ("evaluation", "EvaluationResponse", evaluation),
            ("scorecard", "ScorecardResponse", scorecard),
        ])

    def test_schema_accepts_missing_coverage_and_rejects_wrong_types(self):
        _, roster = _get(self.server, "/api/v1/leagues/1/rosters/7/projections")
        _, player = _get(
            self.server, "/api/v1/leagues/1/players/1001/projections?rosterId=7")
        _, history = _get(
            self.server,
            "/api/v1/leagues/1/players/1001/history?lastN=10&window=appearances&rosterId=7")
        _, search = _get(
            self.server, "/api/v1/leagues/1/players/search?q=Test&rosterId=7")
        _, evaluation = _get(
            self.server, "/api/v1/leagues/1/evaluation?rosterId=7")
        _, scorecard = _get(
            self.server, "/api/v1/leagues/1/scorecard?rosterId=7")

        # One-game week details, explicit verification and advanced context.
        one_game_player = copy.deepcopy(player)
        one_game_player["weekCounts"] = [{
            "week": 9, "scheduled": 1, "played": 0, "qualifying": 0,
            "missed": 0, "forecastGames": 1, "eligibleForecasts": 1,
            "minutesFloor": 10.0, "tentative": False,
            "scheduleVerified": True, "teamScheduledOneGame": True,
            "singleQualifyingAppearance": False,
            "oneEligibleGameRemaining": True,
            "provisionalScheduled": 0, "provisionalScheduledGames": 0,
            "scheduleAvailable": True, "scheduleSource": "verified",
            "scheduleVersion": "sched-1", "assignmentSources": ["verified"],
        }]
        advanced_context = {
            "available": True, "featureVersion": "advanced-player-1",
            "player": "1001", "asOf": "2026-12-16T11:00:00+00:00",
            "targetDate": "2026-12-18", "explanatoryOnly": True,
            "affectsDefaultForecast": False,
            "forecastGameId": "g2", "forecastDate": "2026-12-18",
            "rolling": {"window": {"gamesInWindow": 3}},
            "recentGames": [{
                "game": "g1", "player": "1001", "date": "2026-12-09",
                "availableFrom": "2026-12-09T12:00:00+00:00",
                "legacyEvidence": True, "retrospectiveApproximation": True,
                "missingFields": [], "unavailableFields": [], "imputedFields": [],
            }],
            "metadataKeys": [], "provenance": None, "fallback": None,
        }
        one_game_player["advancedContext"] = advanced_context
        one_game_history = copy.deepcopy(history)
        one_game_history["weekCounts"] = copy.deepcopy(one_game_player["weekCounts"])
        self._validate([
            ("one-game-player", "Player", one_game_player),
            ("one-game-history", "History", one_game_history),
        ])

        # Negative checks prove the schemas remain type-specific.
        bad_roster = copy.deepcopy(roster)
        bad_roster["forecastWeeks"] = {}
        bad_roster["scheduleCalendar"] = "invalid"
        bad_player = copy.deepcopy(player)
        bad_player["weekCounts"][0]["week"] = True
        bad_player["weekCounts"][0]["scheduleVerified"] = "false"
        bad_player["weekCounts"][0]["provisionalScheduled"] = -1
        bad_player["advancedContext"] = {
            "available": True, "featureVersion": "v", "player": "1001",
            "asOf": "2026-12-16T11:00:00+00:00", "explanatoryOnly": "yes",
            "affectsDefaultForecast": False, "recentGames": "invalid",
        }
        bad_history = copy.deepcopy(history)
        bad_history["weekCounts"][0]["provisionalScheduledGames"] = "two"
        bad_search = copy.deepcopy(search)
        bad_search["matches"] = {}
        bad_eval = copy.deepcopy(evaluation)
        bad_eval["models"] = {}
        bad_eval["threshold"] = "22"
        bad_scorecard = copy.deepcopy(scorecard)
        bad_scorecard["recordCount"] = "0"
        bad_scorecard["leadTimeBuckets"] = {}
        failures = schema_failures(self.components, [
            ("bad-roster", "Roster", bad_roster),
            ("bad-player", "Player", bad_player),
            ("bad-history", "History", bad_history),
            ("bad-search", "PlayerSearch", bad_search),
            ("bad-eval", "EvaluationResponse", bad_eval),
            ("bad-scorecard", "ScorecardResponse", bad_scorecard),
        ])
        for label in ("bad-roster", "bad-player", "bad-history", "bad-search",
                      "bad-eval", "bad-scorecard"):
            self.assertIn(label, failures, f"{label} should have schema errors")
        self.assertTrue(any("forecastWeeks" in e["path"] or
                            "scheduleCalendar" in e["path"]
                            for e in failures["bad-roster"]))
        self.assertTrue(any("scheduleVerified" in e["path"] or
                            "provisionalScheduled" in e["path"] or
                            "week" in e["path"]
                            for e in failures["bad-player"]))
        self.assertTrue(any("matches" in e["path"] for e in failures["bad-search"]))
        self.assertTrue(any("models" in e["path"] or "threshold" in e["path"]
                            for e in failures["bad-eval"]))
        self.assertTrue(any("recordCount" in e["path"] or
                            "leadTimeBuckets" in e["path"]
                            for e in failures["bad-scorecard"]))

    def _refresh_offline(self, db, fixture, now_text):
        pdf_path = self.tmp / "synthetic-report.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 synthetic contract fixture")
        fitted = {
            "through": fixture["coverage"], "modelVersion": service.VERSION,
            "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
            "countStats": [], "boxScoreCountStats": [],
        }
        completed = mock.Mock(stdout=self._layout().encode("utf-8"))
        with mock.patch.object(
                sources, "league_inputs",
                return_value=(fixture["settings"], fixture["rosters"],
                              fixture["directory"], "owner1")), \
                mock.patch.object(sources, "player_directory",
                                  return_value={"12345": "Test Player"}), \
                mock.patch.object(sources, "build_identity",
                                  return_value=(fixture["people"],
                                                fixture["bySleeper"])), \
                mock.patch.object(calibration, "fit_release",
                                  mock.Mock(return_value=fitted)), \
                mock.patch.object(sources.subprocess, "run",
                                  return_value=completed):
            return service._refresh(
                db, "1", "tester", offline=True, archive_dir=None,
                pdf=str(pdf_path), roster="7",
                now=service.ts(now_text), retention_days=None)

    def test_refreshed_payloads_validate_when_served_over_http(self):
        path = self.tmp / "refreshed.sqlite3"
        db = service.connect(path)
        try:
            fixture = self._seed_refresh_fixture(db)
            response = self._refresh_offline(
                db, fixture, "2026-12-10T18:00:00+00:00")
        finally:
            db.close()
        issues = schema_failures(self.components, [
            ("refresh-response", "Roster", response)])
        self.assertEqual(issues, {}, json.dumps(issues, indent=1)[:4000])
        self.assertEqual(response["forecastWeeks"], [8, 9])
        self.assertIsInstance(response["weekOrder"], list)
        self.assertIsInstance(response["scheduleCalendar"], dict)
        forecast = response["players"][0]["games"][0]
        self.assertEqual(forecast["forecastBasis"], "official_status_zero")
        self.assertEqual(forecast["availability"]["status"], "Out")
        self.assertEqual(forecast["availability"]["statusSource"],
                         "NBA_INJURY_REPORT")

        server, thread = _start_server(path)
        try:
            status, served_spec = _get(server, "/api/v1/openapi.json")
            self.assertEqual(status, 200)
            components = served_spec["components"]
            status, roster = _get(
                server, "/api/v1/leagues/1/rosters/7/projections")
            self.assertEqual(status, 200)
            status, player = _get(
                server, "/api/v1/leagues/1/players/12345/projections")
            self.assertEqual(status, 200)
            status, history_app = _get(
                server,
                "/api/v1/leagues/1/players/12345/history?lastN=10&window=appearances")
            self.assertEqual(status, 200)
            status, history_team = _get(
                server,
                "/api/v1/leagues/1/players/12345/history?lastN=10&window=teamGames")
            self.assertEqual(status, 200)
            status, search = _get(
                server,
                "/api/v1/leagues/1/players/search?q=Test&rosterId=7")
            self.assertEqual(status, 200)
            status, evaluation = _get(
                server, "/api/v1/leagues/1/evaluation")
            self.assertEqual(status, 200)
            status, scorecard = _get(
                server, "/api/v1/leagues/1/scorecard")
            self.assertEqual(status, 200)
            # Refreshed schedule coverage: provisional counts resolved while
            # verified count/one-game verification remain explicitly unknown.
            week8 = next(w for w in player["weekCounts"]
                         if str(w["week"]) == "8")
            self.assertIsNone(week8["scheduled"])
            self.assertEqual(week8["provisionalScheduled"], 2)
            self.assertFalse(week8["scheduleVerified"])
            self.assertIsNone(week8["teamScheduledOneGame"])
            failures = schema_failures(components, [
                ("roster", "Roster", roster),
                ("player", "Player", player),
                ("history-appearances", "History", history_app),
                ("history-teamGames", "History", history_team),
                ("search", "PlayerSearch", search),
                ("evaluation", "EvaluationResponse", evaluation),
                ("scorecard", "ScorecardResponse", scorecard),
            ])
            self.assertEqual(failures, {}, json.dumps(failures, indent=1)[:4000])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def _retained_db_path():
    for key in ("D14_RETAINED_DB", "FANTASY_PROJECTIONS_BASELINE_DB"):
        value = os.environ.get(key)
        if value and Path(value).is_file():
            return Path(value)
    candidate = (Path(__file__).resolve().parents[1] / "data" /
                 "player-projections.sqlite3")
    if candidate.is_file():
        return candidate
    return None


class D14RetainedSnapshotContractTest(unittest.TestCase):
    @unittest.skipUnless(_retained_db_path(), "no retained snapshot DB available")
    def test_copied_retained_snapshot_payloads_validate_over_http(self):
        source = _retained_db_path()
        tmp = _tempdir()
        try:
            target = Path(tmp.name) / "retained-copy.sqlite3"
            src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
            dst = sqlite3.connect(str(target))
            try:
                src.backup(dst)
            finally:
                src.close()
                dst.close()
            # Read the copy without allowing migration/backfill side effects
            # to obscure the retained snapshot bytes.
            server, thread = _start_server(target)
            try:
                status, spec = _get(server, "/api/v1/openapi.json")
                self.assertEqual(status, 200)
                components = spec["components"]
                conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
                try:
                    snaps = list(conn.execute(
                        "SELECT league, roster, issued, body FROM snapshots "
                        "ORDER BY issued"))
                finally:
                    conn.close()
                if not snaps:
                    self.skipTest("retained DB has no saved snapshots")
                league, roster, issued, body = snaps[-1]
                snapshot = service.unpack(bytes(body))
                pid = str(snapshot["roster"][0]["playerId"])
                status, roster_payload = _get(
                    server,
                    f"/api/v1/leagues/{league}/rosters/{roster}/projections")
                self.assertEqual(status, 200)
                status, player_payload = _get(
                    server,
                    f"/api/v1/leagues/{league}/players/{pid}/projections")
                self.assertEqual(status, 200)
                status, search_payload = _get(
                    server,
                    f"/api/v1/leagues/{league}/players/search?q=der&rosterId={roster}")
                self.assertEqual(status, 200)
                status, evaluation = _get(
                    server, f"/api/v1/leagues/{league}/evaluation")
                self.assertEqual(status, 200)
                status, scorecard = _get(
                    server, f"/api/v1/leagues/{league}/scorecard")
                self.assertEqual(status, 200)
                asof = quote(str(issued), safe="")
                status, history_app = _get(
                    server,
                    f"/api/v1/leagues/{league}/players/{pid}/history"
                    f"?lastN=10&window=appearances&asOf={asof}")
                self.assertEqual(status, 200)
                status, history_team = _get(
                    server,
                    f"/api/v1/leagues/{league}/players/{pid}/history"
                    f"?lastN=10&window=teamGames&asOf={asof}")
                self.assertEqual(status, 200)
                failures = schema_failures(components, [
                    ("retained-roster", "Roster", roster_payload),
                    ("retained-player", "Player", player_payload),
                    ("retained-search", "PlayerSearch", search_payload),
                    ("retained-evaluation", "EvaluationResponse", evaluation),
                    ("retained-scorecard", "ScorecardResponse", scorecard),
                    ("retained-history-app", "History", history_app),
                    ("retained-history-team", "History", history_team),
                ])
                self.assertEqual(failures, {}, json.dumps(failures, indent=1)[:4000])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
        finally:
            tmp.cleanup()


# Refresh request json

OMIT = object()
REFRESH_PATH = "/api/v1/leagues/1/refresh"
OBJECT_ERROR = "Refresh request body must be a JSON object"
NON_OBJECT_BODIES = (b"[]", b"null", b'"x"', b"123", b"-4.5", b"true", b"false")
CLEAN_RETENTION_ENV = {"FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS": ""}


def tempdir():
    return TemporaryDirectory(prefix="d41-")


def parse_http_response(raw):
    head, separator, body = raw.partition(b"\r\n\r\n")
    if not separator:
        raise AssertionError("incomplete HTTP response")
    lines = head.split(b"\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(b":")
        headers[name.decode("ascii").strip().lower()] = value.decode("ascii").strip()
    return status, headers, body


class RefreshRequestBodyTest(unittest.TestCase):
    def setUp(self):
        self.cli_main = cli_main
        self._tmp = tempdir()
        self.db_path = Path(self._tmp.name) / "api.db"
        db = service.connect(self.db_path)
        db.close()

    def tearDown(self):
        self._tmp.cleanup()

    def direct_handler(self, body=b"", *, host="127.0.0.1",
                       content_type="application/json", content_length=None,
                       extra_headers=None, command="POST", path=REFRESH_PATH):
        api_class = self.cli_main.handler(str(self.db_path))
        handler = api_class.__new__(api_class)
        headers = email.message.Message()
        if host is not None:
            headers["Host"] = host
        if content_type is not None:
            headers["Content-Type"] = content_type
        if content_length is None:
            content_length = len(body)
        if content_length is not OMIT:
            headers["Content-Length"] = str(content_length)
        for name, value in (extra_headers or {}).items():
            headers[name] = value
        handler.headers = headers
        handler.path = path
        handler.command = command
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        handler.requestline = f"{command} {path} HTTP/1.1"
        handler.request_version = "HTTP/1.1"
        handler.client_address = ("127.0.0.1", 12345)
        handler.log_message = lambda *args, **kwargs: None
        return handler

    def call_direct(self, body=b"", **options):
        handler = self.direct_handler(body, **options)
        handler.run_api()
        raw = handler.wfile.getvalue()
        self.assertTrue(raw, "handler did not write an HTTP response")
        status, headers, payload = parse_http_response(raw)
        self.assertEqual(int(headers["content-length"]), len(payload))
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(headers["cache-control"], "no-store")
        return status, json.loads(payload.decode("utf-8"))

    def assert_error_envelope(self, status, headers, payload, expected_status,
                              expected_message=None):
        self.assertEqual(status, expected_status)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(headers["cache-control"], "no-store")
        parsed = json.loads(payload)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(set(parsed), {"error"})
        self.assertIsInstance(parsed["error"], str)
        self.assertTrue(parsed["error"])
        if expected_message is not None:
            self.assertIn(expected_message, parsed["error"])
        return parsed

    def test_handle_api_rejects_non_object_bodies_with_value_error(self):
        with mock.patch.object(service, "connect") as connect_mock, \
                mock.patch.object(service, "refresh") as refresh_mock:
            for raw in NON_OBJECT_BODIES:
                with self.subTest(body=raw):
                    handler = self.direct_handler(raw)
                    with self.assertRaises(ValueError) as raised:
                        handler.handle_api()
                    self.assertIsNot(raised.exception, None)
                    self.assertNotIsInstance(raised.exception, AttributeError)
                    self.assertIn(OBJECT_ERROR, str(raised.exception))
                    self.assertEqual(handler.wfile.getvalue(), b"")
                    connect_mock.assert_not_called()
                    refresh_mock.assert_not_called()

    def test_direct_handler_rejects_non_object_bodies_with_json_400(self):
        with mock.patch.object(service, "connect") as connect_mock, \
                mock.patch.object(service, "refresh") as refresh_mock:
            for raw in NON_OBJECT_BODIES:
                with self.subTest(body=raw):
                    status, payload = self.call_direct(raw)
                    self.assertEqual(status, 400)
                    self.assertEqual(payload, {"error": OBJECT_ERROR})
                    connect_mock.assert_not_called()
                    refresh_mock.assert_not_called()

    def test_direct_handler_invalid_requests_return_json_error_envelopes(self):
        cases = [
            ("malformed_json", b"{", {}, 400, "Expecting property name"),
            ("empty_body", b"", {}, 400, "Invalid refresh body size"),
            ("missing_content_length", b"{}", {"content_length": OMIT}, 400,
             "Invalid refresh body size"),
            ("oversized_body", b"x" * 4097, {}, 400, "Invalid refresh body size"),
            ("oversized_declared_length", b"{}", {"content_length": 4097}, 400,
             "Invalid refresh body size"),
            ("wrong_content_type", b'{"username":"user"}',
             {"content_type": "text/plain"}, 403,
             "Use a local JSON client for refresh"),
            ("missing_content_type", b'{"username":"user"}',
             {"content_type": None}, 403,
             "Use a local JSON client for refresh"),
            ("origin_header", b'{"username":"user"}',
             {"extra_headers": {"Origin": "http://127.0.0.1"}}, 403,
             "Use a local JSON client for refresh"),
            ("missing_host", b'{"username":"user"}', {"host": None}, 403,
             "Use a loopback hostname"),
            ("wrong_host", b'{"username":"user"}', {"host": "example.com"}, 403,
             "Use a loopback hostname"),
            ("lookalike_host", b'{"username":"user"}',
             {"host": "localhost.example.com"}, 403,
             "Use a loopback hostname"),
            ("missing_username", b"{}", {}, 400,
             "A Sleeper username is required"),
            ("blank_username", b'{"username":""}', {}, 400,
             "A Sleeper username is required"),
            ("non_string_username", b'{"username":123}', {}, 400,
             "A Sleeper username is required"),
            ("long_username", json.dumps({"username": "u" * 65}).encode(), {}, 400,
             "A Sleeper username is required"),
            ("invalid_roster", b'{"username":"user","rosterId":"abc"}', {}, 400,
             "Invalid rosterId"),
            ("negative_retention", b'{"username":"user","retentionDays":-1}', {},
             400, "retentionDays"),
            ("boolean_retention", b'{"username":"user","retentionDays":true}', {},
             400, "retentionDays"),
            ("string_retention", b'{"username":"user","retentionDays":"14"}', {},
             400, "retentionDays"),
        ]
        with mock.patch.dict(os.environ, CLEAN_RETENTION_ENV), \
                mock.patch.object(service, "connect") as connect_mock, \
                mock.patch.object(service, "refresh") as refresh_mock:
            for name, body, options, expected_status, expected_message in cases:
                with self.subTest(case=name):
                    status, payload = self.call_direct(body, **options)
                    self.assertEqual(status, expected_status)
                    self.assertIsInstance(payload, dict)
                    self.assertEqual(set(payload), {"error"})
                    self.assertIn(expected_message, payload["error"])
                    connect_mock.assert_not_called()
                    refresh_mock.assert_not_called()

    def test_direct_handler_valid_object_reaches_stubbed_refresh(self):
        payloads = ({"league": "1", "published": True},
                    {"league": "1", "published": False})
        with mock.patch.dict(os.environ, CLEAN_RETENTION_ENV), \
                mock.patch.object(service, "refresh",
                                  side_effect=payloads) as refresh_mock:
            status, payload = self.call_direct(
                b'{"username":"user","rosterId":"7","retentionDays":0.5}',
                host="localhost:8000")
            self.assertEqual(status, 200)
            self.assertEqual(payload, payloads[0])

            status, payload = self.call_direct(b'{"username":"user"}')
            self.assertEqual(status, 200)
            self.assertEqual(payload, payloads[1])

            self.assertEqual(refresh_mock.call_count, 2)
            first_args, first_kwargs = refresh_mock.call_args_list[0]
            self.assertEqual(first_args[1:], ("1", "user"))
            self.assertIsNotNone(first_args[0])
            self.assertEqual(first_kwargs, {"roster": "7", "retention_days": 0.5})
            second_args, second_kwargs = refresh_mock.call_args_list[1]
            self.assertEqual(second_args[1:], ("1", "user"))
            self.assertEqual(second_kwargs, {"roster": None, "retention_days": None})

    def test_unexpected_attribute_error_is_not_masked(self):
        with mock.patch.object(service, "connect", return_value=mock.Mock()), \
                mock.patch.object(service, "refresh",
                                  side_effect=AttributeError("simulated handler bug")):
            handler = self.direct_handler(b'{"username":"user"}')
            with self.assertRaises(AttributeError) as raised:
                handler.run_api()
            self.assertIn("simulated handler bug", str(raised.exception))
            self.assertEqual(handler.wfile.getvalue(), b"")

    def http_request(self, connection, method, path, body=None, headers=None,
                     skip_host=False):
        if skip_host:
            connection.putrequest(method, path, skip_host=True,
                                  skip_accept_encoding=True)
            for name, value in (headers or {}).items():
                connection.putheader(name, value)
            if body is not None:
                connection.putheader("Content-Length", str(len(body)))
            connection.endheaders(body)
        else:
            connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        payload = response.read()
        response_headers = {name.lower(): value for name, value in response.getheaders()}
        return response.status, response_headers, payload

    def test_http_loopback_refresh_validation_keeps_server_usable(self):
        try:
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0), self.cli_main.handler(str(self.db_path)))
        except OSError as error:
            self.skipTest(f"loopback HTTP server unavailable: {error}")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.server_port, timeout=5)
        payload = {"league": "1", "published": True}
        try:
            with mock.patch.dict(os.environ, CLEAN_RETENTION_ENV), \
                    mock.patch.object(service, "refresh",
                                      return_value=payload) as refresh_mock:
                for raw in NON_OBJECT_BODIES:
                    with self.subTest(body=raw):
                        status, headers, body = self.http_request(
                            connection, "POST", REFRESH_PATH, raw,
                            {"Content-Type": "application/json"})
                        parsed = self.assert_error_envelope(
                            status, headers, body, 400, OBJECT_ERROR)
                        self.assertEqual(parsed, {"error": OBJECT_ERROR})

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b"{",
                    {"Content-Type": "application/json"})
                self.assert_error_envelope(status, headers, body, 400,
                                           "Expecting property name")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b"",
                    {"Content-Type": "application/json"})
                self.assert_error_envelope(status, headers, body, 400,
                                           "Invalid refresh body size")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b"x" * 4097,
                    {"Content-Type": "application/json"})
                self.assert_error_envelope(status, headers, body, 400,
                                           "Invalid refresh body size")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b'{"username":"user"}',
                    {"Content-Type": "text/plain"})
                self.assert_error_envelope(status, headers, body, 403,
                                           "Use a local JSON client for refresh")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b'{"username":"user"}',
                    {"Content-Type": "application/json",
                     "Origin": "http://127.0.0.1"})
                self.assert_error_envelope(status, headers, body, 403,
                                           "Use a local JSON client for refresh")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b'{"username":"user"}',
                    {"Content-Type": "application/json", "Host": "example.com"})
                self.assert_error_envelope(status, headers, body, 403,
                                           "Use a loopback hostname")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b'{"username":"user"}',
                    {"Content-Type": "application/json"}, skip_host=True)
                self.assert_error_envelope(status, headers, body, 403,
                                           "Use a loopback hostname")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b"{}",
                    {"Content-Type": "application/json"})
                self.assert_error_envelope(status, headers, body, 400,
                                           "A Sleeper username is required")

                refresh_mock.assert_not_called()
                status, headers, body = self.http_request(
                    connection, "GET", "/api/health")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body),
                                 {"status": "ok", "schemaVersion": 1})

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH,
                    json.dumps({"username": "user", "rosterId": "7"}).encode(),
                    {"Content-Type": "application/json"})
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body), payload)
                self.assertEqual(refresh_mock.call_count, 1)
                args, kwargs = refresh_mock.call_args
                self.assertEqual(args[1:], ("1", "user"))
                self.assertEqual(kwargs, {"roster": "7", "retention_days": None})

                status, headers, body = self.http_request(
                    connection, "GET", "/api/health")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body),
                                 {"status": "ok", "schemaVersion": 1})
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
