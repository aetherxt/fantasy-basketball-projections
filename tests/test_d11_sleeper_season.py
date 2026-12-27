"""D11 default Sleeper league-discovery season resolution tests.

Synthetic local Sleeper response fixtures only: no live network dependency.
The tests freeze October/January dates, both sides of the July 1 season-label
rollover, explicit past/future overrides, offseason behavior, per-league
season identity and refresh season/scoring validation.
"""
from __future__ import annotations

import contextlib
import copy
import http.client
import io
import json
import sys
import threading
import unittest
from datetime import date, datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import __main__ as cli_main
from . import calibration, service, sources
from .model import scoring_version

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
                    ["fantasy_projections", "leagues", *args]), \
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


if __name__ == "__main__":
    unittest.main()
