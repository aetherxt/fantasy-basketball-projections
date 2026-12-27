"""D40 regression tests: advanced-context target game uses local ET game dates.

Synthetic fixtures only; no network and no production database files are used.
"""
from __future__ import annotations

import copy
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import service

PID = "1627750"
LEAGUE = "1"
ROSTER = "7"
TEAM_DEN_ID = "1610612743"
ISSUED_2000_ET = "2026-12-11T01:00:00+00:00"  # 2026-12-10 20:00 ET


def _person(pid=PID, *, team="DEN", nba_team_id=TEAM_DEN_ID):
    person = {"id": str(pid), "name": "Synthetic Player", "team": team}
    if nba_team_id is not None:
        person["nbaTeamId"] = nba_team_id
    return person


def _game(game_id, day, opponent="LAL", tipoff=None, **extra):
    game = {
        "gameId": game_id,
        "date": day,
        "week": 10,
        "opponent": opponent,
        "forecastBasis": "assumes_playing",
        "projectedFpts": {"p50": 30.0},
    }
    if tipoff is not None:
        game["tipoff"] = tipoff
    game.update(extra)
    return game


def _snapshot(issued, forecasts, pid=PID, **person_kwargs):
    return {
        "schemaVersion": 1,
        "leagueId": LEAGUE,
        "leagueName": "Synthetic League",
        "rosterId": ROSTER,
        "issuedAt": issued,
        "currentWeek": 10,
        "season": "2026",
        "scoringVersion": "s1",
        "scoringWeights": {"pts": 1.0},
        "scheduleWeeksByDate": {},
        "scheduleVersion": None,
        "people": {str(pid): _person(pid, **person_kwargs)},
        "forecasts": {str(pid): copy.deepcopy(forecasts)},
        "results": {str(pid): []},
        "roster": [{"playerId": str(pid)}],
        "weekSchedule": {},
    }


def _lookup_result(target_date):
    return {
        "available": True,
        "explanatoryOnly": True,
        "affectsDefaultForecast": False,
        "targetDate": target_date,
        "rolling": {"targetDate": target_date, "window": {"gamesInWindow": 3}},
        "recentGames": [],
    }


_UNSET = object()


def _capturing_lookup(calls, payload=_UNSET, error=None):
    def fake(db, player, **kwargs):
        calls.append({"db": db, "player": player, **kwargs})
        if error is not None:
            raise error
        if payload is not _UNSET:
            return copy.deepcopy(payload)
        return _lookup_result(kwargs.get("target_date"))

    return fake


def _attach(value, pid=PID, response=None, payload=_UNSET, error=None):
    calls = []
    if response is None:
        response = {
            "player": copy.deepcopy(value["people"][str(pid)]),
            "games": copy.deepcopy(value["forecasts"].get(str(pid), [])),
        }
    stub = _capturing_lookup(calls, payload=payload, error=error)
    with mock.patch("fantasy_projections.advanced_stats.lookup_player",
                    side_effect=stub):
        result = service.attach_advanced_context(None, value, pid, response)
    return result, response, calls


def _assert_selected(testcase, result, calls, *, game_id, date_text, opponent,
                     issued, team=TEAM_DEN_ID):
    testcase.assertEqual(len(calls), 1, calls)
    call = calls[0]
    testcase.assertEqual(call["player"], PID)
    testcase.assertEqual(call["as_of"], issued)
    testcase.assertEqual(call["target_date"], date_text)
    testcase.assertEqual(call["game"], game_id)
    testcase.assertEqual(call["opponent"], opponent)
    testcase.assertEqual(call["recent"], 5)
    if team is not None:
        testcase.assertEqual(call["team"], team)
    context = result.get("advancedContext")
    testcase.assertIsInstance(context, dict)
    testcase.assertTrue(context["explanatoryOnly"])
    testcase.assertFalse(context["affectsDefaultForecast"])
    testcase.assertEqual(context["forecastGameId"], game_id)
    testcase.assertEqual(context["forecastDate"], date_text)
    testcase.assertEqual(context["rolling"]["targetDate"], date_text)
    if "targetDate" in context:
        testcase.assertEqual(context["targetDate"], date_text)


class AdvancedContextTargetSelectionTest(unittest.TestCase):
    def test_2000_et_issue_selects_unplayed_same_et_date_game(self):
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(ISSUED_2000_ET, games)
        response = {
            "player": copy.deepcopy(value["people"][PID]),
            "games": copy.deepcopy(games),
        }
        value_before = json.dumps(value, sort_keys=True)
        games_before = copy.deepcopy(response["games"])
        result, returned, calls = _attach(value, response=response)
        self.assertIs(returned, result)
        self.assertEqual(json.dumps(value, sort_keys=True), value_before)
        self.assertEqual(response["games"], games_before)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=ISSUED_2000_ET)

    def test_response_without_games_uses_snapshot_forecast_rows(self):
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(ISSUED_2000_ET, games)
        response = {"player": copy.deepcopy(value["people"][PID])}
        result, _, calls = _attach(value, response=response)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=ISSUED_2000_ET)

    def test_daytime_issue_before_any_game_date_selects_earliest(self):
        issued = "2026-12-10T15:00:00+00:00"  # 10:00 ET
        games = [
            _game("g1", "2026-12-12", "BOS"),
            _game("g2", "2026-12-14", "NYK"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-12",
            opponent="BOS", issued=issued)

    def test_same_et_date_completed_early_game_skips_to_later_same_day_game(self):
        issued = ISSUED_2000_ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T00:00:00+00:00"),
            _game("g2", "2026-12-10", "BOS", "2026-12-11T04:00:00+00:00"),
            _game("g3", "2026-12-12", "NYK", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g2", date_text="2026-12-10",
            opponent="BOS", issued=issued)

    def test_issue_after_tipoff_selects_next_game(self):
        issued = "2026-12-11T04:00:00+00:00"  # 23:00 ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g2", date_text="2026-12-12",
            opponent="BOS", issued=issued)
        # Tipoff equal to the issue instant is not strictly upcoming.
        boundary = "2026-12-11T03:00:00+00:00"
        boundary_value = _snapshot(boundary, games)
        result2, _, calls2 = _attach(boundary_value)
        _assert_selected(
            self, result2, calls2, game_id="g2", date_text="2026-12-12",
            opponent="BOS", issued=boundary)

    def test_verified_tipoff_overrides_scheduled_tipoff(self):
        issued = ISSUED_2000_ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T04:00:00+00:00",
                  verifiedTipoff="2026-12-11T00:30:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g2", date_text="2026-12-12",
            opponent="BOS", issued=issued)
        delayed = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T00:00:00+00:00",
                  verifiedTipoff="2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        delayed_value = _snapshot(issued, delayed)
        result2, _, calls2 = _attach(delayed_value)
        _assert_selected(
            self, result2, calls2, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=issued)

    def test_et_date_conversion_respects_daylight_saving_time(self):
        issued = "2026-07-11T00:30:00+00:00"  # 2026-07-10 20:30 EDT
        games = [
            _game("g1", "2026-07-10", "LAL", "2026-07-11T02:00:00+00:00"),
            _game("g2", "2026-07-12", "BOS", "2026-07-12T00:00:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-07-10",
            opponent="LAL", issued=issued)

    def test_late_completed_previous_et_day_game_skipped_and_absent_case(self):
        issued = "2026-12-10T12:00:00+00:00"  # 07:00 ET 12-10
        completed = _game(
            "g_late", "2026-12-09", "LAL", "2026-12-10T03:00:00+00:00")
        upcoming = _game(
            "g_next", "2026-12-10", "BOS", "2026-12-11T00:30:00+00:00")
        later = _game(
            "g_later", "2026-12-12", "NYK", "2026-12-12T00:30:00+00:00")
        value = _snapshot(issued, [completed, upcoming, later])
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g_next", date_text="2026-12-10",
            opponent="BOS", issued=issued)
        absent_value = _snapshot(issued, [upcoming, later])
        result2, _, calls2 = _attach(absent_value)
        _assert_selected(
            self, result2, calls2, game_id="g_next", date_text="2026-12-10",
            opponent="BOS", issued=issued)

    def test_date_only_legacy_issued_at_and_date_only_games(self):
        games = [
            _game("g1", "2026-12-10", "LAL"),
            _game("g2", "2026-12-12", "BOS"),
        ]
        value = _snapshot("2026-12-10", games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued="2026-12-10")
        value_next = _snapshot("2026-12-11", games)
        result2, _, calls2 = _attach(value_next)
        _assert_selected(
            self, result2, calls2, game_id="g2", date_text="2026-12-12",
            opponent="BOS", issued="2026-12-11")
        value_full = _snapshot(ISSUED_2000_ET, games)
        result3, _, calls3 = _attach(value_full)
        _assert_selected(
            self, result3, calls3, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=ISSUED_2000_ET)

    def test_timestamp_game_date_spelling_normalizes_to_et_date(self):
        issued = ISSUED_2000_ET
        games = [_game("g1", "2026-12-11T01:00:00+00:00", "LAL")]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=issued)

    def test_missing_date_uses_tipoff_et_date_and_handles_missing_both(self):
        issued = ISSUED_2000_ET
        undated = _game("g_undated", None, "LAL", "2026-12-11T03:00:00+00:00")
        del undated["date"]
        later = _game(
            "g_later", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00")
        value = _snapshot(issued, [undated, later])
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g_undated", date_text="2026-12-10",
            opponent="LAL", issued=issued)
        missing_no_tip = {"gameId": "g_unknown", "opponent": "NYK"}
        value2 = _snapshot(issued, [missing_no_tip, later])
        result2, _, calls2 = _attach(value2)
        _assert_selected(
            self, result2, calls2, game_id="g_later", date_text="2026-12-12",
            opponent="BOS", issued=issued)
        value3 = _snapshot(issued, [missing_no_tip])
        result3, _, calls3 = _attach(value3)
        _assert_selected(
            self, result3, calls3, game_id="g_unknown", date_text=None,
            opponent="NYK", issued=issued)

    def test_all_past_games_preserve_last_stored_fallback(self):
        issued = "2026-12-13T12:00:00+00:00"  # 07:00 ET 12-13
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T00:30:00+00:00"),
            _game("g2", "2026-12-11", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g2", date_text="2026-12-11",
            opponent="BOS", issued=issued)

    def test_stored_forecast_order_preserved_for_equal_date_legacy_rows(self):
        issued = "2026-12-10T15:00:00+00:00"
        games = [
            _game("g_first", "2026-12-12", "LAL"),
            _game("g_second", "2026-12-12", "BOS"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g_first", date_text="2026-12-12",
            opponent="LAL", issued=issued)

    def test_team_falls_back_to_person_team_when_nba_team_id_absent(self):
        games = [_game("g1", "2026-12-12", "BOS")]
        value = _snapshot(
            "2026-12-10T15:00:00+00:00", games, nba_team_id=None, team="DEN")
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-12",
            opponent="BOS", issued="2026-12-10T15:00:00+00:00", team="DEN")

    def test_stub_payload_target_fields_are_normalized_to_selected_game(self):
        issued = ISSUED_2000_ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        stale_payload = {
            "available": True,
            "explanatoryOnly": True,
            "affectsDefaultForecast": False,
            "targetDate": "2099-01-01",
            "rolling": {"targetDate": "2099-01-01"},
            "recentGames": [],
        }
        result, _, calls = _attach(value, payload=stale_payload)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=issued)

    def test_empty_or_non_list_forecasts_return_unchanged_without_lookup(self):
        issued = "2026-12-10T15:00:00+00:00"
        cases = [
            (_snapshot(issued, []), {"player": _person(), "games": []}),
            (_snapshot(issued, []), {"player": _person(), "games": None}),
            (_snapshot(issued, []), {"player": _person()}),
            (_snapshot(issued, []), {"player": _person(), "games": "not-a-list"}),
        ]
        value_games = _snapshot(
            ISSUED_2000_ET,
            [{"gameId": "g1", "date": "2026-12-12", "opponent": "BOS"}])
        value_games["issuedAt"] = ""
        cases.append((
            value_games,
            {"player": _person(),
             "games": [{"gameId": "g1", "date": "2026-12-12", "opponent": "BOS"}]}))
        for value, response in cases:
            before = copy.deepcopy(response)
            stub = mock.Mock(side_effect=AssertionError("lookup must not run"))
            with mock.patch("fantasy_projections.advanced_stats.lookup_player", stub):
                returned = service.attach_advanced_context(None, value, PID, response)
            self.assertIs(returned, response)
            self.assertEqual(response, before)
            self.assertNotIn("advancedContext", response)
            stub.assert_not_called()

    def test_unavailable_malformed_or_failed_lookup_returns_unchanged_response(self):
        issued = ISSUED_2000_ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        payloads = [
            {"available": False, "explanatoryOnly": True,
             "affectsDefaultForecast": False,
             "rolling": {"targetDate": "2026-12-10"}, "recentGames": []},
            None,
            "not-a-dict",
            [],
            {"available": True},
            {"available": True, "rolling": None},
            {"available": True, "rolling": "not-a-dict"},
            {"rolling": {"targetDate": "2026-12-10"}},
        ]
        for payload in payloads:
            response = {
                "player": copy.deepcopy(value["people"][PID]),
                "games": copy.deepcopy(games),
            }
            before = copy.deepcopy(response)
            result, returned, calls = _attach(value, response=response, payload=payload)
            self.assertIs(result, response)
            self.assertEqual(response, before)
            self.assertNotIn("advancedContext", response)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["game"], "g1")
            self.assertEqual(calls[0]["target_date"], "2026-12-10")
            self.assertEqual(calls[0]["as_of"], issued)
        response = {
            "player": copy.deepcopy(value["people"][PID]),
            "games": copy.deepcopy(games),
        }
        before = copy.deepcopy(response)
        result, returned, calls = _attach(
            value, response=response, error=RuntimeError("synthetic failure"))
        self.assertIs(result, response)
        self.assertEqual(response, before)
        self.assertNotIn("advancedContext", response)
        self.assertEqual(calls[0]["game"], "g1")
        self.assertEqual(calls[0]["as_of"], issued)


class PublicPlayerLookupIntegrationTest(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory(
            prefix="d40-test-")
        self.db_path = Path(self._temp.name) / "d40.sqlite3"
        self.db = service.connect(self.db_path)
        self.issued = ISSUED_2000_ET
        self.games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        self.snapshot = _snapshot(self.issued, self.games)
        self.db.execute(
            "INSERT OR REPLACE INTO snapshots(league,roster,issued,body) "
            "VALUES (?,?,?,?)",
            (LEAGUE, ROSTER, self.issued, service.pack(self.snapshot)))
        self.db.commit()
        self.value = service.snapshot(self.db, LEAGUE, ROSTER)

    def tearDown(self):
        self.db.close()
        self._temp.cleanup()

    def test_cli_player_lookup_selects_same_et_date_game(self):
        from . import __main__ as main_module

        calls = []
        stub = _capturing_lookup(calls)
        buffer = io.StringIO()
        with mock.patch.object(sys, "argv", [
                "fantasy-projections", "--db", str(self.db_path),
                "player-lookup", "--league", LEAGUE, "--roster", ROSTER,
                "--player", PID]):
            with mock.patch(
                    "fantasy_projections.advanced_stats.lookup_player",
                    side_effect=stub):
                with redirect_stdout(buffer):
                    main_module.cli()
        payload = json.loads(buffer.getvalue())
        self.assertEqual([g["gameId"] for g in payload["games"]], ["g1", "g2"])
        _assert_selected(
            self, payload, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=self.issued)

    def test_http_player_lookup_route_selects_same_et_date_game(self):
        from . import __main__ as main_module

        calls = []
        stub = _capturing_lookup(calls)
        api_class = main_module.handler(str(self.db_path))
        instance = api_class.__new__(api_class)
        instance.path = (
            f"/api/v1/leagues/{LEAGUE}/players/{PID}/projections"
            f"?rosterId={ROSTER}")
        instance.command = "GET"
        instance.headers = {"Host": "127.0.0.1"}
        replies = []
        instance.reply = lambda data, status=200: replies.append((data, status))
        with mock.patch(
                "fantasy_projections.advanced_stats.lookup_player",
                side_effect=stub):
            instance.run_api()
        self.assertEqual(len(replies), 1)
        payload, status = replies[0]
        self.assertEqual(status, 200)
        self.assertEqual([g["gameId"] for g in payload["games"]], ["g1", "g2"])
        _assert_selected(
            self, payload, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=self.issued)


if __name__ == "__main__":
    unittest.main()
