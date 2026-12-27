"""D14 saved forecast JSON/OpenAPI 3.1 response-contract regression tests.

Validates legacy saved-snapshot and refreshed HTTP payloads against the OpenAPI
3.1 JSON Schema 2020-12 schemas served over HTTP with a standards-compliant
validator, covers missing/null legacy fields, schedule-coverage semantics,
one-game weeks, advanced-context cases, documented query parameters and
negative type checks. Fixtures are synthetic contract-only unless explicitly
using a copied retained snapshot.
"""
from __future__ import annotations

import copy
import http.client
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.parse import quote

from . import calibration, service, sources
from . import __main__ as cli_main
from . import test_injury_report_history as refresh_fixture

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


if __name__ == "__main__":
    unittest.main()
