"""A19a Lock-In game-set coverage regression tests.

All databases, snapshots, schedules and outcomes in this module are synthetic
temporary fixtures.  They exercise the shared coverage contract across the
comparison APIs, saved decisions and finalization, and weekly replay/evaluation
without writing to the tracks' read-only baseline data.
"""
import copy
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import (form_replay as fr, game_sets, lock_in, replay_origin, schedule,
               service, test_projections, weekly_validation)
from .context import TeamHistory
from .model import comparisons
from .service import connect
from .test_form_replay import (
    AUDIT_WEIGHTS, LEAGUE, ROSTER, TEAM_NUMERIC, WEIGHTS, _artifacts,
    _exact_resolver, _origin, _played_row, _record_decision, _rows_for,
    _save_final, _schedule, _scheduled_game)
from .test_projections import (
    lock_game, lock_save_snapshot, lock_snapshot)


_UNSET = object()


def _game(game_id, *, week=8, day="2026-12-12", basis="assumes_playing",
          draws=(10, 20, 30, 40), forecast_id=None):
    game = {"gameId": game_id, "week": week, "date": day,
            "forecastBasis": basis}
    if forecast_id is not None:
        game["forecastId"] = forecast_id
    if draws is not _UNSET:
        game["_draws"] = list(draws) if draws is not None else None
    return game


def _assert_schema(testcase, coverage):
    testcase.assertIsInstance(coverage, dict)
    testcase.assertEqual(coverage.get("schemaVersion"),
                         game_sets.COVERAGE_SCHEMA_VERSION)
    testcase.assertEqual(coverage.get("semanticsVersion"),
                         game_sets.SEMANTICS_VERSION)
    testcase.assertEqual(game_sets.COVERAGE_SCHEMA_VERSION,
                         "lockin-game-set-coverage-1")
    testcase.assertEqual(game_sets.SEMANTICS_VERSION,
                         "lockin-game-set-semantics-1")


class GameSetComparisonCoverageTest(unittest.TestCase):
    def test_audit_mixed_known_and_unknown_request_is_explicit_partial(self):
        g1 = _game("0022600001", day="2026-12-11", draws=(10, 20, 30, 40))
        items = comparisons([g1], 20, 8,
                            ["0022600001", "0022600999"])
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["pBeatsScoreIfPlaysSelectedGames"], 0.5)
        self.assertEqual(item["selectedGameIds"], ["0022600001"])
        self.assertEqual(item["usableGameIds"], ["0022600001"])
        self.assertEqual(item["unrecognizedGameIds"], ["0022600999"])
        self.assertEqual(item["missingGameIds"], ["0022600999"])
        self.assertEqual(item["requestedGameIds"],
                         ["0022600001", "0022600999"])
        self.assertEqual(item["requestedGameIdsRaw"],
                         ["0022600001", "0022600999"])
        self.assertEqual(item["requestedGameSetSource"], "explicit")
        self.assertEqual(item["omittedGameIds"], ["0022600999"])
        self.assertEqual(item["omitted"], [{
            "gameId": "0022600999",
            "reason": "unrecognized_game_id",
            "detail": ("game ID was not found in the requested forecast, "
                       "schedule, or other player forecasts"),
        }])
        self.assertEqual(item["omittedByReason"],
                         {"unrecognized_game_id": ["0022600999"]})
        self.assertEqual(item["coverageStatus"], "partial")
        self.assertTrue(item["partial"])
        self.assertFalse(item["complete"])
        self.assertEqual(item["probabilityStatus"], "available")
        self.assertEqual(item["probabilityGameIds"], ["0022600001"])
        self.assertEqual(item["games"],
                         [{"gameId": "0022600001",
                           "pBeatsScoreIfPlays": 0.5}])
        # Existing baseline comparison fields and quantiles are unchanged.
        self.assertEqual(item["weeklyBestIfPlays"], {
            "p10": 13.0, "p25": 17.5, "p50": 25.0, "p75": 32.5, "p90": 37.0})
        self.assertEqual(item["pathModelVersion"],
                         "weekly-lockin-independent-2")
        self.assertEqual(item["dependence"],
                         "independent_played_game_draws")
        coverage = item["gameSetCoverage"]
        _assert_schema(self, coverage)
        self.assertEqual(coverage["counts"]["requested"], 2)
        self.assertEqual(coverage["counts"]["usable"], 1)
        self.assertEqual(coverage["counts"]["omitted"], 1)
        self.assertEqual(coverage["counts"]["unrecognized"], 1)
        self.assertEqual(coverage["reasonCodes"],
                         ["usable", "unrecognized_game_id"])

    def test_explicit_empty_request_preserves_baseline_empty_output(self):
        g1 = _game("g1")
        self.assertEqual(comparisons([g1], 20, 8, selected_ids=[]), [])
        self.assertEqual(comparisons([g1], 20, 8, []), [])
        self.assertEqual(comparisons([], 20, 8), [])

    def test_no_selected_game_unknown_only_and_unavailable_week(self):
        g1 = _game("g1")
        for week in (8, None):
            item = comparisons([g1], 20, week,
                               selected_ids=["nope"])[0]
            self.assertEqual(item["requestedGameIds"], ["nope"])
            self.assertEqual(item["usableGameIds"], [])
            self.assertEqual(item["selectedGameIds"], [])
            self.assertEqual(item["probabilityGameIds"], [])
            self.assertEqual(item["missingGameIds"], ["nope"])
            self.assertEqual(item["unrecognizedGameIds"], ["nope"])
            self.assertIsNone(item["pBeatsScoreIfPlaysSelectedGames"])
            self.assertIsNone(item["weeklyBestIfPlays"])
            self.assertEqual(item["games"], [])
            self.assertEqual(item["coverageStatus"], "unavailable")
            self.assertEqual(item["probabilityStatus"], "unavailable")
            self.assertFalse(item["complete"])
            self.assertFalse(item["partial"])
            self.assertEqual(item["omitted"][0]["reason"],
                             "unrecognized_game_id")
            _assert_schema(self, item["gameSetCoverage"])

    def test_intentional_explicit_subset_is_complete_not_missing_unrequested(self):
        g1 = _game("g1", draws=(20, 25, 30, 35))
        g2 = _game("g2", draws=(1, 2, 3, 4))
        item = comparisons([g1, g2], 22, 8, selected_ids=["g1"])[0]
        self.assertEqual(item["requestedGameIds"], ["g1"])
        self.assertEqual(item["requestedGameSetSource"], "explicit")
        self.assertEqual(item["selectedGameIds"], ["g1"])
        self.assertEqual(item["usableGameIds"], ["g1"])
        self.assertEqual(item["missingGameIds"], [])
        self.assertEqual(item["omittedGameIds"], [])
        self.assertEqual(item["omitted"], [])
        self.assertEqual(item["coverageStatus"], "complete")
        self.assertTrue(item["complete"])
        self.assertFalse(item["partial"])
        self.assertEqual(item["pBeatsScoreIfPlaysSelectedGames"], 0.75)
        self.assertEqual(item["probabilityStatus"], "available")
        self.assertEqual(item["probabilityGameIds"], ["g1"])
        self.assertNotIn("g2", item["gameSetCoverage"]["requestedGameIds"])

    def test_wrong_week_date_filter_context_and_duplicates(self):
        g1 = _game("g1", week=8, day="2026-12-11",
                   draws=(20, 25, 30, 35))
        g8 = _game("g8", week=9, day="2026-12-12", draws=(20,))
        wrong = comparisons([g1, g8], 22, 8, selected_ids=["g1", "g8"])[0]
        self.assertEqual(wrong["wrongWeekGameIds"], ["g8"])
        self.assertEqual(wrong["missingGameIds"], ["g8"])
        self.assertEqual(wrong["omitted"][0]["reason"], "wrong_week")
        self.assertEqual(wrong["coverageStatus"], "partial")
        self.assertEqual(wrong["pBeatsScoreIfPlaysSelectedGames"], 0.75)

        # Context can supply wrong-week evidence when the input selection is
        # narrower than the player's full forecasts; date filtering takes
        # precedence over wrong-week classification when a dateRange is given.
        context = {
            "playerGames": [
                g1,
                {**g8, "date": "2026-12-18"},
                _game("g_date", week=9, day="2026-12-18", draws=(20,)),
            ],
            "scheduleGamesById": {
                "g_player": {"gameId": "g_player", "week": 8,
                             "date": "2026-12-12", "homeTeamId": "1",
                             "awayTeamId": "2"},
                "g_other": {"gameId": "g_other", "week": 8,
                            "date": "2026-12-12", "homeTeamId": "2",
                            "awayTeamId": "3"},
            },
            "playerTeams": ["1"],
            "otherPlayerGameIds": ["g_other_forecast"],
            "dateRange": {"start": "2026-12-10", "end": "2026-12-12"},
        }
        ctx_item = comparisons(
            [g1], 22, 8,
            selected_ids=["g1", "g8", "g_date", "g_player", "g_other",
                          "g_other_forecast", "g_unknown"],
            game_set_context=context)[0]
        self.assertEqual(ctx_item["dateFilteredGameIds"], ["g8", "g_date"])
        self.assertEqual(ctx_item["playerForecastUnavailableGameIds"],
                         ["g_player"])
        self.assertEqual(ctx_item["notApplicableGameIds"],
                         ["g_other", "g_other_forecast"])
        self.assertEqual(ctx_item["unrecognizedGameIds"], ["g_unknown"])
        reasons = {entry["gameId"]: entry["reason"]
                   for entry in ctx_item["omitted"]}
        self.assertEqual(reasons["g8"], "date_filtered")
        self.assertEqual(reasons["g_date"], "date_filtered")
        self.assertEqual(reasons["g_player"], "player_forecast_unavailable")
        self.assertEqual(reasons["g_other"], "not_applicable_to_player")
        self.assertEqual(reasons["g_other_forecast"],
                         "not_applicable_to_player")
        self.assertEqual(reasons["g_unknown"], "unrecognized_game_id")
        self.assertEqual(ctx_item["usableGameIds"], ["g1"])
        self.assertEqual(ctx_item["coverageStatus"], "partial")

        # Same-week context-only wrong week without a date filter.
        context_no_dates = {k: v for k, v in context.items()
                            if k != "dateRange"}
        wrong_ctx = comparisons(
            [g1], 22, 8, selected_ids=["g1", "g8"],
            game_set_context=context_no_dates)[0]
        self.assertEqual(wrong_ctx["wrongWeekGameIds"], ["g8"])
        self.assertEqual(wrong_ctx["dateFilteredGameIds"], [])

        # Duplicates preserve raw order/positions while classifying once.
        dup = comparisons([g1], 22, 8,
                          selected_ids=["g1", "g1", "g2"])[0]
        self.assertEqual(dup["requestedGameIds"], ["g1", "g2"])
        self.assertEqual(dup["requestedGameIdsRaw"], ["g1", "g1", "g2"])
        self.assertEqual(dup["duplicateGameIds"], ["g1"])
        self.assertEqual(dup["usableGameIds"], ["g1"])
        self.assertEqual(dup["selectedGameIds"], ["g1"])
        self.assertEqual(dup["unrecognizedGameIds"], ["g2"])
        self.assertEqual(dup["omittedByReason"]["duplicate_requested_id"],
                         ["g1"])
        self.assertEqual(dup["coverageStatus"], "partial")
        self.assertEqual(dup["pBeatsScoreIfPlaysSelectedGames"], 0.75)
        duplicate_entry = dup["gameSetCoverage"]["duplicateEntries"][0]
        self.assertEqual(duplicate_entry["gameId"], "g1")
        self.assertEqual(duplicate_entry["occurrences"], 2)
        self.assertEqual(duplicate_entry["positions"], [0, 1])
        all_dup = comparisons([g1], 22, 8,
                              selected_ids=["g1", "g1"])[0]
        self.assertEqual(all_dup["requestedGameIds"], ["g1"])
        self.assertEqual(all_dup["duplicateGameIds"], ["g1"])
        self.assertEqual(all_dup["coverageStatus"], "complete")
        self.assertTrue(all_dup["complete"])
        self.assertEqual(all_dup["missingGameIds"], [])
        self.assertEqual(all_dup["pBeatsScoreIfPlaysSelectedGames"], 0.75)

        # Mixed-week explicit requests without a supplied week split into one
        # item per known week and attach unresolved IDs to the first group.
        split = comparisons([g1, g8], 22, None,
                            selected_ids=["g1", "g8", "nope"])
        self.assertEqual([item["week"] for item in split], [8, 9])
        self.assertEqual(split[0]["requestedGameIds"], ["g1", "nope"])
        self.assertEqual(split[0]["unrecognizedGameIds"], ["nope"])
        self.assertEqual(split[1]["requestedGameIds"], ["g8"])
        self.assertEqual(split[1]["coverageStatus"], "complete")
        self.assertEqual(split[1]["pBeatsScoreIfPlaysSelectedGames"], 0.0)

    def test_absent_draws_assumed_playing_are_explicit_missing(self):
        g1 = _game("g1", draws=(20, 25, 30, 35))
        g_missing = _game("g_missing", draws=None)
        g_empty = _game("g_empty", draws=[])
        implicit = comparisons([g1, g_missing, g_empty], 22, 8)[0]
        self.assertEqual(implicit["requestedGameIds"],
                         ["g1", "g_missing", "g_empty"])
        self.assertEqual(implicit["requestedGameSetSource"], "implicit")
        self.assertEqual(implicit["usableGameIds"], ["g1"])
        self.assertEqual(implicit["selectedGameIds"], ["g1"])
        self.assertEqual(implicit["absentDrawGameIds"],
                         ["g_missing", "g_empty"])
        self.assertEqual(implicit["missingGameIds"],
                         ["g_missing", "g_empty"])
        self.assertEqual(implicit["coverageStatus"], "partial")
        self.assertEqual(implicit["pBeatsScoreIfPlaysSelectedGames"], 0.75)
        self.assertEqual(
            {entry["gameId"]: entry["reason"] for entry in implicit["omitted"]},
            {"g_missing": "absent_draws", "g_empty": "absent_draws"})
        self.assertEqual(
            [(entry["gameId"], entry["pBeatsScoreIfPlays"])
             for entry in implicit["games"]],
            [("g1", 0.75), ("g_missing", None), ("g_empty", None)])

        explicit = comparisons([g1, g_missing], 22, 8,
                               selected_ids=["g1", "g_missing"])[0]
        self.assertEqual(explicit["absentDrawGameIds"], ["g_missing"])
        self.assertEqual(explicit["missingGameIds"], ["g_missing"])
        self.assertEqual(explicit["coverageStatus"], "partial")

        only = comparisons([g_missing], 22, 8,
                           selected_ids=["g_missing"])[0]
        self.assertEqual(only["usableGameIds"], [])
        self.assertEqual(only["selectedGameIds"], [])
        self.assertIsNone(only["pBeatsScoreIfPlaysSelectedGames"])
        self.assertEqual(only["absentDrawGameIds"], ["g_missing"])
        self.assertEqual(only["missingGameIds"], ["g_missing"])
        self.assertEqual(only["coverageStatus"], "unavailable")
        self.assertEqual(only["probabilityStatus"], "unavailable")
        self.assertEqual(only["games"],
                         [{"gameId": "g_missing",
                           "pBeatsScoreIfPlays": None}])

    def test_official_status_zero_is_separate_and_never_eligible_for_negative_score(self):
        g_zero = _game("g_zero", basis="official_status_zero", draws=None)
        only = comparisons([g_zero], -5, 8,
                           selected_ids=["g_zero"])[0]
        self.assertEqual(only["officialStatusZeroGameIds"], ["g_zero"])
        self.assertEqual(only["ineligibleGameIds"], ["g_zero"])
        self.assertEqual(only["usableGameIds"], [])
        self.assertEqual(only["selectedGameIds"], [])
        self.assertEqual(only["missingGameIds"], [])
        self.assertIsNone(only["pBeatsScoreIfPlaysSelectedGames"])
        self.assertIsNone(only["weeklyBestIfPlays"])
        self.assertEqual(only["coverageStatus"], "unavailable")
        self.assertEqual(only["probabilityStatus"], "unavailable")
        self.assertEqual(only["games"],
                         [{"gameId": "g_zero", "pBeatsScoreIfPlays": 0}])
        self.assertEqual(only["omitted"][0]["reason"], "official_status_zero")

        g1 = _game("g1", draws=(10, 20, 30, 40))
        mixed = comparisons([g1, g_zero], -5, 8,
                            selected_ids=["g1", "g_zero"])[0]
        self.assertEqual(mixed["selectedGameIds"], ["g1"])
        self.assertEqual(mixed["probabilityGameIds"], ["g1"])
        self.assertEqual(mixed["pBeatsScoreIfPlaysSelectedGames"], 1.0)
        self.assertEqual(mixed["officialStatusZeroGameIds"], ["g_zero"])
        self.assertEqual(mixed["missingGameIds"], [])
        self.assertEqual(mixed["coverageStatus"], "partial")
        self.assertEqual(
            [(entry["gameId"], entry["pBeatsScoreIfPlays"])
             for entry in mixed["games"]],
            [("g1", 1.0), ("g_zero", 0)])

    def test_openapi_and_docs_document_game_set_coverage_additively(self):
        spec = json.loads(Path(__file__).with_name("openapi.json").read_text())
        schemas = spec["components"]["schemas"]
        coverage = schemas["GameSetCoverage"]
        omission = schemas["GameSetOmission"]
        self.assertEqual(omission["required"],
                         ["gameId", "reason", "detail"])
        for field in (
                "schemaVersion", "semanticsVersion", "source",
                "requestedGameIds", "requestedGameIdsRaw",
                "requestedGameSetSource", "duplicateGameIds", "usableGameIds",
                "selectedGameIds", "distributionGameIds", "probabilityGameIds",
                "officialStatusZeroGameIds", "ineligibleGameIds",
                "unavailableGameIds", "absentDrawGameIds",
                "invalidDrawGameIds", "wrongWeekGameIds",
                "dateFilteredGameIds", "notApplicableGameIds",
                "unrecognizedGameIds", "playerForecastUnavailableGameIds",
                "missingGameIds", "omittedGameIds", "omitted",
                "omittedByReason", "reasonCodes", "counts", "status",
                "coverageStatus", "complete", "partial",
                "probabilityStatus", "grading"):
            self.assertIn(field, coverage["properties"])
        for field in ("schemaVersion", "semanticsVersion", "source",
                      "requestedGameIds", "usableGameIds", "selectedGameIds",
                      "omittedGameIds", "omitted", "omittedByReason",
                      "reasonCodes", "counts", "status", "coverageStatus",
                      "complete", "partial", "probabilityStatus"):
            self.assertIn(field, coverage["required"])
        comparison = schemas["WeeklyPathComparison"]
        for field in ("requestedGameIds", "usableGameIds",
                      "officialStatusZeroGameIds", "absentDrawGameIds",
                      "wrongWeekGameIds", "dateFilteredGameIds",
                      "notApplicableGameIds", "omittedGameIds", "omitted",
                      "omittedByReason", "coverageStatus", "complete",
                      "partial", "probabilityStatus", "probabilityGameIds",
                      "gameSetCoverage"):
            self.assertIn(field, comparison["properties"])
        for field in ("week", "comparisonScore", "scope", "dependence",
                      "selectedGameIds", "missingGameIds",
                      "pBeatsScoreIfPlaysSelectedGames", "weeklyBestIfPlays",
                      "pathModelVersion", "games"):
            self.assertIn(field, comparison["required"])
        self.assertEqual(
            comparison["properties"]["gameSetCoverage"]["$ref"],
            "#/components/schemas/GameSetCoverage")
        self.assertIn("lockin-game-set-coverage-1",
                      coverage["description"])
        self.assertIn("lockin-game-set-semantics-1",
                      coverage["description"])
        root = Path(__file__).resolve().parent.parent
        for doc_name in ("plan/runbook.md", "usage.md"):
            text = (root / doc_name).read_text()
            self.assertIn("lockin-game-set-coverage-1", text)
            self.assertIn("lockin-game-set-semantics-1", text)
            self.assertIn("official_status_zero", text)
            self.assertIn("not_applicable_to_player", text)

    def test_mixed_categories_strict_tie_and_invalid_draws(self):
        g1 = _game("g1", draws=(10, 20, 30, 40))
        g2 = _game("g2", basis="unavailable", draws=None)
        g3 = _game("g3", basis="official_status_zero", draws=None)
        g4 = _game("g4", draws=None)
        g6 = _game("g6", draws=(1.0, float("nan")))
        item = comparisons(
            [g1, g2, g3, g4, g6], 20, 8,
            selected_ids=["g1", "g2", "g3", "g4", "g6"])[0]
        # Strict > 20: the draw equal to the score is a tie, not a beat.
        self.assertEqual(item["pBeatsScoreIfPlaysSelectedGames"], 0.5)
        self.assertEqual(item["selectedGameIds"], ["g1"])
        self.assertEqual(item["usableGameIds"], ["g1"])
        self.assertEqual(item["missingGameIds"], ["g2", "g4", "g6"])
        self.assertEqual(item["officialStatusZeroGameIds"], ["g3"])
        self.assertEqual(item["ineligibleGameIds"], ["g2", "g3", "g4", "g6"])
        self.assertEqual(item["unavailableGameIds"], ["g2"])
        self.assertEqual(item["absentDrawGameIds"], ["g4"])
        self.assertEqual(item["invalidDrawGameIds"], ["g6"])
        self.assertEqual(item["coverageStatus"], "partial")
        self.assertEqual(item["probabilityStatus"], "available")
        self.assertEqual(item["probabilityGameIds"], ["g1"])
        self.assertEqual(
            [(entry["gameId"], entry["pBeatsScoreIfPlays"])
             for entry in item["games"]],
            [("g1", 0.5), ("g2", None), ("g3", 0), ("g4", None),
             ("g6", None)])
        _assert_schema(self, item["gameSetCoverage"])


class PlayerRosterGameSetContextTest(unittest.TestCase):
    def test_player_and_roster_views_report_full_context_coverage(self):
        helper = test_projections.PlayerScheduleCountsTest()
        with TemporaryDirectory() as tmp:
            db, snapshot, _rows, _imported, _trade = helper._seed_task3_fixture(
                Path(tmp) / "task3.db")
            try:
                resolved = schedule.resolved_schedule_games(
                    db, league="1", season="2026", cutoff=helper.ISSUED)
                den_week9 = sorted({
                    str(game["gameId"]) for game in resolved["games"]
                    if int(game["week"]) == 9 and helper.DEN in {
                        str(game.get("homeTeamId")),
                        str(game.get("awayTeamId"))}})
                self.assertEqual(
                    den_week9,
                    ["0022600901", "0022600902", "0022600903"])
                week11 = sorted({
                    str(game["gameId"]) for game in resolved["games"]
                    if int(game["week"]) == 11 and helper.DEN in {
                        str(game.get("homeTeamId")),
                        str(game.get("awayTeamId"))}})
                self.assertTrue(week11)

                def forecast(game_id, week, draws=(10, 20, 30, 40)):
                    scheduled = next(game for game in resolved["games"]
                                     if str(game["gameId"]) == game_id)
                    return {
                        "gameId": game_id,
                        "date": str(scheduled.get("date"))[:10],
                        "week": week,
                        "tipoff": (scheduled.get("verifiedTipoff")
                                   or scheduled.get("tipoff")),
                        "forecastBasis": "assumes_playing",
                        "issuedAt": helper.ISSUED,
                        "forecastId": f"f-{game_id}",
                        "_draws": list(draws),
                    }

                # Only the first DEN week-9 game has a saved forecast row;
                # another player has a forecast for a different schedule game.
                snapshot["forecasts"]["101"] = [forecast(den_week9[0], 9)]
                snapshot["forecasts"]["102"] = [forecast("0022600904", 9)]
                snapshot["forecasts"]["101"].extend(
                    forecast(game_id, 11) for game_id in week11)

                base = service.player_view(
                    snapshot, "101", threshold=20.0, week=9, db=db)
                base_implicit = base["lockInComparisons"][0]
                self.assertEqual(base_implicit["requestedGameIds"],
                                 [den_week9[0]])
                self.assertEqual(base_implicit["requestedGameSetSource"],
                                 "implicit")
                self.assertEqual(base_implicit["coverageStatus"], "complete")

                mixed = service.player_view(
                    snapshot, "101", threshold=20.0, week=9,
                    selected_ids=[den_week9[0], "0022600999"], db=db)
                mixed_item = mixed["lockInComparisons"][0]
                self.assertEqual(mixed_item["usableGameIds"], [den_week9[0]])
                self.assertEqual(mixed_item["unrecognizedGameIds"],
                                 ["0022600999"])
                self.assertEqual(mixed_item["missingGameIds"], ["0022600999"])
                self.assertEqual(mixed_item["coverageStatus"], "partial")
                self.assertEqual(
                    mixed_item["pBeatsScoreIfPlaysSelectedGames"], 0.5)
                # Forecast ranges, week counts and current-week counts are
                # unaffected by comparison selection/coverage resolution.
                self.assertEqual(mixed["weekCounts"], base["weekCounts"])
                self.assertEqual(mixed["weekScheduleCoverage"],
                                 base["weekScheduleCoverage"])
                self.assertEqual(mixed["games"], base["games"])
                self.assertEqual(mixed["results"], base["results"])

                unavailable = service.player_view(
                    snapshot, "101", threshold=20.0, week=9,
                    selected_ids=den_week9, db=db)
                unavailable_item = unavailable["lockInComparisons"][0]
                self.assertEqual(unavailable_item["usableGameIds"],
                                 [den_week9[0]])
                self.assertEqual(
                    unavailable_item["playerForecastUnavailableGameIds"],
                    den_week9[1:])
                self.assertEqual(unavailable_item["coverageStatus"], "partial")
                self.assertEqual(unavailable_item["missingGameIds"],
                                 den_week9[1:])

                other_team = service.player_view(
                    snapshot, "101", threshold=20.0, week=9,
                    selected_ids=["0022600904"], db=db)
                other_item = other_team["lockInComparisons"][0]
                self.assertEqual(other_item["notApplicableGameIds"],
                                 ["0022600904"])
                self.assertEqual(other_item["usableGameIds"], [])
                self.assertEqual(other_item["coverageStatus"], "unavailable")
                self.assertIsNone(
                    other_item["pBeatsScoreIfPlaysSelectedGames"])
                self.assertEqual(other_item["missingGameIds"], [])

                wrong_week = service.player_view(
                    snapshot, "101", threshold=20.0, week=9,
                    selected_ids=[den_week9[0], week11[0]], db=db)
                wrong_item = wrong_week["lockInComparisons"][0]
                self.assertEqual(wrong_item["wrongWeekGameIds"], [week11[0]])
                self.assertEqual(wrong_item["coverageStatus"], "partial")
                self.assertEqual(wrong_item["omitted"][0]["reason"],
                                 "wrong_week")

                filtered = service.player_view(
                    snapshot, "101", threshold=20.0, week=9,
                    start="2026-01-01", end="2026-01-31",
                    selected_ids=[den_week9[0]], db=db)
                filtered_item = filtered["lockInComparisons"][0]
                self.assertEqual(filtered_item["dateFilteredGameIds"],
                                 [den_week9[0]])
                self.assertEqual(filtered_item["usableGameIds"], [])
                self.assertEqual(filtered_item["coverageStatus"], "unavailable")
                self.assertEqual(filtered_item["omitted"][0]["reason"],
                                 "date_filtered")

                # A roster query sharing a game ID succeeds; players the game
                # does not apply to report not-applicable rather than failing.
                roster = service.roster_view(
                    snapshot, db=db, threshold=20.0, week=9,
                    selected_ids=[den_week9[0]])
                by_player = {row["playerId"]: row for row in roster["players"]}
                self.assertEqual(by_player["101"]["lockInComparisons"][0][
                    "coverageStatus"], "complete")
                self.assertEqual(by_player["101"]["lockInComparisons"][0][
                    "usableGameIds"], [den_week9[0]])
                for pid in ("102", "103", "104", "105", "106", "107", "108"):
                    item = by_player[pid]["lockInComparisons"][0]
                    self.assertEqual(item["requestedGameIds"],
                                     [den_week9[0]])
                    self.assertEqual(item["notApplicableGameIds"],
                                     [den_week9[0]])
                    self.assertEqual(item["usableGameIds"], [])
                    self.assertEqual(item["coverageStatus"], "unavailable")
                    self.assertEqual(item["probabilityStatus"], "unavailable")
                shared = service.roster_view(
                    snapshot, db=db, threshold=20.0, week=9,
                    selected_ids=den_week9)
                shared_by_player = {row["playerId"]: row
                                    for row in shared["players"]}
                shared_101 = shared_by_player["101"][
                    "lockInComparisons"][0]
                self.assertEqual(shared_101["usableGameIds"], [den_week9[0]])
                self.assertEqual(
                    shared_101["playerForecastUnavailableGameIds"],
                    den_week9[1:])
                self.assertEqual(shared_101["coverageStatus"], "partial")
                for pid in ("102", "103", "104", "105", "106", "107", "108"):
                    item = shared_by_player[pid]["lockInComparisons"][0]
                    self.assertEqual(item["notApplicableGameIds"], den_week9)
                _assert_schema(
                    self, shared_101["gameSetCoverage"])
            finally:
                db.close()


class LockInDecisionCoverageTest(unittest.TestCase):
    def test_baseline_decision_id_odds_and_distributions_remain_identical(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "golden.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                g1 = lock_game(
                    "g1", week=8, day="2026-12-12",
                    tipoff="2026-12-13T00:00:00Z", draws=(10, 30),
                    forecast_id="f-g1", issued_at=stamp)
                g2 = lock_game(
                    "g2", week=8, day="2026-12-13",
                    tipoff="2026-12-14T00:00:00Z", draws=None,
                    basis="unavailable", forecast_id="f-g2",
                    issued_at=stamp)
                lock_save_snapshot(db, stamp, lock_snapshot(
                    stamp, {"p1": [g1, g2]}))
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="g1,g2",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                # A19b path version and additive probability metadata change
                # the canonical decision ID for new decisions; the untouched
                # baseline single-game Monte Carlo ID was
                # li_b45b69d79a1e9cea309688d5 and its saved rows remain
                # immutable and gradeable (see legacy saved-decision tests).
                self.assertEqual(decision["decisionId"],
                                 "li_7a303ff2cf866453622ee65f")
                odds = decision["odds"]
                self.assertEqual(odds["games"], [
                    {"gameId": "g1", "forecastId": "f-g1",
                     "forecastBasis": "assumes_playing",
                     "pBeatsScoreIfPlays": 0.5},
                    {"gameId": "g2", "forecastId": "f-g2",
                     "forecastBasis": "unavailable",
                     "pBeatsScoreIfPlays": None},
                ])
                for key in ("scoreToBeat", "week", "scope", "dependence",
                            "rule", "selectedGameIds", "missingGameIds",
                            "pBeatsScoreIfPlaysSelectedGames",
                            "weeklyBestIfPlays", "pathModelVersion"):
                    self.assertIn(key, odds)
                self.assertEqual(odds["selectedGameIds"], ["g1"])
                self.assertEqual(odds["missingGameIds"], ["g2"])
                self.assertEqual(odds["pBeatsScoreIfPlaysSelectedGames"], 0.5)
                self.assertEqual(odds["weeklyBestIfPlays"], {
                    "p10": 12.0, "p25": 15.0, "p50": 20.0,
                    "p75": 25.0, "p90": 28.0})
                self.assertEqual(odds["pathModelVersion"],
                                 "weekly-lockin-independent-2")
                # Additive coverage fields are present on saved odds and the
                # returned decision view without changing per-game odds shape.
                self.assertEqual(odds["requestedGameIds"], ["g1", "g2"])
                self.assertEqual(odds["usableGameIds"], ["g1"])
                self.assertEqual(odds["unavailableGameIds"], ["g2"])
                self.assertEqual(odds["coverageStatus"], "partial")
                self.assertEqual(odds["probabilityStatus"], "available")
                self.assertEqual(odds["probabilityGameIds"], ["g1"])
                _assert_schema(self, odds["gameSetCoverage"])
                self.assertEqual(decision["requestedGameIds"], ["g1", "g2"])
                self.assertEqual(decision["eligibleGameIds"], ["g1"])
                self.assertEqual(decision["distributionGameIds"], ["g1"])
                self.assertEqual(decision["omitted"][0]["reason"],
                                 "unavailable_forecast")
                self.assertEqual(decision["probabilityStatus"], "available")
                self.assertEqual(decision["coverageStatus"], "partial")
                self.assertFalse(decision["idempotentReplay"])
                stored_odds = db.execute(
                    "SELECT odds FROM lock_in_decisions WHERE decision_id=?",
                    (decision["decisionId"],)).fetchone()[0]
                self.assertEqual(json.loads(stored_odds), odds)

                # Replay and derivation paths preserve the exact decision ID
                # and immutable saved odds; baseline identity view strips only
                # the additive coverage keys and normalizes missingGameIds.
                replay = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="g1,g2",
                    eligibility_source="sleeper_verified")
                self.assertTrue(replay["idempotentReplay"])
                self.assertEqual(replay["decisionId"], decision["decisionId"])
                identity = game_sets.odds_identity_view(
                    {**odds, "missingGameIds": ["g1", "g2"]})
                self.assertNotIn("requestedGameIds", identity)
                self.assertNotIn("gameSetCoverage", identity)
                self.assertEqual(identity["missingGameIds"], ["g2"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decisions"
                               ).fetchone()[0], 1)
                # Baseline request validation errors are preserved.
                with self.assertRaises(ValueError):
                    lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at="2026-12-10T12:05:00+00:00",
                        score_to_beat=20, game_ids="g1,g1")
                with self.assertRaises(LookupError):
                    lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at="2026-12-10T12:05:00+00:00",
                        score_to_beat=20, game_ids="g1,g_unknown")
                with self.assertRaises(ValueError):
                    lock_in.record(
                        db, league="1", roster="7", player="p1", week=9,
                        decision_at="2026-12-10T12:05:00+00:00",
                        score_to_beat=20, game_ids="g1")
            finally:
                db.close()

    def test_record_finalize_coverage_parity_and_legacy_result_overlay(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "coverage.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                g1, g2, g3, g4 = "g1", "g2", "g3", "g4"
                snapshot = lock_snapshot(stamp, {"p1": [
                    lock_game(g1, week=8, day="2026-12-11",
                              tipoff="2026-12-12T00:00:00Z",
                              draws=(10, 30), issued_at=stamp),
                    lock_game(g2, week=8, day="2026-12-12",
                              tipoff="2026-12-13T00:00:00Z",
                              draws=None, basis="unavailable",
                              issued_at=stamp),
                    lock_game(g3, week=8, day="2026-12-12",
                              tipoff="2026-12-13T00:00:00Z",
                              draws=None, basis="official_status_zero",
                              issued_at=stamp),
                    lock_game(g4, week=8, day="2026-12-13",
                              tipoff="2026-12-14T00:00:00Z",
                              draws=None, basis="assumes_playing",
                              issued_at=stamp),
                ]})
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="g1,g2,g3,g4",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                odds = decision["odds"]
                self.assertEqual(odds["selectedGameIds"], ["g1"])
                self.assertEqual(odds["pBeatsScoreIfPlaysSelectedGames"], 0.5)
                self.assertEqual(odds["officialStatusZeroGameIds"], [g3])
                self.assertEqual(odds["unavailableGameIds"], [g2])
                self.assertEqual(odds["absentDrawGameIds"], [g4])
                self.assertEqual(odds["ineligibleGameIds"], [g2, g3, g4])
                self.assertEqual(odds["missingGameIds"], [g2, g4])
                self.assertEqual(odds["coverageStatus"], "partial")
                self.assertEqual(odds["probabilityStatus"], "available")
                self.assertEqual(odds["probabilityGameIds"], [g1])
                self.assertEqual(
                    {entry["gameId"]: entry["reason"]
                     for entry in odds["omitted"]},
                    {"g2": "unavailable_forecast",
                     "g3": "official_status_zero", "g4": "absent_draws"})
                self.assertEqual(
                    [(entry["gameId"], entry["forecastBasis"],
                      entry["pBeatsScoreIfPlays"]) for entry in odds["games"]],
                    [(g1, "assumes_playing", 0.5),
                     (g2, "unavailable", None),
                     (g3, "official_status_zero", 0.0),
                     (g4, "assumes_playing", None)])
                for entry in odds["games"]:
                    self.assertEqual(
                        set(entry), {"gameId", "forecastId", "forecastBasis",
                                     "pBeatsScoreIfPlays"})
                _assert_schema(self, odds["gameSetCoverage"])
                self.assertEqual(odds["gameSetCoverage"]["counts"]["absentDraws"],
                                 1)
                self.assertEqual(
                    odds["gameSetCoverage"]["counts"]["officialStatusZero"], 1)

                listed = lock_in.list_decisions(
                    db, league="1", roster="7",
                    decision_id=decision["decisionId"])
                row = listed["decisions"][0]
                self.assertEqual(row["odds"], odds)
                self.assertEqual(row["requestedGameIds"], [g1, g2, g3, g4])
                self.assertEqual(row["eligibleGameIds"], [g1])
                self.assertEqual(row["distributionGameIds"], [g1])
                self.assertEqual(row["omittedGameIds"], [g2, g3, g4])
                self.assertEqual(row["coverageStatus"], "partial")
                self.assertEqual(row["probabilityStatus"], "available")
                _assert_schema(self, row["gameSetCoverage"])
                self.assertEqual(
                    listed["summary"]["gameSetCoverage"][
                        "coverageStatusCounts"],
                    {"partial": 1})
                self.assertEqual(
                    listed["summary"]["gameSetCoverage"]["omittedByReason"],
                    {"absent_draws": 1, "official_status_zero": 1,
                     "unavailable_forecast": 1})

                def resolver(_db, _decision, game_input, _now):
                    game_id = game_input["gameId"]
                    return {
                        "status": "played", "played": True,
                        "realizedFpts": 25.0 if game_id == g1 else 10.0,
                        "realizedRawFpts": 25.0 if game_id == g1 else 10.0,
                        "beat": game_id == g1,
                        "appearanceStatus": "played",
                        "appearanceDate": game_input["date"],
                        "verifiedTipoff": game_input["tipoff"],
                        "actualWeek": 8, "timingVerified": True,
                        "weekAssignmentVerified": True,
                        "source": "a19a_test_resolver",
                        "reschedulePendingVerification": False,
                    }

                graded = lock_in.finalize(
                    db, decision["decisionId"], resolver=resolver,
                    now="2026-12-20T00:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertTrue(graded["appended"])
                self.assertTrue(graded["beat"])
                self.assertTrue(graded["weekly"]["beat"])
                self.assertEqual(graded["requestedGameIds"], [g1, g2, g3, g4])
                self.assertEqual(graded["eligibleGameIds"], [g1])
                self.assertEqual(graded["selectedGameIds"], [g1])
                self.assertEqual(graded["usableGameIds"], [g1])
                self.assertEqual(graded["omittedGameIds"], [g2, g3, g4])
                self.assertEqual(graded["absentDrawGameIds"], [g4])
                self.assertEqual(graded["officialStatusZeroGameIds"], [g3])
                self.assertEqual(graded["unavailableGameIds"], [g2])
                self.assertEqual(graded["distributionGameIds"], [g1])
                self.assertEqual(graded["coverageStatus"], "partial")
                self.assertEqual(graded["probabilityStatus"], "available")
                self.assertEqual(graded["probabilityGameIds"], [g1])
                coverage = graded["gameSetCoverage"]
                _assert_schema(self, coverage)
                self.assertEqual(coverage["requestedGameIds"],
                                 [g1, g2, g3, g4])
                self.assertEqual(coverage["grading"]["eligibleGameIds"], [g1])
                self.assertEqual(coverage["selectedGameIds"], [g1])
                self.assertEqual(coverage["grading"]["requestedGameIds"],
                                 [g1, g2, g3, g4])
                self.assertEqual(coverage["grading"]["eligibleGameIds"], [g1])
                self.assertEqual(coverage["grading"]["selectedGameIds"], [g1])
                self.assertEqual(coverage["grading"]["selectedPlayedGameIds"],
                                 [g1])
                self.assertEqual(coverage["grading"]["resultGameIds"],
                                 [g1, g2, g3, g4])
                self.assertEqual(coverage["grading"]["resultPlayedGameIds"],
                                 [g1, g2, g3, g4])
                self.assertEqual(coverage["grading"]["weeklyStatus"], "graded")
                self.assertEqual(coverage["grading"]["weeklyReason"], "graded")
                self.assertEqual(coverage["grading"]["savedProbability"], 0.5)
                self.assertEqual(graded["weekly"]["requestedGameIds"],
                                 [g1, g2, g3, g4])
                self.assertEqual(graded["weekly"]["eligibleGameIds"], [g1])
                self.assertEqual(graded["weekly"]["selectedGameIds"], [g1])
                self.assertEqual(graded["weekly"]["usableGameIds"], [g1])
                self.assertEqual(graded["weekly"]["omittedGameIds"],
                                 [g2, g3, g4])
                self.assertEqual(graded["weekly"]["coverageStatus"], "partial")
                self.assertEqual(graded["weekly"]["probabilityStatus"],
                                 "available")
                for provenance in (graded["provenance"],
                                   graded["weekly"]["provenance"]):
                    self.assertEqual(provenance["gameSet"]["schemaVersion"],
                                     game_sets.COVERAGE_SCHEMA_VERSION)
                    self.assertEqual(provenance["gameSet"]["requestedGameIds"],
                                     [g1, g2, g3, g4])
                    self.assertEqual(provenance["gameSet"]["eligibleGameIds"],
                                     [g1])
                    self.assertEqual(provenance["gameSet"]["selectedGameIds"],
                                     [g1])
                    self.assertEqual(provenance["gameSet"]["omittedGameIds"],
                                     [g2, g3, g4])
                    self.assertEqual(provenance["gameSet"]["probabilityStatus"],
                                     "available")
                # Same saved request/usable/omitted set as record and odds.
                self.assertEqual(graded["requestedGameIds"],
                                 decision["requestedGameIds"])
                self.assertEqual(graded["usableGameIds"],
                                 decision["usableGameIds"])
                self.assertEqual(graded["omittedGameIds"],
                                 decision["omittedGameIds"])
                self.assertEqual(graded["probabilityStatus"],
                                 decision["probabilityStatus"])

                # Re-finalization is idempotent and does not append.
                repeat = lock_in.finalize(
                    db, decision["decisionId"], resolver=resolver,
                    now="2026-12-20T01:00:00+00:00")
                self.assertFalse(repeat["appended"])
                self.assertFalse(repeat["changed"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results"
                               ).fetchone()[0], 1)
                self.assertEqual(repeat["requestedGameIds"], [g1, g2, g3, g4])
                self.assertEqual(repeat["gameSetCoverage"]["grading"][
                    "selectedGameIds"], [g1])
                self.assertEqual(repeat["decision"]["requestedGameIds"],
                                 [g1, g2, g3, g4])

                # Simulate a legacy stored result lacking every additive
                # coverage field.  Stored payloads stay immutable, a repeated
                # finalize must not append, and returned views still expose
                # the shared coverage evidence.
                legacy_payload = json.loads(db.execute(
                    "SELECT payload FROM lock_in_decision_results").fetchone()[0])
                legacy_payload.pop("gameSetCoverage", None)
                for key in game_sets.COVERAGE_ADDITIVE_KEYS:
                    legacy_payload.pop(key, None)
                for key in ("gameSetCoverage",):
                    legacy_payload.get("weekly", {}).pop(key, None)
                legacy_payload.get("provenance", {}).pop("gameSet", None)
                legacy_payload.get("weekly", {}).get("provenance", {}).pop(
                    "gameSet", None)
                for key in game_sets.COVERAGE_ADDITIVE_KEYS:
                    legacy_payload.get("weekly", {}).pop(key, None)
                legacy_text = json.dumps(legacy_payload, sort_keys=True)
                db.execute(
                    "UPDATE lock_in_decision_results SET payload=? "
                    "WHERE decision_id=?",
                    (legacy_text, decision["decisionId"]))
                db.commit()
                legacy_view = lock_in.finalize(
                    db, decision["decisionId"], resolver=resolver,
                    now="2026-12-20T02:00:00+00:00")
                self.assertFalse(legacy_view["appended"])
                self.assertFalse(legacy_view["changed"])
                self.assertEqual(legacy_view["requestedGameIds"],
                                 [g1, g2, g3, g4])
                self.assertEqual(legacy_view["eligibleGameIds"], [g1])
                _assert_schema(self, legacy_view["gameSetCoverage"])
                self.assertEqual(
                    legacy_view["gameSetCoverage"]["grading"][
                        "selectedGameIds"], [g1])
                self.assertEqual(legacy_view["provenance"]["gameSet"][
                    "requestedGameIds"], [g1, g2, g3, g4])
                self.assertEqual(
                    legacy_view["weekly"]["provenance"]["gameSet"][
                        "requestedGameIds"], [g1, g2, g3, g4])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results"
                               ).fetchone()[0], 1)
                stored_after = db.execute(
                    "SELECT payload FROM lock_in_decision_results").fetchone()[0]
                self.assertEqual(stored_after, legacy_text)
                legacy_list = lock_in.list_decisions(
                    db, league="1", roster="7",
                    decision_id=decision["decisionId"])
                self.assertEqual(len(legacy_list["decisions"][0]["results"]), 1)
                listed_result = legacy_list["decisions"][0]["results"][0]
                self.assertEqual(listed_result["requestedGameIds"],
                                 [g1, g2, g3, g4])
                self.assertEqual(listed_result["gameSetCoverage"]["grading"][
                    "weeklyStatus"], "graded")
                self.assertEqual(
                    legacy_list["decisions"][0]["latestResult"][
                        "requestedGameIds"], [g1, g2, g3, g4])
                # Stored legacy odds are also rendered with derived coverage
                # while the saved odds payload itself remains unchanged.
                legacy_odds = {
                    key: value for key, value in odds.items()
                    if key not in game_sets.COVERAGE_ADDITIVE_KEYS
                }
                legacy_odds["missingGameIds"] = ["g2"]
                db.execute(
                    "UPDATE lock_in_decisions SET odds=? WHERE decision_id=?",
                    (json.dumps(legacy_odds), decision["decisionId"]))
                db.commit()
                legacy_odds_list = lock_in.list_decisions(
                    db, league="1", roster="7",
                    decision_id=decision["decisionId"])
                legacy_odds_item = legacy_odds_list["decisions"][0]
                self.assertEqual(legacy_odds_item["odds"], legacy_odds)
                self.assertEqual(legacy_odds_item["requestedGameIds"],
                                 [g1, g2, g3, g4])
                self.assertEqual(legacy_odds_item["absentDrawGameIds"], [g4])
                self.assertEqual(legacy_odds_item["omittedGameIds"],
                                 [g2, g3, g4])
                self.assertEqual(legacy_odds_item["coverageStatus"], "partial")
                self.assertEqual(
                    legacy_odds_item["gameSetCoverage"]["absentDrawGameIds"],
                    [g4])
                self.assertEqual(
                    json.loads(db.execute(
                        "SELECT odds FROM lock_in_decisions "
                        "WHERE decision_id=?",
                        (decision["decisionId"],)).fetchone()[0]),
                    legacy_odds)
            finally:
                db.close()

    def test_all_status_zero_negative_score_never_becomes_eligible_opportunity(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "status_zero.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                g3 = lock_game(
                    "g3", week=8, day="2026-12-12",
                    tipoff="2026-12-13T00:00:00Z", draws=None,
                    basis="official_status_zero", issued_at=stamp)
                lock_save_snapshot(db, stamp, lock_snapshot(
                    stamp, {"p1": [g3]}))
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=-5, game_ids="g3",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                odds = decision["odds"]
                self.assertEqual(odds["selectedGameIds"], [])
                self.assertIsNone(odds["pBeatsScoreIfPlaysSelectedGames"])
                self.assertEqual(odds["games"][0]["pBeatsScoreIfPlays"], 0.0)
                self.assertEqual(odds["officialStatusZeroGameIds"], ["g3"])
                self.assertEqual(odds["ineligibleGameIds"], ["g3"])
                self.assertEqual(odds["missingGameIds"], [])
                self.assertEqual(odds["coverageStatus"], "unavailable")
                self.assertEqual(odds["probabilityStatus"], "unavailable")
                self.assertEqual(decision["eligibleGameIds"], [])
                self.assertEqual(decision["coverageStatus"], "unavailable")

                def resolver(_db, _decision, game_input, _now):
                    return {
                        "status": "played", "played": True,
                        "realizedFpts": 0.0, "realizedRawFpts": 0.0,
                        "beat": False, "appearanceStatus": "played",
                        "appearanceDate": game_input["date"],
                        "verifiedTipoff": game_input["tipoff"],
                        "actualWeek": 8, "timingVerified": True,
                        "weekAssignmentVerified": True,
                        "reschedulePendingVerification": False,
                    }

                graded = lock_in.finalize(
                    db, decision["decisionId"], resolver=resolver,
                    now="2026-12-20T00:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "excluded")
                self.assertEqual(graded["reason"], "no_selected_games")
                self.assertIsNone(graded["beat"])
                self.assertIsNone(graded["weekly"]["beat"])
                self.assertEqual(graded["eligibleGameIds"], [])
                self.assertEqual(graded["selectedGameIds"], [])
                self.assertEqual(graded["distributionGameIds"], [])
                self.assertEqual(graded["officialStatusZeroGameIds"], ["g3"])
                self.assertEqual(graded["ineligibleGameIds"], ["g3"])
                self.assertEqual(graded["missingGameIds"], [])
                self.assertEqual(graded["coverageStatus"], "unavailable")
                self.assertEqual(graded["probabilityStatus"], "unavailable")
                self.assertEqual(graded["probabilityGameIds"], [])
                self.assertEqual(graded["games"][0]["pBeatsScoreIfPlays"], 0.0)
                self.assertEqual(graded["gameSetCoverage"]["grading"][
                    "savedProbability"], None)
                self.assertEqual(graded["gameSetCoverage"]["grading"][
                    "weeklyReason"], "no_selected_games")
                self.assertEqual(graded["gameSetCoverage"]["grading"][
                    "eligibleGameIds"], [])
            finally:
                db.close()


class WeeklyEvaluatorCoverageTest(unittest.TestCase):
    def _fake_arms(self, draws):
        def fake_arms(*, origin, player, games, rows, weights, issue_time,
                      week_start_text, week, league, scoring_version):
            return {
                game["gameId"]: {
                    arm: {"available": True, "source": "synthetic_test",
                          "draws": np.asarray(draws, dtype=float)}
                    for arm in fr.ARMS
                }
                for game in games
            }
        return fake_arms

    def test_build_weekly_case_success_and_selection_coverage_counters(self):
        week = 8
        week_start = date(2026, 12, 7)
        g1 = "0022600801"
        scheduled, teams = _scheduled_game(
            g1, day="2026-12-08", week=week)
        # PHX has five scheduled games (count out of range); MIA is mapped but
        # has zero scheduled games; team 999 cannot be resolved to an abbr.
        games = [scheduled]
        for index in range(5):
            extra, _ = _scheduled_game(
                f"002260081{index}", day=f"2026-12-{9 + index:02d}", week=week,
                home="PHX", away="LAL", home_abbr="PHX",
                away_abbr="LAL", tipoff="2026-12-09T23:00:00+00:00")
            games.append(extra)
        teams_map = {TEAM_NUMERIC: "DEN", "20": "LAL", "30": "PHX",
                     "40": "MIA"}
        schedule_fixture = _schedule(
            games, teams=teams_map, week_starts={week: week_start})
        histories = {
            "p1": _rows_for("p1", team=TEAM_NUMERIC),
            "p2": _rows_for("p2", team="999"),
            "p3": _rows_for("p3", team="40"),
            "p4": _rows_for("p4", team="30"),
        }
        origin = _origin(histories=histories, hmm={}, priors={})
        final_rows = {(g1, "p1"): _played_row(g1, "2026-12-08")}
        draws = np.concatenate([np.full(100, 21.0), np.full(100, 23.0)])

        def builder(target_date, issue_time):
            return {**origin, "targetDate": str(target_date),
                    "issueTime": str(issue_time)}

        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "weekly_cases.db")
            try:
                with mock.patch.object(
                        fr, "_weekly_case_arms",
                        side_effect=self._fake_arms(draws)):
                    case, reason = fr.build_weekly_case(
                        origin=origin, schedule=schedule_fixture,
                        final_rows=final_rows, weights=AUDIT_WEIGHTS,
                        player_id="p1", team_numeric=TEAM_NUMERIC,
                        week=week, week_start=week_start,
                        selected_game_ids=[g1], league=LEAGUE,
                        scoring_version="sv", game_set_source="implicit")
                    self.assertIsNone(reason)
                    self.assertEqual(case["requestedGameIds"], [g1])
                    self.assertEqual(case["usableGameIds"], [g1])
                    self.assertEqual(case["selectedGameIds"], [g1])
                    self.assertEqual(case["omittedGameIds"], [])
                    coverage = case["gameSetCoverage"]
                    _assert_schema(self, coverage)
                    self.assertEqual(coverage["status"], "complete")
                    self.assertTrue(coverage["weeklyEventUsable"])
                    self.assertIsNone(coverage["eventExclusionReason"])
                    self.assertEqual(coverage["source"], "implicit")
                    self.assertEqual(case["arms"]["deployedProduction"][
                        "available"], True)
                    # Legacy return shape/fields remain unchanged.
                    self.assertEqual(case["selectedGames"], 1)
                    self.assertEqual(case["provenance"]["pathModel"],
                                     "independent")

                    # Candidate selection exclusions keep legacy counters and
                    # add shared game-set reason accounting.
                    run = fr.build_weekly_cases(
                        db, schedule=schedule_fixture,
                        origin_builder=builder, weights=AUDIT_WEIGHTS,
                        league=LEAGUE, scoring_version="sv",
                        start=week_start, end=date(2026, 12, 14),
                        final_rows=final_rows,
                        origin_cache={})
                self.assertEqual(len(run["cases"]), 1)
                self.assertEqual(run["cases"][0]["playerId"], "p1")
                self.assertEqual(run["excluded"][
                    "TEAM_IDENTITY_UNAVAILABLE"], 1)
                self.assertEqual(run["excluded"][
                    "SELECTED_TEAM_GAMES_NOT_1_TO_4"], 2)
                self.assertEqual(
                    run["selection"]["excludedGameSetReasons"], {
                        "no_selected_games": 1,
                        "selected_game_count_not_1_to_4": 1,
                        "team_identity_unavailable": 1,
                    })
                _assert_schema(
                    self, run["cases"][0]["gameSetCoverage"])
            finally:
                db.close()

    def test_classify_weekly_games_matches_build_weekly_case_semantics(self):
        week = 8
        week_start = date(2026, 12, 7)
        g1, g2 = "0022600801", "0022600802"
        game1, teams = _scheduled_game(g1, day="2026-12-08", week=week)
        game2, _ = _scheduled_game(g2, day="2026-12-09", week=week)
        schedule_fixture = _schedule(
            [game1, game2], teams=teams, week_starts={week: week_start})
        origin = _origin(histories={"p1": []},
                         target_date=week_start.isoformat())
        tie_row = _played_row(g1, "2026-12-08", pts=44, ast=0)
        win_row = _played_row(g2, "2026-12-09", pts=44, ast=1)
        issue = week_start.isoformat() + "T00:00:00+00:00"

        def classify(selected_ids, final_rows, *, schedule=schedule_fixture,
                     team_numeric=TEAM_NUMERIC):
            return game_sets.classify_weekly_games(
                selected_ids, schedule=schedule, final_rows=final_rows,
                player_id="p1", week=week, team_numeric=team_numeric,
                team_abbr="DEN", issue_time=issue, weights=AUDIT_WEIGHTS,
                source="explicit")

        scenarios = [
            ("missing final", [g1, g2], {(g1, "p1"): tie_row}),
            ("selected dnp", [g1, g2], {
                (g1, "p1"): tie_row,
                (g2, "p1"): {"game": g2, "player": "p1",
                             "date": "2026-12-09", "team": TEAM_NUMERIC,
                             "status": "dnp", "min": 0}}),
            ("ambiguous eligibility", [g1, g2], {
                (g1, "p1"): tie_row,
                (g2, "p1"): {"game": g2, "player": "p1",
                             "date": "2026-12-09", "team": TEAM_NUMERIC,
                             "status": "unknown", "min": 0}}),
            ("moved outside week", [g1, g2], {
                (g1, "p1"): tie_row,
                (g2, "p1"): _played_row(g2, "2026-12-15", pts=44, ast=1)}),
            ("team changed", [g1, g2], {
                (g1, "p1"): tie_row,
                (g2, "p1"): _played_row(g2, "2026-12-09", team="OTHER",
                                        pts=44, ast=1)}),
            ("unknown game", ["0022600899"], {}),
            ("duplicate selected", [g1, g1], {(g1, "p1"): tie_row}),
            ("zero selected", [], {}),
        ]
        for label, selected_ids, final_rows in scenarios:
            with self.subTest(label=label):
                with mock.patch.object(
                        fr, "_weekly_case_arms",
                        side_effect=self._fake_arms(np.full(200, 22.0))):
                    case, reason = fr.build_weekly_case(
                        origin=origin, schedule=schedule_fixture,
                        final_rows=final_rows, weights=AUDIT_WEIGHTS,
                        player_id="p1", team_numeric=TEAM_NUMERIC,
                        week=week, week_start=week_start,
                        selected_game_ids=selected_ids, league=LEAGUE,
                        scoring_version="sv")
                self.assertIsNone(case)
                classification = classify(selected_ids, final_rows)
                self.assertEqual(classification["exclusionReason"], reason)
                coverage = classification["coverage"]
                _assert_schema(self, coverage)
                self.assertFalse(coverage["weeklyEventUsable"])
                self.assertEqual(coverage["eventExclusionReason"], reason)
                self.assertEqual(coverage["requestedGameIds"],
                                 classification["requestedGameIds"])
                self.assertEqual(coverage["probabilityStatus"], "unavailable")
                self.assertEqual(coverage["selectedGameIds"], [])

        # Valid two-game event parity.
        draws = np.concatenate([np.full(100, 21.0), np.full(100, 23.0)])
        with mock.patch.object(
                fr, "_weekly_case_arms",
                side_effect=self._fake_arms(draws)):
            case, reason = fr.build_weekly_case(
                origin=origin, schedule=schedule_fixture,
                final_rows={(g1, "p1"): tie_row, (g2, "p1"): win_row},
                weights=AUDIT_WEIGHTS, player_id="p1",
                team_numeric=TEAM_NUMERIC, week=week,
                week_start=week_start, selected_game_ids=[g1, g2],
                league=LEAGUE, scoring_version="sv")
        self.assertIsNone(reason)
        classified = classify(
            [g1, g2], {(g1, "p1"): tie_row, (g2, "p1"): win_row})
        self.assertIsNone(classified["exclusionReason"])
        self.assertEqual(classified["usableGameIds"], [g1, g2])
        self.assertEqual(classified["coverage"]["status"], "complete")
        self.assertTrue(classified["coverage"]["weeklyEventUsable"])
        self.assertEqual(case["gameSetCoverage"]["requestedGameIds"],
                         classified["coverage"]["requestedGameIds"])
        self.assertEqual(case["gameSetCoverage"]["usableGameIds"],
                         classified["coverage"]["usableGameIds"])
        self.assertEqual(case["gameSetCoverage"]["status"], "complete")

    def test_weekly_validation_candidate_selection_evaluator_and_decisions(self):
        week = 8
        week_start = date(2026, 12, 7)
        g1 = "g1"
        scheduled = {
            "gameId": g1, "date": "2026-12-08", "week": week,
            "home": "DEN", "away": "LAL",
            "tipoff": "2026-12-08T23:00:00+00:00",
        }
        schedule_fixture = {
            "weekStarts": {week: week_start},
            "byId": {g1: scheduled},
            "teams": {"10": "DEN", "20": "LAL"},
            "games": [scheduled],
        }
        origin_value = replay_origin.origin_for_day(week_start)
        final_rows = [_played_row(g1, "2026-12-08", player="p1")]
        for _index in range(5):
            final_rows.append(_played_row(g1, "2026-12-08", player="p5"))
        week_evidence = {week: {
            "origin": origin_value,
            "knownDateBound": "2026-12-07T12:00:00+00:00",
            "histories": {"p1": _rows_for("p1", count=8)},
        }}
        selected, stats = weekly_validation._candidate_cases(
            None, schedule_fixture, final_rows, [week], index=object(),
            week_evidence=week_evidence)
        self.assertEqual([row["playerId"] for row in selected[week]], ["p1"])
        self.assertEqual(stats[week]["excludedGameSetReasons"],
                         {"selected_game_count_not_1_to_4": 1})
        self.assertEqual(stats[week]["selectedCases"], 1)

        # Failure path: scheduled game metadata missing yields complete
        # coverage evidence without changing the legacy failure shape.
        case = {
            "playerId": "p1", "week": week, "weekStart": "2026-12-07",
            "origin": origin_value,
            "targetRows": [{"game": "g_missing", "team": "10",
                            "date": "2026-12-08"}],
            "priorPlayed": [],
        }
        missing_schedule = {
            "weekStarts": {week: week_start}, "byId": {},
            "teams": {"10": "DEN"}, "games": [],
        }
        failed = weekly_validation._evaluate_case(
            case, missing_schedule, {"pts": 0.5}, {}, TeamHistory([]),
            [22.0], {}, evidence={})
        self.assertFalse(failed["usable"])
        self.assertEqual(failed["reason"], "GAME_NOT_IN_SCHEDULE")
        self.assertEqual(failed["requestedGameIds"], ["g_missing"])
        self.assertEqual(failed["usableGameIds"], [])
        self.assertEqual(failed["omittedGameIds"], ["g_missing"])
        self.assertEqual(failed["omitted"][0]["reason"],
                         "game_not_in_schedule")
        self.assertEqual(failed["coverageStatus"], "unavailable")
        self.assertEqual(failed["probabilityStatus"], "unavailable")
        self.assertEqual(failed["gameSetCoverage"]["eventExclusionReason"],
                         "GAME_NOT_IN_SCHEDULE")
        self.assertFalse(failed["gameSetCoverage"]["weeklyEventUsable"])
        _assert_schema(self, failed["gameSetCoverage"])

        # Success path with a stubbed production forecast carries full
        # coverage and preserves the existing arm/threshold structure.
        success_case = {
            "playerId": "p1", "week": week, "weekStart": "2026-12-07",
            "origin": origin_value,
            "targetRows": [_played_row(g1, "2026-12-08")],
            "priorPlayed": [],
        }
        fake_forecast = {
            "forecastBasis": "assumes_playing",
            "_draws": [10.0, 30.0],
        }
        fake_identity = {
            "version": "origin-identity-1", "playerId": "p1",
            "gameId": g1, "targetDate": "2026-12-08",
            "origin": origin_value, "team": "10", "opponent": "20",
            "homeAway": 1, "confirmed": True,
            "scheduleAuthoritative": True,
            "scheduledTipoff": "2026-12-08T23:00:00+00:00",
            "reasons": [],
        }
        with mock.patch.object(
                weekly_validation.replay_origin, "resolve_origin_identity",
                return_value=fake_identity), mock.patch.object(
                weekly_validation.replay_origin, "resolve_grading_target",
                return_value={"usable": True}), mock.patch.object(
                weekly_validation.replay_origin, "production_forecast",
                return_value=fake_forecast):
            evaluated = weekly_validation._evaluate_case(
                success_case, schedule_fixture, {"pts": 0.5}, {},
                TeamHistory([]), [22.0], {}, evidence={})
        self.assertTrue(evaluated["usable"])
        self.assertEqual(evaluated["requestedGameIds"], [g1])
        self.assertEqual(evaluated["usableGameIds"], [g1])
        self.assertEqual(evaluated["eligibleGameIds"], [g1])
        self.assertEqual(evaluated["distributionGameIds"], [g1])
        self.assertEqual(evaluated["omittedGameIds"], [])
        self.assertEqual(evaluated["coverageStatus"], "complete")
        self.assertEqual(evaluated["probabilityStatus"], "available")
        self.assertEqual(evaluated["probabilityGameIds"], [g1])
        coverage = evaluated["gameSetCoverage"]
        _assert_schema(self, coverage)
        self.assertTrue(coverage["weeklyEventUsable"])
        self.assertEqual(coverage["status"], "complete")
        self.assertEqual(set(evaluated["arms"]), {"independent", "shared_role"})
        self.assertIn("pathModelVersion",
                      evaluated["arms"]["independent"])

        # Saved-decision recording and replay/finalization share the exact
        # coverage semantics and reconstruction on legacy rows.
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "weekly_decisions.db")
            try:
                specs = [
                    {"gameId": "0022600801", "date": "2026-12-12",
                     "tipoff": "2026-12-12T00:00:00+00:00",
                     "draws": (10, 30)},
                    {"gameId": "0022600802", "date": "2026-12-13",
                     "tipoff": "2026-12-13T00:00:00+00:00",
                     "draws": None},
                ]
                decision = _record_decision(
                    db, specs, score=20.0,
                    decision_at="2026-12-10T12:00:00+00:00")
                item = decision["gameSetCoverage"]
                _assert_schema(self, item)
                self.assertEqual(decision["requestedGameIds"],
                                 ["0022600801", "0022600802"])
                self.assertEqual(decision["usableGameIds"], ["0022600801"])
                self.assertEqual(decision["absentDrawGameIds"],
                                 ["0022600802"])
                self.assertEqual(decision["coverageStatus"], "partial")
                self.assertEqual(decision["probabilityStatus"], "available")
                self.assertEqual(decision["omittedGameIds"],
                                 ["0022600802"])

                resolver = _exact_resolver({
                    "0022600801": {"realizedFpts": 25.0,
                                   "realizedRawFpts": 25.0, "beat": True},
                    "0022600802": {"realizedFpts": 15.0,
                                   "realizedRawFpts": 15.0, "beat": False},
                })
                graded = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00",
                    final_resolver=resolver)
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertTrue(graded["beat"])
                self.assertEqual(graded["requestedGameIds"],
                                 decision["requestedGameIds"])
                self.assertEqual(graded["usableGameIds"],
                                 decision["usableGameIds"])
                self.assertEqual(graded["omittedGameIds"],
                                 decision["omittedGameIds"])
                self.assertEqual(graded["absentDrawGameIds"],
                                 decision["absentDrawGameIds"])
                self.assertEqual(graded["coverageStatus"], "partial")
                self.assertEqual(graded["probabilityStatus"], "available")
                self.assertEqual(graded["gameSetCoverage"]["grading"][
                    "requestedGameIds"], decision["requestedGameIds"])
                self.assertEqual(graded["gameSetCoverage"]["grading"][
                    "eligibleGameIds"], decision["usableGameIds"])
                self.assertEqual(graded["gameSetCoverage"]["grading"][
                    "selectedGameIds"], ["0022600801"])
                self.assertEqual(graded["gameSetCoverage"]["grading"][
                    "selectedPlayedGameIds"], ["0022600801"])
                self.assertEqual(graded["gameSetCoverage"]["grading"][
                    "weeklyStatus"], "graded")
                self.assertEqual(graded["weekly"]["requestedGameIds"],
                                 decision["requestedGameIds"])
                self.assertEqual(graded["weekly"]["eligibleGameIds"],
                                 decision["usableGameIds"])
                self.assertEqual(graded["weekly"]["usableGameIds"],
                                 decision["usableGameIds"])
                self.assertEqual(graded["weekly"]["omittedGameIds"],
                                 decision["omittedGameIds"])

                excluded = fr._excluded_decision_payload(
                    decision, "forecast_revision_expired")
                self.assertEqual(excluded["gradeStatus"], "excluded")
                self.assertEqual(excluded["requestedGameIds"],
                                 decision["requestedGameIds"])
                self.assertEqual(excluded["eligibleGameIds"],
                                 decision["usableGameIds"])
                self.assertEqual(excluded["omittedGameIds"],
                                 decision["omittedGameIds"])
                self.assertEqual(excluded["coverageStatus"], "partial")
                self.assertEqual(excluded["gameSetCoverage"]["grading"][
                    "weeklyStatus"], "excluded")
                self.assertEqual(excluded["gameSetCoverage"]["grading"][
                    "weeklyReason"], "forecast_revision_expired")
                self.assertEqual(excluded["weekly"]["requestedGameIds"],
                                 decision["requestedGameIds"])
                _assert_schema(self, excluded["gameSetCoverage"])

                loaded = weekly_validation._load_decisions(db)
                self.assertTrue(loaded["available"])
                self.assertEqual(loaded["decisionCount"], 1)
                row = loaded["decisions"][0]
                self.assertEqual(row["requestedGameIds"],
                                 decision["requestedGameIds"])
                self.assertEqual(row["usableGameIds"],
                                 decision["usableGameIds"])
                self.assertEqual(row["absentDrawGameIds"],
                                 decision["absentDrawGameIds"])
                self.assertEqual(row["omittedGameIds"],
                                 decision["omittedGameIds"])
                self.assertEqual(row["coverageStatus"], "partial")
                self.assertEqual(row["probabilityStatus"], "available")
                _assert_schema(self, row["gameSetCoverage"])
                self.assertEqual(
                    loaded["gameSetCoverage"]["coverageStatusCounts"],
                    {"partial": 1})
            finally:
                db.close()

    def test_run_replay_reports_weekly_game_set_coverage_summary(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "replay_coverage.db")
            try:
                stamp = "2026-12-16T10:00:00+00:00"
                lock_save_snapshot(db, stamp, lock_snapshot(
                    stamp, {"p1": []}, league=LEAGUE, roster=ROSTER,
                    model="m1", scoring="s1", weights=WEIGHTS),
                    league=LEAGUE, roster=ROSTER)
                _save_final(db, "g1", "2026-12-08", pts=44, ast=0)
                scheduled, teams = _scheduled_game(
                    "g1", day="2026-12-08", week=8,
                    tipoff="2026-12-08T23:00:00+00:00")
                schedule_fixture = _schedule(
                    [scheduled], teams=teams,
                    week_starts={8: date(2026, 12, 7)})

                def builder(target_date, issue_time):
                    return _origin(
                        histories=_artifacts()["histories"],
                        target_date=str(target_date))

                report = fr.run_replay(
                    db, blocks=("retrospective_audit",),
                    schedule=schedule_fixture, origin_builder=builder,
                    thresholds=[22.0])
                block = report["blocks"]["retrospective_not_untouched"]
                self.assertEqual(block["weekly"]["n"], 1)
                summary = block["weekly"]["gameSetCoverage"]
                self.assertEqual(summary["schemaVersion"],
                                 game_sets.COVERAGE_SCHEMA_VERSION)
                self.assertEqual(summary["semanticsVersion"],
                                 game_sets.SEMANTICS_VERSION)
                self.assertEqual(summary["casesWithCoverage"], 1)
                self.assertEqual(summary["statusCounts"], {"complete": 1})
                self.assertEqual(summary["requestedGameCount"], 1)
                self.assertEqual(summary["usableGameCount"], 1)
                self.assertEqual(summary["omittedGameCount"], 0)
                self.assertEqual(summary["omittedByReason"], {})
                self.assertEqual(summary["excludedCaseOmittedByReason"],
                                 {"pending_final": 2})
                self.assertEqual(
                    block["weekly"]["selection"]["excludedGameSetReasons"],
                    {"pending_final": 2})
                self.assertEqual(block["weekly"]["selection"]["weeks"]["8"][
                    "selectedCases"], 1)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
