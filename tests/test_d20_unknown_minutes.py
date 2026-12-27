"""D20 acceptance tests: unknown minutes are incomplete weekly evidence.

Synthetic temporary-SQLite/in-memory fixtures only.  No production or baseline
database is written.  Rows with a box line and unknown/missing/corrupt minutes
remain in the possible qualifying set unless a verified fact (documented DNP,
an eligible documented restriction or a finite positive below-floor workload)
excludes them.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from unittest import mock

from . import model, service
from .service import connect, pack
from .test_grading_consumers import row_for

WEIGHTS = {"pts": 1, "tf": -0.5, "ff": -1}
WEEK_BY_DATE = {
    "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10,
    "2026-12-07": 11, "2026-12-09": 11,
}


def fixture_row(day, game, pts, *, player="p1", discipline=True, **overrides):
    row = row_for(day, game, player=player, discipline=discipline,
                  tf=0, ff=0, pts=pts)
    row["team"] = "DEN"
    row.update(overrides)
    return row


def missing_minutes_row(pts=30):
    row = fixture_row("2026-12-04", "g2", pts)
    del row["min"]
    return row


def snapshot(value_extra=None):
    value = {
        "schemaVersion": 1, "modelVersion": model.VERSION,
        "scoringVersion": model.scoring_version(WEIGHTS),
        "leagueId": "1", "rosterId": "7",
        "issuedAt": "2026-12-09T12:00:00+00:00",
        "dataThrough": "2026-12-09", "currentWeek": 12,
        "scoringWeights": dict(WEIGHTS),
        "scheduleWeeksByDate": {
            "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10},
        "people": {"p1": {"id": "p1", "name": "Test Player",
                          "team": "DEN", "nbaTeamId": "DEN"}},
        "forecasts": {"p1": []}, "results": {"p1": []},
        "roster": [{"playerId": "p1"}], "forms": {},
    }
    if value_extra:
        value.update(value_extra)
    return value


class UnknownMinutesWeeklyEvidenceTest(unittest.TestCase):
    def _history(self, rows, **kwargs):
        options = dict(
            current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-09T12:00:00+00:00")
        options.update(kwargs)
        return model.history(
            rows, WEIGHTS, 10, "appearances", date(2026, 12, 10),
            WEEK_BY_DATE, **options)

    def _missing_minutes(self, pts=30):
        return missing_minutes_row(pts)

    def test_missing_minutes_box_row_withholds_authoritative_median(self):
        rows = [fixture_row("2026-12-02", "g1", 24), self._missing_minutes()]
        result = self._history(rows)
        highs = result["weeklyHighs"]
        record = highs["highs"][0]
        self.assertFalse(record["weeklyHighComplete"])
        self.assertIsNone(record["high"])
        self.assertIsNone(highs["median"])
        self.assertFalse(highs["authoritativeAvailable"])
        self.assertEqual(highs["authoritativeUnavailableReason"],
                         "NO_VERIFIED_COMPLETE_WEEK")
        self.assertEqual(record["week"], "10")
        self.assertIn("UNKNOWN_PARTICIPATION_EVIDENCE",
                      record["weeklyHighReasons"])
        self.assertIn("MISSING_MINUTES_FOR_PLAYED_STATUS",
                      record["weeklyHighReasons"])
        self.assertEqual(record["missingOrProvisionalGameIds"], ["g2"])
        self.assertEqual(record["pendingScoreGameIds"], ["g2"])
        self.assertEqual(record["missingOrProvisionalCount"], 1)
        self.assertEqual(record["pendingScoreGames"], 1)
        self.assertEqual(highs["incompleteEvidenceWeeks"][0]["gameIds"],
                         ["g2"])
        # Diagnostic estimates and observed lower bound remain available.
        self.assertEqual(record["authoritativeObservedLowerBound"], 24.0)
        self.assertEqual(record["diagnosticHigh"], 24.0)
        self.assertEqual(highs["diagnosticMedian"], 24.0)
        self.assertEqual(highs["diagnosticWeeks"], 1)
        self.assertEqual(highs["floorSensitivity"]["default"]["median"], None)
        self.assertEqual(highs["floorSensitivity"]["default"]["diagnosticMedian"],
                         24.0)
        # Verified attendance/score evidence stays separate from the unknown row.
        self.assertEqual(record["playedGames"], 1)
        self.assertEqual(record["verifiedPlayedGames"], 1)
        self.assertEqual(record["qualifyingGames"], 1)
        self.assertEqual(record["qualifyingGameIds"], ["g1"])
        self.assertEqual(record["playedGameIds"], ["g1"])
        self.assertEqual(record["authoritativeQualifyingGames"], 1)
        self.assertEqual(record["authoritativeQualifyingGameIds"], ["g1"])
        self.assertEqual(record["scoreCohorts"]["unavailable"]["gameIds"], ["g2"])
        self.assertTrue(record["tentative"])
        self.assertEqual(result["summary"]["appearances"], 1)
        self.assertEqual(result["roleComparison"]["recent"]["playedGames"], 1)
        self.assertEqual(
            result["roleComparison"]["scoreEvidence"]["unknownParticipationRows"], 1)
        json.dumps(result, allow_nan=False)

    def test_corrupt_or_nonpositive_minutes_cannot_prove_exclusion(self):
        bad_rows = [
            ("missing", self._missing_minutes()),
            ("nan", fixture_row("2026-12-04", "g2", 30, min=float("nan"))),
            ("negative", fixture_row("2026-12-04", "g2", 30, min=-2)),
            ("string", fixture_row("2026-12-04", "g2", 30, min="bad")),
            ("played_zero", fixture_row("2026-12-04", "g2", 30, min=0)),
            ("unknown_zero", fixture_row("2026-12-04", "g2", 30, min=0,
                                         status="unknown")),
        ]
        for label, bad in bad_rows:
            with self.subTest(label=label):
                result = self._history([fixture_row("2026-12-02", "g1", 24), bad])
                record = result["weeklyHighs"]["highs"][0]
                self.assertFalse(record["weeklyHighComplete"], label)
                self.assertIsNone(record["high"], label)
                self.assertIsNone(result["weeklyHighs"]["median"], label)
                self.assertEqual(record["missingOrProvisionalGameIds"], ["g2"],
                                 label)
                self.assertEqual(record["authoritativeObservedLowerBound"], 24.0,
                                 label)

    def test_verified_facts_can_exclude_unresolved_listed_games(self):
        # Verified DNP is excluded; week remains complete and tentative.
        dnp = {"game": "g2", "date": "2026-12-04", "player": "p1",
               "team": "DEN", "min": 0, "status": "dnp", "reason": "injury"}
        dnp_result = self._history([fixture_row("2026-12-02", "g1", 24), dnp])
        dnp_record = dnp_result["weeklyHighs"]["highs"][0]
        self.assertTrue(dnp_record["weeklyHighComplete"])
        self.assertEqual(dnp_record["high"], 24.0)
        self.assertEqual(dnp_result["weeklyHighs"]["median"], 24.0)
        self.assertEqual(dnp_record["verifiedDnpGames"], 1)
        self.assertEqual(dnp_record["verifiedDnpGameIds"], ["g2"])
        self.assertEqual(dnp_record["missingOrProvisionalGameIds"], [])
        self.assertTrue(dnp_record["tentative"])
        self.assertEqual(dnp_record["qualifyingGames"], 1)

        # A finite positive below-floor workload is excluded without implying DNP.
        below = fixture_row("2026-12-04", "g2", 30, min=4)
        below_result = self._history([fixture_row("2026-12-02", "g1", 24), below])
        below_record = below_result["weeklyHighs"]["highs"][0]
        self.assertTrue(below_record["weeklyHighComplete"])
        self.assertEqual(below_record["high"], 24.0)
        self.assertEqual(below_result["weeklyHighs"]["median"], 24.0)
        self.assertEqual(below_record["playedGames"], 2)
        self.assertEqual(below_record["verifiedPlayedGames"], 2)
        self.assertEqual(below_record["qualifyingGames"], 1)
        self.assertEqual(below_record["qualifyingGameIds"], ["g1"])
        self.assertEqual(below_record["verifiedDnpGames"], 0)
        self.assertEqual(below_record["missingOrProvisionalGameIds"], [])
        self.assertTrue(below_record["tentative"])

        # An eligible documented restriction excludes an unresolved game.
        restriction = {
            "type": "minutes_cap", "effectiveDate": "2026-12-04",
            "endDate": "2026-12-04",
            "knownFrom": "2026-12-03T12:00:00+00:00",
            "note": "documented cap",
        }
        restricted = self._history(
            [fixture_row("2026-12-02", "g1", 24), self._missing_minutes()],
            restrictions=[restriction])
        restricted_record = restricted["weeklyHighs"]["highs"][0]
        self.assertTrue(restricted_record["weeklyHighComplete"])
        self.assertEqual(restricted_record["high"], 24.0)
        self.assertEqual(restricted["weeklyHighs"]["median"], 24.0)
        self.assertEqual(restricted_record["missingOrProvisionalGameIds"], [])
        # A restriction known only after the cutoff cannot exclude the game.
        late = self._history(
            [fixture_row("2026-12-02", "g1", 24), self._missing_minutes()],
            as_of="2026-12-03T00:00:00+00:00", restrictions=[restriction])
        late_record = late["weeklyHighs"]["highs"][0]
        self.assertFalse(late_record["weeklyHighComplete"])
        self.assertIsNone(late_record["high"])
        self.assertEqual(late_record["missingOrProvisionalGameIds"], ["g2"])

    def test_real_one_game_week_and_provisional_fpts(self):
        one_game = self._history(
            [fixture_row("2026-12-02", "g1", 24)],
            resolver_schedule={"10": {
                "scheduledGames": 1, "verified": True, "source": "fixture",
                "teamScheduledOneGame": True, "scheduledGameIds": ["g1"],
                "completedGameIds": ["g1"],
                "missingCompletedOutcomeGameIds": [],
                "scheduledFutureGameIds": []}},
            resolver_coverage={"available": True, "source": "fixture"})
        record = one_game["weeklyHighs"]["highs"][0]
        self.assertTrue(record["weeklyHighComplete"])
        self.assertEqual(record["high"], 24.0)
        self.assertTrue(record["tentative"])
        self.assertEqual(record["qualifyingGames"], 1)
        self.assertEqual(record["scheduledGames"], 1)
        self.assertTrue(record["teamScheduledOneGame"])

        provisional = self._history([
            fixture_row("2026-12-02", "g1", 24),
            fixture_row("2026-12-04", "g2", 40, discipline=False),
        ])
        prov_record = provisional["weeklyHighs"]["highs"][0]
        self.assertFalse(prov_record["weeklyHighComplete"])
        self.assertIsNone(prov_record["high"])
        self.assertIsNone(provisional["weeklyHighs"]["median"])
        self.assertIn("PROVISIONAL_SCORE_EVIDENCE",
                      prov_record["weeklyHighReasons"])
        self.assertEqual(prov_record["provisionalGameIds"], ["g2"])
        self.assertEqual(prov_record["missingOrProvisionalGameIds"], ["g2"])
        self.assertEqual(prov_record["authoritativeObservedLowerBound"], 24.0)
        self.assertEqual(prov_record["diagnosticHigh"], 40.0)
        self.assertEqual(prov_record["provisionalHigh"], 40.0)

    def test_schedule_known_but_completion_missing(self):
        rows = [fixture_row("2026-12-02", "g1", 24), self._missing_minutes()]
        result = self._history(
            rows,
            resolver_schedule={"10": {
                "scheduledGames": 2, "verified": True, "source": "fixture",
                "teamScheduledOneGame": False,
                "scheduledGameIds": ["g1", "g2"],
                "completedGameIds": ["g1", "g2"],
                "missingCompletedOutcomeGameIds": ["g2"],
                "scheduledFutureGameIds": []}},
            resolver_coverage={"available": True, "source": "fixture"},
            week_info={"10": {
                "weekComplete": False,
                "incompleteReasons": ["MISSING_COMPLETED_PLAYER_OUTCOMES"]}})
        record = result["weeklyHighs"]["highs"][0]
        self.assertFalse(record["weeklyHighComplete"])
        self.assertIsNone(record["high"])
        self.assertIsNone(result["weeklyHighs"]["median"])
        self.assertIn("MISSING_COMPLETED_PLAYER_OUTCOMES",
                      record["weeklyHighReasons"])
        self.assertEqual(record["missingCompletedOutcomeGameIds"], ["g2"])
        self.assertEqual(record["missingOrProvisionalGameIds"], ["g2"])
        self.assertEqual(record["authoritativeObservedLowerBound"], 24.0)
        # Even without a represented box row, a missing completed outcome
        # withholds the authoritative median and keeps the schedule game ID.
        no_row = self._history(
            [fixture_row("2026-12-02", "g1", 24)],
            resolver_schedule={"10": {
                "scheduledGames": 2, "verified": True, "source": "fixture",
                "scheduledGameIds": ["g1", "g2"],
                "completedGameIds": ["g1", "g2"],
                "missingCompletedOutcomeGameIds": ["g2"],
                "scheduledFutureGameIds": []}},
            resolver_coverage={"available": True, "source": "fixture"})
        no_row_record = no_row["weeklyHighs"]["highs"][0]
        self.assertFalse(no_row_record["weeklyHighComplete"])
        self.assertIsNone(no_row_record["high"])
        self.assertIn("MISSING_COMPLETED_PLAYER_OUTCOMES",
                      no_row_record["weeklyHighReasons"])
        self.assertEqual(no_row_record["missingCompletedOutcomeGameIds"], ["g2"])
        self.assertEqual(no_row_record["authoritativeObservedLowerBound"], 24.0)


class ServiceHistoryUnknownMinutesTest(unittest.TestCase):
    def _database(self):
        tmp = tempfile.TemporaryDirectory(prefix="d20-")
        self.addCleanup(tmp.cleanup)
        db = connect(Path(tmp.name) / "history.db")
        self.addCleanup(db.close)
        return db

    def _seed(self, db, rows, issued="2026-12-05T12:00:00+00:00"):
        service._save_appearances(db, rows, issued)

    def _insert_snapshot(self, db, snap):
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                   (snap["leagueId"], snap["rosterId"], snap["issuedAt"],
                    pack(snap)))
        db.commit()

    def test_saved_snapshot_history_windows_cli_and_later_revision(self):
        db = self._database()
        g1 = fixture_row("2026-12-02", "g1", 24)
        g2 = missing_minutes_row(30)
        self._seed(db, [g1, g2])
        snap = snapshot()
        self._insert_snapshot(db, snap)
        appearances = service.player_history(
            db, snap, "p1", 10, "appearances")
        team_games = service.player_history(db, snap, "p1", 10, "teamGames")
        for label, result in (("appearances", appearances),
                              ("teamGames", team_games)):
            with self.subTest(window=label):
                record = result["weeklyHighs"]["highs"][0]
                self.assertFalse(record["weeklyHighComplete"], label)
                self.assertIsNone(record["high"], label)
                self.assertIsNone(result["weeklyHighs"]["median"], label)
                self.assertEqual(record["missingOrProvisionalGameIds"], ["g2"],
                                 label)
                self.assertIn("UNKNOWN_PARTICIPATION_EVIDENCE",
                              record["weeklyHighReasons"], label)
                self.assertEqual(record["authoritativeObservedLowerBound"], 24.0,
                                 label)
                self.assertEqual(record["diagnosticHigh"], 24.0, label)
                self.assertEqual(record["qualifyingGames"], 1, label)
                self.assertEqual(record["qualifyingGameIds"], ["g1"], label)
                self.assertTrue(record["tentative"], label)
                if label == "appearances":
                    by_game = {row["gameId"]: row for row in result["games"]}
                    self.assertEqual(by_game["g1"]["outcome"], "played")
                    # Unknown participation is not part of verified attendance.
                    self.assertNotIn("g2", by_game)
                    self.assertEqual(result["summary"]["appearances"], 1)
                    self.assertEqual(result["summary"]["totalMinutes"], 32.5)

        # Normal CLI player-history JSON uses the same resolver/evidence.
        cli_main = __import__("fantasy_projections.__main__", fromlist=["cli"])
        buffer = io.StringIO()
        db_path = db.execute("PRAGMA database_list").fetchone()[2]
        with mock.patch.object(sys, "argv", [
                "fantasy_projections", "--db", str(db_path),
                "player-history", "--league", "1", "--roster", "7",
                "--player", "p1", "--last-n", "10",
                "--as-of", "2026-12-09T12:00:00+00:00", "--json"]):
            with redirect_stdout(buffer):
                cli_main.cli()
        cli_result = json.loads(buffer.getvalue())
        cli_record = cli_result["weeklyHighs"]["highs"][0]
        self.assertFalse(cli_record["weeklyHighComplete"])
        self.assertIsNone(cli_record["high"])
        self.assertIsNone(cli_result["weeklyHighs"]["median"])
        self.assertEqual(cli_record["missingOrProvisionalGameIds"], ["g2"])
        json.dumps(cli_result, allow_nan=False)

        # A later appearance revision that resolves minutes completes the week
        # without rewriting the earlier saved snapshot view.
        corrected = fixture_row("2026-12-04", "g2", 30, min=35)
        self._seed(db, [corrected], issued="2026-12-10T12:00:00+00:00")
        later_snap = snapshot({
            "issuedAt": "2026-12-11T12:00:00+00:00",
            "dataThrough": "2026-12-11",
            "currentWeek": 12,
        })
        self._insert_snapshot(db, later_snap)
        later = service.player_history(db, later_snap, "p1", 10, "appearances")
        later_record = later["weeklyHighs"]["highs"][0]
        self.assertTrue(later_record["weeklyHighComplete"])
        self.assertEqual(later_record["high"], 30.0)
        self.assertEqual(later["weeklyHighs"]["median"], 30.0)
        self.assertEqual(later_record["qualifyingGames"], 2)
        self.assertFalse(later_record["tentative"])
        self.assertEqual(later_record["missingOrProvisionalGameIds"], [])
        earlier_again = service.player_history(
            db, snap, "p1", 10, "appearances")
        self.assertFalse(earlier_again["weeklyHighs"]["highs"][0]
                         ["weeklyHighComplete"])
        self.assertIsNone(earlier_again["weeklyHighs"]["median"])


if __name__ == "__main__":
    unittest.main()
