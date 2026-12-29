"""Regression tests for scoring inputs."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import unittest

import numpy as np

from . import calibration
from . import form
from . import grading_evidence
from . import ml_features
from . import ml_replay
from . import model
from . import replay_origin
from . import scoring_line
from . import service
from . import sources
from . import thresholds
from .model import VERSION
from .model import scoring_version
from .scorecard import scorecard
from .scorecard import update_scorecard
from .service import _save_appearances
from .service import connect
from .service import pack
from .test_grading_consumers import row_for
from .test_replay_origin import STANDARD_WEIGHTS
from .test_replay_origin import build_refresh_fixture
from .test_thresholds import appearance_row
from .test_thresholds import insert_snapshot
from .test_thresholds import saved_forecast
from .test_thresholds import test_snapshot


# Unknown minutes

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


# Scoring source provenance

SAVED_LABEL = (
    "SCORING_FROM_SAVED_OFFLINE_LEAGUE_SETTINGS_UNVERIFIED_AT_REFRESH")
SAVED_FALLBACK_LABEL = (
    "SCORING_FROM_SAVED_OFFLINE_LEAGUE_SETTINGS_FALLBACK")
CACHED_LABEL = "SCORING_FROM_STALE_CACHED_LEAGUE_SETTINGS_FALLBACK"


def _normalized(weights):
    return {str(key): float(value) for key, value in weights.items()}


def _settings(weights=None, *, name="Synthetic League", season="2026"):
    return {
        "season": season,
        "name": name,
        "scoring_settings": dict(weights or STANDARD_WEIGHTS),
    }


@contextlib.contextmanager
def _capture_refresh_evidence():
    captured = []
    original = replay_origin.EvidenceIndex.evidence

    def spy(index, *args, **kwargs):
        result = original(index, *args, **kwargs)
        supplied = kwargs.get("scoring_provenance")
        if (kwargs.get("policy") == "refresh"
                and isinstance(supplied, dict)
                and supplied.get("contractVersion")
                == replay_origin.SCORING_SOURCE_PROVENANCE_VERSION):
            captured.append(copy.deepcopy(
                result.get("scoringProvenance")))
        return result

    with mock.patch.object(replay_origin.EvidenceIndex, "evidence", spy):
        yield captured


def _run_refresh(db, fixture, now, *, offline, league_inputs, archive_dir,
                 http_json=None, latest_injuries=None, clock=None):
    simulated_now = replay_origin.parse_timestamp(clock or now)
    patch_list = [
        mock.patch.object(sources, "league_inputs", league_inputs),
        mock.patch.object(sources, "player_directory",
                          return_value={"12345": "Test Player"}),
        mock.patch.object(
            sources, "build_identity",
            return_value=(fixture["people"], fixture["bySleeper"])),
        mock.patch.object(calibration, "fit_release", return_value=None),
        # D26/D12: a live refresh observes sources and publishes against the
        # request/publication clock, which is distinct from the requested
        # model/data cutoff.  Synthetic online refreshes use a deterministic
        # clock instead of the wall clock.
        mock.patch.object(service, "clock_now", return_value=simulated_now),
    ]
    if http_json is not None:
        patch_list.append(mock.patch.object(sources, "http_json", http_json))
    if latest_injuries is not None:
        patch_list.append(
            mock.patch.object(sources, "latest_injuries", latest_injuries))
    with contextlib.ExitStack() as stack:
        for patcher in patch_list:
            stack.enter_context(patcher)
        return service.refresh(
            db, "L", "tester", offline=offline, archive_dir=archive_dir,
            pdf=None, roster="7",
            now=replay_origin.parse_timestamp(now), retention_days=None)


def _online_seams(db):
    raw_schedule = service._get(db, "schedule")[0]

    def http_json(url):
        if url.endswith("scheduleLeagueV2_1.json"):
            return raw_schedule
        raise OSError("unexpected synthetic URL: " + url)

    def latest_injuries(*args, **kwargs):
        raise OSError("synthetic injury report unavailable")

    return http_json, latest_injuries


def _provenance_record(league, roster, season, weights, issued, *,
                       source_class="saved_offline_settings", **overrides):
    params = dict(
        weights=_normalized(weights),
        source_class=source_class,
        observed_at=None,
        observed_at_source="unavailable_saved_offline_file",
        available_at=issued,
        fresh_at_refresh=False,
        official_league_api_observed=False,
        verified_at_observation=False,
        verified_at_refresh=False,
        strict_point_in_time=False,
        league_id=league,
        season=season,
        roster_id=roster,
        requested_league=league,
        requested_season=season,
        requested_roster=roster,
        source_identity={
            "provider": "sleeper",
            "leagueId": league,
            "settingsSeason": season,
        },
        fallback=False,
    )
    params.update(overrides)
    return replay_origin.build_scoring_source_provenance(**params)


def _insert_scoring_snapshot(db, league, roster, issued, weights, season, *,
                             record=None, include_provenance=True,
                             body_overrides=None):
    weights = _normalized(weights)
    body = {
        "schemaVersion": 1,
        "modelVersion": VERSION,
        "scoringVersion": scoring_version(weights),
        "issuedAt": issued,
        "leagueId": league,
        "rosterId": roster,
        "season": season,
        "scoringWeights": weights,
        "people": {},
        "forecasts": {},
        "results": {},
        "forms": {},
        "roster": [],
        "sources": {},
        "state": "partial",
        "dataThrough": issued[:10],
        "validation": None,
        "scheduleWeeksByDate": {},
    }
    if include_provenance:
        record = record or _provenance_record(
            league, roster, season, weights, issued)
        body["scoringProvenance"] = copy.deepcopy(record)
        body["sources"]["scoring"] = copy.deepcopy(record)
    if body_overrides:
        body.update(body_overrides)
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (league, roster, issued, pack(body)))
    db.commit()
    return body


def _scorecard_snapshot(db, league, season, weights, issued, *, legacy=False):
    weights = _normalized(weights)
    score_version = scoring_version(weights)
    game = f"g-{league}"
    player = f"p-{league}"
    day = "2026-12-03"
    draws = [20.0, 22.0, 22.0, 25.0]
    minutes_draws = [10.0, 25.0, 30.0, 25.0]
    stats = thresholds.forecast_statistics(
        draws, minutes_draws, scoring_version=score_version,
        model_version="m1", issued_at=issued)
    snapshot = test_snapshot(
        league=league, roster="7", issued=issued, weights=weights,
        scoring=score_version, model="m1",
        people={player: {"id": player, "name": f"Player {player}",
                         "team": "DEN"}},
        forecasts={player: [saved_forecast(
            game, day, draws=draws, minutes_draws=minutes_draws,
            issued_at=issued, scoring_version_value=score_version,
            model_version="m1", threshold_stats=stats,
            projected={"p10": 20.0, "p25": 21.0, "p50": 22.0,
                       "p75": 23.5, "p90": 25.0},
            tipoff=f"{day}T12:00:00+00:00")]},
        roster_rows=[{"playerId": player, "sleeperId": f"s-{player}",
                      "name": f"Player {player}"}])
    snapshot["season"] = season
    if not legacy:
        record = _provenance_record(
            league, "7", season, weights, issued)
        snapshot["scoringProvenance"] = copy.deepcopy(record)
        snapshot["sources"] = {"scoring": copy.deepcopy(record)}
    insert_snapshot(db, snapshot, league=league, roster="7")
    return game, player, score_version


class OfflineAndOnlineRefreshProvenanceTest(unittest.TestCase):
    def test_offline_refresh_labels_saved_in_forecast_and_origin_scoring(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "offline.db")
            try:
                fixture = build_refresh_fixture(db)
                weights = _normalized(fixture["settings"]["scoring_settings"])
                weights_hash = replay_origin.scoring_weights_sha256(weights)
                with _capture_refresh_evidence() as captured:
                    response = _run_refresh(
                        db, fixture, fixture["issued"], offline=True,
                        league_inputs=mock.Mock(return_value=(
                            fixture["settings"], fixture["rosters"],
                            fixture["directory"], "owner1")),
                        archive_dir=None)
                snapshot = service.snapshot(db, "L", "7")
                self.assertEqual(
                    snapshot["sources"]["sleeper"],
                    {"status": "saved", "fetchedAt": None})
                self.assertEqual(snapshot["sources"]["scoring"]["status"],
                                 "saved")
                self.assertEqual(snapshot["sources"]["scoring"]["fetchedAt"],
                                 None)
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(
                    provenance["contractVersion"],
                    replay_origin.SCORING_SOURCE_PROVENANCE_VERSION)
                self.assertEqual(provenance["sourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(
                    provenance["source"],
                    "saved_offline_league_settings")
                self.assertEqual(provenance["availability"], "saved_offline")
                self.assertEqual(provenance["observedAt"], None)
                self.assertEqual(provenance["observedAtSource"],
                                 "unavailable_saved_offline_file")
                self.assertEqual(provenance["availableAt"], fixture["issued"])
                self.assertFalse(provenance["officialLeagueApiObserved"])
                self.assertFalse(provenance["freshAtRefresh"])
                self.assertFalse(provenance["verifiedAtObservation"])
                self.assertFalse(provenance["verifiedAtRefresh"])
                self.assertFalse(provenance["strictPointInTime"])
                self.assertFalse(provenance["scoringSourceVerified"])
                self.assertEqual(provenance["scoringWeightsSha256"],
                                 weights_hash)
                self.assertEqual(provenance["scoringVersion"],
                                 scoring_version(weights))
                self.assertEqual(provenance["leagueId"], "L")
                self.assertEqual(provenance["season"], "2026")
                self.assertEqual(provenance["rosterId"], "7")
                self.assertEqual(
                    provenance["sourceIdentity"]["savedSettings"],
                    "data/sleeper/L/league-*.json")
                self.assertEqual(
                    provenance["sourceIdentity"]["settingsSeason"], "2026")
                self.assertIn(SAVED_LABEL,
                              provenance["approximationLabels"])
                # Forecast evidence emitted by refresh carries the same saved
                # classification instead of inventing a live observation.
                self.assertEqual(len(captured), 1)
                forecast_prov = captured[0]
                self.assertEqual(forecast_prov["sourceClass"],
                                 "saved_offline_settings")
                self.assertFalse(forecast_prov["strictPointInTime"])
                self.assertFalse(forecast_prov["scoringSourceVerified"])
                self.assertIsNone(forecast_prov["observedAt"])
                self.assertNotIn("liveLeagueApiObservation", forecast_prov)
                self.assertEqual(
                    forecast_prov["configurationClass"],
                    "saved_offline_league_scoring_at_refresh")
                self.assertEqual(forecast_prov["approximation"], SAVED_LABEL)
                self.assertEqual(
                    response["sources"]["scoring"]["status"], "saved")
                self.assertEqual(
                    service.public_meta(snapshot)["scoringProvenance"]
                    ["sourceClass"], "saved_offline_settings")
                # Later origin scoring metadata keeps the saved source and
                # original lack of observation time while weights stay usable.
                index = replay_origin.EvidenceIndex(db)
                resolved, meta = index.scoring_at(
                    "2026-12-11T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["source"], "origin_snapshot")
                self.assertEqual(meta["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(meta["configurationClass"],
                                 "saved_offline_league_scoring_at_refresh")
                self.assertEqual(meta["resolutionClass"],
                                 "historical_origin_snapshot")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIsNone(meta["observedAt"])
                self.assertEqual(meta["observedAtSource"],
                                 "unavailable_saved_offline_file")
                self.assertEqual(meta["availability"], "saved_offline")
                self.assertEqual(meta["availableAt"], fixture["issued"])
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertEqual(meta["scoringVersion"],
                                 scoring_version(weights))
                self.assertTrue(meta["provenanceAvailable"])
                self.assertEqual(meta["provenanceConflicts"], [])
                self.assertIn(SAVED_LABEL, meta["approximationLabels"])
                self.assertEqual(
                    meta["snapshotScoringProvenance"]["sourceClass"],
                    "saved_offline_settings")
            finally:
                db.close()

    def test_fresh_online_refresh_records_true_observation_and_verification(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = connect(tmp / "online.db")
            try:
                fixture = build_refresh_fixture(db)
                archive_dir = tmp / "empty-archive"
                archive_dir.mkdir()
                http_json, latest_injuries = _online_seams(db)
                weights = _normalized(fixture["settings"]["scoring_settings"])
                weights_hash = replay_origin.scoring_weights_sha256(weights)
                with _capture_refresh_evidence() as captured:
                    _run_refresh(
                        db, fixture, fixture["issued"], offline=False,
                        league_inputs=mock.Mock(return_value=(
                            fixture["settings"], fixture["rosters"],
                            fixture["directory"], "owner1")),
                        archive_dir=archive_dir, http_json=http_json,
                        latest_injuries=latest_injuries)
                snapshot = service.snapshot(db, "L", "7")
                sleeper_source = snapshot["sources"]["sleeper"]
                self.assertEqual(sleeper_source["status"], "ok")
                self.assertEqual(sleeper_source["fetchedAt"],
                                 fixture["issued"])
                self.assertEqual(sleeper_source["observedAt"],
                                 fixture["issued"])
                self.assertEqual(snapshot["sources"]["scoring"]["status"],
                                 "ok")
                self.assertEqual(
                    snapshot["sources"]["scoring"]["fetchedAt"],
                    fixture["issued"])
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(provenance["sourceClass"],
                                 "fresh_official_league_api")
                self.assertEqual(provenance["source"],
                                 "sleeper_league_api_league_settings")
                self.assertEqual(provenance["availability"],
                                 "fresh_official_observation")
                self.assertEqual(provenance["observedAt"],
                                 fixture["issued"])
                self.assertEqual(provenance["observedAtSource"],
                                 "refresh_issue_timestamp")
                self.assertEqual(provenance["availableAt"],
                                 fixture["issued"])
                self.assertTrue(provenance["freshAtRefresh"])
                self.assertTrue(provenance["officialLeagueApiObserved"])
                self.assertTrue(provenance["verifiedAtObservation"])
                self.assertTrue(provenance["verifiedAtRefresh"])
                self.assertTrue(provenance["strictPointInTime"])
                self.assertTrue(provenance["scoringSourceVerified"])
                self.assertEqual(provenance["scoringWeightsSha256"],
                                 weights_hash)
                self.assertEqual(provenance["scoringVersion"],
                                 scoring_version(weights))
                self.assertEqual(provenance["leagueId"], "L")
                self.assertEqual(provenance["season"], "2026")
                self.assertEqual(provenance["rosterId"], "7")
                self.assertIn("/league/L",
                              provenance["sourceIdentity"]["endpoint"])
                self.assertEqual(provenance["sourceIdentity"]["provider"],
                                 "sleeper")
                self.assertEqual(provenance["approximationLabels"], [])
                self.assertEqual(len(captured), 1)
                forecast_prov = captured[0]
                self.assertEqual(forecast_prov["sourceClass"],
                                 "fresh_official_league_api")
                self.assertTrue(forecast_prov["strictPointInTime"])
                self.assertTrue(forecast_prov["scoringSourceVerified"])
                self.assertEqual(forecast_prov["observedAt"],
                                 fixture["issued"])
                self.assertEqual(
                    forecast_prov["liveLeagueApiObservation"]["observedAt"],
                    fixture["issued"])
                self.assertTrue(
                    forecast_prov["liveLeagueApiObservation"]["freshAtRefresh"])
                self.assertFalse(
                    forecast_prov["liveLeagueApiObservation"]["staleFallback"])
                self.assertTrue(
                    forecast_prov["liveLeagueApiObservation"]
                    ["strictPointInTime"])
                self.assertNotIn("approximation", forecast_prov)
                # Later origin metadata keeps the fresh observed timestamp,
                # exact hash and strict verification status.
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-11T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["scoringSourceClass"],
                                 "fresh_official_league_api")
                self.assertEqual(meta["configurationClass"],
                                 "live_league_api_fixed_scoring_at_refresh")
                self.assertTrue(meta["strictPointInTime"])
                self.assertTrue(meta["scoringSourceVerified"])
                self.assertEqual(meta["observedAt"], fixture["issued"])
                self.assertEqual(meta["availability"],
                                 "fresh_official_observation")
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertEqual(meta["provenanceConflicts"], [])
            finally:
                db.close()

    def test_stale_cached_settings_preserve_original_observation_and_are_not_fresh(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = connect(tmp / "cached.db")
            try:
                fixture = build_refresh_fixture(db)
                archive_dir = tmp / "empty-archive"
                archive_dir.mkdir()
                http_json, latest_injuries = _online_seams(db)
                weights = _normalized(fixture["settings"]["scoring_settings"])
                weights_hash = replay_origin.scoring_weights_sha256(weights)
                first_issued = fixture["issued"]
                with _capture_refresh_evidence():
                    _run_refresh(
                        db, fixture, first_issued, offline=False,
                        league_inputs=mock.Mock(return_value=(
                            fixture["settings"], fixture["rosters"],
                            fixture["directory"], "owner1")),
                        archive_dir=archive_dir, http_json=http_json,
                        latest_injuries=latest_injuries)
                later_issued = (
                    replay_origin.parse_timestamp(first_issued)
                    + timedelta(hours=6)).isoformat()
                with _capture_refresh_evidence() as captured:
                    _run_refresh(
                        db, fixture, later_issued, offline=False,
                        league_inputs=mock.Mock(
                            side_effect=OSError("network down")),
                        archive_dir=archive_dir,
                        http_json=mock.Mock(
                            side_effect=OSError("network down")),
                        latest_injuries=latest_injuries)
                snapshot = service.snapshot(db, "L", "7")
                self.assertEqual(snapshot["issuedAt"], later_issued)
                sleeper_source = snapshot["sources"]["sleeper"]
                self.assertEqual(sleeper_source["status"], "stale")
                self.assertEqual(sleeper_source["fetchedAt"], first_issued)
                self.assertEqual(sleeper_source["error"], "network down")
                self.assertEqual(snapshot["sources"]["scoring"]["status"],
                                 "stale")
                self.assertEqual(
                    snapshot["sources"]["scoring"]["fetchedAt"],
                    first_issued)
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(provenance["sourceClass"],
                                 "dated_cached_fallback_settings")
                self.assertEqual(provenance["source"],
                                 "cached_previous_league_api_settings")
                self.assertEqual(provenance["availability"],
                                 "stale_cached_fallback")
                self.assertEqual(provenance["observedAt"], first_issued)
                self.assertNotEqual(provenance["observedAt"], later_issued)
                self.assertEqual(
                    provenance["observedAtSource"],
                    "cached_previous_refresh_issue_timestamp")
                self.assertEqual(provenance["availableAt"], later_issued)
                self.assertFalse(provenance["freshAtRefresh"])
                self.assertTrue(provenance["officialLeagueApiObserved"])
                self.assertTrue(provenance["verifiedAtObservation"])
                self.assertFalse(provenance["verifiedAtRefresh"])
                self.assertFalse(provenance["strictPointInTime"])
                self.assertFalse(provenance["scoringSourceVerified"])
                self.assertTrue(provenance["fallback"])
                self.assertEqual(provenance["scoringWeightsSha256"],
                                 weights_hash)
                self.assertEqual(provenance["scoringVersion"],
                                 scoring_version(weights))
                self.assertEqual(provenance["leagueId"], "L")
                self.assertEqual(provenance["season"], "2026")
                self.assertEqual(provenance["rosterId"], "7")
                self.assertEqual(
                    provenance["sourceIdentity"]["cachedObservedAt"],
                    first_issued)
                self.assertIn(CACHED_LABEL,
                              provenance["approximationLabels"])
                self.assertEqual(len(captured), 1)
                forecast_prov = captured[0]
                self.assertEqual(forecast_prov["sourceClass"],
                                 "dated_cached_fallback_settings")
                self.assertFalse(forecast_prov["strictPointInTime"])
                self.assertFalse(forecast_prov["freshAtRefresh"])
                self.assertEqual(forecast_prov["observedAt"], first_issued)
                self.assertEqual(
                    forecast_prov["liveLeagueApiObservation"]["observedAt"],
                    first_issued)
                self.assertTrue(
                    forecast_prov["liveLeagueApiObservation"]["staleFallback"])
                self.assertEqual(forecast_prov["approximation"], CACHED_LABEL)
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-12T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["scoringSourceClass"],
                                 "dated_cached_fallback_settings")
                self.assertEqual(
                    meta["configurationClass"],
                    "cached_previous_online_scoring_fallback")
                self.assertEqual(meta["observedAt"], first_issued)
                self.assertEqual(meta["availability"],
                                 "stale_cached_fallback")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertTrue(meta["officialLeagueApiObserved"])
                self.assertTrue(meta["verifiedAtObservation"])
                self.assertFalse(meta["verifiedAtRefresh"])
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertEqual(meta["provenanceConflicts"], [])
            finally:
                db.close()

    def test_later_online_fetch_and_publication_are_visible_only_at_publication(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = connect(tmp / "later-online.db")
            try:
                fixture = build_refresh_fixture(db)
                archive_dir = tmp / "empty-archive"
                archive_dir.mkdir()
                http_json, latest_injuries = _online_seams(db)
                weights = _normalized(fixture["settings"]["scoring_settings"])
                model_cutoff = fixture["issued"]
                observed_and_published = "2026-12-11T12:00:00+00:00"
                with _capture_refresh_evidence() as captured:
                    _run_refresh(
                        db, fixture, model_cutoff, offline=False,
                        league_inputs=mock.Mock(return_value=(
                            fixture["settings"], fixture["rosters"],
                            fixture["directory"], "owner1")),
                        archive_dir=archive_dir, http_json=http_json,
                        latest_injuries=latest_injuries,
                        clock=observed_and_published)
                snapshot = service.snapshot(db, "L", "7")
                self.assertEqual(snapshot["issuedAt"], model_cutoff)
                publication = snapshot["publication"]
                self.assertEqual(publication["modelCutoffAt"], model_cutoff)
                self.assertEqual(publication["requestStartedAt"],
                                 observed_and_published)
                self.assertEqual(publication["computedAt"],
                                 observed_and_published)
                self.assertEqual(publication["publishedAt"],
                                 observed_and_published)
                self.assertTrue(publication["availabilityVerified"])
                sleeper_source = snapshot["sources"]["sleeper"]
                self.assertEqual(sleeper_source["status"], "ok")
                self.assertEqual(sleeper_source["fetchedAt"],
                                 observed_and_published)
                self.assertEqual(sleeper_source["observedAt"],
                                 observed_and_published)
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(provenance["sourceClass"],
                                 "fresh_official_league_api")
                self.assertEqual(provenance["observedAt"],
                                 observed_and_published)
                self.assertNotEqual(provenance["observedAt"], model_cutoff)
                self.assertTrue(provenance["strictPointInTime"])
                self.assertTrue(provenance["scoringSourceVerified"])
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0]["observedAt"],
                                 observed_and_published)
                index = replay_origin.EvidenceIndex(db)
                # The later observation and its durable publication are not
                # visible to an origin even after the model cutoff but before
                # actual publication.
                resolved, meta = index.scoring_at(
                    "2026-12-11T11:59:59+00:00", league="L",
                    season="2026", roster="7")
                self.assertIsNone(resolved)
                self.assertEqual(meta["source"], "unavailable")
                self.assertEqual(meta["selectionReason"],
                                 "NO_SNAPSHOT_PUBLISHED_AT_ORIGIN")
                resolved, meta = index.scoring_at(
                    observed_and_published, league="L", season="2026",
                    roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["snapshotIssuedAt"], model_cutoff)
                self.assertEqual(meta["observedAt"], observed_and_published)
            finally:
                db.close()

    def test_saved_fallback_after_online_failure_is_labeled_saved(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = connect(tmp / "saved-fallback.db")
            try:
                fixture = build_refresh_fixture(db)
                archive_dir = tmp / "empty-archive"
                archive_dir.mkdir()
                http_json, latest_injuries = _online_seams(db)
                saved = (fixture["settings"], fixture["rosters"],
                         fixture["directory"], "owner1")
                publication_time = "2026-12-10T18:30:00+00:00"
                with _capture_refresh_evidence() as captured, \
                        mock.patch.object(sources, "saved_inputs",
                                          return_value=saved):
                    _run_refresh(
                        db, fixture, fixture["issued"], offline=False,
                        league_inputs=mock.Mock(
                            side_effect=OSError("network down")),
                        archive_dir=archive_dir,
                        http_json=mock.Mock(
                            side_effect=OSError("network down")),
                        latest_injuries=latest_injuries,
                        clock=publication_time)
                snapshot = service.snapshot(db, "L", "7")
                publication = snapshot["publication"]
                self.assertEqual(publication["modelCutoffAt"],
                                 fixture["issued"])
                self.assertEqual(publication["publishedAt"],
                                 publication_time)
                self.assertTrue(publication["availabilityVerified"])
                self.assertEqual(snapshot["sources"]["sleeper"]["status"],
                                 "saved")
                self.assertIsNone(snapshot["sources"]["sleeper"]["fetchedAt"])
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(provenance["sourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(
                    provenance["source"],
                    "saved_offline_league_settings_fallback")
                self.assertEqual(provenance["availability"],
                                 "saved_offline_fallback")
                self.assertIsNone(provenance["observedAt"])
                self.assertFalse(provenance["freshAtRefresh"])
                self.assertFalse(provenance["officialLeagueApiObserved"])
                self.assertFalse(provenance["strictPointInTime"])
                self.assertTrue(provenance["fallback"])
                self.assertIn(SAVED_LABEL,
                              provenance["approximationLabels"])
                self.assertIn(SAVED_FALLBACK_LABEL,
                              provenance["approximationLabels"])
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0]["sourceClass"],
                                 "saved_offline_settings")
                self.assertFalse(captured[0]["strictPointInTime"])
                index = replay_origin.EvidenceIndex(db)
                # Undated saved settings stay unavailable to an origin after
                # the model cutoff but before the snapshot's actual durable
                # publication.
                resolved, meta = index.scoring_at(
                    "2026-12-10T18:15:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertIsNone(resolved)
                self.assertEqual(meta["source"], "unavailable")
                self.assertEqual(meta["selectionReason"],
                                 "NO_SNAPSHOT_PUBLISHED_AT_ORIGIN")
                resolved, meta = index.scoring_at(
                    "2026-12-11T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(
                    resolved, _normalized(fixture["settings"]["scoring_settings"]))
                self.assertEqual(meta["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(meta["availability"],
                                 "saved_offline_fallback")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
            finally:
                db.close()


class OriginScoringResolutionTest(unittest.TestCase):
    def test_future_known_scoring_change_and_scoped_league_season_configs(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "scope.db")
            try:
                weights_a = {"pts": 1.0, "ast": 1.0}
                weights_b = {"pts": 2.5, "ast": 0.5}
                weights_c = {"pts": 1.5, "ast": 2.0}
                t1 = "2026-12-02T12:00:00+00:00"
                t2 = "2026-12-06T12:00:00+00:00"
                _insert_scoring_snapshot(
                    db, "league-1", "R1", t1, weights_a, "2026")
                _insert_scoring_snapshot(
                    db, "league-1", "R1", t2, weights_b, "2026")
                _insert_scoring_snapshot(
                    db, "league-2", "R2", t2, weights_c, "2027")
                index = replay_origin.EvidenceIndex(db)
                before_weights, before = index.scoring_at(
                    "2026-12-04T12:00:00+00:00", league="league-1",
                    season="2026", roster="R1")
                self.assertEqual(before_weights, weights_a)
                self.assertEqual(before["snapshotIssuedAt"], t1)
                self.assertEqual(before["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(
                                     weights_a))
                self.assertEqual(before["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertFalse(before["strictPointInTime"])
                self.assertIsNone(before["observedAt"])
                after_weights, after = index.scoring_at(
                    "2026-12-08T12:00:00+00:00", league="league-1",
                    season="2026", roster="R1")
                self.assertEqual(after_weights, weights_b)
                self.assertEqual(after["snapshotIssuedAt"], t2)
                self.assertEqual(after["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(
                                     weights_b))
                self.assertNotEqual(
                    before["scoringWeightsSha256"],
                    after["scoringWeightsSha256"])
                self.assertFalse(after["strictPointInTime"])
                self.assertIsNone(after["observedAt"])
                other_weights, other = index.scoring_at(
                    "2026-12-08T12:00:00+00:00", league="league-2",
                    season="2027", roster="R2")
                self.assertEqual(other_weights, weights_c)
                self.assertEqual(other["leagueId"], "league-2")
                self.assertEqual(other["season"], "2027")
                self.assertEqual(other["rosterId"], "R2")
                self.assertEqual(other["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(other["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(
                                     weights_c))
                self.assertFalse(other["strictPointInTime"])
                fallback, fallback_meta = index.scoring_at(
                    "2026-12-08T12:00:00+00:00", league="league-1",
                    season="2027", roster="R1",
                    fallback_weights={"pts": 9.0})
                self.assertEqual(fallback, {"pts": 9.0})
                self.assertEqual(fallback_meta["scoringSourceClass"],
                                 "predeclared_fallback_weights")
                self.assertFalse(fallback_meta["strictPointInTime"])
                self.assertFalse(fallback_meta["scoringSourceVerified"])
                self.assertEqual(
                    fallback_meta["selectionReason"],
                    "NO_SNAPSHOT_FOR_REQUESTED_SEASON")
            finally:
                db.close()

    def test_fixed_alternate_scoring_and_untrusted_refresh_claim_rejected(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "alternate.db")
            try:
                index = replay_origin.EvidenceIndex(db)
                alternate = {"pts": 4.0, "ast": 2.0, "stl": 1.5}
                weights_hash = replay_origin.scoring_weights_sha256(alternate)
                evidence = index.evidence(
                    "2026-12-02T12:00:00+00:00",
                    target_date="2026-12-02",
                    scoring_weights=alternate,
                    scoring_provenance={
                        "source": "fixed_alternate_scoring",
                        "mode": "fixed_alternate_scoring",
                        "userAuthorized": True,
                        "authorizedBy": "user",
                        "authorization": "explicit_fixed_alternate",
                    },
                    league="L", season="2026", roster="7",
                    calibration_mode="none", include_team=False,
                    include_role_events=False, include_injuries=False,
                    include_schedule=False)
                self.assertEqual(evidence["scoring"], alternate)
                meta = evidence["scoringProvenance"]
                self.assertEqual(meta["sourceClass"],
                                 "fixed_alternate_scoring")
                self.assertEqual(meta["scoringSourceClass"],
                                 "fixed_alternate_scoring")
                self.assertEqual(meta["source"], "fixed_alternate_scoring")
                self.assertEqual(meta["configurationClass"],
                                 "explicit_alternate_scoring")
                self.assertEqual(meta["availability"],
                                 "fixed_alternate_scoring")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertFalse(meta["officialLeagueApiObserved"])
                self.assertFalse(meta["freshAtRefresh"])
                self.assertFalse(meta["verifiedAtObservation"])
                self.assertFalse(meta["verifiedAtRefresh"])
                self.assertIsNone(meta["observedAt"])
                self.assertIsNone(meta["availableAt"])
                self.assertFalse(meta["provenanceAvailable"])
                self.assertEqual(meta["requestedLeague"], "L")
                self.assertEqual(meta["requestedSeason"], "2026")
                self.assertEqual(meta["requestedRoster"], "7")
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertEqual(meta["scoringVersion"],
                                 scoring_version(alternate))
                self.assertTrue(
                    meta["scoringSourceIdentity"]["userAuthorized"])
                self.assertTrue(meta["scoringSourceIdentity"]["fixedAlternate"])
                self.assertEqual(
                    meta["suppliedProvenance"]["authorizedBy"], "user")
                self.assertEqual(meta["approximation"],
                                 "EXPLICIT_ALTERNATE_SCORING_CONFIGURATION")
                self.assertFalse(meta["strictClaimRejected"])
                # A caller-supplied record claiming fresh official observation
                # is not trusted outside the refresh builder.
                forged = _provenance_record(
                    "L", "7", "2026", alternate,
                    "2026-12-02T12:00:00+00:00",
                    source_class="fresh_official_league_api",
                    observed_at="2026-12-02T12:00:00+00:00",
                    observed_at_source="refresh_issue_timestamp",
                    fresh_at_refresh=True,
                    official_league_api_observed=True,
                    verified_at_observation=True,
                    verified_at_refresh=True,
                    strict_point_in_time=True)
                forged_evidence = index.evidence(
                    "2026-12-02T12:00:00+00:00",
                    target_date="2026-12-02",
                    scoring_weights=alternate,
                    scoring_provenance=forged,
                    league="L", season="2026", roster="7",
                    calibration_mode="none", include_team=False,
                    include_role_events=False, include_injuries=False,
                    include_schedule=False)
                forged_meta = forged_evidence["scoringProvenance"]
                self.assertEqual(forged_evidence["scoring"], alternate)
                self.assertEqual(forged_meta["sourceClass"],
                                 "fixed_alternate_scoring")
                self.assertFalse(forged_meta["strictPointInTime"])
                self.assertFalse(forged_meta["scoringSourceVerified"])
                self.assertFalse(forged_meta["provenanceAvailable"])
                self.assertFalse(forged_meta["officialLeagueApiObserved"])
                self.assertTrue(forged_meta["strictClaimRejected"])
                self.assertEqual(
                    forged_meta["approximation"],
                    "EXPLICIT_SCORING_STRICT_CLAIM_UNVERIFIED")
                self.assertFalse(forged_evidence["strictProspective"])
            finally:
                db.close()

    def test_legacy_snapshot_weights_reproducible_but_provenance_unverified(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy.db")
            try:
                weights = {"pts": 1.0, "reb": 1.2}
                issued = "2026-12-02T12:00:00+00:00"
                _insert_scoring_snapshot(
                    db, "L", "7", issued, weights, "2026",
                    include_provenance=False)
                index = replay_origin.EvidenceIndex(db)
                resolved, meta = index.scoring_at(
                    "2026-12-04T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(weights))
                self.assertEqual(meta["scoringVersion"],
                                 scoring_version(weights))
                self.assertEqual(meta["source"], "origin_snapshot")
                self.assertEqual(meta["scoringMode"], "origin_snapshot")
                self.assertEqual(meta["configurationClass"],
                                 "historical_origin_snapshot")
                # Legacy C24 compatibility: snapshot selection strictness is
                # unchanged, while D26 verification metadata makes clear that
                # the scoring source itself was not preserved/verified.
                self.assertTrue(meta["strictPointInTime"])
                self.assertFalse(meta["provenanceAvailable"])
                self.assertIsNone(meta["scoringSource"])
                self.assertEqual(meta["scoringSourceClass"],
                                 "legacy_snapshot_unverified")
                self.assertEqual(meta["availability"],
                                 "legacy_snapshot_unverified")
                self.assertEqual(meta["scoringProvenanceStatus"],
                                 "legacy_snapshot_missing_scoring_provenance")
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIsNone(meta["observedAt"])
                self.assertEqual(meta["provenanceConflicts"], [])
                evidence = index.evidence(
                    "2026-12-04T12:00:00+00:00",
                    target_date="2026-12-04", league="L",
                    season="2026", roster="7", calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                self.assertEqual(evidence["scoring"], weights)
                self.assertEqual(
                    evidence["scoringProvenance"]["scoringSourceClass"],
                    "legacy_snapshot_unverified")
                self.assertFalse(
                    evidence["scoringProvenance"]["scoringSourceVerified"])
                # Weights remain usable for threshold/grade replay regardless
                # of the missing source verification.
                result = thresholds.forecast_statistics(
                    [10.0, 12.0, 14.0], [20.0, 25.0, 30.0],
                    scoring_version=scoring_version(weights),
                    model_version="m1", issued_at=issued)
                self.assertEqual(result["coverage"], "available")
                self.assertEqual(result["scoringVersion"],
                                 scoring_version(weights))
            finally:
                db.close()

    def test_legacy_snapshot_sleeper_status_inferred_conservatively(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy-inferred.db")
            try:
                issued = "2026-12-02T12:00:00+00:00"
                earlier = "2026-12-01T12:00:00+00:00"
                weights = {"pts": 1.0}
                _insert_scoring_snapshot(
                    db, "L-saved", "R", issued, weights, "2026",
                    include_provenance=False,
                    body_overrides={"sources": {
                        "sleeper": {"status": "saved", "fetchedAt": None}},
                        "issuedAt": issued})
                _insert_scoring_snapshot(
                    db, "L-online", "R", issued, weights, "2026",
                    include_provenance=False,
                    body_overrides={"sources": {
                        "sleeper": {"status": "ok",
                                    "fetchedAt": issued}},
                        "issuedAt": issued})
                _insert_scoring_snapshot(
                    db, "L-stale", "R", issued, weights, "2026",
                    include_provenance=False,
                    body_overrides={"sources": {
                        "sleeper": {"status": "stale",
                                    "fetchedAt": earlier}},
                        "issuedAt": issued})
                _insert_scoring_snapshot(
                    db, "L-ok-no-time", "R", issued, weights, "2026",
                    include_provenance=False,
                    body_overrides={"sources": {
                        "sleeper": {"status": "ok", "fetchedAt": None}},
                        "issuedAt": issued})
                index = replay_origin.EvidenceIndex(db)
                origin = "2026-12-03T12:00:00+00:00"
                resolved, meta = index.scoring_at(
                    origin, league="L-saved", season="2026", roster="R")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["provenanceAvailable"])
                self.assertTrue(meta["provenanceInferred"])
                self.assertEqual(meta["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(meta["availability"], "saved_offline")
                self.assertIsNone(meta["observedAt"])
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn(SAVED_LABEL, meta["approximationLabels"])
                resolved, meta = index.scoring_at(
                    origin, league="L-online", season="2026", roster="R")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["provenanceAvailable"])
                self.assertTrue(meta["provenanceInferred"])
                self.assertEqual(meta["scoringSourceClass"],
                                 "fresh_official_league_api")
                self.assertEqual(meta["observedAt"], issued)
                self.assertEqual(meta["availability"],
                                 "fresh_official_observation")
                self.assertTrue(meta["strictPointInTime"])
                self.assertTrue(meta["scoringSourceVerified"])
                self.assertEqual(meta["provenanceConflicts"], [])
                resolved, meta = index.scoring_at(
                    origin, league="L-stale", season="2026", roster="R")
                self.assertEqual(resolved, weights)
                self.assertTrue(meta["provenanceInferred"])
                self.assertEqual(meta["scoringSourceClass"],
                                 "dated_cached_fallback_settings")
                self.assertEqual(meta["observedAt"], earlier)
                self.assertEqual(meta["availability"],
                                 "stale_cached_fallback")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertTrue(meta["officialLeagueApiObserved"])
                self.assertTrue(meta["verifiedAtObservation"])
                self.assertIn(CACHED_LABEL, meta["approximationLabels"])
                resolved, meta = index.scoring_at(
                    origin, league="L-ok-no-time", season="2026",
                    roster="R")
                self.assertEqual(resolved, weights)
                self.assertTrue(meta["provenanceInferred"])
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn("LEGACY_SLEEPER_STATUS_OK_WITHOUT_FETCHED_AT",
                              meta["provenanceConflicts"])
            finally:
                db.close()

    def test_conflicting_or_tampered_snapshot_scoring_provenance_stays_reproducible(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "conflicts.db")
            try:
                issued = "2026-12-02T12:00:00+00:00"
                weights = {"pts": 1.0}
                weights_hash = replay_origin.scoring_weights_sha256(weights)
                record = _provenance_record(
                    "L-hash", "R-hash", "2026", weights, issued)
                record["scoringWeightsSha256"] = "0" * 64
                _insert_scoring_snapshot(
                    db, "L-hash", "R-hash", issued, weights, "2026",
                    record=record)
                index = replay_origin.EvidenceIndex(db)
                resolved, meta = index.scoring_at(
                    "2026-12-03T12:00:00+00:00", league="L-hash",
                    season="2026", roster="R-hash")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn("SCORING_WEIGHTS_SHA256_MISMATCH",
                              meta["provenanceConflicts"])
                self.assertEqual(meta["scoringProvenanceStatus"],
                                 "provenance_conflict_unverified")
                self.assertIn("SNAPSHOT_SCORING_PROVENANCE_CONFLICT",
                              meta["approximationLabels"])

                strict_claim = _provenance_record(
                    "L-strict", "R-strict", "2026", weights, issued)
                strict_claim["strictPointInTime"] = True
                _insert_scoring_snapshot(
                    db, "L-strict", "R-strict", issued, weights, "2026",
                    record=strict_claim)
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-03T12:00:00+00:00", league="L-strict",
                    season="2026", roster="R-strict")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn("SCORING_PROVENANCE_STRICT_CLAIM_UNVERIFIED",
                              meta["provenanceConflicts"])
                self.assertIn("SCORING_PROVENANCE_STRICT_CLAIM_UNVERIFIED",
                              meta["approximationLabels"])

                incomplete = _provenance_record(
                    "L-fresh", "R-fresh", "2026", weights, issued,
                    source_class="fresh_official_league_api",
                    observed_at=issued,
                    observed_at_source="refresh_issue_timestamp",
                    fresh_at_refresh=True,
                    official_league_api_observed=True,
                    verified_at_observation=True,
                    verified_at_refresh=True,
                    strict_point_in_time=True)
                incomplete["observedAt"] = None
                _insert_scoring_snapshot(
                    db, "L-fresh", "R-fresh", issued, weights, "2026",
                    record=incomplete)
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-03T12:00:00+00:00", league="L-fresh",
                    season="2026", roster="R-fresh")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn("FRESH_SCORING_PROVENANCE_INCOMPLETE",
                              meta["provenanceConflicts"])

                scope_conflict = _provenance_record(
                    "L-scope", "R-scope", "2026", weights, issued)
                scope_conflict["leagueId"] = "OTHER"
                scope_conflict["season"] = "2025"
                scope_conflict["rosterId"] = "OTHER-ROSTER"
                _insert_scoring_snapshot(
                    db, "L-scope", "R-scope", issued, weights, "2026",
                    record=scope_conflict)
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-03T12:00:00+00:00", league="L-scope",
                    season="2026", roster="R-scope")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                for code in ("SCORING_LEAGUE_SCOPE_MISMATCH",
                             "SCORING_SEASON_SCOPE_MISMATCH",
                             "SCORING_ROSTER_SCOPE_MISMATCH"):
                    self.assertIn(code, meta["provenanceConflicts"])
            finally:
                db.close()

    def test_saved_snapshots_are_scorable_with_stable_scorecard_grouping(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "scorecard.db")
            try:
                issued = "2026-12-02T12:00:00+00:00"
                game_a, player_a, version_a = _scorecard_snapshot(
                    db, "score-a", "2026", {"pts": 1.0}, issued)
                game_b, player_b, version_b = _scorecard_snapshot(
                    db, "score-b", "2027", {"pts": 2.0}, issued)
                game_c, player_c, version_c = _scorecard_snapshot(
                    db, "score-legacy", "2026", {"pts": 3.0}, issued,
                    legacy=True)
                self.assertNotEqual(version_a, version_b)
                self.assertNotEqual(version_a, version_c)
                self.assertNotEqual(version_b, version_c)
                _save_appearances(
                    db, [
                        appearance_row(game_a, "2026-12-03",
                                       player=player_a, pts=22),
                        appearance_row(game_b, "2026-12-03",
                                       player=player_b, pts=22),
                        appearance_row(game_c, "2026-12-03",
                                       player=player_c, pts=22),
                    ],
                    "2026-12-04T12:00:00+00:00")
                db.commit()
                stamp = "2026-12-06T00:00:00+00:00"
                for league in ("score-a", "score-b", "score-legacy"):
                    written = update_scorecard(db, league, now=stamp)
                    self.assertEqual(written["written"], 1)
                card_a = scorecard(db, "score-a", as_of=stamp)
                card_b = scorecard(db, "score-b", as_of=stamp)
                card_c = scorecard(db, "score-legacy", as_of=stamp)
                for card, version, league in (
                        (card_a, version_a, "score-a"),
                        (card_b, version_b, "score-b"),
                        (card_c, version_c, "score-legacy")):
                    self.assertEqual(card["recordCount"], 1)
                    self.assertEqual(len(card["models"]), 1)
                    model = card["models"][0]
                    self.assertEqual(model["scoringVersion"], version)
                    self.assertEqual(model["modelVersion"], "m1")
                # Repeated reads are stable and group by the distinct scoring
                # configuration identity of each saved snapshot.
                self.assertEqual(
                    scorecard(db, "score-a", as_of=stamp)["models"],
                    card_a["models"])
                self.assertEqual(
                    scorecard(db, "score-b", as_of=stamp)["models"],
                    card_b["models"])
                self.assertNotEqual(
                    card_a["models"][0]["scoringVersion"],
                    card_b["models"][0]["scoringVersion"])
                # The saved offline snapshot still resolves its exact weights
                # for later threshold replay, labelled saved and unverified.
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-06T00:00:00+00:00", league="score-a",
                    season="2026", roster="7")
                self.assertEqual(resolved, {"pts": 1.0})
                self.assertEqual(meta["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertEqual(meta["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(
                                     {"pts": 1.0}))
                # Legacy snapshot weights remain scorable as well.
                legacy_weights, legacy_meta = (
                    replay_origin.EvidenceIndex(db).scoring_at(
                        "2026-12-06T00:00:00+00:00", league="score-legacy",
                        season="2026", roster="7"))
                self.assertEqual(legacy_weights, {"pts": 3.0})
                self.assertEqual(legacy_meta["scoringSourceClass"],
                                 "legacy_snapshot_unverified")
                self.assertFalse(legacy_meta["scoringSourceVerified"])
            finally:
                db.close()


# Rebound alias

# Synthetic compact canonical box line: 20 points, 2 OREB + 8 DREB = 10 REB,
# 2 3PM on 5 3PA, 1 turnover, one double-double.
CANONICAL_LINE = {
    "pts": 20, "fgm": 8, "fga": 16, "fg3m": 2, "fg3a": 5,
    "ftm": 2, "fta": 2, "oreb": 2, "dreb": 8, "ast": 3,
    "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
}

# Synthetic milestone/bonus line: 52 points, 21 rebounds, 16 assists.
BONUS_LINE = {
    "pts": 52, "fgm": 17, "fga": 30, "fg3m": 6, "fg3a": 14,
    "ftm": 12, "fta": 14, "oreb": 5, "dreb": 16, "ast": 16,
    "stl": 3, "blk": 2, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
}

# Synthetic posterior parameters for ``form._simulate_box_scores``.
SIM_ROLE_PROBS = np.asarray([0.2, 0.6, 0.2], dtype=float)
SIM_RATE_POST = {stat: (4.0, 100.0) for stat in form.RATE_STATS}
SIM_SHOT_POST = {"fg2": (20.0, 20.0), "fg3": (10.0, 30.0), "ft": (15.0, 5.0)}
SIM_HMM = {
    "mu": [0.0, 0.0, 0.0],
    "sigma": [0.2, 0.2, 0.2],
    "defaultCenter": math.log(28.0),
    "overtimeRate": 0.07,
}


def _box_fields(line):
    return {field: [int(line[field])] for field in model.COUNTS}


def _simulate(weights, *, n=64, seed=20261225):
    return form._simulate_box_scores(
        SIM_ROLE_PROBS, SIM_RATE_POST, SIM_SHOT_POST, 1.0, n, seed,
        weights, SIM_HMM)


class D39ReboundAliasTests(unittest.TestCase):
    def test_events_populates_supported_values_and_is_idempotent(self):
        line = dict(CANONICAL_LINE, min=34.5)
        original = copy.deepcopy(line)
        events = model.events(line)
        self.assertEqual(set(model.SUPPORTED) - set(events), set())
        self.assertEqual(events["reb"], 10)
        self.assertEqual(events["trb"], 10)
        self.assertEqual(events["fgmi"], 8)
        self.assertEqual(events["ftmi"], 0)
        self.assertEqual(events["dd"], 1)
        self.assertEqual(events["td"], 0)
        self.assertEqual(events["tpm"], 2)
        self.assertEqual(events["tpa"], 5)
        self.assertEqual(events["to"], 1)
        for bonus in model.BONUSES:
            self.assertEqual(events[bonus], 0, bonus)
        # Input mapping is not mutated and re-scoring is idempotent.
        self.assertEqual(line, original)
        self.assertNotIn("trb", line)
        self.assertEqual(model.events(events), events)

        # Stale derived/alias fields supplied by a caller are recomputed from
        # canonical counts instead of leaking through.
        stale = dict(
            line, reb=999, trb=999, fgmi=999, ftmi=999, dd=0, td=1,
            tpm=9, tpa=9, to=9, bonus_pt_40p=1, bonus_reb_20p=1)
        recomputed = model.events(stale)
        for field in ("reb", "trb", "fgmi", "ftmi", "dd", "td", "tpm",
                      "tpa", "to", "bonus_pt_40p", "bonus_reb_20p"):
            self.assertEqual(recomputed[field], events[field], field)
        self.assertEqual(model.events(recomputed), recomputed)

    def test_all_aliases_individually_and_mixed_with_canonical_weights(self):
        line = CANONICAL_LINE
        expected = (
            ("trb", "reb", 10.0),
            ("tpm", "fg3m", 2.0),
            ("tpa", "fg3a", 5.0),
            ("to", "tov", 1.0),
        )
        for alias, canonical, value in expected:
            with self.subTest(alias=alias):
                self.assertEqual(model.score(line, {alias: 1.0}), value)
                self.assertEqual(model.score(line, {alias: 1.0}),
                                 model.score(line, {canonical: 1.0}))

        mixed = {
            "pts": 0.5, "trb": 1.2, "tpm": 0.5, "tpa": -0.2,
            "to": -1.0, "ast": 1.5, "reb": 0.25,
        }
        canonical_mixed = {
            "pts": 0.5, "reb": 1.45, "fg3m": 0.5, "fg3a": -0.2,
            "tov": -1.0, "ast": 1.5,
        }
        mixed_before = copy.deepcopy(mixed)
        self.assertEqual(model.score(line, mixed), 28.0)
        self.assertEqual(model.score(line, mixed),
                         model.score(line, canonical_mixed))
        self.assertEqual(mixed, mixed_before)

    def test_trb_zero_rebounds_and_zero_weights(self):
        zero = dict(CANONICAL_LINE, oreb=0, dreb=0)
        events = model.events(zero)
        self.assertEqual(events["reb"], 0)
        self.assertEqual(events["trb"], 0)
        self.assertTrue(events["trb"] == events["reb"] == 0)
        self.assertEqual(model.score(zero, {"trb": 2.0}), 0.0)
        self.assertEqual(model.score(zero, {"reb": 2.0}), 0.0)
        self.assertEqual(model.score(zero, {"trb": 2.0, "reb": 3.0}), 0.0)
        self.assertEqual(model.score(CANONICAL_LINE, {}), 0.0)
        self.assertEqual(model.score(CANONICAL_LINE, {"trb": 0.0}), 0.0)

    def test_trb_with_bonuses_and_milestones(self):
        line = BONUS_LINE
        weights_trb = {
            "trb": 1.0, "bonus_reb_20p": 2.0, "bonus_pt_40p": 1.5,
            "bonus_pt_50p": 2.5, "bonus_ast_15p": 1.0, "dd": 1.25,
            "td": 2.5,
        }
        weights_reb = dict(weights_trb)
        weights_reb["reb"] = weights_reb.pop("trb")
        before = copy.deepcopy(weights_trb)
        self.assertEqual(model.score(line, weights_trb), 31.75)
        self.assertEqual(model.score(line, weights_reb), 31.75)
        self.assertEqual(weights_trb, before)
        additive = {**weights_trb, "reb": 1.0}
        self.assertEqual(model.score(line, additive), 52.75)

        # Exact 20-rebound threshold and one below it.
        at_threshold = dict(BONUS_LINE, oreb=5, dreb=15)
        below_threshold = dict(BONUS_LINE, oreb=4, dreb=15)
        self.assertEqual(model.events(at_threshold)["trb"], 20)
        self.assertEqual(model.events(at_threshold)["bonus_reb_20p"], 1)
        self.assertEqual(model.events(below_threshold)["trb"], 19)
        self.assertEqual(model.events(below_threshold)["bonus_reb_20p"], 0)
        self.assertEqual(model.score(
            at_threshold, {"trb": 1.0, "bonus_reb_20p": 10.0}), 30.0)
        self.assertEqual(model.score(
            below_threshold, {"trb": 1.0, "bonus_reb_20p": 10.0}), 19.0)

    def test_reb_and_trb_weights_are_additive_without_mutation(self):
        line = CANONICAL_LINE
        weights = {"reb": 1.25, "trb": 0.75}
        before = copy.deepcopy(weights)
        self.assertEqual(model.score(line, weights), 20.0)
        self.assertEqual(model.score(line, {"reb": 2.0}), 20.0)
        self.assertEqual(weights, before)

        fractional = {"reb": 0.505, "trb": 0.5}
        fractional_before = copy.deepcopy(fractional)
        self.assertEqual(model.score(line, fractional), 10.05)
        self.assertEqual(scoring_line.score_scoring_line(line, fractional), 10.05)
        self.assertEqual(fractional, fractional_before)

    def test_form_simulate_box_scores_alias_and_fast_path_parity(self):
        weights_reb = {"reb": 1.0}
        weights_trb = {"trb": 1.0}
        weights_both = {"reb": 1.0, "trb": 1.0}
        before = (copy.deepcopy(weights_trb), copy.deepcopy(weights_both))
        minutes_reb, fpts_reb = _simulate(weights_reb)
        minutes_trb, fpts_trb = _simulate(weights_trb)
        minutes_both, fpts_both = _simulate(weights_both)
        self.assertEqual(len(minutes_reb), 64)
        self.assertTrue(np.any(fpts_reb > 0))
        np.testing.assert_array_equal(minutes_reb, minutes_trb)
        np.testing.assert_array_equal(minutes_reb, minutes_both)
        np.testing.assert_array_equal(fpts_reb, fpts_trb)
        np.testing.assert_array_equal(fpts_both, fpts_reb * 2.0)
        self.assertEqual(weights_trb, before[0])
        self.assertEqual(weights_both, before[1])

        # All aliases in the simulated fast-path dictionary match canonical
        # names, in a cent-valued rule set.
        mixed_alias = {
            "pts": 0.5, "trb": 1.2, "tpm": 0.5, "tpa": 0.1,
            "to": -1.0, "ast": 1.5,
        }
        mixed_canonical = {
            "pts": 0.5, "reb": 1.2, "fg3m": 0.5, "fg3a": 0.1,
            "tov": -1.0, "ast": 1.5,
        }
        _, fpts_alias = _simulate(mixed_alias)
        _, fpts_canonical = _simulate(mixed_canonical)
        np.testing.assert_array_equal(fpts_alias, fpts_canonical)

        # Non-cent weights take the per-line fallback and must still agree
        # exactly between reb and trb.
        _, fpts_nc_reb = _simulate({"reb": 1.005})
        _, fpts_nc_trb = _simulate({"trb": 1.005})
        np.testing.assert_array_equal(fpts_nc_reb, fpts_nc_trb)
        self.assertGreater(float(fpts_nc_trb.max()), 0.0)

    def test_form_score_box_arrays_fast_path_preserves_alias_semantics(self):
        values = {field: np.asarray([CANONICAL_LINE[field]], dtype=np.int64)
                  for field in model.COUNTS}
        values["reb"] = values["oreb"] + values["dreb"]
        for alias, target in model.ALIASES.items():
            values[alias] = values[target]
        minutes = np.asarray([34.5], dtype=float)
        self.assertEqual(float(form._score_box_arrays(
            values, minutes, {"trb": 1.0})[0]), 10.0)
        self.assertEqual(float(form._score_box_arrays(
            values, minutes, {"reb": 1.0, "trb": 1.0})[0]), 20.0)
        self.assertEqual(float(form._score_box_arrays(
            values, minutes, {"trb": 1.005})[0]), 10.05)

    def test_reb_only_compact_input_rejected_and_validation_unchanged(self):
        base = CANONICAL_LINE
        for field in ("reb", "trb"):
            only = {key: value for key, value in base.items()
                    if key not in ("oreb", "dreb")}
            only[field] = 10
            with self.assertRaises(ValueError) as context:
                model.events(only)
            self.assertIn("oreb", str(context.exception))
            self.assertIn("dreb", str(context.exception))
            with self.assertRaises(ValueError):
                model.score(only, {field: 1.0})
            with self.assertRaises(scoring_line.ScoringLineError) as error:
                scoring_line.validate_scoring_line(only)
            self.assertEqual(error.exception.code,
                             "missing_required_scoring_fields")
            with self.assertRaises(scoring_line.ScoringLineError) as error:
                scoring_line.validate_scoring_line(
                    only, require_complete=False)
            self.assertEqual(error.exception.code,
                             "derived_field_dependency_missing")

        partial = {key: value for key, value in base.items() if key != "dreb"}
        with self.assertRaises(ValueError):
            model.events(partial)

        # Existing canonical/derived/alias validation and conflicts unchanged.
        self.assertEqual(scoring_line.validate_scoring_line(base), base)
        derived = dict(base, reb=10, trb=10, fgmi=8, ftmi=0, dd=1, td=0,
                       tpm=2, tpa=5, to=1, bonus_pt_40p=0, bonus_pt_50p=0,
                       bonus_ast_15p=0, bonus_reb_20p=0)
        self.assertEqual(scoring_line.validate_scoring_line(derived), base)
        for field in ("reb", "trb"):
            with self.assertRaises(scoring_line.ScoringLineError) as error:
                scoring_line.validate_scoring_line(dict(base, **{field: 9}))
            self.assertEqual(error.exception.code, "rebound_identity_failed")
        with self.assertRaises(scoring_line.ScoringLineError) as error:
            scoring_line.validate_scoring_line(dict(base, reb=10, trb=9))
        self.assertEqual(error.exception.code, "conflicting_alias_values")

    def test_scoring_line_scoring_rounding_and_version_digests_unchanged(self):
        base = CANONICAL_LINE
        self.assertEqual(scoring_line.score_scoring_line(base, {"trb": 1.0}),
                         10.0)
        self.assertEqual(scoring_line.score_scoring_line(base, {"reb": 1.0}),
                         10.0)
        self.assertEqual(scoring_line.score_scoring_line(
            base, {"reb": 1.0, "trb": 1.0}), 20.0)
        # Existing non-cent half-up rounding is unchanged.
        self.assertEqual(model.score(base, {"pts": 0.3333}), 6.67)
        self.assertEqual(model.score(base, {"tov": -0.335}), -0.34)
        self.assertEqual(model.score(base, {"reb": 1.005}), 10.05)
        self.assertEqual(scoring_line.score_scoring_line(
            base, {"trb": 1.005}), 10.05)

        draws = _box_fields(base)
        self.assertEqual(
            scoring_line.score_box_arrays(draws, {"trb": 1.0}).tolist(),
            [10.0])
        self.assertEqual(
            scoring_line.score_box_arrays(draws, {"reb": 1.0}).tolist(),
            [10.0])
        self.assertEqual(
            scoring_line.score_box_arrays(draws, {"trb": 1.005}).tolist(),
            [10.05])
        self.assertEqual(
            scoring_line.score_box_arrays(
                draws, {"reb": 1.0, "trb": 1.0}).tolist(),
            [20.0])

        # scoring_version hashes remain pure weight digests from the baseline.
        self.assertEqual(model.scoring_version({"reb": 1.0}),
                         "dd54ee65f03359a3")
        self.assertEqual(model.scoring_version({"trb": 1.0}),
                         "02f4084c45ce70cc")
        self.assertEqual(
            model.scoring_version({"pts": 0.5, "reb": 1.2, "ast": 1.0}),
            "8722bcc85f2c23a7")
        self.assertEqual(
            model.scoring_version({"pts": 0.5, "trb": 1.2, "ast": 1.0}),
            "97bcdf81b4230280")
        self.assertEqual(model.scoring_version({"reb": 1.0, "trb": 1.0}),
                         "5cf55ce720b6f4cc")

    def test_saved_line_scored_under_reb_and_trb_versions_and_consumers(self):
        record = {
            "date": "2026-12-01", "game": "g1", "player": "p1",
            "team": "DEN", "opponent": "LAL", "min": 34.5,
            "status": "played", "disciplineVerified": True,
            **CANONICAL_LINE,
        }
        reb_weights = {"reb": 1.0}
        trb_weights = {"trb": 1.0}

        # Scorecard/grading evidence consumer.
        reb_result = grading_evidence.classify(
            record, scoring_weights=reb_weights, source="appearance")
        trb_result = grading_evidence.classify(
            record, scoring_weights=trb_weights, source="appearance")
        for result in (reb_result, trb_result):
            self.assertEqual(result["resultState"], "verified_played")
            self.assertEqual(result["scoring"]["status"], "verified_complete")
            self.assertEqual(result["scoring"]["authoritativeFpts"], 10.0)
            self.assertEqual(result["scoring"]["computedFpts"], 10.0)
        self.assertEqual(
            reb_result["scoring"]["config"]["scoringVersion"],
            model.scoring_version(reb_weights))
        self.assertEqual(
            trb_result["scoring"]["config"]["scoringVersion"],
            model.scoring_version(trb_weights))

        # Saved ML outcome record round-tripped through JSON (replay/ML consumer).
        outcome = ml_features.build_outcome_record(record, season="2026")
        saved = json.loads(json.dumps(outcome))
        self.assertEqual(ml_features.score_outcome(saved, reb_weights), 10.0)
        self.assertEqual(ml_features.score_outcome(saved, trb_weights), 10.0)
        self.assertEqual(
            ml_features.score_outcome(saved, {"reb": 1.005}),
            ml_features.score_outcome(saved, {"trb": 1.005}))

        # Replay complete-line rescoring consumer.
        draws = _box_fields(CANONICAL_LINE)
        for left, right, expected in (
                ({"reb": 1.0}, {"trb": 1.0}, 10.0),
                ({"reb": 1.005}, {"trb": 1.005}, 10.05)):
            left_scores = replay_origin.rescore_complete_lines(
                draws, [34.5], left)
            right_scores = replay_origin.rescore_complete_lines(
                draws, [34.5], right)
            self.assertEqual(left_scores, [expected])
            self.assertEqual(right_scores, [expected])

        # Replay component-alias canonicalization remains intact.
        components = ml_replay.component_probability_metrics(
            {"fg3m": [0, 1, 2], "reb": [5, 10, 15]},
            {"tpm": 2, "trb": 15})
        self.assertAlmostEqual(components["fg3m"]["p1Plus"], 2.0 / 3.0)
        self.assertAlmostEqual(components["fg3m"]["p2Plus"], 1.0 / 3.0)
        self.assertNotIn("reb", components)

    def test_public_model_forecast_matches_reb_and_trb_versions(self):
        rows = []
        for index in range(12):
            rows.append({
                "game": f"g{index}",
                "date": (date(2026, 1, 1) + timedelta(days=index * 2)).isoformat(),
                "player": "p1", "team": "DEN", "opponent": "LAL",
                "min": 30.0, "status": "played", "starter": True,
                **CANONICAL_LINE,
            })
        profile = model.make_profile(rows, "DEN", date(2026, 2, 3))
        self.assertIsNotNone(profile)
        player = {"id": "p1", "team": "DEN"}
        game = {
            "id": "g90", "week": 10, "date": "2026-02-03", "home": "DEN",
            "away": "LAL", "tipoff": "2026-02-04T02:00:00Z",
        }

        def run(weights):
            return model.forecast(
                player, game, rows, weights, None, n=40, profile=profile)

        reb_result = run({"reb": 1.0})
        trb_result = run({"trb": 1.0})
        both_result = run({"reb": 1.0, "trb": 1.0})
        self.assertEqual(reb_result["projectedFpts"],
                         trb_result["projectedFpts"])
        self.assertEqual(
            both_result["projectedFpts"],
            {key: value * 2.0
             for key, value in trb_result["projectedFpts"].items()})
        self.assertEqual(
            run({"pts": 0.5, "trb": 1.2})["projectedFpts"],
            run({"pts": 0.5, "reb": 1.2})["projectedFpts"])


if __name__ == "__main__":
    unittest.main()
