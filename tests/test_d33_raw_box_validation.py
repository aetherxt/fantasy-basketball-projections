"""D33 focused regression tests: raw box counts and participation validation.

Synthetic/contract-only fixtures (temporary in-memory or system temporary files);
no network access, main source tree DB or production artifacts are touched.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import final_coverage as fc
from . import import_integrity, result_evidence as re, service, sources

CUTOFF = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
SCHEDULE = {"id": "0022600001", "date": "2026-12-01"}
MATCH_SCHEDULE = {
    "gameId": "g1", "date": "2026-12-01", "tipoff": "2026-12-01T23:00:00Z",
    "status": 3, "homeTeamId": "teamA", "awayTeamId": "teamB",
    "home": "H", "away": "A", "postponed": False, "cancelled": False,
    "source": "nba_official_schedule",
}


def _tempdir():
    return tempfile.TemporaryDirectory(prefix="d33-")


def _stats(**overrides):
    base = {
        "minutes": "PT30M", "points": 10, "fieldGoalsMade": 4,
        "fieldGoalsAttempted": 8, "threePointersMade": 1,
        "threePointersAttempted": 3, "freeThrowsMade": 1,
        "freeThrowsAttempted": 2, "reboundsOffensive": 1,
        "reboundsDefensive": 2, "assists": 2, "steals": 1, "blocks": 0,
        "turnovers": 1, "foulsPersonal": 2,
    }
    base.update(overrides)
    return base


def _zero_stats(minutes="PT0M"):
    base = {"minutes": minutes, "points": 0, "fieldGoalsMade": 0,
            "fieldGoalsAttempted": 0, "threePointersMade": 0,
            "threePointersAttempted": 0, "freeThrowsMade": 0,
            "freeThrowsAttempted": 0, "reboundsOffensive": 0,
            "reboundsDefensive": 0, "assists": 0, "steals": 0, "blocks": 0,
            "turnovers": 0, "foulsPersonal": 0}
    return base


def _played(pid="p1", *, starter="1", **overrides):
    return {"personId": pid, "played": "1", "starter": starter,
            "statistics": _stats(**overrides)}


def _dnp(pid="p2", reason="Coach's Decision", **extra):
    value = {"personId": pid, "played": "0",
             "notPlayingDescription": reason}
    value.update(extra)
    return value


def _payload(home_players=None, away_players=None, game_status=3,
             game_id="0022600001", home_team="teamA", away_team="teamB"):
    if home_players is None:
        home_players = [_played("p1")]
    if away_players is None:
        away_players = [_dnp("p2")]
    return {"game": {
        "gameId": game_id, "gameStatus": game_status,
        "homeTeam": {"teamId": home_team, "players": home_players},
        "awayTeam": {"teamId": away_team, "players": away_players},
    }}


def _archive_box(**overrides):
    base = {"tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
            "ftm": 0, "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0,
            "blk": 0, "pf": 0}
    base.update(overrides)
    return base


def _player_row(player="p1", team="1", opp="2", day=date(2026, 12, 1),
                game="0022600001", minutes=48.0, **box_overrides):
    return {"game_id": game, "player_id": player, "team_id": team,
            "game_date": day, "opp_team_id": opp, "min": minutes,
            **_archive_box(**box_overrides)}


def _two_player_rows(**first_overrides):
    return [_player_row("p1", "1", "2", **first_overrides),
            _player_row("p2", "2", "1", minutes=43.0,
                        **{key: 0 for key in _archive_box()})]


def _complete_player_rows(**first_overrides):
    """A coordinated five-per-team regulation archive box (240 minutes each)."""
    zeros = {key: 0 for key in _archive_box()}
    rows = [_player_row("p1", "1", "2", minutes=48.0, **first_overrides)]
    rows.extend(_player_row(player, "1", "2", minutes=48.0, **zeros)
                for player in ("p3", "p4", "p5", "p6"))
    rows.extend(_player_row(player, "2", "1", minutes=48.0, **zeros)
                for player in ("p2", "p7", "p8", "p9", "p10"))
    return rows


def _official_players(first, *, first_minutes="PT30M", first_overrides=None,
                      others=()):
    """A coherent six-player official roster (30 + 5*42 = 240 minutes)."""
    players = [_played(first, minutes=first_minutes,
                       **(first_overrides or {}))]
    zero_counts = {
        "points": 0, "fieldGoalsMade": 0, "fieldGoalsAttempted": 0,
        "threePointersMade": 0, "threePointersAttempted": 0,
        "freeThrowsMade": 0, "freeThrowsAttempted": 0,
        "reboundsOffensive": 0, "reboundsDefensive": 0, "assists": 0,
        "steals": 0, "blocks": 0, "turnovers": 0, "foulsPersonal": 0,
    }
    players.extend(_played(player, starter="0", minutes="PT42M",
                           **zero_counts) for player in others)
    return players


def _team_row(team="1", opp="2", day=date(2026, 12, 1),
              game="0022600001", **overrides):
    value = {"game_id": game, "team_id": team, "opp_team_id": opp,
             "game_date": day, "pace": 100.0, "off_rating": 110.0,
             "def_rating": 108.0, "poss": 100.0, "fga": 45.0, "fgm": 20.0,
             "fta": 10.0, "tov": 12.0}
    value.update(overrides)
    return value


def _two_team_rows(**first_overrides):
    return [_team_row("1", "2", **first_overrides),
            _team_row("2", "1", off_rating=108.0, def_rating=110.0)]


def _status_row(player="p1", team="1", game="0022600001", played=True,
                in_box_score=True, starter=True, status="played", reason=None):
    return {"game_id": game, "player_id": player, "team_id": team,
            "played": played, "in_box_score": in_box_score,
            "starter": starter, "status": status, "reason": reason}


def _write_table(directory, table, rows, season=2027):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows),
                   directory / f"fantasy-{table}-{season}.parquet")
    return directory


def _archive_paths(directory, season=2027):
    directory = Path(directory)
    return {table: directory / f"fantasy-{table}-{season}.parquet"
            for table in sources.TABLES
            if (directory / f"fantasy-{table}-{season}.parquet").is_file()}


def _load(directory, cutoff=CUTOFF, same_day_finals=()):
    return sources.load_archive(_archive_paths(directory), cutoff,
                                set(same_day_finals))


def _write_archive(directory, season=2027, *, player_rows=None,
                   team_rows=None, status_rows=None,
                   omit_player_column=None):
    rows = list(player_rows if player_rows is not None
                else _two_player_rows())
    if omit_player_column:
        rows = [{key: value for key, value in row.items()
                 if key != omit_player_column} for row in rows]
    _write_table(directory, "player_game_logs", rows, season)
    if team_rows is not None:
        _write_table(directory, "team_game_logs", list(team_rows), season)
    if status_rows is not None:
        _write_table(directory, "player_game_status", list(status_rows), season)
    return directory


class OfficialBoxValidationTests(unittest.TestCase):
    def test_valid_official_final_control_and_fractional_minutes(self):
        rows = sources.final_box_records(
            _payload(home_players=[_played("p1", minutes="PT30M12.5S")]),
            dict(SCHEDULE))
        self.assertEqual([row["player"] for row in rows], ["p1", "p2"])
        played = rows[0]
        self.assertEqual(played["status"], "played")
        self.assertEqual(played["pts"], 10)
        self.assertEqual(played["fgm"], 4)
        self.assertEqual(played["ast"], 2)
        self.assertAlmostEqual(played["min"], 30 + 12.5 / 60.0, places=6)
        self.assertEqual(played["starter"], True)
        dnp = rows[1]
        self.assertEqual(dnp["status"], "dnp")
        self.assertEqual(dnp["min"], 0)
        self.assertNotIn("pts", dnp)
        # Fractional minutes and permitted numeric source representations.
        fractional = sources.final_box_records(
            _payload(home_players=[_played(
                "p1", minutes="PT30.5M", points="10",
                fieldGoalsMade=4.0, fieldGoalsAttempted="8",
                assists=0)]), dict(SCHEDULE))
        self.assertEqual(fractional[0]["min"], 30.5)
        self.assertEqual(fractional[0]["pts"], 10)
        self.assertEqual(fractional[0]["assists"] if "assists" in fractional[0]
                         else fractional[0]["ast"], 0)
        # Fractional seconds are preserved without imposing a 60s bound.
        long_seconds = sources.final_box_records(
            _payload(home_players=[_played("p1", minutes="PT0M90.5S")]),
            dict(SCHEDULE))
        self.assertAlmostEqual(long_seconds[0]["min"], 90.5 / 60.0, places=6)

    def test_official_fractional_boolean_negative_and_nonfinite_counts_rejected(self):
        for label, overrides in (
                ("fractional_assists", {"assists": 4.9}),
                ("boolean_steals", {"steals": True}),
                ("negative_blocks", {"blocks": -1}),
                ("nan_turnovers", {"turnovers": float("nan")}),
                ("infinite_fouls", {"foulsPersonal": float("inf")}),
                ("fractional_text", {"assists": "4.9"})):
            with self.subTest(label):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(
                        _payload(home_players=[_played("p1", **overrides)]),
                        dict(SCHEDULE))
                self.assertEqual(raised.exception.code, "corrupt_player_evidence")
                self.assertEqual(raised.exception.details.get("reason"),
                                 "invalid_count")
                self.assertIn("rawValue", raised.exception.details)

    def test_official_impossible_shooting_totals_rejected(self):
        cases = (
            {"points": 20},  # 10-point identity broken
            {"fieldGoalsMade": 9, "fieldGoalsAttempted": 8},
            {"threePointersMade": 4, "threePointersAttempted": 3},
            {"threePointersAttempted": 9, "fieldGoalsAttempted": 8},
            {"freeThrowsMade": 3, "freeThrowsAttempted": 2},
        )
        for overrides in cases:
            with self.subTest(overrides):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(
                        _payload(home_players=[_played("p1", **overrides)]),
                        dict(SCHEDULE))
                self.assertEqual(raised.exception.code, "invalid_box_totals")
                self.assertTrue(raised.exception.details.get("reasons"))

    def test_official_dnp_positive_exposure_and_counts_rejected(self):
        positive_minutes = _dnp("p2", statistics=_stats(minutes="PT30M"))
        with self.assertRaises(sources.SourceValidationError) as raised:
            sources.final_box_records(
                _payload(away_players=[positive_minutes]), dict(SCHEDULE))
        self.assertEqual(raised.exception.code, "corrupt_player_evidence")
        self.assertEqual(raised.exception.details.get("reason"),
                         "positive_exposure")
        positive_points = _dnp("p2", statistics=_stats(
            minutes="PT0M", points=2, fieldGoalsMade=1, fieldGoalsAttempted=1,
            threePointersMade=0, threePointersAttempted=0, freeThrowsMade=0,
            freeThrowsAttempted=0))
        with self.assertRaises(sources.SourceValidationError) as raised:
            sources.final_box_records(
                _payload(away_players=[positive_points]), dict(SCHEDULE))
        self.assertEqual(raised.exception.code, "corrupt_player_evidence")
        self.assertEqual(raised.exception.details.get("reason"),
                         "positive_count")
        self.assertEqual(raised.exception.details.get("field"), "pts")

    def test_official_dnp_valid_empty_and_zero_minutes_controls(self):
        for dnp_player in (
                _dnp("p2"),
                _dnp("p2", statistics={}),
                _dnp("p2", statistics=_zero_stats("PT0M")),
                _dnp("p2", statistics=_zero_stats("")),
                _dnp("p2", statistics=_zero_stats("PT00M00.0S"))):
            with self.subTest(dnp_player=dnp_player):
                rows = sources.final_box_records(
                    _payload(away_players=[dnp_player]), dict(SCHEDULE))
                self.assertEqual(rows[1]["status"], "dnp")
                self.assertEqual(rows[1]["min"], 0)
                self.assertNotIn("pts", rows[1])
                # These are valid archived normalized DNP rows too.
                fc.validate_archive_rows([rows[1]])

    def test_official_dnp_invalid_minutes_rejected(self):
        for raw_minutes in ("bad", False, float("nan"), -1, "PT-1M"):
            with self.subTest(raw_minutes=raw_minutes):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(
                        _payload(away_players=[_dnp(
                            "p2", statistics=_stats(minutes=raw_minutes))]),
                        dict(SCHEDULE))
                self.assertEqual(raised.exception.code, "corrupt_player_evidence")
                self.assertEqual(raised.exception.details.get("reason"),
                                 "invalid_minutes")

    def test_official_game_status_must_be_exact_final(self):
        for status in (3.9, 2, 1, 0, None, "3.9", "abc", float("nan")):
            with self.subTest(status=status):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(_payload(game_status=status),
                                              dict(SCHEDULE))
                self.assertEqual(raised.exception.code, "invalid_final_identity")
        # Exact supported representations of final/in-progress statuses.
        self.assertEqual(re.parse_exact_game_status(3), 3)
        self.assertEqual(re.parse_exact_game_status(3.0), 3)
        self.assertEqual(re.parse_exact_game_status("3"), 3)
        self.assertEqual(re.parse_exact_game_status(2.0), 2)
        self.assertIsNone(re.parse_exact_game_status(3.9))
        self.assertIsNone(re.parse_exact_game_status(True))

    def test_official_invalid_player_and_team_identities_rejected(self):
        for bad_id in (None, False, 0, "   ", "", "false"):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(
                        _payload(home_players=[_played(bad_id)]),
                        dict(SCHEDULE))
                self.assertEqual(raised.exception.code,
                                 "incomplete_status_roster")
        # Numeric NBA IDs and internal fixture aliases remain valid.
        rows = sources.final_box_records(
            _payload(home_players=[_played(1627750),
                                   _played("p3", assists=0)]),
            dict(SCHEDULE))
        self.assertEqual(rows[0]["player"], "1627750")
        self.assertEqual(rows[1]["player"], "p3")

    def test_roster_validator_and_box_parser_agree_on_invalid_inputs(self):
        for payload in (
                _payload(game_status=3.9),
                _payload(home_players=[_played("p1", assists=4.9)]),
                _payload(home_players=[_played(False)])):
            with self.subTest(payload=payload):
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.validate_official_final_payload(None, dict(MATCH_SCHEDULE),
                                                       payload)
                self.assertIn(raised.exception.code,
                              {"invalid_final_identity",
                               "corrupt_player_evidence",
                               "incomplete_status_roster"})
                self.assertIsInstance(raised.exception.details, dict)


def _classifier_row(**overrides):
    row = {"game": "g1", "player": "p1", "date": "2026-12-01", "min": 20.0,
           "status": "played", "disciplineVerified": True,
           "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0, "ftm": 0,
           "fta": 0, "oreb": 0, "dreb": 0, "ast": 0, "stl": 0, "blk": 0,
           "tov": 0, "pf": 0, "tf": 0, "ff": 0}
    row.update(overrides)
    return row


class ClassifierBoxConsistencyTests(unittest.TestCase):
    WEIGHTS = {"pts": 1.0}

    def test_one_point_per_point_valid_control_is_authoritative_2(self):
        result = re.classify_result(_classifier_row(),
                                    scoring_weights=self.WEIGHTS)
        self.assertEqual(result["resultState"], "verified_played")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["scoring"]["authoritativeFpts"], 2.0)
        self.assertTrue(result["grade"]["authoritativeEligible"])
        grade = re.authoritative_grade(result)
        self.assertTrue(grade["available"])
        self.assertTrue(grade["authoritative"])
        self.assertEqual(grade["fpts"], 2.0)
        self.assertTrue(result["boxConsistency"]["valid"])
        self.assertFalse(result["boxConsistency"]["partial"])

    def test_changed_total_20_withholds_score_and_grade(self):
        result = re.classify_result(_classifier_row(pts=20),
                                    scoring_weights=self.WEIGHTS)
        self.assertEqual(result["resultState"], "corrupt_contradictory")
        self.assertIn("BOX_CONSISTENCY_FAILED", result["reasons"])
        self.assertEqual(result["boxConsistency"]["reasons"],
                         ["points_identity_failed"])
        self.assertFalse(result["boxConsistency"]["valid"])
        self.assertIsNone(result["scoring"]["authoritativeFpts"])
        self.assertIsNone(result["scoring"]["provisionalFpts"])
        self.assertFalse(result["grade"]["authoritativeEligible"])
        self.assertEqual(result["grade"]["availability"],
                         "unavailable_corrupt_contradictory")
        grade = re.authoritative_grade(result)
        self.assertFalse(grade["available"])
        self.assertFalse(grade["authoritative"])

    def test_zero_minute_dnp_with_positive_counts_is_conflicted(self):
        record = {"game": "g1", "player": "p1", "date": "2026-12-01",
                  "min": 0.0, "status": "dnp", "reason": "Coach's Decision",
                  "pts": 2, "fgm": 1, "fga": 1}
        result = re.classify_result(record, scoring_weights=self.WEIGHTS)
        self.assertEqual(result["resultState"], "corrupt_contradictory")
        self.assertIn("NONAPPEARANCE_STATUS_POSITIVE_COUNTS",
                      result["reasons"])
        self.assertEqual(result["boxConsistency"]["reasons"],
                         ["nonappearance_positive_counts"])
        self.assertIn("pts", result["boxConsistency"]["positiveFields"])
        self.assertFalse(result["grade"]["excludedNonappearance"])
        self.assertEqual(result["grade"]["availability"],
                         "unavailable_corrupt_contradictory")
        self.assertNotEqual(result["resultState"], "verified_dnp")

    def test_verified_dnp_and_played_controls_remain_valid(self):
        empty_dnp = {"game": "g1", "player": "p1", "date": "2026-12-01",
                     "min": 0.0, "status": "dnp", "reason": "Coach's Decision"}
        zero_dnp = dict(empty_dnp, pts=0, fgm=0, fga=0, fg3m=0, fg3a=0,
                        ftm=0, fta=0, oreb=0, dreb=0, ast=0, stl=0, blk=0,
                        tov=0, pf=0)
        for record in (empty_dnp, zero_dnp):
            result = re.classify_result(record, scoring_weights=self.WEIGHTS)
            self.assertEqual(result["resultState"], "verified_dnp")
            self.assertTrue(result["grade"]["excludedNonappearance"])
            self.assertEqual(result["grade"]["status"], "excluded")
        played_zero = re.classify_result(
            _classifier_row(pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0),
            scoring_weights=self.WEIGHTS)
        self.assertEqual(played_zero["resultState"], "verified_played")
        self.assertEqual(played_zero["scoring"]["authoritativeFpts"], 0.0)
        self.assertTrue(played_zero["grade"]["authoritativeEligible"])

    def test_dnp_minutes_states_agree_between_classifier_and_validator(self):
        base = {"game": "g1", "player": "p1", "date": "2026-12-01",
                "team": "1", "opponent": "2", "status": "dnp",
                "statusSource": "player_game_logs", "statusRaw": "dnp"}
        valid_minutes = [("omitted", None), ("zero", 0.0)]
        invalid_minutes = [("malformed", "bad"), ("boolean_false", False),
                           ("nan", float("nan")), ("negative", -1.0)]
        for label, minutes in valid_minutes:
            with self.subTest(valid=label):
                record = dict(base)
                if minutes is not None:
                    record["min"] = minutes
                result = re.classify_result(record,
                                            scoring_weights=self.WEIGHTS)
                self.assertEqual(result["resultState"], "verified_dnp")
                # Omitted min is accepted as missing minutes evidence.
                fc.validate_archive_rows([dict(record, min=(
                    0.0 if minutes is None else minutes))])
        for label, minutes in invalid_minutes:
            with self.subTest(invalid=label):
                record = dict(base, min=minutes)
                result = re.classify_result(record,
                                            scoring_weights=self.WEIGHTS)
                self.assertEqual(result["resultState"], "corrupt_contradictory")
                self.assertIn("INVALID_MINUTES", result["reasons"])
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.validate_archive_rows([dict(record)])
                self.assertEqual(raised.exception.code, "corrupt_player_evidence")
                self.assertEqual(raised.exception.details.get("reason"),
                                 "invalid_minutes")

    def test_invalid_counts_and_partial_field_handling(self):
        for overrides in ({"ast": 4.9}, {"stl": True}, {"ast": -1},
                          {"ast": float("nan")}):
            with self.subTest(overrides=overrides):
                result = re.classify_result(_classifier_row(**overrides),
                                            scoring_weights=self.WEIGHTS)
                self.assertEqual(result["resultState"], "corrupt_contradictory")
                self.assertIn("INVALID_COUNT_EVIDENCE", result["reasons"])
                self.assertTrue(result["countEvidence"]["invalidFields"])
        partial_row = _classifier_row()
        del partial_row["ast"]
        partial = re.classify_result(partial_row, scoring_weights=self.WEIGHTS)
        self.assertEqual(partial["resultState"], "unknown_incomplete")
        self.assertIn("MISSING_REQUIRED_SCORING_EVIDENCE", partial["reasons"])
        evidence = re.box_consistency_evidence({"pts": 2, "fgm": 1})
        self.assertTrue(evidence["valid"])
        self.assertTrue(evidence["partial"])
        self.assertIn("pts==2*fgm+fg3m+ftm",
                      evidence["skippedRelationships"])


class ArchiveValidatorNormalizedBoundaryTests(unittest.TestCase):
    def _row(self, **overrides):
        row = {"game": "g1", "player": "p1", "date": "2026-12-01",
               "team": "1", "opponent": "2", "min": 30.0,
               "status": "played", "statusSource": "player_game_logs",
               "statusRaw": "played", **_archive_box()}
        row.update(overrides)
        return row

    def test_valid_played_and_dnp_rows_accepted(self):
        fc.validate_archive_rows([self._row()])
        empty_dnp = {"game": "g1", "player": "p1", "date": "2026-12-01",
                     "team": "1", "opponent": "2", "min": 0.0,
                     "status": "dnp", "statusSource": "player_game_logs",
                     "statusRaw": "dnp"}
        fc.validate_archive_rows([empty_dnp])
        dnp_counts = self._row(status="dnp", min=0.0, statusRaw="dnp")
        for field in _archive_box():
            dnp_counts[field] = 0
        fc.validate_archive_rows([dnp_counts])

    def test_fractional_count_and_impossible_shooting_rejected(self):
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([self._row(ast=4.9)])
        self.assertEqual(raised.exception.code, "corrupt_player_evidence")
        self.assertEqual(raised.exception.details.get("field"), "ast")
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([self._row(pts=4, fgm=2, fga=1)])
        self.assertEqual(raised.exception.code, "invalid_box_totals")
        self.assertIn("makes_exceed_attempts",
                      raised.exception.details.get("reasons"))
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([self._row(pts=20, fgm=1, fga=1)])
        self.assertEqual(raised.exception.code, "invalid_box_totals")
        self.assertIn("points_identity_failed",
                      raised.exception.details.get("reasons"))
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([self._row(fg3m=2, fgm=1, fg3a=2)])
        self.assertIn("three_point_fields_exceed_totals",
                      raised.exception.details.get("reasons"))

    def test_dnp_positive_counts_and_invalid_identity_rejected(self):
        dnp_positive = self._row(status="dnp", min=0.0, statusRaw="dnp",
                                 pts=2, fgm=1, fga=1)
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([dnp_positive])
        self.assertEqual(raised.exception.code, "corrupt_player_evidence")
        self.assertEqual(raised.exception.details.get("reason"),
                         "nonappearance_positive_counts")
        for overrides in ({"game": None}, {"game": False}, {"game": 0},
                          {"game": "   "}, {"player": None},
                          {"player": False}, {"team": " "},
                          {"opponent": 0}, {"date": "not-a-date"}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.validate_archive_rows([self._row(**overrides)])
                self.assertEqual(raised.exception.code, "invalid_archive_row")
                self.assertTrue(raised.exception.details.get("field"))
        for overrides in ({"ast": -1.0}, {"ast": float("nan")},
                          {"stl": True}):
            with self.subTest(invalid_counts=overrides):
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.validate_archive_rows([self._row(**overrides)])
                self.assertEqual(raised.exception.code, "corrupt_player_evidence")
                self.assertTrue(raised.exception.details.get("invalidFields"))


class ArchiveLoaderIdentityAndCountTests(unittest.TestCase):
    def test_valid_archive_and_integer_valued_floats(self):
        with _tempdir() as tmp:
            directory = _write_archive(
                tmp, player_rows=[
                    _player_row("p1", "1", "2", minutes=30.5, pts=2.0,
                                fgm=1.0, fga=3.0, ast=0.0, stl=1.0),
                    _player_row("p2", "2", "1", minutes=43.0,
                                **{key: 0.0 for key in _archive_box()})],
                team_rows=_two_team_rows())
            rows, injuries, teams = _load(directory)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["pts"], 2)
            self.assertIsInstance(rows[0]["pts"], int)
            self.assertEqual(rows[0]["min"], 30.5)
            self.assertEqual(rows[0]["stl"], 1)
            self.assertEqual(len(teams), 2)
            self.assertEqual(teams[0]["opp_tov_per100"], 12.0)
            self.assertEqual(teams[0]["opp_misses_per100"], 25.0)
            self.assertEqual(teams[0]["opp_fta_per100"], 10.0)
            self.assertTrue(all(isinstance(v, int)
                                for k, v in rows[0].items()
                                if k in _archive_box()))
            fc.validate_archive_rows(rows)

    def test_invalid_archive_counts_and_shooting_rejected(self):
        cases = (
            ({"ast": 4.9}, "invalid_archive_count", "ast"),
            ({"ast": -1.0}, "invalid_archive_count", "ast"),
            ({"ast": float("nan")}, "invalid_archive_count", "ast"),
            ({"ast": float("inf")}, "invalid_archive_count", "ast"),
            ({"pts": 20}, "invalid_archive_box", "box"),
            ({"fgm": 2, "fga": 1, "pts": 4}, "invalid_archive_box", "box"),
            ({"fg3m": 2, "fgm": 1, "pts": 5}, "invalid_archive_box", "box"),
        )
        for overrides, code, field in cases:
            with self.subTest(overrides=overrides):
                with _tempdir() as tmp:
                    _write_archive(
                        tmp, player_rows=[_player_row("p1", "1", "2",
                                                      **overrides),
                                          _player_row("p2", "2", "1",
                                                      minutes=43.0,
                                                      **{k: 0 for k in _archive_box()})])
                    with self.assertRaises(sources.SourceValidationError) as raised:
                        _load(tmp)
                    self.assertEqual(raised.exception.code, code)
                    self.assertEqual(raised.exception.details.get("partition"),
                                     "player_game_logs")
                    self.assertEqual(raised.exception.details.get("rowIndex"), 0)
                    self.assertEqual(raised.exception.details.get("field"), field)
        # Boolean count column transported as Parquet booleans is rejected.
        with _tempdir() as tmp:
            rows = _two_player_rows()
            for row in rows:
                row["stl"] = True
            _write_archive(tmp, player_rows=rows)
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(tmp)
            self.assertEqual(raised.exception.code, "invalid_archive_count")
            self.assertEqual(raised.exception.details.get("field"), "stl")

    def test_archive_null_identity_and_date_and_missing_column(self):
        for field, bad_value, code in (
                ("game_id", None, "invalid_archive_identity"),
                ("player_id", None, "invalid_archive_identity"),
                ("team_id", None, "invalid_archive_identity"),
                ("opp_team_id", None, "invalid_archive_identity"),
                ("game_date", None, "invalid_archive_date")):
            with self.subTest(field=field):
                with _tempdir() as tmp:
                    rows = _two_player_rows()
                    rows[1][field] = bad_value
                    _write_archive(tmp, player_rows=rows)
                    with self.assertRaises(sources.SourceValidationError) as raised:
                        _load(tmp)
                    self.assertEqual(raised.exception.code, code)
                    self.assertEqual(raised.exception.details.get("partition"),
                                     "player_game_logs")
                    self.assertEqual(raised.exception.details.get("rowIndex"), 1)
                    self.assertEqual(raised.exception.details.get("field"), field)
                    self.assertIn("rowIndex", raised.exception.details)
        with _tempdir() as tmp:
            _write_archive(tmp, omit_player_column="ast")
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(tmp)
            self.assertEqual(raised.exception.code, "missing_archive_column")
            self.assertEqual(raised.exception.details.get("table"),
                             "player_game_logs")
            self.assertEqual(raised.exception.details.get("missingColumns"),
                             ["ast"])


class TeamMetricsValidationTests(unittest.TestCase):
    def test_invalid_team_metrics_rejected(self):
        cases = (
            ({"pace": float("nan")}, "pace"),
            ({"pace": 0.0}, "pace"),
            ({"poss": -100.0}, "poss"),
            ({"poss": 0.0}, "poss"),
            ({"fgm": 40.0, "fga": 30.0}, "fgm"),
            ({"off_rating": float("inf")}, "off_rating"),
            ({"def_rating": float("nan")}, "def_rating"),
            ({"off_rating": -5.0}, "off_rating"),
            ({"tov": -10.0}, "tov"),
            ({"fta": -20.0}, "fta"),
            ({"fga": 4.5}, "fga"),
        )
        for overrides, field in cases:
            with self.subTest(overrides=overrides):
                with _tempdir() as tmp:
                    _write_archive(tmp, player_rows=_two_player_rows(),
                                   team_rows=_two_team_rows(**overrides))
                    with self.assertRaises(sources.SourceValidationError) as raised:
                        _load(tmp)
                    self.assertEqual(raised.exception.code,
                                     "invalid_archive_team_metric")
                    self.assertEqual(raised.exception.details.get("partition"),
                                     "team_game_logs")
                    self.assertEqual(raised.exception.details.get("field"), field)
        # Boolean metric transported as Parquet boolean row.
        with _tempdir() as tmp:
            _write_table(tmp, "player_game_logs", _two_player_rows())
            _write_table(tmp, "team_game_logs", [_team_row("1", "2", pace=True)])
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(tmp)
            self.assertEqual(raised.exception.code, "invalid_archive_team_metric")
            self.assertEqual(raised.exception.details.get("field"), "pace")

    def test_valid_reciprocal_and_zero_count_team_control(self):
        with _tempdir() as tmp:
            _write_archive(tmp, player_rows=_two_player_rows(),
                           team_rows=_two_team_rows())
            _, _, teams = _load(tmp)
            by_team = {row["team"]: row for row in teams}
            self.assertEqual(set(by_team), {"1", "2"})
            self.assertEqual(by_team["1"]["opp_tov_per100"], 12.0)
            self.assertEqual(by_team["2"]["opp_fta_per100"], 10.0)
        with _tempdir() as tmp:
            zero_rows = [_team_row(
                "1", "2", pace=100.0, poss=100.0, off_rating=0.0,
                def_rating=0.0, fga=0.0, fgm=0.0, fta=0.0, tov=0.0),
                _team_row("2", "1", pace=100.0, poss=100.0, off_rating=0.0,
                          def_rating=0.0, fga=0.0, fgm=0.0, fta=0.0, tov=0.0)]
            _write_archive(tmp, player_rows=_two_player_rows(),
                           team_rows=zero_rows)
            _, _, teams = _load(tmp)
            self.assertEqual(len(teams), 2)
            for row in teams:
                self.assertEqual(row["off_rating"], 0.0)
                self.assertEqual(row["def_rating"], 0.0)
                self.assertEqual(row["opp_tov_per100"], 0.0)
                self.assertEqual(row["opp_misses_per100"], 0.0)
                self.assertEqual(row["opp_fta_per100"], 0.0)


class ArchiveStatusReconciliationTests(unittest.TestCase):
    def test_matched_played_status_and_idempotent_repeat_attach_starter(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p1", "1", played=True,
                                         in_box_score=True, starter=True,
                                         status="played"),
                             _status_row("p1", "1", played=True,
                                         in_box_score=True, starter=True,
                                         status="played")])
            rows, _, _ = _load(tmp)
            by_player = {row["player"]: row for row in rows}
            self.assertIs(by_player["p1"]["starter"], True)
            self.assertEqual(by_player["p1"]["min"], 48.0)
            self.assertNotIn("statusConflicts", by_player["p1"])
            fc.validate_archive_rows(rows)

    def test_genuine_standalone_dnp_row_preserved(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p3", "2", played=False,
                                         in_box_score=True, starter=False,
                                         status="DNP", reason="Coach's Decision")])
            rows, _, _ = _load(tmp)
            by_player = {row["player"]: row for row in rows}
            self.assertIn("p3", by_player)
            dnp = by_player["p3"]
            self.assertEqual(dnp["min"], 0)
            self.assertEqual(dnp["statusCanonical"], "dnp")
            self.assertTrue(dnp["statusDocumented"])
            self.assertEqual(dnp["date"], "2026-12-01")
            fc.validate_archive_rows(rows)

    def test_documented_dnp_paired_with_positive_box_minutes_conflicts(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p1", "1", played=False,
                                         in_box_score=True, starter=False,
                                         status="DNP", reason="Rest")])
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(tmp)
            self.assertEqual(raised.exception.code,
                             "conflicting_archive_participation")
            details = raised.exception.details
            self.assertEqual(details.get("partition"), "player_game_status")
            self.assertEqual((details.get("game"), details.get("player")),
                             ("0022600001", "p1"))
            self.assertEqual(details.get("boxMinutes"), 48.0)
            self.assertEqual(details.get("field"), "played")

    def test_conflicting_status_duplicates_conflict_in_both_orders(self):
        results = []
        for order in ((False, True), (True, False)):
            with _tempdir() as tmp:
                played, dnp = order
                statuses = [
                    _status_row("p3", "2", played=played, in_box_score=True,
                                starter=False, status="played"),
                    _status_row("p3", "2", played=dnp, in_box_score=True,
                                starter=False, status="DNP"),
                ]
                _write_archive(tmp, player_rows=_two_player_rows(),
                               status_rows=statuses)
                with self.assertRaises(sources.SourceValidationError) as raised:
                    _load(tmp)
                self.assertEqual(raised.exception.code,
                                 "conflicting_archive_participation")
                details = raised.exception.details
                self.assertEqual(details.get("reason"),
                                 "conflicting_status_participation")
                results.append((details.get("rowIndexes"),
                                details.get("game"), details.get("player")))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0][0], [0, 1])

    def test_starter_team_mismatch_withheld_and_reported(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p1", "2", played=True,
                                         in_box_score=True, starter=True,
                                         status="played")])
            rows, _, _ = _load(tmp)
            row = next(item for item in rows if item["player"] == "p1")
            self.assertEqual(row["team"], "1")
            self.assertNotIn("starter", row)
            self.assertEqual(row["starterEvidenceStatus"], "conflict")
            self.assertEqual(row["statusConflicts"][0]["reason"],
                             "status_team_mismatch")
            self.assertEqual(row["statusConflicts"][0]["statusTeam"], "2")
            self.assertEqual(row["statusConflicts"][0]["boxTeam"], "1")
            self.assertEqual(row["pts"], 2)
            fc.validate_archive_rows(rows)

    def test_same_team_opposing_starter_flags_withheld_both_orders(self):
        exported = []
        for order in ((True, False), (False, True)):
            with _tempdir() as tmp:
                statuses = [
                    _status_row("p1", "1", played=True, in_box_score=True,
                                starter=order[0], status="played"),
                    _status_row("p1", "1", played=True, in_box_score=True,
                                starter=order[1], status="played"),
                ]
                _write_archive(tmp, player_rows=_two_player_rows(),
                               status_rows=statuses)
                rows, _, _ = _load(tmp)
                row = next(item for item in rows if item["player"] == "p1")
                self.assertNotIn("starter", row)
                self.assertEqual(row["starterEvidenceStatus"], "conflict")
                conflict = next(c for c in row["statusConflicts"]
                                if c["reason"] == "conflicting_starter_evidence")
                self.assertEqual(conflict["values"], [False, True])
                self.assertEqual(conflict["rowIndexes"], [0, 1])
                self.assertEqual(row["pts"], 2)
                self.assertEqual(row["min"], 48.0)
                fc.validate_archive_rows(rows)
                exported.append(row["statusConflicts"])
        self.assertEqual(exported[0], exported[1])

    def test_malformed_typed_flags_rejected_for_status_only_and_box_player(self):
        for with_box_player in (False, True):
            for field, bad_value in (("in_box_score", "false"),
                                     ("played", "false"),
                                     ("starter", "yes")):
                with self.subTest(with_box_player=with_box_player,
                                  field=field):
                    with _tempdir() as tmp:
                        if not with_box_player:
                            _write_table(tmp, "player_game_logs",
                                         _two_player_rows())
                        else:
                            _write_table(tmp, "player_game_logs",
                                         _two_player_rows())
                        status = {"game_id": "0022600001",
                                  "player_id": "p3" if not with_box_player else "p1",
                                  "team_id": "2" if not with_box_player else "1",
                                  "played": True, "in_box_score": True,
                                  "starter": False, "status": "played",
                                  "reason": None}
                        status[field] = bad_value
                        # Single-row boolean/string column preserves raw type.
                        _write_table(tmp, "player_game_status", [status])
                        with self.assertRaises(sources.SourceValidationError) as raised:
                            _load(tmp)
                        self.assertEqual(raised.exception.code,
                                         "invalid_archive_flag")
                        self.assertEqual(
                            raised.exception.details.get("partition"),
                            "player_game_status")
                        self.assertEqual(raised.exception.details.get("rowIndex"), 0)
                        self.assertEqual(raised.exception.details.get("field"), field)
                        self.assertEqual(
                            raised.exception.details.get("reason"),
                            "malformed_flag")

    def test_genuine_boolean_false_in_box_flag_is_out_of_box_evidence(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p3", "2", played=False,
                                         in_box_score=False, starter=False,
                                         status="DNP", reason="Rest")])
            rows, _, _ = _load(tmp)
            self.assertNotIn("p3", {row["player"] for row in rows})
            self.assertEqual(len(rows), 2)
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p1", "1", played=True,
                                         in_box_score=False, starter=True,
                                         status="played")])
            rows, _, _ = _load(tmp)
            row = next(item for item in rows if item["player"] == "p1")
            self.assertNotIn("starter", row)
            self.assertNotIn("statusConflicts", row)
            self.assertEqual(row["min"], 48.0)


class D33EntryPointIntegrationTests(unittest.TestCase):
    def _connect(self, tmp, name):
        db = service.connect(Path(tmp) / name)
        self.addCleanup(db.close)
        return db

    def _write_full_archive(self, directory, season=2027, **first_overrides):
        player_rows = _complete_player_rows(**first_overrides)
        return _write_archive(directory, season=season,
                              player_rows=player_rows,
                              team_rows=_two_team_rows())

    def test_refresh_archive_import_rejects_corrupt_and_preserves_prior_rows(self):
        with _tempdir() as tmp:
            root = Path(tmp)
            db = self._connect(tmp, "archive.db")
            good = self._write_full_archive(root / "good")
            _, states = service._import_archive(
                db, (2027,), datetime(2026, 12, 3, 12, tzinfo=timezone.utc),
                good, offline=True, same_day_finals=set())
            self.assertEqual(states[0]["status"], "ok")
            before = {
                (row[0], row[1]): service.unpack(row[2])
                for row in db.execute(
                    "SELECT game, player, body FROM appearances")}
            self.assertEqual(sorted(before), sorted(
                ("0022600001", player) for player in (
                    "p1", "p2", "p3", "p4", "p5", "p6",
                    "p7", "p8", "p9", "p10")))
            self.assertEqual(before[("0022600001", "p1")]["pts"], 2)
            self.assertTrue(fc.archive_source_settled(db, 2027))

            bad = self._write_full_archive(root / "bad", ast=4.9)
            _, states = service._import_archive(
                db, (2027,), datetime(2026, 12, 3, 13, tzinfo=timezone.utc),
                bad, offline=True, same_day_finals=set())
            self.assertEqual(states[0]["status"], "unavailable")
            self.assertIn("player_game_logs row 0 field ast", states[0]["error"])
            state = import_integrity.load_state(db, "archive:2027")
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["last_error_code"], "invalid_archive_count")
            self.assertTrue(state["retry_pending"])
            observation = fc.load_observation(db, "archive:2027")
            self.assertEqual(observation["status"], "failed")
            details = json.loads(observation["details"])
            self.assertEqual(details.get("errorCode"), "invalid_archive_count")
            self.assertIn("row 0 field ast", details.get("error", ""))
            self.assertFalse(fc.archive_source_settled(db, 2027))
            after = {
                (row[0], row[1]): service.unpack(row[2])
                for row in db.execute(
                    "SELECT game, player, body FROM appearances")}
            self.assertEqual(after, before)
            for body in after.values():
                self.assertEqual(body["ast"], 0)
                self.assertIsInstance(body["pts"], int)

    def test_historical_closing_extraction_reports_structured_identity_failure(self):
        with _tempdir() as tmp:
            root = Path(tmp)
            db = self._connect(tmp, "closing.db")
            malformed = root / "malformed"
            rows = _two_player_rows()
            rows[0]["game_id"] = None
            _write_table(malformed, "player_game_logs", rows)
            result = service.backfill_closing_evidence(
                db, seasons=[2027], archive_dir=malformed,
                now=datetime(2026, 12, 3, 12, tzinfo=timezone.utc),
                offline=True)
            entry = result["seasons"][0]
            self.assertEqual(entry["status"], "unavailable")
            self.assertIn("player_game_logs row 0 field game_id",
                          entry["error"])
            self.assertNotIn("AttributeError", entry["error"])

    def test_official_final_writer_rejects_malformed_status_and_bad_counts(self):
        with _tempdir() as tmp:
            db = self._connect(tmp, "official.db")
            now = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)
            with self.assertRaises(fc.FinalCoverageError) as raised:
                fc.apply_official_final(
                    db, dict(MATCH_SCHEDULE),
                    _payload(game_id="g1", home_players=[_played("p1")],
                             game_status=3.9), now)
            self.assertEqual(raised.exception.code, "invalid_final_identity")
            self.assertIsNone(fc.load_coverage(db, "g1"))
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM appearances").fetchone()[0], 0)

            result = fc.catch_up_finals(
                db, [dict(MATCH_SCHEDULE)], now,
                fetch=lambda game: _payload(
                    game_id="g1", away_players=[_dnp("p2")],
                    home_players=[_played("p1", assists=4.9)]))
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["missing"][0]["reason"],
                             "corrupt_player_evidence")
            self.assertEqual(result["missing"][0]["stage"], "ingest")
            cov = fc.load_coverage(db, "g1")
            self.assertEqual(cov["verified_final"], 0)
            self.assertNotEqual(cov["coverage_status"], "complete")
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM appearances WHERE game='g1'").fetchone()[0], 0)
            self.assertEqual(fc.load_backlog(db, "g1")["state"], "pending")

            good = fc.catch_up_finals(
                db, [dict(MATCH_SCHEDULE)], now.replace(hour=13),
                fetch=lambda game: _payload(
                    game_id="g1",
                    home_players=_official_players(
                        "p1", first_minutes="PT30M12.5S",
                        others=("p3", "p4", "p5", "p6", "p7")),
                    away_players=_official_players(
                        "p2", others=("p8", "p9", "p10", "p11", "p12"))))
            self.assertEqual(good["status"], "ok")
            cov = fc.load_coverage(db, "g1")
            self.assertEqual(cov["verified_final"], 1)
            self.assertEqual(cov["coverage_status"], "complete")
            stored = service.unpack(db.execute(
                "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
            ).fetchone()[0])
            self.assertEqual(stored["pts"], 10)
            self.assertIsInstance(stored["pts"], int)
            classification = re.classify_result(stored,
                                                scoring_weights={"pts": 1.0})
            self.assertEqual(classification["resultState"], "verified_played")
            self.assertEqual(classification["scoring"]["authoritativeFpts"], 10.0)

            corrupt = fc.catch_up_finals(
                db, [dict(MATCH_SCHEDULE)], now.replace(hour=14),
                fetch=lambda game: _payload(
                    game_id="g1",
                    home_players=_official_players(
                        "p1", first_overrides={"assists": 4.9},
                        others=("p3", "p4", "p5", "p6", "p7")),
                    away_players=_official_players(
                        "p2", others=("p8", "p9", "p10", "p11", "p12"))))
            self.assertEqual(corrupt["status"], "partial")
            self.assertEqual(corrupt["missing"][0]["reason"],
                             "corrupt_player_evidence")
            stored_after = service.unpack(db.execute(
                "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
            ).fetchone()[0])
            self.assertEqual(stored_after, stored)
            self.assertEqual(stored_after["ast"], 2)
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM appearances WHERE game='g1'").fetchone()[0],
                12)


if __name__ == "__main__":
    unittest.main()
