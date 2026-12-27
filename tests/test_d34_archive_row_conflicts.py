"""Focused regression tests for D34 archive row conflicts and canonical revisions.

All fixtures are synthetic contract-only Parquet/SQLite data; no network or
real outcome evidence is used.
"""
from __future__ import annotations

import copy
import json
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from . import final_coverage, import_integrity, service, sources

SEASON = 2027
BOX_FIELDS = ("tov", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
              "oreb", "dreb", "ast", "stl", "blk", "pf")
CUTOFF = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def _player_row(game, player, team, opponent, day, *, minutes=48.0, **values):
    row = {"game_id": game, "player_id": player, "team_id": team,
           "game_date": day, "opp_team_id": opponent, "min": minutes}
    row.update({field: 0 for field in BOX_FIELDS})
    row.update(values)
    return row


def _team_row(game, team, opponent, day, *, pace=100.0, tov=12.0, off=110.0,
              dfn=108.0, poss=100.0, fga=45.0, fgm=20.0, fta=10.0, **values):
    row = {"game_id": game, "team_id": team, "opp_team_id": opponent,
           "game_date": day, "pace": pace, "off_rating": off,
           "def_rating": dfn, "poss": poss, "fga": fga, "fgm": fgm,
           "fta": fta, "tov": tov}
    row.update(values)
    return row


def _team_pair(game, day, home="1", away="2", *, home_overrides=None,
               away_overrides=None):
    return [
        _team_row(game, home, away, day, off=110.0, dfn=108.0,
                  **(home_overrides or {})),
        _team_row(game, away, home, day, off=108.0, dfn=110.0,
                  **(away_overrides or {})),
    ]


def _events(game, home="1", away="2", *, p1_pts=2):
    common = {"game_id": game, "home_team_id": home, "away_team_id": away,
              "matches_box_score": True, "description": "", "sub_type": None,
              "is_field_goal": False, "shot_value": None, "person_id": None,
              "shot_result": None, "pts": 0}
    return [
        {**common, "action_id": 1, "action_number": 1, "period": 1,
         "time": 0.0, "home_score": 0, "away_score": 0, "action_type": "period"},
        {**common, "action_id": 2, "action_number": 2, "period": 1,
         "time": 10.0, "home_score": 0, "away_score": 0,
         "action_type": "Rebound", "person_id": "p1",
         "description": "REBOUND (Off:1 Def:0)"},
        {**common, "action_id": 3, "action_number": 3, "period": 2,
         "time": 720.0, "home_score": 0, "away_score": 0, "action_type": "period"},
        {**common, "action_id": 4, "action_number": 4, "period": 3,
         "time": 1440.0, "home_score": 0, "away_score": 0, "action_type": "period"},
        {**common, "action_id": 5, "action_number": 5, "period": 4,
         "time": 2160.0, "home_score": 0, "away_score": 0, "action_type": "period"},
        {**common, "action_id": 6, "action_number": 6, "period": 4,
         "time": 2600.0, "home_score": p1_pts, "away_score": 0,
         "action_type": "Made Shot", "person_id": "p1",
         "shot_result": "Made", "shot_value": 2, "pts": p1_pts,
         "is_field_goal": True},
        {**common, "action_id": 7, "action_number": 7, "period": 4,
         "time": 2880.0, "home_score": p1_pts, "away_score": 0,
         "action_type": "period"},
    ]


def _rotations(game, *, p1_minutes=48.0, p2_minutes=48.0, players=None):
    minutes = {"p1": p1_minutes, "p2": p2_minutes}
    players = players or ("p1", "p3", "p4", "p5", "p6",
                          "p2", "p7", "p8", "p9", "p10")
    return [
        {"game_id": game, "player_id": player, "in_time": 0.0,
         "out_time": minutes.get(player, 48.0) * 60.0,
         "matches_box_score": True}
        for player in players
    ]


def _standard_game(game, day, home="1", away="2", *, p1_ast=0):
    players = [
        _player_row(game, "p1", home, away, day, pts=2, fgm=1, fga=1,
                    oreb=1, ast=p1_ast),
        _player_row(game, "p3", home, away, day, minutes=48.0),
        _player_row(game, "p4", home, away, day, minutes=48.0),
        _player_row(game, "p5", home, away, day, minutes=48.0),
        _player_row(game, "p6", home, away, day, minutes=48.0),
        _player_row(game, "p2", away, home, day, minutes=48.0),
        _player_row(game, "p7", away, home, day, minutes=48.0),
        _player_row(game, "p8", away, home, day, minutes=48.0),
        _player_row(game, "p9", away, home, day, minutes=48.0),
        _player_row(game, "p10", away, home, day, minutes=48.0),
    ]
    return {"players": players, "teams": _team_pair(game, day, home, away),
            "events": _events(game, home, away),
            "rotations": _rotations(game)}


def _write_tables(directory, season, tables):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for table, rows in tables.items():
        if not rows:
            continue
        pq.write_table(pa.Table.from_pylist(rows),
                       directory / f"fantasy-{table}-{season}.parquet")
    return directory


def _archive_paths(directory, season):
    directory = Path(directory)
    return {table: directory / f"fantasy-{table}-{season}.parquet"
            for table in sources.TABLES
            if (directory / f"fantasy-{table}-{season}.parquet").is_file()}


def _load(directory, cutoff=CUTOFF, same_day_finals=(), season=SEASON):
    return sources.load_archive(
        _archive_paths(directory, season), cutoff, set(same_day_finals),
        return_evidence=True, return_diagnostics=True)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _rejected_view(diagnostics):
    return {"rejected": diagnostics["rejected"],
            "blockedGames": diagnostics["blockedGames"]}


class ArchivePlayerConflictTest(unittest.TestCase):
    def _duplicate_fixture(self, directory, first_ast=0, second_ast=7,
                           order="zero_first", **second_values):
        day = date(2026, 12, 1)
        game = "0022600001"
        first = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                            oreb=1, ast=first_ast)
        second = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                             oreb=1, ast=second_ast, **second_values)
        opponent = _player_row(game, "p2", "2", "1", day, minutes=43.0)
        players = ([first, second, opponent] if order == "zero_first"
                   else [second, first, opponent])
        return _write_tables(directory, SEASON, {"player_game_logs": players})

    def test_player_duplicate_conflict_same_diagnosis_both_orders(self):
        results = {}
        with TemporaryDirectory() as tmp:
            for order in ("zero_first", "seven_first"):
                directory = self._duplicate_fixture(
                    Path(tmp) / order, order=order)
                rows, _injuries, teams, evidence, diagnostics = _load(directory)
                results[order] = {
                    "players": {r["player"]: r["ast"] for r in rows},
                    "teams": teams, "evidence": evidence,
                    "diagnostics": _rejected_view(diagnostics),
                }
        self.assertEqual(results["zero_first"]["diagnostics"],
                         results["seven_first"]["diagnostics"])
        rejected = results["zero_first"]["diagnostics"]["rejected"]
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry["code"], "conflicting_archive_player_rows")
        self.assertEqual(entry["partition"], "player_game_logs")
        self.assertEqual(entry["game"], "0022600001")
        self.assertEqual(entry["player"], "p1")
        self.assertEqual(entry["fields"], ["ast"])
        self.assertEqual(entry["values"], {"ast": ["0", "7"]})
        self.assertEqual(entry["copies"], 2)
        self.assertEqual(results["zero_first"]["diagnostics"]["blockedGames"],
                         ["0022600001"])
        for order in ("zero_first", "seven_first"):
            self.assertEqual(results[order]["players"], {"p2": 0})
            self.assertEqual(results[order]["teams"], [])
            self.assertEqual(results[order]["evidence"], [])
        self.assertEqual(_canonical(results["zero_first"]["diagnostics"]),
                         _canonical(results["seven_first"]["diagnostics"]))

    def test_player_equivalent_repeats_collapse_without_diagnostics(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        base = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                           oreb=1, ast=4)
        opponent = _player_row(game, "p2", "2", "1", day, minutes=43.0)
        with TemporaryDirectory() as tmp:
            single = _write_tables(Path(tmp) / "single", SEASON, {
                "player_game_logs": [base, opponent]})
            repeated = _write_tables(Path(tmp) / "repeat", SEASON, {
                "player_game_logs": [copy.deepcopy(base), copy.deepcopy(base),
                                     opponent]})
            reversed_repeat = _write_tables(Path(tmp) / "reversed", SEASON, {
                "player_game_logs": [base, copy.deepcopy(base),
                                     copy.deepcopy(opponent)]})
            base_loaded = _load(single)
            for directory in (repeated, reversed_repeat):
                rows, _injuries, _teams, _evidence, diagnostics = _load(directory)
                self.assertEqual(diagnostics["rejected"], [])
                self.assertEqual(diagnostics["blockedGames"], [])
                self.assertEqual(len(rows), 2)
                self.assertEqual(_canonical(rows), _canonical(base_loaded[0]))
                self.assertEqual(
                    final_coverage.archive_source_revision(
                        SEASON, rows, [], [])[1],
                    final_coverage.archive_source_revision(
                        SEASON, base_loaded[0], [], [])[1])

    def test_player_malformed_duplicate_reaches_diagnostics(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        for label, bad in (("null_ast", {"ast": None}),
                           ("zero_minutes", {"min": 0.0})):
            with self.subTest(label), TemporaryDirectory() as tmp:
                values = {"pts": 2, "fgm": 1, "fga": 1, "oreb": 1, "ast": 3}
                values.update(bad)
                valid = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                    fga=1, oreb=1, ast=3)
                malformed = _player_row(game, "p1", "1", "2", day, **values)
                opponent = _player_row(game, "p2", "2", "1", day, minutes=43.0)
                directories = [
                    _write_tables(Path(tmp) / "valid_first", SEASON, {
                        "player_game_logs": [valid, malformed, opponent]}),
                    _write_tables(Path(tmp) / "bad_first", SEASON, {
                        "player_game_logs": [malformed, valid, opponent]}),
                ]
                results = []
                for directory in directories:
                    rows, _injuries, _teams, evidence, diagnostics = _load(directory)
                    results.append((rows, evidence, _rejected_view(diagnostics)))
                self.assertEqual(_canonical(results[0][2]), _canonical(results[1][2]))
                rejected = results[0][2]["rejected"]
                self.assertEqual(len(rejected), 1)
                entry = rejected[0]
                self.assertEqual(entry["code"], "malformed_archive_player_row")
                self.assertEqual(entry["partition"], "player_game_logs")
                self.assertEqual(entry["game"], game)
                self.assertEqual(entry["player"], "p1")
                self.assertTrue(entry["duplicate"])
                self.assertIn("ast" if label == "null_ast" else "min",
                              entry["fields"])
                self.assertEqual(results[0][2]["blockedGames"], [game])
                self.assertEqual([r["player"] for r in results[0][0]], ["p2"])
                self.assertEqual(results[0][1], [])

    def test_player_duplicate_disagreements_on_participation_team_and_opponent(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        cases = (
            ("participation_minutes", {"min": 43.0}, ["min"]),
            ("team_identity", {"team_id": "3"}, ["team"]),
            ("opponent_identity", {"opp_team_id": "3"}, ["opponent"]),
        )
        for label, second_values, expected_fields in cases:
            with self.subTest(label), TemporaryDirectory() as tmp:
                first = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                    fga=1, oreb=1, ast=0)
                second = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                     fga=1, oreb=1, ast=0, **second_values)
                directory = _write_tables(Path(tmp), SEASON, {
                    "player_game_logs": [first, second]})
                rows, _injuries, _teams, _evidence, diagnostics = _load(directory)
                self.assertEqual(rows, [])
                self.assertEqual(len(diagnostics["rejected"]), 1)
                entry = diagnostics["rejected"][0]
                self.assertEqual(entry["code"], "conflicting_archive_player_rows")
                self.assertEqual(entry["fields"], expected_fields)
                self.assertEqual(diagnostics["blockedGames"], [game])


class ArchiveTeamConflictTest(unittest.TestCase):
    def _team_fixture(self, directory, *, conflict_order="100_first",
                      extra_game=True):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        players = [
            _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1, oreb=1),
            _player_row(game, "p2", "2", "1", day, minutes=43.0),
        ]
        teams100 = _team_row(game, "1", "2", day, pace=100.0, tov=10.0)
        teams90 = _team_row(game, "1", "2", day, pace=90.0, tov=20.0)
        opponent = _team_row(game, "2", "1", day, pace=100.0, tov=10.0,
                             off=108.0, dfn=110.0)
        team_rows = ([teams100, teams90, opponent]
                     if conflict_order == "100_first"
                     else [teams90, teams100, opponent])
        if extra_game:
            standard = _standard_game(other, day)
            players.extend(standard["players"])
            team_rows.extend(standard["teams"])
        return _write_tables(directory, SEASON, {
            "player_game_logs": players, "team_game_logs": team_rows})

    def test_team_duplicate_conflict_both_orders_withholds_pair(self):
        results = {}
        with TemporaryDirectory() as tmp:
            for order in ("100_first", "90_first"):
                directory = self._team_fixture(Path(tmp) / order,
                                               conflict_order=order)
                rows, _injuries, teams, _evidence, diagnostics = _load(directory)
                results[order] = {
                    "players": sorted(r["player"] for r in rows),
                    "teams": teams,
                    "diagnostics": _rejected_view(diagnostics),
                }
        self.assertEqual(_canonical(results["100_first"]["diagnostics"]),
                         _canonical(results["90_first"]["diagnostics"]))
        rejected = results["100_first"]["diagnostics"]["rejected"]
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry["code"], "conflicting_archive_team_rows")
        self.assertEqual(entry["partition"], "team_game_logs")
        self.assertEqual(entry["game"], "0022600001")
        self.assertEqual(entry["team"], "1")
        self.assertEqual(entry["fields"], ["pace", "tov"])
        self.assertEqual(entry["values"], {"pace": ["100.0", "90.0"],
                                           "tov": ["10", "20"]})
        self.assertEqual(entry["copies"], 2)
        self.assertEqual(results["100_first"]["diagnostics"]["blockedGames"],
                         ["0022600001"])
        for order in ("100_first", "90_first"):
            compact = results[order]["teams"]
            self.assertEqual([(r["game"], r["team"]) for r in compact],
                             [("0022600002", "1"), ("0022600002", "2")])
            for row in compact:
                self.assertEqual(row["opp_tov_per100"], 12.0)
                self.assertEqual(row["opp_misses_per100"], 25.0)
                self.assertEqual(row["opp_fta_per100"], 10.0)
        self.assertEqual(sorted(results["100_first"]["players"]),
                         sorted(["p1", "p1", "p2", "p2",
                                 "p3", "p4", "p5", "p6",
                                 "p7", "p8", "p9", "p10"]))

    def test_team_exact_duplicates_collapse_without_diagnostics(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        players = [
            _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1, oreb=1),
            _player_row(game, "p2", "2", "1", day, minutes=43.0),
        ]
        pair = _team_pair(game, day)
        with TemporaryDirectory() as tmp:
            single = _write_tables(Path(tmp) / "single", SEASON, {
                "player_game_logs": players, "team_game_logs": pair})
            repeated = _write_tables(Path(tmp) / "repeat", SEASON, {
                "player_game_logs": players,
                "team_game_logs": [copy.deepcopy(pair[0]),
                                   copy.deepcopy(pair[0]), pair[1]]})
            base_loaded = _load(single)
            for directory in (single, repeated):
                rows, _injuries, teams, _evidence, diagnostics = _load(directory)
                self.assertEqual(diagnostics["rejected"], [])
                self.assertEqual(diagnostics["blockedGames"], [])
                self.assertEqual(len(teams), 2)
                self.assertEqual(_canonical(teams),
                                 _canonical(base_loaded[2]))
                self.assertEqual(_canonical(rows),
                                 _canonical(base_loaded[0]))

    def test_team_malformed_duplicate_is_diagnosed(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        players = [
            _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1, oreb=1),
            _player_row(game, "p2", "2", "1", day, minutes=43.0),
        ]
        valid = _team_row(game, "1", "2", day)
        malformed = _team_row(game, "1", "2", day, pace=None)
        opponent = _team_row(game, "2", "1", day, off=108.0, dfn=110.0)
        with TemporaryDirectory() as tmp:
            directory = _write_tables(Path(tmp), SEASON, {
                "player_game_logs": players,
                "team_game_logs": [valid, malformed, opponent]})
            _rows, _injuries, teams, _evidence, diagnostics = _load(directory)
        self.assertEqual(teams, [])
        self.assertEqual(len(diagnostics["rejected"]), 1)
        entry = diagnostics["rejected"][0]
        self.assertEqual(entry["code"], "malformed_archive_team_row")
        self.assertEqual(entry["partition"], "team_game_logs")
        self.assertEqual(entry["game"], game)
        self.assertEqual(entry["team"], "1")
        self.assertTrue(entry["duplicate"])
        self.assertIn("pace", entry["fields"])
        self.assertEqual(diagnostics["blockedGames"], [game])

    def test_team_pair_reciprocal_opponents_and_shared_date_validation(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        players = [
            _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1, oreb=1),
            _player_row(game, "p2", "2", "1", day, minutes=43.0),
        ]
        with TemporaryDirectory() as tmp:
            reciprocal = _write_tables(Path(tmp) / "reciprocal", SEASON, {
                "player_game_logs": players,
                "team_game_logs": [
                    _team_row(game, "1", "2", day),
                    _team_row(game, "2", "3", day, off=108.0, dfn=110.0)]})
            _rows, _injuries, teams, _evidence, diagnostics = _load(reciprocal)
            self.assertEqual(teams, [])
            self.assertEqual(len(diagnostics["rejected"]), 1)
            entry = diagnostics["rejected"][0]
            self.assertEqual(entry["code"], "opponent_not_reciprocal")
            self.assertEqual(entry["partition"], "team_game_logs")
            self.assertEqual(entry["game"], game)
            self.assertEqual(entry["team"], "1")
            self.assertEqual(entry["opponent"], "2")
            self.assertEqual(entry["opponentOpponent"], "3")
            self.assertEqual(diagnostics["blockedGames"], [game])
            dated = _write_tables(Path(tmp) / "dated", SEASON, {
                "player_game_logs": players,
                "team_game_logs": [
                    _team_row(game, "1", "2", day),
                    _team_row(game, "2", "1", date(2026, 12, 2),
                              off=108.0, dfn=110.0)]})
            rows, _injuries, teams, evidence, diagnostics = _load(dated)
            self.assertEqual(teams, [])
            self.assertEqual(rows, [])
            self.assertEqual(evidence, [])
            self.assertEqual(len(diagnostics["rejected"]), 1)
            entry = diagnostics["rejected"][0]
            self.assertEqual(entry["code"], "conflicting_archive_game_date")
            self.assertEqual(entry["game"], game)
            self.assertEqual(entry["partitions"],
                             ["player_game_logs", "team_game_logs"])
            self.assertEqual(entry["dates"], ["2026-12-01", "2026-12-02"])
            self.assertEqual(diagnostics["blockedGames"], [game])


class ArchiveGameDateConflictTest(unittest.TestCase):
    def _date_conflict_fixture(self, directory, *, order="dec1_first",
                               first_day=date(2026, 12, 1),
                               second_day=date(2026, 12, 2), with_events=True):
        game, other = "0022600001", "0022600002"
        first = _player_row(game, "p1", "1", "2", first_day, pts=2, fgm=1,
                            fga=1, oreb=1)
        second = _player_row(game, "p2", "2", "1", second_day, minutes=43.0)
        unaffected = _standard_game(other, first_day)
        players = ([first, second] if order == "dec1_first" else [second, first])
        players.extend(unaffected["players"])
        teams = _team_pair(game, first_day) + unaffected["teams"]
        events = list(unaffected["events"])
        rotations = list(unaffected["rotations"])
        if with_events:
            events = _events(game) + events
            rotations = _rotations(game, players=("p1", "p2")) + rotations
        status = [{"game_id": game, "player_id": "p3", "team_id": "1",
                   "played": False, "starter": False, "status": "Out",
                   "reason": "Injury", "in_box_score": True}]
        return _write_tables(directory, SEASON, {
            "player_game_logs": players, "team_game_logs": teams,
            "game_events": events, "game_rotations": rotations,
            "player_game_status": status})

    def test_game_date_conflict_withholds_game_evidence_both_orders(self):
        results = {}
        with TemporaryDirectory() as tmp:
            for order in ("dec1_first", "dec2_first"):
                directory = self._date_conflict_fixture(Path(tmp) / order,
                                                        order=order)
                rows, _injuries, teams, evidence, diagnostics = _load(directory)
                results[order] = {
                    "players": [(r["game"], r["player"], r["date"]) for r in rows],
                    "teams": [(r["game"], r["team"], r["date"]) for r in teams],
                    "evidence": [(e["game"], e["date"]) for e in evidence],
                    "diagnostics": _rejected_view(diagnostics),
                }
        self.assertEqual(_canonical(results["dec1_first"]["diagnostics"]),
                         _canonical(results["dec2_first"]["diagnostics"]))
        rejected = results["dec1_first"]["diagnostics"]["rejected"]
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry["code"], "conflicting_archive_game_date")
        self.assertEqual(entry["game"], "0022600001")
        self.assertEqual(entry["partition"], "player_game_logs")
        self.assertEqual(entry["partitions"],
                         ["player_game_logs", "team_game_logs"])
        self.assertEqual(entry["dates"], ["2026-12-01", "2026-12-02"])
        self.assertEqual(entry["playerDates"], ["2026-12-01", "2026-12-02"])
        self.assertEqual(entry["teamDates"], ["2026-12-01"])
        self.assertEqual(results["dec1_first"]["diagnostics"]["blockedGames"],
                         ["0022600001"])
        unaffected_players = sorted(
            ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10"))
        for order in ("dec1_first", "dec2_first"):
            self.assertEqual(results[order]["players"], [
                ("0022600002", player, "2026-12-01")
                for player in unaffected_players])
            self.assertEqual([item[:2] for item in results[order]["teams"]],
                             [("0022600002", "1"), ("0022600002", "2")])
            self.assertEqual(results[order]["evidence"],
                             [("0022600002", "2026-12-01")])

    def test_game_date_conflict_straddling_cutoff_is_not_hidden(self):
        cutoff = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
        results = {}
        with TemporaryDirectory() as tmp:
            for order in ("dec1_first", "dec2_first"):
                directory = self._date_conflict_fixture(
                    Path(tmp) / order, order=order,
                    first_day=date(2026, 12, 2),
                    second_day=date(2026, 12, 4), with_events=False)
                rows, _injuries, teams, evidence, diagnostics = _load(
                    directory, cutoff=cutoff)
                results[order] = {
                    "players": [(r["game"], r["player"], r["date"]) for r in rows],
                    "teams": [(r["game"], r["team"]) for r in teams],
                    "evidence": [(e["game"], e["date"]) for e in evidence],
                    "diagnostics": _rejected_view(diagnostics),
                }
        self.assertEqual(_canonical(results["dec1_first"]["diagnostics"]),
                         _canonical(results["dec2_first"]["diagnostics"]))
        entry = results["dec1_first"]["diagnostics"]["rejected"][0]
        self.assertEqual(entry["code"], "conflicting_archive_game_date")
        self.assertEqual(entry["dates"], ["2026-12-02", "2026-12-04"])
        self.assertEqual(results["dec1_first"]["diagnostics"]["blockedGames"],
                         ["0022600001"])
        unaffected_players = sorted(
            ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10"))
        for order in ("dec1_first", "dec2_first"):
            self.assertEqual(results[order]["players"], [
                ("0022600002", player, "2026-12-02")
                for player in unaffected_players])
            self.assertEqual([team for _game, team in results[order]["teams"]],
                             ["1", "2"])
            self.assertTrue(all(game == "0022600002"
                                for game, _date in results[order]["evidence"]))
            self.assertTrue(all(date == "2026-12-02"
                                for _game, date in results[order]["evidence"]))


class ArchiveImportServiceIntegrationTest(unittest.TestCase):
    def _import(self, db, archive, now):
        reports, states = service._import_archive(
            db, (SEASON,), now, archive, False, set())
        db.commit()
        return reports, states

    def _write_games(self, archive, games):
        players, teams, events, rotations, status = [], [], [], [], []
        for game, spec in games.items():
            players.extend(spec["players"])
            teams.extend(spec["teams"])
            events.extend(spec.get("events", []))
            rotations.extend(spec.get("rotations", []))
            status.extend(spec.get("status", []))
        return _write_tables(archive, SEASON, {
            "player_game_logs": players, "team_game_logs": teams,
            "game_events": events, "game_rotations": rotations,
            "player_game_status": status})

    def test_player_conflict_partial_import_preserves_prior_evidence(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        prior_games = {"0022600001": _standard_game(game, day),
                       "0022600002": _standard_game(other, day)}
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", prior_games)
            db = service.connect(tmp / "player-conflict.db")
            try:
                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                t2 = datetime(2026, 12, 2, 12, 10, tzinfo=timezone.utc)
                _, states = self._import(db, archive, t1)
                self.assertEqual(states[0]["status"], "ok")
                prior_body = db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0]
                prior_known_from = db.execute(
                    "SELECT known_from FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0]
                prior_revisions = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game=? AND player='p1'", (game,)).fetchone()[0]
                prior_coverage = final_coverage.load_coverage(db, game)
                self.assertEqual(prior_coverage["coverage_status"], "complete")
                self.assertEqual(service.unpack(prior_body)["ast"], 0)
                prior_closing = db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0]

                conflict = copy.deepcopy(prior_games)
                first = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                    fga=1, oreb=1, ast=0)
                second = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                     fga=1, oreb=1, ast=7)
                conflict[game]["players"] = [first, second] + \
                    conflict[game]["players"][1:]
                self._write_games(archive, conflict)
                _, states = self._import(db, archive, t2)
                self.assertEqual(states[0]["status"], "partial")
                self.assertEqual(states[0]["diagnostics"]["blockedGames"], [game])
                self.assertEqual(states[0]["diagnostics"]["rejected"][0]["code"],
                                 "conflicting_archive_player_rows")

                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "partial")
                self.assertTrue(state["retry_pending"])
                self.assertEqual(
                    state["metadata"]["diagnostics"]["rejected"][0]["player"], "p1")
                audit = service.import_integrity_audit(db)
                unit_state = next(item for item in audit["state"]
                                  if item["unit_id"] == "archive:2027")
                self.assertEqual(unit_state["status"], "partial")
                self.assertIn("diagnostics", unit_state["metadata"])

                observation = final_coverage.load_observation(db, "archive:2027")
                self.assertEqual(observation["status"], "partial")
                details = json.loads(observation["details"])
                self.assertEqual(details["blockedGames"], [game])
                self.assertEqual(details["rejected"][0]["partition"],
                                 "player_game_logs")
                self.assertEqual(details["rejected"][0]["fields"], ["ast"])
                final_audit = service.final_coverage_audit(db)
                self.assertGreaterEqual(
                    final_audit["observations"]["byStatus"].get("partial", 0), 1)

                # Previously accepted evidence and coverage are untouched.
                self.assertEqual(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0], prior_body)
                self.assertEqual(db.execute(
                    "SELECT known_from FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0], prior_known_from)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game=? AND player='p1'", (game,)).fetchone()[0],
                    prior_revisions)
                self.assertEqual(final_coverage.load_coverage(db, game),
                                 prior_coverage)
                self.assertEqual(final_coverage.load_coverage(
                    db, other)["coverage_status"], "complete")
                self.assertEqual(db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0], prior_closing)
            finally:
                db.close()

    def test_conflict_fresh_import_withholds_disputed_game_but_imports_unrelated(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        games = {"0022600001": _standard_game(game, day),
                 "0022600002": _standard_game(other, day)}
        first = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                            oreb=1, ast=0)
        second = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                             oreb=1, ast=7)
        games[game]["players"] = [first, second] + games[game]["players"][1:]
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", games)
            db = service.connect(tmp / "fresh-conflict.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = self._import(db, archive, now)
                self.assertEqual(states[0]["status"], "partial")
                self.assertEqual(states[0]["rows"], 19)
                self.assertEqual(states[0]["diagnostics"]["blockedGames"], [game])
                self.assertIsNone(final_coverage.load_coverage(db, game))
                other_cov = final_coverage.load_coverage(db, other)
                self.assertEqual(other_cov["coverage_status"], "complete")
                self.assertEqual(other_cov["verified_final"], 1)
                players = sorted(
                    player for (player,) in db.execute(
                        "SELECT player FROM appearances WHERE game=?", (game,)))
                self.assertEqual(players, sorted(
                    ("p2", "p3", "p4", "p5", "p6",
                     "p7", "p8", "p9", "p10")))
                self.assertEqual(sorted(
                    player for (player,) in db.execute(
                        "SELECT player FROM appearances WHERE game=?", (other,))),
                    sorted(("p1", "p2", "p3", "p4", "p5",
                            "p6", "p7", "p8", "p9", "p10")))
                closing_games = [row[0] for row in db.execute(
                    "SELECT game FROM closing_evidence")]
                self.assertNotIn(game, closing_games)
                self.assertIn(other, closing_games)
                observation = final_coverage.load_observation(db, "archive:2027")
                self.assertEqual(observation["status"], "partial")
                self.assertEqual(json.loads(observation["details"])["blockedGames"],
                                 [game])
                self.assertFalse(final_coverage.archive_source_settled(
                    db, str(SEASON)))
            finally:
                db.close()

    def test_team_conflict_service_preserves_prior_and_partial_policy(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        prior_games = {"0022600001": _standard_game(game, day),
                       "0022600002": _standard_game(other, day)}
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", prior_games)
            db = service.connect(tmp / "team-conflict.db")
            try:
                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                t2 = datetime(2026, 12, 2, 12, 10, tzinfo=timezone.utc)
                _, states = self._import(db, archive, t1)
                self.assertEqual(states[0]["status"], "ok")
                prior_team_bodies = {
                    team: db.execute(
                        "SELECT body FROM team_games WHERE game=? AND team=?",
                        (game, team)).fetchone()[0]
                    for team in ("1", "2")}
                prior_team_revisions = db.execute(
                    "SELECT COUNT(*) FROM team_game_revisions WHERE game=?",
                    (game,)).fetchone()[0]
                prior_coverage = final_coverage.load_coverage(db, game)

                conflict = copy.deepcopy(prior_games)
                conflict[game]["teams"] = [
                    _team_row(game, "1", "2", day, pace=100.0, tov=10.0),
                    _team_row(game, "1", "2", day, pace=90.0, tov=20.0),
                    _team_row(game, "2", "1", day, pace=100.0, tov=10.0,
                              off=108.0, dfn=110.0),
                ]
                self._write_games(archive, conflict)
                _, states = self._import(db, archive, t2)
                self.assertEqual(states[0]["status"], "partial")
                rejected = states[0]["diagnostics"]["rejected"]
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected[0]["code"],
                                 "conflicting_archive_team_rows")
                self.assertEqual(rejected[0]["partition"], "team_game_logs")
                self.assertEqual(rejected[0]["team"], "1")
                self.assertEqual(rejected[0]["fields"], ["pace", "tov"])
                self.assertEqual(states[0]["diagnostics"]["blockedGames"], [game])
                for team in ("1", "2"):
                    self.assertEqual(db.execute(
                        "SELECT body FROM team_games WHERE game=? AND team=?",
                        (game, team)).fetchone()[0],
                        prior_team_bodies[team])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_game_revisions WHERE game=?",
                    (game,)).fetchone()[0], prior_team_revisions)
                self.assertEqual(final_coverage.load_coverage(db, game),
                                 prior_coverage)
                self.assertEqual(final_coverage.load_coverage(
                    db, other)["coverage_status"], "complete")
                observation = final_coverage.load_observation(db, "archive:2027")
                self.assertEqual(observation["status"], "partial")
                details = json.loads(observation["details"])
                self.assertEqual(details["rejected"][0]["partition"],
                                 "team_game_logs")
                self.assertEqual(details["blockedGames"], [game])
            finally:
                db.close()

    def test_team_conflict_fresh_import_withholds_pair_and_certification(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        games = {"0022600001": _standard_game(game, day),
                 "0022600002": _standard_game(other, day)}
        games[game]["teams"] = [
            _team_row(game, "1", "2", day, pace=100.0, tov=10.0),
            _team_row(game, "1", "2", day, pace=90.0, tov=20.0),
            _team_row(game, "2", "1", day, pace=100.0, tov=10.0,
                      off=108.0, dfn=110.0),
        ]
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", games)
            db = service.connect(tmp / "team-fresh.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = self._import(db, archive, now)
                self.assertEqual(states[0]["status"], "partial")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games WHERE game=?",
                    (game,)).fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games WHERE game=?",
                    (other,)).fetchone()[0], 2)
                self.assertIsNone(final_coverage.load_coverage(db, game))
                self.assertEqual(final_coverage.load_coverage(
                    db, other)["coverage_status"], "complete")
                self.assertEqual(json.loads(final_coverage.load_observation(
                    db, "archive:2027")["details"])["blockedGames"], [game])
            finally:
                db.close()

    def test_game_date_conflict_service_withholds_all_game_evidence(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        unaffected = _standard_game(other, day)
        status = [{"game_id": game, "player_id": "p3", "team_id": "1",
                   "played": False, "starter": False, "status": "Out",
                   "reason": "Injury", "in_box_score": True}]
        games = {
            game: {
                "players": [
                    _player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                fga=1, oreb=1),
                    _player_row(game, "p2", "2", "1", date(2026, 12, 2),
                                minutes=43.0)],
                "teams": _team_pair(game, day),
                "events": _events(game),
                "rotations": _rotations(game, players=("p1", "p2")),
                "status": status,
            },
            other: unaffected,
        }
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", games)
            db = service.connect(tmp / "game-date-conflict.db")
            try:
                now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                _, states = self._import(db, archive, now)
                self.assertEqual(states[0]["status"], "partial")
                rejected = states[0]["diagnostics"]["rejected"]
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected[0]["code"],
                                 "conflicting_archive_game_date")
                self.assertEqual(rejected[0]["game"], game)
                self.assertEqual(rejected[0]["dates"],
                                 ["2026-12-01", "2026-12-02"])
                self.assertEqual(states[0]["diagnostics"]["blockedGames"], [game])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances WHERE game=?",
                    (game,)).fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games WHERE game=?",
                    (game,)).fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0], 0)
                self.assertIsNone(final_coverage.load_coverage(db, game))
                other_rows = db.execute(
                    "SELECT player, date FROM appearances WHERE game=? "
                    "ORDER BY player", (other,)).fetchall()
                self.assertEqual(other_rows, [
                    (player, "2026-12-01") for player in sorted(
                        ("p1", "p2", "p3", "p4", "p5",
                         "p6", "p7", "p8", "p9", "p10"))])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games WHERE game=?",
                    (other,)).fetchone()[0], 2)
                other_cov = final_coverage.load_coverage(db, other)
                self.assertEqual(other_cov["coverage_status"], "complete")
                self.assertEqual(other_cov["date"], "2026-12-01")
                other_closing = db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (other,)).fetchone()
                self.assertIsNotNone(other_closing)
                self.assertEqual(service.unpack(other_closing[0])["date"],
                                 "2026-12-01")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances "
                    "WHERE player='p3' AND game=?", (game,)
                ).fetchone()[0], 0)
            finally:
                db.close()


class ArchiveRevisionCanonicalizationTest(unittest.TestCase):
    def _player_dict(self, game, player, ast=0):
        row = {field: 0 for field in BOX_FIELDS}
        row.update(game=game, player=player, team="1", opponent="2",
                   date="2026-12-01", min=48.0, ast=ast, status="played",
                   statusSource="player_game_logs", statusRaw="played",
                   statusCanonical="played", statusDocumented=True, tf=0, ff=0)
        return row

    def _team_dict(self, game, team, pace=100.0):
        return {"game": game, "date": "2026-12-01", "team": team,
                "pace": pace, "off_rating": 110.0, "def_rating": 108.0,
                "opp_tov_per100": 12.0, "opp_misses_per100": 25.0,
                "opp_fta_per100": 10.0}

    def test_archive_source_revision_permutations_dedup_and_nested_order(self):
        rows = [self._player_dict("0022600002", "p2"),
                self._player_dict("0022600001", "p1", ast=3)]
        teams = [self._team_dict("0022600002", "2"),
                 self._team_dict("0022600001", "1")]
        closing = [
            {"game": "0022600002", "status": "incomplete",
             "timeline": [{"t": 1, "x": 2}, {"t": 2, "x": 3}]},
            {"game": "0022600001", "status": "reconciled",
             "timeline": [{"t": 1, "x": 2}, {"t": 2, "x": 3}]},
        ]
        base = final_coverage.archive_source_revision(
            SEASON, rows, teams, closing)
        self.assertTrue(base[1].startswith(f"archive:{SEASON}:"))
        permuted = final_coverage.archive_source_revision(
            SEASON, list(reversed(rows)), list(reversed(teams)),
            list(reversed(closing)))
        self.assertEqual(permuted, base)
        deduplicated = final_coverage.archive_source_revision(
            SEASON, [rows[0], rows[0], rows[1]],
            teams + [copy.deepcopy(teams[0])],
            closing + [copy.deepcopy(closing[1])])
        self.assertEqual(deduplicated, base)
        changed_rows = copy.deepcopy(rows)
        changed_rows[1]["ast"] = 7
        self.assertNotEqual(final_coverage.archive_source_revision(
            SEASON, changed_rows, teams, closing), base)
        changed_team = copy.deepcopy(teams)
        changed_team[0]["pace"] = 99.0
        self.assertNotEqual(final_coverage.archive_source_revision(
            SEASON, rows, changed_team, closing), base)
        changed_closing = copy.deepcopy(closing)
        changed_closing[0]["status"] = "reconciled"
        self.assertNotEqual(final_coverage.archive_source_revision(
            SEASON, rows, teams, changed_closing), base)
        reobserved = copy.deepcopy(closing)
        reobserved[0]["observedAt"] = "2026-12-09T12:00:00+00:00"
        reobserved[0]["availableFrom"] = "2026-12-09T12:00:00+00:00"
        self.assertEqual(final_coverage.archive_source_revision(
            SEASON, rows, teams, reobserved), base)
        reordered_nested = copy.deepcopy(closing)
        reordered_nested[0]["timeline"] = [{"x": 2, "t": 1}, {"x": 3, "t": 2}]
        self.assertEqual(final_coverage.archive_source_revision(
            SEASON, rows, teams, reordered_nested), base)
        reversed_nested = copy.deepcopy(closing)
        reversed_nested[0]["timeline"] = [{"t": 2, "x": 3}, {"t": 1, "x": 2}]
        self.assertNotEqual(final_coverage.archive_source_revision(
            SEASON, rows, teams, reversed_nested), base)

    def test_archive_source_revision_from_load_duplicates_and_changed_value(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        p1 = _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                         oreb=1, ast=0)
        p2 = _player_row(game, "p2", "2", "1", day, minutes=43.0)
        teams = _team_pair(game, day)
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            single = self._write(tmp / "single", [p1, p2], teams)
            duplicate = self._write(tmp / "dup", [p1, copy.deepcopy(p1), p2],
                                    teams)
            reversed_rows = self._write(tmp / "rev", [p2, p1], list(reversed(teams)))
            changed = self._write(tmp / "changed", [
                _player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                            oreb=1, ast=7), p2], teams)
            base_rows, _inj, base_teams, base_ev, _diag = _load(single)
            reference = final_coverage.archive_source_revision(
                SEASON, base_rows, base_teams, base_ev)
            for directory in (duplicate, reversed_rows):
                rows, _inj, loaded_teams, evidence, diagnostics = _load(directory)
                self.assertEqual(diagnostics["rejected"], [])
                self.assertEqual(final_coverage.archive_source_revision(
                    SEASON, rows, loaded_teams, evidence), reference)
            rows, _inj, loaded_teams, evidence, _diag = _load(changed)
            self.assertNotEqual(final_coverage.archive_source_revision(
                SEASON, rows, loaded_teams, evidence), reference)

    def _write(self, directory, players, teams):
        return _write_tables(directory, SEASON, {
            "player_game_logs": players, "team_game_logs": teams})

    def test_observation_stable_across_next_day_permutation(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        standard = _standard_game(game, day)
        players = standard["players"]
        p1 = next(row for row in players if row["player_id"] == "p1")
        p2 = next(row for row in players if row["player_id"] == "p2")
        teams = standard["teams"]
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = _write_tables(tmp / "archive", SEASON, {
                "player_game_logs": players, "team_game_logs": teams,
                "game_events": standard["events"],
                "game_rotations": standard["rotations"]})
            db = service.connect(tmp / "stable.db")
            try:
                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                t2 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
                t3 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                _, states = service._import_archive(
                    db, (SEASON,), t1, archive, False, set())
                db.commit()
                self.assertEqual(states[0]["status"], "ok")
                first = final_coverage.load_observation(db, "archive:2027")
                first_coverage = final_coverage.load_coverage(db, game)
                first_provider = states[0]["providerFiles"]["player_game_logs"]
                self.assertGreater(first_provider["bytes"], 0)

                # Next day: same logical rows with reversed Parquet order.
                _write_tables(tmp / "archive", SEASON, {
                    "player_game_logs": list(reversed(players)),
                    "team_game_logs": list(reversed(teams)),
                    "game_events": standard["events"],
                    "game_rotations": standard["rotations"]})
                _, states2 = service._import_archive(
                    db, (SEASON,), t2, archive, False, set())
                db.commit()
                self.assertEqual(states2[0]["status"], "ok")
                second = final_coverage.load_observation(db, "archive:2027")
                second_coverage = final_coverage.load_coverage(db, game)
                for field in ("source_revision", "last_success_revision",
                              "known_from", "last_success_known_from",
                              "payload_hash"):
                    self.assertEqual(second[field], first[field], field)
                self.assertEqual(second["observed_at"], t2.isoformat())
                self.assertEqual(second_coverage["final_revision"],
                                 first_coverage["final_revision"])
                self.assertEqual(second_coverage["final_known_from"],
                                 first_coverage["final_known_from"])
                self.assertEqual(states2[0]["sourceRevision"],
                                 states[0]["sourceRevision"])
                second_provider = states2[0]["providerFiles"]["player_game_logs"]
                self.assertNotEqual(second_provider["sha256"],
                                    first_provider["sha256"])
                provider = sources.archive_provider_fingerprint(
                    _archive_paths(archive, SEASON))
                self.assertEqual(provider["player_game_logs"]["sha256"],
                                 second_provider["sha256"])

                # Next day: an equivalent repeated row adds no logical revision.
                _write_tables(tmp / "archive", SEASON, {
                    "player_game_logs": list(reversed(players))
                    + [copy.deepcopy(p1)],
                    "team_game_logs": teams,
                    "game_events": standard["events"],
                    "game_rotations": standard["rotations"]})
                _, states3 = service._import_archive(
                    db, (SEASON,), t3, archive, False, set())
                db.commit()
                self.assertEqual(states3[0]["status"], "ok")
                self.assertNotIn("diagnostics", states3[0])
                third = final_coverage.load_observation(db, "archive:2027")
                for field in ("source_revision", "last_success_revision",
                              "known_from", "last_success_known_from",
                              "payload_hash"):
                    self.assertEqual(third[field], first[field], field)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0], 0)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
