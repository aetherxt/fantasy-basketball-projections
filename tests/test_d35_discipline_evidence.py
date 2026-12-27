"""D35 acceptance tests: complete discipline evidence and period validation."""
from __future__ import annotations

import copy
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

from fantasy_projections import closing, service, sources


GAME = "0022600001"
DAY = "2026-12-01"
NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
LATER = datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc)
NAMES = {"p1": "Player One", "p2": "Player Two"}

EVENT_COMMON = {
    "game_id": GAME, "home_team_id": "1", "away_team_id": "2",
    "matches_box_score": True, "description": "", "sub_type": None,
    "shot_value": None, "is_field_goal": False, "shot_result": None,
    "pts": 0, "person_id": None, "team_id": None, "actor_team_id": None,
}


def _box_row(player, team, opponent, **stats):
    base = {"tov": 0, "pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
            "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0, "stl": 0,
            "blk": 0, "pf": 0}
    base.update(stats)
    return {"game_id": GAME, "player_id": player, "team_id": team,
            "game_date": date.fromisoformat(DAY), "opp_team_id": opponent,
            "min": 48.0 if player == "p1" else 43.0, **base}


def _complete_box(*, p1_stats=None):
    """A coordinated five-plus-player, 240-minute-per-team box."""
    zero = {"pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
            "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
            "stl": 0, "blk": 0, "tov": 0, "pf": 0}
    rows = [_box_row("p1", "1", "2", **(p1_stats or {}))]
    rows.extend(_box_row(player, "1", "2", min=48.0, **zero)
                for player in ("p3", "p4", "p5", "p6"))
    rows.append(_box_row("p2", "2", "1", **zero))
    rows.extend(_box_row(player, "2", "1", min=48.0, **zero)
                for player in ("p7", "p8", "p9", "p10"))
    rows.append(_box_row("p11", "2", "1", min=5.0, **zero))
    return rows


def _event(action_id, period, time, action_type, **overrides):
    row = {**EVENT_COMMON, "action_id": action_id,
           "action_number": action_id, "period": period, "time": time,
           "home_score": 0, "away_score": 0, "action_type": action_type}
    row.update(overrides)
    return row


def _complete_events(*extra_events):
    base = [
        _event(1, 1, 0.0, "period"),
        _event(2, 2, 720.0, "period"),
        _event(3, 3, 1440.0, "period"),
        _event(4, 4, 2160.0, "period"),
        _event(5, 4, 2600.0, "Made Shot", person_id="p1",
               description="Player One Made Shot", shot_value=2,
               is_field_goal=True, shot_result="Made", pts=2, home_score=2),
        _event(6, 4, 2880.0, "period", home_score=2),
    ]
    rows = base + list(extra_events)
    rows.sort(key=lambda row: (float(row["time"]),
                               row.get("action_id") if isinstance(
                                   row.get("action_id"), int) else 999))
    for index, row in enumerate(rows, 1):
        row["action_id"] = index
        row["action_number"] = index
    return rows


def _foul(action_id, *, subtype="Flagrant 1", person="p1", team="1",
           period=2, time=800.0, description="Flagrant Foul",
           actor_team=None, **overrides):
    return _event(
        action_id, period, time, "Foul", sub_type=subtype,
        description=description, person_id=person, team_id=team,
        actor_team_id=actor_team, **overrides)


def _write_fixture(directory, events, *, box=None, drop_columns=(),
                   team_logs=True, rotations=True, period_values=None,
                   period_arrow_type=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    box_rows = box or [
        _box_row("p1", "1", "2", pts=2, fgm=1, fga=1),
        _box_row("p2", "2", "1"),
    ]
    pq.write_table(pa.Table.from_pylist(box_rows),
                   directory / "fantasy-player_game_logs-2027.parquet")
    table = pa.Table.from_pylist(events)
    if period_values is not None:
        index = table.column_names.index("period")
        table = table.set_column(
            index, "period",
            pa.array(period_values,
                     type=period_arrow_type or pa.int64()))
    if drop_columns:
        keep = [name for name in table.column_names
                if name not in set(drop_columns)]
        table = table.select(keep)
    pq.write_table(table,
                   directory / "fantasy-game_events-2027.parquet")
    if rotations:
        rotation_rows = [
            {"game_id": GAME, "player_id": "p1", "in_time": 0.0,
             "out_time": 2880.0, "matches_box_score": True},
            {"game_id": GAME, "player_id": "p2", "in_time": 0.0,
             "out_time": 2580.0, "matches_box_score": True},
        ]
        pq.write_table(pa.Table.from_pylist(rotation_rows),
                       directory / "fantasy-game_rotations-2027.parquet")
    if team_logs:
        team_rows = []
        for team, opponent, off, dfn in (("1", "2", 110.0, 108.0),
                                          ("2", "1", 108.0, 110.0)):
            team_rows.append({
                "game_id": GAME, "team_id": team, "opp_team_id": opponent,
                "game_date": date.fromisoformat(DAY), "pace": 100.0,
                "off_rating": off, "def_rating": dfn, "poss": 100.0,
                "fga": 45.0, "fgm": 20.0, "fta": 10.0, "tov": 12.0,
            })
        pq.write_table(pa.Table.from_pylist(team_rows),
                       directory / "fantasy-team_game_logs-2027.parquet")
    return directory


def _paths(directory):
    directory = Path(directory)
    return {table: directory / f"fantasy-{table}-2027.parquet"
            for table in sources.TABLES
            if (directory / f"fantasy-{table}-2027.parquet").is_file()}


def _load(directory, now=NOW):
    with mock.patch.object(sources, "player_directory", return_value=NAMES):
        return sources.load_archive(_paths(directory), now, set(),
                                    return_evidence=True)


def _by_player(rows):
    return {row["player"]: row for row in rows}


class DisciplineEvidenceTest(unittest.TestCase):
    def test_incomplete_timeout_feed_cannot_certify_discipline_zeros(self):
        timeout = [{
            **_event(1, 1, 60.0, "Timeout", description="Timeout"),
        }]
        box = [_box_row("p1", "1", "2"), _box_row("p2", "2", "1")]
        with TemporaryDirectory() as tmp:
            directory = _write_fixture(Path(tmp) / "timeout", timeout,
                                       box=box, rotations=False,
                                       team_logs=False)
            rows, _, _, evidence = _load(directory)
        players = _by_player(rows)
        self.assertEqual(set(players), {"p1", "p2"})
        for player in ("p1", "p2"):
            row = players[player]
            self.assertIs(row["disciplineVerified"], False)
            self.assertEqual((row["tf"], row["ff"]), (0, 0))
            self.assertEqual(row["min"], 48.0 if player == "p1" else 43.0)
            self.assertTrue(row["disciplineReason"])
            self.assertIn("missing_period_4",
                          row["disciplineEvidence"]["feedReasons"])
            self.assertTrue(row["disciplineEvidence"]["boxEvidenceRetained"])
        self.assertEqual(evidence[0]["game"], GAME)

    def test_complete_feed_verifies_zero_and_player_foul_counts(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            empty_dir = _write_fixture(tmp / "zero", _complete_events())
            rows, _, _, evidence = _load(empty_dir)
            players = _by_player(rows)
            for player in ("p1", "p2"):
                self.assertIs(players[player]["disciplineVerified"], True)
                self.assertEqual(
                    (players[player]["tf"], players[player]["ff"]), (0, 0))
                self.assertEqual(
                    players[player]["disciplineEvidence"]["status"], "verified")
            self.assertEqual(evidence[0]["status"], "reconciled")

            flagrant_dir = _write_fixture(
                tmp / "flagrant", _complete_events(_foul(99)))
            rows, _, _, _ = _load(flagrant_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], True)
            self.assertEqual((p1["tf"], p1["ff"]), (0, 1))

            technical_dir = _write_fixture(
                tmp / "technical",
                _complete_events(_foul(
                    99, subtype="Technical", description="T.FOUL")))
            rows, _, _, _ = _load(technical_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], True)
            self.assertEqual((p1["tf"], p1["ff"]), (1, 0))

    def test_missing_event_schema_keeps_box_and_independent_features(self):
        with TemporaryDirectory() as tmp:
            directory = _write_fixture(
                Path(tmp) / "missing_schema", _complete_events(),
                drop_columns=("sub_type",))
            rows, _, _, evidence = _load(directory)
        for row in rows:
            self.assertIs(row["disciplineVerified"], False)
            self.assertEqual(row["disciplineReason"], "missing_event_schema")
            self.assertIn("sub_type",
                          row["disciplineEvidence"]["missingColumns"])
            self.assertTrue(row["disciplineEvidence"]["boxEvidenceRetained"])
            self.assertEqual(row["min"], 48.0 if row["player"] == "p1" else 43.0)
            self.assertIn("quarter", row)
            self.assertIn("periodCounts", row)
            self.assertIn("closing", row)
            self.assertEqual(row["periodEvidence"]["quarter"]["status"],
                             "verified")
            self.assertEqual(row["periodEvidence"]["periodCounts"]["status"],
                             "verified")
        self.assertEqual(evidence[0]["status"], "reconciled")

    def test_ambiguous_double_and_team_technicals_are_unverified(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            double_dir = _write_fixture(
                tmp / "double",
                _complete_events(_foul(
                    99, subtype="Double Technical", description="Double T")))
            rows, _, _, _ = _load(double_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], False)
            self.assertEqual((p1["tf"], p1["ff"]), (0, 0))
            self.assertIn("ambiguous_technical_foul",
                          p1["disciplineEvidence"]["attributionReasons"])

            team_dir = _write_fixture(
                tmp / "team_technical",
                _complete_events(_foul(
                    99, subtype="Technical", description="T.FOUL",
                    person=None, team="1")))
            rows, _, _, _ = _load(team_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], False)
            self.assertEqual((p1["tf"], p1["ff"]), (0, 0))
            self.assertIn("missing_actor_attribution",
                          p1["disciplineEvidence"]["attributionReasons"])

            plain_dir = _write_fixture(
                tmp / "plain_technical",
                _complete_events(_foul(
                    99, subtype="Technical", description="Technical Foul")))
            rows, _, _, _ = _load(plain_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], False)
            self.assertEqual((p1["tf"], p1["ff"]), (0, 0))
            self.assertIn("ambiguous_technical_foul",
                          p1["disciplineEvidence"]["attributionReasons"])

    def test_duplicate_action_delivery_counts_once_and_conflicts_withhold(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = _complete_events(_foul(99))
            foul = next(row for row in base if row["action_type"] == "Foul")
            duplicate = [dict(row) for row in base] + [copy.deepcopy(foul)]
            duplicate_dir = _write_fixture(tmp / "duplicate", duplicate)
            rows, _, _, _ = _load(duplicate_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], True)
            self.assertEqual(p1["ff"], 1)
            self.assertEqual(
                p1["disciplineEvidence"]["duplicateEventsIgnored"], 1)

            conflict_a = copy.deepcopy(foul)
            conflict_a["description"] = "Other Flagrant Foul"
            conflict_b = copy.deepcopy(foul)
            conflict_b["sub_type"] = "Flagrant 2"
            conflict_b["description"] = "Flagrant Foul Two"
            outcomes = []
            for label, first, second in (
                    ("a_first", conflict_a, conflict_b),
                    ("b_first", conflict_b, conflict_a)):
                events = [dict(row) for row in base
                          if row["action_type"] != "Foul"]
                events.extend([first, second])
                directory = _write_fixture(tmp / label, events)
                rows, _, _, _ = _load(directory)
                row = _by_player(rows)["p1"]
                outcomes.append((
                    row["disciplineVerified"], row["ff"],
                    row["disciplineEvidence"]["reasons"],
                    row["disciplineEvidence"]["conflictingActionIdentities"]))
            self.assertEqual(outcomes[0], outcomes[1])
            verified, count, reasons, conflicts = outcomes[0]
            self.assertIs(verified, False)
            self.assertEqual(count, 0)
            self.assertEqual(conflicts, 1)
            self.assertIn("conflicting_action_identity", reasons)

    def test_distinct_action_ids_count_distinct_legitimate_fouls(self):
        with TemporaryDirectory() as tmp:
            events = _complete_events(
                _foul(90, time=780.0, description="Flagrant Foul One"),
                _foul(91, time=800.0, description="Flagrant Foul Two"))
            directory = _write_fixture(Path(tmp) / "distinct", events)
            rows, _, _, _ = _load(directory)
        p1 = _by_player(rows)["p1"]
        self.assertIs(p1["disciplineVerified"], True)
        self.assertEqual(p1["ff"], 2)

    def test_event_side_and_actor_team_attribution_semantics(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Matching event-side team and box cross-check.
            matching_dir = _write_fixture(
                tmp / "matching", _complete_events(_foul(99, team="1")))
            rows, _, _, _ = _load(matching_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], True)
            self.assertEqual(p1["ff"], 1)

            # Explicit contradiction: Team 2 action naming Team 1 player.
            mismatch_dir = _write_fixture(
                tmp / "mismatch", _complete_events(_foul(99, team="2")))
            rows, _, _, _ = _load(mismatch_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], False)
            self.assertEqual(p1["ff"], 0)
            self.assertEqual(p1["disciplineReason"],
                             "team_attribution_mismatch")

            # Both event-side and actor-team documented and matching.
            both_dir = _write_fixture(
                tmp / "both",
                _complete_events(_foul(99, team="1", actor_team="1")))
            rows, _, _, _ = _load(both_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], True)
            self.assertEqual(p1["ff"], 1)

            # Actor-team contradiction is distinct from event-side team.
            actor_mismatch_dir = _write_fixture(
                tmp / "actor_mismatch",
                _complete_events(_foul(99, team="1", actor_team="2")))
            rows, _, _, _ = _load(actor_mismatch_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], False)
            self.assertEqual(p1["ff"], 0)
            self.assertEqual(p1["disciplineReason"],
                             "team_attribution_mismatch")

            # Missing event-side team value but independent box-team
            # cross-check is authoritative -> verified.
            no_event_team_dir = _write_fixture(
                tmp / "no_event_team",
                _complete_events(_foul(99, team=None)))
            rows, _, _, _ = _load(no_event_team_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], True)
            self.assertEqual(p1["ff"], 1)

            # Missing actor and no team evidence cross-check -> unverified.
            missing_actor_dir = _write_fixture(
                tmp / "missing_actor",
                _complete_events(_foul(99, person=None, team=None)))
            rows, _, _, _ = _load(missing_actor_dir)
            p1 = _by_player(rows)["p1"]
            self.assertIs(p1["disciplineVerified"], False)
            self.assertEqual(p1["ff"], 0)
            self.assertIn("missing_actor_attribution",
                          p1["disciplineEvidence"]["attributionReasons"])

            # Missing raw box team identity remains a strict source rejection.
            box_missing_team = [
                _box_row("p1", None, "2", pts=2, fgm=1, fga=1),
                _box_row("p2", "2", "1"),
            ]
            bad_box_dir = _write_fixture(
                tmp / "bad_box_team", _complete_events(_foul(99, team="1")),
                box=box_missing_team)
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(bad_box_dir)
            self.assertEqual(raised.exception.code, "invalid_archive_identity")
            self.assertEqual(raised.exception.details.get("field"), "team_id")

            # Valid box identities but no corroborating event team evidence
            # -> attribution remains unverified and no team is invented.
            no_crosscheck_dir = _write_fixture(
                tmp / "no_crosscheck",
                _complete_events(_foul(99, team="1", home_team_id="3",
                                       away_team_id="4")))
            rows, _, _, _ = _load(no_crosscheck_dir)
            p1 = _by_player(rows)["p1"]
            self.assertEqual(p1["team"], "1")
            self.assertIs(p1["disciplineVerified"], False)
            self.assertEqual(p1["ff"], 0)
            self.assertEqual(p1["tf"], 0)
            self.assertIn("missing_team_attribution",
                          p1["disciplineEvidence"]["attributionReasons"])

    def test_archive_to_resolver_keeps_discipline_weighted_provisional(self):
        timeout = [{
            **_event(1, 1, 60.0, "Timeout", description="Timeout"),
        }]
        box = _complete_box()
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            directory = _write_fixture(tmp / "resolver", timeout, box=box,
                                       rotations=False)
            db = service.connect(tmp / "resolver.sqlite3")
            try:
                with mock.patch.object(sources, "player_directory",
                                       return_value=NAMES):
                    _, states = service._import_archive(
                        db, (2027,), NOW, directory, True, set())
                self.assertEqual(states[0]["status"], "ok")
                db.commit()
                from fantasy_projections import replay_origin, result_evidence
                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    (NOW.replace(hour=13)).isoformat(),
                    target_date="2026-12-10", policy="strict",
                    scoring_weights={"pts": 1.0},
                    scoring_provenance="test_explicit",
                    calibration_mode="none", include_team=False,
                    include_role_events=False, include_injuries=False,
                    include_schedule=False)
                row = next(item for item in evidence["histories"]["p1"]
                           if item.get("game") == GAME)
                self.assertIs(row.get("disciplineVerified"), False)
                discipline = result_evidence.classify_result(
                    row, scoring_weights={"pts": 1.0, "tf": -0.5, "ff": -1.0})
                self.assertEqual(discipline["scoring"]["status"],
                                 "provisional_unverified_discipline")
                self.assertIsNone(discipline["scoring"]["authoritativeFpts"])
                self.assertEqual(discipline["scoring"]["provisionalFpts"], 0.0)
                self.assertEqual(discipline["grade"]["availability"],
                                 "provisional_summary_only")
                no_discipline = result_evidence.classify_result(
                    row, scoring_weights={"pts": 1.0})
                self.assertEqual(no_discipline["scoring"]["status"],
                                 "verified_complete")
                self.assertEqual(no_discipline["scoring"]["authoritativeFpts"],
                                 0.0)
            finally:
                db.close()

    def test_period_validation_direct_accumulator_strings_overtime_and_rejects(self):
        acc = closing.ClosingAccumulator()
        for action_id, period, time in ((1, "1", 0.0), (2, 2.0, 720.0),
                                        (3, "3", 1440.0), (4, 4, 2160.0),
                                        (5, 5, 2880.0)):
            acc.add(_event(action_id, period, time, "period"))
        ev = acc.evidence(GAME, date=DAY)
        self.assertEqual(ev["reconciliation"]["periodsSeen"], [1, 2, 3, 4, 5])
        self.assertEqual(ev["overtimePeriods"], [5])
        self.assertNotIn("invalid_period", ev["gameReasons"])

        for value, expected_reason in (
                (4.9, "invalid_period"), (True, "invalid_period"),
                (False, "invalid_period"), (0, "invalid_period"),
                (-1, "invalid_period"), (None, "invalid_period"),
                ("4.9", "invalid_period"), ("abc", "invalid_period"),
                (float("nan"), "invalid_period"),
                (float("inf"), "invalid_period"),
                (21, "unsupported_period")):
            bad = closing.ClosingAccumulator()
            for action_id, period, time in ((1, 1, 0.0), (2, 2, 720.0),
                                            (3, 3, 1440.0)):
                bad.add(_event(action_id, period, time, "period"))
            bad.add(_event(4, value, 2160.0, "period"))
            reasons = bad._game_reasons(bad.games[GAME])
            self.assertIn(expected_reason, reasons, msg=repr(value))
            self.assertIn("missing_period_4", reasons, msg=repr(value))
            self.assertNotIn(4, bad.games[GAME]["periodsSeen"],
                             msg=repr(value))
            integrity = bad.period_integrity_reasons(GAME)
            self.assertIn(expected_reason, integrity)
            self.assertIn("missing_period_4", integrity)

    def test_loader_string_period_does_not_throw_and_verifies_complete_feed(self):
        events = _complete_events()
        for row in events:
            row["period"] = str(row["period"])
        with TemporaryDirectory() as tmp:
            directory = _write_fixture(Path(tmp) / "string", events)
            rows, _, _, evidence = _load(directory)
        self.assertEqual(len(rows), 2)
        self.assertEqual(evidence[0]["status"], "reconciled")
        for row in rows:
            self.assertIs(row["disciplineVerified"], True)
            self.assertIn("quarter", row)
            self.assertEqual(row["periodEvidence"]["quarter"]["status"],
                             "verified")
            self.assertIn("closing", row)

    def test_loader_malformed_periods_reject_features_and_preserve_box(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # A 4.9 event cannot satisfy period 4; periods 1-3 are valid.
            events = [
                _event(1, 1, 0.0, "period"),
                _event(2, 2, 720.0, "period"),
                _event(3, 3, 1440.0, "period"),
                _event(4, 4.9, 2160.0, "period"),
            ]
            box = [_box_row("p1", "1", "2"), _box_row("p2", "2", "1")]
            directory = _write_fixture(tmp / "fractional", events, box=box)
            rows, _, _, evidence = _load(directory)
            players = _by_player(rows)
            for row in rows:
                self.assertEqual(row["min"], 48.0 if row["player"] == "p1" else 43.0)
                self.assertIn("pts", row)
                self.assertNotIn("quarter", row)
                self.assertNotIn("closing", row)
                self.assertIs(row["disciplineVerified"], False)
                self.assertIn("invalid_period",
                              row["disciplineEvidence"]["feedReasons"])
                self.assertIn("missing_period_4",
                              row["disciplineEvidence"]["feedReasons"])
            self.assertIn("invalid_period", evidence[0]["gameReasons"])
            self.assertIn("missing_period_4", evidence[0]["gameReasons"])
            self.assertNotIn(4, evidence[0]["reconciliation"]["periodsSeen"])
            self.assertNotIn("closing", players["p1"])

            # Malformed period values in an otherwise intact game never raise
            # and preserve the box row under the established import policy.
            intact = _complete_events()
            for value, arrow_type in (
                    (True, pa.bool_()), (False, pa.bool_()),
                    (0, pa.int64()), (-1, pa.int64()),
                    (4.9, pa.float64()), (float("nan"), pa.float64()),
                    (float("inf"), pa.float64()),
                    ("4.9", pa.string()), ("abc", pa.string())):
                if arrow_type == pa.bool_():
                    period_values = [value] * len(intact)
                elif arrow_type == pa.string():
                    period_values = [str(value)] + [
                        str(row["period"]) for row in intact[1:]]
                elif arrow_type == pa.float64():
                    period_values = [float(value)] + [
                        float(row["period"]) for row in intact[1:]]
                else:
                    period_values = [value] + [
                        row["period"] for row in intact[1:]]
                bad_dir = _write_fixture(
                    tmp / f"bad_{value}",
                    [dict(row) for row in intact],
                    period_values=period_values,
                    period_arrow_type=arrow_type)
                rows, _, _, evidence = _load(bad_dir)
                self.assertEqual(len(rows), 2, msg=repr(value))
                self.assertEqual(evidence[0]["status"], "rejected",
                                 msg=repr(value))
                for row in rows:
                    self.assertEqual(row["min"],
                                     48.0 if row["player"] == "p1" else 43.0)
                    self.assertNotIn("quarter", row, msg=repr(value))
                    self.assertNotIn("periodCounts", row, msg=repr(value))
                    self.assertIs(row["disciplineVerified"], False,
                                  msg=repr(value))

    def test_refresh_and_historical_closing_callers_both_handle_periods(self):
        string_events = _complete_events()
        for row in string_events:
            row["period"] = str(row["period"])
        fractional_events = _complete_events()
        fractional_events[-1]["period"] = 4.9
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            complete_box = _complete_box(
                p1_stats={"pts": 2, "fgm": 1, "fga": 1})
            string_dir = _write_fixture(
                tmp / "string_caller", string_events, box=complete_box)
            bad_dir = _write_fixture(
                tmp / "bad_caller", fractional_events, box=complete_box)
            for label, directory in (("string", string_dir),
                                     ("bad", bad_dir)):
                db = service.connect(tmp / f"{label}.sqlite3")
                try:
                    with mock.patch.object(sources, "player_directory",
                                           return_value=NAMES):
                        _, states = service._import_archive(
                            db, (2027,), NOW, directory, True, set())
                    self.assertEqual(states[0]["status"], "ok")
                    db.commit()
                    body = service.unpack(db.execute(
                        "SELECT body FROM appearances WHERE game=? AND player='p1'",
                        (GAME,)).fetchone()[0])
                    if label == "string":
                        self.assertEqual(states[0]["closingRows"], 2)
                        self.assertIn("closing", body)
                        self.assertIs(body["disciplineVerified"], True)
                    else:
                        self.assertEqual(states[0]["closingRows"], 0)
                        self.assertNotIn("closing", body)
                        self.assertNotIn("quarter", body)
                        self.assertIs(body["disciplineVerified"], False)
                        self.assertEqual(body["pts"], 2)
                finally:
                    db.close()

            # Historical closing extraction caller on an existing box row.
            db = service.connect(tmp / "historical.sqlite3")
            try:
                old_rows = []
                for row in _load(string_dir)[0]:
                    old = {key: row[key] for key in (
                        "game", "player", "date", "team", "opponent", "min",
                        "status", "statusSource", "statusRaw",
                        "statusCanonical", "statusDocumented", "pts", "fgm",
                        "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                        "ast", "stl", "blk", "tov", "pf", "tf", "ff")}
                    old_rows.append(old)
                service._save_appearances(db, old_rows, "2026-12-02T10:00:00+00:00")
                service._put(db, "archive:2027", {"marker": "existing"})
                db.commit()
                with mock.patch.object(sources, "player_directory",
                                       return_value=NAMES):
                    good = service.backfill_closing_evidence(
                        db, seasons=[2027], archive_dir=string_dir,
                        now=LATER, offline=True)
                    after_good = service.unpack(db.execute(
                        "SELECT body FROM appearances WHERE game=? AND player='p1'",
                        (GAME,)).fetchone()[0])
                    self.assertEqual(good["status"], "ok")
                    self.assertEqual(good["seasons"][0]["status"], "ok")
                    self.assertEqual(
                        good["seasons"][0]["closingEvidenceRows"], 1)
                    self.assertIn("closing", after_good)
                    self.assertEqual(after_good["pts"], 2)

                    bad = service.backfill_closing_evidence(
                        db, seasons=[2027], archive_dir=bad_dir,
                        now=LATER + timedelta(minutes=5), offline=True,
                        replace_closing=True)
                    after_bad = service.unpack(db.execute(
                        "SELECT body FROM appearances WHERE game=? AND player='p1'",
                        (GAME,)).fetchone()[0])
                    self.assertEqual(bad["status"], "ok")
                    self.assertEqual(bad["seasons"][0]["status"], "ok")
                    self.assertEqual(
                        bad["seasons"][0]["closingEvidenceRows"], 1)
                    self.assertNotIn("closing", after_bad)
                    self.assertNotIn("quarter", after_bad)
                    self.assertEqual(after_bad["pts"], 2)
                    self.assertEqual(after_bad["min"], 48.0)
                closing_row = service.unpack(db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (GAME,)).fetchone()[0])
                self.assertEqual(closing_row["status"], "rejected")
                self.assertIn("invalid_period", closing_row["gameReasons"])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
