"""Regression tests for discipline and starters."""
from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import copy
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from . import calibration
from . import closing
from . import closing as closing_model
from . import final_coverage as fc
from . import grading_evidence
from . import model
from . import periods
from . import player_outputs
from . import result_evidence
from . import revision_store
from . import service
from . import sources


# Discipline evidence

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


# Reconcile role period discipline

WEIGHTS = {
    "pts": 0.5, "fgm": 0.0, "fga": -0.2, "fg3m": 0.4, "fg3a": 0.0,
    "ftm": 0.0, "fta": 0.0, "oreb": 0.7, "dreb": 0.5, "ast": 0.75,
    "stl": 1.5, "blk": 1.5, "tov": -0.5, "pf": 0.0, "tf": -0.5, "ff": -1.0,
}
TEAM_A, TEAM_B, TEAM_C, TEAM_D = "teamA", "teamB", "teamC", "teamD"
T1 = "2026-12-02T10:00:00+00:00"
T1B = "2026-12-02T11:00:00+00:00"
T2 = "2026-12-04T10:00:00+00:00"


def _tempdir():
    return TemporaryDirectory(prefix="d35b-")


def _box():
    return {
        "pts": 10, "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 3,
        "ftm": 1, "fta": 2, "oreb": 1, "dreb": 2, "ast": 2, "stl": 1,
        "blk": 0, "tov": 1, "pf": 2,
    }


def _features(*, seconds=None, closing_minutes=5.0):
    seconds = list(seconds or [450.0, 450.0, 450.0, 450.0, 0.0])
    quarter = [
        {"seconds": value,
         "attempts": [5, 3, 2] if index == 3 else [0, 0, 0],
         "makes": [3, 1, 1] if index == 3 else [0, 0, 0]}
        for index, value in enumerate(seconds)
    ]
    counts = {stat: [0, 0, 0, 0, 0] for stat in periods.PERIOD_COUNTS}
    for stat, value in {"ast": 2, "stl": 1, "tov": 1,
                        "oreb": 1, "dreb": 2}.items():
        counts[stat][3] = value
    evidence = {
        "featureVersion": periods.PERIOD_FEATURE_VERSION,
        "source": periods.PERIOD_SOURCE,
        "quarter": {"status": "verified"},
        "periodCounts": {"status": "verified",
                         "stats": list(periods.PERIOD_COUNTS)},
    }
    closing = {
        "featureVersion": closing_model.CLOSING_FEATURE_VERSION,
        "reconciled": True, "minutes": closing_minutes,
        "fg2m": 1, "fg2a": 2, "fg3m": 1, "fg3a": 1, "ftm": 0, "fta": 0,
        "fga": 3, "pts": 5,
    }
    return {"quarter": quarter, "periodCounts": counts,
            "periodEvidence": evidence, "closing": closing}


def _d35_discipline_evidence(verified, reasons=None):
    reasons = [] if verified else list(reasons or ["missing_event_schema"])
    return {
        "version": "discipline-evidence-1",
        "status": "verified" if verified else "unverified",
        "verified": bool(verified),
        "reasons": reasons,
        "feedReasons": list(reasons),
        "attributionReasons": [],
        "eventCount": 12,
        "duplicateEventsIgnored": 0,
        "conflictingActionIdentities": 0,
        "schemaComplete": bool(verified),
        "missingColumns": [],
        "boxEvidenceRetained": True,
    }


def _played_row(*, tf=0, ff=0, team=TEAM_A, opponent=TEAM_B,
                game="g1", player="p1", day="2026-12-01",
                verified=True, evidence=True, features=True, starter=True,
                source="archive_fixture", discipline_reason=None):
    row = {
        "game": game, "player": player, "date": day, "team": team,
        "opponent": opponent, "min": 30.0, "status": "played",
        "statusSource": "player_game_logs", "statusRaw": "played",
        "statusCanonical": "played", "statusDocumented": True,
        **_box(), "tf": tf, "ff": ff,
        "disciplineVerified": bool(verified),
    }
    if starter is not None:
        row["starter"] = starter
    if source is not None:
        row["source"] = source
    if evidence:
        row["disciplineEvidence"] = _d35_discipline_evidence(
            verified, reasons=([discipline_reason] if discipline_reason else None))
        row["disciplineReason"] = (discipline_reason if not verified else None)
    if features:
        row.update(_features())
    return row


def _box_only_row(*, tf=0, ff=0, team=TEAM_A, opponent=TEAM_B,
                  game="g1", player="p1", day="2026-12-01",
                  verified=False, evidence=False, starter=None):
    row = _played_row(tf=tf, ff=ff, team=team, opponent=opponent,
                      game=game, player=player, day=day, verified=verified,
                      evidence=evidence, features=False, starter=starter,
                      source=None)
    row["boxSource"] = "nba_final_box"
    row["statusSource"] = "nba_final_box"
    row["statusRaw"] = "1"
    return row


def _dnp_row(*, team=TEAM_A, opponent=TEAM_B, game="g1", player="p1",
             day="2026-12-01", tf=0, ff=0):
    return {
        "game": game, "player": player, "date": day, "team": team,
        "opponent": opponent, "min": 0.0, "status": "dnp",
        "statusSource": "nba_final_box", "statusRaw": "0",
        "statusCanonical": "dnp", "statusDocumented": True,
        "disciplineVerified": False, "tf": tf, "ff": ff,
    }


def _provenance(known_from=T1, *, current=True, source="archive_fixture",
                revision_id="rev-1", verified=True, known_until=None,
                status="available"):
    return {
        "kind": revision_store.APPEARANCE, "game": "g1", "subject": "p1",
        "status": status, "available": status == revision_store.STATUS_AVAILABLE,
        "current": current, "source": source, "verified": bool(verified),
        "legacyBlank": False, "backdated": False,
        "knownFrom": known_from, "knownFromInstant": known_from,
        "knownUntil": known_until, "knownUntilInstant": known_until,
        "revisionId": revision_id, "bodySha256": "digest-" + revision_id,
    }


def _history_snapshot(issued, *, player="p1", weights=None):
    weights = dict(weights or WEIGHTS)
    return {
        "schemaVersion": 1, "leagueId": "L", "rosterId": "7",
        "issuedAt": issued, "currentWeek": 8, "season": "2026",
        "modelVersion": "m1", "scoringVersion": model.scoring_version(weights),
        "scoringWeights": weights, "scheduleWeeksByDate": {},
        "people": {player: {"id": player, "name": "Test Player",
                            "team": TEAM_A, "nbaTeamId": TEAM_A}},
        "forecasts": {player: []}, "results": {player: []},
        "roster": [{"playerId": player}],
    }


def _official_stats(*, fouls_technical=0):
    return {
        "minutes": "PT30M", "points": 10,
        "fieldGoalsMade": 4, "fieldGoalsAttempted": 8,
        "threePointersMade": 1, "threePointersAttempted": 3,
        "freeThrowsMade": 1, "freeThrowsAttempted": 2,
        "reboundsOffensive": 1, "reboundsDefensive": 2,
        "assists": 2, "steals": 1, "blocks": 0,
        "turnovers": 1, "foulsPersonal": 2,
        "foulsTechnical": fouls_technical,
    }


def _official_zero_stats(minutes="PT42M"):
    return {
        "minutes": minutes, "points": 0,
        "fieldGoalsMade": 0, "fieldGoalsAttempted": 0,
        "threePointersMade": 0, "threePointersAttempted": 0,
        "freeThrowsMade": 0, "freeThrowsAttempted": 0,
        "reboundsOffensive": 0, "reboundsDefensive": 0,
        "assists": 0, "steals": 0, "blocks": 0,
        "turnovers": 0, "foulsPersonal": 0, "foulsTechnical": 0,
    }


def _official_payload(game_id="g1", *, home_team=TEAM_C, away_team=TEAM_D,
                      home_players=None, away_players=None):
    if home_players is None:
        home_players = [{
            "personId": "p1", "played": "1",
            "statistics": _official_stats(),
        }] + [{
            "personId": f"h{index}", "played": "1",
            "statistics": _official_zero_stats(),
        } for index in range(1, 6)]
    if away_players is None:
        away_players = [{
            "personId": "p2", "played": "1",
            "statistics": _official_stats(),
        }] + [{
            "personId": f"a{index}", "played": "1",
            "statistics": _official_zero_stats(),
        } for index in range(1, 6)]
    return {"game": {
        "gameId": game_id, "gameStatus": 3,
        "homeTeam": {"teamId": home_team, "players": home_players},
        "awayTeam": {"teamId": away_team, "players": away_players},
    }}


def _schedule_game(game_id="g1", *, day="2026-12-01",
                   home=TEAM_C, away=TEAM_D):
    return {
        "gameId": game_id, "date": day, "tipoff": f"{day}T23:00:00Z",
        "status": 3, "homeTeamId": home, "awayTeamId": away,
        "home": "H", "away": "A", "postponed": False, "cancelled": False,
        "source": "nba_official_schedule",
    }


class ReconcileDisciplineEvidenceTest(unittest.TestCase):
    def test_verified_discipline_correction_remains_verified(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=True)
        for with_evidence in (True, False):
            with self.subTest(with_evidence=with_evidence):
                incoming = _played_row(
                    tf=1, ff=0, verified=True, evidence=with_evidence,
                    source="archive_correction")
                merged, report = fc.reconcile_row(
                    old, incoming, old_provenance=_provenance(),
                    observed_at=T1B)
                self.assertIs(merged["disciplineVerified"], True)
                self.assertEqual(merged["tf"], 1)
                self.assertEqual(merged["ff"], 0)
                self.assertNotIn("discipline", report["invalidated"])
                self.assertIn("discipline", report["reverified"])
                self.assertEqual(report["discipline"]["status"], "verified")
                self.assertEqual(report["discipline"]["authority"], "incoming")
                self.assertEqual(report["discipline"]["incomingCounts"],
                                 {"tf": 1, "ff": 0})
                if with_evidence:
                    self.assertEqual(
                        merged["disciplineEvidence"]["status"], "verified")
                    self.assertIs(merged["disciplineEvidence"]["verified"], True)

        # Verified correction plus corrected team identity is reverified and
        # still remains authoritative.
        incoming_swapped = _played_row(
            tf=1, ff=0, team=TEAM_C, opponent=TEAM_D, verified=True,
            evidence=True, source="archive_correction")
        merged, report = fc.reconcile_row(
            old, incoming_swapped, old_provenance=_provenance(),
            observed_at=T1B)
        self.assertIs(merged["disciplineVerified"], True)
        self.assertEqual(merged["tf"], 1)
        self.assertEqual(merged["team"], TEAM_C)
        self.assertEqual(merged["opponent"], TEAM_D)
        self.assertIn("source_identity_changed", report["reasons"])
        self.assertIn("discipline", report["reverified"])
        self.assertNotIn("discipline", report["invalidated"])

    def test_unverified_or_ambiguous_changed_discipline_never_inherits(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=True)
        provenance = _provenance()

        # Box-only changed count from an unverified feed.
        merged, report = fc.reconcile_row(
            old, _box_only_row(tf=1, ff=0), old_provenance=provenance,
            observed_at=T1B)
        self.assertIs(merged["disciplineVerified"], False)
        self.assertEqual(merged["tf"], 1)
        self.assertIn("discipline", report["invalidated"])
        self.assertIn("discipline_totals_contradicted", report["reasons"])
        self.assertEqual(report["discipline"]["status"], "unverified")
        self.assertNotIn("disciplineEvidence", merged)
        self.assertNotIn("discipline", report["preserved"])

        # Explicit ambiguous/unverified feed with unchanged counts.
        incoming = _played_row(
            tf=0, ff=0, verified=False, evidence=True,
            discipline_reason="missing_event_schema", features=False)
        merged, report = fc.reconcile_row(
            old, incoming, old_provenance=provenance, observed_at=T1B)
        self.assertIs(merged["disciplineVerified"], False)
        self.assertIn("discipline", report["invalidated"])
        self.assertIn("discipline_correction_unverified", report["reasons"])
        self.assertEqual(
            merged["disciplineEvidence"]["status"], "unverified")

        # Top-level/nested evidence conflicts fail closed in both directions.
        for flag, nested_verified in ((True, False), (False, True)):
            with self.subTest(flag=flag, nested_verified=nested_verified):
                conflict = _played_row(
                    tf=0, ff=0, verified=flag, evidence=False, features=False)
                conflict["disciplineEvidence"] = _d35_discipline_evidence(
                    nested_verified)
                merged, report = fc.reconcile_row(
                    old, conflict, old_provenance=provenance, observed_at=T1B)
                self.assertIs(merged["disciplineVerified"], False)
                self.assertIn("discipline", report["invalidated"])
                self.assertIn("discipline_evidence_conflicting",
                              report["reasons"])
                self.assertEqual(report["discipline"]["status"], "unverified")

    def test_box_only_identical_repeat_retains_verification_with_provenance(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=False,
                          source="archive_fixture")
        incoming = _box_only_row(tf=0, ff=0)
        merged, report = fc.reconcile_row(
            old, incoming,
            old_provenance=_provenance(T1, revision_id="rev-original",
                                       source="archive_fixture"),
            observed_at=T1B)
        for key in ("quarter", "periodCounts", "closing", "starter"):
            self.assertIn(key, merged)
            self.assertEqual(merged[key], old[key])
        self.assertIn("periodEvidence", merged)
        self.assertIs(
            merged["periodEvidence"]["quarter"]["preserved"], True)
        self.assertIs(
            merged["periodEvidence"]["periodCounts"]["preservedStats"]
            is not None, True)
        for group in ("quarter", "periodCounts", "closing", "starter",
                      "discipline"):
            self.assertIn(group, report["preserved"])
        self.assertIs(merged["disciplineVerified"], True)
        evidence = merged["disciplineEvidence"]
        self.assertEqual(evidence["status"], "verified")
        self.assertIs(evidence["verified"], True)
        self.assertIs(evidence["preserved"], True)
        self.assertEqual(evidence["preservedFrom"]["knownFrom"], T1)
        self.assertEqual(evidence["preservedFrom"]["revisionId"],
                         "rev-original")
        self.assertEqual(evidence["preservedFrom"]["source"],
                         "archive_fixture")
        self.assertIs(evidence["preservedFrom"]["verified"], True)
        self.assertEqual(report["discipline"]["authority"], "predecessor")
        self.assertEqual(report["discipline"]["preservedFrom"]["knownFrom"], T1)

        # Re-reconciling the already-merged box-only row is idempotent and
        # keeps pointing at the original verified observation, not the repeat.
        merged_again, report_again = fc.reconcile_row(
            merged, incoming,
            old_provenance=_provenance(T1B, revision_id="rev-repeat"),
            observed_at=T2)
        self.assertEqual(merged_again, merged)
        self.assertEqual(
            merged_again["disciplineEvidence"]["preservedFrom"]["knownFrom"],
            T1)
        self.assertEqual(
            merged_again["disciplineEvidence"]["preservedFrom"]["revisionId"],
            "rev-original")
        self.assertIn("discipline", report_again["preserved"])

        # Existing D35 evidence is retained (with its schema metadata) and only
        # gains explicit preservation provenance.
        old_d35 = _played_row(tf=0, ff=0, verified=True, evidence=True)
        merged_d35, _ = fc.reconcile_row(
            old_d35, incoming,
            old_provenance=_provenance(T1, revision_id="rev-d35",
                                       source="archive_fixture"),
            observed_at=T1B)
        self.assertEqual(merged_d35["disciplineEvidence"]["version"],
                         "discipline-evidence-1")
        self.assertEqual(
            merged_d35["disciplineEvidence"]["feedReasons"], [])
        self.assertEqual(
            merged_d35["disciplineEvidence"]["preservedFrom"]["revisionId"],
            "rev-d35")

        # A box-only repeat with no explicit top-level flag also retains prior
        # verification only when counts and identity/participation match.
        no_flag = _box_only_row(tf=0, ff=0)
        no_flag.pop("disciplineVerified", None)
        merged_no_flag, _ = fc.reconcile_row(
            old, no_flag, old_provenance=_provenance(), observed_at=T1B)
        self.assertIs(merged_no_flag["disciplineVerified"], True)

        # D35 normalizes a box-only partition (events absent) as unverified
        # with ``missing_events``.  That conveys absence of a new event feed,
        # not a contradictory discipline observation, so a compatible
        # identical repeat may retain prior verification with provenance.
        d35_box_only = _box_only_row(tf=0, ff=0)
        d35_box_only["disciplineEvidence"] = {
            "version": "discipline-evidence-1", "status": "unverified",
            "verified": False, "reasons": ["missing_events"],
            "feedReasons": ["missing_events"], "attributionReasons": [],
            "eventCount": 0, "schemaComplete": False,
            "missingColumns": ["game_id"], "boxEvidenceRetained": True,
        }
        d35_box_only["disciplineReason"] = "missing_events"
        merged_d35_box, report_d35_box = fc.reconcile_row(
            old, d35_box_only,
            old_provenance=_provenance(T1, revision_id="rev-d35-box"),
            observed_at=T1B)
        self.assertIs(merged_d35_box["disciplineVerified"], True)
        self.assertIn("discipline", report_d35_box["preserved"])
        self.assertEqual(
            merged_d35_box["disciplineEvidence"]["preservedFrom"]["revisionId"],
            "rev-d35-box")

        # By contrast, an unverified/ambiguous D35 event feed with events
        # present may not inherit prior verification from count equality.
        d35_ambiguous = _box_only_row(tf=0, ff=0)
        d35_ambiguous["disciplineEvidence"] = _d35_discipline_evidence(
            False, reasons=["missing_period_4"])
        d35_ambiguous["disciplineReason"] = "missing_period_4"
        merged_ambiguous, report_ambiguous = fc.reconcile_row(
            old, d35_ambiguous, old_provenance=_provenance(), observed_at=T1B)
        self.assertIs(merged_ambiguous["disciplineVerified"], False)
        self.assertIn("discipline", report_ambiguous["invalidated"])
        self.assertIn("discipline_correction_unverified",
                      report_ambiguous["reasons"])

    def test_team_change_with_equal_zero_counts_withholds_role_period_closing(
            self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=True,
                          starter=True)
        incoming = _box_only_row(tf=0, ff=0, team=TEAM_C, opponent=TEAM_D)
        snapshot_old = copy.deepcopy(old)
        merged, report = fc.reconcile_row(
            old, incoming, old_provenance=_provenance(), observed_at=T1B)
        self.assertEqual(old, snapshot_old)
        self.assertEqual(merged["team"], TEAM_C)
        self.assertEqual(merged["opponent"], TEAM_D)
        for absent in ("quarter", "periodCounts", "periodEvidence",
                       "closing", "starter", "disciplineEvidence"):
            self.assertNotIn(absent, merged)
        self.assertIs(merged["disciplineVerified"], False)
        for group in ("quarter", "periodCounts", "closing", "starter",
                      "discipline"):
            self.assertIn(group, report["invalidated"])
        self.assertIn("source_identity_changed", report["reasons"])
        self.assertNotIn("participation_changed", report["reasons"])
        self.assertEqual(report["compatibility"],
                         {"identityCompatible": False,
                          "participationCompatible": True})
        self.assertEqual(report["discipline"]["status"], "unverified")
        self.assertEqual(report["discipline"]["authority"], "unverified")
        self.assertIsNone(report["discipline"]["preservedFrom"])
        self.assertNotIn("discipline", report["preserved"])
        self.assertNotIn("starter", report["preserved"])

    def test_explicitly_reverified_features_on_corrected_identity_are_accepted(
            self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=True,
                          starter=True)
        incoming = _played_row(
            tf=1, ff=0, team=TEAM_C, opponent=TEAM_D, verified=True,
            evidence=True, starter=False, features=False, source="archive_fix")
        incoming.update(_features(seconds=[300.0, 300.0, 300.0, 900.0, 0.0],
                                  closing_minutes=4.0))
        merged, report = fc.reconcile_row(
            old, incoming, old_provenance=_provenance(), observed_at=T1B)
        self.assertEqual(merged["team"], TEAM_C)
        self.assertEqual(merged["opponent"], TEAM_D)
        self.assertEqual(merged["starter"], False)
        self.assertEqual(merged["quarter"], incoming["quarter"])
        self.assertEqual(merged["closing"], incoming["closing"])
        self.assertEqual(merged["tf"], 1)
        self.assertIs(merged["disciplineVerified"], True)
        for group in ("quarter", "periodCounts", "closing", "starter",
                      "discipline"):
            self.assertIn(group, report["reverified"])
            self.assertNotIn(group, report["preserved"])
        self.assertIn("source_identity_changed", report["reasons"])

        # Same-team explicit starter update wins without invalidating period or
        # closing evidence.
        same_team = _box_only_row(tf=0, ff=0, starter=False,
                                  team=TEAM_A, opponent=TEAM_B)
        merged_same, report_same = fc.reconcile_row(
            old, same_team, old_provenance=_provenance(), observed_at=T1B)
        self.assertIs(merged_same["starter"], False)
        self.assertIn("quarter", report_same["preserved"])
        self.assertIn("closing", report_same["preserved"])
        self.assertIs(merged_same["disciplineVerified"], True)

    def test_normalized_dnp_zero_counts_withholds_prior_discipline_and_role(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=True,
                          starter=True)
        incoming = _dnp_row(tf=0, ff=0)
        merged, report = fc.reconcile_row(
            old, incoming, old_provenance=_provenance(), observed_at=T1B)
        self.assertEqual(merged["status"], "dnp")
        self.assertEqual(merged["min"], 0.0)
        for absent in ("quarter", "periodCounts", "periodEvidence",
                       "closing", "starter", "disciplineEvidence"):
            self.assertNotIn(absent, merged)
        self.assertIs(merged["disciplineVerified"], False)
        for group in ("quarter", "periodCounts", "closing", "starter",
                      "discipline"):
            self.assertIn(group, report["invalidated"])
        self.assertIn("participation_changed", report["reasons"])
        self.assertEqual(report["compatibility"],
                         {"identityCompatible": True,
                          "participationCompatible": False})
        self.assertEqual(report["discipline"]["status"], "unverified")
        self.assertEqual(report["discipline"]["oldCounts"],
                         {"tf": 0, "ff": 0})
        self.assertEqual(report["discipline"]["incomingCounts"],
                         {"tf": 0, "ff": 0})
        self.assertNotIn("discipline", report["preserved"])

        # Reverse participation correction also cannot inherit old DNP/none
        # evidence or carry a stale starter label.
        old_dnp = _dnp_row(tf=0, ff=0)
        played = _played_row(tf=0, ff=0, verified=True, evidence=True,
                             starter=True, features=False)
        merged_played, report_played = fc.reconcile_row(
            old_dnp, played, old_provenance=_provenance(), observed_at=T1B)
        self.assertEqual(merged_played["status"], "played")
        self.assertIs(merged_played["disciplineVerified"], True)
        self.assertEqual(merged_played["starter"], True)
        self.assertIn("participation_changed", report_played["reasons"])
        self.assertFalse(report_played["compatibility"]["participationCompatible"])

    def test_provenance_availability_and_legacy_authority_gates(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=True,
                          starter=True)
        incoming = _box_only_row(tf=0, ff=0)

        # Unavailable/expired/not-yet-known predecessors never donate evidence.
        unavailable = _provenance(status="missing")
        merged, report = fc.reconcile_row(
            old, incoming, old_provenance=unavailable, observed_at=T1B)
        self.assertEqual(merged["disciplineVerified"], False)
        self.assertNotIn("quarter", merged)
        self.assertIn("predecessor_unavailable", report["reasons"])
        self.assertFalse(report["applied"])

        expired = _provenance(T1, current=False, known_until=T1B)
        merged, report = fc.reconcile_row(
            old, incoming, old_provenance=expired, observed_at=T2)
        self.assertIn("predecessor_interval_expired_before_observation",
                      report["reasons"])
        self.assertFalse(report["applied"])
        self.assertNotIn("quarter", merged)

        future = _provenance(T2)
        merged, report = fc.reconcile_row(
            old, incoming, old_provenance=future, observed_at=T1B)
        self.assertIn("predecessor_known_after_observation",
                      report["reasons"])
        self.assertFalse(report["applied"])

        # Legacy/uncertain current provenance cannot certify discipline
        # verification, preserving the strict authority gate.
        legacy = _provenance(T1, source="legacy_pre_a13a", verified=False)
        merged, report = fc.reconcile_row(
            old, incoming, old_provenance=legacy, observed_at=T1B)
        self.assertTrue(report["applied"])
        self.assertIs(merged["disciplineVerified"], False)
        self.assertIn("discipline", report["invalidated"])
        self.assertIn("predecessor_discipline_provenance_unverified",
                      report["reasons"])
        # Period/closing/starter remain eligible for the legacy forward control.
        self.assertIn("quarter", merged)
        self.assertIn("closing", merged)
        self.assertIs(merged["starter"], True)

        # Direct legacy callers omitting provenance retain forward-merge
        # behaviour.
        merged_direct, report_direct = fc.reconcile_row(old, incoming)
        self.assertIs(merged_direct["disciplineVerified"], True)
        self.assertIn("discipline", report_direct["preserved"])
        self.assertIsNone(report_direct["oldProvenance"])


class SaveAppearancesAndHistoricalScoringTest(unittest.TestCase):
    def test_verified_correction_preserves_old_revision_and_scores_authoritatively(
            self):
        with _tempdir() as tmp:
            db = service.connect(Path(tmp) / "history.db")
            try:
                old = _played_row(tf=0, ff=0, verified=True, evidence=True,
                                  source="archive_fixture")
                service._save_appearances(db, [old], T1)
                db.commit()

                # Box-only compatible repeat retains prior verification and
                # original predecessor provenance.
                repeat = _box_only_row(tf=0, ff=0)
                service._save_appearances(db, [repeat], T1B)
                db.commit()
                repeat_body = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-02T11:30:00+00:00")["body"]
                self.assertIs(repeat_body["disciplineVerified"], True)
                self.assertIn("quarter", repeat_body)
                self.assertIn("closing", repeat_body)
                self.assertEqual(
                    repeat_body["disciplineEvidence"]["preservedFrom"]["knownFrom"],
                    T1)
                self.assertEqual(
                    repeat_body["disciplineEvidence"]["preservedFrom"]["source"],
                    "archive_fixture")

                # Later independently verified archive correction 0 -> 1 tech.
                corrected = _played_row(
                    tf=1, ff=0, verified=True, evidence=True,
                    source="archive_correction")
                service._save_appearances(db, [corrected], T2)
                db.commit()

                old_at_t1 = revision_store.appearance_rows_at(
                    db, "2026-12-02T10:30:00+00:00", player="p1")[0]
                box_at_t1b = revision_store.appearance_rows_at(
                    db, "2026-12-02T11:30:00+00:00", player="p1")[0]
                current = revision_store.appearance_rows_at(
                    db, "2026-12-04T10:30:00+00:00", player="p1")[0]
                self.assertEqual(old_at_t1["tf"], 0)
                self.assertIs(old_at_t1["disciplineVerified"], True)
                self.assertEqual(box_at_t1b["tf"], 0)
                self.assertIs(box_at_t1b["disciplineVerified"], True)
                self.assertEqual(current["tf"], 1)
                self.assertIs(current["disciplineVerified"], True)
                self.assertEqual(
                    current["disciplineEvidence"]["status"], "verified")

                history = revision_store.revision_history(
                    db, revision_store.APPEARANCE, "g1", "p1")
                self.assertEqual(len(history), 3)
                self.assertEqual(history[0]["knownFrom"], T1)
                self.assertEqual(history[0]["body"]["tf"], 0)
                self.assertIs(history[0]["body"]["disciplineVerified"], True)
                self.assertEqual(history[0]["source"], "archive_fixture")
                self.assertIs(history[0]["verified"], True)
                self.assertEqual(history[-1]["body"]["tf"], 1)
                self.assertIs(history[-1]["body"]["disciplineVerified"], True)

                # Direct historical scoring under a nonzero technical-foul
                # weight: old snapshot uses verified count 0, new snapshot uses
                # verified count 1 and both grade authoritatively.
                expected_old = model.score(old, WEIGHTS)
                expected_new = model.score(corrected, WEIGHTS)
                self.assertAlmostEqual(expected_old - expected_new, 0.5)
                old_classified = result_evidence.classify_result(
                    old_at_t1, scoring_weights=WEIGHTS, source="appearance")
                new_classified = result_evidence.classify_result(
                    current, scoring_weights=WEIGHTS, source="appearance")
                for classified, expected in (
                        (old_classified, expected_old),
                        (new_classified, expected_new)):
                    self.assertEqual(classified["scoring"]["status"],
                                     "verified_complete")
                    self.assertEqual(classified["grade"]["availability"],
                                     "authoritative")
                    self.assertTrue(grading_evidence.is_authoritative_played(
                        classified))
                    self.assertAlmostEqual(
                        classified["scoring"]["authoritativeFpts"], expected)

                old_snapshot = _history_snapshot("2026-12-02T10:30:00+00:00")
                new_snapshot = _history_snapshot("2026-12-04T11:00:00+00:00")
                old_history = service.player_history(
                    db, old_snapshot, "p1", 10, "appearances")
                new_history = service.player_history(
                    db, new_snapshot, "p1", 10, "appearances")
                old_game = [g for g in old_history["games"]
                            if g["gameId"] == "g1"][0]
                new_game = [g for g in new_history["games"]
                            if g["gameId"] == "g1"][0]
                self.assertEqual(old_game["scoreStatus"], "authoritative")
                self.assertEqual(old_game["gradeAvailability"], "authoritative")
                self.assertAlmostEqual(old_game["fpts"], expected_old)
                self.assertEqual(new_game["scoreStatus"], "authoritative")
                self.assertEqual(new_game["gradeAvailability"], "authoritative")
                self.assertAlmostEqual(new_game["fpts"], expected_new)
                self.assertAlmostEqual(old_game["fpts"] - new_game["fpts"], 0.5)
            finally:
                db.close()


class RefreshPublicationDisciplineTest(unittest.TestCase):
    def _run_refresh(self, db, fixture, fit_mock, now):
        with mock.patch.object(
                sources, "league_inputs",
                return_value=(fixture["settings"], fixture["rosters"],
                              fixture["directory"], "owner1")), \
                mock.patch.object(
                    sources, "player_directory",
                    return_value={"12345": "Test Player"}), \
                mock.patch.object(
                    sources, "build_identity",
                    return_value=(fixture["people"], fixture["bySleeper"])), \
                mock.patch.object(calibration, "fit_release", fit_mock):
            return service.refresh(
                db, "L", "tester", offline=True, archive_dir=None, pdf=None,
                roster="7", now=now, retention_days=None)

    def test_refresh_publication_scores_verified_tf_correction_authoritatively(
            self):
        from .test_replay_origin import STANDARD_WEIGHTS, build_refresh_fixture
        weights = {**STANDARD_WEIGHTS, "tf": -0.5, "ff": -1.0}
        team_id, opponent_id = "1610612743", "1610612747"
        target = {
            "game": "0022600901", "date": "2026-12-05", "player": "12345",
            "team": team_id, "opponent": opponent_id, "min": 30.0,
            "starter": True, "status": "played", "fga": 16, "fgm": 7,
            "fg3a": 5, "fg3m": 2, "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5,
            "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
            "pts": 19, "disciplineVerified": True,
            "statusSource": "player_game_logs", "statusRaw": "played",
            "source": "archive_fixture",
            "disciplineEvidence": _d35_discipline_evidence(True),
            "disciplineReason": None,
        }
        with _tempdir() as tmp:
            db = service.connect(Path(tmp) / "refresh.db")
            try:
                fixture = build_refresh_fixture(db)
                fixture["settings"]["scoring_settings"] = dict(weights)
                service._save_appearances(
                    db, [target], "2026-12-06T12:00:00+00:00")
                db.commit()
                fitted = {
                    "through": fixture["coverage"],
                    "modelVersion": service.VERSION,
                    "matchupEnabled": False, "historicalWeight": 0.0,
                    "cdf": None, "countStats": [], "boxScoreCountStats": [],
                }
                fit_mock = mock.Mock(return_value=fitted)
                first_now = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
                self._run_refresh(db, fixture, fit_mock, first_now)
                first_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (first_now.isoformat(),)).fetchone()
                self.assertIsNotNone(first_row)
                first_snapshot = service.unpack(first_row[0])
                self.assertEqual(first_snapshot["scoringWeights"]["tf"], -0.5)
                first_results = [
                    item for item in first_snapshot["results"].get("12345", [])
                    if item.get("gameId") == "0022600901"]
                self.assertEqual(len(first_results), 1)
                expected_old = model.score(target, weights)
                self.assertTrue(first_results[0]["authoritative"])
                self.assertEqual(first_results[0]["resultState"],
                                 "verified_played")
                self.assertEqual(
                    first_results[0]["scoringEvidenceStatus"],
                    "verified_complete")
                self.assertIs(
                    first_results[0]["evidence"]["disciplineVerified"], True)
                self.assertAlmostEqual(first_results[0]["fpts"], expected_old)
                self.assertAlmostEqual(
                    first_results[0]["authoritativeFpts"], expected_old)

                corrected_now = datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc)
                corrected = copy.deepcopy(target)
                corrected.update(tf=1, source="archive_correction")
                service._save_appearances(
                    db, [corrected], corrected_now.isoformat())
                db.commit()
                second_now = datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc)
                self._run_refresh(db, fixture, fit_mock, second_now)
                second_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (second_now.isoformat(),)).fetchone()
                self.assertIsNotNone(second_row)
                second_snapshot = service.unpack(second_row[0])
                second_results = [
                    item for item in second_snapshot["results"].get("12345", [])
                    if item.get("gameId") == "0022600901"]
                self.assertEqual(len(second_results), 1)
                expected_new = expected_old - 0.5
                self.assertTrue(second_results[0]["authoritative"])
                self.assertEqual(second_results[0]["resultState"],
                                 "verified_played")
                self.assertEqual(
                    second_results[0]["scoringEvidenceStatus"],
                    "verified_complete")
                self.assertAlmostEqual(second_results[0]["fpts"], expected_new)
                self.assertAlmostEqual(
                    second_results[0]["authoritativeFpts"], expected_new)
                self.assertAlmostEqual(
                    first_results[0]["fpts"] - second_results[0]["fpts"], 0.5)

                # Published earlier snapshot body remains immutable.
                reloaded_first = service.unpack(db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (first_now.isoformat(),)).fetchone()[0])
                reloaded_results = [
                    item for item in reloaded_first["results"].get("12345", [])
                    if item.get("gameId") == "0022600901"]
                self.assertAlmostEqual(reloaded_results[0]["fpts"], expected_old)
            finally:
                db.close()


class OfficialFinalReconciliationIntegrationTest(unittest.TestCase):
    def test_apply_official_final_withholds_swapped_identity_and_preserves_same_team(
            self):
        with _tempdir() as tmp:
            db = service.connect(Path(tmp) / "final.db")
            try:
                # Old richer row attributed to teamA/teamB.
                old = _played_row(tf=0, ff=0, verified=True, evidence=True,
                                  source="archive_fixture")
                service._save_appearances(db, [old], T1)
                db.commit()
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                payload = _official_payload(
                    "g1", home_team=TEAM_C, away_team=TEAM_D)
                result = fc.apply_official_final(
                    db, _schedule_game("g1", home=TEAM_C, away=TEAM_D),
                    payload, t2)
                self.assertEqual(result["status"], "ok")
                summary = result["reconciliation"]["p1"]
                for group in ("quarter", "periodCounts", "closing", "starter",
                              "discipline"):
                    self.assertIn(group, summary["invalidated"])
                self.assertIn("source_identity_changed", summary["reasons"])
                self.assertEqual(summary["compatibility"],
                                 {"identityCompatible": False,
                                  "participationCompatible": True})
                self.assertEqual(summary["discipline"]["status"], "unverified")
                stored = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    (t2 + timedelta(hours=1)).isoformat())["body"]
                self.assertEqual(stored["team"], TEAM_C)
                self.assertEqual(stored["opponent"], TEAM_D)
                self.assertNotIn("quarter", stored)
                self.assertNotIn("closing", stored)
                self.assertNotIn("starter", stored)
                self.assertIs(stored["disciplineVerified"], False)

                # Compatible same-team official final keeps richer evidence.
                old2 = _played_row(tf=0, ff=0, team=TEAM_C, opponent=TEAM_D,
                                   verified=True, evidence=True,
                                   game="g2", source="archive_fixture")
                service._save_appearances(db, [old2], T1)
                db.commit()
                payload2 = _official_payload(
                    "g2", home_team=TEAM_C, away_team=TEAM_D)
                result2 = fc.apply_official_final(
                    db, _schedule_game("g2", home=TEAM_C, away=TEAM_D),
                    payload2, t2)
                summary2 = result2["reconciliation"]["p1"]
                for group in ("quarter", "periodCounts", "closing", "starter",
                              "discipline"):
                    self.assertIn(group, summary2["preserved"])
                self.assertNotIn("source_identity_changed",
                                 summary2["reasons"])
                stored2 = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g2", "p1",
                    (t2 + timedelta(hours=1)).isoformat())["body"]
                self.assertEqual(stored2["team"], TEAM_C)
                self.assertIn("quarter", stored2)
                self.assertIn("closing", stored2)
                self.assertIs(stored2["starter"], True)
                self.assertIs(stored2["disciplineVerified"], True)
                self.assertEqual(
                    stored2["disciplineEvidence"]["preservedFrom"]["knownFrom"],
                    T1)
            finally:
                db.close()


# Starter provenance controls

T1C = "2026-12-02T12:00:00+00:00"


class StarterProvenanceControls(unittest.TestCase):
    def test_identical_repeats_preserve_origin_and_persist_with_role_read(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=False,
                          source="archive_fixture")
        incoming = _box_only_row(tf=0, ff=0)
        merged, _ = fc.reconcile_row(
            old, incoming,
            old_provenance=_provenance(
                T1, revision_id="rev-original", source="archive_fixture"),
            observed_at=T1B)
        self.assertIs(merged["starter"], True)
        self.assertIs(merged["starterFallback"], True)
        self.assertEqual(merged["starterSource"], "player_game_logs")
        self.assertEqual(merged["starterInheritedFromKnownFrom"], T1)

        merged_again, _ = fc.reconcile_row(
            merged, incoming,
            old_provenance=_provenance(T1B, revision_id="rev-repeat"),
            observed_at=T2)
        self.assertEqual(merged_again, merged)
        self.assertEqual(
            merged_again["starterInheritedFromKnownFrom"], T1)

        with _tempdir() as tmp:
            db = service.connect(Path(tmp) / "starter-repeat.db")
            try:
                service._save_appearances(db, [old], T1)
                db.commit()
                service._save_appearances(db, [incoming], T1B)
                db.commit()
                service._save_appearances(
                    db, [_box_only_row(tf=0, ff=0)], T1C)
                db.commit()
                first = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-02T11:30:00+00:00")["body"]
                second = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-02T12:30:00+00:00")["body"]
                self.assertEqual(second, first)
                self.assertEqual(first["starterInheritedFromKnownFrom"], T1)
                self.assertEqual(second["starterInheritedFromKnownFrom"], T1)
                rows = revision_store.appearance_rows_at(
                    db, "2026-12-02T12:30:00+00:00", player="p1")
                role = player_outputs.role_comparison(
                    rows, {"pts": 1.0},
                    as_of="2026-12-02T12:30:00+00:00",
                    cutoff_date="2026-12-01")
                self.assertEqual(role["recent"]["starts"], 1)
                self.assertEqual(role["recent"]["startStatusKnown"], 1)
                self.assertEqual(
                    role["recent"]["missingStarterLabels"], 0)
            finally:
                db.close()

    def test_verified_new_starter_flag_starts_new_provenance_chain(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=False,
                          source="archive_fixture")
        inherited, _ = fc.reconcile_row(
            old, _box_only_row(tf=0, ff=0),
            old_provenance=_provenance(T1), observed_at=T1B)
        self.assertEqual(inherited["starterInheritedFromKnownFrom"], T1)
        for value in (False, True):
            with self.subTest(value=value):
                verified = _box_only_row(tf=0, ff=0, starter=value)
                merged, report = fc.reconcile_row(
                    inherited, verified,
                    old_provenance=_provenance(
                        T1B, revision_id="rev-verified"),
                    observed_at=T2)
                self.assertIs(merged["starter"], value)
                self.assertNotIn("starterFallback", merged)
                self.assertNotIn("starterInheritedFromKnownFrom", merged)
                self.assertNotIn(
                    "starterConflict", merged)
                self.assertNotIn("starter", report["preserved"])

    def test_conflict_team_swap_and_dnp_withhold_stale_starter(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=True,
                          starter=True)
        conflict = _box_only_row(tf=0, ff=0, starter=True)
        conflict["starterConflict"] = True
        conflict["starterEvidenceStatus"] = "conflict"
        merged, report = fc.reconcile_row(
            old, conflict, old_provenance=_provenance(T1),
            observed_at=T1B)
        self.assertNotIn("starter", merged)
        self.assertIs(merged["starterConflict"], True)
        self.assertNotIn("starterInheritedFromKnownFrom", merged)
        self.assertIn("starter", report["invalidated"])
        self.assertNotIn("starter", report["preserved"])

        swapped = _box_only_row(tf=0, ff=0, team=TEAM_C, opponent=TEAM_D)
        merged, report = fc.reconcile_row(
            old, swapped, old_provenance=_provenance(T1),
            observed_at=T1B)
        self.assertNotIn("starter", merged)
        self.assertNotIn("starterInheritedFromKnownFrom", merged)
        self.assertIn("starter", report["invalidated"])
        self.assertIn("source_identity_changed", report["reasons"])

        merged, report = fc.reconcile_row(
            old, _dnp_row(tf=0, ff=0),
            old_provenance=_provenance(T1), observed_at=T1B)
        self.assertNotIn("starter", merged)
        self.assertNotIn("starterInheritedFromKnownFrom", merged)
        self.assertIn("starter", report["invalidated"])
        self.assertIn("participation_changed", report["reasons"])


if __name__ == "__main__":
    unittest.main()
