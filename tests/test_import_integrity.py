"""Acceptance tests for A14c import transactions, atomic metadata and retries."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import unittest
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import import_integrity, service, sources


def _has_module(name):
    return importlib.util.find_spec(f"fantasy_projections.{name}") is not None


HAS_FINAL_COVERAGE = _has_module("final_coverage")
HAS_PERIODS = _has_module("periods")
HAS_REVISION_STORE = _has_module("revision_store")
HAS_CLOSING_REVISIONS = _has_module("closing_revisions")
HAS_INJURY_HISTORY = _has_module("injury_report_history")


def _stats(points=10, fgm=4, fga=8, fg3m=1, fg3a=3, ftm=1, fta=2,
           oreb=1, dreb=2, ast=2, stl=1, blk=0, tov=1, pf=2,
           minutes="PT30M"):
    return {
        "minutes": minutes, "points": points,
        "fieldGoalsMade": fgm, "fieldGoalsAttempted": fga,
        "threePointersMade": fg3m, "threePointersAttempted": fg3a,
        "freeThrowsMade": ftm, "freeThrowsAttempted": fta,
        "reboundsOffensive": oreb, "reboundsDefensive": dreb,
        "assists": ast, "steals": stl, "blocks": blk,
        "turnovers": tov, "foulsPersonal": pf,
    }


def _schedule_game(game_id="g1", day="2026-12-01", *, status=3,
                   home="teamA", away="teamB"):
    return {"gameId": game_id, "date": day, "tipoff": f"{day}T23:00:00Z",
            "status": status, "homeTeamId": home, "awayTeamId": away,
            "home": "H", "away": "A", "source": "nba_official_schedule"}


def _zero_stats(minutes):
    return {
        "minutes": f"PT{float(minutes):.4f}M", "points": 0,
        "fieldGoalsMade": 0, "fieldGoalsAttempted": 0,
        "threePointersMade": 0, "threePointersAttempted": 0,
        "freeThrowsMade": 0, "freeThrowsAttempted": 0,
        "reboundsOffensive": 0, "reboundsDefensive": 0,
        "assists": 0, "steals": 0, "blocks": 0, "turnovers": 0,
        "foulsPersonal": 0,
    }


def _complete_players(anchors, side):
    """Pad a played anchor set to a physically complete regulation box."""
    played = [item for item in anchors if item.get("played") == "1"]
    remaining = max(0.0, 240.0 - sum(
        float(str(item["statistics"]["minutes"])[2:-1] or 0)
        for item in played))
    need = max(5 - len(played), int(-(-remaining // 48.0)) if remaining else 0)
    need = max(need, 0)
    if need == 0:
        return list(anchors)
    each = remaining / need
    starters = 5 - sum(1 for item in played if item.get("starter") == "1")
    fillers = []
    for index in range(need):
        fillers.append({
            "personId": f"{side}_fill_{index + 1}", "played": "1",
            "starter": "1" if starters > index else "0",
            "statistics": _zero_stats(each),
        })
    return list(anchors) + fillers


def _payload(game_id="g1"):
    home = [{
        "personId": "p1", "played": "1", "starter": "1",
        "statistics": _stats()}]
    away = [{
        "personId": "p2", "played": "0",
        "notPlayingDescription": "Coach's Decision"}]
    return {"game": {
        "gameId": game_id, "gameStatus": 3, "period": 4,
        "homeTeam": {"teamId": "teamA",
                     "players": _complete_players(home, "home")},
        "awayTeam": {"teamId": "teamB",
                     "players": _complete_players(away, "away")},
    }}


def _write_archive(directory, season, game_id="0022600001",
                   day="2026-11-30", *, team_logs=True, variant=False,
                   injury=True, report_time=None):
    """Write a compact synthetic archive with one game (PyArrow only)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    date_value = date.fromisoformat(day)
    if not variant:
        box = {"tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
               "ftm": 0, "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0,
               "blk": 0, "pf": 0}
        home_score = 2
    else:
        box = {"tov": 0, "pts": 4, "fgm": 2, "fga": 2, "fg3m": 0, "fg3a": 0,
               "ftm": 0, "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0,
               "blk": 0, "pf": 0}
        home_score = 4
    zero_box = {key: 0 for key in box}
    player_rows = [
        {"game_id": game_id, "player_id": "p1", "team_id": "1",
         "game_date": date_value, "opp_team_id": "2", "min": 48.0, **box},
        {"game_id": game_id, "player_id": "p2", "team_id": "2",
         "game_date": date_value, "opp_team_id": "1", "min": 43.0,
         **zero_box},
    ]
    # D31 physically plausible participation: complete regulation box
    # (5+ played players and 240 team minutes per side).
    for index in range(1, 5):
        player_rows.append({
            "game_id": game_id, "player_id": f"home_fill_{index}",
            "team_id": "1", "game_date": date_value,
            "opp_team_id": "2", "min": 48.0, **zero_box})
    for index in range(1, 5):
        player_rows.append({
            "game_id": game_id, "player_id": f"away_fill_{index}",
            "team_id": "2", "game_date": date_value,
            "opp_team_id": "1", "min": 48.0, **zero_box})
    player_rows.append({
        "game_id": game_id, "player_id": "away_fill_5", "team_id": "2",
        "game_date": date_value, "opp_team_id": "1", "min": 5.0,
        **zero_box})
    pq.write_table(pa.Table.from_pylist(player_rows),
                   directory / f"fantasy-player_game_logs-{season}.parquet")
    common = {"game_id": game_id, "home_team_id": "1",
              "away_team_id": "2", "matches_box_score": True,
              "description": "", "sub_type": None, "is_field_goal": False,
              "shot_value": None, "person_id": None, "shot_result": None,
              "pts": 0}
    events = [
        {**common, "action_id": 1, "action_number": 1, "period": 1,
         "time": 0.0, "home_score": 0, "away_score": 0,
         "action_type": "period"},
        {**common, "action_id": 2, "action_number": 2, "period": 1,
         "time": 10.0, "home_score": 0, "away_score": 0,
         "action_type": "Rebound", "person_id": "p1",
         "description": "REBOUND (Off:1 Def:0)"},
        {**common, "action_id": 3, "action_number": 3, "period": 2,
         "time": 720.0, "home_score": 0, "away_score": 0,
         "action_type": "period"},
        {**common, "action_id": 4, "action_number": 4, "period": 3,
         "time": 1440.0, "home_score": 0, "away_score": 0,
         "action_type": "period"},
        {**common, "action_id": 5, "action_number": 5, "period": 4,
         "time": 2160.0, "home_score": 0, "away_score": 0,
         "action_type": "period"},
        {**common, "action_id": 6, "action_number": 6, "period": 4,
         "time": 2600.0, "home_score": 2, "away_score": 0,
         "action_type": "Made Shot", "person_id": "p1",
         "shot_result": "Made", "shot_value": 2, "pts": 2,
         "is_field_goal": True},
    ]
    if variant:
        events.extend([
            {**common, "action_id": 7, "action_number": 7, "period": 4,
             "time": 2605.0, "home_score": 4, "away_score": 0,
             "action_type": "Made Shot", "person_id": "p1",
             "shot_result": "Made", "shot_value": 2, "pts": 2,
             "is_field_goal": True},
            {**common, "action_id": 8, "action_number": 8, "period": 4,
             "time": 2880.0, "home_score": 4, "away_score": 0,
             "action_type": "period"},
        ])
    else:
        events.append(
            {**common, "action_id": 7, "action_number": 7, "period": 4,
             "time": 2880.0, "home_score": home_score, "away_score": 0,
             "action_type": "period"})
    pq.write_table(pa.Table.from_pylist(events),
                   directory / f"fantasy-game_events-{season}.parquet")
    rotation_rows = [
        {"game_id": game_id, "player_id": "p1", "in_time": 0.0,
         "out_time": 2880.0, "matches_box_score": True},
        {"game_id": game_id, "player_id": "p2", "in_time": 0.0,
         "out_time": 2580.0, "matches_box_score": True},
    ]
    for index in range(1, 5):
        rotation_rows.append({
            "game_id": game_id, "player_id": f"home_fill_{index}",
            "in_time": 0.0, "out_time": 2880.0,
            "matches_box_score": True})
    for index in range(1, 5):
        rotation_rows.append({
            "game_id": game_id, "player_id": f"away_fill_{index}",
            "in_time": 0.0, "out_time": 2880.0,
            "matches_box_score": True})
    rotation_rows.append({
        "game_id": game_id, "player_id": "away_fill_5",
        "in_time": 0.0, "out_time": 300.0, "matches_box_score": True})
    pq.write_table(pa.Table.from_pylist(rotation_rows),
                   directory / f"fantasy-game_rotations-{season}.parquet")
    if team_logs:
        team_rows = []
        for team, opponent, off, dfn in (("1", "2", 110.0, 108.0),
                                         ("2", "1", 108.0, 110.0)):
            team_rows.append({
                "game_id": game_id, "team_id": team,
                "opp_team_id": opponent, "game_date": date_value,
                "pace": 100.0, "off_rating": off, "def_rating": dfn,
                "poss": 100.0, "fga": 45.0, "fgm": 20.0, "fta": 10.0,
                "tov": 12.0,
            })
        pq.write_table(pa.Table.from_pylist(team_rows),
                       directory / f"fantasy-team_game_logs-{season}.parquet")
    if injury:
        report_dt = datetime.fromisoformat(
            (report_time or "2026-11-30T12:00:00+00:00").replace("Z", "+00:00"))
        injury_rows = [
            {"game_id": game_id, "player_id": "p1", "team_id": "1",
             "status": "Out", "report_time": report_dt, "detail": "Ankle"},
        ]
        pq.write_table(pa.Table.from_pylist(injury_rows),
                       directory / f"fantasy-injury_report-{season}.parquet")
    return directory


def _table_rows(db, table):
    existing = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if table not in existing:
        return None
    rows = []
    for row in db.execute(f'SELECT * FROM "{table}"'):
        rows.append(tuple(
            bytes(value).hex() if isinstance(value, (bytes, bytearray, memoryview))
            else value for value in row))
    return sorted(rows, key=repr)


SNAPSHOT_TABLES = (
    "appearances", "appearance_revisions", "appearance_coverage",
    "team_games", "team_game_availability", "team_game_revisions",
    "closing_evidence", "closing_evidence_revisions",
    "closing_evidence_meta", "final_game_coverage", "final_player_coverage",
    "final_retry_backlog", "injury_report_editions",
    "injury_report_edition_observations", "injury_report_team_submissions",
    "injury_report_player_statuses", "feature_revisions", "inputs",
    "snapshots",
)


def _snapshot(db, tables=SNAPSHOT_TABLES):
    out = {}
    for table in tables:
        rows = _table_rows(db, table)
        if rows is not None:
            out[table] = rows
    return out


def _assert_snapshot_equal(case, before, after):
    for table in sorted(set(before) | set(after)):
        case.assertEqual(after.get(table), before.get(table), table)


def _seed_prior_archive(db, tmp, season=2027):
    archive = tmp / "archive"
    _write_archive(archive, season, variant=False)
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    reports, states = service._import_archive(
        db, (season,), now, archive, False, set())
    assert states and states[0]["status"] in {"ok", "partial"}, states
    db.commit()
    return archive, now, reports, states


class ImportIntegrityMigrationTest(unittest.TestCase):
    def test_migration_is_idempotent_and_preserves_existing_rows(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "migrate.db"
            db = service.connect(path)
            db.execute(
                "INSERT INTO inputs VALUES (?,?)",
                ("lottery:seed", service.pack({"keep": [1, 2, 3]})))
            db.execute(
                "INSERT INTO snapshots VALUES (?,?,?,?)",
                ("L", "1", "2026-12-01T00:00:00+00:00",
                 service.pack({"issuedAt": "2026-12-01T00:00:00+00:00",
                               "forecasts": {}})))
            db.commit()
            before = _snapshot(db, ("inputs", "snapshots", "appearances"))
            status1 = import_integrity.migration_status(db)
            second = import_integrity.migrate(db)
            third = import_integrity.migrate(db)
            db.commit()
            self.assertTrue(status1["applied"])
            self.assertFalse(second["applied"])
            self.assertFalse(third["applied"])
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM import_unit_migrations").fetchone()[0], 1)
            after = _snapshot(db, ("inputs", "snapshots", "appearances"))
            _assert_snapshot_equal(self, before, after)
            db.close()
            # Reopening via the ordinary connect path is also idempotent.
            again = service.connect(path)
            try:
                self.assertFalse(import_integrity.migrate(again)["applied"])
                self.assertEqual(_snapshot(again, ("inputs", "snapshots",
                                                   "appearances")), before)
            finally:
                again.close()

    def test_restored_baseline_copy_preserves_rows_snapshots_and_retry_ledger(self):
        project = Path(__file__).resolve().parents[1]
        baseline = Path(os.environ.get(
            "FANTASY_PROJECTIONS_BASELINE_DB",
            str(project / "data/backups/player-projections-main-backup-20261221-022627.sqlite3")))
        if not baseline.exists():
            self.skipTest("frozen baseline database not present")
        tables = ("appearances", "appearance_revisions", "appearance_coverage",
                  "team_games", "team_game_availability",
                  "team_game_revisions", "snapshots", "inputs",
                  "lock_in_decisions", "lock_in_decision_results")
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "restored.sqlite3"
            shutil.copy2(baseline, copy)
            os.chmod(copy, 0o644)
            original = sqlite3.connect(
                f"file:{baseline}?mode=ro&immutable=1", uri=True)
            try:
                before = {table: _table_rows(original, table) for table in tables}
                counts_before = {table: len(rows) for table, rows in before.items()}
            finally:
                original.close()
            db = service.connect(copy)
            try:
                after_first = {table: _table_rows(db, table) for table in tables}
                self.assertEqual(after_first, before)
                self.assertEqual(import_integrity.migrate(db)["applied"], False)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM import_unit_state").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()
            reopened = service.connect(copy)
            try:
                after_second = {table: _table_rows(reopened, table)
                                for table in tables}
                self.assertEqual(after_second, before)
                self.assertEqual({table: len(rows) for table, rows in
                                  after_second.items()}, counts_before)
                self.assertEqual(reopened.execute(
                    "SELECT COUNT(*) FROM import_unit_migrations").fetchone()[0], 1)
            finally:
                reopened.close()


class ImportIntegritySavepointTest(unittest.TestCase):
    def test_nested_savepoints_unique_rollback_and_deferred_commit(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "nested.db")
            try:
                with import_integrity.unit_savepoint(db, "same") as outer:
                    service._put(db, "nested:outer", {"stage": "outer"})
                    with import_integrity.unit_savepoint(db, "same") as inner:
                        self.assertNotEqual(outer, inner)
                        service._put(db, "nested:inner", {"stage": "inner"})
                        raise RuntimeError("inner rollback")
            except RuntimeError:
                pass
            # The inner failure propagated out of the outer block too, so both
            # are rolled back; now verify inner-only rollback with a catch.
            db.rollback()
            with import_integrity.unit_savepoint(db, "same") as outer2:
                service._put(db, "nested:outer", {"stage": "outer"})
                try:
                    with import_integrity.unit_savepoint(db, "same") as inner2:
                        self.assertNotEqual(outer2, inner2)
                        service._put(db, "nested:inner", {"stage": "inner"})
                        raise RuntimeError("inner only")
                except RuntimeError:
                    pass
                service._put(db, "nested:after", {"stage": "after"})
            db.commit()
            names = {row[0] for row in db.execute(
                "SELECT name FROM inputs WHERE name LIKE 'nested:%'")}
            self.assertEqual(names, {"nested:outer", "nested:after"})
            # A nested atomic unit neither commits nor leaks state when an
            # outer savepoint rolls back.
            now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
            with self.assertRaises(RuntimeError):
                with import_integrity.unit_savepoint(db, "outer_wrap"):
                    with import_integrity.atomic_import_unit(
                            db, "unit:nested", "test_unit", subject="n",
                            now=now) as unit:
                        service._put(db, "nested:unit", {"ok": True})
                        unit.set_stage("write")
                        unit.set_metadata({"rows": 1})
                    raise RuntimeError("outer abort")
            db.rollback()
            self.assertIsNone(service._get(db, "nested:unit"))
            self.assertIsNone(import_integrity.load_state(db, "unit:nested"))
            # Deferred commit proxy suppresses commit too; outer owner decides.
            if HAS_REVISION_STORE:
                from . import revision_store
                proxy = revision_store.deferred_commit(db)
                with self.assertRaises(RuntimeError):
                    with import_integrity.unit_savepoint(db, "outer_proxy"):
                        with import_integrity.atomic_import_unit(
                                proxy, "unit:proxy", "test_unit", subject="p",
                                now=now) as unit:
                            service._put(proxy, "nested:proxy", {"ok": True})
                            unit.set_stage("write")
                        self.assertIsNotNone(
                            import_integrity.load_state(proxy, "unit:proxy"))
                        raise RuntimeError("outer proxy abort")
                db.rollback()
                self.assertIsNone(import_integrity.load_state(db, "unit:proxy"))
                self.assertIsNone(service._get(db, "nested:proxy"))
            # A normal top-level unit commits data and state together.
            with import_integrity.atomic_import_unit(
                    db, "unit:top", "test_unit", subject="t", now=now) as unit:
                service._put(db, "nested:top", {"ok": True})
                unit.set_stage("write")
                unit.set_metadata({"rows": 2})
            state = import_integrity.load_state(db, "unit:top")
            self.assertEqual(state["status"], "ok")
            self.assertFalse(state["retry_pending"])
            self.assertEqual(service._get(db, "nested:top"), {"ok": True})
            self.assertEqual(state["metadata"]["rows"], 2)
            db.close()

    def test_unit_metadata_partitions_row_counts_and_failure_retry(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "unit.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                # Partial outcome auto-qualified from missing required partition.
                with import_integrity.atomic_import_unit(
                        db, "scan:1", "scan", subject="1", now=now,
                        required_partitions=["player_game_logs",
                                             "team_game_logs"],
                        available_partitions=["player_game_logs"],
                        missing_partitions=["team_game_logs"]) as unit:
                    unit.set_stage("metadata")
                    unit.set_metadata({"partitions": ["player_game_logs"]})
                state = import_integrity.load_state(db, "scan:1")
                self.assertEqual(state["status"], "partial")
                self.assertTrue(state["retry_pending"])
                self.assertIn("team_game_logs", state["retry_reason"])
                self.assertEqual(import_integrity.pending_units(db)[0]["unit_id"],
                                 "scan:1")
                # Row-count shortfall also qualifies partial.
                with import_integrity.atomic_import_unit(
                        db, "scan:2", "scan", subject="2", now=now) as unit:
                    unit.set_counts(row_count=3, expected_row_count=5)
                    unit.set_metadata({"rows": 3})
                state2 = import_integrity.load_state(db, "scan:2")
                self.assertEqual(state2["status"], "partial")
                self.assertTrue(state2["retry_pending"])
                self.assertEqual(state2["retry_reason"], "incomplete_rows")
                # Failure at a named stage writes no data row, keeps the prior
                # committed metadata and records attempt provenance.
                before_state = import_integrity.load_state(db, "scan:1")
                with self.assertRaises(RuntimeError):
                    with import_integrity.atomic_import_unit(
                            db, "scan:1", "scan", subject="1", now=now,
                            stage="appearances") as unit:
                        service._put(db, "scan:data", {"partial": True})
                        unit.set_stage("closing")
                        raise RuntimeError("closing boom")
                self.assertIsNone(service._get(db, "scan:data"))
                failed = import_integrity.load_state(db, "scan:1")
                self.assertEqual(failed["status"], "failed")
                self.assertTrue(failed["retry_pending"])
                self.assertEqual(failed["last_failed_stage"], "closing")
                self.assertIn("closing boom", failed["last_error"])
                self.assertEqual(failed["attempt"], 2)
                self.assertEqual(failed["metadata"], before_state["metadata"])
                self.assertEqual(failed["source_revision"],
                                 before_state["source_revision"])
                attempts = import_integrity.unit_attempts(db, "scan:1")
                self.assertEqual([a["status"] for a in attempts],
                                 ["rolled_back", "committed"])
                self.assertEqual(attempts[0]["stage"], "closing")
                self.assertTrue(attempts[0]["rolled_back"])
                # Retry succeeds idempotently and clears pending retry state.
                with import_integrity.atomic_import_unit(
                        db, "scan:1", "scan", subject="1", now=now,
                        required_partitions=["player_game_logs",
                                             "team_game_logs"],
                        available_partitions=["player_game_logs",
                                              "team_game_logs"]) as unit:
                    unit.set_stage("metadata")
                    unit.set_metadata({"partitions": ["player_game_logs",
                                                      "team_game_logs"]})
                ok = import_integrity.load_state(db, "scan:1")
                self.assertEqual(ok["status"], "ok")
                self.assertFalse(ok["retry_pending"])
                self.assertEqual(ok["attempt"], 3)
                self.assertNotIn("scan:1",
                                 [row["unit_id"]
                                  for row in import_integrity.pending_units(db)])
            finally:
                db.close()

    def test_failed_metadata_write_rolls_back_data_atomically(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "atomic.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                db.execute(
                    """CREATE TRIGGER a14c_abort_state BEFORE INSERT ON import_unit_state
                       WHEN NEW.status='ok'
                       BEGIN SELECT RAISE(ABORT, 'state metadata boom'); END""")
                db.commit()
                with self.assertRaises(sqlite3.IntegrityError):
                    with import_integrity.atomic_import_unit(
                            db, "atomic:1", "test_unit", subject="a",
                            now=now) as unit:
                        service._put(db, "atomic:data", {"written": True})
                        unit.set_stage("metadata")
                        unit.set_metadata({"rows": 1})
                self.assertIsNone(service._get(db, "atomic:data"))
                state = import_integrity.load_state(db, "atomic:1")
                self.assertEqual(state["status"], "failed")
                self.assertTrue(state["retry_pending"])
                self.assertIn("state metadata boom", state["last_error"])
                db.execute("DROP TRIGGER a14c_abort_state")
                db.commit()
                with import_integrity.atomic_import_unit(
                        db, "atomic:1", "test_unit", subject="a",
                        now=now) as unit:
                    service._put(db, "atomic:data", {"written": True})
                    unit.set_stage("metadata")
                    unit.set_metadata({"rows": 1})
                self.assertEqual(service._get(db, "atomic:data"),
                                 {"written": True})
                self.assertEqual(import_integrity.load_state(
                    db, "atomic:1")["status"], "ok")
            finally:
                db.close()


class ImportIntegrityArchiveTest(unittest.TestCase):
    def _stage_patch(self, stage, season):
        """Return a context manager injecting a failure after the stage wrote."""
        if stage == "appearances":
            original = service._save_appearances

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                raise RuntimeError("appearances stage failure")
            return mock.patch.object(service, "_save_appearances",
                                     side_effect=wrapper)
        if stage == "team_games":
            original = service._save_team_games

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                raise RuntimeError("team_games stage failure")
            return mock.patch.object(service, "_save_team_games",
                                     side_effect=wrapper)
        if stage == "period":
            from . import periods as period_model
            original = period_model.period_coverage_summary

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                raise RuntimeError("period stage failure")
            return mock.patch.object(period_model, "period_coverage_summary",
                                     side_effect=wrapper)
        if stage == "closing":
            original = service._save_closing_evidence

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                raise RuntimeError("closing stage failure")
            return mock.patch.object(service, "_save_closing_evidence",
                                     side_effect=wrapper)
        if stage == "injury":
            from . import injury_report_history
            original = injury_report_history.ingest_edition

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                raise RuntimeError("injury stage failure")
            return mock.patch.object(injury_report_history, "ingest_edition",
                                     side_effect=wrapper)
        if stage == "coverage":
            from . import final_coverage
            original = final_coverage.record_archive_success

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                raise RuntimeError("coverage stage failure")
            return mock.patch.object(final_coverage, "record_archive_success",
                                     side_effect=wrapper)
        if stage == "metadata":
            original = service._put

            def wrapper(db, name, value):
                if name == f"archive:{season}":
                    raise RuntimeError("metadata stage failure")
                return original(db, name, value)
            return mock.patch.object(service, "_put", side_effect=wrapper)
        raise AssertionError(stage)

    def test_archive_failure_in_each_stage_rolls_back_and_retry_recovers(self):
        stages = ["appearances", "team_games", "closing", "metadata"]
        if HAS_PERIODS:
            stages.append("period")
        if HAS_CLOSING_REVISIONS:
            stages.append("closing_revisions")
        if HAS_INJURY_HISTORY:
            stages.append("injury")
        if HAS_FINAL_COVERAGE:
            stages.append("coverage")
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for stage in stages:
                if stage == "closing_revisions":
                    continue  # closing stage already exercises the shared writer
                with self.subTest(stage=stage):
                    db = service.connect(tmp / f"stage-{stage}.db")
                    try:
                        seed_tmp = tmp / f"seed-{stage}"
                        _archive_dir, _seed_now, _reports, _states = \
                            _seed_prior_archive(db, seed_tmp, season=2027)
                        archive = seed_tmp / "archive"
                        # Overwrite the season archive with the corrected payload.
                        _write_archive(archive, 2027, variant=True)
                        before = _snapshot(db)
                        prior_state = import_integrity.load_state(db, "archive:2027")
                        self.assertEqual(prior_state["status"], "ok")
                        failure_time = datetime(2026, 12, 2, 12, 0,
                                                tzinfo=timezone.utc)
                        with self._stage_patch(stage, 2027):
                            _, states = service._import_archive(
                                db, (2027,), failure_time, archive, False, set())
                        self.assertEqual(states[0]["status"], "unavailable")
                        self.assertIn("stage failure", states[0]["error"])
                        _assert_snapshot_equal(self, before, _snapshot(db))
                        failed = import_integrity.load_state(db, "archive:2027")
                        self.assertEqual(failed["status"], "failed")
                        self.assertTrue(failed["retry_pending"])
                        self.assertEqual(failed["last_failed_stage"], stage)
                        self.assertIn("stage failure", failed["last_error"])
                        self.assertEqual(failed["attempt"],
                                         prior_state["attempt"] + 1)
                        self.assertEqual(failed["last_success_at"],
                                         prior_state["last_success_at"])
                        self.assertEqual(failed["source_revision"],
                                         prior_state["source_revision"])
                        attempts = import_integrity.unit_attempts(
                            db, "archive:2027")
                        self.assertTrue(attempts[0]["rolled_back"])
                        self.assertEqual(attempts[0]["stage"], stage)
                        if HAS_FINAL_COVERAGE:
                            from . import final_coverage
                            obs = final_coverage.load_observation(
                                db, "archive:2027")
                            self.assertEqual(obs["status"], "failed")
                            self.assertIn("stage failure", obs["error"])
                            cov = final_coverage.load_coverage(db, "0022600001")
                            self.assertEqual(cov["coverage_status"], "complete")
                        self.assertIn("archive:2027",
                                      [u["unit_id"] for u in
                                       import_integrity.pending_units(db)])
                        # Drop the injected failure and retry idempotently.
                        retry_time = failure_time + timedelta(minutes=5)
                        _, retry_states = service._import_archive(
                            db, (2027,), retry_time, archive, False, set())
                        self.assertEqual(retry_states[0]["status"], "ok")
                        ok = import_integrity.load_state(db, "archive:2027")
                        self.assertEqual(ok["status"], "ok")
                        self.assertFalse(ok["retry_pending"])
                        self.assertEqual(ok["attempt"], failed["attempt"] + 1)
                        updated = service.unpack(db.execute(
                            "SELECT body FROM appearances WHERE game="
                            "'0022600001' AND player='p1'").fetchone()[0])
                        self.assertEqual(updated["pts"], 4)
                        revisions = db.execute(
                            "SELECT COUNT(*) FROM appearance_revisions "
                            "WHERE game='0022600001' AND player='p1'").fetchone()[0]
                        self.assertGreaterEqual(revisions, 1)
                        counts = {
                            table: db.execute(
                                f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                            for table in ("appearances", "appearance_revisions",
                                          "team_games", "closing_evidence")
                        }
                        # A repeat identical import produces no duplicates.
                        _, again_states = service._import_archive(
                            db, (2027,), retry_time + timedelta(minutes=5),
                            archive, False, set())
                        self.assertEqual(again_states[0]["status"], "ok")
                        for table, count in counts.items():
                            if table in ("appearances",):
                                continue
                            self.assertEqual(db.execute(
                                f'SELECT COUNT(*) FROM "{table}"').fetchone()[0],
                                count, table)
                    finally:
                        db.close()

    def test_mid_stage_source_exception_outside_and_inside_unit(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            _write_archive(archive, 2027)
            db = service.connect(tmp / "source.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                with mock.patch.object(
                        sources, "archive_files",
                        side_effect=OSError("download source failure")):
                    _, states = service._import_archive(
                        db, (2027,), now, archive, False, set())
                self.assertEqual(states[0]["status"], "unavailable")
                self.assertIn("download source failure", states[0]["error"])
                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "failed")
                self.assertEqual(state["last_failed_stage"], "source")
                self.assertIn("download source failure", state["last_error"])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances").fetchone()[0], 0)
                self.assertIsNone(service._get(db, "archive:2027"))
                # Source parsing exception inside the unit also rolls back.
                with mock.patch.object(
                        sources, "load_archive",
                        side_effect=RuntimeError("parse source failure")):
                    _, states = service._import_archive(
                        db, (2027,), now + timedelta(minutes=1), archive,
                        False, set())
                self.assertEqual(states[0]["status"], "unavailable")
                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "failed")
                self.assertEqual(state["last_failed_stage"], "source")
                self.assertEqual(state["attempt"], 2)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances").fetchone()[0], 0)
                # Retry succeeds normally.
                _, states = service._import_archive(
                    db, (2027,), now + timedelta(minutes=2), archive,
                    False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertEqual(import_integrity.load_state(
                    db, "archive:2027")["attempt"], 3)
            finally:
                db.close()

    def test_conflicting_payload_rolls_back_and_keeps_conflict_audit(self):
        if not HAS_REVISION_STORE:
            self.skipTest("A13a revision_store not installed in this tree")
        from . import revision_store
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            _write_archive(archive, 2027)
            db = service.connect(tmp / "conflict.db")
            try:
                _seed_prior_archive(db, tmp / "seed", season=2027)
                before = _snapshot(db)
                row1 = {
                    "game": "0022600001", "player": "p9", "date": "2026-11-30",
                    "team": "1", "opponent": "2", "min": 10.0, "pts": 2,
                    "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0, "ftm": 0,
                    "fta": 0, "oreb": 0, "dreb": 0, "ast": 0, "stl": 0,
                    "blk": 0, "tov": 0, "pf": 0, "tf": 0, "ff": 0,
                    "status": "played", "statusSource": "player_game_logs",
                    "statusRaw": "played", "statusCanonical": "played",
                    "statusDocumented": True,
                    "periodEvidence": {
                        "featureVersion": "quarter-period-1",
                        "quarter": {"status": "missing"},
                        "periodCounts": {"status": "missing"},
                    },
                }
                row2 = {**row1, "pts": 4, "fgm": 2, "fga": 2}

                @contextmanager
                def fake_archive_files(season, supplied=None):
                    yield {"player_game_logs": Path("fake.parquet"),
                           "team_game_logs": Path("fake-team.parquet")}

                team_rows = [{
                    "game": "0022600001", "date": "2026-11-30",
                    "team": team, "pace": 100.0, "off_rating": 110.0,
                    "def_rating": 108.0, "opp_tov_per100": 12.0,
                    "opp_misses_per100": 20.0, "opp_fta_per100": 10.0,
                } for team in ("1", "2")]

                def fake_load_archive(paths, cutoff, same_day_finals=(),
                                      *, return_evidence=False):
                    return [row1, row2], {}, team_rows, []

                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                with mock.patch.object(sources, "archive_files",
                                       fake_archive_files), \
                        mock.patch.object(sources, "load_archive",
                                          fake_load_archive):
                    _, states = service._import_archive(
                        db, (2027,), now, tmp, False, set())
                self.assertEqual(states[0]["status"], "unavailable")
                _assert_snapshot_equal(self, before, _snapshot(db))
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM source_revision_conflicts"
                ).fetchone()[0], 1)
                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "failed")
                self.assertTrue(state["retry_pending"])
                # Fix the conflicting duplicate and retry successfully.
                def fixed_load_archive(paths, cutoff, same_day_finals=(),
                                       *, return_evidence=False):
                    return [row1], {}, team_rows, []
                with mock.patch.object(sources, "archive_files",
                                       fake_archive_files), \
                        mock.patch.object(sources, "load_archive",
                                          fixed_load_archive):
                    _, states = service._import_archive(
                        db, (2027,), now + timedelta(minutes=5), tmp, False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertEqual(service.unpack(db.execute(
                    "SELECT body FROM appearances WHERE player='p9'"
                ).fetchone()[0])["pts"], 2)
            finally:
                db.close()

    def test_partial_payload_qualifies_partial_and_retry_is_idempotent(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "partial"
            _write_archive(archive, 2027, team_logs=False)
            db = service.connect(tmp / "partial.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = service._import_archive(
                    db, (2027,), now, archive, False, set())
                self.assertEqual(states[0]["status"], "partial")
                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "partial")
                self.assertTrue(state["retry_pending"])
                self.assertIn("team_game_logs", state["missing_partitions"])
                self.assertIn("archive:2027", [
                    row["unit_id"] for row in import_integrity.pending_units(db)])
                self.assertEqual(service._get(db, "archive:2027")["status"],
                                 "partial")
                if HAS_FINAL_COVERAGE:
                    from . import final_coverage
                    self.assertEqual(final_coverage.load_observation(
                        db, "archive:2027")["status"], "partial")
                # Complete the missing partition and retry at a later time.
                _write_archive(archive, 2027, team_logs=True)
                _, states = service._import_archive(
                    db, (2027,), now + timedelta(minutes=5), archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "ok")
                self.assertFalse(state["retry_pending"])
                self.assertEqual(state["missing_partitions"], [])
                counts = _snapshot(db, ("appearances", "appearance_revisions",
                                        "team_games"))
                _, states = service._import_archive(
                    db, (2027,), now + timedelta(minutes=10), archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                _assert_snapshot_equal(
                    self, counts,
                    _snapshot(db, ("appearances", "appearance_revisions",
                                   "team_games")))
                self.assertEqual(service._get(db, "archive:2027")["status"], "ok")
                # Empty rows reject rather than reporting success.
                before = _snapshot(db)
                with mock.patch.object(
                        sources, "load_archive",
                        return_value=([], {}, [], [])):
                    _, states = service._import_archive(
                        db, (2027,), now + timedelta(minutes=15), archive,
                        False, set())
                self.assertEqual(states[0]["status"], "unavailable")
                _assert_snapshot_equal(self, before, _snapshot(db))
            finally:
                db.close()

    def test_nested_archive_unit_inside_outer_savepoint(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            _write_archive(archive, 2027)
            db = service.connect(tmp / "nested-archive.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                with self.assertRaises(RuntimeError):
                    with import_integrity.unit_savepoint(db, "outer_import"):
                        _, states = service._import_archive(
                            db, (2027,), now, archive, False, set())
                        self.assertEqual(states[0]["status"], "ok")
                        self.assertEqual(db.execute(
                            "SELECT COUNT(*) FROM appearances").fetchone()[0], 11)
                        raise RuntimeError("outer refresh aborted")
                db.rollback()
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances").fetchone()[0], 0)
                self.assertIsNone(service._get(db, "archive:2027"))
                self.assertIsNone(import_integrity.load_state(db, "archive:2027"))
                # Inner archive failure inside a nested savepoint keeps outer
                # writes and records failure provenance when the outer commits.
                service._put(db, "outer:keep", {"keep": True})
                with import_integrity.unit_savepoint(db, "outer_failure"):
                    with mock.patch.object(
                            service, "_save_closing_evidence",
                            side_effect=RuntimeError("inner stage boom")):
                        _, states = service._import_archive(
                            db, (2027,), now, archive, False, set())
                    self.assertEqual(states[0]["status"], "unavailable")
                    self.assertEqual(service._get(db, "outer:keep"),
                                     {"keep": True})
                db.commit()
                self.assertEqual(service._get(db, "outer:keep"), {"keep": True})
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances").fetchone()[0], 0)
                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "failed")
                self.assertEqual(state["last_failed_stage"], "closing")
                self.assertTrue(state["retry_pending"])
            finally:
                db.close()

    def test_archive_skip_requires_settled_unit_state(self):
        if not (HAS_FINAL_COVERAGE and HAS_PERIODS and HAS_CLOSING_REVISIONS):
            self.skipTest("full period/closing/coverage archive stack unavailable")
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            _write_archive(archive, 2026, game_id="0022500001",
                           day="2026-01-15")
            _write_archive(archive, 2027, team_logs=True)
            db = service.connect(tmp / "skip.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = service._import_archive(
                    db, (2026,), now, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertTrue(import_integrity.unit_settled(db, "archive:2026"))
                requested = []

                @contextmanager
                def tracked_files(season, supplied=None):
                    requested.append(season)
                    files = {
                        table: archive / f"fantasy-{table}-{season}.parquet"
                        for table in sources.TABLES
                    }
                    yield {key: value for key, value in files.items()
                           if value.is_file()}
                # Older settled season is skipped without reading its archive.
                with mock.patch.object(sources, "archive_files", tracked_files):
                    _, states = service._import_archive(
                        db, (2026, 2027), now + timedelta(minutes=5),
                        None, False, set())
                self.assertEqual(requested, [2027])
                self.assertEqual(states[0]["status"], "saved")
                # A failed/partial unit state must force the season to retry.
                requested.clear()
                with self.assertRaises(RuntimeError):
                    with import_integrity.atomic_import_unit(
                            db, "archive:2026", "archive_season",
                            subject="2026", now=now) as unit:
                        unit.set_stage("coverage")
                        raise RuntimeError("prior retry pending")
                self.assertFalse(import_integrity.unit_settled(db, "archive:2026"))
                with mock.patch.object(sources, "archive_files", tracked_files):
                    service._import_archive(
                        db, (2026, 2027), now + timedelta(minutes=6),
                        None, False, set())
                self.assertIn(2026, requested)
                self.assertTrue(import_integrity.unit_settled(db, "archive:2026"))
            finally:
                db.close()

    def test_existing_rows_survive_and_no_repeated_full_history_on_repair(self):
        if not HAS_FINAL_COVERAGE:
            self.skipTest("A14a final_coverage not installed in this tree")
        from . import final_coverage
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "repair.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                games = [_schedule_game("g1")]
                # First successful official final, then a failing fetch, then a
                # targeted repair without any archive/full-history access.
                result = service.repair_final_coverage(
                    db, ["g1"], now=now, schedule_games=games,
                    fetch=lambda game: _payload("g1"))
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["pendingAfter"], 0)
                first_body = db.execute(
                    "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
                ).fetchone()[0]
                first_rev_count = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                # A failed retry keeps known-good rows and leaves backlog pending.
                calls = {"count": 0}

                def failing_fetch(game):
                    calls["count"] += 1
                    raise OSError("temporary official feed outage")
                with mock.patch.object(
                        sources, "archive_files",
                        side_effect=AssertionError("archive must not be read")), \
                        mock.patch.object(
                            service, "_import_archive",
                            side_effect=AssertionError("full history import")), \
                        mock.patch.object(
                            final_coverage, "catch_up_finals",
                            wraps=final_coverage.catch_up_finals) as catch_spy:
                    failed = service.repair_final_coverage(
                        db, ["g1"], now=now + timedelta(minutes=1),
                        schedule_games=games, fetch=failing_fetch)
                self.assertEqual(calls["count"], 1)
                self.assertEqual(failed["status"], "partial")
                backlog = final_coverage.load_backlog(db, "g1")
                self.assertEqual(backlog["state"], "pending")
                self.assertGreaterEqual(backlog["attempts"], 1)
                self.assertIn("temporary official feed outage",
                              backlog["last_error"])
                self.assertEqual(db.execute(
                    "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
                ).fetchone()[0], first_body)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    first_rev_count)
                # Successful targeted repair resolves the backlog; archive was
                # never requested and existing old revision remains immutable.
                with mock.patch.object(
                        sources, "archive_files",
                        side_effect=AssertionError("archive must not be read")), \
                        mock.patch.object(
                            service, "_import_archive",
                            side_effect=AssertionError("full history import")), \
                        mock.patch.object(
                            sources, "http_json",
                            side_effect=AssertionError("unexpected HTTP")):
                    repaired = service.repair_final_coverage(
                        db, ["g1"], now=now + timedelta(minutes=2),
                        schedule_games=games, fetch=lambda game: _payload("g1"))
                self.assertEqual(repaired["status"], "ok")
                self.assertEqual(repaired["pendingAfter"], 0)
                backlog = final_coverage.load_backlog(db, "g1")
                self.assertEqual(backlog["state"], "resolved")
                self.assertEqual(final_coverage.load_observation(
                    db, "nba_final:g1")["attempts"], 3)
                cov = final_coverage.load_coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["verified_final"], 1)
                # One archive season repair touches only that season.
                archive = tmp / "archive"
                _write_archive(archive, 2027)
                requested = []

                @contextmanager
                def tracking_archive_files(season, supplied=None):
                    requested.append(season)
                    yield {"player_game_logs": archive /
                           f"fantasy-player_game_logs-{season}.parquet"}
                with mock.patch.object(sources, "archive_files",
                                       tracking_archive_files), \
                        mock.patch.object(sources, "load_archive",
                                          return_value=([], {}, [], [])):
                    service.repair_archive_season(
                        db, 2027, now=now + timedelta(minutes=3),
                        archive_dir=archive, offline=False)
                self.assertEqual(requested, [2027])
            finally:
                db.close()

    def test_normal_explicit_refresh_rolls_back_failed_archive_and_retries(self):
        from . import calibration
        try:
            from .test_replay_origin import build_refresh_fixture
        except Exception as error:
            self.skipTest(f"refresh fixture unavailable: {error}")
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.db")
            try:
                fixture = build_refresh_fixture(db)
                raw_schedule, schedule_known = service._get(db, "schedule")
                # The archive fixture contains only 0022600001.  Keep the
                # shared synthetic schedule's other game scheduled so the
                # archive is complete for this retry test.
                for game_date in raw_schedule["leagueSchedule"]["gameDates"]:
                    for game in game_date.get("games") or []:
                        if str(game.get("gameId")) == "0022600901":
                            game["gameStatus"] = 1
                service._put(db, "schedule", [raw_schedule, schedule_known])
                db.commit()
                issued = service.ts(fixture["issued"])
                archive = tmp / "archive"
                _write_archive(archive, 2027)
                fitted = {
                    "through": fixture["coverage"],
                    "modelVersion": service.VERSION,
                    "matchupEnabled": False, "historicalWeight": 0.0,
                    "cdf": None, "countStats": [], "boxScoreCountStats": [],
                }

                @contextmanager
                def patch_environment():
                    with mock.patch.object(
                            sources, "league_inputs",
                            return_value=(fixture["settings"], fixture["rosters"],
                                          fixture["directory"], "owner1")), \
                            mock.patch.object(
                                sources, "player_directory",
                                return_value={"12345": "Test Player",
                                              "99999": "Other Player"}), \
                            mock.patch.object(
                                sources, "build_identity",
                                return_value=(fixture["people"],
                                              fixture["bySleeper"])), \
                            mock.patch.object(
                                calibration, "fit_release",
                                return_value=fitted):
                        yield
                original_closing = service._save_closing_evidence

                def failing_closing(*args, **kwargs):
                    original_closing(*args, **kwargs)
                    raise RuntimeError("refresh archive closing failure")
                before_counts = {
                    "appearances": db.execute(
                        "SELECT COUNT(*) FROM appearances").fetchone()[0]
                }
                with patch_environment(), \
                        mock.patch.object(service, "_save_closing_evidence",
                                          side_effect=failing_closing):
                    service.refresh(
                        db, "L", "tester", roster="7", now=issued,
                        archive_dir=archive, offline=True)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances WHERE game='0022600001'"
                ).fetchone()[0], 0)
                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "failed")
                self.assertTrue(state["retry_pending"])
                self.assertEqual(state["last_failed_stage"], "closing")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0], 1)
                first_snapshot = db.execute(
                    "SELECT issued, body FROM snapshots").fetchone()
                # Retry through the ordinary explicit refresh entry point.
                later = issued + timedelta(hours=1)
                with patch_environment():
                    service.refresh(
                        db, "L", "tester", roster="7", now=later,
                        archive_dir=archive, offline=True)
                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "ok")
                self.assertFalse(state["retry_pending"])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances WHERE game='0022600001'"
                ).fetchone()[0], 11)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0], 2)
                preserved = db.execute(
                    "SELECT issued, body FROM snapshots WHERE issued=?",
                    (first_snapshot[0],)).fetchone()
                self.assertEqual(preserved[1], first_snapshot[1])
                self.assertGreater(db.execute(
                    "SELECT COUNT(*) FROM appearances").fetchone()[0],
                    before_counts["appearances"])
            finally:
                db.close()

    def test_manual_refresh_only_no_pruning_or_auto_fetch_on_read(self):
        from . import retention
        self.assertIsNone(retention.resolve_retention_days(None))
        # Read-only snapshot/audit entry points must not import or refresh.
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "read.db")
            try:
                with mock.patch.object(
                        sources, "http_json",
                        side_effect=AssertionError("network on read")), \
                        mock.patch.object(
                            sources, "archive_files",
                            side_effect=AssertionError("archive on read")):
                    audit = service.import_integrity_audit(db)
                    self.assertEqual(audit["pending"], 0)
                    self.assertEqual(audit["attempts"], 0)
                    self.assertEqual(
                        import_integrity.migration_status(db)["name"],
                        import_integrity.MIGRATION_NAME)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
