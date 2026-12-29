"""Regression tests for saved forecast reads."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from http.server import ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import copy
import hashlib
import http.client
import importlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings

from . import absence_pilot
from . import closing
from . import final_coverage as fc
from . import form
from . import form_validation
from . import lock_in
from . import profile_donors
from . import replay_labels as rt
from . import replay_origin as ro
from . import retention
from . import revision_store
from . import schedule
from . import scorecard
from . import service
from . import snapshot_identity
from . import test_grading_consumers as tgc
from . import weekly_gate
from .context import TeamHistory
from .service import connect
from .service import pack


# Utc cutoff snapshots

NOON = "2026-12-01T12:00:00+00:00"
OFFSET_11 = "2026-12-01T13:00:00+02:00"  # 11:00 UTC; lexically after noon
BETWEEN = "2026-12-01T11:30:00+00:00"    # first visible between 11:00 and noon
BACKUP_PATH = (
    "/home/aether/Documents/fantasy/fantasy-projections/data/backups/"
    "player-projections-main-backup-20261224-183136.sqlite3")


def _snapshot_body(issued, *, game="g1", player="p1", league="1",
                   roster="7"):
    return json.dumps({
        "leagueId": str(league),
        "rosterId": str(roster),
        "issuedAt": issued,
        "roster": [{"playerId": str(player)}],
        "forecasts": {
            str(player): [{"gameId": str(game), "issuedAt": issued}],
        },
    }).encode()


def _minimal_db(path, *, snapshots=True, appearances=True,
                appearance_revisions=True, team_games=True, inputs=True):
    db = sqlite3.connect(path)
    if snapshots:
        db.executescript("""
          CREATE TABLE snapshots (
            league TEXT NOT NULL, roster TEXT NOT NULL, issued TEXT NOT NULL,
            body BLOB NOT NULL, PRIMARY KEY(league, roster, issued));
        """)
    if appearances:
        db.executescript("""
          CREATE TABLE appearances (
            game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL,
            body BLOB NOT NULL, known_from TEXT NOT NULL DEFAULT '',
            PRIMARY KEY(game, player));
        """)
    if appearance_revisions:
        db.executescript("""
          CREATE TABLE appearance_revisions (
            game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL,
            known_from TEXT NOT NULL, known_until TEXT NOT NULL,
            body BLOB NOT NULL, PRIMARY KEY(game, player, known_from));
        """)
    if team_games:
        db.executescript("""
          CREATE TABLE team_games (
            game TEXT NOT NULL, team TEXT NOT NULL, body BLOB NOT NULL,
            PRIMARY KEY(game, team));
        """)
    if inputs:
        db.executescript("""
          CREATE TABLE inputs (name TEXT PRIMARY KEY, body BLOB NOT NULL);
        """)
    return db


def _add_snapshot(db, issued, *, league="1", roster="7", game="g1",
                  player="p1"):
    db.execute(
        "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
        (str(league), str(roster), str(issued),
         _snapshot_body(issued, game=game, player=player,
                        league=league, roster=roster)))


def _add_appearance(db, game, known_from, *, player="p1",
                    day="2026-12-01"):
    db.execute(
        "INSERT OR REPLACE INTO appearances(game,player,date,body,known_from) "
        "VALUES (?,?,?,?,?)",
        (str(game), str(player), day, b"{}", str(known_from)))


def _add_revision(db, game, known_from, *, player="p1",
                  known_until="", day="2026-12-01"):
    db.execute(
        "INSERT OR REPLACE INTO appearance_revisions"
        "(game,player,date,known_from,known_until,body) "
        "VALUES (?,?,?,?,?,?)",
        (str(game), str(player), day, str(known_from), str(known_until),
         b"{}"))


class ReplayDefaultCutoffUtcTest(unittest.TestCase):
    def test_snapshot_offset_default_cutoff_noon_and_replay_inclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "replay_cutoff.db")
            try:
                _add_snapshot(db, NOON, league="1", roster="7",
                              game="g-noon")
                _add_snapshot(db, OFFSET_11, league="1", roster="8",
                              game="g-offset")
                row = tgc.row_for("2026-12-01", "g1", player="p1")
                row["team"] = "DEN"
                row["opponent"] = "LAL"
                service._save_appearances(db, [row], BETWEEN)
                db.commit()

                info = rt.default_grade_cutoff(db)
                self.assertEqual(info["value"], NOON)
                self.assertEqual(info["rawValue"], NOON)
                self.assertEqual(info["source"], "latest_snapshot_issued")
                self.assertTrue(info["authoritativeCutoff"])
                self.assertFalse(info["dateOnly"])
                self.assertEqual(info["semantics"],
                                 "exact_utc_timestamp_inclusive_cutoff")
                self.assertEqual(info["selectionContractVersion"],
                                 rt.CUTOFF_SELECTION_CONTRACT_VERSION)
                self.assertEqual(info["invalidTimestampCounts"], {
                    "snapshots": 0, "appearances": 0,
                    "appearance_revisions": 0, "schedule": 0})

                explicit = rt.default_grade_cutoff(db, explicit=NOON)
                self.assertEqual(explicit["source"], "explicit_grade_cutoff")
                self.assertEqual(explicit["rawValue"], NOON)
                for field in ("value", "boundary", "effective", "dateOnly",
                              "semantics", "authoritativeCutoff"):
                    self.assertEqual(info[field], explicit[field], field)
                alias = rt.default_grade_cutoff(
                    db, explicit="2026-12-01T14:00:00+02:00")
                self.assertEqual(alias["value"], NOON)

                weights = dict(tgc.SELECTED_WEIGHTS)
                default_label = rt.resolve_target_label(
                    db=db, game_id="g1", player_id="p1",
                    target_date="2026-12-01", scoring_weights=weights,
                    grade_cutoff=info["value"])
                explicit_label = rt.resolve_target_label(
                    db=db, game_id="g1", player_id="p1",
                    target_date="2026-12-01", scoring_weights=weights,
                    grade_cutoff=explicit["value"])
                early_label = rt.resolve_target_label(
                    db=db, game_id="g1", player_id="p1",
                    target_date="2026-12-01", scoring_weights=weights,
                    grade_cutoff="2026-12-01T11:00:00+00:00")
                self.assertEqual(default_label["labelStatus"],
                                 rt.LABEL_AUTHORITATIVE)
                self.assertEqual(default_label["labelStatus"],
                                 explicit_label["labelStatus"])
                self.assertEqual(default_label["labelValue"],
                                 explicit_label["labelValue"])
                self.assertIsNotNone(default_label["labelValue"])
                self.assertNotEqual(early_label["labelStatus"],
                                    rt.LABEL_AUTHORITATIVE)
                self.assertEqual(early_label["reason"],
                                 "LABEL_KNOWN_AFTER_GRADE_CUTOFF")
            finally:
                db.close()

    def test_explicit_date_only_and_malformed_behavior_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _minimal_db(Path(tmp) / "explicit.db")
            try:
                date_only = rt.default_grade_cutoff(
                    db, explicit="2026-12-01")
                self.assertTrue(date_only["dateOnly"])
                self.assertFalse(date_only["authoritativeCutoff"])
                self.assertEqual(
                    date_only["value"], "2026-12-01T23:59:59.999999+00:00")
                self.assertEqual(
                    date_only["semantics"],
                    "conservative_end_of_day_inclusive_date_only_cutoff")
                self.assertEqual(date_only["rawValue"], "2026-12-01")
                with self.assertRaises(ValueError):
                    rt.default_grade_cutoff(db, explicit="not-a-timestamp")
            finally:
                db.close()

    def test_equivalent_utc_alias_tie_keeps_deterministic_stored_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _minimal_db(Path(tmp) / "aliases.db")
            try:
                # Both aliases are the same noon UTC instant, lexically above
                # the older offset row.
                _add_snapshot(db, "2026-12-01T12:00:00Z", roster="7")
                _add_snapshot(db, "2026-12-01T13:00:00+01:00", roster="8")
                _add_snapshot(db, OFFSET_11, roster="9")
                info = rt.default_grade_cutoff(db)
                self.assertEqual(info["value"], NOON)
                # utc_order ties break deterministically by descending stored
                # text; the original stored identity is retained verbatim.
                self.assertEqual(info["rawValue"],
                                 "2026-12-01T13:00:00+01:00")
                self.assertEqual(info["source"], "latest_snapshot_issued")

                db.execute("DELETE FROM snapshots")
                _add_snapshot(db, "2026-12-01T12:00:00+00:00", roster="7")
                _add_snapshot(db, "2026-12-01T12:00:00Z", roster="8")
                z_info = rt.default_grade_cutoff(db)
                self.assertEqual(z_info["value"], NOON)
                self.assertEqual(z_info["rawValue"],
                                 "2026-12-01T12:00:00Z")
            finally:
                db.close()

    def test_appearance_and_revision_fallback_order_utc_and_skip_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Recorded appearance fallback: offset row is lexically larger but
            # an earlier instant.
            db = _minimal_db(Path(tmp) / "appearance.db")
            try:
                _add_appearance(db, "g-noon", NOON)
                _add_appearance(db, "g-offset", OFFSET_11)
                info = rt.default_grade_cutoff(db)
                self.assertEqual(info["value"], NOON)
                self.assertEqual(info["rawValue"], NOON)
                self.assertEqual(info["source"],
                                 "latest_recorded_appearance_known_from")
            finally:
                db.close()

            # Equivalent aliases and malformed timestamps in snapshots and
            # appearances are ordered/skipped explicitly.
            db = _minimal_db(Path(tmp) / "appearance_invalid.db")
            try:
                _add_snapshot(db, "zzz-malformed", league="2", roster="1")
                _add_appearance(db, "g-malformed", "2026-13-99")
                _add_appearance(db, "g-alias-a", "2026-12-01T12:00:00Z")
                _add_appearance(db, "g-alias-b",
                                "2026-12-01T13:00:00+01:00")
                _add_appearance(db, "g-offset", OFFSET_11)
                info = rt.default_grade_cutoff(db)
                self.assertEqual(info["value"], NOON)
                self.assertEqual(info["rawValue"],
                                 "2026-12-01T13:00:00+01:00")
                self.assertEqual(info["source"],
                                 "latest_recorded_appearance_known_from")
                self.assertEqual(info["invalidTimestampCounts"]["snapshots"],
                                 1)
                self.assertEqual(info["invalidTimestampCounts"]["appearances"],
                                 1)
            finally:
                db.close()

            # Appearance revision fallback orders normalized observations and
            # does not promote malformed revision text.
            db = _minimal_db(Path(tmp) / "revision.db")
            try:
                _add_appearance(db, "g-bad-current", "not-a-timestamp")
                _add_revision(db, "r-noon", NOON)
                _add_revision(db, "r-offset", OFFSET_11)
                _add_revision(db, "r-malformed", "9999-not-a-date")
                info = rt.default_grade_cutoff(db)
                self.assertEqual(info["value"], NOON)
                self.assertEqual(info["rawValue"], NOON)
                self.assertEqual(info["source"],
                                 "latest_appearance_revision_known_from")
                self.assertEqual(info["invalidTimestampCounts"]["appearances"],
                                 1)
                self.assertEqual(
                    info["invalidTimestampCounts"]["appearance_revisions"], 1)
            finally:
                db.close()

    def test_date_only_missing_and_all_malformed_inputs_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _minimal_db(Path(tmp) / "date_only.db")
            try:
                _add_appearance(
                    db, "g-date-only", "2026-12-02", player="p1")
                _add_appearance(
                    db, "g-exact", "2026-12-01T23:59:59+00:00",
                    player="p2")
                info = rt.default_grade_cutoff(db)
                self.assertEqual(info["rawValue"], "2026-12-02")
                self.assertTrue(info["dateOnly"])
                self.assertFalse(info["authoritativeCutoff"])
                self.assertEqual(info["value"],
                                 "2026-12-02T23:59:59.999999+00:00")
                self.assertEqual(info["semantics"],
                                 "conservative_end_of_day_inclusive_date_only_cutoff")
                self.assertEqual(info["source"],
                                 "latest_recorded_appearance_known_from")
            finally:
                db.close()

            # Missing DB / empty inputs preserve the existing execution-clock
            # diagnostic fallback.
            info = rt.default_grade_cutoff(None)
            self.assertEqual(info["source"], "execution_clock_fallback")
            self.assertIsNone(info["rawValue"])
            self.assertTrue(info["value"].endswith("+00:00"))

            db = _minimal_db(Path(tmp) / "all_bad.db")
            try:
                _add_snapshot(db, "bad-snapshot", league="2", roster="1")
                _add_appearance(db, "g-bad", "bad-appearance")
                _add_revision(db, "r-bad", "bad-revision")
                malformed_schedule = {"knownFrom": "bad-schedule"}
                info = rt.default_grade_cutoff(
                    db, schedule=malformed_schedule)
                self.assertEqual(info["source"], "execution_clock_fallback")
                self.assertIsNone(info["rawValue"])
                self.assertEqual(info["invalidTimestampCounts"], {
                    "snapshots": 1, "appearances": 1,
                    "appearance_revisions": 1, "schedule": 1})

                # Valid schedule fallback is canonicalized but keeps its raw
                # stored identity and skips an earlier malformed schedule.
                db.execute("DELETE FROM snapshots")
                db.execute("DELETE FROM appearances")
                db.execute("DELETE FROM appearance_revisions")
                schedule = {
                    "knownFrom": "2026-12-03T00:00:00+02:00"}
                info = rt.default_grade_cutoff(db, schedule=schedule)
                self.assertEqual(info["source"], "schedule_known_from")
                self.assertEqual(info["value"],
                                 "2026-12-02T22:00:00+00:00")
                self.assertEqual(info["rawValue"],
                                 "2026-12-03T00:00:00+02:00")
            finally:
                db.close()


class SnapshotSelectorUtcTest(unittest.TestCase):
    def test_recent_snapshot_context_rows_limit_uses_actual_newest_instants(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "snapshot_context.db")
            try:
                # 24 older actual instants (20:00..20:23Z Dec 1) with
                # lexically high +05:00 spellings.
                for index in range(24):
                    stamp = f"2026-12-02T01:{index:02d}:00+05:00"
                    _add_snapshot(db, stamp, league="1", roster=str(index),
                                  game=f"old{index}",
                                  player=f"p-old{index}")
                # 4 genuinely newest instants with lexically low UTC spellings.
                for offset in (0, 10, 20, 30):
                    stamp = f"2026-12-01T23:{offset:02d}:00+00:00"
                    _add_snapshot(db, stamp, league="1",
                                  roster=f"new-{offset}",
                                  game=f"new{offset}",
                                  player=f"p-new{offset}")
                # Malformed and lexically maximal timestamp must never displace
                # a valid newest row.
                _add_snapshot(db, "zzzz-malformed", league="2", roster="bad",
                              game="g-invalid", player="p-invalid")
                db.commit()

                rows = fc._recent_snapshot_context_rows(db)
                self.assertEqual(len(rows), 24)
                self.assertEqual(rows[0][0], "2026-12-01T23:30:00+00:00")
                self.assertEqual(
                    [row[0] for row in rows[:4]],
                    ["2026-12-01T23:30:00+00:00",
                     "2026-12-01T23:20:00+00:00",
                     "2026-12-01T23:10:00+00:00",
                     "2026-12-01T23:00:00+00:00"])
                # Original stored identities are retained verbatim.
                self.assertTrue(any(
                    row[0] == "2026-12-02T01:23:00+05:00" for row in rows))

                schedulegames = [
                    {"id": f"new{offset}", "date": "2026-12-02"}
                    for offset in (0, 10, 20, 30)
                ] + [{"id": f"old{index}", "date": "2026-12-02"}
                     for index in range(24)]
                context = fc._priority_context(db, schedulegames)
                for offset in (0, 10, 20, 30):
                    self.assertIn(f"new{offset}", context["snapshotGames"])
                    self.assertIn(f"p-new{offset}", context["focusPlayers"])
                self.assertIn("old23", context["snapshotGames"])
                self.assertNotIn("old0", context["snapshotGames"])
                self.assertNotIn("p-old0", context["focusPlayers"])
                priority, reason = fc._priority_for_game(
                    {"id": "new30", "date": "2026-12-02"},
                    None, [], [], context)
                self.assertEqual((priority, reason), (300, "recent_roster"))

                # Integration through the schedule-coverage backlog writer.
                result = fc.sync_schedule_coverage(
                    db, [{
                        "gameId": "new30", "date": "2026-12-02",
                        "tipoff": "2026-12-02T23:00:00Z", "status": 1,
                        "homeTeamId": "teamA", "awayTeamId": "teamB",
                        "home": "H", "away": "A", "postponed": False,
                        "cancelled": False,
                        "source": "synthetic_d07_schedule",
                    }],
                    datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
                    focus_players=["p-new10"])
                backlog = fc.load_backlog(db, "new30")
                self.assertEqual(backlog["priority"], 300)
                self.assertEqual(backlog["priority_class"], "recent_roster")
                self.assertGreaterEqual(result["backlog"]["pending"], 1)
            finally:
                db.close()

    def test_recent_snapshot_context_tie_date_only_and_invalid_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _minimal_db(Path(tmp) / "context_edges.db",
                             appearances=False, appearance_revisions=False,
                             team_games=False, inputs=False)
            try:
                # Equivalent aliases tie by descending stored text; date-only
                # parses at UTC midnight and malformed rows are skipped.
                _add_snapshot(db, "2026-12-01T12:00:00Z", roster="1")
                _add_snapshot(db, "2026-12-01T13:00:00+01:00", roster="2")
                _add_snapshot(db, "2026-12-02", roster="3")
                _add_snapshot(db, "not-a-timestamp", roster="4")
                db.commit()
                rows = fc._recent_snapshot_context_rows(db)
                self.assertEqual(
                    [row[0] for row in rows],
                    ["2026-12-02", "2026-12-01T13:00:00+01:00",
                     "2026-12-01T12:00:00Z"])

                # All-invalid rows yield an ordinary empty context; no crash.
                db.execute("DELETE FROM snapshots")
                _add_snapshot(db, "bad-1", roster="1")
                _add_snapshot(db, "", roster="2")
                db.commit()
                self.assertEqual(fc._recent_snapshot_context_rows(db), [])
                context = fc._priority_context(
                    db, [{"id": "g1", "date": "2026-12-02"}])
                self.assertEqual(context["snapshotGames"], set())
                self.assertEqual(context["focusPlayers"], set())

                # Empty table and absent table preserve diagnostic behavior.
                db.execute("DELETE FROM snapshots")
                db.commit()
                self.assertEqual(fc._recent_snapshot_context_rows(db), [])
                db.execute("DROP TABLE snapshots")
                db.commit()
                context = fc._priority_context(
                    db, [{"id": "g1", "date": "2026-12-02"}],
                    focus_players=["p-focus"])
                self.assertEqual(context["snapshotGames"], set())
                self.assertEqual(context["focusPlayers"], {"p-focus"})
            finally:
                db.close()

    def test_absence_pilot_snapshot_selection_utc_order_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _minimal_db(Path(tmp) / "absence_store.db")
            try:
                # Noon UTC beats 11:00 UTC expressed as 13:00+02:00.
                _add_snapshot(db, NOON, league="1", roster="7")
                _add_snapshot(db, OFFSET_11, league="1", roster="7")
                # Another scope's newer snapshot must not leak into the
                # requested league/roster selection.
                newer_other_scope = "2026-12-02T00:00:00+00:00"
                _add_snapshot(db, newer_other_scope, league="2", roster="9")
                db.commit()
                store = absence_pilot.load_store(
                    db, completed_through="2026-12-02",
                    league="1", roster="7")
                self.assertEqual(store["snapshotIssued"], NOON)

                # Deterministic alias tie keeps original stored identity.
                db.execute("DELETE FROM snapshots")
                _add_snapshot(db, "2026-12-01T12:00:00Z",
                              league="1", roster="7")
                _add_snapshot(db, "2026-12-01T13:00:00+01:00",
                              league="1", roster="7")
                db.commit()
                store = absence_pilot.load_store(
                    db, completed_through="2026-12-02",
                    league="1", roster="7")
                self.assertEqual(store["snapshotIssued"],
                                 "2026-12-01T13:00:00+01:00")

                # Enough snapshots (> LIMIT 1) prove selection uses actual
                # newest instants rather than lexical SQL order.
                db.execute("DELETE FROM snapshots")
                for index in range(24):
                    _add_snapshot(
                        db, f"2026-12-02T00:{index:02d}:00+02:00",
                        league="1", roster="7")
                actual_newest = "2026-12-01T23:00:00+00:00"
                _add_snapshot(db, actual_newest, league="1", roster="7")
                _add_snapshot(db, "zzzz-malformed", league="1", roster="7")
                db.commit()
                store = absence_pilot.load_store(
                    db, completed_through="2026-12-02",
                    league="1", roster="7")
                self.assertEqual(store["snapshotIssued"], actual_newest)

                # All malformed / empty / missing snapshots remain diagnostic.
                db.execute("DELETE FROM snapshots")
                _add_snapshot(db, "not-a-timestamp", league="1", roster="7")
                db.commit()
                self.assertIsNone(absence_pilot.load_store(
                    db, completed_through="2026-12-02",
                    league="1", roster="7")["snapshotIssued"])
                db.execute("DELETE FROM snapshots")
                db.commit()
                self.assertIsNone(absence_pilot.load_store(
                    db, completed_through="2026-12-02",
                    league="1", roster="7")["snapshotIssued"])
                db.execute("DROP TABLE snapshots")
                db.commit()
                self.assertIsNone(absence_pilot.load_store(
                    db, completed_through="2026-12-02",
                    league="1", roster="7")["snapshotIssued"])
            finally:
                db.close()

    @unittest.skipUnless(
        os.environ.get("FANTASY_PROJECTIONS_BASELINE_DB")
        or Path(BACKUP_PATH).is_file(),
        "consistent baseline backup unavailable")
    def test_restored_backup_cutoff_and_replay_inclusion_with_synthetic_rows(self):
        source_path = (os.environ.get("FANTASY_PROJECTIONS_BASELINE_DB")
                       or BACKUP_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            restored = Path(tmp) / "restored.sqlite3"
            shutil.copyfile(source_path, restored)
            target = sqlite3.connect(restored)
            try:
                noon = "2026-12-20T12:00:00+00:00"
                offset_11 = "2026-12-20T13:00:00+02:00"
                _add_snapshot(target, noon, league="d07L", roster="1",
                              game="d07-g-noon")
                _add_snapshot(target, offset_11, league="d07L", roster="2",
                              game="d07-g-offset")
                row = tgc.row_for("2026-12-20", "d07-replay",
                                  player="d07-player")
                row["team"] = "DEN"
                row["opponent"] = "LAL"
                revision_store.save_appearances(
                    target, [row], "2026-12-20T11:30:00+00:00")
                target.commit()

                info = rt.default_grade_cutoff(target)
                self.assertEqual(info["value"], noon)
                self.assertEqual(info["source"], "latest_snapshot_issued")
                explicit = rt.default_grade_cutoff(target, explicit=noon)
                for field in ("value", "boundary", "effective", "dateOnly",
                              "semantics", "authoritativeCutoff"):
                    self.assertEqual(info[field], explicit[field], field)

                weights = dict(tgc.SELECTED_WEIGHTS)
                default_label = rt.resolve_target_label(
                    db=target, game_id="d07-replay",
                    player_id="d07-player", target_date="2026-12-20",
                    scoring_weights=weights, grade_cutoff=info["value"])
                explicit_label = rt.resolve_target_label(
                    db=target, game_id="d07-replay",
                    player_id="d07-player", target_date="2026-12-20",
                    scoring_weights=weights, grade_cutoff=noon)
                early_label = rt.resolve_target_label(
                    db=target, game_id="d07-replay",
                    player_id="d07-player", target_date="2026-12-20",
                    scoring_weights=weights,
                    grade_cutoff="2026-12-20T11:00:00+00:00")
                self.assertEqual(default_label["labelStatus"],
                                 rt.LABEL_AUTHORITATIVE)
                self.assertEqual(default_label["labelValue"],
                                 explicit_label["labelValue"])
                self.assertNotEqual(early_label["labelStatus"],
                                    rt.LABEL_AUTHORITATIVE)
                top_rows = fc._recent_snapshot_context_rows(target, limit=2)
                self.assertEqual([row[0] for row in top_rows], [noon, offset_11])
            finally:
                target.close()


# Readonly reads

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "task5"
SNAPSHOT_ISSUED = "2026-12-20T12:00:00+00:00"
APPEARANCE_KNOWN_FROM = "2026-12-22T00:00:00+00:00"
LEGACY_CLI_ROUTES = (
    ["projections", "--league", "1", "--roster", "7"],
    ["player-lookup", "--league", "1", "--roster", "7", "--player", "101"],
    ["player-lookup", "--league", "1", "--roster", "7", "--name", "Probe"],
    ["player-history", "--league", "1", "--roster", "7", "--player", "101"],
    ["evaluate", "--league", "1"],
    ["scorecard", "--league", "1"],
    ["schedule", "show", "--league", "1"],
    ["closing-audit"],
    ["closing-evidence-at", "--as-of", "2026-12-22T00:00:00+00:00"],
    ["final-coverage-audit"],
    ["period-audit"],
    ["lock-in", "list-evidence"],
)
READONLY_CLI_ROUTES = (
    ["projections", "--league", "1", "--roster", "7"],
    ["player-history", "--league", "1", "--roster", "7", "--player", "101"],
    ["evaluate", "--league", "1"],
    ["scorecard", "--league", "1"],
    ["schedule", "show", "--league", "1"],
    ["closing-audit"],
    ["closing-evidence-at", "--as-of", "2026-12-22T00:00:00+00:00"],
    ["final-coverage-audit"],
    ["period-audit"],
)
API_ROUTES = (
    "/api/v1/leagues/1/rosters/7/projections",
    "/api/v1/leagues/1/players/search?q=Probe",
    "/api/v1/leagues/1/players/101/projections",
    "/api/v1/leagues/1/players/101/history",
    "/api/v1/leagues/1/evaluation",
    "/api/v1/leagues/1/scorecard",
    "/api/v1/leagues/1/schedule",
    "/api/v1/leagues/1/closing",
)


def tempdir(prefix="d09-"):
    return TemporaryDirectory(prefix=prefix)


def snapshot_payload():
    return {
        "schemaVersion": 1,
        "modelVersion": "m1",
        "scoringVersion": "s1",
        "leagueId": "1",
        "rosterId": "7",
        "issuedAt": SNAPSHOT_ISSUED,
        "dataThrough": "2026-12-19",
        "currentWeek": 8,
        "scoringWeights": {"pts": 1.0},
        "people": {"101": {"id": "101", "name": "Probe Player",
                            "team": "BOS", "nbaTeamId": "1610612738"}},
        "forecasts": {"101": [{
            "gameId": "0022600001", "date": "2026-12-21",
            "tipoff": "2026-12-21T23:00:00+00:00", "week": 8,
            "forecastBasis": "assumes_playing", "projectedFpts": 25.0,
        }]},
        "results": {"101": []},
        "roster": [{"playerId": "101"}],
    }


def appearance_row():
    return {
        "game": "0022600001", "player": "101", "date": "2026-12-21",
        "team": "BOS", "opponent": "LAL", "min": 30, "pts": 25,
        "fgm": 9, "fga": 18, "fg3m": 2, "fg3a": 6, "ftm": 5, "fta": 5,
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 2,
        "pf": 2, "status": "played", "starter": True,
        "disciplineVerified": True,
    }


def make_migrated_db(path, *, missing_coverage=True):
    db = service.connect(path)
    try:
        snapshot = snapshot_payload()
        db.execute("INSERT INTO snapshots(league,roster,issued,body) VALUES (?,?,?,?)",
                   ("1", "7", snapshot["issuedAt"], pack(snapshot)))
        service._save_appearances(db, [appearance_row()], APPEARANCE_KNOWN_FROM)
        if missing_coverage:
            db.execute("DELETE FROM appearance_coverage")
        db.commit()
    finally:
        db.close()


def make_legacy_db(path):
    """Readable old schema: base tables without additive revision sidecars."""
    db = sqlite3.connect(path)
    try:
        db.executescript("""
          CREATE TABLE appearances (
            game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL,
            body BLOB NOT NULL, PRIMARY KEY(game, player)
          ) WITHOUT ROWID;
          CREATE TABLE team_games (
            game TEXT NOT NULL, team TEXT NOT NULL, body BLOB NOT NULL,
            PRIMARY KEY(game, team)
          ) WITHOUT ROWID;
          CREATE TABLE snapshots (
            league TEXT NOT NULL, roster TEXT NOT NULL, issued TEXT NOT NULL,
            body BLOB NOT NULL, PRIMARY KEY(league, roster, issued)
          ) WITHOUT ROWID;
          CREATE TABLE inputs (
            name TEXT PRIMARY KEY, body BLOB NOT NULL
          ) WITHOUT ROWID;
          CREATE TABLE scorecard_inputs (
            league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
            game TEXT NOT NULL, date TEXT, week INTEGER,
            scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
            forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
            lead_hours REAL NOT NULL, forecast_basis TEXT NOT NULL,
            scoring_weights TEXT NOT NULL, quantiles TEXT NOT NULL,
            draws BLOB NOT NULL, recorded_at TEXT NOT NULL,
            PRIMARY KEY(league, roster, player, game, scoring_version,
                        model_version, issued_at)
          ) WITHOUT ROWID;
          CREATE TABLE scorecard_records (
            league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
            game TEXT NOT NULL, date TEXT NOT NULL, week INTEGER,
            scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
            forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
            lead_hours REAL NOT NULL, actual_fpts REAL NOT NULL,
            quantiles TEXT NOT NULL, probabilities TEXT NOT NULL,
            crps REAL NOT NULL, median_abs_error REAL NOT NULL,
            recorded_at TEXT NOT NULL,
            PRIMARY KEY(league, roster, player, game, scoring_version,
                        model_version, issued_at)
          ) WITHOUT ROWID;
        """)
        snapshot = snapshot_payload()
        db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                   ("1", "7", snapshot["issuedAt"], pack(snapshot)))
        db.execute("INSERT INTO appearances VALUES (?,?,?,?)",
                   ("0022600001", "101", "2026-12-21", pack(appearance_row())))
        db.execute("INSERT INTO team_games VALUES (?,?,?)",
                   ("0022600001", "BOS",
                    pack({"game": "0022600001", "team": "BOS",
                          "date": "2026-12-21", "pace": 100.0})))
        db.commit()
    finally:
        db.close()


def file_and_table_state(path):
    path = Path(path)
    if not path.exists():
        return {"exists": False,
                "files": sorted(os.listdir(path.parent)) if path.parent.exists() else []}
    directory = path.parent
    files = {}
    for name in sorted(os.listdir(directory)):
        item = directory / name
        if item.is_file():
            stat = item.stat()
            files[name] = {
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
            }
    db = sqlite3.connect(f"file:{path.resolve()}?mode=ro&immutable=1", uri=True)
    try:
        tables = [row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        counts = {}
        for table in tables:
            try:
                counts[table] = db.execute(
                    f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            except sqlite3.Error:
                counts[table] = "error"
    finally:
        db.close()
    return {"exists": True, "files": files, "counts": counts}


def run_cli(args, *, timeout=120):
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(ROOT),
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return subprocess.run(
        [sys.executable, "-m", "fantasy_projections", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


def start_api_server(path):
    cli_main = importlib.import_module("fantasy_projections.__main__")
    server = ThreadingHTTPServer(("127.0.0.1", 0), cli_main.handler(str(path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def stop_api_server(server, thread):
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def api_get(server, url):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
    try:
        connection.request("GET", url)
        response = connection.getresponse()
        body = response.read()
        return response.status, body
    finally:
        connection.close()


class D09ReadonlyReadTests(unittest.TestCase):
    maxDiff = None

    def test_connect_readonly_is_actual_readonly_and_preserves_file_state(self):
        with tempdir("d09-ro-") as tmp:
            path = Path(tmp) / "db.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            db = service.connect_readonly(path)
            try:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_coverage").fetchone()[0],
                    0)
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute("CREATE TABLE forbidden_read_write(x)")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0], 1)
            finally:
                db.close()
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(sorted(os.listdir(tmp)), ["db.sqlite3"])

    def test_absent_database_stays_absent_for_cli_and_api(self):
        with tempdir("d09-absent-") as tmp:
            path = Path(tmp) / "nested" / "missing.sqlite3"
            result = run_cli(["--db", str(path), "projections",
                              "--league", "1", "--roster", "7"])
            self.assertEqual(result.returncode, 1)
            error = json.loads(result.stderr)
            self.assertEqual(error["code"], service.DATABASE_NOT_FOUND)
            self.assertIn("does not exist", error["error"])
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())

            server, thread = start_api_server(path)
            try:
                status, body = api_get(server, API_ROUTES[0])
            finally:
                stop_api_server(server, thread)
            self.assertEqual(status, 404)
            payload = json.loads(body)
            self.assertEqual(payload["code"], service.DATABASE_NOT_FOUND)
            self.assertIn("does not exist", payload["error"])
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())

            with self.assertRaises(service.DatabaseNotFoundError) as caught:
                service.connect_readonly(path)
            self.assertEqual(caught.exception.code, service.DATABASE_NOT_FOUND)

    def test_uninitialized_or_incompatible_schema_is_precise_migration_required(self):
        with tempdir("d09-schema-") as tmp:
            empty_path = Path(tmp) / "empty.sqlite3"
            sqlite3.connect(empty_path).close()
            before_empty = file_and_table_state(empty_path)
            result = run_cli(["--db", str(empty_path), "projections",
                              "--league", "1", "--roster", "7"])
            self.assertEqual(result.returncode, 1)
            error = json.loads(result.stderr)
            self.assertEqual(error["code"], service.DATABASE_MIGRATION_REQUIRED)
            self.assertIn("snapshots", error["details"]["missingTables"])
            self.assertEqual(file_and_table_state(empty_path), before_empty)

            server, thread = start_api_server(empty_path)
            try:
                status, body = api_get(server, API_ROUTES[0])
            finally:
                stop_api_server(server, thread)
            self.assertEqual(status, 404)
            payload = json.loads(body)
            self.assertEqual(payload["code"], service.DATABASE_MIGRATION_REQUIRED)
            self.assertIn("missingTables", payload["details"])
            self.assertEqual(file_and_table_state(empty_path), before_empty)

            incompatible = Path(tmp) / "old-incompatible.sqlite3"
            raw = sqlite3.connect(incompatible)
            try:
                raw.execute(
                    "CREATE TABLE snapshots (league TEXT, roster TEXT, issued TEXT)")
                raw.execute(
                    "CREATE TABLE appearances (game TEXT, player TEXT, date TEXT)")
                raw.commit()
            finally:
                raw.close()
            before_bad = file_and_table_state(incompatible)
            with self.assertRaises(service.DatabaseMigrationRequiredError) as caught:
                service.connect_readonly(incompatible)
            self.assertEqual(caught.exception.code,
                             service.DATABASE_MIGRATION_REQUIRED)
            self.assertEqual(caught.exception.details["missingColumns"],
                             {"appearances": ["body"], "snapshots": ["body"]})
            bad_cli = run_cli(["--db", str(incompatible), "projections",
                               "--league", "1", "--roster", "7"])
            self.assertEqual(bad_cli.returncode, 1)
            bad_error = json.loads(bad_cli.stderr)
            self.assertEqual(bad_error["code"], service.DATABASE_MIGRATION_REQUIRED)
            self.assertEqual(file_and_table_state(incompatible), before_bad)

    def test_cli_read_routes_return_saved_projections_without_mutation(self):
        with tempdir("d09-cli-") as tmp:
            path = Path(tmp) / "db.sqlite3"
            reference = Path(tmp) / "reference.sqlite3"
            make_migrated_db(path)
            make_migrated_db(reference, missing_coverage=False)
            # Explicit writable connect restores missing coverage on the
            # reference copy only; the ordinary read path never backfills.
            ref_db = service.connect(reference)
            try:
                self.assertEqual(
                    ref_db.execute("SELECT COUNT(*) FROM appearance_coverage").fetchone()[0],
                    1)
            finally:
                ref_db.close()
            before = file_and_table_state(path)
            reference_projection = run_cli([
                "--db", str(reference), "projections",
                "--league", "1", "--roster", "7"])
            self.assertEqual(reference_projection.returncode, 0)
            reference_payload = json.loads(reference_projection.stdout)

            for args in LEGACY_CLI_ROUTES:
                result = run_cli(["--db", str(path), *args])
                self.assertEqual(result.returncode, 0,
                                 f"{args}: {result.stderr[-500:]}")
                payload = json.loads(result.stdout)
                self.assertIsInstance(payload, dict)
                if args[:1] == ["projections"]:
                    self.assertEqual(payload, reference_payload)
                    self.assertIn("Probe Player", result.stdout)
                    self.assertEqual(payload["players"][0]["games"][0]
                                     ["projectedFpts"], 25.0)
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(after["counts"]["appearance_coverage"], 0)
            self.assertEqual(sorted(os.listdir(tmp)),
                             ["db.sqlite3", "reference.sqlite3"])

    def test_http_get_routes_at_boundary_do_not_mutate_or_backfill(self):
        with tempdir("d09-api-") as tmp:
            path = Path(tmp) / "db.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            server, thread = start_api_server(path)
            try:
                for route in API_ROUTES:
                    status, body = api_get(server, route)
                    self.assertEqual(status, 200, f"{route}: {body[:300]}")
                    payload = json.loads(body)
                    self.assertIsInstance(payload, dict)
                    if route.endswith("/rosters/7/projections"):
                        self.assertIn("Probe Player", body.decode())
                        self.assertEqual(
                            payload["players"][0]["games"][0]["projectedFpts"],
                            25.0)
                        self.assertEqual(payload["issuedAt"], SNAPSHOT_ISSUED)
            finally:
                stop_api_server(server, thread)
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(after["counts"]["appearance_coverage"], 0)
            self.assertEqual(sorted(os.listdir(tmp)), ["db.sqlite3"])

    def test_readonly_database_file_and_directory_support_reads(self):
        with tempdir("d09-readonly-fs-") as tmp:
            directory = Path(tmp) / "store"
            directory.mkdir()
            path = directory / "db.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            os.chmod(path, 0o444)
            os.chmod(directory, 0o555)
            try:
                for args in READONLY_CLI_ROUTES:
                    result = run_cli(["--db", str(path), *args])
                    self.assertEqual(result.returncode, 0,
                                     f"{args}: {result.stderr[-500:]}")
                server, thread = start_api_server(path)
                try:
                    for route in API_ROUTES:
                        status, body = api_get(server, route)
                        self.assertEqual(status, 200,
                                         f"{route}: {body[:300]}")
                finally:
                    stop_api_server(server, thread)
            finally:
                os.chmod(directory, 0o755)
                os.chmod(path, 0o644)
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(after["counts"]["appearance_coverage"], 0)

    def test_legacy_readable_schema_routes_and_optional_tables(self):
        with tempdir("d09-legacy-") as tmp:
            path = Path(tmp) / "legacy.sqlite3"
            make_legacy_db(path)
            before = file_and_table_state(path)
            for args in LEGACY_CLI_ROUTES:
                result = run_cli(["--db", str(path), *args])
                self.assertEqual(result.returncode, 0,
                                 f"{args}: {result.stderr[-500:]}")
                json.loads(result.stdout)
            # Lock-In tables are an additive optional subsystem: the read
            # either works or reports precise migration-required without
            # mutating the legacy schema.
            lock_list = run_cli(["--db", str(path), "lock-in", "list",
                                 "--league", "1"])
            if lock_list.returncode == 0:
                self.assertIsInstance(json.loads(lock_list.stdout), dict)
            else:
                error = json.loads(lock_list.stderr)
                self.assertEqual(error["code"],
                                 service.DATABASE_MIGRATION_REQUIRED)
            server, thread = start_api_server(path)
            try:
                for route in API_ROUTES:
                    status, body = api_get(server, route)
                    self.assertEqual(status, 200, f"{route}: {body[:300]}")
            finally:
                stop_api_server(server, thread)
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(before["counts"], after["counts"])
            self.assertNotIn("appearance_coverage", after["counts"])
            self.assertNotIn("appearance_revisions", after["counts"])
            self.assertNotIn("schedule_revisions", after["counts"])
            self.assertNotIn("final_game_coverage", after["counts"])
            self.assertNotIn("closing_evidence_meta", after["counts"])
            # Direct read helpers tolerate absent optional sidecars.
            db = service.connect_readonly(path)
            try:
                audit = service.period_audit(db)
                self.assertEqual(audit["revisions"]["distinctRevisions"], 0)
                self.assertEqual(audit["current"]["rows"], 1)
                final_audit = service.final_coverage_audit(db)
                self.assertEqual(final_audit["coverage"]["total"], 0)
                self.assertEqual(service.closing_audit(db)["evidence"]["rows"], 0)
                self.assertEqual(service.import_integrity_audit(db)["units"], 0)
                self.assertEqual(schedule.schedule_state(db, league="1")["revisions"], [])
                history = service.player_history(
                    db, service.snapshot(db, "1", "7"), "101", 10,
                    "appearances")
                self.assertEqual(history["player"]["id"], "101")
                self.assertIn("appearanceCoverage", history)
            finally:
                db.close()
            self.assertEqual(file_and_table_state(path), before)

    def test_explicit_backfill_runs_only_through_writable_migration_owner(self):
        with tempdir("d09-backfill-") as tmp:
            path = Path(tmp) / "restored.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            db = service.connect_readonly(path)
            try:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_coverage").fetchone()[0],
                    0)
            finally:
                db.close()
            self.assertEqual(file_and_table_state(path), before)

            writable = service.connect(path)
            try:
                rows = writable.execute(
                    "SELECT game, player, first_known_from FROM appearance_coverage"
                ).fetchall()
            finally:
                writable.close()
            self.assertEqual(rows, [("0022600001", "101", APPEARANCE_KNOWN_FROM)])

            # Direct migration-owner call on a writable restored copy.
            raw = sqlite3.connect(path)
            try:
                raw.execute("DELETE FROM appearance_coverage")
                raw.commit()
                service.initialize_schema(raw)
                raw.commit()
                rows = raw.execute(
                    "SELECT game, player, first_known_from FROM appearance_coverage"
                ).fetchall()
            finally:
                raw.close()
            self.assertEqual(rows, [("0022600001", "101", APPEARANCE_KNOWN_FROM)])

    def test_live_wal_rows_visible_to_readonly_connection(self):
        with tempdir("d09-wal-") as tmp:
            path = Path(tmp) / "wal.sqlite3"
            make_migrated_db(path)
            writer = sqlite3.connect(path)
            try:
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute(
                    "INSERT INTO inputs(name, body) VALUES (?, ?)",
                    ("d09:live-wal", pack({"ok": True})))
                writer.commit()
                wal = Path(str(path) + "-wal")
                self.assertTrue(wal.exists() and wal.stat().st_size > 0)
                reader = service.connect_readonly(path)
                try:
                    row = reader.execute(
                        "SELECT body FROM inputs WHERE name=?",
                        ("d09:live-wal",)).fetchone()
                    self.assertIsNotNone(row)
                    self.assertEqual(service.unpack(row[0]), {"ok": True})
                finally:
                    reader.close()
            finally:
                writer.close()

    def test_failed_backfill_does_not_mask_read_result(self):
        with tempdir("d09-readonly-backfill-") as tmp:
            path = Path(tmp) / "db.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            # Simulate an unwritable DB where a migration would fail; the
            # read-only connection still serves the saved snapshot.
            os.chmod(path, 0o444)
            try:
                result = run_cli(["--db", str(path), "projections",
                                  "--league", "1", "--roster", "7"])
                self.assertEqual(result.returncode, 0, result.stderr[-500:])
                self.assertIn("Probe Player", result.stdout)
            finally:
                os.chmod(path, 0o644)
            self.assertEqual(file_and_table_state(path), before)

    def test_schedule_parse_and_validate_do_not_create_absent_database(self):
        with tempdir("d09-schedule-") as tmp:
            path = Path(tmp) / "absent" / "schedule.sqlite3"
            nba = run_cli([
                "--db", str(path), "schedule", "parse-nba",
                "--file", str(FIXTURES / "nba_schedule_raw_2027.json")])
            self.assertEqual(nba.returncode, 0, nba.stderr[-500:])
            self.assertEqual(json.loads(nba.stdout)["season"], "2027")
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())
            boundaries = run_cli([
                "--db", str(path), "schedule", "validate-boundaries",
                "--file", str(FIXTURES / "boundaries_2027.json")])
            self.assertEqual(boundaries.returncode, 0, boundaries.stderr[-500:])
            self.assertTrue(json.loads(boundaries.stdout)["valid"])
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())

    def test_form_validation_main_closes_connection_and_preserves_transactions(self):
        with tempdir("d09-form-validation-") as tmp:
            path = Path(tmp) / "validation.sqlite3"
            db = service.connect(path)
            try:
                db.execute("CREATE TABLE d09_probe_marker (label TEXT NOT NULL)")
                db.commit()
            finally:
                db.close()
            captured = []
            original_connect = form_validation.service.connect
            original_run = form_validation.run_validation

            def recording_connect(value):
                connection = original_connect(value)
                captured.append(connection)
                return connection

            def successful_run(connection, **kwargs):
                connection.execute(
                    "INSERT INTO d09_probe_marker VALUES ('success')")
                return {"ok": True}

            def failing_run(connection, **kwargs):
                connection.execute(
                    "INSERT INTO d09_probe_marker VALUES ('failure')")
                raise RuntimeError("validation boom")

            form_validation.service.connect = recording_connect
            try:
                form_validation.run_validation = successful_run
                output = StringIO()
                with redirect_stdout(output):
                    form_validation.main(
                        ["--db", str(path), "--skip-tuning"])
                self.assertEqual(json.loads(output.getvalue()), {"ok": True})
                success_connection = captured[-1]
                with self.assertRaises(sqlite3.ProgrammingError):
                    success_connection.execute("SELECT 1").fetchone()

                form_validation.run_validation = failing_run
                with self.assertRaises(RuntimeError) as raised:
                    with redirect_stdout(StringIO()):
                        form_validation.main(
                            ["--db", str(path), "--skip-tuning"])
                self.assertEqual(str(raised.exception), "validation boom")
                failure_connection = captured[-1]
                with self.assertRaises(sqlite3.ProgrammingError):
                    failure_connection.execute("SELECT 1").fetchone()
            finally:
                form_validation.service.connect = original_connect
                form_validation.run_validation = original_run

            check = sqlite3.connect(path)
            try:
                rows = check.execute(
                    "SELECT label FROM d09_probe_marker ORDER BY rowid").fetchall()
            finally:
                check.close()
            self.assertEqual(rows, [("success",)])


# Forecast cache origin

TARGET_DAY = "2026-12-01"
ORIGIN_A = "2026-12-01T12:00:00+00:00"
ORIGIN_B = "2026-12-01T18:00:00+00:00"
WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
           "to": -1.0, "fg3m": 0.5}
GAME = {"id": "target", "gameId": "target", "week": 10,
        "date": TARGET_DAY, "home": "DEN", "away": "LAL",
        "tipoff": "2026-12-01T23:00:00+00:00"}
PLAYER = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}


def _make_row(index, day, *, player="p1", team="DEN", opponent="LAL",
              minutes=30.0, starter=True, close=True, closing_reconciled=True):
    fgm, fga, fg3m, fg3a, ftm, fta = 7, 16, 2, 5, 3, 4
    row = {
        "game": f"g{index}", "date": day, "player": player, "team": team,
        "opponent": opponent, "min": minutes, "starter": starter,
        "status": "played", "fga": fga, "fgm": fgm, "fg3a": fg3a,
        "fg3m": fg3m, "fta": fta, "ftm": ftm, "oreb": 1, "dreb": 5,
        "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0,
        "ff": 0, "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
    }
    cells = [{"seconds": minutes * 60 / 4, "attempts": [0, 0, 0],
              "makes": [0, 0, 0]} for _ in range(4)]
    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    cells[3]["attempts"] = [fga - fg3a, fg3a, fta]
    cells[3]["makes"] = [fgm - fg3m, fg3m, ftm]
    row["quarter"] = cells
    if closing_reconciled:
        row["closing"] = {
            "version": closing.CLOSING_VERSION,
            "featureVersion": closing.CLOSING_FEATURE_VERSION,
            "reconciled": True,
            "close": bool(close),
            "overtime": False,
            "minutes": 4.0 if close else 1.0,
            "fga": 3 if close else 0,
            "fta": 1 if close else 0,
            "pts": 5 if close else 0,
            "branch": "close" if close else "lopsided",
        }
    return row


def _dates(count=28, start=date(2026, 10, 1), step=2):
    return [(start + timedelta(days=step * index)).isoformat()
            for index in range(count)]


ROWS = [_make_row(index, day, minutes=24.0 + 8.0 * (index % 2),
                  starter=(index % 2 == 0), close=(index % 2 == 0))
        for index, day in enumerate(_dates())]


def _team_rows(days, *, def_rating=108.0, team_pace=100.0, edge=0.0,
               extra=None):
    rows = []
    for index, day in enumerate(days):
        game = f"g{index}"
        for team, opponent, rating in (("DEN", "LAL", def_rating + edge),
                                       ("LAL", "DEN", def_rating + 1.0)):
            rows.append({
                "game": game, "date": day, "team": team, "opponent": opponent,
                "pace": team_pace, "off_rating": 114.0, "def_rating": rating,
                "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
                "opp_fta_per100": 20.0,
            })
    if extra:
        rows.extend(copy.deepcopy(extra))
    return rows


_DATES = _dates()
_BASE_TEAM_ROWS = _team_rows(_DATES)
_BASE_PACE = {}
for _index in range(len(_DATES)):
    _BASE_PACE[(f"g{_index}", "DEN")] = 100.0 + (_index % 3) * 0.5
    _BASE_PACE[(f"g{_index}", "LAL")] = 100.0
_BASE_HMM = form.fit_hmm(
    {"p1": copy.deepcopy(ROWS)}, date(2026, 11, 27), dict(_BASE_PACE))
if _BASE_HMM is None:  # pragma: no cover - deterministic fixture guard
    _BASE_HMM = {
        "version": form.HMM_VERSION,
        "states": ["reduced", "typical", "expanded"],
        "initial": [0.15, 0.60, 0.25],
        "transition": [[0.9, 0.08, 0.02], [0.08, 0.88, 0.04],
                       [0.03, 0.12, 0.85]],
        "transitionDaily": [[0.98, 0.015, 0.005], [0.015, 0.97, 0.015],
                            [0.01, 0.02, 0.97]],
        "typicalGapDays": 2.0, "mu": [2.6, 3.35, 3.8],
        "sigma": [0.25, 0.2, 0.25], "defaultCenter": 3.35,
        "overtimeRate": 0.07, "trainingPlayers": 1, "trainingGames": 28,
        "through": "2026-11-27",
    }
_HMM_JSON = copy.deepcopy(_BASE_HMM)


def _closing_model(coefficients=(0.15, 0.25, 0.10), through="2026-11-26"):
    return {
        "version": closing.CLOSING_VERSION,
        "featureNames": ["intercept", "absRatingEdgePer10", "paceMinus100"],
        "coefficients": list(coefficients),
        "trainingGames": 28, "trainingCloseRate": 0.5, "ridge": 2.0,
        "through": through,
    }


_DEFAULT_HMM = object()


def _evidence(*, origin=ORIGIN_A, player_id="p1", rows=None, team_rows=None,
              team_def=108.0, team_pace=100.0, team_edge=0.0,
              pace_shift=0.0, hmm=_DEFAULT_HMM, role_events=None,
              role_digest="role-digest-a", closing_coeff=(0.15, 0.25, 0.10),
              closing_payload=None, weights=None, scoring_version="d13-score-v1",
              scope=None, evidence_ablations=(), sources_extra=None):
    rows = copy.deepcopy(ROWS if rows is None else rows)
    team_rows = _team_rows(_DATES, def_rating=team_def, team_pace=team_pace,
                           edge=team_edge) if team_rows is None else team_rows
    pace = {key: value + pace_shift for key, value in _BASE_PACE.items()}
    if role_events is None:
        role_events = {player_id: [{
            "player": player_id, "type": "starter",
            "effectiveDate": "2026-11-27",
            "knownFrom": "2026-11-27T00:00:00+00:00",
            "note": "synthetic-role-event",
        }]}
    if hmm is _DEFAULT_HMM:
        hmm_value = copy.deepcopy(_HMM_JSON)
    else:
        hmm_value = hmm
    scope = scope if scope is not None else {
        "contractVersion": "c24-league-season-scope-1",
        "requestedLeague": "L1", "requestedSeason": "2026",
        "requestedRoster": "R1", "leagueId": "L1", "season": "2026",
        "rosterId": "R1",
    }
    sources = {
        "roleEvents": {
            "contractVersion": "c17-role-events-1",
            "selectedEventVersionDigest": role_digest,
            "strictPointInTime": True,
        },
    }
    if sources_extra:
        sources.update(sources_extra)
    return {
        "origin": origin,
        "informationCutoff": origin,
        "knownDateBound": str(origin)[:10],
        "policy": "strict",
        "modelVersion": ro.VERSION,
        "scoringVersion": scoring_version,
        "scoring": dict(WEIGHTS if weights is None else weights),
        "evidenceScope": copy.deepcopy(scope),
        "histories": {player_id: rows},
        "teamHistory": TeamHistory([copy.deepcopy(row) for row in team_rows]),
        "paceByGame": pace,
        "roleEvents": copy.deepcopy(role_events),
        "sources": sources,
        "hmm": hmm_value,
        "closing": (_closing_model(closing_coeff)
                    if closing_payload is None else closing_payload),
        "ablations": list(evidence_ablations),
    }


def _run(evidence, cache=None, *, seed=7, n=32, **overrides):
    internal = {}
    trace = {}
    kwargs = dict(
        player_id="p1", game=dict(GAME), team="DEN", opponent="LAL",
        player=dict(PLAYER), target_date=TARGET_DAY, n=n, seed=seed,
        include_calibration=False, profile_cache=cache,
        internal=internal, trace=trace)
    kwargs.update(overrides)
    result = ro.production_forecast(evidence, **kwargs)
    return result, internal, trace


def _digest(value):
    return ro.canonical_json_sha256(value)


def _summary(evidence, cache=None, **kwargs):
    result, internal, trace = _run(evidence, cache, **kwargs)
    return {
        "digest": _digest(result),
        "draws": list(result.get("_draws") or []),
        "basis": result.get("forecastBasis"),
        "reasonCodes": list(result.get("reasonCodes") or []),
        "projectedFpts": result.get("projectedFpts"),
        "roleModelApplied": bool(result.get("roleModel")),
        "matchupApplied": bool((result.get("matchup") or {}).get(
            "appliedToProjection")),
        "closingApplied": bool(
            (result.get("closingScenarios") or {}).get(
                "appliedToProjection")),
        "role": trace.get("role"),
        "context": trace.get("context"),
        "closing": trace.get("closing"),
        "profileRoleContext": bool(
            (internal.get("profile") or {}).get("roleContext")),
        "closingProbability": internal.get("closingProbability"),
        "matchup": internal.get("matchup"),
    }


def _cache_entries(cache, kind):
    return [key for key in cache
            if isinstance(key, tuple) and len(key) == 3
            and key[0] == ro.PRODUCTION_FORECAST_CACHE_VERSION
            and key[1] == kind]


class D13ForecastCacheIdentityTest(unittest.TestCase):
    def test_shared_cache_matches_fresh_cache_across_origins_both_directions(self):
        base = _evidence()
        revised = _evidence(
            origin=ORIGIN_B, team_def=101.0, team_pace=108.0, pace_shift=2.0,
            role_events={"p1": [{
                "player": "p1", "type": "bench",
                "effectiveDate": "2026-11-27",
                "knownFrom": "2026-11-27T00:00:00+00:00",
                "note": "synthetic-corrected-role",
            }]},
            role_digest="role-digest-b",
            closing_coeff=(0.03, -0.4, -0.15))
        base_fresh = _summary(base)
        revised_fresh = _summary(revised)
        self.assertEqual(base_fresh["basis"], "assumes_playing")
        self.assertEqual(revised_fresh["basis"], "assumes_playing")
        self.assertEqual(base_fresh["role"], "applied")
        self.assertEqual(revised_fresh["role"], "applied")
        self.assertEqual(base_fresh["context"], "applied")
        self.assertEqual(revised_fresh["context"], "applied")
        self.assertEqual(base_fresh["closing"], "applied")
        self.assertEqual(revised_fresh["closing"], "applied")
        # The fixture differing in role/team/closing evidence really changes
        # the fresh forecast in every cached channel.
        self.assertNotEqual(base_fresh["draws"], revised_fresh["draws"])
        self.assertNotEqual(base_fresh["matchup"], revised_fresh["matchup"])
        self.assertNotEqual(base_fresh["closingProbability"],
                            revised_fresh["closingProbability"])

        shared = {}
        self.assertEqual(_summary(base, shared)["digest"],
                         base_fresh["digest"])
        self.assertEqual(_summary(revised, shared)["digest"],
                         revised_fresh["digest"])
        self.assertEqual(len(_cache_entries(shared, "profile")), 2)
        self.assertEqual(len(_cache_entries(shared, "context")), 2)
        self.assertEqual(len(_cache_entries(shared, "closing")), 2)

        reverse = {}
        self.assertEqual(_summary(revised, reverse)["digest"],
                         revised_fresh["digest"])
        self.assertEqual(_summary(base, reverse)["digest"],
                         base_fresh["digest"])
        self.assertEqual(len(_cache_entries(reverse, "profile")), 2)

        # A pure origin change (identical consumed evidence) still cannot
        # retrieve the earlier origin's cached profile/context/closing.
        same_content_later = _evidence(origin=ORIGIN_B)
        shared_origin = {}
        earlier = _summary(base, shared_origin)
        _summary(same_content_later, shared_origin)
        later = _summary(_evidence(origin=ORIGIN_B), {})
        self.assertEqual(
            _summary(_evidence(origin=ORIGIN_B), shared_origin)["digest"],
            later["digest"])
        self.assertEqual(later["basis"], earlier["basis"])
        self.assertEqual(len(_cache_entries(shared_origin, "profile")), 2)

    def test_later_closing_revision_and_same_origin_payload_change(self):
        base = _evidence()
        revised = _evidence(origin=ORIGIN_B,
                            closing_coeff=(0.02, -0.45, -0.2))
        base_fresh = _summary(base)
        revised_fresh = _summary(revised)
        self.assertNotEqual(base_fresh["closingProbability"],
                            revised_fresh["closingProbability"])
        shared = {}
        _summary(base, shared)
        self.assertEqual(_summary(revised, shared)["digest"],
                         revised_fresh["digest"])
        self.assertEqual(len(_cache_entries(shared, "closing")), 2)

        # A revised closing payload for the same origin/rows/team evidence
        # must also bypass the prior closing cache entry.
        same_origin_base = _evidence()
        same_origin_revised = _evidence(
            closing_payload=_closing_model((0.04, -0.35, -0.12), through="2026-11-30"))
        fresh_base = _summary(same_origin_base)
        fresh_revised = _summary(same_origin_revised)
        self.assertNotEqual(fresh_base["closingProbability"],
                            fresh_revised["closingProbability"])
        same_cache = {}
        _summary(same_origin_base, same_cache)
        self.assertEqual(_summary(same_origin_revised, same_cache)["digest"],
                         fresh_revised["digest"])
        self.assertEqual(len(_cache_entries(same_cache, "closing")), 2)

    def test_team_defense_hmm_and_pace_inputs_bind_cache_identities(self):
        origin = ORIGIN_A
        base = _evidence(origin=origin)
        cases = {
            "team_defense": _evidence(origin=origin, team_def=97.0),
            "team_pace": _evidence(origin=origin, team_pace=106.0),
            "pace_map": _evidence(origin=origin, pace_shift=4.0),
            "hmm": _evidence(origin=origin, hmm={
                **_HMM_JSON,
                "mu": [float(v) * 1.12 for v in _HMM_JSON["mu"]],
            }),
        }
        base_fresh = _summary(base)
        shared = {}
        _summary(base, shared)
        baseline_profile_key = ro.forecast_profile_cache_identity(
            base, player_id="p1", target_day=date(2026, 12, 1),
            profile_team="DEN", display_team="DEN", player_team="DEN",
            source_rows=profile_donors.source_rows_digest(
                base["histories"]["p1"], date(2026, 12, 1)),
            include_role=True, role_ablated=False, role_mode="active",
        )["cacheKey"]
        baseline_context_key = ro.forecast_context_cache_identity(
            base, profile_team="DEN", opponent_team="LAL",
            cutoff_day=TARGET_DAY)["cacheKey"]
        for label, evidence in cases.items():
            with self.subTest(label=label):
                fresh = _summary(evidence)
                self.assertEqual(_summary(evidence, shared)["digest"],
                                 fresh["digest"])
                self.assertEqual(fresh["basis"], "assumes_playing")
                profile_identity = ro.forecast_profile_cache_identity(
                    evidence, player_id="p1", target_day=date(2026, 12, 1),
                    profile_team="DEN", display_team="DEN",
                    player_team="DEN",
                    source_rows=profile_donors.source_rows_digest(
                        evidence["histories"]["p1"], date(2026, 12, 1)),
                    include_role=True, role_ablated=False,
                    role_mode="active",
                )
                context_identity = ro.forecast_context_cache_identity(
                    evidence, profile_team="DEN", opponent_team="LAL",
                    cutoff_day=TARGET_DAY)
                if label in {"pace_map", "hmm"}:
                    self.assertNotEqual(profile_identity["cacheKey"],
                                        baseline_profile_key)
                if label in {"team_defense", "team_pace"}:
                    self.assertNotEqual(context_identity["cacheKey"],
                                        baseline_context_key)
                if label == "team_defense":
                    self.assertNotEqual(fresh["matchup"],
                                        base_fresh["matchup"])
                if label in {"pace_map", "hmm"}:
                    _, base_internal, _ = _run(base, {})
                    _, case_internal, _ = _run(evidence, {})
                    base_context = base_internal["roleContext"]
                    case_context = case_internal["roleContext"]
                    if label == "hmm":
                        self.assertNotEqual(
                            base_context["expectedMinutes"],
                            case_context["expectedMinutes"])
                        self.assertNotEqual(
                            base_context["stateProbabilities"],
                            case_context["stateProbabilities"])

    def test_role_event_correction_tombstone_and_lost_hmm_never_reuse(self):
        active = _evidence(role_digest="role-a")
        active_fresh = _summary(active)
        cache = {}
        self.assertEqual(_summary(active, cache)["digest"],
                         active_fresh["digest"])

        corrected_events = {"p1": [{
            "player": "p1", "type": "bench",
            "effectiveDate": "2026-11-27",
            "knownFrom": "2026-11-27T00:00:00+00:00",
            "note": "corrected",
        }]}
        corrected = _evidence(role_events=corrected_events,
                              role_digest="role-b")
        corrected_fresh = _summary(corrected)
        self.assertEqual(_summary(corrected, cache)["digest"],
                         corrected_fresh["digest"])
        self.assertNotEqual(corrected_fresh["draws"], active_fresh["draws"])

        tombstoned = _evidence(role_events={"p1": []},
                               role_digest="role-tombstone")
        tombstone_fresh = _summary(tombstoned)
        self.assertEqual(_summary(tombstoned, cache)["digest"],
                         tombstone_fresh["digest"])
        self.assertNotEqual(tombstone_fresh["digest"], active_fresh["digest"])

        # Losing the HMM must never retrieve the warm role-adjusted profile.
        no_hmm = _evidence(hmm=None)
        no_hmm_fresh = _summary(no_hmm)
        no_hmm_shared = _summary(no_hmm, cache)
        self.assertEqual(no_hmm_shared["digest"], no_hmm_fresh["digest"])
        self.assertEqual(no_hmm_fresh["role"], "unavailable")
        self.assertFalse(no_hmm_fresh["roleModelApplied"])
        self.assertFalse(no_hmm_fresh["profileRoleContext"])

        # Disabling/ablating the role signal behaves like a fresh cache.
        for overrides, expected_status in (
                ({"include_role": False}, "not_requested"),
                ({"ablations": ("role",)}, "ablated"),
                ({"include_role": False, "ablations": ("role",)}, "ablated")):
            with self.subTest(overrides=overrides):
                fresh = _summary(active, **overrides)
                shared = _summary(active, cache, **overrides)
                self.assertEqual(shared["digest"], fresh["digest"])
                self.assertEqual(fresh["role"], expected_status)
                self.assertFalse(fresh["roleModelApplied"])
                self.assertFalse(fresh["profileRoleContext"])

    def test_disabling_or_losing_context_and_closing_never_reuse_cache(self):
        active = _evidence()
        cache = {}
        active_fresh = _summary(active, cache)
        self.assertTrue(active_fresh["context"] == "applied")
        self.assertTrue(active_fresh["closing"] == "applied")

        team_history_missing = _evidence()
        team_history_missing["teamHistory"] = None
        closing_missing = _evidence()
        closing_missing["closing"] = None
        variants = [
            ("context_not_requested", active,
             {"include_context": False}, "not_requested", "applied"),
            ("context_ablated", active,
             {"ablations": ("context",)}, "ablated", "applied"),
            ("closing_not_requested", active,
             {"include_closing": False}, "applied", "not_requested"),
            ("closing_ablated", active,
             {"ablations": ("closing",)}, "applied", "ablated"),
            ("team_history_missing", team_history_missing,
             {}, "unavailable", "unavailable_probability"),
            ("closing_evidence_none", closing_missing, {},
             "applied", "unavailable"),
            ("context_insufficient",
             _evidence(team_rows=_team_rows(_DATES[:2])), {},
             "unavailable_insufficient_games", "unavailable_probability"),
        ]
        for label, evidence, overrides, context_status, closing_status in variants:
            with self.subTest(label=label):
                fresh = _summary(evidence, **overrides)
                shared = _summary(evidence, cache, **overrides)
                self.assertEqual(shared["digest"], fresh["digest"])
                self.assertEqual(fresh["context"], context_status)
                self.assertEqual(fresh["closing"], closing_status)
                if context_status != "applied":
                    self.assertFalse(fresh["matchupApplied"])
                    self.assertIsNone(fresh["matchup"])
                if closing_status != "applied":
                    self.assertFalse(fresh["closingApplied"])

    def test_scoring_scope_ablations_and_canonical_origin_identity(self):
        base = _evidence()
        scope_identity = ro.production_forecast_scope_identity(base)
        self.assertEqual(scope_identity["origin"], ORIGIN_A)
        self.assertEqual(scope_identity["cacheVersion"],
                         ro.PRODUCTION_FORECAST_CACHE_VERSION)
        # Equivalent canonical origin spellings map to one scope identity.
        z_origin = _evidence(origin="2026-12-01T12:00:00Z")
        z_identity = ro.production_forecast_scope_identity(z_origin)
        self.assertEqual(z_identity["identityDigest"],
                         scope_identity["identityDigest"])
        self.assertEqual(z_identity["origin"], ORIGIN_A)
        z_summary_direct = _summary(z_origin)
        z_summary_shared = _summary(z_origin, {})
        self.assertEqual(z_summary_direct["digest"],
                         z_summary_shared["digest"])
        shared_origin = {}
        _summary(base, shared_origin)
        z_fresh = _summary(z_origin)
        z_shared = _summary(z_origin, shared_origin)
        self.assertEqual(z_shared["digest"], z_fresh["digest"])

        # Different league scope and different scoring weights bind keys even
        # when the evidence rows and scoringVersion string match.
        other_scope = _evidence(scope={
            "contractVersion": "c24-league-season-scope-1",
            "requestedLeague": "L2", "requestedSeason": "2026",
            "requestedRoster": "R1", "leagueId": "L2", "season": "2026",
            "rosterId": "R1",
        })
        other_weights = _evidence(weights={**WEIGHTS, "pts": 2.5},
                                  scoring_version="d13-score-v1")
        other_ablations = _evidence(evidence_ablations=("closing_model",))
        for label, evidence in (("scope", other_scope),
                                ("weights", other_weights),
                                ("ablations", other_ablations)):
            with self.subTest(label=label):
                identity = ro.production_forecast_scope_identity(evidence)
                self.assertNotEqual(identity["identityDigest"],
                                    scope_identity["identityDigest"])
                if label == "scope":
                    self.assertNotEqual(identity["scopeDigest"],
                                        scope_identity["scopeDigest"])
                if label == "weights":
                    self.assertNotEqual(identity["scoringWeightsDigest"],
                                        scope_identity["scoringWeightsDigest"])
                fresh = _summary(evidence)
                shared = _summary(evidence, shared_origin)
                self.assertEqual(shared["digest"], fresh["digest"])
        self.assertNotEqual(_summary(other_weights)["projectedFpts"],
                            _summary(base)["projectedFpts"])

        # Equal scope/content across distinct evidence objects reuses one
        # key and returns the identical cached profile object.
        twin = _evidence()
        cache = {}
        first_result, first_internal, _ = _run(base, cache)
        second_result, second_internal, _ = _run(twin, cache)
        self.assertEqual(_digest(first_result), _digest(second_result))
        self.assertIs(second_internal["profile"], first_internal["profile"])
        self.assertEqual(len(_cache_entries(cache, "profile")), 1)

    def test_role_cutoff_matchup_day_and_option_normalization(self):
        target_day = date(2026, 12, 1)
        evidence = _evidence()
        source_rows = profile_donors.source_rows_digest(
            evidence["histories"]["p1"], target_day)
        common = dict(
            evidence=evidence, player_id="p1", target_day=target_day,
            profile_team="DEN", display_team="DEN", player_team="DEN",
            source_rows=source_rows, include_role=True, role_ablated=False,
            role_mode="active")
        implicit = ro.forecast_profile_cache_identity(**common)
        explicit_default = ro.forecast_profile_cache_identity(
            role_cutoff_date=TARGET_DAY, **dict(common))
        explicit_date = ro.forecast_profile_cache_identity(
            role_cutoff_date=target_day, **dict(common))
        self.assertEqual(implicit["cacheKey"], explicit_default["cacheKey"])
        self.assertEqual(implicit["cacheKey"], explicit_date["cacheKey"])
        earlier = ro.forecast_profile_cache_identity(
            role_cutoff_date="2026-11-30", **dict(common))
        self.assertNotEqual(implicit["cacheKey"], earlier["cacheKey"])
        non_active = ro.forecast_profile_cache_identity(
            role_cutoff_date="2026-11-30",
            **{**common, "role_mode": "not_requested"})
        non_active_default = ro.forecast_profile_cache_identity(
            **{**common, "role_mode": "not_requested"})
        self.assertEqual(non_active["cacheKey"],
                         non_active_default["cacheKey"])
        self.assertIsNone(non_active["roleCutoffDate"])

        # Changing role_cutoff_date or matchup_day misses the cache and
        # matches a fresh forecast.
        cache = {}
        _summary(evidence, cache)
        fresh_cutoff = _summary(evidence, {}, role_cutoff_date="2026-11-30")
        shared_cutoff = _summary(evidence, cache, role_cutoff_date="2026-11-30")
        self.assertEqual(shared_cutoff["digest"], fresh_cutoff["digest"])
        fresh_matchup = _summary(evidence, {}, matchup_day="2026-11-30")
        shared_matchup = _summary(evidence, cache, matchup_day="2026-11-30")
        self.assertEqual(shared_matchup["digest"], fresh_matchup["digest"])
        self.assertEqual(
            ro.forecast_context_cache_identity(
                evidence, profile_team="DEN", opponent_team="LAL",
                cutoff_day="2026-11-30")["cacheKey"]
            != ro.forecast_context_cache_identity(
                evidence, profile_team="DEN", opponent_team="LAL",
                cutoff_day=TARGET_DAY)["cacheKey"],
            True)

    def test_legacy_cache_entries_ignored_and_within_origin_reuse(self):
        evidence = _evidence()
        fresh = _summary(evidence)
        source = profile_donors.source_rows_digest(
            evidence["histories"]["p1"], date(2026, 12, 1))
        legacy_cache_base = (
            "p1", TARGET_DAY, "DEN", "DEN", "DEN", True, False, None,
            source["digest"])
        cache = {
            (legacy_cache_base, "profile"): ("stale-role", {"stale": True}),
            ("DEN", "LAL", TARGET_DAY, "context"): {"stale": True},
            ("DEN", "LAL", TARGET_DAY, "closing"): 0.999,
        }
        shared = _summary(evidence, cache)
        self.assertEqual(shared["digest"], fresh["digest"])
        self.assertIn((legacy_cache_base, "profile"), cache)
        self.assertEqual(cache[(legacy_cache_base, "profile")],
                         ("stale-role", {"stale": True}))
        self.assertEqual(len(_cache_entries(cache, "profile")), 1)
        self.assertEqual(len(_cache_entries(cache, "context")), 1)
        self.assertEqual(len(_cache_entries(cache, "closing")), 1)

        # Fixed-seed repeatability and within-origin reuse (profile object
        # reused on a cache hit; a new explicit seed still changes draws).
        result_a, internal_a, _ = _run(evidence, cache)
        result_b, internal_b, _ = _run(evidence, cache)
        self.assertEqual(list(result_a["_draws"]), list(result_b["_draws"]))
        self.assertIs(internal_b["profile"], internal_a["profile"])
        self.assertEqual(len(_cache_entries(cache, "profile")), 1)
        result_seed, internal_seed, _ = _run(evidence, cache, seed=99)
        self.assertIs(internal_seed["profile"], internal_a["profile"])
        self.assertNotEqual(list(result_seed["_draws"]),
                            list(result_a["_draws"]))
        fresh_again = _summary(evidence, {})
        self.assertEqual(fresh_again["digest"], fresh["digest"])

        # Two players on the same team/game/origin share one context and one
        # closing entry while keeping distinct profile entries.
        rows_p2 = copy.deepcopy(ROWS)
        for index, row in enumerate(rows_p2):
            row["player"] = "p2"
            row["game"] = f"p2-g{index}"
        team_rows_p2 = _team_rows(_DATES)
        evidence_p2 = _evidence(player_id="p2", rows=rows_p2,
                                team_rows=team_rows_p2, role_events={})
        shared_pairs = {}
        p1_result, p1_internal, _ = _run(evidence, shared_pairs)
        p2_result, p2_internal, _ = _run(
            evidence_p2, shared_pairs, player_id="p2")
        self.assertEqual(p1_result["forecastBasis"], "assumes_playing")
        self.assertEqual(p2_result["forecastBasis"], "assumes_playing")
        self.assertEqual(len(_cache_entries(shared_pairs, "profile")), 2)
        self.assertEqual(len(_cache_entries(shared_pairs, "context")), 1)
        self.assertEqual(len(_cache_entries(shared_pairs, "closing")), 1)
        self.assertIs(p2_internal["matchup"], p1_internal["matchup"])

    def test_missing_optional_evidence_fields_are_cache_safe(self):
        minimal = {
            "origin": ORIGIN_A,
            "histories": {"p1": copy.deepcopy(ROWS)},
            "teamHistory": None,
            "paceByGame": {},
            "roleEvents": {},
            "hmm": None,
            "closing": None,
            "scoring": WEIGHTS,
        }
        fresh = _summary(minimal)
        cache = {}
        shared = _summary(minimal, cache)
        self.assertEqual(shared["digest"], fresh["digest"])
        identity = ro.production_forecast_scope_identity(minimal)
        self.assertEqual(identity["origin"], ORIGIN_A)
        self.assertEqual(identity["informationCutoff"], ORIGIN_A)
        self.assertEqual(identity["cacheVersion"],
                         ro.PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION)
        self.assertIsNone(identity["scoringVersion"])
        self.assertTrue(identity["scoringWeightsDigest"])
        self.assertEqual(len(_cache_entries(cache, "profile")), 1)
        self.assertEqual(len(_cache_entries(cache, "context")), 0)
        self.assertEqual(len(_cache_entries(cache, "closing")), 0)

    def test_origin_calibration_and_c11_prefix_identity_coordination(self):
        base = _evidence()
        later = _evidence(origin=ORIGIN_B, team_def=104.0)
        # C11 prefix-fit identity is already bound to origin and consumed
        # content: a changed origin cannot reuse a stale fit identity.
        prefix_kwargs = dict(
            through="2026-11-26", bound=TARGET_DAY, policy="strict",
            scoring=WEIGHTS, model_version=ro.VERSION,
            histories=base["histories"], team_history=base["teamHistory"],
            pace_by_game=base["paceByGame"], role_events=base["roleEvents"],
            role_provenance=base["sources"]["roleEvents"],
            scope={"league": "L1", "season": "2026"})
        prefix_a = ro.prefix_calibration_cache_identity(
            origin=ORIGIN_A, **prefix_kwargs)
        prefix_b = ro.prefix_calibration_cache_identity(
            origin=ORIGIN_B, **prefix_kwargs)
        self.assertNotEqual(prefix_a["cacheKey"], prefix_b["cacheKey"])
        self.assertEqual(prefix_a["fitCutoff"], ORIGIN_A)
        self.assertEqual(prefix_b["fitCutoff"], ORIGIN_B)

        # D01a selection/calibration configuration is consumed from the
        # current call's evidence/arm_config and is never cached in the
        # profile/context/closing cache.  Swapping configuration on a warm
        # shared cache must match a fresh forecast with the swapped config.
        configured_a = _evidence()
        configured_a["calibration"] = {
            "source": "configured", "historicalWeight": 0.0,
            "modelVersion": ro.VERSION,
        }
        configured_b = _evidence()
        configured_b["calibration"] = {
            "source": "configured", "historicalWeight": 0.35,
            "modelVersion": ro.VERSION,
        }
        fresh_a, _, trace_a = _run(configured_a, {}, include_calibration=True)
        fresh_b, _, trace_b = _run(configured_b, {}, include_calibration=True)
        self.assertNotEqual(_digest(fresh_a), _digest(fresh_b))
        self.assertEqual(trace_a["calibration"]["status"], "configured")
        self.assertEqual(trace_b["calibration"]["status"], "configured")
        shared = {}
        _run(configured_a, shared, include_calibration=True)
        shared_b, _, trace_shared_b = _run(
            configured_b, shared, include_calibration=True)
        self.assertEqual(_digest(shared_b), _digest(fresh_b))
        self.assertEqual(trace_shared_b["calibration"], trace_b["calibration"])
        # An explicit arm_config override likewise wins over cached state.
        override = {"source": "configured", "historicalWeight": 0.0,
                    "modelVersion": ro.VERSION}
        override_fresh, _, _ = _run(configured_b, {},
                                    include_calibration=True,
                                    arm_config=override)
        override_shared, _, _ = _run(configured_b, shared,
                                     include_calibration=True,
                                     arm_config=override)
        self.assertEqual(_digest(override_shared), _digest(override_fresh))
        self.assertNotEqual(_digest(override_shared), _digest(fresh_b))

    def test_form_comparison_game_day_and_weekly_origin_cache_parity(self):
        # Synthetic form-validation fixture: 24 prior rows plus two games in
        # one week (Monday 2026-12-07 and Wednesday 2026-12-09).  The game-day
        # and rest-of-week origins carry different team rows and closing
        # revisions, sharing one profile_cache inside fantasy_comparison.
        prior_days = _dates(24, start=date(2026, 10, 5), step=2)
        history_rows = [
            _make_row(index, day, minutes=28.0, starter=True,
                      close=(index % 2 == 0))
            for index, day in enumerate(prior_days)
        ]
        history_rows.append(_make_row(
            90, "2026-12-07", minutes=30.0, close=True))
        # game id matches the schedule entries used by the evidence callback.
        history_rows[-1]["game"] = "week-g1"
        history_rows.append(_make_row(
            91, "2026-12-09", minutes=32.0, close=False))
        history_rows[-1]["game"] = "week-g2"
        week_map = {row["date"]: 50 for row in history_rows}
        week_map.update({day: 1 + index
                         for index, day in enumerate(prior_days)})
        pace = {}
        for index, day in enumerate(prior_days):
            pace[(f"g{index}", "DEN")] = 100.0
            pace[(f"g{index}", "LAL")] = 100.0
        pace[("week-g1", "DEN")] = 102.0
        pace[("week-g1", "LAL")] = 102.0

        def team_rows_until(day_text):
            rows = []
            for index, day in enumerate(prior_days):
                if day >= day_text:
                    continue
                rows.extend(_team_rows([day], def_rating=108.0,
                                       team_pace=100.0, edge=0.5)
                            [0:2])
                for row in rows[-2:]:
                    row["game"] = f"g{index}"
            if day_text > "2026-12-07":
                extra = _team_rows(["2026-12-07"], def_rating=86.0,
                                   team_pace=118.0)
                for row in extra:
                    row["game"] = "week-g1"
                rows.extend(extra)
            return rows

        schedule = {
            "available": True, "source": "synthetic_d13_schedule",
            "knownFrom": "2026-11-30T00:00:00+00:00",
            "revisionId": "synthetic-d13-sched-1",
            "strictProspective": True, "approximations": [],
            "games": [
                {"id": "week-g1", "date": "2026-12-07", "week": 50,
                 "home": "DEN", "away": "LAL",
                 "tipoff": "2026-12-08T00:30:00+00:00"},
                {"id": "week-g2", "date": "2026-12-09", "week": 50,
                 "home": "DEN", "away": "LAL",
                 "tipoff": "2026-12-10T00:30:00+00:00"},
            ],
        }

        evidence_by_day = {}

        def evidence_for(day_text):
            day_text = str(day_text)[:10]
            if day_text in evidence_by_day:
                return evidence_by_day[day_text]
            origin = ro.origin_for_day(day_text)
            rows = [copy.deepcopy(row) for row in history_rows
                    if row["date"] < day_text]
            closing_coeff = ((0.15, 0.25, 0.10) if day_text <= "2026-12-07"
                             else (0.04, -0.4, -0.15))
            evidence = {
                "origin": origin,
                "informationCutoff": origin,
                "knownDateBound": day_text,
                "policy": "strict",
                "modelVersion": ro.VERSION,
                "scoringVersion": "d13-form-score-v1",
                "scoring": dict(WEIGHTS),
                "evidenceScope": {
                    "contractVersion": "c24-league-season-scope-1",
                    "requestedLeague": "L1", "requestedSeason": "2026",
                    "requestedRoster": "R1", "leagueId": "L1",
                    "season": "2026", "rosterId": "R1",
                },
                "histories": {"p1": rows},
                "teamHistory": TeamHistory(team_rows_until(day_text)),
                "paceByGame": dict(pace),
                "roleEvents": {"p1": [{
                    "player": "p1", "type": "starter",
                    "effectiveDate": "2026-12-01",
                    "knownFrom": "2026-12-01T00:00:00+00:00",
                    "note": "synthetic-week-role",
                }]},
                "sources": {
                    "roleEvents": {
                        "contractVersion": "c17-role-events-1",
                        "selectedEventVersionDigest": f"role-{day_text}",
                        "strictPointInTime": True,
                    },
                    "identity": {
                        "snapshotIssuedAt": "2026-11-30T00:00:00+00:00",
                    },
                },
                "hmm": copy.deepcopy(_HMM_JSON),
                "closing": _closing_model(
                    closing_coeff, through="2026-12-01"),
                "peopleAtOrigin": {
                    "p1": {"id": "p1", "team": "DEN",
                           "nbaTeamId": "DEN"},
                },
                "teamAbbrById": {"DEN": "DEN", "LAL": "LAL"},
                "teamIdByAbbr": {"DEN": "DEN", "LAL": "LAL"},
                "teamDomain": ["DEN", "LAL"],
                "teamsByGame": {"week-g1": ["DEN", "LAL"],
                                "week-g2": ["DEN", "LAL"]},
                "opponentByGameTeam": {
                    ("week-g1", "DEN"): "LAL",
                    ("week-g1", "LAL"): "DEN",
                    ("week-g2", "DEN"): "LAL",
                    ("week-g2", "LAL"): "DEN",
                },
                "schedule": copy.deepcopy(schedule),
                "ablations": [],
            }
            evidence_by_day[day_text] = evidence
            return evidence

        def run_comparison(fresh_each_call=False):
            original = ro.production_forecast
            records = []

            def wrapper(evidence, **kwargs):
                if fresh_each_call:
                    kwargs["profile_cache"] = {}
                result = original(evidence, **kwargs)
                records.append((
                    evidence.get("origin"), kwargs.get("target_date"),
                    str((kwargs.get("game") or {}).get("id")),
                    _digest(result)))
                return result

            kwargs = dict(
                histories={"p1": history_rows}, pace=pace, weights=dict(WEIGHTS),
                week_map=week_map, blocks={"confirm": ("2026-12-07",
                                                       "2026-12-09")},
                priors_by_block={"confirm": None},
                hmm_by_block={"confirm": None},
                sample_games=80, sample_weeks=40, threshold=22.0,
                scenario_draws=24, interval_draws=24,
                evidence_for=evidence_for, week_map_for=lambda _day: week_map,
                profile_cache={})
            with mock.patch.object(ro, "production_forecast",
                                   side_effect=wrapper):
                report = form_validation.fantasy_comparison(**kwargs)
            return report, records

        shared, shared_records = run_comparison(fresh_each_call=False)
        fresh, fresh_records = run_comparison(fresh_each_call=True)
        confirm = shared["confirm"]
        self.assertGreaterEqual(confirm["nextGame"]["targets"], 2)
        self.assertGreaterEqual(confirm["restOfWeek"]["targets"], 1)
        self.assertEqual(_digest(shared), _digest(fresh))
        self.assertGreaterEqual(len(shared_records), 3)
        # Every per-forecast result (game-day and weekly-origin) matches the
        # fresh-cache computation for the same call.
        self.assertEqual(shared_records, fresh_records)
        self.assertEqual(confirm["restOfWeek"]["production"]["cases"],
                         fresh["confirm"]["restOfWeek"]["production"]["cases"])
        self.assertGreaterEqual(
            confirm["restOfWeek"]["production"]["cases"], 1)
        self.assertGreaterEqual(confirm["nextGame"]["production"]["cases"], 2)


# Snapshot identity

T_OLDER = "2026-12-01T08:00:00+00:00"
T_1100 = "2026-12-01T11:00:00+00:00"
T_1200 = "2026-12-01T12:00:00+00:00"
T_1300 = "2026-12-01T13:00:00+00:00"
T_1400 = "2026-12-01T14:00:00+00:00"
T_NOON = "2026-12-01T12:00:00+00:00"
T_AFTER = "2026-12-02T01:00:00+00:00"
INSTANT = "2026-12-01T23:00:00+00:00"
INSTANT_OFFSET = "2026-12-02T04:00:00+05:00"
INSTANT_Z = "2026-12-01T23:00:00Z"
TIPOFF = "2026-12-12T23:00:00+00:00"


def snapshot_body(tag, issued_at, *, forecast_id=None, league="1", roster="7",
                  player="p1", game="g1", include_issued_at=True):
    payload = {
        "schemaVersion": 1,
        "leagueId": league, "rosterId": roster, "issuedAt": issued_at,
        "modelVersion": "m1", "scoringVersion": "s1",
        "scoringWeights": {"pts": 1.0}, "scheduleVersion": "sched-1",
        "dataThrough": "2026-12-01", "currentWeek": 8,
        "roster": [{"playerId": player, "name": f"Player {player}"}],
        "people": {player: {"id": player, "name": f"Player {player}",
                            "team": "DEN", "position": "G"}},
        "forecasts": {player: [{
            "gameId": game, "date": "2026-12-12", "week": 8,
            "tipoff": TIPOFF, "forecastBasis": "assumes_playing",
            "forecastId": forecast_id or f"f-{tag}",
            "issuedAt": issued_at, "_draws": [10, 30],
        }]},
        "results": {}, "forms": {}, "weekSchedule": {},
        "scheduleWeeksByDate": {},
        "tag": tag,
    }
    if not include_issued_at:
        payload.pop("issuedAt", None)
    return payload


def put_snapshot(db, key, payload):
    raw = payload if isinstance(payload, (bytes, bytearray)) else pack(payload)
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
               ("1", "7", key, raw))
    db.commit()
    return raw


def record_decision(db, *, decision_at=T_NOON, forecast_issued_at=None,
                    player="p1", game_id="g1", week=8, score=20,
                    now="2026-12-01T14:00:00+00:00"):
    kwargs = {
        "league": "1", "roster": "7", "player": player, "week": week,
        "decision_at": decision_at, "score_to_beat": score,
        "game_ids": game_id, "action": "lock",
        "score_source": "user_entered",
        "eligibility_source": "user_entered", "now": now,
    }
    if forecast_issued_at is not None:
        kwargs["forecast_issued_at"] = forecast_issued_at
    return lock_in.record(db, **kwargs)


def selection_of(entry):
    return entry.get("resolution") or {}


class SnapshotIdentityTestBase(unittest.TestCase):
    def make_db(self, name="d16.db"):
        tmp = TemporaryDirectory(prefix="d16-test-")
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / name
        db = connect(path)
        self.addCleanup(db.close)
        return db, path

    def baseline_resolution(self, db, league="1", roster="7"):
        return snapshot_identity.resolve_snapshot_rows(
            db, league=league, roster=roster)


class D16SnapshotIdentityTest(SnapshotIdentityTestBase):
    def test_public_lookup_reuses_history_and_rechecks_changed_evidence(self):
        from datetime import timedelta
        from unittest.mock import patch

        db, _ = self.make_db("d51-cache.db")
        start = datetime.fromisoformat(T_OLDER)
        for count in (1, 10, 50):
            previous = db.execute("SELECT count(*) FROM snapshots").fetchone()[0]
            for index in range(previous, count):
                issued = (start + timedelta(seconds=index)).isoformat()
                put_snapshot(db, issued, snapshot_body(f"d51-{index}", issued))

            params = {"league": "1", "roster": "7", "as_of": T_NOON}
            expected = snapshot_identity.select_snapshot(
                self.baseline_resolution(db), as_of=T_NOON)
            self.assertEqual(snapshot_identity.lookup_snapshot(db, **params), expected)
            with patch.object(revision_store, "unpack", wraps=revision_store.unpack) as unpack:
                self.assertEqual(snapshot_identity.lookup_snapshot(db, **params), expected)
                self.assertEqual(unpack.call_count, 1)

        latest = expected["issuedAt"]
        payload = expected["snapshot"]
        revision_store.record_publication_identity(
            db, league="1", roster="7", issued=latest, payload=payload,
            published_at=T_1300, availability_verified=True)
        def compare():
            full = snapshot_identity.select_snapshot(self.baseline_resolution(db), as_of=T_NOON)
            self.assertEqual(snapshot_identity.lookup_snapshot(db, **params), full)
            return full

        self.assertNotEqual(compare()["issuedAt"], latest)
        db.execute("UPDATE snapshots SET body=? WHERE issued=?", (b"broken", latest))
        self.assertTrue(compare()["fallback"])

    def test_legacy_publication_digest_requires_exact_body(self):
        db, _ = self.make_db()
        payload = snapshot_body("legacy", T_1100)
        payload["scheduleKnownFrom"] = T_OLDER
        legacy_digest = revision_store.body_digest(payload)
        self.assertNotEqual(legacy_digest, revision_store.publication_digest(payload))
        put_snapshot(db, T_1100, payload)
        revision_store.record_publication_identity(
            db, league="1", roster="7", issued=T_1100, payload=payload,
            body_sha256=legacy_digest)
        self.assertEqual(service.snapshot(db, "1", "7", as_of=T_NOON)["tag"], "legacy")

        payload["scheduleKnownFrom"] = T_1100
        db.execute("UPDATE snapshots SET body=?", (pack(payload),))
        result = snapshot_identity.lookup_snapshot(
            db, league="1", roster="7", requested_issued_at=T_1100)
        self.assertEqual(result["code"], snapshot_identity.SNAPSHOT_IDENTITY_CONFLICT)

    def test_equal_instant_same_body_resolves_one_identity_both_orders(self):
        representatives = []
        for index, order in enumerate((
                (INSTANT_OFFSET, INSTANT_Z), (INSTANT_Z, INSTANT_OFFSET))):
            db, _ = self.make_db(f"equivalent_{index}.db")
            payload = snapshot_body("same", INSTANT)
            raw_a = put_snapshot(db, INSTANT_OFFSET, payload)
            # Same semantic body, stored under the second equivalent key.
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                       ("1", "7", INSTANT_Z, pack(payload)))
            db.commit()
            resolution = self.baseline_resolution(db)
            self.assertEqual(resolution["contractVersion"],
                             snapshot_identity.CONTRACT_VERSION)
            self.assertEqual(len(resolution["identities"]), 1)
            identity = resolution["identities"][0]
            expected_keys = sorted([INSTANT_OFFSET, INSTANT_Z])
            self.assertEqual(identity["storedKeys"], expected_keys)
            self.assertEqual(identity["equivalentStoredKeys"], expected_keys)
            self.assertIn(
                "EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY",
                identity["labels"])
            self.assertEqual(identity["representativeStoredIssued"],
                             "2026-12-01T23:00:00Z")
            self.assertEqual(identity["status"], "eligible")
            representatives.append(
                (identity["representativeStoredIssued"],
                 identity["bodySha256"], identity["storedKeys"]))
            # Both stored bodies/keys are preserved byte-for-byte.
            rows = db.execute(
                "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual(dict(rows)[INSTANT_OFFSET], raw_a)

            snap = service.snapshot(db, "1", "7")
            self.assertEqual(snap["tag"], "same")
            meta = snap["snapshotResolution"]
            self.assertEqual(meta["status"], "available_degraded")
            self.assertEqual(meta["equivalentStoredKeys"], expected_keys)
            self.assertEqual(meta["selectedStoredKeys"], expected_keys)
            self.assertIn(
                "EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY",
                meta["labels"])

            entries = lock_in._snapshots(db, "1", "7")
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["equivalentStoredKeys"],
                             expected_keys)
            self.assertEqual(entries[0]["storedKeys"], expected_keys)
            self.assertEqual(
                selection_of(entries[0])["labels"],
                ["EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY"])
            implicit = lock_in._select_snapshot(
                db, "1", "7", datetime.fromisoformat(T_AFTER), None)
            explicit = lock_in._select_snapshot(
                db, "1", "7", datetime.fromisoformat(T_AFTER),
                INSTANT_OFFSET)
            self.assertEqual(implicit["snapshot"]["tag"], "same")
            self.assertEqual(explicit["snapshot"]["tag"], "same")
            self.assertEqual(explicit["issuedAt"], INSTANT)

            _snap, info, row, weekly_selection = weekly_gate._snapshot_row(
                db, "1", "7", INSTANT_Z)
            self.assertEqual(_snap["tag"], "same")
            self.assertEqual(info["equivalentStoredKeys"], expected_keys)
            self.assertEqual(info["storedIssuedKeys"], expected_keys)
            self.assertEqual(row["issued"], INSTANT)
            self.assertEqual(weekly_selection["status"],
                             "available_degraded")

            revisions = scorecard._snapshot_revisions(db, "1")
            self.assertEqual([rev["forecastId"] for rev in revisions],
                             ["f-same"])

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pruned = retention.prune_snapshots(db, "1", "7", keep=1)
            self.assertEqual(caught, [])
            self.assertEqual(pruned["deleted"], 0)
            self.assertEqual(pruned["retained"], 2)
            self.assertEqual(pruned["conflictingIssued"], [])
            self.assertEqual(pruned["identityConflicts"], [])
            self.assertEqual(
                {r[0] for r in db.execute("SELECT issued FROM snapshots")},
                {INSTANT_OFFSET, INSTANT_Z})
        # Representative selection is independent of insertion order.
        self.assertEqual(representatives[0], representatives[1])

    def test_conflicting_equivalent_instant_bodies_reversed_order_and_publication(self):
        bodies = {
            "a": (INSTANT_OFFSET, snapshot_body("conflict_a", INSTANT_OFFSET)),
            "b": (INSTANT_Z, snapshot_body("conflict_b", INSTANT_Z)),
        }
        fallback_results = []
        for order in (("a", "b"), ("b", "a")):
            db, _ = self.make_db(f"conflict_{''.join(order)}.db")
            stored = {}
            for name in order:
                key, payload = bodies[name]
                stored[key] = put_snapshot(db, key, payload)
            resolution = self.baseline_resolution(db)
            self.assertEqual(resolution["identities"], [])
            self.assertEqual(len(resolution["conflicts"]), 1)
            group = resolution["conflicts"][0]
            self.assertEqual(group["status"], "conflict")
            self.assertEqual(group["reason"], "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertEqual(group["storedKeys"], sorted(stored))
            self.assertEqual(len(group["skippedRows"]), 2)
            self.assertTrue(all(
                row["status"] == "conflict"
                for row in group["skippedRows"]))

            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                service.snapshot(db, "1", "7")
            self.assertIsInstance(caught.exception, ValueError)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertEqual(caught.exception.status, "conflict")
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                service.snapshot(db, "1", "7", as_of=T_AFTER)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_IDENTITY_CONFLICT")

            when = datetime.fromisoformat(T_AFTER)
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                lock_in._select_snapshot(db, "1", "7", when, None)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_IDENTITY_CONFLICT")
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                lock_in._select_snapshot(db, "1", "7", when, INSTANT)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_IDENTITY_CONFLICT")

            weekly_snapshot, _info, _row, weekly_selection = (
                weekly_gate._snapshot_row(db, "1", "7", INSTANT))
            self.assertIsNone(weekly_snapshot)
            self.assertEqual(weekly_selection["status"],
                             "unavailable_conflict")
            self.assertEqual(weekly_selection["code"],
                             "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertEqual(scorecard._snapshot_revisions(db, "1"), [])

            # Both stored bodies stay byte-for-byte intact.
            rows = dict(db.execute(
                "SELECT issued,body FROM snapshots").fetchall())
            self.assertEqual(rows, stored)

            # A retained older valid snapshot is an explicitly labelled
            # fallback and is identical under either insertion order.
            older = put_snapshot(db, T_OLDER,
                                 snapshot_body("older", T_OLDER))
            snap = service.snapshot(db, "1", "7", as_of=T_AFTER)
            self.assertEqual(snap["tag"], "older")
            meta = snap["snapshotResolution"]
            self.assertEqual(meta["status"], "fallback_older_valid")
            self.assertTrue(meta["fallback"])
            self.assertEqual(meta["fallbackReason"],
                             "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertIn(
                "OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST",
                meta["labels"])
            self.assertEqual(len(meta["skippedCandidates"]), 2)
            self.assertEqual(meta["selectedIssuedAt"], T_OLDER)
            entry = lock_in._select_snapshot(db, "1", "7", when, None)
            self.assertEqual(entry["snapshot"]["tag"], "older")
            self.assertEqual(entry["issuedAt"], T_OLDER)
            self.assertTrue(selection_of(entry)["fallback"])
            self.assertEqual(selection_of(entry)["fallbackReason"],
                             "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertEqual(
                [rev["forecastId"] for rev in
                 scorecard._snapshot_revisions(db, "1")],
                ["f-older"])
            fallback_results.append((
                synopsis := (meta["status"], meta["fallbackReason"],
                             meta["selectedIssuedAt"],
                             tuple(r["storedIssued"] for r in meta["skippedCandidates"])),
                dict(db.execute(
                    "SELECT issued,body FROM snapshots").fetchall()) == {**stored, T_OLDER: older},
            ))
            del synopsis

            # Durable publication identity resolves the conflicting instant.
            revision_store.record_publication_identity(
                db, league="1", roster="7", issued=INSTANT_Z,
                payload=bodies["b"][1])
            db.commit()
            resolved = self.baseline_resolution(db)
            self.assertEqual(len(resolved["identities"]), 2)
            identity = next(
                item for item in resolved["identities"]
                if item["payload"]["tag"] == "conflict_b")
            self.assertTrue(identity["resolvedByPublicationIdentity"])
            self.assertIn(
                "SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY",
                identity["labels"])
            self.assertEqual(len(identity["skippedRows"]), 1)
            self.assertEqual(identity["skippedRows"][0]["storedIssued"],
                             INSTANT_OFFSET)
            snap = service.snapshot(db, "1", "7")
            self.assertEqual(snap["tag"], "conflict_b")
            self.assertTrue(
                snap["snapshotResolution"]["resolvedByPublicationIdentity"])
            self.assertIn(
                "SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY",
                snap["snapshotResolution"]["labels"])
            self.assertEqual(
                [row["storedIssued"] for row in
                 snap["snapshotResolution"]["skippedCandidates"]],
                [INSTANT_OFFSET])
            entry = lock_in._select_snapshot(
                db, "1", "7", when, INSTANT_OFFSET)
            self.assertEqual(entry["snapshot"]["tag"], "conflict_b")
            weekly_snapshot, _info, _row, weekly_selection = (
                weekly_gate._snapshot_row(db, "1", "7", INSTANT))
            self.assertEqual(weekly_snapshot["tag"], "conflict_b")
            self.assertEqual(weekly_selection["status"],
                             "available_degraded")
            self.assertEqual(
                [rev["forecastId"] for rev in
                 scorecard._snapshot_revisions(db, "1")],
                ["f-conflict_b", "f-older"])
        self.assertEqual(fallback_results[0], fallback_results[1])

    def test_row_stamped_1100_with_1300_payload_queries_at_noon(self):
        db, _ = self.make_db("row_payload_only.db")
        put_snapshot(db, T_1100, snapshot_body("future_payload", T_1300))
        resolution = self.baseline_resolution(db)
        self.assertEqual(resolution["identities"], [])
        self.assertEqual(len(resolution["conflicts"]), 1)
        group = resolution["conflicts"][0]
        self.assertEqual(group["instant"],
                         datetime.fromisoformat(T_1100))
        self.assertEqual(group["status"], "conflict")
        self.assertEqual(group["reason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(group["issuedAt"], T_1100)
        self.assertTrue(group["rows"][0]["rowPayloadTimestampConflict"])
        self.assertEqual(group["rows"][0]["payloadIssuedCanonical"], T_1300)

        for as_of in (T_NOON, T_1400, None):
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                service.snapshot(db, "1", "7", as_of=as_of)
            self.assertEqual(
                caught.exception.code,
                "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
            self.assertEqual(caught.exception.status, "conflict")
        when = datetime.fromisoformat(T_NOON)
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            lock_in._select_snapshot(db, "1", "7", when, None)
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        # Explicit requests pass the same eligibility rules: both the row key
        # (11:00) and the payload instant (13:00) are conflicted, never valid.
        for requested in (T_1100, T_1300):
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                lock_in._select_snapshot(
                    db, "1", "7", datetime.fromisoformat(T_1400), requested)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        for requested in (T_1100, T_1300):
            snap, _info, _row, weekly_selection = weekly_gate._snapshot_row(
                db, "1", "7", requested)
            self.assertIsNone(snap)
            self.assertEqual(weekly_selection["status"],
                             "unavailable_conflict")
            self.assertEqual(weekly_selection["code"],
                             "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(scorecard._snapshot_revisions(db, "1"), [])
        for requested in (T_1100, T_1300):
            status = retention.revision_status(db, "1", "7", requested)
            self.assertEqual(status["status"], "conflict")
            self.assertEqual(status["code"],
                             "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
            self.assertEqual(status["source"], "snapshot_identity")

        # Adding an older valid snapshot yields an explicitly labelled
        # fallback at noon; the conflicted row is never selected and the
        # explicit 11:00/13:00 requests still fail as conflicts.
        put_snapshot(db, T_OLDER, snapshot_body("older", T_OLDER))
        snap = service.snapshot(db, "1", "7", as_of=T_NOON)
        self.assertEqual(snap["tag"], "older")
        self.assertEqual(snap["issuedAt"], T_OLDER)
        meta = snap["snapshotResolution"]
        self.assertEqual(meta["status"], "fallback_older_valid")
        self.assertTrue(meta["fallback"])
        self.assertEqual(meta["fallbackReason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(meta["selectedIssuedAt"], T_OLDER)
        self.assertEqual(
            [row["storedIssued"]
             for row in meta["skippedCandidates"]], [T_1100])
        entry = lock_in._select_snapshot(db, "1", "7", when, None)
        self.assertEqual(entry["snapshot"]["tag"], "older")
        self.assertEqual(entry["issuedAt"], T_OLDER)
        self.assertTrue(selection_of(entry)["fallback"])
        self.assertEqual(selection_of(entry)["fallbackReason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(
            [rev["forecastId"] for rev in
             scorecard._snapshot_revisions(db, "1")],
            ["f-older"])
        older_snap, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db, "1", "7", T_OLDER))
        self.assertEqual(older_snap["tag"], "older")
        self.assertEqual(weekly_selection["status"], "available")

        # An identity recorded without a durable publication timestamp resolves
        # the row/payload disagreement but keeps legacy unverified availability
        # at the payload's model cutoff.
        db2, _ = self.make_db("row_payload_unverified.db")
        payload = snapshot_body("future_payload", T_1300)
        put_snapshot(db2, T_1100, payload)
        revision_store.record_publication_identity(
            db2, league="1", roster="7", issued=T_1100, payload=payload)
        db2.commit()
        resolved = self.baseline_resolution(db2)
        self.assertEqual(len(resolved["identities"]), 1)
        identity = resolved["identities"][0]
        self.assertTrue(identity["resolvedByPublicationIdentity"])
        self.assertTrue(identity["rowPayloadTimestampConflictResolved"])
        self.assertIn(
            "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY",
            identity["labels"])
        availability = identity["availability"]
        self.assertFalse(availability["availabilityVerified"])
        self.assertTrue(availability["legacy"])
        self.assertIsNone(availability["publishedAt"])
        self.assertEqual(availability["availableAt"], T_1300)
        self.assertEqual(availability["availabilityBasis"],
                         "legacy_direct_unverified")
        # The noon cutoff rejects this unverified legacy availability.
        with self.assertRaises(LookupError):
            service.snapshot(db2, "1", "7", as_of=T_NOON)
        with self.assertRaises(LookupError):
            record_decision(db2, decision_at=T_NOON, now=T_1400)
        with self.assertRaises(lock_in.ForecastNotPublishedAtDecision):
            record_decision(db2, decision_at=T_NOON,
                            forecast_issued_at=T_1100, score=31,
                            now=T_1400)
        # At its eligible fallback instant it is admitted with unverified
        # provenance through roster/Lock-In/weekly consumers alike.
        snap = service.snapshot(db2, "1", "7", as_of=T_1300)
        self.assertEqual(snap["tag"], "future_payload")
        self.assertTrue(
            snap["snapshotResolution"]["rowPayloadTimestampConflictResolved"])
        self.assertEqual(snap["snapshotResolution"]["status"],
                         "available_degraded")
        self.assertFalse(snap["snapshotResolution"]["fallback"])
        decision = record_decision(
            db2, decision_at=T_1300, score=21, now=T_1400)
        self.assertEqual(decision["forecastIssuedAt"], T_1100)
        selection = decision["evidence"]["forecast"]["snapshotSelection"]
        self.assertEqual(selection["resolutionStatus"], "available_degraded")
        stored = lock_in._fetch_decision(db2, decision["decisionId"])
        baseline, blockers = weekly_gate._resolve_baseline_forecast(
            db2, stored, None,
            cutoff_dt=datetime.fromisoformat(T_1300))
        self.assertEqual(blockers, [])
        self.assertEqual(baseline["snapshot"]["issuedAt"], T_1100)
        self.assertEqual(baseline["snapshotPayload"]["tag"], "future_payload")
        self.assertEqual(baseline["snapshotIdentityResolution"]["status"],
                         "available_degraded")
        # Weekly grading rejects the same revision at the noon cutoff.
        noon_decision = dict(stored, forecastIssuedAt=T_1100,
                             decisionAt=T_NOON, issuedAt=T_1100)
        rejected, blockers = weekly_gate._resolve_baseline_forecast(
            db2, noon_decision, None,
            cutoff_dt=datetime.fromisoformat(T_NOON))
        self.assertIsNone(rejected)
        self.assertIn("baseline_snapshot_not_published_at_decision",
                      blockers)

        # A genuinely durable publication timestamp after the cutoff rejects
        # the revision until publication and falls back to an older edition.
        db3, _ = self.make_db("row_payload_durable.db")
        put_snapshot(db3, T_OLDER, snapshot_body("older", T_OLDER))
        payload = snapshot_body("future_payload", T_1300)
        put_snapshot(db3, T_1100, payload)
        recorded = revision_store.record_publication_identity(
            db3, league="1", roster="7", issued=T_1100, payload=payload,
            published_at=T_1400)
        db3.commit()
        self.assertEqual(recorded["publishedAt"], T_1400)
        resolved = self.baseline_resolution(db3)
        durable = next(item for item in resolved["identities"]
                       if item["instant"] == datetime.fromisoformat(T_1100))
        self.assertTrue(durable["availability"]["availabilityVerified"])
        self.assertEqual(durable["availability"]["publishedAt"], T_1400)
        self.assertEqual(durable["availability"]["availableAt"], T_1400)
        self.assertEqual(durable["availability"]["availabilityBasis"],
                         "durable_publication")
        for as_of in (T_NOON, T_1300):
            snap = service.snapshot(db3, "1", "7", as_of=as_of)
            self.assertEqual(snap["tag"], "older")
            self.assertEqual(snap["issuedAt"], T_OLDER)
            roster = service.roster_view(snap)
            self.assertEqual(roster["issuedAt"], T_OLDER)
            self.assertEqual(
                roster["players"][0]["games"][0]["forecastId"], "f-older")
            decision = record_decision(
                db3, decision_at=as_of, score=22, now=T_1400)
            self.assertEqual(decision["forecastIssuedAt"], T_OLDER)
            stored = lock_in._fetch_decision(db3, decision["decisionId"])
            baseline, blockers = weekly_gate._resolve_baseline_forecast(
                db3, stored, None, cutoff_dt=datetime.fromisoformat(as_of))
            self.assertEqual(blockers, [])
            self.assertEqual(baseline["snapshot"]["issuedAt"], T_OLDER)
            self.assertEqual(baseline["snapshotPayload"]["tag"], "older")
        with self.assertRaises(lock_in.ForecastNotPublishedAtDecision):
            record_decision(db3, decision_at=T_NOON,
                            forecast_issued_at=T_1100, score=23,
                            now=T_1400)
        noon = record_decision(db3, decision_at=T_NOON, score=24, now=T_1400)
        stored_noon = dict(lock_in._fetch_decision(db3, noon["decisionId"]))
        stored_noon.update(forecastIssuedAt=T_1100, issuedAt=T_1100)
        rejected, blockers = weekly_gate._resolve_baseline_forecast(
            db3, stored_noon, None,
            cutoff_dt=datetime.fromisoformat(T_NOON))
        self.assertIsNone(rejected)
        self.assertIn("baseline_snapshot_not_published_at_decision",
                      blockers)
        # At the publication instant the durable revision wins everywhere.
        snap = service.snapshot(db3, "1", "7", as_of=T_1400)
        self.assertEqual(snap["tag"], "future_payload")
        self.assertTrue(
            snap["snapshotResolution"]["durablePublicationIdentityResolved"])
        self.assertFalse(snap["snapshotResolution"]["fallback"])
        decision = record_decision(
            db3, decision_at=T_1400, score=25, now=T_1400)
        self.assertEqual(decision["forecastIssuedAt"], T_1100)
        stored = lock_in._fetch_decision(db3, decision["decisionId"])
        baseline, blockers = weekly_gate._resolve_baseline_forecast(
            db3, stored, None, cutoff_dt=datetime.fromisoformat(T_1400))
        self.assertEqual(blockers, [])
        self.assertEqual(baseline["snapshot"]["issuedAt"], T_1100)
        self.assertEqual(baseline["snapshotPayload"]["tag"], "future_payload")
        # A durable-resolved identity expires normally once beyond window.
        db4, _ = self.make_db("row_payload_durable_prune.db")
        put_snapshot(db4, T_1100, snapshot_body("future_payload", T_1300))
        revision_store.record_publication_identity(
            db4, league="1", roster="7", issued=T_1100,
            payload=snapshot_body("future_payload", T_1300),
            published_at=T_1400)
        db4.commit()
        put_snapshot(db4, T_1400, snapshot_body("newer", T_1400))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pruned = retention.prune_snapshots(db4, "1", "7", keep=1)
        self.assertEqual(caught, [])
        self.assertEqual(pruned["deleted"], 1)
        self.assertEqual(
            [r[0] for r in db4.execute("SELECT issued FROM snapshots")],
            [T_1400])
        self.assertEqual(pruned["identityConflicts"], [])

    def test_malformed_timestamps_bodies_and_payload_issued_at(self):
        db, _ = self.make_db("malformed.db")
        put_snapshot(db, T_OLDER, snapshot_body("older", T_OLDER))
        put_snapshot(db, "not-a-timestamp",
                     snapshot_body("malformed_row", "2026-12-01T09:30:00+00:00"))
        put_snapshot(db, "2026-12-01T10:00:00+00:00", b"not-a-gzip-body")
        put_snapshot(db, "2026-12-01T10:30:00+00:00", pack([1, 2, 3]))
        put_snapshot(db, T_1100, snapshot_body("garbled_payload", "garbled"))
        resolution = self.baseline_resolution(db)
        self.assertEqual(
            [rev["forecastId"] for rev in
             scorecard._snapshot_revisions(db, "1")],
            ["f-older"])
        self.assertEqual(len(resolution["invalidRows"]), 1)
        invalid = resolution["invalidRows"][0]
        self.assertEqual(invalid["storedIssued"], "not-a-timestamp")
        self.assertEqual(invalid["reason"],
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        self.assertEqual(invalid["payloadIssuedCanonical"],
                         "2026-12-01T09:30:00+00:00")
        reasons = {group["reason"]: group for group in resolution["groups"]}
        self.assertEqual(
            reasons["SNAPSHOT_BODY_INVALID"]["status"], "ineligible")
        self.assertEqual(
            reasons["SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID"]["status"],
            "conflict")

        snap = service.snapshot(db, "1", "7", as_of=T_NOON)
        self.assertEqual(snap["tag"], "older")
        meta = snap["snapshotResolution"]
        self.assertEqual(meta["status"], "fallback_older_valid")
        self.assertTrue(meta["fallback"])
        self.assertEqual(meta["fallbackReason"],
                         "SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID")
        self.assertIn("MALFORMED_SNAPSHOT_ROWS_SKIPPED", meta["labels"])
        self.assertIn(
            "OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST",
            meta["labels"])
        skipped = {row["storedIssued"] for row in meta["skippedCandidates"]}
        self.assertEqual(skipped, {
            "not-a-timestamp", "2026-12-01T10:00:00+00:00",
            "2026-12-01T10:30:00+00:00", T_1100})
        self.assertEqual(meta["selectedIssuedAt"], T_OLDER)

        # Lock-In implicit selection skips malformed rows instead of crashing.
        entry = lock_in._select_snapshot(
            db, "1", "7", datetime.fromisoformat(T_NOON), None)
        self.assertEqual(entry["snapshot"]["tag"], "older")
        self.assertEqual(selection_of(entry)["status"],
                         "fallback_older_valid")
        self.assertTrue(selection_of(entry)["fallback"])
        self.assertIn("MALFORMED_SNAPSHOT_ROWS_SKIPPED",
                      selection_of(entry)["labels"])
        self.assertEqual(
            {row["storedIssued"]
             for row in selection_of(entry)["skippedCandidates"]}, skipped)
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            lock_in._select_snapshot(
                db, "1", "7", datetime.fromisoformat(T_NOON),
                "2026-12-01T09:30:00+00:00")
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        self.assertEqual(caught.exception.status, "ineligible")

        expected_weekly = {
            "2026-12-01T09:30:00+00:00": (
                "unavailable_ineligible", "SNAPSHOT_ISSUED_TIMESTAMP_INVALID"),
            "2026-12-01T10:00:00+00:00": (
                "unavailable_ineligible", "SNAPSHOT_BODY_INVALID"),
            T_1100: ("unavailable_conflict",
                     "SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID"),
        }
        for requested, (status, code) in expected_weekly.items():
            snap_row, _info, _row, weekly_selection = (
                weekly_gate._snapshot_row(db, "1", "7", requested))
            self.assertIsNone(snap_row)
            self.assertEqual(weekly_selection["status"], status)
            self.assertEqual(weekly_selection["code"], code)
        older_snap, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db, "1", "7", T_OLDER))
        self.assertEqual(older_snap["tag"], "older")
        self.assertEqual(weekly_selection["status"], "available")

        status = retention.revision_status(
            db, "1", "7", "2026-12-01T09:30:00+00:00")
        self.assertEqual(status["status"], "ineligible")
        self.assertEqual(status["code"], "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        self.assertEqual(
            retention.revision_status(db, "1", "7", T_OLDER)["status"],
            "available")

        # Payload without issuedAt uses the stored row instant (compatible).
        db2, _ = self.make_db("missing_payload_issued.db")
        put_snapshot(db2, "2026-12-01T06:00:00+00:00",
                     snapshot_body("no_payload_issued",
                                   "2026-12-01T06:00:00+00:00",
                                   include_issued_at=False))
        resolved = self.baseline_resolution(db2)
        self.assertEqual(len(resolved["identities"]), 1)
        self.assertEqual(resolved["identities"][0]["issuedAt"],
                         "2026-12-01T06:00:00+00:00")
        self.assertEqual(
            service.snapshot(db2, "1", "7")["tag"], "no_payload_issued")
        weekly_snap, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db2, "1", "7",
                                      "2026-12-01T06:00:00+00:00"))
        self.assertEqual(weekly_snap["tag"], "no_payload_issued")
        self.assertEqual(weekly_selection["status"], "available")

        # No eligible snapshot at all: specific ineligible status everywhere.
        db3, _ = self.make_db("only_malformed.db")
        put_snapshot(db3, "not-a-timestamp",
                     snapshot_body("malformed_row",
                                   "2026-12-01T09:30:00+00:00"))
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            service.snapshot(db3, "1", "7")
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        self.assertEqual(caught.exception.status, "ineligible")
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            lock_in._select_snapshot(
                db3, "1", "7", datetime.fromisoformat(T_NOON), None)
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        snap_row, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db3, "1", "7",
                                      "2026-12-01T09:30:00+00:00"))
        self.assertIsNone(snap_row)
        self.assertEqual(weekly_selection["status"], "unavailable_ineligible")
        self.assertEqual(weekly_selection["code"],
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")

    def test_actual_retention_expiry_agrees_across_consumers(self):
        db, _ = self.make_db("expiry.db")
        put_snapshot(db, T_OLDER, snapshot_body("t1", T_OLDER))
        put_snapshot(db, "2026-12-01T10:00:00+00:00",
                     snapshot_body("t2", "2026-12-01T10:00:00+00:00"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pruned = retention.prune_snapshots(db, "1", "7", keep=1)
        self.assertEqual(caught, [])
        self.assertEqual(pruned["deleted"], 1)
        self.assertEqual(pruned["retained"], 1)
        self.assertEqual(pruned["conflictingIssued"], [])
        self.assertEqual(
            [row[0] for row in db.execute("SELECT issued FROM snapshots")],
            ["2026-12-01T10:00:00+00:00"])

        # Roster/player snapshot lookup and Lock-In agree on the expiry.
        with self.assertRaises(LookupError) as caught:
            service.snapshot(db, "1", "7", as_of="2026-12-01T09:00:00+00:00")
        self.assertEqual(
            str(caught.exception),
            "No saved forecast for this league, roster and time. "
            "Request a refresh first.")
        self.assertEqual(service.snapshot(db, "1", "7")["tag"], "t2")
        when = datetime.fromisoformat("2026-12-01T09:00:00+00:00")
        with self.assertRaises(LookupError):
            lock_in._select_snapshot(db, "1", "7", when, None)
        with self.assertRaises(lock_in.ForecastRevisionExpired) as caught:
            lock_in._select_snapshot(
                db, "1", "7", datetime.fromisoformat(T_1400), T_OLDER)
        self.assertEqual(caught.exception.code, "FORECAST_REVISION_EXPIRED")
        expired = lock_in._select_snapshot(
            db, "1", "7", datetime.fromisoformat(T_1400),
            "2026-12-01T10:00:00+00:00")
        self.assertEqual(expired["snapshot"]["tag"], "t2")
        self.assertEqual(
            retention.revision_status(db, "1", "7", T_OLDER)["status"],
            "expired")
        self.assertEqual(
            retention.revision_status(
                db, "1", "7", T_OLDER)["code"],
            "FORECAST_REVISION_EXPIRED")
        self.assertEqual(
            retention.revision_status(
                db, "1", "7", "2026-12-01T10:00:00+00:00")["status"],
            "available")
        snap_row, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db, "1", "7", T_OLDER))
        self.assertIsNone(snap_row)
        self.assertEqual(weekly_selection["status"], "unavailable_missing")
        self.assertEqual(weekly_selection["code"],
                         "SNAPSHOT_REVISION_NOT_FOUND")
        self.assertEqual(
            [rev["forecastId"] for rev in
             scorecard._snapshot_revisions(db, "1")], ["f-t2"])

        # Weekly-gate baseline resolution reports the missing snapshot.
        decision = {
            "leagueId": "1", "rosterId": "7", "playerId": "p1",
            "week": 8, "forecastIssuedAt": T_OLDER,
            "scoringVersion": "s1", "modelVersion": "m1",
            "scoringWeights": {"pts": 1.0}, "gameIds": ["g1"],
            "gameInputs": [], "scoreToBeat": 20,
        }
        baseline, blockers = weekly_gate._resolve_baseline_forecast(
            db, decision, None,
            cutoff_dt=datetime.fromisoformat(T_1400))
        self.assertIsNone(baseline)
        self.assertIn("forecast_snapshot_revision_expired_or_missing",
                      blockers)
        self.assertIn("absent_retention_evidence", blockers)

    def test_conflict_rows_retained_beyond_window_and_audited(self):
        db, _ = self.make_db("conflict_retention.db")
        older_valid = put_snapshot(db, T_OLDER, snapshot_body("old", T_OLDER))
        conflict_a = put_snapshot(
            db, "2026-12-01T09:00:00+00:00",
            snapshot_body("conflict_a", "2026-12-01T09:00:00+00:00"))
        conflict_b = put_snapshot(
            db, "2026-12-01T09:30:00+00:00",
            snapshot_body("conflict_b", "2026-12-01T09:30:00+00:00"))
        # Equivalent canonical instant with differing bodies: rewrite key b to
        # an offset spelling of the same 09:00Z instant.
        db.execute("DELETE FROM snapshots WHERE issued=?",
                   ("2026-12-01T09:30:00+00:00",))
        conflict_b = put_snapshot(
            db, "2026-12-01T14:00:00+05:00",
            snapshot_body("conflict_b", "2026-12-01T14:00:00+05:00"))
        db.commit()
        row_payload = put_snapshot(
            db, "2026-12-01T10:00:00+00:00",
            snapshot_body("row_payload", "2026-12-01T12:00:00+00:00"))
        newer_valid = put_snapshot(
            db, "2026-12-01T11:00:00+00:00",
            snapshot_body("newer", "2026-12-01T11:00:00+00:00"))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pruned = retention.prune_snapshots(db, "1", "7", keep=1)
        self.assertTrue(caught)
        self.assertEqual(pruned["deleted"], 1)
        self.assertEqual(pruned["retained"], 4)
        expected_conflicting = {
            "2026-12-01T09:00:00+00:00",
            "2026-12-01T14:00:00+05:00",
            "2026-12-01T10:00:00+00:00",
        }
        self.assertEqual(set(pruned["conflictingIssued"]),
                         expected_conflicting)
        self.assertEqual(set(pruned["retainedBeyondWindow"]),
                         expected_conflicting)
        self.assertEqual(len(pruned["identityConflicts"]), 2)
        conflict_reasons = {
            entry["reason"] for entry in pruned["identityConflicts"]}
        self.assertEqual(conflict_reasons, {
            "SNAPSHOT_IDENTITY_CONFLICT",
            "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT"})
        self.assertTrue(all(
            entry["status"] == "conflict"
            for entry in pruned["identityConflicts"]))
        remaining = dict(db.execute(
            "SELECT issued,body FROM snapshots").fetchall())
        self.assertEqual(remaining, {
            "2026-12-01T09:00:00+00:00": conflict_a,
            "2026-12-01T14:00:00+05:00": conflict_b,
            "2026-12-01T10:00:00+00:00": row_payload,
            "2026-12-01T11:00:00+00:00": newer_valid,
        })
        self.assertNotIn(T_OLDER, remaining)
        del older_valid
        audit = revision_store.publication_conflicts(db)
        self.assertEqual(len(audit), 2)
        self.assertEqual(
            {row["resolution"] for row in audit},
            {"equivalent_timestamp_payload_conflict_retained",
             "snapshot_identity_conflict_retained"})
        # Retrying pruning is idempotent for the audit trail.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = retention.prune_snapshots(db, "1", "7", keep=1)
        self.assertEqual(again["deleted"], 0)
        self.assertEqual(len(revision_store.publication_conflicts(db)), 2)

    def test_public_views_lock_in_record_finalize_and_weekly_gate_agree(self):
        db, db_path = self.make_db("public.db")
        put_snapshot(db, T_OLDER, snapshot_body("older", T_OLDER))
        put_snapshot(db, T_1100, snapshot_body("bad", T_1300))
        db.commit()

        value = service.snapshot(db, "1", "7", as_of=T_NOON)
        self.assertEqual(value["tag"], "older")
        self.assertEqual(value["issuedAt"], T_OLDER)
        self.assertEqual(value["snapshotResolution"]["status"],
                         "fallback_older_valid")
        self.assertIn("OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST",
                      value["snapshotResolution"]["labels"])
        roster = service.roster_view(value)
        player = service.player_view(value, "p1")
        self.assertEqual(roster["issuedAt"], T_OLDER)
        self.assertEqual(roster["snapshotResolution"]["status"],
                         "fallback_older_valid")
        self.assertEqual(roster["players"][0]["games"][0]["forecastId"],
                         "f-older")
        self.assertEqual(player["games"][0]["forecastId"], "f-older")
        meta = service.public_meta(value)
        self.assertEqual(meta["snapshotResolution"]["fallbackReason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")

        # CLI projections (roster view) and player-lookup (individual view)
        # agree on the same fallback snapshot identity.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        base_cmd = [sys.executable, "-m", "fantasy_projections",
                    "--db", str(db_path)]
        roster_run = subprocess.run(
            base_cmd + ["projections", "--league", "1", "--roster", "7",
                        "--as-of", T_NOON],
            capture_output=True, text=True, env=env)
        self.assertEqual(roster_run.returncode, 0, roster_run.stderr)
        roster_cli = json.loads(roster_run.stdout)
        self.assertEqual(roster_cli["issuedAt"], T_OLDER)
        self.assertEqual(roster_cli["snapshotResolution"]["status"],
                         "fallback_older_valid")
        self.assertEqual(
            roster_cli["snapshotResolution"]["fallbackReason"],
            "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(
            roster_cli["players"][0]["games"][0]["forecastId"], "f-older")
        self.assertNotIn("f-bad", roster_run.stdout)
        player_run = subprocess.run(
            base_cmd + ["player-lookup", "--league", "1", "--roster", "7",
                        "--player", "p1", "--as-of", T_NOON],
            capture_output=True, text=True, env=env)
        self.assertEqual(player_run.returncode, 0, player_run.stderr)
        player_cli = json.loads(player_run.stdout)
        self.assertEqual(player_cli["issuedAt"], T_OLDER)
        self.assertEqual(player_cli["snapshotResolution"]["status"],
                         "fallback_older_valid")
        self.assertEqual(player_cli["games"][0]["forecastId"], "f-older")
        self.assertNotIn("f-bad", player_run.stdout)

        # Lock-In implicit record falls back to the same older snapshot with
        # explicit labels; finalize resolves the exact recorded revision.
        decision = record_decision(db)
        self.assertEqual(decision["forecastIssuedAt"], T_OLDER)
        selection = decision["evidence"]["forecast"]["snapshotSelection"]
        self.assertEqual(selection["resolutionStatus"],
                         "fallback_older_valid")
        self.assertTrue(selection["fallback"])
        self.assertEqual(selection["fallbackReason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertIn("OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST",
                      selection["labels"])
        self.assertEqual(selection["selectedStoredIssued"], T_OLDER)
        self.assertEqual(selection["selectedForecastIssuedAt"], T_OLDER)
        finalized = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-01T14:05:00+00:00")
        self.assertEqual(finalized["decisionId"], decision["decisionId"])
        self.assertEqual(finalized["forecastIssuedAt"], T_OLDER)
        self.assertEqual(finalized["gradeStatus"], "pending")

        # Lock-In explicit request at the conflicted instant fails with the
        # same specific conflict status as implicit/roster lookup.
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            record_decision(db, forecast_issued_at=T_1100)
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        explicit_ok = record_decision(
            db, forecast_issued_at=T_OLDER, score=21,
            now="2026-12-01T14:01:00+00:00")
        self.assertEqual(explicit_ok["forecastIssuedAt"], T_OLDER)
        explicit_selection = (
            explicit_ok["evidence"]["forecast"]["snapshotSelection"])
        self.assertEqual(explicit_selection["resolutionStatus"], "available")
        self.assertFalse(explicit_selection["fallback"])

        # Weekly-gate baseline resolution agrees for the Lock-In decision.
        stored_decision = lock_in._fetch_decision(
            db, decision["decisionId"])
        baseline, blockers = weekly_gate._resolve_baseline_forecast(
            db, stored_decision, None,
            cutoff_dt=datetime.fromisoformat("2026-12-01T14:00:00+00:00"))
        self.assertEqual(blockers, [])
        self.assertEqual(baseline["snapshot"]["issuedAt"], T_OLDER)
        self.assertEqual(baseline["snapshot"]["resolutionStatus"], "available")
        self.assertEqual(baseline["snapshotRow"]["issued"], T_OLDER)
        self.assertEqual(
            baseline["snapshotIdentityResolution"]["status"], "available")

        conflict_decision = dict(
            stored_decision, forecastIssuedAt=T_1100, issuedAt=T_1100)
        baseline_conflict, blockers_conflict = (
            weekly_gate._resolve_baseline_forecast(
                db, conflict_decision, None,
                cutoff_dt=datetime.fromisoformat("2026-12-01T14:00:00+00:00")))
        self.assertIsNone(baseline_conflict)
        self.assertIn("snapshot_identity_conflict", blockers_conflict)
        self.assertIn(
            "snapshot_identity_reason:SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT",
            blockers_conflict)

    def test_resolver_contract_cutoffs_explicit_requests_and_read_only(self):
        self.assertEqual(snapshot_identity.CONTRACT_VERSION,
                         "d16-snapshot-identity-1")
        for code in ("SNAPSHOT_ISSUED_TIMESTAMP_INVALID",
                     "SNAPSHOT_BODY_INVALID",
                     "SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID",
                     "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT",
                     "SNAPSHOT_IDENTITY_CONFLICT"):
            self.assertTrue(snapshot_identity.is_identity_reason(code))
        self.assertFalse(snapshot_identity.is_identity_reason("OTHER"))
        with self.assertRaises(ValueError):
            snapshot_identity.normalize_instant(
                datetime(2026, 12, 1, 12, 0, 0))
        with self.assertRaises(ValueError):
            snapshot_identity.normalize_instant("not-a-time")
        self.assertEqual(
            snapshot_identity.normalize_instant(INSTANT_OFFSET).isoformat(),
            INSTANT)

        db, _ = self.make_db("contract.db")
        put_snapshot(db, T_OLDER, snapshot_body("t1", T_OLDER))
        put_snapshot(db, "2026-12-01T10:00:00+00:00",
                     snapshot_body("t2", "2026-12-01T10:00:00+00:00"))
        db.commit()
        resolution = self.baseline_resolution(db)
        # Selection is read-only: rows and audit trail unchanged.
        before_rows = db.execute(
            "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
        before_audit = db.execute(
            "SELECT COUNT(*) FROM publication_conflicts").fetchone()[0]
        self.assertEqual(resolution["publicationConflictEvidence"], [])
        selection = snapshot_identity.select_snapshot(
            resolution, as_of="2026-12-01T09:00:00+00:00",
            purpose="test_as_of")
        self.assertTrue(selection["available"])
        self.assertEqual(selection["identity"]["payload"]["tag"], "t1")
        self.assertEqual(selection["selectionBasis"], "implicit_as_of")
        self.assertEqual(selection["status"], "available")
        self.assertFalse(selection["degraded"])
        self.assertEqual(
            snapshot_identity.select_snapshot(
                resolution, as_of="2026-12-01T11:00:00+00:00",
                purpose="test_as_of")["identity"]["payload"]["tag"], "t2")
        self.assertEqual(
            snapshot_identity.select_snapshot(
                resolution, purpose="test_latest")["identity"]["payload"]["tag"],
            "t2")
        # Before the earliest retained revision -> missing (never later).
        early = snapshot_identity.select_snapshot(
            resolution, as_of="2026-12-01T06:00:00+00:00",
            purpose="test_as_of")
        self.assertFalse(early["available"])
        self.assertEqual(early["status"], "unavailable_missing")
        self.assertEqual(early["code"], "SNAPSHOT_REVISION_NOT_FOUND")
        # Explicit request for a missing revision never substitutes a later one.
        explicit_missing = snapshot_identity.select_snapshot(
            resolution, requested_issued_at="2026-12-01T09:00:00+00:00",
            purpose="test_explicit")
        self.assertFalse(explicit_missing["available"])
        self.assertEqual(explicit_missing["status"], "unavailable_missing")
        self.assertTrue(explicit_missing["laterRevisionExists"])
        self.assertTrue(
            explicit_missing["resolution"]["neverSelectsLaterRevision"])
        self.assertEqual(
            explicit_missing["resolution"]["requestedIssuedAt"],
            "2026-12-01T09:00:00+00:00")
        with self.assertRaises(ValueError):
            snapshot_identity.select_snapshot(
                resolution, as_of=T_NOON, requested_issued_at=T_OLDER)
        error = snapshot_identity.selection_error(
            early, league="1", roster="7")
        self.assertIsInstance(error, ValueError)
        self.assertEqual(error.code, "SNAPSHOT_REVISION_NOT_FOUND")
        self.assertEqual(error.leagueId, "1")
        self.assertEqual(error.rosterId, "7")
        with self.assertRaises(ValueError):
            snapshot_identity.select_snapshot(
                resolution, as_of="2026-12-01T12:00:00",
                purpose="naive_cutoff")
        after_rows = db.execute(
            "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
        after_audit = db.execute(
            "SELECT COUNT(*) FROM publication_conflicts").fetchone()[0]
        self.assertEqual(before_rows, after_rows)
        self.assertEqual(before_audit, after_audit)


if __name__ == "__main__":
    unittest.main()
