"""D07 regressions: canonical UTC order for replay defaults and snapshots.

All databases, snapshots, appearances and timestamps in this module are
synthetic contract fixtures (or temporary restored copies).  None of these
tests touch the main database, main source tree or real evidence stores.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from . import (absence_pilot, final_coverage as fc,
               replay_labels as rt, revision_store, service)
from . import test_grading_consumers as tgc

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


if __name__ == "__main__":
    unittest.main()
