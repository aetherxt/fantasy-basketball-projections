"""Regression tests for retention utc."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import gzip
import hashlib
import importlib
import io
import json
import os
import shutil
import sqlite3
import sys
import unittest
import warnings

from . import input_retention
from . import replay_origin
from . import retention
from . import revision_store
from . import scorecard
from . import service
from .model import VERSION
from .scorecard import _grid_evidence
from .scorecard import _grid_for
from .scorecard import _input_revisions
from .scorecard import _known_by_cutoff
from .scorecard import _origin_iso
from .scorecard import _revision_identity
from .scorecard import _snapshot_revisions
from .scorecard import prune_appearance_revisions
from .scorecard import prune_appearance_revisions_with_report
from .scorecard import update_scorecard
from .service import _save_appearances
from .service import _save_team_games
from .service import connect
from .service import pack
from .service import unpack
from .test_revision_store import app_row
from .test_revision_store import team_row


# Retention utc

def _snapshot_body(stamp, player, game, forecast_id, *, draws=(19, 20),
                   date="2026-12-02", tipoff="2026-12-03T00:00:00+00:00",
                   model="m1", scoring="s1", weights=None):
    return {
        "leagueId": "1", "rosterId": "7", "issuedAt": stamp,
        "modelVersion": model, "scoringVersion": scoring,
        "scoringWeights": weights if weights is not None else {"pts": 1},
        "roster": [{"playerId": str(player)}],
        "forecasts": {str(player): [{
            "gameId": str(game), "date": date, "week": 8,
            "issuedAt": stamp, "tipoff": tipoff,
            "forecastBasis": "assumes_playing", "forecastId": forecast_id,
            "_draws": list(draws),
            "projectedFpts": {"p10": 15, "p25": 18, "p50": 19,
                              "p75": 21, "p90": 24},
        }]},
    }


def _add_snapshot(db, stamp, *, league="1", roster="7", player="p1",
                  game="g1", forecast_id=None, **kwargs):
    body = _snapshot_body(
        stamp, player, game, forecast_id or f"f-{stamp}", **kwargs)
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (str(league), str(roster), stamp, pack(body)))
    return body


def _app_row(pts=19, day="2026-11-30", game="g0", player="p0", **extra):
    # Complete box evidence must reconcile pts == 2*fgm + fg3m + ftm (D33);
    # derive the shooting line from the requested points total.
    points = max(0, int(pts))
    fg3m = 2 if points >= 2 else 0
    remaining = points - fg3m
    fgm = remaining // 2
    ftm = remaining - 2 * fgm
    row = {
        "game": game, "player": player, "date": day, "team": "DEN",
        "min": 32, "status": "played", "disciplineVerified": True,
        "pts": points, "fgm": fgm, "fga": max(16, fgm + 5), "fg3m": fg3m,
        "fg3a": 5, "ftm": ftm, "fta": max(4, ftm + 1), "oreb": 1, "dreb": 4,
        "ast": 6,
        "stl": 1, "blk": 0, "tov": 2, "pf": 1, "tf": 0, "ff": 0,
    }
    row.update(extra)
    return row


def _insert_appearance_revision(db, game, player, day, known_from, known_until,
                                body):
    db.execute(
        """INSERT OR REPLACE INTO appearance_revisions
           (game,player,date,known_from,known_until,body)
           VALUES (?,?,?,?,?,?)""",
        (str(game), str(player), day, known_from, known_until, pack(body)))


def _insert_appearance_current(db, game, player, day, known_from, body):
    db.execute(
        """INSERT OR REPLACE INTO appearances
           (game,player,date,body,known_from) VALUES (?,?,?,?,?)""",
        (str(game), str(player), day, pack(body), known_from))
    db.execute(
        """INSERT OR IGNORE INTO appearance_coverage
           (game,player,first_known_from) VALUES (?,?,?)""",
        (str(game), str(player), known_from))


def _create_pending_decision_tables(db):
    db.executescript("""
      DROP TABLE IF EXISTS lock_in_decisions;
      DROP TABLE IF EXISTS lock_in_decision_results;
      DROP TABLE IF EXISTS lock_in_decision_evidence;
      DROP TABLE IF EXISTS lock_in_decision_result_audit;
      CREATE TABLE lock_in_decisions (
        decision_id TEXT PRIMARY KEY,
        league TEXT NOT NULL,
        roster TEXT NOT NULL,
        player TEXT,
        issued_at TEXT,
        odds_payload TEXT
      );
      CREATE TABLE lock_in_decision_results (
        decision_id TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        grade_status TEXT,
        payload TEXT,
        finalization_cutoff TEXT
      );
    """)


class RetentionUtcTest(unittest.TestCase):
    def test_snapshot_offset_reproduction_keeps_actual_latest(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "repro.db")
            try:
                older_offset = "2026-12-02T00:30:00+05:00"  # Dec 1 19:30Z
                newer_utc = "2026-12-01T23:00:00+00:00"
                _add_snapshot(db, older_offset, player="p1", game="g1",
                              forecast_id="f_old")
                _add_snapshot(db, newer_utc, player="p2", game="g2",
                              forecast_id="f_new")
                self.assertEqual(
                    service.snapshot(db, "1", "7")["issuedAt"], newer_utc)
                pruned = retention.prune_snapshots(db, "1", "7", keep=1)
                self.assertEqual(pruned["deleted"], 1)
                self.assertEqual(pruned["retained"], 1)
                self.assertEqual(pruned["protectedIssued"], [])
                self.assertEqual(pruned["warnings"], [])
                remaining = [
                    row[0] for row in db.execute(
                        "SELECT issued FROM snapshots")]
                self.assertEqual(remaining, [newer_utc])
                self.assertEqual(
                    service.snapshot(db, "1", "7")["issuedAt"], newer_utc)
            finally:
                db.close()

    def test_prune_snapshots_text_order_subsecond_and_latest_n(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "order.db")
            try:
                # Negative offset: 01:00Z Dec 2, but lexically before Dec 1 23Z.
                negative = "2026-12-01T20:00:00-05:00"
                early = "2026-12-01T18:00:00+00:00"
                frac_low = "2026-12-01T23:00:00.100000+00:00"
                frac_high = "2026-12-01T23:00:00.200000+00:00"
                for stamp in (early, negative, frac_low, frac_high):
                    _add_snapshot(db, stamp)
                pruned = retention.prune_snapshots(db, "1", "7", keep=2)
                self.assertEqual(pruned["deleted"], 2)
                remaining = {
                    row[0] for row in db.execute(
                        "SELECT issued FROM snapshots")}
                self.assertEqual(remaining, {negative, frac_high})
                # keep=4 (all) must not alter canonical UTC order.
                _add_snapshot(db, early)
                before = [row[0] for row in db.execute(
                    "SELECT issued FROM snapshots ORDER BY issued DESC")]
                noop = retention.prune_snapshots(db, "1", "7", keep=4)
                self.assertEqual(noop["deleted"], 0)
                after = [row[0] for row in db.execute(
                    "SELECT issued FROM snapshots ORDER BY issued DESC")]
                self.assertEqual(after, before)
            finally:
                db.close()

    def test_equivalent_instants_conflict_and_invalid_timestamp(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "equiv.db")
            try:
                instant_a = "2026-12-02T04:00:00+05:00"  # Dec 1 23:00Z
                instant_b = "2026-12-01T23:00:00Z"
                old = "2026-12-01T19:30:00+00:00"
                body = _add_snapshot(db, instant_a, forecast_id="f_same")
                db.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?)",
                    ("1", "7", instant_b, pack(body)))
                _add_snapshot(db, old, player="p_old", forecast_id="f_old")
                pruned = retention.prune_snapshots(db, "1", "7", keep=1)
                self.assertEqual(pruned["deleted"], 1)
                # Both equivalent spellings of the latest unique revision stay.
                remaining = {
                    row[0] for row in db.execute(
                        "SELECT issued FROM snapshots")}
                self.assertEqual(remaining, {instant_a, instant_b})
                self.assertEqual(pruned["retained"], 2)
                self.assertEqual(pruned["conflictingIssued"], [])

                # Conflicting payloads at one canonical instant are preserved
                # with warnings and explicit conflict audit.
                db.execute("DELETE FROM snapshots")
                db.execute("DELETE FROM publication_conflicts")
                conflict_a = "2026-12-02T04:00:00+05:00"
                conflict_b = "2026-12-01T23:00:00Z"
                _add_snapshot(db, conflict_a, forecast_id="f_a")
                db.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?)",
                    ("1", "7", conflict_b,
                     pack(_snapshot_body(conflict_b, "p_b", "g_b", "f_b"))))
                _add_snapshot(db, old, player="p_old", forecast_id="f_old")
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    pruned = retention.prune_snapshots(db, "1", "7", keep=1)
                self.assertEqual(pruned["deleted"], 1)
                self.assertEqual(
                    set(pruned["conflictingIssued"]),
                    {conflict_a, conflict_b})
                self.assertTrue(pruned["warnings"])
                self.assertTrue(caught)
                remaining = {
                    row[0] for row in db.execute(
                        "SELECT issued FROM snapshots")}
                self.assertEqual(remaining, {conflict_a, conflict_b})
                conflicts = revision_store.publication_conflicts(db)
                self.assertEqual(len(conflicts), 1)
                # Retry is idempotent and does not duplicate conflict audit.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    retention.prune_snapshots(db, "1", "7", keep=1)
                self.assertEqual(
                    len(revision_store.publication_conflicts(db)), 1)

                # Invalid legacy timestamp is retained with a warning and does
                # not consume a latest-N slot for valid rows.
                db.execute("DELETE FROM snapshots")
                _add_snapshot(db, "not-a-timestamp")
                _add_snapshot(db, old, player="p_old", forecast_id="f_old")
                newer = "2026-12-01T23:00:00+00:00"
                _add_snapshot(db, newer, player="p_new", forecast_id="f_new")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pruned = retention.prune_snapshots(
                        db, "1", "7", keep=1)
                self.assertEqual(pruned["deleted"], 1)
                self.assertEqual(pruned["invalidIssued"], ["not-a-timestamp"])
                self.assertTrue(any("unparseable" in item
                                    for item in pruned["warnings"]))
                remaining = {
                    row[0] for row in db.execute(
                        "SELECT issued FROM snapshots")}
                self.assertEqual(remaining, {"not-a-timestamp", newer})
            finally:
                db.close()

    def test_pending_decision_protects_snapshot_and_form_state_identity(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "pending.db")
            try:
                _create_pending_decision_tables(db)
                protected_offset = "2026-12-02T00:30:00+05:00"  # 19:30Z
                protected_canonical = "2026-12-01T19:30:00+00:00"
                deleted = "2026-10-31T00:00:00+00:00"
                _add_snapshot(db, deleted, player="p_del",
                              forecast_id="f_deleted")
                _add_snapshot(db, protected_offset, player="p_prot",
                              forecast_id="f_protected")
                # 24 newer snapshots fill the rolling window.
                for offset in range(24):
                    stamp = (datetime(2026, 12, 5, tzinfo=timezone.utc)
                             + timedelta(hours=offset)).isoformat()
                    _add_snapshot(db, stamp, player=f"p_new{offset}",
                                  forecast_id=f"f_new{offset}")
                db.execute(
                    """INSERT INTO lock_in_decisions
                       (decision_id,league,roster,player,issued_at,odds_payload)
                       VALUES (?,?,?,?,?,?)""",
                    ("d_pending", "1", "7", "p_prot", protected_offset,
                     json.dumps({"games": [{
                         "gameId": "g1", "forecastId": "f_protected"}]})))
                # Equivalent canonical form-state spelling for protected row.
                db.execute(
                    "INSERT INTO form_states VALUES (?,?,?,?,?)",
                    ("p_prot", protected_canonical, "v1", "hash",
                     pack({"state": "protected"})))
                db.execute(
                    "INSERT INTO form_states VALUES (?,?,?,?,?)",
                    ("p_del", deleted, "v1", "hash", pack({"state": "deleted"})))
                db.execute(
                    "INSERT INTO form_states VALUES (?,?,?,?,?)",
                    ("p_invalid", "not-a-form-time", "v1", "hash",
                     pack({"state": "invalid"})))
                summary = service._apply_refresh_retention(
                    db, "1", "7",
                    now=datetime(2026, 12, 20, tzinfo=timezone.utc),
                    retention_days=None)
                self.assertIsNone(summary)
                remaining = {
                    row[0] for row in db.execute("SELECT issued FROM snapshots")}
                self.assertIn(protected_offset, remaining)
                self.assertNotIn(deleted, remaining)
                self.assertEqual(len(remaining), 25)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 1)
                form_players = {
                    row[0] for row in db.execute(
                        "SELECT DISTINCT player FROM form_states")}
                self.assertIn("p_prot", form_players)
                self.assertNotIn("p_del", form_players)
                self.assertIn("p_invalid", form_players)
            finally:
                db.close()

    def test_appearance_reproduction_keeps_prior_retained_snapshot_version(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "appearance.db")
            try:
                older_offset = "2026-12-02T00:30:00+05:00"  # 19:30Z
                newer_utc = "2026-12-01T23:00:00+00:00"
                _add_snapshot(db, older_offset, player="p1", game="g1",
                              forecast_id="f_old", date="2026-11-30")
                _add_snapshot(db, newer_utc, player="p2", game="g2",
                              forecast_id="f_new", date="2026-11-30")
                old_body = _app_row(19)
                new_body = _app_row(17)
                _insert_appearance_revision(
                    db, "g0", "p0", "2026-11-30",
                    "2026-12-01T18:00:00Z", "2026-12-01T21:00:00Z", old_body)
                _insert_appearance_current(
                    db, "g0", "p0", "2026-11-30",
                    "2026-12-01T21:00:00Z", new_body)
                db.commit()
                before = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g0", "p0", older_offset)
                self.assertEqual(before["status"], "available")
                self.assertEqual(before["body"]["pts"], 19)
                self.assertEqual(prune_appearance_revisions(db), 0)
                after = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g0", "p0", older_offset)
                self.assertEqual(after["status"], "available")
                self.assertEqual(after["body"]["pts"], 19)
                later = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g0", "p0", newer_utc)
                self.assertEqual(later["body"]["pts"], 17)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM source_revision_expirations"
                ).fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions"
                ).fetchone()[0], 1)
            finally:
                db.close()

    def test_appearance_prune_ended_intervals_and_expiry_audit(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "expire.db")
            try:
                snapshot_stamp = "2026-12-01T23:00:00+00:00"
                _add_snapshot(db, snapshot_stamp, forecast_id="f_snap",
                              date="2026-11-30")
                # Ended exactly at cutoff (exclusive end <= cutoff): deletable.
                _insert_appearance_revision(
                    db, "g1", "p1", "2026-11-30",
                    "2026-12-02T00:00:00+05:00",  # Dec 1 19:00Z
                    "2026-12-02T04:00:00+05:00",  # Dec 1 23:00Z exact
                    _app_row(19))
                # Ended after cutoff by one microsecond: retained.
                _insert_appearance_revision(
                    db, "g2", "p2", "2026-11-30",
                    "2026-12-01T18:00:00+00:00",
                    "2026-12-01T23:00:00.000001+00:00",
                    _app_row(18))
                # Ended before cutoff: deletable and records canonical audit.
                _insert_appearance_revision(
                    db, "g3", "p3", "2026-11-30",
                    "2026-12-01T18:00:00+00:00",
                    "2026-12-01T20:00:00+00:00",
                    _app_row(17))
                db.commit()
                report = prune_appearance_revisions_with_report(db)
                self.assertEqual(report["deleted"], 2)
                self.assertEqual(report["expiredRows"], 2)
                remaining = {
                    (row[0], row[1], row[3])
                    for row in db.execute(
                        """SELECT game,player,date,known_from,known_until
                           FROM appearance_revisions""")}
                self.assertEqual(
                    remaining,
                    {("g2", "p2", "2026-12-01T18:00:00+00:00")})
                audit = db.execute(
                    """SELECT game,known_from,known_until
                       FROM source_revision_expirations ORDER BY game"""
                ).fetchall()
                self.assertEqual(audit, [
                    ("g1", "2026-12-01T19:00:00+00:00",
                     "2026-12-01T23:00:00+00:00"),
                    ("g3", "2026-12-01T18:00:00+00:00",
                     "2026-12-01T20:00:00+00:00"),
                ])
                self.assertEqual(prune_appearance_revisions(db), 0)
            finally:
                db.close()

    def test_appearance_prune_invalid_conflict_and_transaction_retry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "conflict.db")
            try:
                snapshot_stamp = "2026-12-01T23:00:00+00:00"
                _add_snapshot(db, snapshot_stamp, forecast_id="f_snap")
                _insert_appearance_revision(
                    db, "g_bad", "p1", "2026-11-30",
                    "2026-12-01T18:00:00+00:00", "not-a-time",
                    _app_row(19))
                _insert_appearance_revision(
                    db, "g_bad2", "p2", "2026-11-30",
                    "not-a-from", "2026-12-01T20:00:00+00:00",
                    _app_row(19))
                # Equivalent canonical starts with differing bodies: preserve.
                _insert_appearance_revision(
                    db, "g_conf", "p3", "2026-11-30",
                    "2026-12-01T18:00:00Z", "2026-12-01T20:00:00Z",
                    _app_row(19))
                _insert_appearance_revision(
                    db, "g_conf", "p3", "2026-11-30",
                    "2026-12-02T00:00:00+05:00",  # Dec 1 19:00Z not same!
                    "2026-12-01T20:00:00Z", _app_row(18))
                # Use truly equivalent spelling for conflict (18:00Z in +05).
                db.execute(
                    "UPDATE appearance_revisions SET known_from=? "
                    "WHERE game='g_conf' AND known_from=?",
                    ("2026-12-01T23:00:00+05:00",
                     "2026-12-02T00:00:00+05:00"))
                _insert_appearance_revision(
                    db, "g_old", "p_old", "2026-11-30",
                    "2026-12-01T18:00:00+00:00",
                    "2026-12-01T21:00:00+00:00", _app_row(15))
                db.commit()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    report = prune_appearance_revisions_with_report(db)
                self.assertEqual(report["deleted"], 1)
                self.assertEqual(report["conflictingRowsRetained"], 2)
                self.assertTrue(any("unparseable" in item
                                    for item in report["warnings"]))
                self.assertTrue(caught)
                remaining = db.execute(
                    "SELECT game,player,known_from FROM appearance_revisions"
                ).fetchall()
                self.assertEqual(len(remaining), 4)
                self.assertIn(("g_bad", "p1", "2026-12-01T18:00:00+00:00"),
                              remaining)
                self.assertIn(("g_bad2", "p2", "not-a-from"), remaining)
                conflicts = db.execute(
                    "SELECT kind,resolution FROM source_revision_conflicts"
                ).fetchall()
                self.assertIn(("appearance",
                               "equivalent_timestamp_payload_conflict_retained"),
                              conflicts)
                # Transaction rollback on audit failure keeps rows intact.
                _insert_appearance_revision(
                    db, "g_tx", "p_tx", "2026-11-30",
                    "2026-12-01T18:00:00+00:00",
                    "2026-12-01T20:00:00+00:00", _app_row(11))
                db.commit()
                with mock.patch.object(
                        revision_store, "record_expired_revisions",
                        side_effect=RuntimeError("audit failure")):
                    with self.assertRaises(RuntimeError):
                        prune_appearance_revisions(db)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game='g_tx'").fetchone()[0], 1)
                audit_before = db.execute(
                    "SELECT COUNT(*) FROM source_revision_expirations"
                ).fetchone()[0]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    report = prune_appearance_revisions_with_report(db)
                self.assertEqual(report["deleted"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game='g_tx'").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM source_revision_expirations"
                ).fetchone()[0], audit_before + 1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.assertEqual(prune_appearance_revisions(db), 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM source_revision_expirations"
                ).fetchone()[0], audit_before + 1)
            finally:
                db.close()

    def test_appearance_prune_keeps_pending_decision_cutoff(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "pending-app.db")
            try:
                _create_pending_decision_tables(db)
                # Retained snapshot is much newer than a pending decision's
                # forecast origin; revision active at the decision origin stays.
                _add_snapshot(db, "2026-12-10T00:00:00+00:00",
                              forecast_id="f_snap")
                _insert_appearance_revision(
                    db, "g_pend", "p_pend", "2026-11-30",
                    "2026-12-01T18:00:00+00:00",
                    "2026-12-01T21:00:00+00:00", _app_row(19))
                db.execute(
                    """INSERT INTO lock_in_decisions
                       (decision_id,league,roster,player,issued_at,odds_payload)
                       VALUES (?,?,?,?,?,?)""",
                    ("d_pending", "1", "7", "p_pend",
                     "2026-12-01T19:30:00+00:00", json.dumps({"games": []})))
                db.commit()
                self.assertEqual(prune_appearance_revisions(db), 0)
                resolved = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g_pend", "p_pend",
                    "2026-12-01T19:30:00+00:00")
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["body"]["pts"], 19)
            finally:
                db.close()

    def test_grid_cutoff_utc_date_and_unfrozen_evidence_pruning(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "grid.db")
            try:
                old_offset = "2026-12-02T00:30:00+05:00"  # Dec 1 19:30Z
                _add_snapshot(db, old_offset, forecast_id="f_old",
                              date="2026-12-05")
                _save_appearances(
                    db, [_app_row(12, day="2026-11-30", game="h1", player="h1")],
                    "2026-11-30T12:00:00+00:00")
                # Same UTC cutoff date as the offset snapshot: excluded.
                _save_appearances(
                    db, [_app_row(25, day="2026-12-01", game="h2", player="h2")],
                    "2026-11-30T14:00:00+00:00")
                grid = _grid_for(db, "1", "s1", {"pts": 1}, old_offset,
                                 persist=True, now=service.utc())
                self.assertEqual(grid["scores"], [12.0])
                self.assertEqual(grid["basedThrough"], "2026-11-30")
                self.assertEqual(grid["cutoff"],
                                 "2026-12-01T19:30:00+00:00")
                evidence = db.execute(
                    "SELECT cutoff FROM scorecard_grid_evidence").fetchall()
                self.assertEqual(
                    evidence, [("2026-12-01T19:30:00+00:00",)])
                contexts = scorecard._unfrozen_grid_contexts(db, set())
                self.assertIn(
                    ("1", "s1", "2026-12-01T19:30:00+00:00"), contexts)
                # Equivalent offset and UTC spellings normalize to one key.
                _add_snapshot(db, "2026-12-01T19:30:00+00:00",
                              forecast_id="f_same_instant",
                              date="2026-12-05")
                contexts = scorecard._unfrozen_grid_contexts(db, set())
                self.assertEqual(len(contexts), 1)
                self.assertIn(
                    ("1", "s1", "2026-12-01T19:30:00+00:00"), contexts)
            finally:
                db.close()

    def test_grid_date_only_cutoff_preserves_whole_date_policy(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "grid-date.db")
            try:
                _save_appearances(
                    db, [_app_row(12, day="2026-11-30", game="h1", player="h1")],
                    "2026-11-30T12:00:00+00:00")
                _save_appearances(
                    db, [_app_row(25, day="2026-12-01", game="h2", player="h2")],
                    "2026-11-30T14:00:00+00:00")
                date_only = _grid_for(
                    db, "date", "s1", {"pts": 1}, "2026-12-01",
                    persist=True, now=service.utc())
                self.assertEqual(date_only["scores"], [12.0])
                self.assertEqual(date_only["cutoff"], "2026-12-01")
                self.assertEqual(db.execute(
                    """SELECT cutoff FROM scorecard_grid_evidence
                       WHERE league='date'""").fetchall(),
                    [("2026-12-01",)])
                timestamp = _grid_for(
                    db, "stamp", "s1", {"pts": 1},
                    "2026-12-01T12:00:00+00:00",
                    persist=True, now=service.utc())
                self.assertEqual(timestamp["scores"], [12.0])
                self.assertEqual(timestamp["cutoff"],
                                 "2026-12-01T12:00:00+00:00")
            finally:
                db.close()

    def test_known_by_cutoff_uses_utc_instants_and_date_policy(self):
        self.assertTrue(_known_by_cutoff(
            "2026-12-02T00:30:00+05:00",
            "2026-12-01T23:00:00+00:00"))
        self.assertFalse(_known_by_cutoff(
            "2026-12-02T00:30:00+05:00",
            "2026-12-01T19:00:00+00:00"))
        self.assertTrue(_known_by_cutoff(
            "2026-12-02T00:30:00+05:00", "2026-12-01"))
        self.assertTrue(_known_by_cutoff(
            "2026-12-02T04:00:00+05:00", "2026-12-01"))
        self.assertFalse(_known_by_cutoff(
            "2026-12-02T06:00:00+05:00", "2026-12-01"))
        self.assertFalse(_known_by_cutoff("not-a-time",
                                          "2026-12-01T23:00:00+00:00"))
        self.assertTrue(_known_by_cutoff("", "2026-12-01T23:00:00+00:00"))

    def test_backfill_appearance_coverage_uses_canonical_earliest(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "backfill.db")
            try:
                # Legacy offset spelling later in text but earlier instant.
                _insert_appearance_revision(
                    db, "g1", "p1", "2026-11-30",
                    "2026-12-02T00:30:00+05:00", "2026-12-01T21:00:00Z",
                    _app_row(19))
                _insert_appearance_current(
                    db, "g1", "p1", "2026-11-30",
                    "2026-12-01T21:00:00Z", _app_row(17))
                db.execute("DELETE FROM appearance_coverage")
                service._backfill_appearance_coverage(db)
                self.assertEqual(revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-01T20:00:00+00:00")["body"]["pts"], 19)
                self.assertEqual(db.execute(
                    """SELECT first_known_from FROM appearance_coverage
                       WHERE game='g1' AND player='p1'""").fetchone()[0],
                    "2026-12-01T19:30:00+00:00")
            finally:
                db.close()

    def test_input_retention_snapshot_pin_protects_offset_appearance(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "pins.db")
            try:
                snapshot_stamp = "2026-12-02T00:30:00+05:00"  # 19:30Z
                _add_snapshot(db, snapshot_stamp, forecast_id="f_snap",
                              date="2026-11-30")
                _insert_appearance_revision(
                    db, "g1", "p1", "2026-11-30",
                    "2026-12-01T18:00:00Z",
                    "2026-12-01T21:00:00Z", _app_row(19))
                _insert_appearance_revision(
                    db, "g2", "p2", "2026-11-30",
                    "2026-12-01T18:00:00Z",
                    "2026-12-01T19:00:00Z", _app_row(17))
                db.commit()
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1,
                    now="2026-12-03T00:00:00+00:00",
                    kinds=("appearance",))
                self.assertEqual(applied["expiredRows"], 1)
                remaining = db.execute(
                    "SELECT game,known_from FROM appearance_revisions"
                ).fetchall()
                # g1 is active at the retained snapshot instant; g2 expired.
                self.assertEqual(
                    remaining, [("g1", "2026-12-01T18:00:00Z")])
                self.assertEqual(input_retention.expiry_audit_trail(
                    db)[0]["entityKey"], ["g2", "p2"])
            finally:
                db.close()

    def test_scorecard_revision_ordering_and_identity_with_offsets(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "scorecard-order.db")
            try:
                old_offset = "2026-12-02T00:30:00+05:00"
                new_utc = "2026-12-01T23:00:00+00:00"
                _add_snapshot(db, old_offset, player="p1", game="g1",
                              forecast_id="f_old", draws=(19, 20))
                _add_snapshot(db, new_utc, player="p1", game="g1",
                              forecast_id="f_new", draws=(21, 22))
                update_scorecard(db, "1", now=service.utc())
                snaps = _snapshot_revisions(db, "1")
                self.assertEqual(
                    [item["forecastId"] for item in snaps],
                    ["f_new", "f_old"])
                inputs = _input_revisions(db, "1")
                self.assertEqual(
                    [item["forecastId"] for item in inputs],
                    ["f_new", "f_old"])
                # Equivalent stored spellings identify one revision origin.
                old_rev = {"league": "1", "roster": "7", "player": "p1",
                           "game": "g1", "scoringVersion": "s1",
                           "modelVersion": "m1",
                           "issuedAt": "2026-12-01T19:30:00Z",
                           "forecastId": "f_x", "tipoff": "t"}
                same_rev = {**old_rev,
                            "issuedAt": "2026-12-02T00:30:00+05:00"}
                self.assertEqual(_revision_identity(old_rev),
                                 _revision_identity(same_rev))
                self.assertEqual(
                    _origin_iso("2026-12-02T00:30:00+05:00"),
                    "2026-12-01T19:30:00+00:00")
            finally:
                db.close()

    def test_form_state_cleanup_cutoff_and_exact_identity_across_scopes(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "forms.db")
            try:
                offset = "2026-12-02T00:30:00+05:00"  # 19:30Z
                newer = "2026-12-01T23:00:00+00:00"
                _add_snapshot(db, offset, league="1", roster="7",
                              forecast_id="f_old")
                _add_snapshot(db, newer, league="2", roster="8",
                              forecast_id="f_new")
                for player, as_of in (
                        ("p_old", "2026-12-01T18:00:00+00:00"),
                        ("p_equal", "2026-12-01T19:30:00+00:00"),
                        ("p_new", "2026-12-01T23:00:00+00:00"),
                        ("p_bad", "not-a-time")):
                    db.execute(
                        "INSERT INTO form_states VALUES (?,?,?,?,?)",
                        (player, as_of, "v1", "hash", pack({"p": player})))
                report = service._cleanup_form_states_for_retained_snapshots(
                    db, {"protected": 0, "retainedBeyondWindow": [],
                         "conflictingIssued": []})
                self.assertEqual(report["mode"],
                                 "older_than_earliest_retained")
                remaining = {
                    row[0] for row in db.execute(
                        "SELECT DISTINCT player FROM form_states")}
                self.assertEqual(remaining, {"p_equal", "p_new", "p_bad"})
                self.assertTrue(any("unparseable" in item
                                    for item in report["warnings"]))
                # Exact retained identity mode compares canonical instants,
                # not raw snapshot text.
                db.execute("DELETE FROM form_states")
                for player, as_of in (
                        ("p_prot", "2026-12-01T19:30:00+00:00"),
                        ("p_deleted", "2026-10-31T00:00:00+00:00"),
                        ("p_bad", "not-a-time")):
                    db.execute(
                        "INSERT INTO form_states VALUES (?,?,?,?,?)",
                        (player, as_of, "v1", "hash", pack({"p": player})))
                report = service._cleanup_form_states_for_retained_snapshots(
                    db, {"protected": 1, "retainedBeyondWindow": [],
                         "conflictingIssued": []})
                self.assertEqual(report["mode"],
                                 "exact_retained_snapshot_identity")
                remaining = {
                    row[0] for row in db.execute(
                        "SELECT DISTINCT player FROM form_states")}
                self.assertEqual(remaining, {"p_prot", "p_bad"})
            finally:
                db.close()

    def test_input_retention_canonical_feature_event_expiry_and_dry_run(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "compact.db"
            db = connect(path)
            try:
                T0 = "2026-12-01T18:00:00+00:00"
                # role_events versioned table: offset start ordering and ties.
                def role(known_from, end=None):
                    event = {
                        "player": "1001", "type": "trade",
                        "effectiveDate": "2026-12-01",
                        "knownFrom": known_from, "endDate": end,
                        "team": "DEN", "source": "documented_role_event",
                    }
                    db.execute(
                        """INSERT INTO role_events
                           (player,effective_date,event_type,known_from,body)
                           VALUES (?,?,?,?,?)""",
                        ("1001", "2026-12-01", "trade", known_from,
                         pack(event)))
                role("2026-12-01T19:30:00+00:00")          # older 18:00Z? no
                role("2026-12-02T00:00:00+05:00")          # 19:00Z older
                role("2026-12-01T21:00:00+00:00")          # newest
                # Equivalent canonical start tie must never expire either row.
                role("2026-12-01T22:00:00Z", end="2026-12-02")
                role("2026-12-02T03:00:00+05:00",
                     end="2026-12-02")  # 22:00Z same instant
                # Invalid legacy timestamp retained with warning.
                db.execute(
                    """INSERT INTO role_events
                       (player,effective_date,event_type,known_from,body)
                       VALUES (?,?,?,?,?)""",
                    ("1002", "2026-12-01", "trade", "not-a-time",
                     pack({"player": "1002", "type": "trade",
                           "effectiveDate": "2026-12-01",
                           "knownFrom": "not-a-time"})))
                # Explicit-interval appearance revision legacy offset.
                _insert_appearance_revision(
                    db, "g_old", "p_old", "2026-11-30",
                    "2026-12-02T00:00:00+05:00",  # 19:00Z
                    "2026-12-02T04:00:00+05:00",  # 23:00Z
                    _app_row(19))
                db.commit()
                now = "2026-12-03T00:00:00+00:00"
                # 1 day window cutoff Dec 2 00:00Z; role newest starts 21Z
                # -> earlier 19Z row interval ended at 19:30Z etc.
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now=now, dry_run=True,
                    kinds=("role_events", "appearance"))
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(
                    dry["expiredRows"], 0)
                self.assertGreater(dry["wouldExpireRows"], 0)
                self.assertTrue(any("unparseable" in item
                                    for item in dry["warnings"]))
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions"
                ).fetchone()[0], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM input_retention_runs"
                ).fetchone()[0], 0)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now=now,
                    kinds=("role_events", "appearance"))
                self.assertTrue(applied["applied"])
                # Old appearance interval ended 23Z <= cutoff: expired.
                self.assertEqual(
                    applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions"
                ).fetchone()[0], 0)
                # Three old role intervals ended before cutoff; the
                # equivalent-timestamp tie rows and invalid row are retained.
                self.assertEqual(
                    applied["kinds"]["role_events"]["expiredRows"], 3)
                remaining = sorted(
                    row[0] for row in db.execute(
                        "SELECT known_from FROM role_events"))
                self.assertEqual(len(remaining), 3)
                self.assertNotIn("2026-12-01T19:30:00+00:00", remaining)
                self.assertNotIn("2026-12-02T00:00:00+05:00", remaining)
                self.assertNotIn("2026-12-01T21:00:00+00:00", remaining)
                self.assertIn("2026-12-01T22:00:00Z", remaining)
                self.assertIn("2026-12-02T03:00:00+05:00", remaining)
                self.assertIn("not-a-time", remaining)
                self.assertEqual(applied["sourceRevisionAuditRowsWritten"], 1)
                # Idempotent retry does not duplicate audit or runs.
                again = input_retention.expire_compact_inputs(
                    db, retention_days=1, now=now,
                    kinds=("role_events", "appearance"))
                self.assertEqual(again["expiredRows"], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM input_retention_runs"
                ).fetchone()[0], 2)
                coverage = input_retention.compact_input_coverage(
                    db, kind="role_events", include_pins=False)
                self.assertEqual(
                    coverage["kinds"]["role_events"]["earliestVersion"],
                    "2026-12-01T22:00:00+00:00")
                self.assertIn(
                    "invalidVersionRows",
                    coverage["kinds"]["role_events"])
                self.assertEqual(
                    coverage["kinds"]["role_events"]["invalidVersionRows"], 1)
            finally:
                db.close()

    def test_refresh_retention_and_cli_maintenance_with_protected_snapshot(self):
        from .test_projections import add_retention_snapshot, save_retention_final
        import importlib
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "refresh-cli.db"
            db = connect(path)
            try:
                save_retention_final(
                    db, "p_old", "g-old", "2026-12-05", pts=25,
                    known="2026-12-06T00:00:00+00:00")
                save_retention_final(
                    db, "p_expire", "g-expire", "2026-12-05", pts=24,
                    known="2026-12-06T00:00:00+00:00")
                # Offset issued stamp at 2026-12-04 12:00Z protected snapshot.
                protected_offset = "2026-12-04T17:00:00+05:00"
                add_retention_snapshot(
                    db, "1", "7", protected_offset, [{
                        "player": "p_old", "game": "g-old",
                        "date": "2026-12-05",
                        "tipoff": "2026-12-05T12:00:00+00:00",
                        "forecast_id": "f_old", "draws": [20, 25, 30],
                        "projected": {"p10": 20, "p25": 23, "p50": 25,
                                      "p75": 27, "p90": 30},
                    }, {
                        "player": "p_expire", "game": "g-expire",
                        "date": "2026-12-05",
                        "tipoff": "2026-12-05T12:00:00+00:00",
                        "forecast_id": "f_expire", "draws": [19, 24, 29],
                        "projected": {"p10": 19, "p25": 22, "p50": 24,
                                      "p75": 26, "p90": 29},
                    }])
                add_retention_snapshot(
                    db, "1", "7", "2026-11-01T00:00:00+00:00", [{
                        "player": "p_del", "game": "g-del",
                        "date": "2026-11-02",
                        "tipoff": "2026-11-02T00:00:00+00:00",
                        "forecast_id": "f_del", "draws": [10, 12],
                        "projected": {"p10": 7, "p25": 9, "p50": 11,
                                      "p75": 13, "p90": 15},
                    }])
                for offset in range(24):
                    stamp = (datetime(2026, 12, 5, tzinfo=timezone.utc)
                             + timedelta(hours=offset)).isoformat()
                    add_retention_snapshot(
                        db, "1", "7", stamp, [{
                            "player": f"p_extra{offset}",
                            "game": f"g-extra{offset}",
                            "date": "2026-12-30",
                            "tipoff": "2026-12-30T00:00:00+00:00",
                            "forecast_id": f"f-extra{offset}",
                            "draws": [10, 12],
                            "projected": {"p10": 7, "p25": 9,
                                          "p50": 11, "p75": 13,
                                          "p90": 15},
                        }])
                db.execute(
                    """INSERT INTO lock_in_decisions
                       (decision_id,league_id,roster_id,player_id,week,
                        decision_at,deadline,score_to_beat,game_ids,action,
                        score_source,eligibility_source,forecast_issued_at,
                        schedule_version,model_version,scoring_version,
                        scoring_weights,comparison_scope,odds,game_inputs,
                        recorded_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    ("d_prot", "1", "7", "p_old", 8,
                     "2026-12-04T12:00:00+00:00",
                     "2026-12-05T12:00:00+00:00", 22.0,
                     json.dumps(["g-old"]), "lock", "user_entered",
                     "user_entered", protected_offset, "sched-1", "m1",
                     "s1", json.dumps({"pts": 1.0}), "weekly",
                     json.dumps({"games": [{
                         "gameId": "g-old", "forecastId": "f_old"}]}),
                     json.dumps([]), "2026-12-04T12:00:00+00:00"))
                db.execute(
                    "INSERT INTO form_states VALUES (?,?,?,?,?)",
                    ("p_old", "2026-12-04T12:00:00+00:00", "v1", "h",
                     pack({"p": "p_old"})))
                update_scorecard(db, "1", now=service.utc())
                db.commit()
            finally:
                db.close()

            # Normal refresh retention with opt-in draw window.
            db = connect(path)
            try:
                summary = service._apply_refresh_retention(
                    db, "1", "7",
                    now=datetime(2026, 12, 20, 12, tzinfo=timezone.utc),
                    retention_days=7)
                self.assertIsNotNone(summary)
                self.assertEqual(summary["snapshots"]["deleted"], 1)
                self.assertEqual(summary["snapshots"]["protected"], 1)
                remaining = {
                    row[0] for row in db.execute(
                        "SELECT issued FROM snapshots")}
                self.assertIn(protected_offset, remaining)
                self.assertNotIn("2026-11-01T00:00:00+00:00", remaining)
                self.assertEqual(len(remaining), 25)
                self.assertEqual(
                    {row[0] for row in db.execute(
                        "SELECT DISTINCT player FROM form_states")},
                    {"p_old"})
                self.assertEqual(summary["expiredInputs"], 1)
                self.assertEqual(summary["decisionProtectedInputs"], 1)
                db.commit()
            finally:
                db.close()

            # CLI maintenance remains opt-in, dry-run is read-only, apply
            # preserves the pending decision snapshot and protected inputs.
            before = path.read_bytes()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            clean_env = {key: value for key, value in os.environ.items()
                         if key not in {
                             retention.ENV_RETENTION_DAYS,
                             input_retention.ENV_COMPACT_RETENTION_DAYS}}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1", "--roster", "7",
                        "--retention-days", "7", "--dry-run"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    dry = json.loads(buffer.getvalue())
                self.assertTrue(dry["dryRun"])
                self.assertEqual(dry["wouldExpireInputs"], 0)
                self.assertEqual(dry["alreadyExpiredInputs"], 1)
                self.assertEqual(path.read_bytes(), before)
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1", "--roster", "7",
                        "--retention-days", "7"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    applied = json.loads(buffer.getvalue())
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["snapshots"] if "snapshots" in applied
                                 else 0, 0)
                check = sqlite3.connect(path)
                try:
                    self.assertEqual(check.execute(
                        "SELECT COUNT(*) FROM snapshots WHERE issued=?",
                        (protected_offset,)).fetchone()[0], 1)
                    self.assertEqual(check.execute(
                        "SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0],
                        1)
                finally:
                    check.close()

    @unittest.skipUnless(
        (Path("/home/aether/Documents/fantasy/fantasy-projections/data/backups/"
              "player-projections-main-backup-20261223-180348.sqlite3").is_file()
         or os.environ.get("FANTASY_PROJECTIONS_BASELINE_DB")),
        "consistent baseline backup unavailable")
    def test_restored_baseline_db_canonical_pruning_preserves_data(self):
        source = os.environ.get("FANTASY_PROJECTIONS_BASELINE_DB")
        if not source:
            source = ("/home/aether/Documents/fantasy/fantasy-projections/"
                      "data/backups/"
                      "player-projections-main-backup-20261223-180348.sqlite3")
        with TemporaryDirectory(prefix="c22-baseline-") as tmp:
            path = Path(tmp) / "restored.sqlite3"
            shutil.copyfile(source, path)
            db = connect(path)
            try:
                snapshots_before = db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0]
                revisions_before = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                self.assertGreater(snapshots_before, 0)
                self.assertGreater(revisions_before, 0)
                league, roster = db.execute(
                    "SELECT league,roster FROM snapshots LIMIT 1").fetchone()
                # Keep only the newest two retained snapshots on the restored
                # temporary copy; no main data is modified.
                pruned = retention.prune_snapshots(
                    db, league, roster, keep=2)
                self.assertGreater(pruned["deleted"], 0)
                remaining = [row[0] for row in db.execute(
                    "SELECT issued FROM snapshots WHERE league=? AND roster=?",
                    (league, roster))]
                self.assertEqual(len(remaining), 2)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions"
                               ).fetchone()[0], revisions_before)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_expirations"
                               ).fetchone()[0], 0)
                self.assertEqual(
                    db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()


# Input retention

T0 = "2026-12-01T00:00:00+00:00"
T1 = "2026-12-05T00:00:00+00:00"
T2 = "2026-12-07T00:00:00+00:00"
T3 = "2026-12-10T00:00:00+00:00"
T4 = "2026-12-15T00:00:00+00:00"
T5 = "2026-12-20T00:00:00+00:00"
STANDARD_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0}


def _insert_snapshot(db, league, roster, issued, *, forecasts=None,
                     scoring="s1", weights=None):
    snapshot = {
        "leagueId": str(league), "rosterId": str(roster),
        "issuedAt": issued, "modelVersion": "m1",
        "scoringVersion": scoring,
        "scoringWeights": weights if weights is not None else {"pts": 1.0},
        "roster": [{"playerId": "p1"}],
        "forecasts": forecasts or {},
    }
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (str(league), str(roster), issued, pack(snapshot)))


def _insert_scorecard_record(db, issued_at, *, result_known_from=None,
                             game="g1", player="p1"):
    db.execute(
        """INSERT OR REPLACE INTO scorecard_records
           (league,roster,player,game,date,week,scoring_version,model_version,
            forecast_id,issued_at,tipoff,lead_hours,actual_fpts,quantiles,
            probabilities,crps,median_abs_error,recorded_at,result_known_from,
            result_hash,resolved_timing,evidence_source)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("L", "7", player, game, "2026-12-01", 8, "s1", "m1", "f1",
         issued_at, "2026-12-02T00:00:00+00:00", 12.0, 25.0, "{}", "{}",
         0.1, 0.2, issued_at, result_known_from, "hash", "explicit", "test"))


def _insert_grade_audit(db, issued_at, *, result_known_from=None):
    db.execute(
        """INSERT INTO scorecard_grade_audit
           (league,roster,player,game,scoring_version,model_version,issued_at,
            grade_status,result_known_from,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        ("L", "7", "p1", "g1", "s1", "m1", issued_at, "graded",
         result_known_from, issued_at))


def _insert_distribution_evidence(db, issued_at):
    payload = {"formatVersion": 1, "scores": [20.0], "frequencies": [1],
               "sampleCount": 1, "precision": 1}
    db.execute(
        """INSERT OR REPLACE INTO scorecard_distribution_evidence
           (league,roster,player,game,scoring_version,model_version,issued_at,
            format_version,sample_count,precision,payload,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("L", "7", "p1", "g1", "s1", "m1", issued_at, 1, 1, 1,
         pack(payload), issued_at))


def _insert_lock_in_decision(db, decision_id, *, forecast_issued_at,
                             decision_at, odds="{}", game_inputs="{}"):
    db.execute(
        """INSERT OR REPLACE INTO lock_in_decisions
           (decision_id,league_id,roster_id,player_id,week,decision_at,deadline,
            score_to_beat,game_ids,action,score_source,eligibility_source,
            forecast_issued_at,schedule_version,model_version,scoring_version,
            scoring_weights,comparison_scope,odds,game_inputs,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (decision_id, "1", "7", "p1", 8, decision_at, decision_at, 25.0,
         json.dumps(["g1"]), "start", "test", "test", forecast_issued_at,
         None, "m1", "s1", "{}", "roster", odds, game_inputs, decision_at))


def _insert_advanced(db, available_from, usage, *, game="g1", player="p1",
                     version="v1", day="2026-12-01"):
    db.execute(
        """INSERT OR REPLACE INTO player_advanced_features
           (game,player,team,opponent,date,feature_version,available_from,
            source,computed_at,body) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (game, player, "DEN", "LAL", day, version, available_from, "test",
         available_from, pack({"usage": usage})))


def _insert_role_event(db, known_from, *, player="1001", event_type="trade",
                       effective_date="2026-12-01"):
    event = {"player": player, "type": event_type,
             "effectiveDate": effective_date, "knownFrom": known_from,
             "endDate": None, "team": "DEN", "source": "test"}
    db.execute(
        """INSERT OR REPLACE INTO role_events
           (player,effective_date,event_type,known_from,body)
           VALUES (?,?,?,?,?)""",
        (player, effective_date, event_type, known_from, pack(event)))


def _appearance_evidence(db, origin, target_date):
    index = replay_origin.EvidenceIndex(db)
    return index.evidence(
        origin, target_date=target_date, policy="strict",
        fallback_weights=STANDARD_WEIGHTS,
        fallback_scoring_provenance="predeclared_test_fallback",
        model_version=VERSION, calibration_mode="none",
        include_team=True, include_role_events=False, include_injuries=False,
        include_schedule=False)


def _baseline_db_path():
    explicit = os.environ.get("FANTASY_PROJECTIONS_BASELINE_DB")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    project = Path(__file__).resolve().parents[1]
    baseline = project / "data/backups/player-projections-main-backup-20261221-022627.sqlite3"
    if baseline.is_file():
        return baseline
    return None


class InputRetentionRegistryTest(unittest.TestCase):
    def test_migration_idempotent_and_registry_contract(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "migrate.db")
            try:
                status = input_retention.migration_status(db)
                self.assertEqual(status["currentVersion"], 1)
                self.assertEqual(len(status["applied"]), 1)
                again = input_retention.migrate(db)
                self.assertFalse(again["applied"])
                status2 = input_retention.migration_status(db)
                self.assertEqual(status2["currentVersion"], 1)
                self.assertEqual(len(status2["applied"]), 1)
                kinds = {desc["kind"]: desc for desc in input_retention.input_kinds(db)}
                self.assertTrue(kinds["appearance"]["expirable"])
                self.assertFalse(kinds["opportunity_features"]["expirable"])
                self.assertFalse(kinds["closing_evidence"]["dateAware"])
                self.assertTrue(kinds["role_events"]["expirable"])
                self.assertTrue(kinds["schedule_revisions"]["expirable"])
                self.assertFalse(kinds["inputs"]["expirable"])
                contract = input_retention.registry_contract()
                self.assertEqual(contract["discovery"]["tableSuffix"], "_revisions")
                self.assertIn("opportunity_features",
                              contract["revisionTableCandidates"])
                # Explicit registration API.
                descriptor = {
                    "kind": "legacy_signal", "table": "legacy_signal_table",
                    "entityColumns": ("signal_key",),
                    "versionColumn": "available_from",
                    "validUntilColumn": "known_until",
                    "bodyColumn": "body", "strategy": "revisions",
                    "expirable": True, "dateAware": False,
                }
                input_retention.register_input_kind(descriptor)
                try:
                    registered = {d["kind"]: d for d in input_retention.input_kinds(db)}
                    self.assertIn("legacy_signal", registered)
                    self.assertEqual(registered["legacy_signal"]["registrySource"],
                                     "registered")
                finally:
                    input_retention.unregister_input_kind("legacy_signal")
                self.assertNotIn("legacy_signal",
                                 {d["kind"] for d in input_retention.input_kinds(db)})
                # db=None introspection works for builtins without table access.
                self.assertTrue(any(d["kind"] == "appearance"
                                    for d in input_retention.input_kinds(None)))
                reopened = connect(Path(tmp) / "migrate.db")
                try:
                    self.assertEqual(
                        reopened.execute(
                            "SELECT COUNT(*) FROM input_retention_migrations"
                        ).fetchone()[0], 1)
                finally:
                    reopened.close()
            finally:
                db.close()

    def test_normal_refresh_retains_compact_inputs_across_snapshot_window(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "refresh.db")
            try:
                _save_appearances(db, [app_row(25, day="2026-12-10")], T0)
                _save_appearances(db, [app_row(30, day="2026-12-10")], T4)
                _save_team_games(db, [team_row(100.0, day="2026-12-10")], T0)
                _save_team_games(db, [team_row(102.0, day="2026-12-10")], T4)
                _insert_advanced(db, T0, 0.15)
                _insert_advanced(db, T4, 0.30)
                _insert_role_event(db, T0)
                _insert_role_event(db, T4)
                base = datetime(2026, 12, 1, tzinfo=timezone.utc)
                for offset in range(26):
                    stamp = (base + timedelta(hours=offset)).isoformat()
                    _insert_snapshot(db, "L", "7", stamp)
                db.commit()
                counts_before = {
                    table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("appearance_revisions", "team_game_revisions",
                                  "player_advanced_features", "role_events")}
                service._apply_refresh_retention(
                    db, "L", "7",
                    now=datetime(2026, 12, 5, tzinfo=timezone.utc),
                    retention_days=None)
                db.commit()
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0], 24)
                for table, count in counts_before.items():
                    self.assertEqual(
                        db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0],
                        count, table)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_expirations")
                    .fetchone()[0], 0)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM compact_input_expirations")
                    .fetchone()[0], 0)
                old_origin = "2026-12-12T12:00:00+00:00"
                resolved = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1", old_origin)
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["body"]["pts"], 25)
                team_resolved = revision_store.resolve_at(
                    db, revision_store.TEAM_GAME, "g1", "DEN", old_origin)
                self.assertEqual(team_resolved["body"]["pace"], 100.0)
                evidence = _appearance_evidence(db, old_origin, "2026-12-13")
                self.assertEqual(evidence["appearanceRows"][("g1", "p1")]["pts"], 25)
                self.assertEqual(evidence["teamRows"][0]["pace"], 100.0)
                self.assertNotIn("compactInputProvenance", evidence)
                self.assertNotIn("compactInputs", evidence["sources"])
                coverage = input_retention.compact_input_coverage(
                    db, as_of=old_origin)
                self.assertTrue(coverage["strictPointInTime"])
                self.assertEqual(coverage["expiredCount"], 0)
                self.assertGreater(
                    coverage["kinds"]["appearance"]["availableRows"], 0)
                self.assertGreater(
                    coverage["kinds"]["player_advanced_features"]["availableRows"], 0)
            finally:
                db.close()

    def test_protection_pins_and_selective_opt_in_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "pins.db")
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({
                "datasetVersion": "test",
                "origins": [{"origin": "2026-12-12T12:00:00+00:00"}],
            }), encoding="utf-8")
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            Path(str(manifest) + ".sha256").write_text(
                f"{digest}  {manifest.name}\n", encoding="utf-8")
            bad_manifest = Path(tmp) / "bad.json"
            bad_manifest.write_text("{}", encoding="utf-8")
            Path(str(bad_manifest) + ".sha256").write_text(
                "0" * 64 + "\n", encoding="utf-8")
            try:
                for index, stamp in enumerate((T0, T1, T2, T3, T4, T5)):
                    _save_appearances(
                        db, [app_row(20 + index, day="2026-12-01",
                                     game="g1", player="p1")], stamp)
                    _save_appearances(
                        db, [app_row(30 + index, day="2026-12-01",
                                     game="g2", player="p_keep")], stamp)
                    _save_team_games(
                        db, [team_row(100.0 + index, day="2026-12-01",
                                      game="g1", team="DEN")], stamp)
                    _insert_advanced(db, stamp, 0.1 + index * 0.05)
                    _insert_role_event(db, stamp)
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0},
                    fit_cutoff="2026-12-04",
                    available_at="2026-12-06T12:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1")
                db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                           (replay_origin.artifact_key(artifact), pack(artifact)))
                _insert_snapshot(db, "L", "7", "2026-12-02T12:00:00+00:00")
                _insert_lock_in_decision(
                    db, "dec-1",
                    forecast_issued_at="2026-12-16T00:00:00+00:00",
                    decision_at="2026-12-16T06:00:00+00:00",
                    odds=json.dumps({"decisionAt": "2026-12-16T06:00:00+00:00"}))
                _insert_scorecard_record(
                    db, "2026-12-18T00:00:00+00:00", result_known_from=T0)
                _insert_distribution_evidence(
                    db, "2026-12-18T01:00:00+00:00")
                _insert_grade_audit(
                    db, "2026-12-18T02:00:00+00:00", result_known_from=T0)
                pin = input_retention.add_protection_pin(
                    db, kind="team_game", entity_key=["g1", "DEN"],
                    version_key=T0, reason="explicit_test_pin")
                self.assertIn("pin-", pin["pinId"])
                self.assertEqual(len(input_retention.list_protection_pins(db)), 1)
                self.assertEqual(
                    input_retention.add_protection_pin(
                        db, kind="team_game", entity_key=["g1", "DEN"],
                        version_key=T0, reason="explicit_test_pin")["pinId"],
                    pin["pinId"])
                db.commit()
                with self.assertRaises(ValueError):
                    input_retention.collect_protection_pins(
                        db, extra_manifests=[bad_manifest])
                pins = input_retention.collect_protection_pins(
                    db, extra_manifests=[manifest])
                reasons = pins["summary"]["reasons"]
                self.assertEqual(reasons.get("retained_snapshot_origin"), 1)
                self.assertGreaterEqual(reasons.get("artifact_fit_cutoff", 0), 1)
                self.assertGreaterEqual(reasons.get("artifact_available_at", 0), 1)
                self.assertTrue(any(key.startswith("manifest:")
                                    for key in reasons))
                self.assertGreaterEqual(reasons.get("saved_decision_forecast_origin", 0), 1)
                self.assertGreaterEqual(reasons.get("saved_record_forecast_origin", 0), 1)
                self.assertGreaterEqual(reasons.get("saved_grade_result_revision", 0), 1)
                self.assertGreaterEqual(reasons.get("explicit_test_pin", 0), 1)
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest],
                    extra_pins=[{
                        "kind": "appearance", "entityKey": ["g2", "p_keep"],
                        "versionKey": T2, "reason": "extra_keep",
                        "source": "extraPin:test",
                    }], dry_run=True)
                self.assertTrue(dry["dryRun"])
                self.assertEqual(dry["expiredRows"], 0)
                self.assertEqual(dry["kinds"]["appearance"]["candidateRows"], 1)
                self.assertEqual(dry["kinds"]["team_game"]["candidateRows"], 1)
                self.assertEqual(
                    dry["kinds"]["player_advanced_features"]["candidateRows"], 1)
                self.assertEqual(dry["kinds"]["role_events"]["candidateRows"], 1)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest],
                    extra_pins=[{
                        "kind": "appearance", "entityKey": ["g2", "p_keep"],
                        "versionKey": T2, "reason": "extra_keep",
                        "source": "extraPin:test",
                    }])
                db.commit()
                self.assertEqual(applied["expiredRows"], 4)
                self.assertEqual(applied["auditRowsWritten"], 4)
                self.assertEqual(applied["sourceRevisionAuditRowsWritten"], 2)
                self.assertLess(applied["bodyBytesAfter"],
                                applied["bodyBytesBefore"])
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(applied["kinds"]["team_game"]["expiredRows"], 1)
                self.assertEqual(
                    applied["kinds"]["player_advanced_features"]["expiredRows"], 1)
                self.assertEqual(applied["kinds"]["role_events"]["expiredRows"], 1)
                self.assertTrue(input_retention.retention_runs(db))
                self.assertEqual(
                    input_retention.retention_runs(db)[0]["summary"]["totals"]
                    ["expiredRows"], 4)
                # Only the unprotected R3 interval was removed; protected and
                # current versions remain.
                appearance_versions = {
                    row[0] for row in db.execute(
                        """SELECT known_from FROM appearance_revisions
                           WHERE game='g1' AND player='p1'""")}
                self.assertEqual(appearance_versions, {T0, T1, T3, T4})
                keep_versions = {
                    row[0] for row in db.execute(
                        """SELECT known_from FROM appearance_revisions
                           WHERE game='g2' AND player='p_keep'""")}
                self.assertEqual(keep_versions, {T0, T1, T2, T3, T4})
                self.assertEqual(
                    unpack(db.execute(
                        "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
                    ).fetchone()[0])["pts"], 25)
                audit_rows = input_retention.expiry_audit_trail(db)
                self.assertEqual(len(audit_rows), 4)
                by_kind = {row["kind"]: row for row in audit_rows}
                appearance_audit = by_kind["appearance"]
                self.assertEqual(appearance_audit["entityKey"], ["g1", "p1"])
                self.assertEqual(appearance_audit["versionKey"], T2)
                self.assertEqual(appearance_audit["validUntil"], T3)
                self.assertEqual(appearance_audit["firstKnownFrom"], T0)
                self.assertEqual(
                    appearance_audit["bodySha256"],
                    revision_store.body_digest(
                        app_row(22, day="2026-12-01", game="g1", player="p1")))
                self.assertEqual(
                    input_retention.first_known_indicators(db, "appearance")
                    ["g1|p1"], T0)
                # Explicit coverage/expiry at the lost interval; surviving
                # intervals and first-known indicators remain reproducible.
                lost_at = "2026-12-07T12:00:00+00:00"
                coverage = input_retention.compact_input_coverage(
                    db, as_of=lost_at)
                self.assertFalse(coverage["strictPointInTime"])
                self.assertTrue(coverage["expired"])
                for kind in ("appearance", "team_game",
                             "player_advanced_features", "role_events"):
                    entry = coverage["kinds"][kind]
                    self.assertTrue(entry["expired"], kind)
                    self.assertEqual(entry["expiredCount"], 1, kind)
                    self.assertFalse(entry["strictPointInTime"], kind)
                    self.assertEqual(
                        entry["missingEvidence"][0]["firstKnownFrom"], T0, kind)
                self.assertIn("g1|p1", coverage["kinds"]["appearance"]
                              ["firstKnownIndicators"])
                evidence = input_retention.expired_evidence_at(
                    db, lost_at, bound_date="2026-12-08")
                self.assertEqual(evidence["expiredCount"], 4)
                self.assertEqual(evidence["strictPointInTime"], False)
                self.assertIn("APPEARANCE_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertIn("TEAM_GAME_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertIn(
                    "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED",
                    evidence["approximations"])
                self.assertIn("ROLE_EVENTS_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertTrue(evidence["firstKnownIndicators"])
                # Later surviving interval is strict again.
                later = input_retention.compact_input_coverage(
                    db, as_of="2026-12-10T12:00:00+00:00")
                self.assertTrue(later["strictPointInTime"])
                self.assertFalse(later["expired"])
                # Idempotent repeat expiry removes nothing further.
                again = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest],
                    extra_pins=[{
                        "kind": "appearance", "entityKey": ["g2", "p_keep"],
                        "versionKey": T2, "reason": "extra_keep",
                        "source": "extraPin:test",
                    }])
                self.assertEqual(again["expiredRows"], 0)
                self.assertEqual(again["auditRowsWritten"], 0)
                self.assertEqual(len(input_retention.retention_runs(db)), 2)
                self.assertTrue(input_retention.remove_protection_pin(
                    db, pin["pinId"]))
                self.assertEqual(input_retention.list_protection_pins(db), [])
            finally:
                db.close()

    def test_feature_revision_expiry_coverage_and_replay_labels(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "features.db")
            try:
                for stamp in (T0, T1, T2):
                    _insert_advanced(db, stamp, 0.1 if stamp == T0 else 0.3)
                    _insert_role_event(db, stamp)
                db.execute("""CREATE TABLE opportunity_feature_revisions (
                    game TEXT NOT NULL, team TEXT NOT NULL, feature_version TEXT NOT NULL,
                    date TEXT NOT NULL, known_from TEXT NOT NULL,
                    known_until TEXT, body BLOB NOT NULL,
                    PRIMARY KEY(game, team, feature_version, known_from)
                  ) WITHOUT ROWID""")
                for stamp, until, usage in ((T0, T1, 0.2), (T1, T2, 0.35),
                                           (T2, None, 0.5)):
                    db.execute(
                        """INSERT INTO opportunity_feature_revisions
                           VALUES (?,?,?,?,?,?,?)""",
                        ("g1", "DEN", "v1", "2026-12-01", stamp, until,
                         pack({"usage": usage})))
                for index, (stamp, payload) in enumerate((
                        (T0, {"games": [], "teams": {}}),
                        (T1, {"games": [], "teams": {}}),
                        (T2, {"games": [], "teams": {}}))):
                    db.execute(
                        """INSERT INTO schedule_revisions
                           (revision_id,kind,source,known_from,season,payload_hash,
                            payload,recorded_at)
                           VALUES (?,?,?,?,?,?,?,?)""",
                        (f"rev-{index}", "nba_schedule", "test", stamp,
                         "2026-27", "hash", pack(payload), stamp))
                db.commit()
                discovered = {
                    d["kind"]: d for d in input_retention.input_kinds(db)}
                self.assertIn("opportunity_feature_revision", discovered)
                self.assertEqual(
                    discovered["opportunity_feature_revision"]["baseKind"],
                    "opportunity_features")
                self.assertFalse(
                    discovered["opportunity_feature_revision"]["dateAware"])
                self.assertTrue(discovered["opportunity_feature_revision"]["expirable"])
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertEqual(
                    applied["kinds"]["player_advanced_features"]["expiredRows"], 2)
                self.assertEqual(applied["kinds"]["role_events"]["expiredRows"], 2)
                self.assertEqual(
                    applied["kinds"]["opportunity_feature_revision"]["expiredRows"], 2)
                self.assertEqual(
                    applied["kinds"]["schedule_revisions"]["expiredRows"], 2)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM opportunity_feature_revisions")
                    .fetchone()[0], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions").fetchone()[0], 1)
                mid = "2026-12-05T12:00:00+00:00"
                coverage = input_retention.compact_input_coverage(db, as_of=mid)
                self.assertFalse(coverage["strictPointInTime"])
                for kind in ("player_advanced_features", "role_events",
                             "opportunity_feature_revision", "schedule_revisions"):
                    entry = coverage["kinds"][kind]
                    self.assertTrue(entry["expired"], kind)
                    self.assertEqual(entry["expiredCount"], 1, kind)
                    self.assertFalse(entry["strictPointInTime"], kind)
                    self.assertTrue(entry["firstKnownIndicators"], kind)
                # Before first-known origin: future unknown, not expired.
                before = input_retention.compact_input_coverage(
                    db, as_of="2026-11-01T00:00:00+00:00")
                self.assertTrue(before["strictPointInTime"])
                self.assertGreaterEqual(
                    before["kinds"]["role_events"]["futureUnknown"], 1)
                evidence = input_retention.expired_evidence_at(db, mid)
                self.assertTrue(evidence["expired"])
                self.assertIn(
                    "OPPORTUNITY_FEATURES_HISTORICAL_REVISION_EXPIRED",
                    evidence["approximations"])
                self.assertIn("SCHEDULE_REVISIONS_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertEqual(
                    input_retention.first_known_indicators(db, "role_events"),
                    {"1001|2026-12-01|trade": T0})
                # Replay evidence reports the lost compact inputs explicitly.
                index = replay_origin.EvidenceIndex(db)
                replay = index.evidence(
                    mid, target_date="2026-12-06", policy="strict",
                    fallback_weights=STANDARD_WEIGHTS,
                    fallback_scoring_provenance="predeclared_test_fallback",
                    model_version=VERSION, calibration_mode="none",
                    include_team=False, include_role_events=True,
                    include_injuries=False, include_opportunity=True,
                    include_schedule=True)
                self.assertFalse(replay["strictProspective"])
                self.assertIn("compactInputProvenance", replay)
                self.assertEqual(replay["sources"]["compactInputs"]["status"],
                                 "expired_evidence")
                self.assertFalse(
                    replay["sources"]["roleEvents"]["strictPointInTime"])
                self.assertFalse(
                    replay["sources"]["opportunityFeatures"]["strictPointInTime"])
                self.assertEqual(
                    replay["sources"]["opportunityFeatures"]["approximation"],
                    "OPPORTUNITY_FEATURES_HISTORICAL_REVISION_EXPIRED")
                self.assertFalse(
                    replay["sources"]["schedule"]["strictPointInTime"])
                self.assertIn(
                    "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED",
                    replay["approximations"])
                self.assertIn(
                    "OPPORTUNITY_FEATURES_HISTORICAL_REVISION_EXPIRED",
                    replay["approximations"])
                self.assertIn(
                    "SCHEDULE_REVISIONS_HISTORICAL_REVISION_EXPIRED",
                    replay["approximations"])
                self.assertIn(
                    "ROLE_EVENTS_HISTORICAL_REVISION_EXPIRED",
                    replay["approximations"])
            finally:
                db.close()

    def test_dry_run_is_read_only_and_expiry_requires_explicit_opt_in(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "readonly.db"
            db = connect(path)
            try:
                _save_appearances(db, [app_row(20, day="2020-01-01")],
                                  "2020-01-01T00:00:00+00:00")
                _save_appearances(db, [app_row(25, day="2020-01-01")],
                                  "2020-01-02T00:00:00+00:00")
                db.commit()
            finally:
                db.close()
            before_bytes = path.read_bytes()
            with self.assertRaises(ValueError):
                with sqlite3.connect(
                        "file:" + str(path.resolve()) + "?mode=ro", uri=True) as ro:
                    input_retention.expire_compact_inputs(ro)
            uri = "file:" + str(path.resolve()) + "?mode=ro"
            ro = sqlite3.connect(uri, uri=True)
            try:
                dry = input_retention.expire_compact_inputs(
                    ro, retention_days=1, now="2026-12-20T00:00:00+00:00",
                    dry_run=True)
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(dry["expiredRows"], 0)
                self.assertEqual(dry["wouldExpireRows"], 1)
                self.assertEqual(dry["kinds"]["appearance"]["wouldExpireRows"], 1)
                coverage = input_retention.compact_input_coverage(
                    ro, include_pins=False)
                self.assertEqual(coverage["totals"]["expiredAuditRows"], 0)
            finally:
                ro.close()
            self.assertEqual(path.read_bytes(), before_bytes)
            self.assertIsNone(input_retention.resolve_retention_days(
                env={}))
            self.assertEqual(input_retention.resolve_retention_days(
                env={input_retention.ENV_COMPACT_RETENTION_DAYS: "3"}), 3.0)
            with self.assertRaises(ValueError):
                input_retention.resolve_retention_days(
                    env={input_retention.ENV_COMPACT_RETENTION_DAYS: "-1"})
            db = sqlite3.connect(path)
            try:
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-20T00:00:00+00:00")
                db.commit()
                self.assertEqual(applied["expiredRows"], 1)
                self.assertIsNotNone(applied["databaseBytesBefore"])
                self.assertEqual(applied["auditRowsWritten"], 1)
                self.assertEqual(applied["sourceRevisionAuditRowsWritten"], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    0)
                row = db.execute(
                    """SELECT kind,entity_key,entity_label,version_key,
                              valid_until,first_known_from,body_bytes,
                              body_sha256,reason,run_id
                       FROM compact_input_expirations""").fetchone()
                self.assertEqual(row[0], "appearance")
                self.assertEqual(json.loads(row[1]), ["g1", "p1"])
                self.assertEqual(row[2], "g1|p1")
                self.assertEqual(row[3], "2020-01-01T00:00:00+00:00")
                self.assertEqual(row[4], "2020-01-02T00:00:00+00:00")
                self.assertEqual(row[5], "2020-01-01T00:00:00+00:00")
                self.assertGreater(row[6], 0)
                self.assertEqual(len(row[7] or ""), 64)
                self.assertEqual(row[8], "opt_in_compact_input_retention")
                self.assertEqual(row[9], applied["runId"])
                source = db.execute(
                    """SELECT kind,game,subject,reason,body_sha256
                       FROM source_revision_expirations""").fetchone()
                self.assertEqual(source[0:2], ("appearance", "g1"))
                self.assertEqual(source[2:4],
                                 ("p1", "opt_in_compact_input_retention"))
                self.assertEqual(source[4], row[7])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM input_retention_runs")
                    .fetchone()[0], 1)
            finally:
                db.close()

    def test_grid_fallback_pin_and_manifest_sidecar(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "grid.db")
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({"fitCutoff": "2026-12-02"}),
                                encoding="utf-8")
            try:
                _save_appearances(db, [app_row(20, day="2026-12-01")], T0)
                _save_appearances(db, [app_row(25, day="2026-12-01")], T1)
                issued = "2026-12-02T12:00:00+00:00"
                _insert_snapshot(
                    db, "L", "7", issued,
                    forecasts={"p1": [{
                        "gameId": "g1", "date": "2026-12-01",
                        "tipoff": "2026-12-03T00:00:00+00:00",
                        "issuedAt": issued,
                        "forecastBasis": "assumes_playing",
                    }]})
                db.commit()
                pins = input_retention.collect_protection_pins(
                    db, extra_manifests=[manifest])
                self.assertGreaterEqual(
                    pins["summary"]["reasons"].get("missing_unfrozen_grid_evidence", 0),
                    1)
                self.assertGreaterEqual(
                    pins["summary"]["reasons"].get("manifest:fitCutoff", 0), 1)
                scorecard._store_grid_evidence(
                    db, "L", "s1", issued,
                    {"formatVersion": 1, "scores": []})
                db.commit()
                pins2 = input_retention.collect_protection_pins(db)
                self.assertNotIn("missing_unfrozen_grid_evidence",
                                 pins2["summary"]["reasons"])
            finally:
                db.close()

    def test_cli_maintenance_compact_flags_dry_run_apply_and_coverage(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cli-inputs.db"
            db = connect(path)
            try:
                _save_appearances(db, [app_row(20, day="2020-01-01")],
                                  "2020-01-01T00:00:00+00:00")
                _save_appearances(db, [app_row(25, day="2020-01-01")],
                                  "2020-01-02T00:00:00+00:00")
                db.commit()
            finally:
                db.close()
            before_bytes = path.read_bytes()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            with mock.patch.dict(os.environ, {}, clear=True):
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1"]):
                    with self.assertRaises(ValueError):
                        cli_main.cli()
                self.assertEqual(path.read_bytes(), before_bytes)
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1",
                        "--input-retention-days", "1", "--dry-run"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    dry = json.loads(buffer.getvalue())
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(dry["inputRetentionDays"], 1.0)
                self.assertEqual(dry["inputRetention"]["wouldExpireRows"], 1)
                self.assertEqual(dry["inputRetention"]["expiredRows"], 0)
                self.assertEqual(path.read_bytes(), before_bytes)
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1",
                        "--input-retention-days", "1"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    applied = json.loads(buffer.getvalue())
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["inputRetention"]["expiredRows"], 1)
                check = sqlite3.connect(path)
                try:
                    self.assertEqual(
                        check.execute(
                            "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                        0)
                    self.assertEqual(
                        check.execute(
                            "SELECT COUNT(*) FROM compact_input_expirations").fetchone()[0],
                        1)
                finally:
                    check.close()
                after_apply_bytes = path.read_bytes()
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1",
                        "--input-retention-coverage",
                        "--input-retention-kind", "appearance",
                        "--input-retention-as-of", "2020-01-01T12:00:00+00:00"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    covered = json.loads(buffer.getvalue())
                self.assertIn("compactInputCoverage", covered)
                entry = covered["compactInputCoverage"]["kinds"]["appearance"]
                self.assertTrue(entry["expired"])
                self.assertFalse(entry["strictPointInTime"])
                self.assertEqual(path.read_bytes(), after_apply_bytes)
                # Environment variable opts in without the flag.
                with mock.patch.dict(os.environ, {
                        input_retention.ENV_COMPACT_RETENTION_DAYS: "1"}, clear=True):
                    with mock.patch.object(sys, "argv", [
                            "fantasy_projections", "--db", str(path),
                            "maintenance", "--league", "1", "--dry-run"]):
                        buffer = io.StringIO()
                        with redirect_stdout(buffer):
                            cli_main.cli()
                        env_dry = json.loads(buffer.getvalue())
                self.assertEqual(env_dry["inputRetentionDays"], 1.0)
                self.assertEqual(env_dry["inputRetention"]["wouldExpireRows"], 0)

    @unittest.skipUnless(_baseline_db_path() is not None,
                         "frozen baseline DB not available")
    def test_restored_baseline_db_exceeding_snapshot_window(self):
        source = _baseline_db_path()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "restored.sqlite3"
            shutil.copyfile(source, path)
            db = connect(path)
            try:
                league, roster = db.execute(
                    "SELECT league,roster FROM snapshots ORDER BY issued LIMIT 1"
                ).fetchone()
                total_revisions = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                self.assertGreater(total_revisions, 0)
                # Locate one pre-migration revision that was valid before the
                # baseline correction windows and is visible at a strict origin.
                chosen = None
                rows = db.execute(
                    """SELECT game,player,date,known_from,known_until,body
                       FROM appearance_revisions
                       WHERE known_from != '' AND known_until > known_from
                       ORDER BY known_from, game, player""").fetchall()
                for game, player, day, known_from, known_until, body in rows:
                    start = datetime.fromisoformat(known_from)
                    end = datetime.fromisoformat(known_until)
                    origin = start + (end - start) / 2
                    bound = (origin.date() if origin.hour >= 12
                             else origin.date() - timedelta(days=1))
                    if str(day)[:10] < bound.isoformat():
                        chosen = (game, player, day, known_from, known_until,
                                  origin.isoformat(), body)
                        break
                self.assertIsNotNone(chosen)
                game, player, day, known_from, known_until, old_origin, body = chosen
                expected_digest = revision_store.body_digest(body)
                expected_pts = unpack(body).get("pts")
                # Exceed the 24-snapshot window with newer refreshes.
                latest_issued = None
                for offset in range(15):
                    stamp = (datetime(2026, 12, 18, tzinfo=timezone.utc)
                             + timedelta(hours=offset)).isoformat()
                    _insert_snapshot(db, league, roster, stamp)
                    latest_issued = stamp
                db.commit()
                service._apply_refresh_retention(
                    db, league, roster,
                    now=datetime(2026, 12, 19, tzinfo=timezone.utc),
                    retention_days=None)
                db.commit()
                retained = db.execute(
                    "SELECT COUNT(*) FROM snapshots WHERE league=? AND roster=?",
                    (league, roster)).fetchone()[0]
                self.assertEqual(retained, 24)
                self.assertEqual(
                    db.execute("SELECT MAX(issued) FROM snapshots WHERE league=? AND roster=?",
                               (league, roster)).fetchone()[0], latest_issued)
                self.assertEqual(
                    unpack(db.execute(
                        "SELECT body FROM snapshots WHERE league=? AND roster=? AND issued=?",
                        (league, roster, latest_issued)).fetchone()[0])["issuedAt"],
                    latest_issued)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions")
                    .fetchone()[0], total_revisions)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_expirations")
                    .fetchone()[0], 0)
                resolver = revision_store.RevisionResolver(db)
                resolved_after = resolver.resolve(
                    revision_store.APPEARANCE, game, player, old_origin)
                self.assertEqual(resolved_after["status"], "available")
                self.assertEqual(resolved_after["bodySha256"], expected_digest)
                self.assertEqual(resolved_after["body"]["pts"], expected_pts)
                coverage = input_retention.compact_input_coverage(
                    db, as_of=old_origin, kind="appearance")
                self.assertTrue(coverage["strictPointInTime"])
                self.assertEqual(coverage["kinds"]["appearance"]["expiredCount"], 0)
                # Insert one synthetic old unprotected revision, then prove
                # opt-in expiry removes only that item after audit.
                synthetic_body = pack(app_row(
                    11, day="2020-01-01", game="__a13c_g__",
                    player="__a13c_p__"))
                db.execute(
                    """INSERT INTO appearance_revisions
                       (game,player,date,known_from,known_until,body)
                       VALUES (?,?,?,?,?,?)""",
                    ("__a13c_g__", "__a13c_p__", "2020-01-01",
                     "2020-01-01T00:00:00+00:00",
                     "2020-01-02T00:00:00+00:00", synthetic_body))
                db.commit()
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=0,
                    now="2026-12-19T00:00:00+00:00", dry_run=True)
                self.assertEqual(dry["wouldExpireRows"], 1)
                self.assertEqual(dry["kinds"]["appearance"]["wouldExpireRows"], 1)
                self.assertGreaterEqual(
                    dry["kinds"]["appearance"]["protectedRows"], total_revisions)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=0,
                    now="2026-12-19T00:00:00+00:00")
                db.commit()
                self.assertEqual(applied["expiredRows"], 1)
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions")
                    .fetchone()[0], total_revisions)
                audit = input_retention.expiry_audit_trail(db)
                self.assertEqual(len(audit), 1)
                self.assertEqual(audit[0]["entityKey"], ["__a13c_g__", "__a13c_p__"])
                self.assertEqual(audit[0]["firstKnownFrom"],
                                 "2020-01-01T00:00:00+00:00")
                self.assertEqual(
                    audit[0]["bodySha256"],
                    revision_store.body_digest(
                        app_row(11, day="2020-01-01", game="__a13c_g__",
                                player="__a13c_p__")))
                still_row = db.execute(
                    """SELECT body FROM appearance_revisions
                       WHERE game=? AND player=? AND known_from=?""",
                    (game, player, known_from)).fetchone()
                self.assertIsNotNone(still_row)
                self.assertEqual(revision_store.body_digest(still_row[0]),
                                 expected_digest)
                self.assertEqual(unpack(still_row[0]).get("pts"), expected_pts)
                self.assertIsNone(db.execute(
                    """SELECT 1 FROM appearance_revisions
                       WHERE game='__a13c_g__' AND player='__a13c_p__'""").fetchone())
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots WHERE league=? AND roster=?",
                               (league, roster)).fetchone()[0], 24)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
