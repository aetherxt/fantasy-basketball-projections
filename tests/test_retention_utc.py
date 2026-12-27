"""C22 regressions: canonical UTC ordering for retention and expiry."""
import gzip
import io
import json
import os
import shutil
import sqlite3
import sys
import unittest
import warnings
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import input_retention, retention, revision_store, scorecard, service
from .scorecard import (
    _grid_evidence, _grid_for, _input_revisions, _known_by_cutoff,
    _origin_iso, _revision_identity, _snapshot_revisions,
    prune_appearance_revisions, prune_appearance_revisions_with_report,
    update_scorecard,
)
from .service import _save_appearances, connect, pack, unpack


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


if __name__ == "__main__":
    unittest.main()
