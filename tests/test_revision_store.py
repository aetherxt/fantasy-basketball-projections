"""Durable appearance/team source revisions and immutable publication tests.

These regression tests cover the A13a acceptance cases: out-of-order writes,
verified backdated vintages, duplicate batch items, same-timestamp conflicts,
UTC-equivalent keys, late corrections and DNP-to-played changes, as-of
resolution, expiry reporting, normal-refresh retention, idempotent migration
and same-second immutable publication/decision identity.
"""
from __future__ import annotations

import hashlib
import sqlite3
import unittest
from datetime import date, datetime, timedelta, timezone
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import closing as closing_model
from . import final_coverage, lock_in, periods, replay_origin, revision_store, scorecard, service, sources
from .model import VERSION, scoring_version
from .service import _save_appearances, _save_team_games, connect, pack, unpack
from .test_replay_origin import (
    _refresh_scope, build_refresh_fixture, deployable_calibration_payload,
    run_refresh)

STANDARD_WEIGHTS = {
    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
    "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8,
}

T1 = "2026-12-11T00:00:00+00:00"
T2 = "2026-12-12T00:00:00+00:00"
T3 = "2026-12-13T00:00:00+00:00"
T4 = "2026-12-14T00:00:00+00:00"


def app_row(pts=25, *, day="2026-12-11", game="g1", player="p1",
            status="played", minutes=30.0):
    row = {
        "game": game, "player": player, "date": day, "team": "DEN",
        "opponent": "LAL", "min": minutes, "starter": True, "status": status,
    }
    if status == "played":
        from .test_projections import consistent_shooting_counts
        fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
            pts, fgm=7, fg3m=2, ftm=3, fga=16, fg3a=5, fta=4)
        row.update({"pts": pts, "fga": fga, "fgm": fgm, "fg3a": fg3a,
                    "fg3m": fg3m, "fta": fta, "ftm": ftm, "oreb": 1,
                    "dreb": 5, "ast": 4, "stl": 1, "blk": 0, "tov": 2,
                    "pf": 2})
    return row


def team_row(pace=100.0, *, day="2026-12-11", game="g1", team="DEN"):
    return {
        "game": game, "date": day, "team": team, "opponent": "LAL",
        "pace": pace, "off_rating": 114.0, "def_rating": 108.0,
        "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
        "opp_fta_per100": 20.0,
    }


def period_fields(row, *, include_closing=False):
    """Attach structurally verified quarter/period (and usable closing) data."""
    row = dict(row)
    fgm, fga = int(row.get("fgm", 0)), int(row.get("fga", 0))
    fg3m, fg3a = int(row.get("fg3m", 0)), int(row.get("fg3a", 0))
    ftm, fta = int(row.get("ftm", 0)), int(row.get("fta", 0))
    seconds = float(row.get("min") or 0.0) * 60.0 / 4.0
    cells = [{"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
             for _ in range(5)]
    for index in range(4):
        cells[index]["seconds"] = seconds
    # Put all shooting in the fourth-quarter cell so a closing window is
    # structurally compatible with the row.
    cells[3]["attempts"] = [fga - fg3a, fg3a, fta]
    cells[3]["makes"] = [fgm - fg3m, fg3m, ftm]
    row["quarter"] = cells
    values = {stat: [0, 0, 0, 0, 0] for stat in periods.PERIOD_COUNTS}
    if int(row.get("min") or 0) > 0:
        for stat in periods.PERIOD_COUNTS:
            values[stat][3] = int(row.get(stat, 0) or 0)
    row["periodCounts"] = values
    row["periodEvidence"] = {
        "featureVersion": periods.PERIOD_FEATURE_VERSION,
        "source": periods.PERIOD_SOURCE,
        "quarter": {"status": "verified"},
        "periodCounts": {"status": "verified",
                         "stats": list(periods.PERIOD_COUNTS)},
    }
    if include_closing:
        row["closing"] = {
            "featureVersion": closing_model.CLOSING_FEATURE_VERSION,
            "reconciled": True,
            "minutes": 5.0,
            "fg2m": 1, "fg2a": 2, "fg3m": 1, "fg3a": 1,
            "ftm": 0, "fta": 0, "fga": 3, "pts": 5,
        }
    return row


def table_hash(db, table, columns):
    digest = hashlib.sha256()
    for row in db.execute(
            f"SELECT * FROM {table} ORDER BY {', '.join(columns)}"):
        digest.update(repr(tuple(row)).encode())
    return digest.hexdigest()


def evidence_at(db, origin, target_date):
    index = replay_origin.EvidenceIndex(db)
    return index.evidence(
        origin, target_date=target_date, policy="strict",
        fallback_weights=STANDARD_WEIGHTS,
        fallback_scoring_provenance="predeclared_test_fallback",
        model_version=VERSION, calibration_mode="none",
        include_team=False, include_role_events=False,
        include_injuries=False, include_schedule=False)


class SourceRevisionTest(unittest.TestCase):
    def test_forward_correction_intervals_idempotency_and_conflicts(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "revisions.db")
            try:
                _save_appearances(db, [app_row(25)], T1)
                _save_appearances(db, [app_row(30)], T2)
                self.assertEqual(
                    unpack(db.execute("SELECT body FROM appearances").fetchone()[0])["pts"],
                    30)
                revisions = db.execute(
                    """SELECT known_from,known_until,body FROM appearance_revisions
                       ORDER BY known_from""").fetchall()
                self.assertEqual(len(revisions), 1)
                self.assertEqual(revisions[0][0], T1)
                self.assertEqual(revisions[0][1], T2)
                self.assertEqual(unpack(revisions[0][2])["pts"], 25)
                coverage = db.execute(
                    "SELECT first_known_from FROM appearance_coverage").fetchone()
                self.assertEqual(coverage[0], T1)

                before = resolve_at_before = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-11T12:00:00+00:00")
                self.assertEqual(before["status"], revision_store.STATUS_AVAILABLE)
                self.assertEqual(before["body"]["pts"], 25)
                self.assertEqual(before["knownFrom"], T1)
                self.assertEqual(before["knownUntil"], T2)
                self.assertEqual(before["interval"],
                                 {"from": T1, "until": T2,
                                  "fromInclusive": True, "untilExclusive": True})
                self.assertEqual(before["firstKnownFrom"], T1)
                self.assertTrue(before["verified"])
                self.assertFalse(before["backdated"])
                self.assertFalse(before["legacyBlank"])
                self.assertIsNotNone(before["revisionId"])
                self.assertIsNotNone(before["bodySha256"])
                later = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-12T00:00:00+00:00")
                self.assertEqual(later["body"]["pts"], 30)
                self.assertIsNone(later["knownUntil"])
                self.assertTrue(later["current"])
                future = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1", T1)
                self.assertEqual(future["status"], revision_store.STATUS_AVAILABLE)
                before_known = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-10T23:59:59+00:00")
                self.assertEqual(before_known["status"],
                                 revision_store.STATUS_FUTURE_UNKNOWN)
                self.assertFalse(before_known["available"])
                self.assertTrue(before_known["futureUnknown"])

                history = revision_store.revision_history(
                    db, revision_store.APPEARANCE, "g1", "p1")
                self.assertEqual(len(history), 2)
                self.assertEqual([(item["knownFrom"], item["knownUntil"])
                                  for item in history],
                                 [(T1, T2), (T2, None)])
                self.assertEqual([item["body"]["pts"] for item in history],
                                 [25, 30])
                self.assertTrue(history[1]["current"])
                self.assertFalse(history[0]["current"])

                # UTC-equivalent exact retry is idempotent and creates no row.
                summary = _save_appearances(
                    db, [app_row(30)], "2026-12-12T00:00:00Z")
                self.assertEqual(summary["unchanged"], 1)
                self.assertEqual(summary["duplicates"], 1)
                self.assertEqual(summary["corrected"], 0)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    1)

                # Same canonical timestamp with a differing body is rejected and
                # the prior evidence is untouched.
                with self.assertRaises(revision_store.RevisionConflictError):
                    _save_appearances(
                        db, [app_row(99)],
                        "2026-12-11T19:00:00-05:00")
                self.assertEqual(
                    unpack(db.execute("SELECT body FROM appearances").fetchone()[0])["pts"],
                    30)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    1)
                db.commit()
                conflict = db.execute(
                    """SELECT kind,game,subject,known_from,existing_sha256,
                              incoming_sha256,existing_body,incoming_body,
                              existing_source,incoming_source,resolution
                       FROM source_revision_conflicts""").fetchone()
                self.assertIsNotNone(conflict)
                self.assertEqual(conflict[0], revision_store.APPEARANCE)
                self.assertEqual(conflict[1:4], ("g1", "p1", T2))
                self.assertEqual(unpack(conflict[6])["pts"], 30)
                self.assertEqual(unpack(conflict[7])["pts"], 99)
                self.assertEqual(conflict[4], revision_store.body_digest(app_row(30)))
                self.assertEqual(conflict[5], revision_store.body_digest(app_row(99)))
                self.assertEqual(conflict[10], "rejected_same_timestamp_conflict")
                # Reopen to confirm the audit row was persisted, not just
                # visible in the writer's open transaction.
                db.close()
                db = connect(Path(tmp) / "revisions.db")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_conflicts").fetchone()[0],
                    1)
            finally:
                db.close()

    def test_backdated_rejection_verified_vintages_and_later_versions_survive(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "backdated.db")
            try:
                _save_appearances(db, [app_row(25)], T2)
                with self.assertRaises(revision_store.BackdatedRevisionError) as raised:
                    _save_appearances(db, [app_row(15)], T1)
                self.assertEqual(raised.exception.kind, revision_store.APPEARANCE)
                self.assertEqual(raised.exception.known_from, T1)
                self.assertEqual(unpack(
                    db.execute("SELECT body FROM appearances").fetchone()[0])["pts"], 25)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    0)
                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM appearance_coverage").fetchone()[0],
                    T2)
                rejection = db.execute(
                    """SELECT kind,game,subject,known_from,current_known_from,
                              incoming_sha256,incoming_body,source,reason
                       FROM source_revision_rejections""").fetchone()
                self.assertEqual(rejection[0], revision_store.APPEARANCE)
                self.assertEqual(rejection[1:5], ("g1", "p1", T1, T2))
                self.assertEqual(rejection[5], revision_store.body_digest(app_row(15)))
                self.assertEqual(unpack(rejection[6])["pts"], 15)
                self.assertEqual(rejection[8], "unverified_backdated_import")

                # Verified backdated vintage fills its interval without
                # replacing the newer current version.
                summary = _save_appearances(
                    db, [app_row(15)], T1, verified_backdated=True)
                self.assertEqual(summary["backdated"], 1)
                self.assertEqual(unpack(
                    db.execute("SELECT body FROM appearances").fetchone()[0])["pts"], 25)
                revisions = db.execute(
                    """SELECT known_from,known_until,body FROM appearance_revisions
                       ORDER BY known_from""").fetchall()
                self.assertEqual(len(revisions), 1)
                self.assertEqual(revisions[0][:2], (T1, T2))
                self.assertEqual(unpack(revisions[0][2])["pts"], 15)
                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM appearance_coverage").fetchone()[0],
                    T1)
                at_t1 = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-11T12:00:00+00:00")
                self.assertEqual(at_t1["body"]["pts"], 15)
                self.assertTrue(at_t1["backdated"])
                self.assertEqual(at_t1["knownFrom"], T1)
                self.assertEqual(at_t1["knownUntil"], T2)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1", T2)["body"]["pts"],
                    25)

                # A verified source name is also accepted for a backdated import
                # with no predecessor, while an earlier unverified import stays
                # rejected.
                with self.assertRaises(revision_store.BackdatedRevisionError):
                    _save_appearances(
                        db, [app_row(12)], "2026-12-10T00:00:00+00:00",
                        source="unverified_archive")
                _save_appearances(
                    db, [app_row(12)], "2026-12-10T00:00:00+00:00",
                    source="verified_source_vintage")
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1",
                        "2026-12-10T12:00:00+00:00")["body"]["pts"],
                    12)

                # A later forward correction closes the prior current version
                # but preserves every earlier version.
                _save_appearances(db, [app_row(28)], T3)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1", T3)["body"]["pts"],
                    28)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1",
                        "2026-12-12T12:00:00+00:00")["body"]["pts"],
                    25)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1",
                        "2026-12-11T12:00:00+00:00")["body"]["pts"],
                    15)

                # A verified backdated correction after the current version was
                # observed splits the predecessor interval; it never replaces
                # the newer current row.
                _save_appearances(
                    db, [app_row(27)], "2026-12-12T12:00:00+00:00",
                    verified_backdated=True)
                self.assertEqual(unpack(
                    db.execute("SELECT body FROM appearances").fetchone()[0])["pts"], 28)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1",
                        "2026-12-12T06:00:00+00:00")["body"]["pts"],
                    25)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1",
                        "2026-12-12T18:00:00+00:00")["body"]["pts"],
                    27)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1", T3)["body"]["pts"],
                    28)
                versions = revision_store.revision_history(
                    db, revision_store.APPEARANCE, "g1", "p1")
                self.assertEqual(len(versions), 5)
                for earlier, later in zip(versions, versions[1:]):
                    self.assertEqual(earlier["knownUntil"], later["knownFrom"])
                self.assertTrue(versions[-1]["current"])
            finally:
                db.close()

    def test_observation_time_reconciliation_uses_predecessor_provenance(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "b01-repro.db")
            try:
                later = period_fields(dict(
                    app_row(19), disciplineVerified=True, tf=0, ff=0),
                    include_closing=True)
                _save_appearances(db, [later], T3)
                earlier = dict(app_row(17), fgm=6, disciplineVerified=False,
                               tf=0, ff=0)
                earlier.pop("starter", None)
                summary = _save_appearances(
                    db, [earlier], T2, verified_backdated=True)
                self.assertEqual(summary["backdated"], 1)
                self.assertEqual(summary["corrected"], 0)

                at_t2 = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-12T12:00:00+00:00")
                self.assertEqual(at_t2["status"], revision_store.STATUS_AVAILABLE)
                self.assertEqual(at_t2["knownFrom"], T2)
                self.assertEqual(at_t2["knownUntil"], T3)
                self.assertEqual(at_t2["provenanceStatus"],
                                 revision_store.PROVENANCE_VERIFIED)
                self.assertTrue(at_t2["verified"])
                self.assertTrue(at_t2["backdated"])
                self.assertFalse(at_t2["current"])
                self.assertEqual(at_t2["interval"],
                                 {"from": T2, "until": T3,
                                  "fromInclusive": True, "untilExclusive": True})
                t2_body = at_t2["body"]
                self.assertEqual(t2_body["pts"], 17)
                self.assertEqual(t2_body["fgm"], 6)
                self.assertIs(t2_body.get("disciplineVerified"), False)
                self.assertNotIn("starter", t2_body)
                for absent in ("quarter", "periodCounts", "periodEvidence",
                               "closing"):
                    self.assertNotIn(absent, t2_body)

                at_t3 = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-13T12:00:00+00:00")
                self.assertEqual(at_t3["status"], revision_store.STATUS_AVAILABLE)
                self.assertEqual(at_t3["knownFrom"], T3)
                self.assertIsNone(at_t3["knownUntil"])
                self.assertTrue(at_t3["current"])
                self.assertFalse(at_t3["backdated"])
                self.assertEqual(at_t3["provenanceStatus"],
                                 revision_store.PROVENANCE_VERIFIED)
                t3_body = at_t3["body"]
                self.assertEqual(t3_body["pts"], 19)
                self.assertIs(t3_body.get("disciplineVerified"), True)
                self.assertIs(t3_body.get("starter"), True)
                self.assertIn("quarter", t3_body)
                self.assertIn("closing", t3_body)

                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM appearance_coverage "
                    "WHERE game='g1' AND player='p1'").fetchone()[0], T2)
                meta_rows = db.execute(
                    """SELECT known_from,known_until,source,verified,backdated
                       FROM source_revision_meta
                       WHERE kind='appearance' AND game='g1' AND subject='p1'
                       ORDER BY known_from""").fetchall()
                self.assertEqual(meta_rows, [
                    (T2, T3, "verified_backdated_import", 1, 1),
                    (T3, None, "import", 1, 0),
                ])
                history = revision_store.revision_history(
                    db, revision_store.APPEARANCE, "g1", "p1")
                self.assertEqual([(item["knownFrom"], item["knownUntil"])
                                  for item in history],
                                 [(T2, T3), (T3, None)])
                self.assertEqual([item["body"]["pts"] for item in history],
                                 [17, 19])
                self.assertFalse(history[0]["current"])
                self.assertTrue(history[0]["backdated"])
                self.assertTrue(history[1]["current"])
                for earlier_version, later_version in zip(history, history[1:]):
                    self.assertEqual(earlier_version["knownUntil"],
                                     later_version["knownFrom"])

                # Strict replay never exposes the later body or features at an
                # earlier cutoff and sees the backdated revision interval.
                index = replay_origin.EvidenceIndex(db)
                before = index.evidence(
                    "2026-12-11T12:00:00+00:00", target_date="2026-12-15",
                    policy="strict", scoring_weights=STANDARD_WEIGHTS,
                    scoring_provenance="predeclared_test_fallback",
                    calibration_mode="none", include_team=False,
                    include_role_events=False, include_injuries=False,
                    include_schedule=False,
                    date_bound_inclusive="2026-12-11")
                self.assertNotIn(("g1", "p1"), before["appearanceRows"])
                self.assertGreaterEqual(
                    before["appearanceProvenance"]["futureKnownRowsExcluded"], 1)
                at_t2_evidence = evidence_at(
                    db, "2026-12-12T12:00:00+00:00", "2026-12-15")
                t2_selected = at_t2_evidence["appearanceRows"][("g1", "p1")]
                self.assertEqual(t2_selected["pts"], 17)
                self.assertIs(t2_selected.get("disciplineVerified"), False)
                self.assertNotIn("starter", t2_selected)
                self.assertNotIn("quarter", t2_selected)
                self.assertNotIn("closing", t2_selected)
                self.assertEqual(
                    at_t2_evidence["appearanceProvenance"]["revisionRowsSelected"], 1)
                self.assertEqual(
                    at_t2_evidence["appearanceProvenance"]["currentRowsSelected"], 0)
                at_t3_evidence = evidence_at(
                    db, "2026-12-13T12:00:00+00:00", "2026-12-15")
                t3_selected = at_t3_evidence["appearanceRows"][("g1", "p1")]
                self.assertEqual(t3_selected["pts"], 19)
                self.assertIs(t3_selected.get("starter"), True)
                self.assertIs(t3_selected.get("disciplineVerified"), True)
                self.assertIn("quarter", t3_selected)
                self.assertEqual(
                    at_t3_evidence["appearanceProvenance"]["currentRowsSelected"], 1)

                # History readers use the same interval selection.
                self.assertEqual(service._known_player_rows(
                    db, "p1", date(2026, 12, 15),
                    "2026-12-11T12:00:00+00:00"), [])
                t2_rows = service._known_player_rows(
                    db, "p1", date(2026, 12, 15),
                    "2026-12-12T12:00:00+00:00")
                self.assertEqual([row["pts"] for row in t2_rows], [17])
                self.assertNotIn("quarter", t2_rows[0])
                t3_rows = service._known_player_rows(
                    db, "p1", date(2026, 12, 15),
                    "2026-12-13T12:00:00+00:00")
                self.assertEqual([row["pts"] for row in t3_rows], [19])
                self.assertIn("quarter", t3_rows[0])
                coverage_before = revision_store.appearance_coverage_at(
                    db, "2026-12-11T12:00:00+00:00", player="p1",
                    cutoff_date="2026-12-15")
                self.assertEqual(coverage_before["available"], 0)
                self.assertEqual(coverage_before["futureUnknown"], 1)
                coverage_t2 = revision_store.appearance_coverage_at(
                    db, "2026-12-12T12:00:00+00:00", player="p1",
                    cutoff_date="2026-12-15")
                self.assertEqual(coverage_t2["available"], 1)
                self.assertFalse(coverage_t2["expired"])

                # The public history response uses the same interval selection.
                def history_snapshot(issued):
                    return {
                        "schemaVersion": 1,
                        "modelVersion": "quarter-role-closing-6",
                        "scoringVersion": "s1", "leagueId": "L",
                        "rosterId": "7", "issuedAt": issued,
                        "currentWeek": 10,
                        "scoringWeights": STANDARD_WEIGHTS,
                        "scheduleWeeksByDate": {"2026-12-11": 10},
                        "people": {"p1": {"id": "p1", "name": "P One",
                                          "nbaTeamId": "DEN"}},
                        "forecasts": {}, "results": {},
                        "roster": [{"playerId": "p1"}],
                    }
                history_before = service.player_history(
                    db, history_snapshot("2026-12-11T12:00:00+00:00"),
                    "p1", 10, "appearances")
                self.assertEqual(history_before["summary"]["appearances"], 0)
                history_t2 = service.player_history(
                    db, history_snapshot("2026-12-12T12:00:00+00:00"),
                    "p1", 10, "appearances")
                self.assertEqual(history_t2["summary"]["appearances"], 1)
                self.assertEqual(history_t2["summary"]["boxScore"]["pts"]["p50"],
                                 17.0)
                self.assertEqual(history_t2["summary"]["missingStarterLabels"], 1)
                history_t3 = service.player_history(
                    db, history_snapshot("2026-12-13T12:00:00+00:00"),
                    "p1", 10, "appearances")
                self.assertEqual(history_t3["summary"]["boxScore"]["pts"]["p50"],
                                 19.0)
                self.assertEqual(history_t3["summary"]["starts"], 1)

                # Compatible later quarter/closing evidence still never
                # enriches a first backdated observation (same box line).
                compatible_later = period_fields(dict(
                    app_row(19, game="g2", player="p2"),
                    disciplineVerified=True, tf=0, ff=0),
                    include_closing=True)
                _save_appearances(db, [compatible_later], T3)
                compatible_earlier = dict(
                    app_row(19, game="g2", player="p2"),
                    disciplineVerified=False, tf=0, ff=0)
                compatible_earlier.pop("starter", None)
                for key in ("quarter", "periodCounts", "periodEvidence",
                            "closing"):
                    compatible_earlier.pop(key, None)
                _save_appearances(
                    db, [compatible_earlier], T2, verified_backdated=True)
                g2_t2 = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g2", "p2",
                    "2026-12-12T12:00:00+00:00")["body"]
                for absent in ("quarter", "periodCounts", "periodEvidence",
                               "closing", "starter"):
                    self.assertNotIn(absent, g2_t2)
                self.assertIs(g2_t2.get("disciplineVerified"), False)
                g2_t3 = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g2", "p2",
                    "2026-12-13T12:00:00+00:00")["body"]
                self.assertIn("quarter", g2_t3)
                self.assertIn("closing", g2_t3)
                self.assertIs(g2_t3.get("disciplineVerified"), True)

                # A verified predecessor known at or before the observation
                # may contribute compatible verified fields, with period
                # provenance retained.
                predecessor = period_fields(dict(
                    app_row(19, game="g3", player="p3"),
                    disciplineVerified=True, tf=0, ff=0),
                    include_closing=True)
                _save_appearances(db, [predecessor], T1)
                later_g3 = dict(predecessor, team="LAL", pts=25)
                _save_appearances(db, [later_g3], T3)
                observation = dict(app_row(19, game="g3", player="p3"),
                                   disciplineVerified=False, tf=0, ff=0)
                observation.pop("starter", None)
                for key in ("quarter", "periodCounts", "periodEvidence",
                            "closing"):
                    observation.pop(key, None)
                _save_appearances(
                    db, [observation], T2, verified_backdated=True)
                g3_t2 = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g3", "p3",
                    "2026-12-12T12:00:00+00:00")["body"]
                self.assertIn("quarter", g3_t2)
                self.assertIn("closing", g3_t2)
                self.assertIs(g3_t2.get("disciplineVerified"), True)
                self.assertIs(g3_t2.get("starter"), True)
                self.assertEqual(
                    g3_t2["periodEvidence"]["quarter"]["preservedFrom"],
                    {"featureVersion": periods.PERIOD_FEATURE_VERSION,
                     "source": periods.PERIOD_SOURCE})
            finally:
                db.close()

    def test_verified_identical_backdates_intervals_extension_and_team(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "b01-identical.db")
            try:
                row = app_row(19, game="g2", player="p2")
                _save_appearances(db, [row], T3, merge_periods=False)
                current_before = db.execute(
                    "SELECT body,known_from FROM appearances "
                    "WHERE game='g2' AND player='p2'").fetchone()
                summary = _save_appearances(
                    db, [row], T2, merge_periods=False,
                    verified_backdated=True)
                self.assertEqual(summary["backdated"], 1)
                self.assertEqual(db.execute(
                    "SELECT body,known_from FROM appearances "
                    "WHERE game='g2' AND player='p2'").fetchone(),
                    current_before)
                at_t2 = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g2", "p2",
                    "2026-12-12T12:00:00+00:00")
                self.assertEqual(at_t2["status"], revision_store.STATUS_AVAILABLE)
                self.assertEqual(at_t2["bodySha256"],
                                 revision_store.body_digest(row))
                self.assertEqual(at_t2["knownFrom"], T2)
                self.assertEqual(at_t2["knownUntil"], T3)
                self.assertFalse(at_t2["current"])
                self.assertTrue(at_t2["backdated"])
                self.assertEqual(at_t2["provenanceStatus"],
                                 revision_store.PROVENANCE_VERIFIED)
                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM appearance_coverage "
                    "WHERE game='g2' AND player='p2'").fetchone()[0], T2)
                self.assertEqual(
                    db.execute(
                        """SELECT known_from,known_until,source,verified,backdated
                           FROM source_revision_meta
                           WHERE kind='appearance' AND game='g2' AND subject='p2'
                           ORDER BY known_from""").fetchall(),
                    [(T2, T3, "verified_backdated_import", 1, 1),
                     (T3, None, "import", 1, 0)])

                # Repeated verified import is idempotent, including an
                # equivalent UTC-offset spelling of the same observation.
                repeat = _save_appearances(
                    db, [row], "2026-12-11T19:00:00-05:00",
                    merge_periods=False, verified_backdated=True)
                self.assertEqual(repeat["unchanged"], 1)
                self.assertEqual(repeat["duplicates"], 1)
                self.assertEqual(repeat["backdated"], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game='g2' AND player='p2'").fetchone()[0], 1)

                # Unverified backdated observation is rejected with exact
                # incoming bytes and no interval, even if identical to current.
                with self.assertRaises(revision_store.BackdatedRevisionError):
                    _save_appearances(
                        db, [dict(row, pts=12)], T1, merge_periods=False)
                rejection = db.execute(
                    """SELECT known_from,current_known_from,incoming_body,reason
                       FROM source_revision_rejections
                       WHERE kind='appearance' AND game='g2' AND subject='p2'
                       ORDER BY id DESC LIMIT 1""").fetchone()
                self.assertEqual(rejection[:2], (T1, T3))
                self.assertEqual(unpack(rejection[2])["pts"], 12)
                self.assertEqual(rejection[3], "unverified_backdated_import")
                with self.assertRaises(revision_store.BackdatedRevisionError):
                    _save_appearances(
                        db, [row], T1, merge_periods=False)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game='g2' AND player='p2'").fetchone()[0], 1)

                # Same-time differing body still conflicts explicitly.
                before_conflict = list(db.execute(
                    "SELECT game,player,date,body,known_from FROM appearances"))
                with self.assertRaises(revision_store.RevisionConflictError):
                    _save_appearances(
                        db, [dict(row, pts=20)], T2, merge_periods=False,
                        verified_backdated=True)
                self.assertEqual(list(db.execute(
                    "SELECT game,player,date,body,known_from FROM appearances")),
                    before_conflict)
                conflict = db.execute(
                    """SELECT known_from,resolution,incoming_body
                       FROM source_revision_conflicts
                       WHERE kind='appearance' AND game='g2' AND subject='p2'
                       ORDER BY id DESC LIMIT 1""").fetchone()
                self.assertEqual(conflict[0], T2)
                self.assertEqual(conflict[1], "rejected_same_timestamp_conflict")
                self.assertEqual(unpack(conflict[2])["pts"], 20)

                # Same digest as the later current inside a different
                # predecessor interval preserves the conflicting intermediate
                # revision and the current row.
                a_row = app_row(11, game="g3", player="p3")
                b_row = app_row(22, game="g3", player="p3")
                c_row = app_row(44, game="g3", player="p3")
                _save_appearances(db, [a_row], T1, merge_periods=False)
                _save_appearances(db, [b_row], T2, merge_periods=False)
                _save_appearances(db, [c_row], T4, merge_periods=False)
                current_c = db.execute(
                    "SELECT body,known_from FROM appearances "
                    "WHERE game='g3' AND player='p3'").fetchone()
                t_mid = "2026-12-13T00:00:00+00:00"
                split = _save_appearances(
                    db, [c_row], t_mid, merge_periods=False,
                    verified_backdated=True)
                self.assertEqual(split["backdated"], 1)
                self.assertEqual(db.execute(
                    "SELECT body,known_from FROM appearances "
                    "WHERE game='g3' AND player='p3'").fetchone(), current_c)
                self.assertEqual(
                    [(item["knownFrom"], item["knownUntil"],
                      item["body"]["pts"], item["current"])
                     for item in revision_store.revision_history(
                         db, revision_store.APPEARANCE, "g3", "p3")],
                    [(T1, T2, 11, False), (T2, t_mid, 22, False),
                     (t_mid, T4, 44, False), (T4, None, 44, True)])
                self.assertEqual(revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g3", "p3",
                    "2026-12-13T12:00:00+00:00")["body"]["pts"], 44)
                self.assertEqual(revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g3", "p3",
                    "2026-12-12T12:00:00+00:00")["body"]["pts"], 22)

                # Identical earlier body extends a predecessor interval that
                # previously ended before the observation (gap repair).
                x_row = app_row(11, game="g4", player="p4")
                y_row = app_row(22, game="g4", player="p4")
                _save_appearances(db, [x_row], T1, merge_periods=False)
                _save_appearances(db, [y_row], T4, merge_periods=False)
                db.execute(
                    """UPDATE appearance_revisions SET known_until=?
                       WHERE game='g4' AND player='p4' AND known_from=?""",
                    (T2, T1))
                db.execute(
                    """UPDATE source_revision_meta SET known_until=?
                       WHERE kind='appearance' AND game='g4' AND subject='p4'
                         AND known_from=?""", (T2, T1))
                db.commit()
                extended = _save_appearances(
                    db, [x_row], T3, merge_periods=False,
                    verified_backdated=True)
                self.assertEqual(extended["backdated"], 1)
                self.assertEqual(
                    [(item["knownFrom"], item["knownUntil"],
                      item["body"]["pts"], item["current"])
                     for item in revision_store.revision_history(
                         db, revision_store.APPEARANCE, "g4", "p4")],
                    [(T1, T4, 11, False), (T4, None, 22, True)])
                self.assertEqual(revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g4", "p4",
                    T3)["status"], revision_store.STATUS_AVAILABLE)
                self.assertEqual(revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g4", "p4",
                    T3)["body"]["pts"], 11)

                # Shared team-game writer has the same time-ordered rule.
                team = team_row(100.0, game="tg", team="DEN")
                _save_team_games(db, [team], T3)
                team_current = db.execute(
                    "SELECT body FROM team_games WHERE game='tg' AND team='DEN'"
                ).fetchone()
                team_summary = _save_team_games(
                    db, [team], T2, verified_backdated=True)
                self.assertEqual(team_summary["backdated"], 1)
                self.assertEqual(db.execute(
                    "SELECT body FROM team_games WHERE game='tg' AND team='DEN'"
                ).fetchone(), team_current)
                team_at_t2 = revision_store.resolve_at(
                    db, revision_store.TEAM_GAME, "tg", "DEN",
                    "2026-12-12T12:00:00+00:00")
                self.assertEqual(team_at_t2["status"],
                                 revision_store.STATUS_AVAILABLE)
                self.assertEqual(team_at_t2["body"]["pace"], 100.0)
                self.assertEqual(team_at_t2["knownUntil"], T3)
                self.assertFalse(team_at_t2["current"])
                self.assertTrue(team_at_t2["backdated"])
                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM team_game_coverage "
                    "WHERE game='tg' AND team='DEN'").fetchone()[0], T2)
                team_repeat = _save_team_games(
                    db, [team], T2, verified_backdated=True)
                self.assertEqual(team_repeat["unchanged"], 1)
                self.assertEqual(team_repeat["duplicates"], 1)
                with self.assertRaises(revision_store.BackdatedRevisionError):
                    _save_team_games(db, [team], T1)
                self.assertEqual(
                    db.execute(
                        """SELECT kind,known_from,reason
                           FROM source_revision_rejections
                           WHERE game='tg' AND subject='DEN'
                           ORDER BY id DESC LIMIT 1""").fetchone(),
                    (revision_store.TEAM_GAME, T1,
                     "unverified_backdated_import"))

                # Normal refresh retention keeps the verified backdated
                # interval and its coverage untouched.
                service._apply_refresh_retention(
                    db, "L", "7",
                    now=datetime(2026, 12, 20, tzinfo=timezone.utc),
                    retention_days=None)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game='g2' AND player='p2'").fetchone()[0], 1)
                self.assertEqual(revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g2", "p2",
                    "2026-12-12T12:00:00+00:00")["status"],
                    revision_store.STATUS_AVAILABLE)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM source_revision_expirations").fetchone()[0],
                    0)
            finally:
                db.close()

    def test_legacy_provenance_is_classified_not_certified(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "b01-legacy.db")
            try:
                legacy_body = period_fields(dict(
                    app_row(19), disciplineVerified=True, tf=0, ff=0),
                    include_closing=True)
                db.execute(
                    "INSERT INTO appearances(game,player,date,body,known_from) "
                    "VALUES (?,?,?,?,?)",
                    ("g1", "p1", "2026-12-11", pack(legacy_body), T1))
                db.execute("INSERT INTO appearance_coverage VALUES (?,?,?)",
                           ("g1", "p1", T1))
                db.commit()
                legacy = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-12T12:00:00+00:00")
                self.assertEqual(legacy["provenanceStatus"],
                                 revision_store.PROVENANCE_LEGACY_UNCERTAIN)
                self.assertEqual(legacy["source"], "legacy_unknown")
                self.assertFalse(legacy["verified"])
                # A legacy uncertain predecessor is never used to certify a
                # backdated historical body.
                raw_book = dict(app_row(17), disciplineVerified=False,
                                tf=0, ff=0)
                raw_book.pop("starter", None)
                merged, report = final_coverage.reconcile_row(
                    legacy_body, raw_book,
                    old_provenance={**legacy, "current": False,
                                    "knownFrom": "",
                                    "knownUntil": None},
                    observed_at="2026-12-12T00:00:00+00:00")
                self.assertFalse(report["applied"])
                self.assertEqual(report["provenanceStatus"],
                                 revision_store.PROVENANCE_LEGACY_UNCERTAIN)
                self.assertIn("predecessor_provenance_uncertain",
                              report["reasons"])
                for key in ("quarter", "periodCounts", "periodEvidence",
                            "closing", "starter"):
                    self.assertNotIn(key, merged)
                self.assertIs(merged.get("disciplineVerified"), False)

                # Rejected/explicitly unverified period groups are not carried
                # even from a verified forward predecessor; explicit absence
                # (discipline false, starter unknown) remains unknown.
                verified_old = dict(legacy_body)
                verified_old["periodEvidence"] = {
                    "featureVersion": periods.PERIOD_FEATURE_VERSION,
                    "source": periods.PERIOD_SOURCE,
                    "quarter": {"status": "rejected"},
                    "periodCounts": {"status": "rejected"},
                }
                verified_old["disciplineVerified"] = False
                verified_old["starter"] = None
                merged_forward, report_forward = final_coverage.reconcile_row(
                    verified_old, raw_book,
                    old_provenance={"status": "available",
                                    "current": True,
                                    "source": "import", "verified": True,
                                    "legacyBlank": False,
                                    "backdated": False,
                                    "knownFrom": T1, "knownUntil": None,
                                    "revisionId": "rev-1",
                                    "bodySha256": "digest"},
                    observed_at=T2)
                self.assertTrue(report_forward["applied"])
                self.assertNotIn("quarter", merged_forward)
                self.assertNotIn("periodCounts", merged_forward)
                self.assertNotIn("closing", merged_forward)
                self.assertNotIn("starter", merged_forward)
                self.assertIs(merged_forward.get("disciplineVerified"), False)

                # After the standard migration legacy rows remain explicitly
                # classified legacy_pre_a13a/verified=false rather than being
                # rewritten to verified.
                for table in ("source_revision_meta", "source_revision_conflicts",
                              "source_revision_rejections",
                              "source_revision_expirations", "team_game_coverage",
                              "publication_identity", "publication_conflicts",
                              "revision_store_migrations"):
                    db.execute(f"DELETE FROM {table}")
                db.execute("DELETE FROM appearance_revisions")
                db.execute("DELETE FROM team_games")
                db.execute("DELETE FROM team_game_availability")
                db.execute("DELETE FROM team_game_revisions")
                db.execute("DELETE FROM snapshots")
                db.execute("DELETE FROM form_states")
                db.commit()
                migration = revision_store.migrate(db)
                self.assertTrue(migration["applied"])
                migrated = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1", T2)
                self.assertEqual(migrated["provenanceStatus"],
                                 revision_store.PROVENANCE_LEGACY_UNCERTAIN)
                self.assertEqual(migrated["source"], "legacy_pre_a13a")
                self.assertFalse(migrated["verified"])
                self.assertEqual(unpack(db.execute(
                    "SELECT body FROM appearances WHERE game='g1' "
                    "AND player='p1'").fetchone()[0]), legacy_body)
            finally:
                db.close()

    def test_batch_duplicates_and_conflicting_batches_are_atomic(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "batch.db")
            try:
                summary = _save_appearances(
                    db, [app_row(25), app_row(25)], T1)
                self.assertEqual(summary["inserted"], 1)
                self.assertEqual(summary["duplicates"], 1)
                self.assertEqual(summary["unchanged"], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearances").fetchone()[0], 1)

                # Valid new entity plus a conflicting duplicate in one batch:
                # the whole batch aborts before any rows change.
                with self.assertRaises(revision_store.RevisionConflictError):
                    _save_appearances(
                        db, [app_row(25, game="g2", player="p2"),
                             app_row(25), app_row(26)],
                        "2026-12-12T00:00:00+00:00")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearances").fetchone()[0], 1)
                self.assertIsNone(db.execute(
                    "SELECT 1 FROM appearances WHERE game='g2'").fetchone())
                self.assertEqual(unpack(
                    db.execute("SELECT body FROM appearances").fetchone()[0])["pts"], 25)
                db.commit()
                conflict = db.execute(
                    """SELECT resolution,existing_body,incoming_body
                       FROM source_revision_conflicts""").fetchone()
                self.assertEqual(conflict[0], "rejected_batch_conflict")
                self.assertIsNotNone(conflict[1])
                self.assertIsNotNone(conflict[2])

                # Valid new entity plus an unverified backdated row: rejected
                # atomically with rejection audit evidence.
                with self.assertRaises(revision_store.BackdatedRevisionError):
                    _save_appearances(
                        db, [app_row(20, game="g3", player="p3"),
                             app_row(15)],
                        "2026-12-10T00:00:00+00:00")
                self.assertIsNone(db.execute(
                    "SELECT 1 FROM appearances WHERE game='g3'").fetchone())
                db.commit()
                rejection = db.execute(
                    """SELECT known_from,current_known_from,incoming_body,reason
                       FROM source_revision_rejections
                       WHERE game='g1' AND subject='p1'""").fetchone()
                self.assertEqual(rejection[0], "2026-12-10T00:00:00+00:00")
                self.assertEqual(rejection[1], T1)
                self.assertEqual(unpack(rejection[2])["pts"], 15)
                self.assertEqual(rejection[3], "unverified_backdated_import")

                # Time ordering precedes digest deduplication: an unverified
                # backdated observation is rejected even when its body matches
                # the later current version, and creates no historical fact.
                unchanged = _save_appearances(
                    db, [app_row(25, game="g4", player="p4")], T1)
                self.assertEqual(unchanged["inserted"], 1)
                self.assertIsNotNone(db.execute(
                    "SELECT 1 FROM appearances WHERE game='g4'").fetchone())
                with self.assertRaises(revision_store.BackdatedRevisionError):
                    _save_appearances(
                        db, [app_row(25, game="g4", player="p4")],
                        "2026-12-10T00:00:00+00:00")
                self.assertEqual(
                    db.execute(
                        """SELECT known_from,current_known_from,reason
                           FROM source_revision_rejections
                           WHERE game='g4' AND subject='p4'"""
                    ).fetchone(),
                    ("2026-12-10T00:00:00+00:00", T1,
                     "unverified_backdated_import"))
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    0)
                self.assertEqual(
                    db.execute(
                        "SELECT first_known_from FROM appearance_coverage "
                        "WHERE game='g4' AND player='p4'").fetchone()[0],
                    T1)
            finally:
                db.close()

    def test_archive_conflict_rolls_back_season_but_keeps_audit_evidence(self):
        from contextlib import contextmanager
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive-audit.db"
            db = connect(path)
            try:
                _save_appearances(db, [app_row(25)], T2)
                db.commit()

                @contextmanager
                def fake_archive_files(season, supplied):
                    yield {"player_game_logs": Path("/tmp/fake-player-logs")}

                with mock.patch.object(service.sources, "archive_files",
                                       fake_archive_files), \
                        mock.patch.object(
                            service.sources, "load_archive",
                            return_value=([app_row(15)], {}, [team_row(100.0)],
                                          [])):
                    reports, states = service._import_archive(
                        db, (2027,), datetime(2026, 12, 11, tzinfo=timezone.utc),
                        None, False, set())
                self.assertEqual(reports, {})
                self.assertEqual(states[0]["status"], "unavailable")
                self.assertIn("backdated", states[0]["error"])
                # The candidate season's revision/current writes were rolled
                # back, but the explicit rejection audit row was preserved.
                self.assertEqual(
                    unpack(db.execute("SELECT body FROM appearances").fetchone()[0])["pts"],
                    25)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM source_revision_meta").fetchone()[0], 1)
                db.close()
                db = connect(path)
                rejection = db.execute(
                    """SELECT kind,game,subject,known_from,current_known_from,
                              incoming_sha256,incoming_body,reason
                       FROM source_revision_rejections""").fetchone()
                self.assertIsNotNone(rejection)
                self.assertEqual(rejection[0], revision_store.APPEARANCE)
                self.assertEqual(rejection[4], T2)
                self.assertEqual(unpack(rejection[6])["pts"], 15)
                self.assertEqual(rejection[7], "unverified_backdated_import")
            finally:
                db.close()

    def test_team_game_revisions_availability_and_legacy_blank_rows(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "team.db")
            try:
                _save_team_games(db, [team_row(100.0)], T1)
                _save_team_games(db, [team_row(105.0)], T2)
                availability = db.execute(
                    """SELECT known_from FROM team_game_availability
                       WHERE game='g1' AND team='DEN'""").fetchone()
                self.assertEqual(availability[0], T2)
                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM team_game_coverage").fetchone()[0], T1)
                revisions = db.execute(
                    """SELECT known_from,known_until,body FROM team_game_revisions
                       ORDER BY known_from""").fetchall()
                self.assertEqual(len(revisions), 1)
                self.assertEqual(revisions[0][:2], (T1, T2))
                self.assertEqual(unpack(revisions[0][2])["pace"], 100.0)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.TEAM_GAME, "g1", "DEN",
                        "2026-12-11T12:00:00+00:00")["body"]["pace"], 100.0)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.TEAM_GAME, "g1", "DEN",
                        "2026-12-12T12:00:00+00:00")["body"]["pace"], 105.0)

                # Out-of-order team observation is rejected.
                with self.assertRaises(revision_store.BackdatedRevisionError):
                    _save_team_games(
                        db, [team_row(90.0)],
                        "2026-12-10T00:00:00+00:00")
                self.assertEqual(unpack(db.execute(
                    "SELECT body FROM team_games WHERE game='g1' AND team='DEN'"
                ).fetchone()[0])["pace"], 105.0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM source_revision_rejections "
                    "WHERE kind='team_game'").fetchone()[0], 1)

                # Verified backdated team observation fills the earlier interval.
                _save_team_games(
                    db, [team_row(98.0)],
                    "2026-12-10T00:00:00+00:00", verified_backdated=True)
                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM team_game_coverage WHERE game='g1'"
                ).fetchone()[0], "2026-12-10T00:00:00+00:00")
                self.assertEqual(unpack(db.execute(
                    "SELECT body FROM team_games WHERE game='g1' AND team='DEN'"
                ).fetchone()[0])["pace"], 105.0)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.TEAM_GAME, "g1", "DEN",
                        "2026-12-10T12:00:00+00:00")["body"]["pace"], 98.0)

                # Raw legacy team row without availability: blank known-from is
                # the earliest version and a forward correction preserves it.
                db.execute("INSERT OR REPLACE INTO team_games VALUES (?,?,?)",
                           ("legacy", "DEN",
                            pack(team_row(99.0, game="legacy"))))
                db.commit()
                legacy = revision_store.resolve_at(
                    db, revision_store.TEAM_GAME, "legacy", "DEN",
                    "2020-01-01T00:00:00+00:00")
                self.assertEqual(legacy["status"], revision_store.STATUS_AVAILABLE)
                self.assertEqual(legacy["body"]["pace"], 99.0)
                self.assertEqual(legacy["knownFrom"], "")
                self.assertEqual(legacy["firstKnownFrom"], "")
                self.assertTrue(legacy["legacyBlank"])
                _save_team_games(
                    db, [team_row(101.0, game="legacy")], T2)
                self.assertEqual(db.execute(
                    """SELECT COUNT(*) FROM team_game_availability
                       WHERE game='legacy' AND team='DEN'""").fetchone()[0], 1)
                legacy_rev = db.execute(
                    """SELECT known_from,known_until,body FROM team_game_revisions
                       WHERE game='legacy' AND team='DEN'""").fetchone()
                self.assertEqual(legacy_rev[:2], ("", T2))
                self.assertEqual(unpack(legacy_rev[2])["pace"], 99.0)
                before_close = revision_store.resolve_at(
                    db, revision_store.TEAM_GAME, "legacy", "DEN",
                    "2026-12-11T12:00:00+00:00")
                self.assertEqual(before_close["body"]["pace"], 99.0)
                self.assertTrue(before_close["legacyBlank"])
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.TEAM_GAME, "legacy", "DEN", T2
                    )["body"]["pace"], 101.0)
            finally:
                db.close()

    def test_utc_equivalent_keys_and_dnp_to_played_reader_parity(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "utc.db")
            try:
                summary = _save_appearances(
                    db, [app_row(25)], "2026-12-12T00:00:00Z")
                self.assertEqual(summary["inserted"], 1)
                self.assertEqual(db.execute(
                    "SELECT known_from FROM appearances").fetchone()[0], T2)
                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM appearance_coverage").fetchone()[0],
                    T2)
                self.assertEqual(db.execute(
                    "SELECT known_from FROM source_revision_meta").fetchone()[0], T2)
                # An equivalent offset is the same canonical instant and an
                # exact retry is idempotent.
                retry = _save_appearances(
                    db, [app_row(25)], "2026-12-11T19:00:00-05:00")
                self.assertEqual(retry["unchanged"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0], 0)
                # A differing body at an equivalent offset conflicts explicitly.
                with self.assertRaises(revision_store.RevisionConflictError):
                    _save_appearances(
                        db, [app_row(40)],
                        "2026-12-12T05:30:00+05:30")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_conflicts").fetchone()[0],
                    1)
                # A new entity at a non-UTC offset is stored under the
                # canonical UTC key and resolves at equivalent as-of offsets.
                _save_appearances(
                    db, [app_row(18, game="g2", player="p2")],
                    "2026-12-12T05:30:00+05:30")
                stored = db.execute(
                    """SELECT known_from FROM appearances
                       WHERE game='g2' AND player='p2'""").fetchone()[0]
                self.assertEqual(stored, T2)
                at_instant = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g2", "p2",
                    "2026-12-12T02:00:00+02:00")
                self.assertEqual(at_instant["body"]["pts"], 18)
                self.assertEqual(at_instant["knownFrom"], T2)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g2", "p2",
                        "2026-12-11T23:59:59+00:00")["status"],
                    revision_store.STATUS_FUTURE_UNKNOWN)

                # DNP -> played correction and point-in-time readers.
                _save_appearances(
                    db, [app_row(0, game="g3", player="p3", status="dnp",
                                 minutes=0, day="2026-12-10"),], T1)
                _save_appearances(
                    db, [app_row(31, game="g3", player="p3", status="played",
                                 minutes=34, day="2026-12-10")], T3)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g3", "p3",
                        "2026-12-11T12:00:00+00:00")["body"]["status"], "dnp")
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g3", "p3", T3
                    )["body"]["status"], "played")
                known_before = service._known_player_rows(
                    db, "p3", date(2026, 12, 12),
                    "2026-12-11T12:00:00+00:00")
                self.assertEqual([row["status"] for row in known_before], ["dnp"])
                known_after = service._known_player_rows(
                    db, "p3", date(2026, 12, 12), T3)
                self.assertEqual([row["status"] for row in known_after], ["played"])

                before_evidence = evidence_at(
                    db, "2026-12-11T12:00:00+00:00", "2026-12-12")
                self.assertEqual(
                    before_evidence["appearanceRows"][("g3", "p3")]["status"], "dnp")
                self.assertEqual(
                    before_evidence["appearanceProvenance"]["revisionRowsSelected"], 1)
                after_evidence = evidence_at(
                    db, "2026-12-13T12:00:00+00:00", "2026-12-14")
                self.assertEqual(
                    after_evidence["appearanceRows"][("g3", "p3")]["status"], "played")
                self.assertEqual(
                    after_evidence["appearanceProvenance"]["currentRowsSelected"], 3)
            finally:
                db.close()

    def test_normal_retention_keeps_revisions_and_opt_in_prune_reports_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "retention.db")
            try:
                _save_appearances(db, [app_row(25)], T1)
                _save_appearances(db, [app_row(30)], T2)
                _save_team_games(db, [team_row(100.0)], T1)
                _save_team_games(db, [team_row(102.0)], T2)
                base = datetime(2026, 12, 1, tzinfo=timezone.utc)
                for offset in range(26):
                    stamp = (base + timedelta(hours=offset)).isoformat()
                    db.execute(
                        "INSERT INTO snapshots VALUES (?,?,?,?)",
                        ("L", "7", stamp,
                         pack({"issuedAt": stamp, "leagueId": "L",
                               "rosterId": "7", "scoringWeights": {"pts": 1.0},
                               "modelVersion": "m", "scoringVersion": "s"})))
                db.commit()
                service._apply_refresh_retention(
                    db, "L", "7",
                    now=datetime(2026, 12, 3, tzinfo=timezone.utc),
                    retention_days=None)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0], 24)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM team_game_revisions").fetchone()[0],
                    1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_expirations").fetchone()[0],
                    0)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1",
                        "2026-12-11T12:00:00+00:00")["body"]["pts"], 25)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.TEAM_GAME, "g1", "DEN",
                        "2026-12-11T12:00:00+00:00")["body"]["pace"], 100.0)
            finally:
                db.close()

            # Explicit opt-in appearance pruning still records expiry and keeps
            # grid/snapshot protections intact.
            db = connect(Path(tmp) / "expired.db")
            try:
                _save_appearances(
                    db, [app_row(25, day="2026-12-10")],
                    "2026-12-11T00:00:00+00:00")
                _save_appearances(
                    db, [app_row(30, day="2026-12-10")],
                    "2026-12-15T00:00:00+00:00")
                snapshot_stamp = "2026-12-15T00:00:00+00:00"
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("L", "7", snapshot_stamp,
                            pack({"issuedAt": snapshot_stamp, "leagueId": "L",
                                  "rosterId": "7",
                                  "scoringWeights": {"pts": 1.0}})))
                db.commit()
                self.assertEqual(scorecard.prune_appearance_revisions(db), 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    0)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_expirations").fetchone()[0],
                    1)
                expired_meta = db.execute(
                    """SELECT known_from,body_sha256,reason FROM source_revision_expirations"""
                ).fetchone()
                self.assertEqual(expired_meta[0], "2026-12-11T00:00:00+00:00")
                self.assertEqual(
                    expired_meta[1],
                    revision_store.body_digest(app_row(25, day="2026-12-10")))
                self.assertEqual(expired_meta[2],
                                 "opt_in_prune_before_oldest_retained_snapshot")
                self.assertIsNone(db.execute(
                    "SELECT 1 FROM source_revision_meta "
                    "WHERE known_from='2026-12-11T00:00:00+00:00'").fetchone())
                expired = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-12T12:00:00+00:00")
                self.assertEqual(expired["status"], revision_store.STATUS_EXPIRED)
                self.assertFalse(expired["available"])
                self.assertTrue(expired["expired"])
                self.assertEqual(expired["reason"],
                                 revision_store.REASON_HISTORICAL_REVISION_EXPIRED)
                self.assertEqual(expired["firstKnownFrom"], "2026-12-11T00:00:00+00:00")
                self.assertEqual(len(expired["expiredHistory"]), 1)
                coverage = revision_store.coverage_report(db)
                self.assertEqual(
                    coverage["kinds"]["appearance"]["expiredVersions"], 1)
                reader_coverage = revision_store.appearance_coverage_at(
                    db, "2026-12-12T12:00:00+00:00", player="p1",
                    cutoff_date="2026-12-12")
                self.assertTrue(reader_coverage["expired"])
                self.assertFalse(reader_coverage["strictPointInTime"])
                self.assertEqual(reader_coverage["expiredCount"], 1)
                self.assertEqual(
                    reader_coverage["missingEvidence"][0]["game"], "g1")

                # Replay evidence cannot claim point-in-time fidelity once the
                # required historical revision expired.
                evidence = evidence_at(
                    db, "2026-12-12T12:00:00+00:00", "2026-12-13")
                self.assertNotIn(("g1", "p1"), evidence["appearanceRows"])
                appear = evidence["sources"]["appearances"]
                self.assertFalse(appear["strictPointInTime"])
                self.assertEqual(appear["expiredEvidenceCount"], 1)
                self.assertEqual(appear["expiredEvidence"][0]["game"], "g1")
                self.assertIn("APPEARANCE_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertFalse(evidence["strictProspective"])
                self.assertEqual(appear["legacyBlankKnownFromRows"], 0)
            finally:
                db.close()

    def test_migration_is_idempotent_and_preserves_legacy_state_hashes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "migration.db"
            db = connect(path)
            try:
                # Simulate a pre-A13a database: clear sidecars and ledger while
                # leaving legacy core rows in place.
                for table in ("source_revision_meta", "source_revision_conflicts",
                              "source_revision_rejections",
                              "source_revision_expirations", "team_game_coverage",
                              "publication_identity", "publication_conflicts",
                              "revision_store_migrations"):
                    db.execute(f"DELETE FROM {table}")
                db.execute("DELETE FROM appearances")
                db.execute("DELETE FROM appearance_revisions")
                db.execute("DELETE FROM appearance_coverage")
                db.execute("DELETE FROM team_games")
                db.execute("DELETE FROM team_game_availability")
                db.execute("DELETE FROM team_game_revisions")
                db.execute("DELETE FROM snapshots")
                db.execute("DELETE FROM form_states")
                db.execute("INSERT INTO appearances VALUES (?,?,?,?,?)",
                           ("g1", "p1", "2026-12-11", pack(app_row(30)), T2))
                db.execute("""INSERT INTO appearance_revisions
                              VALUES (?,?,?,?,?,?)""",
                           ("g1", "p1", "2026-12-11", "", T1,
                            pack(app_row(15))))
                db.execute("""INSERT INTO appearance_revisions
                              VALUES (?,?,?,?,?,?)""",
                           ("g1", "p1", "2026-12-11", T1, T2,
                            pack(app_row(25))))
                db.execute("INSERT INTO appearance_coverage VALUES (?,?,?)",
                           ("g1", "p1", ""))
                db.execute("INSERT INTO appearances VALUES (?,?,?,?,?)",
                           ("g2", "p2", "2026-12-11", pack(app_row(20)), T1))
                db.execute("INSERT INTO appearance_coverage VALUES (?,?,?)",
                           ("g2", "p2", T1))
                for team in ("DEN", "LAL"):
                    db.execute("INSERT INTO team_games VALUES (?,?,?)",
                               ("g1", team, pack(team_row(100.0, team=team))))
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("L", "7", T1,
                            pack({"issuedAt": T1, "leagueId": "L",
                                  "rosterId": "7",
                                  "scoringWeights": {"pts": 1.0}})))
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("L", "7", "2026-12-10T10:00:00Z",
                            pack({"issuedAt": "2026-12-10T10:00:00Z",
                                  "leagueId": "L", "rosterId": "7",
                                  "scoringWeights": {"pts": 1.0}})))
                db.execute("INSERT INTO form_states VALUES (?,?,?,?,?)",
                           ("p1", T1, "fv1", "hash1", pack({"state": 1})))
                db.commit()

                tracked = {
                    "appearances": ("game", "player"),
                    "appearance_revisions": ("game", "player", "known_from"),
                    "appearance_coverage": ("game", "player"),
                    "team_games": ("game", "team"),
                    "team_game_availability": ("game", "team"),
                    "team_game_revisions": ("game", "team", "known_from"),
                    "snapshots": ("league", "roster", "issued"),
                    "form_states": ("player", "as_of", "form_version"),
                }
                before = {table: table_hash(db, table, cols)
                          for table, cols in tracked.items()}

                first = revision_store.migrate(db)
                self.assertTrue(first["applied"])
                self.assertEqual(first["details"]["appearanceCurrent"], 2)
                self.assertEqual(first["details"]["appearanceRevisions"], 2)
                self.assertEqual(first["details"]["teamCurrent"], 2)
                self.assertEqual(first["details"]["teamRevisions"], 0)
                self.assertEqual(first["details"]["snapshots"], 2)
                self.assertEqual(first["details"]["formStates"], 1)
                after = {table: table_hash(db, table, cols)
                         for table, cols in tracked.items()}
                self.assertEqual(before, after)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM team_game_availability").fetchone()[0],
                    0)
                coverage = db.execute(
                    """SELECT game,team,first_known_from FROM team_game_coverage
                       ORDER BY team,game""").fetchall()
                self.assertEqual(len(coverage), 2)
                self.assertTrue(all(row[2] == "" for row in coverage))
                self.assertEqual(db.execute(
                    """SELECT COUNT(*) FROM source_revision_meta
                       WHERE kind='appearance'""").fetchone()[0], 4)
                self.assertEqual(db.execute(
                    """SELECT COUNT(*) FROM source_revision_meta
                       WHERE kind='team_game'""").fetchone()[0], 2)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM publication_identity").fetchone()[0],
                    2)
                identity = {
                    row["issued"]: row["issuedAtCanonical"]
                    for row in revision_store.publication_identity_rows(db)}
                self.assertEqual(identity["2026-12-10T10:00:00Z"],
                                 "2026-12-10T10:00:00+00:00")

                legacy = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-10T12:00:00+00:00")
                self.assertEqual(legacy["body"]["pts"], 15)
                self.assertEqual(legacy["knownFrom"], "")
                self.assertTrue(legacy["legacyBlank"])
                self.assertEqual(legacy["knownUntil"], T1)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1",
                        "2026-12-11T12:00:00+00:00")["body"]["pts"], 25)
                self.assertEqual(
                    revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1", T2
                    )["body"]["pts"], 30)
                team = revision_store.resolve_at(
                    db, revision_store.TEAM_GAME, "g1", "DEN",
                    "2020-01-01T00:00:00+00:00")
                self.assertEqual(team["status"], revision_store.STATUS_AVAILABLE)
                self.assertTrue(team["legacyBlank"])
                self.assertEqual(team["firstKnownFrom"], "")

                second = revision_store.migrate(db)
                self.assertFalse(second["applied"])
                after_second = {table: table_hash(db, table, cols)
                                for table, cols in tracked.items()}
                self.assertEqual(before, after_second)
                status = revision_store.migration_status(db)
                self.assertEqual(status["currentVersion"], 1)
                self.assertEqual(len(status["applied"]), 1)
                self.assertEqual(status["applied"][0]["name"],
                                 revision_store.REVISION_STORE_MIGRATION)
            finally:
                db.close()

    def test_migration_canonicalizes_colliding_keys_and_keeps_old_snapshot_key(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "canonicalize.db"
            db = connect(path)
            try:
                for table in ("source_revision_meta", "source_revision_conflicts",
                              "source_revision_rejections",
                              "source_revision_expirations", "team_game_coverage",
                              "publication_identity", "publication_conflicts",
                              "revision_store_migrations"):
                    db.execute(f"DELETE FROM {table}")
                db.execute("DELETE FROM appearances")
                db.execute("DELETE FROM appearance_revisions")
                db.execute("DELETE FROM appearance_coverage")
                db.execute("DELETE FROM team_games")
                db.execute("DELETE FROM team_game_availability")
                db.execute("DELETE FROM team_game_revisions")
                db.execute("DELETE FROM snapshots")
                db.execute("INSERT INTO appearances VALUES (?,?,?,?,?)",
                           ("g1", "p1", "2026-12-11", pack(app_row(30)),
                            "2026-12-12T00:00:00Z"))
                db.execute("""INSERT INTO appearance_revisions
                              VALUES (?,?,?,?,?,?)""",
                           ("g1", "p1", "2026-12-11",
                            "2026-12-11T00:00:00Z",
                            "2026-12-12T00:00:00Z", pack(app_row(15))))
                db.execute("""INSERT INTO appearance_revisions
                              VALUES (?,?,?,?,?,?)""",
                           ("g1", "p1", "2026-12-11",
                            "2026-12-11T00:00:00+00:00",
                            "2026-12-12T00:00:00+00:00", pack(app_row(18))))
                db.execute("INSERT INTO appearance_coverage VALUES (?,?,?)",
                           ("g1", "p1", "2026-12-11T00:00:00Z"))
                db.execute("INSERT INTO team_games VALUES (?,?,?)",
                           ("tg", "DEN", pack(team_row(100.0, game="tg"))))
                db.execute("INSERT INTO team_game_availability VALUES (?,?,?)",
                           ("tg", "DEN", "2026-12-12T00:00:00Z"))
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("S", "8", "2026-12-10T00:00:00Z",
                            pack({"issuedAt": "2026-12-10T00:00:00Z",
                                  "leagueId": "S", "rosterId": "8"})))
                db.commit()
                result = revision_store.migrate(db)
                self.assertTrue(result["applied"])
                self.assertEqual(result["details"]["appearanceConflictRows"], 1)
                self.assertEqual(db.execute(
                    "SELECT known_from FROM appearances").fetchone()[0], T2)
                revision_rows = db.execute(
                    """SELECT known_from,known_until,body FROM appearance_revisions
                       ORDER BY known_from""").fetchall()
                self.assertEqual(len(revision_rows), 1)
                self.assertEqual(revision_rows[0][:2], (T1, T2))
                self.assertEqual(db.execute(
                    "SELECT first_known_from FROM appearance_coverage").fetchone()[0],
                    T1)
                conflict = db.execute(
                    """SELECT existing_body,incoming_body,resolution
                       FROM source_revision_conflicts
                       WHERE kind='appearance'""").fetchone()
                self.assertIsNotNone(conflict)
                self.assertIsNotNone(conflict[0])
                self.assertIsNotNone(conflict[1])
                self.assertTrue(conflict[2].startswith(
                    "migration_kept_deterministic"))
                self.assertEqual(db.execute(
                    """SELECT known_from FROM team_game_availability
                       WHERE game='tg' AND team='DEN'""").fetchone()[0], T2)
                self.assertEqual(db.execute(
                    """SELECT first_known_from FROM team_game_coverage
                       WHERE game='tg' AND team='DEN'""").fetchone()[0], T2)
                self.assertEqual(db.execute(
                    "SELECT issued FROM snapshots WHERE league='S'").fetchone()[0],
                    "2026-12-10T00:00:00Z")
                identities = revision_store.publication_identity_rows(
                    db, league="S", roster="8")
                self.assertEqual(identities[0]["issued"], "2026-12-10T00:00:00Z")
                self.assertEqual(identities[0]["issuedAtCanonical"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(db.execute(
                    """SELECT COUNT(*) FROM snapshots
                       WHERE league='S' AND roster='8'""").fetchone()[0], 1)
            finally:
                db.close()

    def test_snapshot_as_of_uses_parsed_utc_instants(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "asof.db")
            try:
                early = "2026-12-10T10:00:00Z"
                late = "2026-12-10T14:00:00+00:00"
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("L", "7", early,
                            pack({"issuedAt": early, "leagueId": "L",
                                  "rosterId": "7", "tag": "early"})))
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("L", "7", late,
                            pack({"issuedAt": late, "leagueId": "L",
                                  "rosterId": "7", "tag": "late"})))
                db.commit()
                self.assertEqual(service.snapshot(
                    db, "L", "7", as_of="2026-12-10T09:00:00-05:00")["tag"], "late")
                self.assertEqual(service.snapshot(
                    db, "L", "7", as_of="2026-12-10T12:00:00Z")["tag"], "early")
                self.assertEqual(service.snapshot(
                    db, "L", "7", as_of="2026-12-10T10:00:00+00:00")["tag"], "early")
                self.assertEqual(service.snapshot(db, "L", "7")["tag"], "late")
                with self.assertRaises(LookupError):
                    service.snapshot(
                        db, "L", "7", as_of="2026-12-10T09:59:59Z")
            finally:
                db.close()

    def test_publication_identity_is_immutable_per_canonical_instant(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "identity.db")
            try:
                first = revision_store.record_publication_identity(
                    db, league="L", roster="7",
                    issued="2026-12-10T10:00:00Z",
                    payload={"issuedAt": "2026-12-10T10:00:00Z", "value": 1})
                self.assertEqual(first["issued"], "2026-12-10T10:00:00+00:00")
                retry = revision_store.record_publication_identity(
                    db, league="L", roster="7",
                    issued="2026-12-10T10:00:00+00:00",
                    payload={"value": 1, "issuedAt": "2026-12-10T10:00:00Z"})
                self.assertEqual(retry["bodySha256"], first["bodySha256"])
                with self.assertRaises(revision_store.PublicationConflictError):
                    revision_store.record_publication_identity(
                        db, league="L", roster="7",
                        issued="2026-12-10T05:00:00-05:00",
                        payload={"issuedAt": "2026-12-10T10:00:00Z",
                                 "value": 2})
                rows = revision_store.publication_identity_rows(
                    db, league="L", roster="7")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["bodySha256"],
                                 revision_store.body_digest(
                                     {"issuedAt": "2026-12-10T10:00:00Z",
                                      "value": 1}))
                next_issue = revision_store.allocate_publication_issued(
                    db, "L", "7", "2026-12-10T10:00:00+00:00")
                self.assertEqual(next_issue, "2026-12-10T10:00:00.000001+00:00")
            finally:
                db.close()

    def test_same_second_refresh_conflict_allocates_identity_and_keeps_decisions(self):
        from .test_replay_origin import build_refresh_fixture, run_refresh
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "publication.db")
            try:
                fixture = build_refresh_fixture(db)
                # D01b/D49: the first refresh fits at the origin with an
                # approved D01a-shaped release payload; its installed artifact
                # is then selected on identical and conflicting same-second
                # retries (the retry must not refit).
                fitted = deployable_calibration_payload(
                    fixture["coverage"], scope=_refresh_scope(),
                    fit_information_cutoff=fixture["issued"])
                fit_mock = mock.Mock(return_value=fitted)
                first = run_refresh(db, fixture, fit_mock)
                stamp = fixture["issued"]
                self.assertEqual(first["issuedAt"], stamp)
                old_body = db.execute(
                    """SELECT body FROM snapshots
                       WHERE league='L' AND roster='7' AND issued=?""",
                    (stamp,)).fetchone()[0]
                old_payload = unpack(old_body)
                old_forecast = old_payload["forecasts"]["12345"][0]
                old_forecast_id = old_forecast["forecastId"]
                self.assertEqual(old_forecast["issuedAt"], stamp)
                old_row = db.execute(
                    "SELECT * FROM snapshots WHERE league='L' AND roster='7'").fetchall()
                old_inputs = db.execute(
                    "SELECT name,body FROM inputs ORDER BY name").fetchall()
                old_forms = db.execute(
                    "SELECT * FROM form_states ORDER BY player,as_of").fetchall()

                decision = lock_in.record(
                    db, league="L", roster="7", player="12345",
                    week=old_payload["currentWeek"],
                    decision_at="2026-12-10T19:00:00+00:00",
                    score_to_beat=20, game_ids="0022600902",
                    forecast_issued_at=stamp, action="lock",
                    score_source="sleeper_verified",
                    eligibility_source="sleeper_verified")
                self.assertEqual(decision["forecastIssuedAt"], stamp)
                self.assertEqual(decision["odds"]["games"][0]["forecastId"],
                                 old_forecast_id)

                # Same issue second, identical payload: idempotent retry, no
                # rewrite of the existing snapshot or forecast identity.
                retry = run_refresh(db, fixture, fit_mock)
                self.assertEqual(retry["issuedAt"], stamp)
                self.assertEqual(fit_mock.call_count, 1)
                self.assertEqual(
                    db.execute(
                        "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                        "AND issued=?", (stamp,)).fetchone()[0], old_body)
                self.assertEqual(
                    db.execute("SELECT * FROM snapshots").fetchall(), old_row)
                self.assertEqual(
                    db.execute("SELECT * FROM form_states ORDER BY player,as_of").fetchall(),
                    old_forms)
                self.assertEqual(len(revision_store.publication_conflicts(db)), 0)

                # Same issue second, differing payload: allocate a fresh
                # microsecond issue identity instead of overwriting the old row.
                fixture["settings"]["name"] = "Changed League"
                second = run_refresh(db, fixture, fit_mock)
                allocated = "2026-12-10T18:00:00.000001+00:00"
                self.assertEqual(second["issuedAt"], allocated)
                self.assertEqual(second["leagueName"], "Changed League")
                snapshots = db.execute(
                    """SELECT issued,body FROM snapshots
                       WHERE league='L' AND roster='7' ORDER BY issued""").fetchall()
                self.assertEqual([row[0] for row in snapshots], [stamp, allocated])
                self.assertEqual(snapshots[0][1], old_body)
                new_payload = unpack(snapshots[1][1])
                new_forecast = new_payload["forecasts"]["12345"][0]
                self.assertEqual(new_forecast["issuedAt"], allocated)
                self.assertNotEqual(new_forecast["forecastId"], old_forecast_id)
                self.assertEqual(new_forecast["supersedesForecastId"],
                                 old_forecast_id)
                self.assertEqual(
                    new_payload["validation"]["_artifact"]["availableAt"], stamp)
                conflicts = revision_store.publication_conflicts(db)
                self.assertEqual(len(conflicts), 1)
                self.assertEqual(conflicts[0]["candidateIssued"], stamp)
                self.assertEqual(conflicts[0]["allocatedIssued"], allocated)
                self.assertEqual(conflicts[0]["resolution"],
                                 "allocated_new_issue_identity")
                identities = revision_store.publication_identity_rows(
                    db, league="L", roster="7")
                self.assertEqual([row["issued"] for row in identities],
                                 [stamp, allocated])
                self.assertEqual(
                    identities[0]["bodySha256"],
                    revision_store.publication_digest(old_payload))

                # Old decision still resolves its original immutable revision
                # and idempotently replays; a new decision selects the new one.
                replay = lock_in.record(
                    db, league="L", roster="7", player="12345",
                    week=old_payload["currentWeek"],
                    decision_at="2026-12-10T19:00:00+00:00",
                    score_to_beat=20, game_ids="0022600902",
                    forecast_issued_at=stamp, action="lock",
                    score_source="sleeper_verified",
                    eligibility_source="sleeper_verified")
                self.assertEqual(replay["decisionId"], decision["decisionId"])
                self.assertTrue(replay["idempotentReplay"])
                self.assertEqual(replay["forecastIssuedAt"], stamp)
                self.assertEqual(replay["odds"]["games"][0]["forecastId"],
                                 old_forecast_id)
                latest = lock_in.record(
                    db, league="L", roster="7", player="12345",
                    week=old_payload["currentWeek"],
                    decision_at="2026-12-10T19:00:00+00:00",
                    score_to_beat=20, game_ids="0022600902")
                self.assertEqual(latest["forecastIssuedAt"], allocated)
                self.assertEqual(latest["odds"]["games"][0]["forecastId"],
                                 new_forecast["forecastId"])
                stored_decisions = db.execute(
                    "SELECT decision_id,forecast_issued_at FROM lock_in_decisions"
                ).fetchall()
                self.assertIn((decision["decisionId"], stamp), stored_decisions)
                # The new issue identity adds its own versioned artifact keys
                # but never rewrites the old revision's immutable artifacts.
                # (Unversioned legacy cache keys remain mutable latest pointers.)
                current_inputs = dict(db.execute(
                    "SELECT name,body FROM inputs").fetchall())
                for name, body in old_inputs:
                    if name.startswith("artifact:"):
                        self.assertEqual(current_inputs.get(name), body)
            finally:
                db.close()

    def test_publication_and_build_failures_roll_back_atomically(self):
        from .test_replay_origin import build_refresh_fixture, run_refresh
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "atomic.db")
            try:
                fixture = build_refresh_fixture(db)
                fitted = {
                    "through": fixture["coverage"], "modelVersion": VERSION,
                    "matchupEnabled": False, "historicalWeight": 0.0,
                    "cdf": None, "countStats": [], "boxScoreCountStats": [],
                }
                fit_mock = mock.Mock(return_value=fitted)
                run_refresh(db, fixture, fit_mock)
                stamp = fixture["issued"]
                before = {
                    "snapshots": db.execute(
                        "SELECT league,roster,issued,body FROM snapshots "
                        "ORDER BY league,roster,issued").fetchall(),
                    "appearances": table_hash(db, "appearances", ("game", "player")),
                    "appearance_revisions": db.execute(
                        "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    "team_games": table_hash(db, "team_games", ("game", "team")),
                    "team_game_revisions": db.execute(
                        "SELECT COUNT(*) FROM team_game_revisions").fetchone()[0],
                    "form_states": db.execute(
                        "SELECT * FROM form_states ORDER BY player,as_of").fetchall(),
                    "inputs": db.execute(
                        "SELECT name,body FROM inputs ORDER BY name").fetchall(),
                    "identity": revision_store.publication_identity_rows(db),
                }

                # Build failure after writing future_injuries is rolled back by
                # the refresh savepoint: no new snapshot, revisions or inputs.
                fixture["settings"]["name"] = "Failed League"
                with mock.patch.object(
                        replay_origin.EvidenceIndex, "evidence",
                        side_effect=RuntimeError("evidence failure")):
                    with self.assertRaises(RuntimeError):
                        run_refresh(
                            db, fixture, fit_mock,
                            issued="2026-12-10T18:30:00+00:00")
                self.assertEqual(
                    db.execute("SELECT league,roster,issued,body FROM snapshots "
                               "ORDER BY league,roster,issued").fetchall(),
                    before["snapshots"])
                self.assertEqual(
                    db.execute("SELECT name,body FROM inputs ORDER BY name").fetchall(),
                    before["inputs"])
                self.assertEqual(table_hash(db, "appearances", ("game", "player")),
                                 before["appearances"])
                self.assertEqual(
                    table_hash(db, "team_games", ("game", "team")),
                    before["team_games"])
                self.assertEqual(
                    db.execute("SELECT * FROM form_states ORDER BY player,as_of").fetchall(),
                    before["form_states"])
                self.assertEqual(revision_store.publication_identity_rows(db),
                                 before["identity"])

                # Publication failure after snapshot insert rolls back the new
                # snapshot, identity and scorecard publication side effects.
                with mock.patch.object(
                        scorecard, "update_scorecard",
                        side_effect=RuntimeError("publication failure")):
                    with self.assertRaises(RuntimeError):
                        run_refresh(db, fixture, fit_mock)
                self.assertEqual(
                    db.execute("SELECT league,roster,issued,body FROM snapshots "
                               "ORDER BY league,roster,issued").fetchall(),
                    before["snapshots"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    before["appearance_revisions"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM team_game_revisions").fetchone()[0],
                    before["team_game_revisions"])
                self.assertEqual(
                    db.execute("SELECT * FROM form_states ORDER BY player,as_of").fetchall(),
                    before["form_states"])
                self.assertEqual(revision_store.publication_identity_rows(db),
                                 before["identity"])
                conflicts = revision_store.publication_conflicts(db)
                self.assertEqual(len(conflicts), 1)
                self.assertEqual(conflicts[0]["candidateIssued"], stamp)
                self.assertEqual(conflicts[0]["allocatedIssued"],
                                 "2026-12-10T18:00:00.000001+00:00")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
