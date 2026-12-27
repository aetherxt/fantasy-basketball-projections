"""C09 acceptance tests: shared verified-final completion for scorecard/evaluation.

Synthetic temp-SQLite fixtures only; no production/baseline DB writes.  The
shared selection contract is ``final_resolution.resolve_grading_evidence_at`` /
``resolve_completion_for_grading`` (``c09-final-completion-grading-1``).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

from . import final_coverage as fc
from . import final_resolution as fr
from . import scorecard as sc
from . import evaluation as ev
from . import service
from . import test_final_coverage as tfc
from . import test_grading_consumers as tgc
from . import test_projections as tp
from .service import _save_appearances, connect, utc


def _dt(year, month, day, hour=12):
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def _played_p2(pts=12, **overrides):
    from .test_projections import consistent_shooting_counts
    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
        pts, fgm=5, fg3m=2, ftm=0, fga=10, fg3a=4, fta=0)
    row = {
        "game": "g1", "player": "p2", "date": "2026-12-01",
        "team": "teamB", "opponent": "teamA", "min": 24.0,
        "starter": True, "status": "played", "pts": pts, "fgm": fgm,
        "fga": fga, "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
        "oreb": 1, "dreb": 3, "ast": 2, "stl": 1, "blk": 0,
        "tov": 1, "pf": 2, "tf": 0, "ff": 0, "disciplineVerified": True,
    }
    row.update(overrides)
    return row


def _archive_row(game="g1", player="p1", team="teamA", opponent="teamB",
                 day="2026-12-01", pts=10, status="played", minutes=30.0):
    from .test_projections import consistent_shooting_counts
    row = {
        "game": game, "player": player, "date": day, "team": team,
        "opponent": opponent, "min": minutes, "status": status,
        "statusSource": "player_game_logs", "statusRaw": status,
    }
    if status == "played":
        fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
            pts, fgm=4, fg3m=1, ftm=1, fga=8, fg3a=3, fta=2)
        row.update({
            "pts": pts, "fgm": fgm, "fga": fga, "fg3m": fg3m,
            "fg3a": fg3a, "ftm": ftm, "fta": fta, "oreb": 1, "dreb": 2,
            "ast": 2, "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0,
            "ff": 0,
        })
    else:
        row.update({"pts": 0, "min": 0, "reason": "Coach's Decision"})
    fc.validate_archive_rows([row])
    return row


class C09FinalCompletionTest(unittest.TestCase):
    def _db(self, name="c09.db"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = connect(Path(tmp.name) / name)
        self.addCleanup(db.close)
        return db

    def _audit_partial_fixture(self, db):
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p2", weights={"pts": 1.0})
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            team="teamA", opponent="teamB",
            known="2026-12-02T10:00:00+00:00", pts=10)
        _save_appearances(db, [{
            "game": "g1", "player": "p2", "date": "2026-12-01",
            "team": "teamB", "opponent": "teamA", "min": 0,
            "status": "unknown", "statusSource": "player_game_logs",
        }], "2026-12-02T10:00:00+00:00")
        r1 = _archive_row(player="p1", team="teamA", opponent="teamB", pts=10)
        fc.record_archive_success(
            db, season=2027, rows=[r1], team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 2),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        _save_appearances(db, [_played_p2(12)],
                          "2026-12-03T10:00:00+00:00")
        db.commit()
        return r1

    def _full_completion_fixture(self, db, p2_pts=12, p2_known="2026-12-02T10:00:00+00:00"):
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p2", weights={"pts": 1.0})
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            team="teamA", opponent="teamB",
            known="2026-12-02T10:00:00+00:00", pts=10)
        _save_appearances(db, [_played_p2(p2_pts)], p2_known)
        rows = [
            _archive_row(player="p1", team="teamA", opponent="teamB", pts=10),
            _archive_row(player="p2", team="teamB", opponent="teamA",
                         pts=p2_pts),
        ]
        fc.record_archive_success(
            db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 2),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        return rows

    def _row_counts(self, db):
        tables = (
            "appearances", "appearance_revisions", "final_game_coverage",
            "final_player_coverage", "final_game_coverage_revisions",
            "final_player_coverage_revisions", "scorecard_records",
            "scorecard_grade_audit", "scorecard_inputs",
            "scorecard_thresholds", "scorecard_grid_evidence", "snapshots",
        )
        counts = {}
        for table in tables:
            try:
                counts[table] = db.execute(
                    f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except Exception:
                counts[table] = None
        return counts

    def test_audit_repro_completion_blocks_then_verified_completion_agrees(self):
        db = self._db("audit.db")
        r1 = self._audit_partial_fixture(db)
        cutoff = "2026-12-03T12:00:00+00:00"
        completion = fr.final_completion_at(db, "g1", "p2", cutoff)
        self.assertTrue(completion["blocksScoring"])
        self.assertEqual(completion["reason"],
                         "verified_final_missing_player_status")
        self.assertTrue(completion["verifiedFinal"])
        self.assertEqual(completion["coverageStatus"], "incomplete")
        self.assertFalse(completion["playerCoverage"]["available"])

        selection = fr.resolve_grading_evidence_at(
            db, game_ids=["g1"], player_id="p2", as_of=cutoff,
            scoring_weights={"pts": 1.0})
        self.assertFalse(selection["gradingAllowed"])
        self.assertEqual(selection["completionState"],
                         "pending_player_coverage")
        self.assertEqual(selection["reason"],
                         "verified_final_missing_player_status")
        self.assertEqual(selection["surfaceRevision"]["stateRevision"],
                         completion["stateRevision"])
        self.assertEqual(selection["surfaceRevision"]["finalRevision"],
                         completion["finalRevision"])
        self.assertEqual(selection["resultState"], "missing_final")
        self.assertEqual(selection["gradeAvailability"],
                         "pending_missing_final")
        self.assertFalse(selection["legacyAbsent"])
        p1_selection = fr.resolve_grading_evidence_at(
            db, game_ids=["g1"], player_id="p1", as_of=cutoff,
            scoring_weights={"pts": 1.0})
        self.assertTrue(p1_selection["gradingAllowed"])
        self.assertEqual(p1_selection["completionState"], "complete")
        self.assertEqual(p1_selection["authoritativeFpts"], 10.0)

        upd = sc.update_scorecard(db, "1", as_of=cutoff)
        # True execution time is recorded separately from the historical cutoff.
        self.assertEqual(upd["evaluationCutoff"], cutoff)
        self.assertEqual(upd["asOf"], cutoff)
        self.assertEqual(upd["evaluationClock"], "requested_as_of")
        self.assertTrue(upd["historicalView"])
        self.assertNotEqual(upd["recordedAt"], cutoff)
        self.assertGreater(service.ts(upd["recordedAt"]), service.ts(cutoff))
        self.assertEqual(upd["written"], 0)
        self.assertEqual(upd["completionBlocked"], 1)
        self.assertEqual(upd["completionBlockedByReason"],
                         {"verified_final_missing_player_status": 1})
        self.assertEqual(upd["pendingCompletion"], 1)
        self.assertEqual(
            upd["pendingCompletionRevisions"][0]["reason"],
            "verified_final_missing_player_status")
        self.assertEqual(
            upd["pendingCompletionRevisions"][0]["completionStateRevision"],
            completion["stateRevision"])
        self.assertEqual(
            upd["pendingCompletionRevisions"][0]["finalRevision"],
            completion["finalRevision"])
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0], 0)

        card = sc.scorecard(db, "1", as_of=cutoff)
        self.assertTrue(card["readOnly"])
        self.assertTrue(card["historicalView"])
        self.assertEqual(card["evaluationCutoff"], cutoff)
        self.assertGreater(service.ts(card["evaluationExecutedAt"]),
                           service.ts(cutoff))
        self.assertEqual(card["recordCount"], 0)
        self.assertEqual(card["pendingFinalsExcluded"], 1)
        self.assertEqual(card["nonAppearancesExcluded"], 0)
        self.assertEqual(card["completionBlocked"], 1)
        self.assertEqual(card["completionBlockedByReason"],
                         {"verified_final_missing_player_status": 1})
        blocked = card["completionBlockedRevisions"][0]
        self.assertEqual(blocked["reason"],
                         "verified_final_missing_player_status")
        self.assertEqual(blocked["verifiedCompletion"]["stateRevision"],
                         completion["stateRevision"])
        self.assertEqual(blocked["verifiedCompletion"]["finalRevision"],
                         completion["finalRevision"])
        self.assertEqual(blocked["verifiedCompletion"]["blocksScoring"], True)
        self.assertEqual(card["gradeAvailabilityCounts"]["authoritative"], 0)
        self.assertEqual(card["gradeAvailabilityCounts"]["pending_missing_final"],
                         1)
        self.assertEqual(card["nonAppearancesExcluded"], 0)

        evaluated = ev.evaluate(db, "1", threshold=22.0, as_of=cutoff)
        self.assertTrue(evaluated["readOnly"])
        self.assertTrue(evaluated["historicalView"])
        self.assertEqual(evaluated["evaluationCutoff"], cutoff)
        self.assertEqual(evaluated["models"], [])
        self.assertEqual(evaluated["pendingFinalsExcluded"], 1)
        self.assertEqual(evaluated["completionBlocked"], 1)
        self.assertEqual(evaluated["completionBlockedByReason"],
                         {"verified_final_missing_player_status": 1})
        blocked_eval = evaluated["completionBlockedRevisions"][0]
        self.assertEqual(blocked_eval["reason"],
                         "verified_final_missing_player_status")
        self.assertEqual(blocked_eval["completionStateRevision"],
                         completion["stateRevision"])
        self.assertEqual(evaluated["nonAppearancesExcluded"], 0)

        # Apply verified completion at Dec 3 12; all consumers agree on 12.0.
        rows = [
            r1,
            _archive_row(player="p2", team="teamB", opponent="teamA", pts=12),
        ]
        fc.record_archive_success(
            db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 3),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        after_cutoff = "2026-12-03T13:00:00+00:00"
        completed = fr.final_completion_at(db, "g1", "p2", after_cutoff)
        self.assertFalse(completed["blocksScoring"])
        self.assertEqual(completed["playerCoverage"]["status"], "played")
        upd2 = sc.update_scorecard(db, "1", as_of=after_cutoff)
        self.assertEqual(upd2["written"], 1)
        self.assertEqual(upd2["completionBlocked"], 0)
        self.assertEqual(upd2["pendingCompletion"], 0)
        card2 = sc.scorecard(db, "1", as_of=after_cutoff)
        self.assertEqual(card2["recordCount"], 1)
        self.assertEqual(card2["models"][0]["playedGames"], 1)
        recorded = db.execute(
            """SELECT actual_fpts, result_hash, result_known_from
               FROM scorecard_records WHERE player='p2'""").fetchone()
        self.assertEqual(recorded[0], 12.0)
        self.assertEqual(recorded[2], "2026-12-03T10:00:00+00:00")
        raw_body = db.execute(
            "SELECT body FROM appearances WHERE game='g1' AND player='p2'"
        ).fetchone()[0]
        self.assertEqual(recorded[1],
                         hashlib.sha256(bytes(raw_body)).hexdigest())
        evaluated2 = ev.evaluate(db, "1", threshold=22.0, as_of=after_cutoff)
        self.assertEqual([m["playedGames"] for m in evaluated2["models"]], [1])
        self.assertEqual(card2["models"][0]["crps"],
                         evaluated2["models"][0]["crps"])
        self.assertEqual(card2["models"][0]["medianMae"],
                         evaluated2["models"][0]["medianMae"])
        self.assertEqual(card2["gradeAvailabilityCounts"]["authoritative"], 1)
        self.assertEqual(evaluated2["gradeAvailabilityCounts"]["authoritative"], 1)

    def test_invalidated_completion_preserves_audit_retry_idempotent_and_asof(self):
        db = self._db("invalidation.db")
        self._full_completion_fixture(db, p2_pts=12)
        upd = sc.update_scorecard(db, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(upd["written"], 1)
        initial_card = sc.scorecard(db, "1", as_of="2026-12-02T13:00:00+00:00")
        initial_eval = ev.evaluate(db, "1", as_of="2026-12-02T13:00:00+00:00")
        initial_crps = initial_card["models"][0]["crps"]
        self.assertEqual(initial_eval["models"][0]["crps"], initial_crps)
        audit_rows = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit_rows, [("current", None, 12.0)])

        # Partial correction: new p2 appearance revision without completion update.
        _save_appearances(db, [_played_p2(25)],
                          "2026-12-03T10:00:00+00:00")
        db.commit()
        upd2 = sc.update_scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(upd2["written"], 0)
        self.assertEqual(upd2["completionBlocked"], 1)
        self.assertEqual(upd2["completionBlockedByReason"],
                         {"coverage_appearance_revision_mismatch": 1})
        card2 = sc.scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(card2["recordCount"], 0)
        self.assertEqual(card2["completionBlockedByReason"],
                         {"coverage_appearance_revision_mismatch": 1})
        mismatch = card2["completionBlockedRevisions"][0]["mismatch"]
        self.assertEqual(mismatch["appearanceKnownFrom"],
                         "2026-12-03T10:00:00+00:00")
        self.assertEqual(mismatch["finalKnownFrom"],
                         "2026-12-02T12:00:00+00:00")
        self.assertIsNotNone(mismatch["appearanceRevisionId"])
        self.assertIsNotNone(mismatch["stateRevision"])
        evaluated2 = ev.evaluate(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(evaluated2["models"], [])
        self.assertEqual(evaluated2["pendingFinalsExcluded"], 1)
        self.assertEqual(evaluated2["completionBlockedByReason"],
                         {"coverage_appearance_revision_mismatch": 1})
        # Prior grade preserved only as append-only audit history, not current.
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        audit_rows = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit_rows, [
            ("current", None, 12.0),
            ("removed_unknown_evidence",
             "coverage_appearance_revision_mismatch", 12.0),
        ])

        # Identical retry preserves history (no duplicate audit/state).
        retry = sc.update_scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(retry["written"], 0)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0], 2)
        self.assertEqual(sc.scorecard(
            db, "1", as_of="2026-12-03T12:00:00+00:00")["recordCount"], 0)

        # Reconciled completion at Dec 3 12 grades the corrected 25.0 value.
        rows = [
            _archive_row(player="p1", team="teamA", opponent="teamB", pts=10),
            _archive_row(player="p2", team="teamB", opponent="teamA", pts=25),
        ]
        fc.record_archive_success(
            db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 3),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        corrected = sc.update_scorecard(
            db, "1", as_of="2026-12-03T13:00:00+00:00")
        self.assertEqual(corrected["written"], 1)
        self.assertEqual(corrected["recordsUpdated"], 1)
        self.assertEqual(db.execute(
            "SELECT actual_fpts FROM scorecard_records WHERE player='p2'"
        ).fetchone()[0], 25.0)
        audit_rows = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit_rows[-1], ("current", None, 25.0))
        self.assertEqual(len(audit_rows), 3)
        # Earlier as-of read still resolves the Dec 2 appearance/completion
        # state (12.0) despite the later correction, without mutating the DB.
        counts_before = self._row_counts(db)
        historical_card = sc.scorecard(
            db, "1", as_of="2026-12-02T13:00:00+00:00")
        historical_eval = ev.evaluate(
            db, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(historical_card["recordCount"], 1)
        self.assertEqual(historical_card["models"][0]["crps"], initial_crps)
        self.assertEqual(historical_eval["models"][0]["playedGames"], 1)
        self.assertEqual(historical_eval["models"][0]["crps"], initial_crps)
        self.assertEqual(self._row_counts(db), counts_before)

        # Identical completion re-fetch at Dec 4 preserves grade history and
        # first completion availability.
        fc.record_archive_success(
            db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 4),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        completion = fr.final_completion_at(
            db, "g1", "p2", "2026-12-04T13:00:00+00:00")
        self.assertEqual(completion["finalKnownFrom"],
                         "2026-12-03T12:00:00+00:00")
        identical = sc.update_scorecard(
            db, "1", as_of="2026-12-04T13:00:00+00:00")
        self.assertEqual(identical["written"], 1)
        self.assertEqual(identical["recordsUpdated"], 0)
        self.assertEqual(identical["recordsUnchanged"], 1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0], 3)
        self.assertEqual(db.execute(
            "SELECT actual_fpts FROM scorecard_records WHERE player='p2'"
        ).fetchone()[0], 25.0)

    def test_failed_refetch_fallback_and_explicit_stale_unknown_completion(self):
        db = self._db("fallback.db")
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        games = [tfc._schedule_game("g1", "2026-12-01")]
        fc.catch_up_finals(
            db, games, _dt(2026, 12, 2),
            fetch=lambda game: tfc._payload("g1"))
        db.commit()
        self.assertEqual(sc.update_scorecard(
            db, "1", now=_dt(2026, 12, 2, 13))["written"], 1)
        initial_audit = db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0]

        # Failed later re-fetch keeps the earlier still-valid verified result.
        fc.record_game_failure(
            db, games[0], RuntimeError("network down"), _dt(2026, 12, 3),
            code="fetch_error")
        db.commit()
        raw_completion = fr.final_completion_at(
            db, "g1", "p1", "2026-12-03T12:00:00+00:00")
        self.assertFalse(raw_completion["verifiedFinal"])
        self.assertEqual(raw_completion["coverageStatus"], "failed")
        sel = fr.resolve_completion_for_grading(
            db, "g1", "p1", "2026-12-03T12:00:00+00:00")
        self.assertEqual(sel["completionState"],
                         "complete_failed_refetch_fallback")
        self.assertTrue(sel["eligibleForGrading"])
        self.assertTrue(sel["failedRefetchFallback"]["applied"])
        self.assertEqual(sel["failedRefetchFallback"]["failedAttemptChangeReason"],
                         "attempt_failed:fetch_error")
        self.assertIsNotNone(
            sel["failedRefetchFallback"]["effectiveStateRevision"])
        upd = sc.update_scorecard(db, "1", now=_dt(2026, 12, 3, 13))
        self.assertEqual(upd["written"], 1)
        self.assertEqual(upd["recordsUpdated"], 0)
        self.assertEqual(upd["recordsUnchanged"], 1)
        self.assertEqual(upd["completionBlocked"], 0)
        self.assertEqual(sc.scorecard(
            db, "1", as_of="2026-12-03T13:00:00+00:00")["recordCount"], 1)
        self.assertEqual(ev.evaluate(
            db, "1", as_of="2026-12-03T13:00:00+00:00")["models"][0]["playedGames"],
            1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
            initial_audit)

        # Explicit stale completion blocks and invalidates current grade.
        fc.mark_stale(db, ["g1"], reason="manual_recheck", now=_dt(2026, 12, 4))
        db.commit()
        stale = sc.update_scorecard(db, "1", as_of="2026-12-04T13:00:00+00:00")
        self.assertEqual(stale["written"], 0)
        self.assertEqual(stale["recordsInvalidated"], 1)
        self.assertEqual(stale["completionBlockedByReason"],
                         {"verified_final_stale": 1})
        card = sc.scorecard(db, "1", as_of="2026-12-04T13:00:00+00:00")
        self.assertEqual(card["recordCount"], 0)
        self.assertEqual(card["unavailableByReason"],
                         {"verified_final_stale": 1})
        evaluated = ev.evaluate(db, "1", as_of="2026-12-04T13:00:00+00:00")
        self.assertEqual(
            [m["playedGames"] for m in evaluated["models"]], [0])
        audit_rows = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit_rows[-1], (
            "invalidated_completion_evidence", "verified_final_stale", 10.0))
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)

        # Unknown/incomplete coverage also blocks without fabricating a grade.
        db2 = self._db("unknown.db")
        tgc.setup_scorecard_forecast(
            db2, game="g2", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db2, game="g2", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        fc.sync_schedule_coverage(
            db2, [tfc._schedule_game("g2", "2026-12-01", status=0)],
            _dt(2026, 12, 2))
        db2.commit()
        unknown_sel = fr.resolve_completion_for_grading(
            db2, "g2", "p1", "2026-12-02T13:00:00+00:00")
        self.assertFalse(unknown_sel["eligibleForGrading"])
        self.assertEqual(unknown_sel["blockKind"], "unavailable")
        self.assertIn(unknown_sel["completionState"],
                      {"incomplete", "not_final", "unverified"})
        upd2 = sc.update_scorecard(db2, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(upd2["written"], 0)
        self.assertEqual(upd2["completionBlocked"], 1)
        card2 = sc.scorecard(db2, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(card2["recordCount"], 0)
        self.assertEqual(card2["nonAppearancesExcluded"], 0)
        evaluated2 = ev.evaluate(db2, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(
            [m["playedGames"] for m in evaluated2["models"]], [0])
        self.assertEqual(db2.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        unknown_audit = db2.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit"
        ).fetchall()
        self.assertEqual(len(unknown_audit), 1)
        self.assertEqual(unknown_audit[0][0],
                         "unavailable_completion_evidence")
        self.assertEqual(unknown_audit[0][2], None)

        # Failed attempt without any earlier verified result is unavailable.
        db3 = self._db("failed-no-prior.db")
        tgc.setup_scorecard_forecast(
            db3, game="g3", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db3, game="g3", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        fc.record_game_failure(
            db3, tfc._schedule_game("g3", "2026-12-01"),
            RuntimeError("first fetch failed"), _dt(2026, 12, 2),
            code="fetch_error")
        db3.commit()
        failed_sel = fr.resolve_completion_for_grading(
            db3, "g3", "p1", "2026-12-02T13:00:00+00:00")
        self.assertEqual(failed_sel["completionState"], "failed")
        self.assertEqual(failed_sel["reason"], "verified_final_failed")
        self.assertFalse(failed_sel["eligibleForGrading"])
        self.assertEqual(sc.update_scorecard(
            db3, "1", as_of="2026-12-02T13:00:00+00:00")["written"], 0)
        self.assertEqual(sc.scorecard(
            db3, "1", as_of="2026-12-02T13:00:00+00:00")["recordCount"], 0)

    def test_late_appearance_dnp_correction_historical_readonly_and_no_zero(self):
        db = self._db("timeline.db")
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            known="2026-12-05T10:00:00+00:00", pts=10)
        # Requested cutoff before the appearance was known: never grade.
        before = sc.update_scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(before["written"], 0)
        self.assertEqual(before["pendingInputs"], 0)
        card_before = sc.scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(card_before["recordCount"], 0)
        self.assertEqual(card_before["pendingFinalsExcluded"], 1)
        self.assertEqual(card_before["nonAppearancesExcluded"], 0)
        eval_before = ev.evaluate(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(eval_before["models"], [])
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)

        # Legacy appearance-only path remains valid without a coverage row.
        legacy_sel = fr.resolve_grading_evidence_at(
            db, game_ids=["g1"], player_id="p1",
            as_of="2026-12-05T12:00:00+00:00", scoring_weights={"pts": 1.0})
        self.assertEqual(legacy_sel["completionState"], "absent_legacy")
        self.assertTrue(legacy_sel["legacyAbsent"])
        self.assertTrue(legacy_sel["legacyCoverage"])
        self.assertTrue(legacy_sel["gradingAllowed"])
        self.assertEqual(legacy_sel["authoritativeFpts"], 10.0)

        # Verified completion becomes available Dec 6 12 -> grade at Dec 6 13.
        r1 = _archive_row(
            game="g1", player="p1", team="teamA", opponent="teamB", pts=10)
        fc.record_archive_success(
            db, season=2027, rows=[r1], team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 6),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        graded = sc.update_scorecard(db, "1", as_of="2026-12-06T13:00:00+00:00")
        self.assertEqual(graded["written"], 1)
        initial_card = sc.scorecard(db, "1", as_of="2026-12-06T13:00:00+00:00")
        initial_eval = ev.evaluate(db, "1", as_of="2026-12-06T13:00:00+00:00")
        self.assertEqual(initial_card["recordCount"], 1)
        self.assertEqual(initial_eval["models"][0]["playedGames"], 1)
        initial_crps = initial_card["models"][0]["crps"]
        self.assertEqual(initial_eval["models"][0]["crps"], initial_crps)
        self.assertEqual(db.execute(
            "SELECT actual_fpts FROM scorecard_records").fetchone()[0], 10.0)

        # Verified DNP correction: never fabricated zero, prior grade retained
        # only in append-only audit history and still readable as-of Dec 6.
        applied = fc.apply_official_final(
            db, tfc._schedule_game("g1", "2026-12-01"),
            tfc._payload(
                "g1", home_players=[tfc._dnp_player("p1")],
                away_players=[tfc._played_player("p2")]),
            _dt(2026, 12, 7))
        self.assertEqual(applied["status"], "ok")
        db.commit()
        dnp_update = sc.update_scorecard(
            db, "1", as_of="2026-12-07T13:00:00+00:00")
        self.assertEqual(dnp_update["written"], 0)
        self.assertEqual(dnp_update["recordsRemoved"], 1)
        self.assertEqual(dnp_update["recordsInvalidated"], 0)
        self.assertEqual(sc.scorecard(
            db, "1", as_of="2026-12-07T13:00:00+00:00")["recordCount"], 0)
        dnp_card = sc.scorecard(db, "1", as_of="2026-12-07T13:00:00+00:00")
        self.assertEqual(dnp_card["nonAppearancesExcluded"], 1)
        self.assertEqual(dnp_card["unavailableDraws"], 0)
        dnp_eval = ev.evaluate(db, "1", as_of="2026-12-07T13:00:00+00:00")
        self.assertEqual(dnp_eval["models"], [])
        self.assertEqual(dnp_eval["nonAppearancesExcluded"], 1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        audit = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit, [
            ("current", None, 10.0),
            ("removed_nonappearance", "VERIFIED_NONAPPEARANCE", 10.0),
        ])

        # Historical as-of read remains byte/metric stable and read-only.
        counts_before = self._row_counts(db)
        historical_card = sc.scorecard(
            db, "1", as_of="2026-12-06T13:00:00+00:00")
        historical_eval = ev.evaluate(
            db, "1", as_of="2026-12-06T13:00:00+00:00")
        self.assertEqual(historical_card["recordCount"], 1)
        self.assertEqual(historical_card["models"][0]["crps"], initial_crps)
        self.assertEqual(historical_eval["models"][0]["playedGames"], 1)
        self.assertEqual(historical_eval["models"][0]["crps"], initial_crps)
        self.assertTrue(historical_card["historicalView"])
        self.assertTrue(historical_eval["historicalView"])
        self.assertEqual(historical_card["evaluationCutoff"],
                         "2026-12-06T13:00:00+00:00")
        self.assertGreater(
            service.ts(historical_card["evaluationExecutedAt"]),
            service.ts(historical_card["evaluationCutoff"]))
        self.assertEqual(self._row_counts(db), counts_before)

    def test_rescheduled_game_id_uses_canonical_completion(self):
        db = self._db("rescheduled.db")
        tp.store_test_boundaries(db)
        old_id = "0022600805"
        replacement = "0022600899"
        tp.store_schedule_test_revision(db, [
            tp.schedule_test_game(old_id, date="2026-12-11",
                                  tipoff="2026-12-11T22:00:00Z", week=8),
        ], "2026-12-01T00:00:00Z", source="nba_official_schedule")
        stamp = "2026-12-10T10:00:00+00:00"
        tp.lock_save_snapshot(db, stamp, tp.lock_snapshot(stamp, {
            "p1": [tp.lock_game(
                old_id, week=8, day="2026-12-11",
                tipoff="2026-12-11T22:00:00Z", draws=(10, 30),
                issued_at=stamp)]}, weights={"pts": 1.0}))
        tp.store_schedule_test_revision(db, [
            tp.schedule_test_game(
                replacement, date="2026-12-11",
                tipoff="2026-12-11T22:00:00Z",
                verified="2026-12-11T22:00:00Z", week=8,
                replacesGameId=old_id),
        ], "2026-12-12T00:00:00Z", source="nba_official_record")
        tp._save_appearances(db, [
            tp.lock_appearance(replacement, "2026-12-11", player="p1", pts=25)
        ], "2026-12-12T06:00:00+00:00")
        row = _archive_row(
            game=replacement, player="p1", team="teamA", opponent="teamB",
            day="2026-12-11", pts=25)
        fc.record_archive_success(
            db, season=2027, rows=[row], team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 12),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        selection = fr.resolve_grading_evidence_at(
            db, requested_game_id=old_id, resolved_game_id=replacement,
            player_id="p1", as_of="2026-12-13T01:00:00+00:00",
            scoring_weights={"pts": 1.0})
        self.assertEqual(selection["requestedGameId"], old_id)
        self.assertEqual(selection["resolvedGameId"], replacement)
        self.assertEqual(selection["matchedGameId"], replacement)
        self.assertTrue(selection["gradingAllowed"])
        self.assertEqual(selection["completionState"], "complete")
        self.assertEqual(selection["authoritativeFpts"], 25.0)
        upd = sc.update_scorecard(db, "1", now=_dt(2026, 12, 13, 1))
        self.assertEqual(upd["written"], 1)
        card = sc.scorecard(db, "1", as_of="2026-12-13T01:00:00+00:00")
        self.assertEqual(card["recordCount"], 1)
        self.assertEqual(db.execute(
            """SELECT player, game, date, week, actual_fpts
               FROM scorecard_records WHERE league='1'""").fetchall(),
            [("p1", old_id, "2026-12-11", 8, 25.0)])
        evaluated = ev.evaluate(db, "1", as_of="2026-12-13T01:00:00+00:00")
        self.assertEqual([m["playedGames"] for m in evaluated["models"]], [1])
        self.assertEqual(card["models"][0]["crps"],
                         evaluated["models"][0]["crps"])

    def test_legacy_multiple_scoring_versions_and_missing_histogram(self):
        db = self._db("versions.db")
        for issued, model_version, scoring_version in (
                ("2026-11-30T12:00:00+00:00", "m1", "s1"),
                ("2026-11-30T13:00:00+00:00", "m2", "s2")):
            snapshot = tp.lock_snapshot(issued, {"p1": [tp.lock_game(
                "g1", week=8, day="2026-12-01",
                tipoff="2026-12-01T12:00:00+00:00", draws=(10, 30),
                issued_at=issued)]}, weights={"pts": 1.0},
                model=model_version, scoring=scoring_version)
            tp.lock_save_snapshot(db, issued, snapshot)
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        upd = sc.update_scorecard(db, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(upd["written"], 2)
        card = sc.scorecard(db, "1", as_of="2026-12-02T13:00:00+00:00")
        evaluated = ev.evaluate(db, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(card["recordCount"], 2)
        self.assertEqual(
            sorted((m["scoringVersion"], m["modelVersion"],
                    m["playedGames"]) for m in evaluated["models"]),
            [("s1", "m1", 1), ("s2", "m2", 1)])
        card_crps = {m["scoringVersion"]: m["crps"] for m in card["models"]}
        eval_crps = {m["scoringVersion"]: m["crps"]
                     for m in evaluated["models"]}
        self.assertEqual(card_crps, eval_crps)
        raw_body = db.execute(
            "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
        ).fetchone()[0]
        expected_hash = hashlib.sha256(bytes(raw_body)).hexdigest()
        rows = db.execute(
            """SELECT scoring_version, model_version, actual_fpts, result_hash
               FROM scorecard_records ORDER BY scoring_version""").fetchall()
        self.assertEqual(rows, [
            ("s1", "m1", 10.0, expected_hash),
            ("s2", "m2", 10.0, expected_hash),
        ])

        # Verified completion + missing compact histogram is unavailable with
        # prior history retained, never regraded from a guessed value.
        db2 = self._db("missing-histogram.db")
        tgc.setup_scorecard_forecast(
            db2, game="g1", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db2, game="g1", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        fc.catch_up_finals(
            db2, [tfc._schedule_game("g1", "2026-12-01")], _dt(2026, 12, 2),
            fetch=lambda game: tfc._payload("g1"))
        db2.commit()
        self.assertEqual(sc.update_scorecard(
            db2, "1", as_of="2026-12-02T13:00:00+00:00")["written"], 1)
        db2.execute("UPDATE scorecard_inputs SET draws=?", (b"not-a-draw-blob",))
        db2.execute("DELETE FROM scorecard_distribution_evidence")
        db2.execute("DELETE FROM snapshots")
        db2.commit()
        refreshed = sc.update_scorecard(
            db2, "1", as_of="2026-12-03T13:00:00+00:00")
        self.assertEqual(refreshed["written"], 0)
        self.assertEqual(refreshed["recordsInvalidated"], 1)
        self.assertEqual(refreshed["unavailableByReason"],
                         {"DISTRIBUTION_EVIDENCE_MISSING": 1})
        self.assertEqual(sc.scorecard(
            db2, "1", as_of="2026-12-03T13:00:00+00:00")["recordCount"], 0)
        evaluated2 = ev.evaluate(db2, "1", as_of="2026-12-03T13:00:00+00:00")
        self.assertEqual(
            [m["playedGames"] for m in evaluated2["models"]], [0])
        audit = db2.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit[-1], (
            "invalidated_evidence_missing",
            "DISTRIBUTION_EVIDENCE_MISSING", 10.0))
        self.assertEqual(db2.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)

    def test_threshold_grid_completion_gating_and_retention_protection(self):
        # Legacy history grid includes all four earlier played appearances.
        base = self._db("grid-legacy.db")
        history = [
            dict(tp.game_row("2026-11-29", pts=pts),
                 player=f"h{index}", game=f"h{index}")
            for index, pts in enumerate((10, 20, 30, 40))
        ]
        _save_appearances(base, history, "2026-11-29T12:00:00+00:00")
        tgc.setup_scorecard_forecast(
            base, game="g1", player="p1", weights={"pts": 1.0},
            issued="2026-12-01T12:00:00+00:00",
            tipoff="2026-12-02T12:00:00+00:00")
        _save_appearances(base, [dict(tp.game_row("2026-12-01", pts=25),
                                      player="p1", game="g1")],
                          "2026-12-02T12:00:00+00:00")
        base.commit()
        sc.update_scorecard(base, "1", as_of="2026-12-02T13:00:00+00:00")
        legacy_grid = sc.scorecard(
            base, "1", as_of="2026-12-02T13:00:00+00:00")["thresholds"][0]
        self.assertEqual(legacy_grid["basis"], "historical_quantiles")
        self.assertEqual(
            legacy_grid["scores"],
            sc.score_thresholds([10.0, 20.0, 30.0, 40.0], sc.GRID_QUANTILES))

        # Same history, but h3's game coverage is explicitly unverified
        # (unknown/non-final) before the forecast origin cutoff: its 40-point
        # legacy appearance must not choose the frozen threshold grid.
        gated = self._db("grid-gated.db")
        _save_appearances(gated, history, "2026-11-29T12:00:00+00:00")
        tgc.setup_scorecard_forecast(
            gated, game="g1", player="p1", weights={"pts": 1.0},
            issued="2026-12-01T12:00:00+00:00",
            tipoff="2026-12-02T12:00:00+00:00")
        _save_appearances(gated, [dict(tp.game_row("2026-12-01", pts=25),
                                       player="p1", game="g1")],
                          "2026-12-02T12:00:00+00:00")
        fc.sync_schedule_coverage(
            gated, [tfc._schedule_game("h3", "2026-11-29", status=0)],
            _dt(2026, 11, 30))
        gated.commit()
        sc.update_scorecard(gated, "1", as_of="2026-12-02T13:00:00+00:00")
        gated_grid = sc.scorecard(
            gated, "1", as_of="2026-12-02T13:00:00+00:00")["thresholds"][0]
        self.assertEqual(gated_grid["basis"], "historical_quantiles")
        self.assertEqual(gated_grid["basedThrough"], "2026-11-29")
        self.assertEqual(
            gated_grid["scores"],
            sc.score_thresholds([10.0, 20.0, 30.0], sc.GRID_QUANTILES))
        self.assertNotEqual(gated_grid["scores"], legacy_grid["scores"])
        # A later non-final coverage state after the cutoff does not leak
        # backwards into an earlier historical grid cutoff.
        base_counts = self._row_counts(base)
        historical = sc.scorecard(
            base, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(historical["thresholds"][0]["scores"],
                         legacy_grid["scores"])
        self.assertEqual(self._row_counts(base), base_counts)

        # Retention protects draws while final completion blocks scoring.
        partial = self._db("retention-pending.db")
        self._audit_partial_fixture(partial)
        self.assertEqual(sc.update_scorecard(
            partial, "1", as_of="2026-12-03T12:00:00+00:00")["written"], 0)
        from . import retention
        maintenance = retention.run_maintenance(
            partial, retention_days=7, now="2026-12-20T00:00:00+00:00",
            league="1", roster="7")
        self.assertEqual(maintenance["expiredInputs"], 0)
        self.assertEqual(maintenance["pendingInputsProtected"], 1)
        self.assertEqual(maintenance["unknownEvidenceInputsProtected"], 0)
        self.assertEqual(partial.execute(
            "SELECT COUNT(*) FROM scorecard_inputs WHERE draws_expired_at IS NOT NULL"
        ).fetchone()[0], 0)
        self.assertIsNotNone(partial.execute(
            "SELECT draws FROM scorecard_inputs").fetchone()[0])

    def test_cli_api_as_of_and_ordinary_consumers(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "cli-api.db"
        db = connect(path)
        try:
            self._audit_partial_fixture(db)
            cutoff = "2026-12-03T12:00:00+00:00"
            root = Path(__file__).resolve().parent.parent

            def run_cli(*args):
                proc = subprocess.run(
                    [sys.executable, "-B", "-m", "fantasy_projections",
                     "--db", str(path), *args],
                    cwd=str(root), capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(proc.stdout)

            cli_card = run_cli("scorecard", "--league", "1", "--as-of", cutoff)
            self.assertEqual(cli_card["recordCount"], 0)
            self.assertEqual(cli_card["completionBlockedByReason"],
                             {"verified_final_missing_player_status": 1})
            self.assertEqual(cli_card["evaluationCutoff"], cutoff)
            cli_eval = run_cli("evaluate", "--league", "1", "--as-of", cutoff)
            self.assertEqual(cli_eval["models"], [])
            self.assertEqual(cli_eval["completionBlockedByReason"],
                             {"verified_final_missing_player_status": 1})

            import importlib
            cli_main = importlib.import_module("fantasy_projections.__main__")
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0), cli_main.handler(str(path)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

            def get_json(url):
                connection = http.client.HTTPConnection(
                    "127.0.0.1", server.server_port)
                try:
                    connection.request("GET", url)
                    response = connection.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    connection.close()

            from urllib.parse import quote
            status, api_card = get_json(
                "/api/v1/leagues/1/scorecard?asOf=" + quote(cutoff))
            self.assertEqual(status, 200)
            self.assertEqual(api_card["recordCount"], 0)
            self.assertEqual(api_card["completionBlockedByReason"],
                             {"verified_final_missing_player_status": 1})
            status, api_eval = get_json(
                "/api/v1/leagues/1/evaluation?asOf=" + quote(cutoff))
            self.assertEqual(status, 200)
            self.assertEqual(api_eval["models"], [])
            self.assertEqual(api_eval["completionBlockedByReason"],
                             {"verified_final_missing_player_status": 1})
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
