"""D32 acceptance tests: preserve current source observations on rejected
historical official-final attempts.

Synthetic temp-SQLite fixtures only; no production/baseline DB writes.
"""
from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import final_coverage as fc
from . import final_resolution as fr
from . import revision_store
from . import scorecard as sc
from . import service
from . import test_final_coverage as tfc
from . import test_grading_consumers as tgc


def _dt(day, hour=12, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc)


def _observation_details(observation):
    raw = observation.get("details")
    if not raw:
        return {}
    return json.loads(raw) if isinstance(raw, str) else dict(raw)


def _valid_played(pid, **stats_overrides):
    """A D31-compatible regulation player line (48 minutes, starter)."""
    stats = {"minutes": "PT48M"}
    stats.update(stats_overrides)
    return tfc._played_player(pid, **stats)


def _valid_payload(game_id="g1", p1_stats=None):
    """Two-team regulation box whose per-team minutes sum to 240."""
    home = [_valid_played("p1", **(p1_stats or {}))] + [
        _valid_played(f"h{i}") for i in range(2, 6)]
    away = [_valid_played(f"a{i}") for i in range(1, 6)]
    return tfc._payload(
        game_id, home_players=home, away_players=away)


class D32ObservationChronologyTest(unittest.TestCase):
    def _db(self, name="d32.db"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = service.connect(Path(tmp.name) / name)
        self.addCleanup(db.close)
        return db

    def _apply_dec4_final(self, db, game_id="g1"):
        tfc._seed_appearance(
            db, game=game_id, known="2026-12-02T10:00:00+00:00")
        game = tfc._schedule_game(game_id, "2026-12-01")
        applied = fc.apply_official_final(
            db, game, _valid_payload(game_id), _dt(4))
        self.assertEqual(applied["status"], "ok")
        return game, applied

    def test_dec2_timeout_after_dec4_success_preserves_current_and_audits_rejection(self):
        db = self._db("historical-timeout.db")
        game, applied = self._apply_dec4_final(db)
        revision = applied["sourceRevision"]
        payload_hash = applied["payloadHash"]
        cov_before = dict(fc.load_coverage(db, "g1"))
        backlog_before = dict(fc.load_backlog(db, "g1"))

        result = fc.record_game_failure(
            db, game, TimeoutError("timeout"), _dt(2), code="fetch_error")
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["stateConflict"])
        self.assertTrue(result["rejected"])
        self.assertFalse(result["idempotent"])
        self.assertTrue(result["observationUpdated"])
        self.assertEqual(result["conflictReason"],
                         "final_coverage_out_of_order_observation")
        self.assertEqual(result["currentObservationStatus"], "ok")
        self.assertEqual(result["currentObservedAt"], _dt(4).isoformat())

        # Current coverage, backlog and complete partitions stay aligned.
        cov = fc.load_coverage(db, "g1")
        for key in ("coverage_status", "verified_final", "final_revision",
                    "final_known_from", "final_observed_at",
                    "final_payload_hash", "stale", "stale_reason",
                    "required_players", "available_players",
                    "missing_players", "unresolved_reasons"):
            self.assertEqual(cov[key], cov_before[key], key)
        self.assertEqual(cov["coverage_status"], "complete")
        self.assertEqual(cov["verified_final"], 1)
        backlog = fc.load_backlog(db, "g1")
        self.assertEqual(backlog, backlog_before)
        self.assertEqual(backlog["state"], "resolved")
        history = fc.coverage_history(db, game="g1")["game"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["available_from"], _dt(4).isoformat())
        self.assertEqual(history[0]["verified_final"], 1)

        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["observation_state"], "available")
        self.assertEqual(obs["observed_at"], _dt(4).isoformat())
        self.assertEqual(obs["known_from"], _dt(4).isoformat())
        self.assertEqual(obs["available_at"], _dt(4).isoformat())
        self.assertEqual(json.loads(obs["required_partitions"]),
                         ["box", "status_roster"])
        self.assertEqual(json.loads(obs["available_partitions"]),
                         ["box", "status_roster"])
        self.assertEqual(json.loads(obs["missing_partitions"]), [])
        self.assertEqual(obs["last_success_revision"], revision)
        self.assertEqual(obs["last_success_payload_hash"], payload_hash)
        self.assertEqual(obs["last_success_known_from"], _dt(4).isoformat())
        self.assertEqual(obs["last_success_at"], _dt(4).isoformat())
        self.assertIsNone(obs["error"])
        self.assertEqual(obs["attempts"], 1)

        # The older rejected attempt is separately inspectable with its reason.
        rejected = _observation_details(obs)["rejectedAttempts"]
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry["status"], "failed")
        self.assertEqual(entry["observedAt"], _dt(2).isoformat())
        self.assertEqual(entry["currentObservedAt"], _dt(4).isoformat())
        self.assertEqual(entry["currentStatus"], "ok")
        self.assertEqual(entry["error"], "timeout")
        self.assertEqual(entry["errorCode"], "fetch_error")
        self.assertEqual(entry["disposition"], "reject_out_of_order")
        self.assertEqual(entry["reason"], "observation_out_of_order")
        self.assertEqual(entry["conflictReason"],
                         "final_coverage_out_of_order_observation")
        self.assertEqual(entry["coverageConflict"],
                         "final_coverage_out_of_order_observation")
        self.assertEqual(entry["missingPartitions"],
                         ["box", "status_roster"])
        self.assertEqual(entry["availablePartitions"], [])
        self.assertEqual(entry["source"], "nba_final_box")
        self.assertTrue(entry["attemptKey"])

        # Coverage conflict audit retains the out-of-order rejection reason.
        conflicts = db.execute(
            "SELECT kind, game, available_from, detail "
            "FROM final_coverage_conflicts").fetchall()
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0][0], "game")
        self.assertEqual(conflicts[0][1], "g1")
        self.assertEqual(conflicts[0][2], _dt(2).isoformat())
        self.assertIn("out-of-order", conflicts[0][3])

        # C09 grading remains eligible for the retained verified final.
        selection = fr.resolve_completion_for_grading(
            db, "g1", "p1", _dt(5).isoformat())
        self.assertTrue(selection["eligibleForGrading"])
        self.assertEqual(selection["completionState"], "complete")
        self.assertEqual(selection["surfaceRevision"]["finalRevision"],
                         revision)
        resolved = fc.resolve_game_coverage_at(
            db, "g1", _dt(5).isoformat())
        self.assertTrue(resolved["verifiedFinal"])
        self.assertEqual(resolved["finalRevision"], revision)

        # Exact repeated historical timeout is idempotent.
        repeat = fc.record_game_failure(
            db, game, TimeoutError("timeout"), _dt(2), code="fetch_error")
        self.assertTrue(repeat["rejected"])
        self.assertTrue(repeat["idempotent"])
        self.assertFalse(repeat["observationUpdated"])
        self.assertEqual(repeat["conflictReason"],
                         "final_coverage_out_of_order_observation")
        obs_repeat = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs_repeat["attempts"], 1)
        self.assertEqual(obs_repeat["observed_at"], _dt(4).isoformat())
        self.assertEqual(len(_observation_details(
            obs_repeat)["rejectedAttempts"]), 1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM final_coverage_conflicts").fetchone()[0],
            1)
        self.assertEqual(fc.load_coverage(db, "g1")["final_revision"],
                         revision)
        self.assertEqual(fc.load_backlog(db, "g1"), backlog_before)

        # Audit outputs project the current success and list the rejected
        # attempt separately (never as a current failure).
        audit_game = service.final_coverage_audit(db, game="g1")
        game_obs = audit_game["observations"][0]
        self.assertEqual(game_obs["status"], "ok")
        self.assertEqual(len(game_obs["rejectedAttempts"]), 1)
        self.assertEqual(game_obs["rejectedAttempts"][0]["observedAt"],
                         _dt(2).isoformat())
        summary = service.final_coverage_audit(db)
        self.assertEqual(summary["observations"]["byStatus"], {"ok": 1})
        self.assertEqual(summary["observations"]["failed"], [])
        self.assertEqual(
            summary["observations"]["rejectedAttemptsTotal"], 1)
        self.assertEqual(
            summary["observations"]["rejectedAttempts"][0]["unitId"],
            "nba_final:g1")
        self.assertEqual(
            summary["observations"]["units"][0]["missingPartitions"], [])
        self.assertEqual(
            len(summary["observations"]["units"][0]["rejectedAttempts"]), 1)

    def test_same_timestamp_failure_conflict_preserves_success_and_is_idempotent(self):
        db = self._db("same-time.db")
        game, applied = self._apply_dec4_final(db)
        cov_before = dict(fc.load_coverage(db, "g1"))
        backlog_before = dict(fc.load_backlog(db, "g1"))

        # Offset spelling represents the same canonical Dec 4 12:00 UTC instant.
        result = fc.record_game_failure(
            db, game, TimeoutError("timeout"),
            "2026-12-04T07:00:00-05:00", code="fetch_error")
        self.assertTrue(result["stateConflict"])
        self.assertTrue(result["rejected"])
        self.assertFalse(result["idempotent"])
        self.assertEqual(result["conflictReason"],
                         "final_coverage_same_timestamp_conflict")
        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["observed_at"], _dt(4).isoformat())
        self.assertEqual(obs["attempts"], 1)
        rejected = _observation_details(obs)["rejectedAttempts"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["disposition"],
                         "reject_same_timestamp_conflict")
        self.assertEqual(rejected[0]["reason"],
                         "observation_same_timestamp_conflict")
        self.assertEqual(rejected[0]["conflictReason"],
                         "final_coverage_same_timestamp_conflict")
        self.assertEqual(rejected[0]["currentStatus"], "ok")
        self.assertEqual(fc.load_coverage(db, "g1"),
                         cov_before)
        self.assertEqual(fc.load_backlog(db, "g1"), backlog_before)
        conflicts = db.execute(
            "SELECT kind, game, available_from, detail "
            "FROM final_coverage_conflicts").fetchall()
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0][2], _dt(4).isoformat())
        self.assertIn("same availability timestamp", conflicts[0][3])

        repeat = fc.record_game_failure(
            db, game, TimeoutError("timeout"),
            "2026-12-04T07:00:00-05:00", code="fetch_error")
        self.assertTrue(repeat["idempotent"])
        self.assertFalse(repeat["observationUpdated"])
        self.assertEqual(len(_observation_details(
            fc.load_observation(db, "nba_final:g1"))["rejectedAttempts"]), 1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM final_coverage_conflicts").fetchone()[0], 1)

    def test_retry_success_replaces_same_time_failure_and_identical_failure_is_idempotent(self):
        db = self._db("retry-same.db")
        game = tfc._schedule_game("g1", "2026-12-01")
        first = fc.record_game_failure(
            db, game, TimeoutError("first timeout"), _dt(2),
            code="fetch_error")
        self.assertFalse(first["stateConflict"])
        self.assertFalse(first["rejected"])
        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "failed")
        self.assertEqual(obs["attempts"], 1)
        self.assertEqual(fc.load_backlog(db, "g1")["attempts"], 1)

        # Same-instant identical failure retry changes nothing.
        same = fc.record_game_failure(
            db, game, TimeoutError("first timeout"), _dt(2),
            code="fetch_error")
        self.assertTrue(same["idempotent"])
        self.assertFalse(same["rejected"])
        self.assertFalse(same["observationUpdated"])
        self.assertEqual(fc.load_observation(db, "nba_final:g1")["attempts"], 1)
        self.assertEqual(fc.load_backlog(db, "g1")["attempts"], 1)

        # Different same-instant failure is an explicit conflict; the existing
        # current failure remains current and the conflicting attempt is kept.
        other = fc.record_game_failure(
            db, game, TimeoutError("other timeout"), _dt(2),
            code="fetch_error")
        self.assertTrue(other["rejected"])
        self.assertFalse(other["idempotent"])
        self.assertEqual(other["conflictReason"],
                         "observation_same_timestamp_conflict")
        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "failed")
        self.assertEqual(obs["error"], "first timeout")
        self.assertEqual(obs["attempts"], 1)
        rejected = _observation_details(obs)["rejectedAttempts"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["error"], "other timeout")
        self.assertEqual(fc.load_backlog(db, "g1")["attempts"], 1)

        # A successful retry at the same instant supersedes the placeholder
        # failure, observes its own attempt and preserves the rejection audit.
        applied = fc.apply_official_final(
            db, game, _valid_payload("g1"), _dt(2))
        self.assertEqual(applied["status"], "ok")
        self.assertTrue(applied["stateChanged"])
        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["observation_state"], "available")
        self.assertEqual(obs["observed_at"], _dt(2).isoformat())
        self.assertEqual(obs["attempts"], 2)
        self.assertIsNone(obs["error"])
        self.assertEqual(json.loads(obs["missing_partitions"]), [])
        self.assertEqual(json.loads(obs["available_partitions"]),
                         ["box", "status_roster"])
        self.assertEqual(obs["last_success_revision"],
                         applied["sourceRevision"])
        self.assertEqual(len(_observation_details(obs)["rejectedAttempts"]), 1)
        cov = fc.load_coverage(db, "g1")
        self.assertEqual(cov["coverage_status"], "complete")
        self.assertEqual(cov["verified_final"], 1)
        self.assertEqual(fc.load_backlog(db, "g1")["state"], "resolved")

    def test_later_failure_reopens_backlog_keeps_prior_grade_eligible_and_retry_restores(self):
        db = self._db("later.db")
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p1", weights={"pts": 1.0})
        game, applied = self._apply_dec4_final(db)
        revision = applied["sourceRevision"]
        db.commit()
        initial = sc.update_scorecard(db, "1", now=_dt(4, 13))
        self.assertEqual(initial["written"], 1)
        audit_before = db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0]

        later = fc.record_game_failure(
            db, game, TimeoutError("later timeout"), _dt(5), code="fetch_error")
        self.assertFalse(later["stateConflict"])
        self.assertFalse(later["rejected"])
        self.assertFalse(later["idempotent"])
        self.assertTrue(later["observationUpdated"])
        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "failed")
        self.assertEqual(obs["observed_at"], _dt(5).isoformat())
        self.assertEqual(obs["attempts"], 2)
        self.assertEqual(obs["error"], "later timeout")
        self.assertEqual(json.loads(obs["available_partitions"]), [])
        self.assertEqual(json.loads(obs["missing_partitions"]),
                         ["box", "status_roster"])
        self.assertEqual(obs["known_from"], _dt(4).isoformat())
        self.assertEqual(obs["available_at"], _dt(4).isoformat())
        self.assertEqual(obs["last_success_revision"], revision)
        self.assertEqual(obs["last_success_at"], _dt(4).isoformat())
        cov = fc.load_coverage(db, "g1")
        self.assertEqual(cov["coverage_status"], "failed")
        self.assertEqual(cov["verified_final"], 0)
        self.assertEqual(cov["stale"], 1)
        self.assertEqual(cov["stale_reason"], "previous_attempt_failed")
        backlog = fc.load_backlog(db, "g1")
        self.assertEqual(backlog["state"], "pending")
        self.assertEqual(backlog["attempts"], 1)
        self.assertEqual(backlog["reason"], "fetch_error")
        summary = fc.audit(db)
        self.assertEqual(summary["observations"]["byStatus"], {"failed": 1})
        self.assertEqual(len(summary["observations"]["failed"]), 1)
        self.assertEqual(
            summary["observations"]["failed"][0]["lastSuccessRevision"],
            revision)

        # An even older failure stays audited without rewinding the current
        # later failure or changing the pending backlog attempt count.
        older = fc.record_game_failure(
            db, game, TimeoutError("dec3 timeout"), _dt(3),
            code="fetch_error")
        self.assertTrue(older["rejected"])
        self.assertFalse(older["idempotent"])
        self.assertEqual(older["conflictReason"],
                         "final_coverage_out_of_order_observation")
        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "failed")
        self.assertEqual(obs["observed_at"], _dt(5).isoformat())
        self.assertEqual(obs["error"], "later timeout")
        self.assertEqual(obs["attempts"], 2)
        older_rejected = _observation_details(obs)["rejectedAttempts"]
        self.assertEqual(len(older_rejected), 1)
        self.assertEqual(older_rejected[0]["observedAt"], _dt(3).isoformat())
        self.assertEqual(older_rejected[0]["error"], "dec3 timeout")
        self.assertEqual(fc.load_backlog(db, "g1")["attempts"], 1)
        self.assertEqual(fc.load_backlog(db, "g1")["last_error"],
                         "later timeout")

        # C09 failed-refetch fallback keeps the prior verified grade eligible.
        selection = fr.resolve_completion_for_grading(
            db, "g1", "p1", _dt(5, 13).isoformat())
        self.assertEqual(selection["completionState"],
                         "complete_failed_refetch_fallback")
        self.assertTrue(selection["eligibleForGrading"])
        self.assertTrue(selection["failedRefetchFallback"]["applied"])
        self.assertEqual(
            selection["failedRefetchFallback"]["effectiveFinalRevision"],
            revision)
        update = sc.update_scorecard(db, "1", now=_dt(5, 13))
        self.assertEqual(update["written"], 1)
        self.assertEqual(update["recordsUnchanged"], 1)
        self.assertEqual(update["completionBlocked"], 0)
        self.assertEqual(sc.scorecard(
            db, "1", as_of=_dt(5, 13).isoformat())["recordCount"], 1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
            audit_before)

        # Successful retry at Dec 6 restores current observation/partitions and
        # resolves the retry backlog; the failure stays in coverage history.
        retry = fc.catch_up_finals(
            db, [game], _dt(6),
            fetch=lambda scheduled: _valid_payload("g1"),
            batch_limit=1)
        self.assertEqual(retry["status"], "ok")
        self.assertEqual(retry["pendingAfter"], 0)
        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["observed_at"], _dt(6).isoformat())
        self.assertIsNone(obs["error"])
        self.assertEqual(obs["attempts"], 3)
        self.assertEqual(json.loads(obs["available_partitions"]),
                         ["box", "status_roster"])
        self.assertEqual(json.loads(obs["missing_partitions"]), [])
        self.assertEqual(obs["known_from"], _dt(4).isoformat())
        self.assertEqual(obs["last_success_revision"], revision)
        self.assertEqual(obs["last_success_at"], _dt(6).isoformat())
        retry_rejected = _observation_details(obs)["rejectedAttempts"]
        self.assertEqual([item["observedAt"] for item in retry_rejected],
                         [_dt(3).isoformat()])
        cov = fc.load_coverage(db, "g1")
        self.assertEqual(cov["coverage_status"], "complete")
        self.assertEqual(cov["verified_final"], 1)
        self.assertEqual(cov["stale"], 0)
        self.assertEqual(fc.load_backlog(db, "g1")["state"], "resolved")
        history = fc.coverage_history(db, game="g1")["game"]
        self.assertEqual([row["available_from"] for row in history],
                         [_dt(4).isoformat(), _dt(5).isoformat(),
                          _dt(6).isoformat()])
        self.assertEqual([row["verified_final"] for row in history],
                         [1, 0, 1])
        after = fr.resolve_completion_for_grading(
            db, "g1", "p1", _dt(6, 13).isoformat())
        self.assertEqual(after["completionState"], "complete")
        self.assertTrue(after["eligibleForGrading"])

    def test_out_of_order_changed_payload_control_preserves_box_and_revision(self):
        db = self._db("backdated-payload.db")
        game, applied = self._apply_dec4_final(db)
        revision = applied["sourceRevision"]
        changed = _valid_payload(
            "g1", p1_stats={"points": 12, "fgm": 5, "fga": 8, "fg3m": 1,
                            "fg3a": 3, "ftm": 1, "fta": 2})
        with self.assertRaises(revision_store.BackdatedRevisionError):
            fc.apply_official_final(db, game, changed, _dt(2))
        cov = fc.load_coverage(db, "g1")
        self.assertEqual(cov["coverage_status"], "complete")
        self.assertEqual(cov["verified_final"], 1)
        self.assertEqual(cov["final_revision"], revision)
        self.assertEqual(cov["final_known_from"], _dt(4).isoformat())
        obs = fc.load_observation(db, "nba_final:g1")
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["observed_at"], _dt(4).isoformat())
        self.assertEqual(obs["attempts"], 1)
        self.assertEqual(_observation_details(obs).get("rejectedAttempts"), None)
        current = revision_store.appearance_rows_at(
            db, _dt(5).isoformat(), player="p1")[0]
        self.assertEqual(current["pts"], 10)
        self.assertEqual(len(fc.coverage_history(db, game="g1")["game"]), 1)

    def test_audit_cli_and_service_projection_orders_rejected_attempts(self):
        db = self._db("audit.db")
        path = Path(db.execute("PRAGMA database_list").fetchone()[2])
        game, applied = self._apply_dec4_final(db)
        # Reject Dec 3 then Dec 2 out-of-order failures; audit lists them in
        # canonical chronological order without changing current success.
        fc.record_game_failure(
            db, game, TimeoutError("dec3 timeout"), _dt(3), code="fetch_error")
        fc.record_game_failure(
            db, game, TimeoutError("dec2 timeout"), _dt(2), code="fetch_error")
        summary = service.final_coverage_audit(db)
        self.assertEqual(summary["observations"]["byStatus"], {"ok": 1})
        self.assertEqual(summary["observations"]["failed"], [])
        rejected = summary["observations"]["rejectedAttempts"]
        self.assertEqual([item["observedAt"] for item in rejected],
                         [_dt(2).isoformat(), _dt(3).isoformat()])
        self.assertEqual([item["error"] for item in rejected],
                         ["dec2 timeout", "dec3 timeout"])
        self.assertTrue(all(
            item["conflictReason"]
            == "final_coverage_out_of_order_observation"
            for item in rejected))
        self.assertEqual(
            summary["observations"]["units"][0]["observedAt"],
            _dt(4).isoformat())
        self.assertEqual(summary["observations"]["units"][0]["attempts"], 1)
        db.commit()
        db.close()

        cli_main = __import__(
            "fantasy_projections.__main__", fromlist=["cli"])
        import sys
        with mock.patch.object(sys, "argv", [
                "fantasy_projections", "--db", str(path),
                "final-coverage-audit", "--game", "g1"]):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                cli_main.cli()
            payload = json.loads(buffer.getvalue())
        obs = payload["observations"][0]
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["observed_at"], _dt(4).isoformat())
        self.assertEqual(
            [item["observedAt"] for item in obs["rejectedAttempts"]],
            [_dt(2).isoformat(), _dt(3).isoformat()])
        self.assertEqual(payload["coverage"]["coverage_status"], "complete")
        self.assertEqual(payload["backlog"]["state"], "resolved")


if __name__ == "__main__":
    unittest.main()
