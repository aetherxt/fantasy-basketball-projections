"""Regression tests for publication and source timing."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import hashlib
import io
import json
import os
import subprocess
import sys
import unittest

from . import final_coverage as fc
from . import final_resolution
from . import form_replay as fr
from . import lock_in
from . import lock_in_migrations
from . import prospective_sample
from . import revision_store
from . import scorecard as sc
from . import service
from . import test_final_coverage as tfc
from . import test_grading_consumers as tgc
from .service import connect
from .service import pack
from .test_lock_in_evidence import DECISION_AT
from .test_lock_in_evidence import GAME
from .test_lock_in_evidence import ROOT
from .test_lock_in_evidence import STAMP
from .test_lock_in_evidence import TIPOFF
from .test_lock_in_evidence import evidence_payload
from .test_lock_in_evidence import game_row
from .test_lock_in_evidence import provider_export
from .test_lock_in_evidence import record_decision
from .test_lock_in_evidence import standard_snapshot
from .test_lock_in_evidence import verified_evidence_payload


# Observation chronology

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
        selection = final_resolution.resolve_completion_for_grading(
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
        selection = final_resolution.resolve_completion_for_grading(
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
        after = final_resolution.resolve_completion_for_grading(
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


# Source verification

REQUIRED_DISPOSITION_KEYS = (
    "structurallyValid", "independentVerified", "sourceRecordId", "captureId",
    "artifactDigest", "publishedAt", "observedAt", "verifiedAt", "method",
    "blockers", "fixtureOnly",
)


class C03SourceVerificationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "c03.db"
        self.db = connect(self.db_path)
        standard_snapshot(self.db)

    def tearDown(self):
        self.db.close()
        self._tmp.cleanup()

    def _captured_fixture_record(self, source_id="capture-fixture-1", *,
                                 captured_at="2026-12-10T12:03:00+00:00",
                                 export_overrides=None, include_artifact=False,
                                 provider_published_at=None,
                                 provider_authenticated=False):
        registry = self.tmp / f"registry-{source_id}"
        payload = verified_evidence_payload(
            sourceEvidenceId=source_id, detail=None)
        export = payload["artifact"]
        if export_overrides:
            export.update(export_overrides)
        manifest = lock_in.capture_evidence_artifact(
            registry, capture_id=source_id, content=export,
            source=payload["source"], source_record_id=source_id,
            provider="sleeper", captured_at=captured_at,
            provider_published_at=provider_published_at,
            provider_published_at_authenticated=provider_authenticated,
            provider_proof={"fixture": True} if provider_authenticated else None,
            fixture_only=True)
        record = {key: value for key, value in payload.items()
                  if key != "artifact"}
        record["captureId"] = source_id
        if include_artifact:
            record["artifact"] = export
        return registry, record, manifest, payload

    # -- Audit reproduction and primary trust boundary ----------------------

    def test_fabricated_inline_export_reproduction_not_authoritative(self):
        payload = verified_evidence_payload(
            sourceEvidenceId="fabricated-inline-export", detail=None)
        imported = lock_in.import_evidence(
            self.db, payload, now="2026-12-20T12:05:00+00:00")
        disposition = imported["verificationDisposition"]
        for key in REQUIRED_DISPOSITION_KEYS:
            self.assertIn(key, disposition)
        self.assertTrue(disposition["structurallyValid"])
        self.assertFalse(disposition["independentVerified"])
        self.assertEqual(disposition["sourceRecordId"],
                         "fabricated-inline-export")
        self.assertIsNone(disposition["captureId"])
        self.assertRegex(disposition["artifactDigest"], r"^[0-9a-f]{64}$")
        self.assertIsNone(disposition["publishedAt"])
        self.assertIsNone(disposition["observedAt"])
        self.assertIsNone(disposition["verifiedAt"])
        self.assertEqual(disposition["method"],
                         "inline_export_structural_only")
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      disposition["blockers"])
        self.assertIn("UNVERIFIED_INLINE_EXPORT", disposition["blockers"])
        self.assertIn("PROVIDER_TIMESTAMP_UNVERIFIED",
                      disposition["blockers"])
        self.assertFalse(disposition["fixtureOnly"])
        self.assertFalse(imported["verified"])
        self.assertEqual(imported["verificationStatus"],
                         "self_reported_unverified")
        self.assertTrue(imported["structurallyValid"])
        self.assertFalse(imported["independentVerified"])
        self.assertIsNone(imported["verifiedAt"])
        self.assertIsNone(imported["verifiedSourcePublishedAt"])
        self.assertIsNone(imported["actualObservedAt"])
        self.assertIsNone(imported["providerPublishedAt"])
        self.assertEqual(imported["claimedSourcePublishedAt"],
                         "2026-12-10T12:02:00+00:00")

        decision = record_decision(
            self.db, now="2026-12-20T12:10:00+00:00",
            evidence_id=imported["evidenceId"])
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("NOT_CONTEMPORANEOUS", decision["prospectiveBlockers"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      decision["evidenceVerificationBlockers"])
        # A truthful pre-tip local decision remains usable as local evidence
        # even when the fabricated inline export cannot verify it.
        local = record_decision(
            self.db, player="p2", game_id="0022600002",
            now="2026-12-10T12:10:00+00:00",
            decision_at=DECISION_AT)
        self.assertEqual(local["evidenceClass"], "contemporaneous_local")
        self.assertEqual(local["timingClass"], "contemporaneous")
        self.assertTrue(local["prospectiveEligible"])
        self.assertFalse(local["authoritativeVerified"])
        self.assertFalse(local["authoritativeProspectiveEligible"])
        listed = lock_in.list_decisions(self.db)
        self.assertEqual(listed["summary"]["evidenceProvenance"]
                         ["authoritativeVerifiedDecisions"], 0)
        report = fr.prospective_report(
            self.db, now="2026-12-22T00:00:00+00:00")
        self.assertEqual(report["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(report["verifiedCoverage"]
                         ["verifiedContemporaneousDecisions"], 0)
        self.assertFalse(report["sample"]["sufficient"])
        self.assertFalse(
            lock_in.decision_evidence_verification_disposition(decision)
            ["authoritativeProspectiveEligible"])
        self.assertEqual(
            lock_in.independent_source_verification_status()["inlineAndPathImport"]
            ["blocker"], "INDEPENDENT_SOURCE_UNAVAILABLE")

    def test_caller_root_matching_digest_does_not_upgrade_and_path_boundaries(self):
        root = self.tmp / "caller-root"
        nested = root / "nested"
        nested.mkdir(parents=True)
        export = provider_export(
            recordId="caller-root-001",
            publishedAt="2026-12-10T12:02:00+00:00",
            timestampMethod="trusted_artifact_capture_timestamp")
        export.pop("channel", None)
        raw_bytes = json.dumps(
            export, sort_keys=True, separators=(",", ":")).encode()
        artifact_path = nested / "export.json"
        artifact_path.write_bytes(raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        payload = evidence_payload(
            sourceEvidenceId="caller-root-001", detail=None)
        payload["evidenceVersion"] = lock_in.EVIDENCE_RECORD_VERSION
        payload["channel"] = "trusted_retained_artifact"
        payload["artifact"] = {
            "channel": "trusted_retained_artifact",
            "path": "nested/export.json",
            "sha256": digest,
        }
        imported = lock_in.import_evidence(
            self.db, payload, now="2026-12-20T12:05:00+00:00",
            artifact_roots=[root])
        self.assertFalse(imported["verified"])
        self.assertTrue(imported["structurallyValid"])
        self.assertEqual(imported["verificationMethod"],
                         "retained_artifact_path_structural_only")
        self.assertIn("CALLER_CHOSEN_ARTIFACT_ROOT_ONLY",
                      imported["verificationBlockers"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      imported["verificationBlockers"])
        decision = record_decision(
            self.db, now="2026-12-10T12:10:00+00:00",
            decision_at=DECISION_AT, evidence_id=imported["evidenceId"])
        self.assertEqual(decision["evidenceClass"], "contemporaneous_local")
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        # Without a configured root the path constraint rejects the form.
        second = dict(payload)
        second["sourceEvidenceId"] = "caller-root-no-root"
        second["artifact"] = dict(payload["artifact"])
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db, second, now="2026-12-20T12:05:00+00:00",
                artifact_roots=[])
        self.assertEqual(caught.exception.code, "EVIDENCE_ARTIFACT_UNTRUSTED")
        # Relative paths that escape the configured root are rejected.
        outside = self.tmp / "outside.json"
        outside.write_bytes(raw_bytes)
        traversal = dict(payload)
        traversal["sourceEvidenceId"] = "caller-root-traversal"
        traversal["artifact"] = {
            "channel": "trusted_retained_artifact",
            "path": "../outside.json",
            "sha256": digest,
        }
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db, traversal, now="2026-12-20T12:05:00+00:00",
                artifact_roots=[root])
        self.assertEqual(caught.exception.code, "EVIDENCE_ARTIFACT_UNTRUSTED")
        # Tampered bytes fail the structural digest check.
        artifact_path.write_bytes(raw_bytes + b" ")
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db, {**payload, "sourceEvidenceId": "caller-root-tamper",
                          "artifact": dict(payload["artifact"])},
                now="2026-12-20T12:05:00+00:00", artifact_roots=[root])
        self.assertEqual(caught.exception.code,
                         "EVIDENCE_ARTIFACT_DIGEST_MISMATCH")
        # Capture IDs are path-safe and cannot traverse a registry.
        registry = self.tmp / "registry"
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.verify_evidence_record(
                {**payload, "captureId": "../escape",
                 "sourceEvidenceId": "traversal-capture"},
                now="2026-12-20T12:05:00+00:00", capture_registry=registry)
        self.assertEqual(caught.exception.code, "EVIDENCE_CAPTURE_ID_INVALID")

    def test_mismatched_unknown_identities_provider_and_forged_times(self):
        unknown = evidence_payload(sourceEvidenceId="unknown-source")
        unknown["source"] = "user_entered"
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db, unknown, now="2026-12-20T12:05:00+00:00")
        self.assertEqual(caught.exception.code,
                         "EVIDENCE_SOURCE_NOT_AUTHORITATIVE")
        for index, override in enumerate((
                {"recordId": "other-record"},
                {"source": "nba_official_record"},
                {"leagueId": "2"}, {"rosterId": "8"},
                {"playerId": "p2"}, {"week": 9},
                {"gameIds": ["0022600002"]},
                {"availableScore": 21},
                {"action": "pass"},
                {"decisionAt": "2026-12-10T12:01:00+00:00"},
                {"publishedAt": "2026-12-10T12:01:00+00:00"},
        )):
            payload = verified_evidence_payload(
                sourceEvidenceId=f"identity-mismatch-{index}",
                artifact=override)
            with self.subTest(override=override):
                with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
                    lock_in.import_evidence(
                        self.db, payload, now="2026-12-20T12:05:00+00:00")
                self.assertEqual(caught.exception.code,
                                 "EVIDENCE_ARTIFACT_MISMATCH")
        # Claiming provider "sleeper" or an arbitrary provider string never
        # authenticates caller-created timestamps.
        arbitrary = lock_in.import_evidence(
            self.db,
            verified_evidence_payload(
                sourceEvidenceId="arbitrary-provider",
                artifact={"provider": "not-a-real-provider"}),
            now="2026-12-20T12:05:00+00:00")
        self.assertFalse(arbitrary["verified"])
        self.assertTrue(arbitrary["structurallyValid"])
        self.assertIn("UNVERIFIED_PROVIDER_IDENTITY",
                      arbitrary["verificationBlockers"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      arbitrary["verificationBlockers"])
        forged = lock_in.import_evidence(
            self.db,
            verified_evidence_payload(
                sourceEvidenceId="forged-server-time",
                artifact={"timestampMethod": "provider_export_server_timestamp",
                          "publishedAt": "2026-12-10T12:02:00+00:00"}),
            now="2026-12-20T12:05:00+00:00")
        self.assertFalse(forged["verified"])
        self.assertIn("PROVIDER_TIMESTAMP_UNVERIFIED",
                      forged["verificationBlockers"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      forged["verificationBlockers"])
        self.assertIsNone(forged["verifiedSourcePublishedAt"])
        self.assertIsNone(forged["actualObservedAt"])
        self.assertIsNone(forged["providerPublishedAt"])
        pure = lock_in.verify_evidence_record(
            verified_evidence_payload(
                sourceEvidenceId="forged-server-time-pure",
                artifact={"timestampMethod": "provider_export_server_timestamp"}),
            now="2026-12-20T12:05:00+00:00")
        for key in REQUIRED_DISPOSITION_KEYS:
            self.assertIn(key, pure)
        self.assertFalse(pure["independentVerified"])
        self.assertIsNone(pure["publishedAt"])
        self.assertIn("PROVIDER_TIMESTAMP_UNVERIFIED", pure["blockers"])
        # Record-declared verification/config fields are ignored/rejected.
        for key in ("captureRegistry", "registryPath", "verifier",
                    "verificationOverride"):
            payload = verified_evidence_payload(
                sourceEvidenceId=f"record-config-{key}", detail=None)
            payload[key] = str(self.tmp / "evil-registry")
            with self.subTest(record_config=key):
                with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
                    lock_in.import_evidence(
                        self.db, payload, now="2026-12-20T12:05:00+00:00")
                self.assertEqual(caught.exception.code,
                                 "EVIDENCE_RECORD_INVALID")
        declared = verified_evidence_payload(
            sourceEvidenceId="declared-success-ignored", detail=None)
        declared["verified"] = True
        declared["verificationStatus"] = "independently_verified"
        declared["independentVerified"] = True
        imported = lock_in.import_evidence(
            self.db, declared, now="2026-12-20T12:05:00+00:00")
        self.assertFalse(imported["verified"])
        self.assertFalse(imported["independentVerified"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      imported["verificationBlockers"])
        # After-tip artifact remains rejected structurally.
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db,
                verified_evidence_payload(
                    sourceEvidenceId="after-tip-inline",
                    artifact={"tipoffAt": "2026-12-10T11:00:00+00:00"}),
                now="2026-12-20T12:05:00+00:00")
        self.assertEqual(caught.exception.code,
                         "EVIDENCE_CLAIMED_AT_OR_AFTER_TIPOFF")

    def test_duplicate_digest_conflicts_and_idempotent_retry(self):
        payload = verified_evidence_payload(
            sourceEvidenceId="retry-inline-001", detail=None)
        first = lock_in.import_evidence(
            self.db, payload, now="2026-12-20T12:05:00+00:00")
        retry = lock_in.import_evidence(
            self.db, payload, now="2026-12-20T13:00:00+00:00")
        self.assertTrue(retry["idempotentReplay"])
        self.assertEqual(retry["payloadHash"], first["payloadHash"])
        self.assertFalse(retry["verified"])
        with self.assertRaises(lock_in.EvidenceRecordConflict):
            lock_in.import_evidence(
                self.db, verified_evidence_payload(
                    sourceEvidenceId="retry-inline-001", detail=None,
                    scoreToBeat=21),
                now="2026-12-20T12:06:00+00:00")

        def stub(record, *, base, imported_at, artifact_roots,
                 capture_registry):
            return {
                "structurallyValid": True,
                "independentVerified": True,
                "fixtureOnly": True,
                "synthetic": True,
                "sourceRecordId": base["sourceEvidenceId"],
                "captureId": "stub-capture",
                "artifactDigest": "a" * 64,
                "publishedAt": "2026-12-10T12:02:00+00:00",
                "observedAt": "2026-12-10T12:02:00+00:00",
                "verifiedAt": imported_at,
                "method": "stub_verifier",
                "blockers": [],
                "sourceIdentity": {
                    "source": base["source"],
                    "sourceEvidenceId": base["sourceEvidenceId"],
                    "sourceRecordId": base["sourceEvidenceId"],
                    "captureId": "stub-capture",
                },
            }

        batch = [
            evidence_payload(sourceEvidenceId="dup-digest-a", detail=None),
            evidence_payload(sourceEvidenceId="dup-digest-b", detail=None),
        ]
        with self.assertRaises(lock_in.EvidenceRecordConflict):
            lock_in.import_evidence_batch(
                self.db, batch, now="2026-12-20T12:05:00+00:00",
                verifier=stub)
        self.assertIsNone(lock_in._fetch_evidence_record(
            self.db, "sleeper_verified:dup-digest-a"))
        # Across separate imports the immutable database digest binding also
        # rejects the same artifact digest under a different record ID.
        first_stub = lock_in.import_evidence(
            self.db,
            evidence_payload(sourceEvidenceId="dup-db-a", detail=None),
            now="2026-12-20T12:05:00+00:00", verifier=stub)
        self.assertFalse(first_stub["verified"])
        self.assertTrue(first_stub["fixtureOnly"])
        with self.assertRaises(lock_in.EvidenceRecordConflict):
            lock_in.import_evidence(
                self.db,
                evidence_payload(sourceEvidenceId="dup-db-b", detail=None),
                now="2026-12-20T12:06:00+00:00", verifier=stub)
        # Capture writer retries identical capture idempotently and rejects a
        # conflicting immutable capture under the same captureId.
        registry = self.tmp / "capture-conflict"
        content = provider_export(recordId="cap-conflict-1",
                                  publishedAt="2026-12-10T12:02:00+00:00")
        manifest = lock_in.capture_evidence_artifact(
            registry, capture_id="cap-conflict-1", content=content,
            source="sleeper_verified", source_record_id="cap-conflict-1",
            captured_at="2026-12-10T12:03:00+00:00", fixture_only=True)
        replay = lock_in.capture_evidence_artifact(
            registry, capture_id="cap-conflict-1", content=content,
            source="sleeper_verified", source_record_id="cap-conflict-1",
            captured_at="2026-12-10T12:03:00+00:00", fixture_only=True)
        self.assertEqual(replay, manifest)
        with self.assertRaises(lock_in.EvidenceRecordConflict):
            lock_in.capture_evidence_artifact(
                registry, capture_id="cap-conflict-1",
                content={**content, "availableScore": 21},
                source="sleeper_verified", source_record_id="cap-conflict-1",
                captured_at="2026-12-10T12:03:00+00:00", fixture_only=True)

    # -- Supported capture adapter fixture metadata (no real authority) -----

    def test_supported_capture_fixture_metadata_verified_but_not_authority(self):
        registry, record, manifest, payload = self._captured_fixture_record(
            "capture-fixture-001", include_artifact=True)
        imported = lock_in.import_evidence(
            self.db, record, now="2026-12-20T12:05:00+00:00",
            capture_registry=registry)
        disposition = imported["verificationDisposition"]
        for key in REQUIRED_DISPOSITION_KEYS:
            self.assertIn(key, disposition)
        self.assertTrue(disposition["structurallyValid"])
        self.assertTrue(disposition["metadataVerified"])
        self.assertTrue(disposition["independentVerified"])
        self.assertEqual(disposition["sourceRecordId"], "capture-fixture-001")
        self.assertEqual(disposition["captureId"], "capture-fixture-001")
        self.assertEqual(disposition["artifactDigest"],
                         manifest["artifactDigest"])
        self.assertIsNone(disposition["publishedAt"])
        self.assertEqual(disposition["observedAt"],
                         "2026-12-10T12:03:00+00:00")
        self.assertEqual(disposition["verifiedAt"],
                         "2026-12-20T12:05:00+00:00")
        self.assertEqual(disposition["method"],
                         "configured_capture_registry_adapter")
        self.assertIn("FIXTURE_ONLY_NOT_AUTHORITATIVE",
                      disposition["blockers"])
        self.assertIn("SYNTHETIC_FIXTURE_MARKER", disposition["blockers"])
        self.assertTrue(disposition["fixtureOnly"])
        self.assertFalse(imported["verified"])
        self.assertEqual(imported["verificationStatus"],
                         "self_reported_unverified")
        self.assertEqual(imported["verificationResult"],
                         "fixture_only_metadata_verified")
        self.assertTrue(imported["fixtureOnly"])
        self.assertTrue(imported["synthetic"])
        self.assertEqual(imported["captureId"], "capture-fixture-001")
        self.assertEqual(imported["actualObservedAt"],
                         "2026-12-10T12:03:00+00:00")
        self.assertEqual(imported["providerPublishedAt"], None)
        self.assertIsNone(imported["verifiedSourcePublishedAt"])
        self.assertEqual(imported["captureManifest"], manifest)
        self.assertEqual(imported["captureManifest"]["verifierVersion"],
                         lock_in.VERIFIER_VERSION)
        self.assertEqual(imported["captureManifest"]["sourceRecordId"],
                         "capture-fixture-001")
        self.assertEqual(imported["captureManifest"]["capturedAt"],
                         "2026-12-10T12:03:00+00:00")
        self.assertEqual(imported["captureManifest"]["artifactDigest"],
                         manifest["artifactDigest"])
        public = lock_in.evidence_record_verification_disposition(imported)
        self.assertTrue(public["structurallyValid"])
        self.assertTrue(public["metadataVerified"])
        self.assertFalse(public["verified"])
        self.assertTrue(public["fixtureOnly"])
        self.assertEqual(public["captureId"], "capture-fixture-001")
        self.assertEqual(public["observedAt"],
                         "2026-12-10T12:03:00+00:00")
        pure = lock_in.verify_evidence_record(
            record, now="2026-12-20T12:05:00+00:00",
            capture_registry=registry)
        self.assertTrue(pure["metadataVerified"])
        self.assertTrue(pure["fixtureOnly"])
        self.assertEqual(pure["artifactDigest"], manifest["artifactDigest"])

        decision = record_decision(
            self.db, now="2026-12-10T12:10:00+00:00",
            decision_at=DECISION_AT, evidence_id=imported["evidenceId"])
        self.assertEqual(decision["evidenceClass"], "contemporaneous_local")
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("FIXTURE_ONLY_NOT_AUTHORITATIVE",
                      decision["evidenceVerificationBlockers"])
        self.assertTrue(decision["evidenceFixtureOnly"])
        self.assertEqual(decision["evidenceCaptureId"], "capture-fixture-001")
        report = fr.prospective_report(
            self.db, now="2026-12-22T00:00:00+00:00")
        row = report["results"][0]
        self.assertTrue(row["syntheticOrExcluded"])
        self.assertEqual(row["prospectiveCategory"], "excluded_fixture")
        self.assertFalse(row["authoritativePreOutcomeEligible"])
        self.assertFalse(row["authoritativeSampleMember"])
        self.assertEqual(report["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(report["verifiedCoverage"]
                         ["verifiedContemporaneousDecisions"], 0)
        self.assertFalse(report["sample"]["sufficient"])
        self.assertIn(imported["evidenceId"],
                      row["evidenceRecordVerification"]["syntheticRecordIds"])
        self.assertIn(imported["evidenceId"],
                      row["evidenceRecordVerification"]["fixtureOnlyRecordIds"])
        capability = lock_in.independent_source_verification_status()
        self.assertFalse(capability["fixtureOnlyCountsTowardRealGates"])
        self.assertFalse(capability["directProviderRetrieval"]["sleeper"]
                         ["available"])

    def test_capture_registry_required_for_capture_id_and_cli_agreement(self):
        registry, record, manifest, _ = self._captured_fixture_record(
            "capture-cli-001", include_artifact=False)
        # Without the operator-configured registry, captureId cannot verify.
        unconfigured = lock_in.import_evidence(
            self.db,
            {**record, "sourceEvidenceId": "capture-cli-001",
             "evidenceId": "sleeper_verified:capture-cli-001"},
            now="2026-12-20T12:05:00+00:00")
        # Re-using the same id below would conflict, so use a fresh temp DB
        # for CLI/API agreement.
        self.assertFalse(unconfigured["verified"])
        self.assertIn("CAPTURE_REGISTRY_NOT_CONFIGURED",
                      unconfigured["verificationBlockers"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      unconfigured["verificationBlockers"])

        cli_path = self.tmp / "cli-c03.db"
        db = connect(cli_path)
        try:
            standard_snapshot(db)
        finally:
            db.close()
        record_file = self.tmp / "capture-record.json"
        record_file.write_text(json.dumps(record))

        def run(*args, env=None):
            return subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "--db",
                 str(cli_path), *args],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
                env=env)

        imported = run(
            "lock-in", "import-evidence", "--file", str(record_file),
            "--capture-registry", str(registry))
        self.assertEqual(imported.returncode, 0, imported.stderr)
        result = json.loads(imported.stdout)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["verifiedCount"], 0)
        self.assertEqual(result["unverifiedCount"], 1)
        cli_record = result["evidenceRecords"][0]
        self.assertTrue(cli_record["fixtureOnly"])
        self.assertEqual(cli_record["verificationResult"],
                         "fixture_only_metadata_verified")
        self.assertEqual(cli_record["captureId"], "capture-cli-001")
        self.assertEqual(cli_record["artifactDigest"],
                         manifest["artifactDigest"])
        listed_evidence = run(
            "lock-in", "list-evidence", "--source", "sleeper_verified")
        self.assertEqual(listed_evidence.returncode, 0,
                         listed_evidence.stderr)
        self.assertEqual(json.loads(listed_evidence.stdout)["verifiedCount"], 0)
        recorded = run(
            "lock-in", "record", "--league", "1", "--roster", "7",
            "--player", "p1", "--week", "8",
            "--decision-at", DECISION_AT,
            "--score-to-beat", "20", "--game-ids", GAME,
            "--action", "lock", "--season", "2026",
            "--matchup-id", "1:2026:8",
            "--evidence-id", "sleeper_verified:capture-cli-001")
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        decision = json.loads(recorded.stdout)
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertFalse(decision["authoritativeVerified"])
        self.assertIn("FIXTURE_ONLY_NOT_AUTHORITATIVE",
                      decision["evidenceVerificationBlockers"])
        listed = run("lock-in", "list", "--league", "1", "--roster", "7")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        listed_data = json.loads(listed.stdout)
        self.assertEqual(listed_data["decisions"][0]["evidenceCaptureId"],
                         "capture-cli-001")
        self.assertEqual(
            listed_data["summary"]["prospectiveSample"]
            ["authoritativeSample"]["distinctWeeklyEvents"], 0)
        # The same record through the Python API agrees with the CLI.
        db = connect(cli_path)
        try:
            decision_id = decision["decisionId"]
            attached = lock_in.attach_evidence(
                db, decision_id,
                evidence_ids=["sleeper_verified:capture-cli-001"],
                now="2026-12-10T12:10:00+00:00")
            self.assertTrue(attached["idempotentReplay"])
            listed_api = lock_in.list_decisions(
                db, league="1", roster="7", decision_id=decision_id)
            self.assertEqual(listed_api["decisions"][0]["evidenceCaptureId"],
                             listed_data["decisions"][0]["evidenceCaptureId"])
            report = fr.prospective_report(
                db, now="2026-12-22T00:00:00+00:00")
            self.assertEqual(report["authoritativeSample"]
                             ["distinctWeeklyEvents"], 0)
        finally:
            db.close()

    # -- Verifier interface, integrity failure modes, timestamps ------------

    def test_capture_registry_integrity_tamper_paths_and_identities(self):
        registry, record, manifest, _ = self._captured_fixture_record(
            "capture-integrity-001")
        # Corrected capture timestamp: a fresh immutable capture can record a
        # corrected actual observation time; reusing the captureId cannot.
        corrected_registry = self.tmp / "registry-corrected"
        payload = verified_evidence_payload(
            sourceEvidenceId="capture-corrected-001", detail=None)
        export = payload["artifact"]
        lock_in.capture_evidence_artifact(
            corrected_registry, capture_id="capture-corrected-001",
            content=export, source=payload["source"],
            source_record_id="capture-corrected-001",
            captured_at="2026-12-10T12:03:00+00:00", fixture_only=True)
        with self.assertRaises(lock_in.EvidenceRecordConflict):
            lock_in.capture_evidence_artifact(
                corrected_registry, capture_id="capture-corrected-001",
                content=export, source=payload["source"],
                source_record_id="capture-corrected-001",
                captured_at="2026-12-10T12:04:00+00:00", fixture_only=True)
        lock_in.capture_evidence_artifact(
            corrected_registry, capture_id="capture-corrected-002",
            content=export, source=payload["source"],
            source_record_id="capture-corrected-001",
            captured_at="2026-12-10T12:04:30+00:00", fixture_only=True)
        corrected_record = {key: value for key, value in payload.items()
                            if key != "artifact"}
        corrected_record["captureId"] = "capture-corrected-002"
        corrected_record["sourceEvidenceId"] = "capture-corrected-001"
        corrected = lock_in.verify_evidence_record(
            corrected_record, now="2026-12-20T12:05:00+00:00",
            capture_registry=corrected_registry)
        self.assertEqual(corrected["observedAt"],
                         "2026-12-10T12:04:30+00:00")
        self.assertTrue(corrected["fixtureOnly"])

        # Tampered registry bytes / manifest digest mismatch never verify.
        artifact_path = (registry / "captures" /
                         "capture-integrity-001" / "artifact.json")
        original_bytes = artifact_path.read_bytes()
        artifact_path.write_bytes(original_bytes + b" ")
        tampered = lock_in.verify_evidence_record(
            record, now="2026-12-20T12:05:00+00:00",
            capture_registry=registry)
        self.assertFalse(tampered["independentVerified"])
        self.assertFalse(tampered["metadataVerified"])
        self.assertIn("CAPTURE_DIGEST_MISMATCH", tampered["blockers"])
        artifact_path.write_bytes(original_bytes)
        manifest_path = (registry / "captures" /
                         "capture-integrity-001" / "manifest.json")
        original_manifest = manifest_path.read_text()
        changed = json.loads(original_manifest)
        changed["artifactDigest"] = "0" * 64
        manifest_path.write_text(json.dumps(changed))
        digest_mismatch = lock_in.verify_evidence_record(
            record, now="2026-12-20T12:05:00+00:00",
            capture_registry=registry)
        self.assertFalse(digest_mismatch["independentVerified"])
        self.assertIn("CAPTURE_DIGEST_MISMATCH",
                      digest_mismatch["blockers"])
        manifest_path.write_text(original_manifest)
        # Manifest artifact path traversal is rejected.
        changed = json.loads(original_manifest)
        changed["artifactPath"] = "../outside.json"
        manifest_path.write_text(json.dumps(changed))
        traversal = lock_in.verify_evidence_record(
            record, now="2026-12-20T12:05:00+00:00",
            capture_registry=registry)
        self.assertFalse(traversal["independentVerified"])
        self.assertIn("CAPTURE_PATH_TRAVERSAL", traversal["blockers"])
        manifest_path.write_text(original_manifest)
        # Manifest identity mismatch against the declaration never verifies.
        mismatch = dict(record)
        mismatch["sourceEvidenceId"] = "different-record-id"
        identity = lock_in.verify_evidence_record(
            mismatch, now="2026-12-20T12:05:00+00:00",
            capture_registry=registry)
        self.assertFalse(identity["independentVerified"])
        self.assertTrue(
            "CAPTURE_IDENTITY_MISMATCH" in identity["blockers"]
            or "CAPTURE_ARTIFACT_INVALID" in identity["blockers"])
        # Capture observed after local import time is rejected diagnostically.
        future = lock_in.verify_evidence_record(
            record, now="2026-12-10T12:01:00+00:00",
            capture_registry=registry)
        self.assertFalse(future["independentVerified"])
        self.assertIn("CAPTURE_OBSERVED_IN_FUTURE", future["blockers"])
        # Authenticated provider publication time is carried separately; the
        # synthetic fixture remains non-authoritative.
        auth_registry, auth_record, auth_manifest, _ = (
            self._captured_fixture_record(
                "capture-auth-001",
                provider_published_at="2026-12-10T12:02:00+00:00",
                provider_authenticated=True,
                captured_at="2026-12-13T12:00:00+00:00"))
        authenticated = lock_in.verify_evidence_record(
            auth_record, now="2026-12-20T12:05:00+00:00",
            capture_registry=auth_registry)
        self.assertEqual(authenticated["publishedAt"],
                         "2026-12-10T12:02:00+00:00")
        self.assertEqual(authenticated["observedAt"],
                         "2026-12-13T12:00:00+00:00")
        self.assertTrue(authenticated["fixtureOnly"])
        self.assertFalse(authenticated["verified"])
        self.assertEqual(auth_manifest["timestampMethod"],
                         "provider_authenticated_publication")
        # Delayed verification keeps claim/publish/observe/import/verify
        # separate and never backdates a capture made after tipoff.
        delayed = lock_in.import_evidence(
            self.db, auth_record, now="2026-12-20T12:05:00+00:00",
            capture_registry=auth_registry)
        self.assertFalse(delayed["verified"])
        self.assertEqual(delayed["claimedSourcePublishedAt"],
                         "2026-12-10T12:02:00+00:00")
        self.assertEqual(delayed["actualObservedAt"],
                         "2026-12-13T12:00:00+00:00")
        self.assertEqual(delayed["importedAt"],
                         "2026-12-20T12:05:00+00:00")
        self.assertEqual(delayed["verifiedAt"],
                         "2026-12-20T12:05:00+00:00")
        self.assertIsNone(delayed["verifiedSourcePublishedAt"])
        # After-tip captured artifact is still rejected structurally.
        bad_registry = self.tmp / "registry-after-tip"
        bad_payload = verified_evidence_payload(
            sourceEvidenceId="capture-after-tip-001", detail=None)
        bad_export = {**bad_payload["artifact"],
                      "tipoffAt": "2026-12-10T11:00:00+00:00"}
        lock_in.capture_evidence_artifact(
            bad_registry, capture_id="capture-after-tip-001",
            content=bad_export, source=bad_payload["source"],
            source_record_id="capture-after-tip-001",
            captured_at="2026-12-10T12:03:00+00:00", fixture_only=True)
        bad_record = {key: value for key, value in bad_payload.items()
                      if key != "artifact"}
        bad_record["captureId"] = "capture-after-tip-001"
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db, bad_record, now="2026-12-20T12:05:00+00:00",
                capture_registry=bad_registry)
        self.assertEqual(caught.exception.code,
                         "EVIDENCE_CLAIMED_AT_OR_AFTER_TIPOFF")

    def test_verifier_stub_interface_failure_modes_and_synthetic_exclusion(self):
        calls = []

        def stub(record, *, base, imported_at, artifact_roots,
                 capture_registry):
            calls.append({
                "sourceEvidenceId": base["sourceEvidenceId"],
                "artifactRoots": [str(path) for path in artifact_roots],
                "captureRegistry": str(capture_registry)
                if capture_registry is not None else None,
            })
            if base["sourceEvidenceId"] == "stub-rejected":
                return {
                    "structurallyValid": True,
                    "independentVerified": False,
                    "fixtureOnly": False,
                    "sourceRecordId": base["sourceEvidenceId"],
                    "captureId": "stub-rejected",
                    "artifactDigest": "c" * 64,
                    "publishedAt": "2026-12-10T12:02:00+00:00",
                    "observedAt": "2026-12-10T12:03:00+00:00",
                    "verifiedAt": imported_at,
                    "method": "stub_verifier",
                    "blockers": ["FORGED_SERVER_TIME"],
                    "sourceIdentity": {
                        "source": base["source"],
                        "sourceRecordId": base["sourceEvidenceId"],
                    },
                }
            return {
                "structurallyValid": True,
                "independentVerified": True,
                "fixtureOnly": True,
                "synthetic": True,
                "sourceRecordId": base["sourceEvidenceId"],
                "captureId": "stub-capture",
                "artifactDigest": "d" * 64,
                "publishedAt": None,
                "observedAt": "2026-12-10T12:03:00+00:00",
                "verifiedAt": imported_at,
                "method": "stub_verifier",
                "blockers": [],
                "sourceIdentity": {
                    "source": base["source"],
                    "sourceEvidenceId": base["sourceEvidenceId"],
                    "sourceRecordId": base["sourceEvidenceId"],
                    "captureId": "stub-capture",
                },
            }

        root = self.tmp / "stub-root"
        root.mkdir()
        registry = self.tmp / "stub-registry"
        record = evidence_payload(
            sourceEvidenceId="stub-fixture", detail=None)
        imported = lock_in.import_evidence(
            self.db, record, now="2026-12-20T12:05:00+00:00",
            artifact_roots=[root], capture_registry=registry, verifier=stub)
        self.assertEqual(calls[0]["sourceEvidenceId"], "stub-fixture")
        self.assertEqual(calls[0]["artifactRoots"], [str(root.resolve())])
        self.assertEqual(calls[0]["captureRegistry"],
                         str(registry.resolve()))
        self.assertEqual(imported["verificationMethod"], "stub_verifier")
        self.assertTrue(imported["metadataVerified"])
        self.assertTrue(imported["fixtureOnly"])
        self.assertTrue(imported["synthetic"])
        self.assertFalse(imported["verified"])
        self.assertIn("FIXTURE_ONLY_NOT_AUTHORITATIVE",
                      imported["verificationBlockers"])
        decision = record_decision(
            self.db, now="2026-12-10T12:10:00+00:00",
            decision_at=DECISION_AT, evidence_id=imported["evidenceId"])
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])

        rejected = lock_in.import_evidence(
            self.db,
            evidence_payload(sourceEvidenceId="stub-rejected", detail=None),
            now="2026-12-20T12:05:00+00:00", verifier=stub)
        self.assertFalse(rejected["verified"])
        self.assertEqual(rejected["verificationBlockers"],
                         ["FORGED_SERVER_TIME"])
        disposition = lock_in.verify_evidence_record(
            evidence_payload(sourceEvidenceId="stub-pure", detail=None),
            now="2026-12-20T12:05:00+00:00", verifier=stub)
        for key in REQUIRED_DISPOSITION_KEYS:
            self.assertIn(key, disposition)
        self.assertTrue(disposition["metadataVerified"])
        self.assertTrue(disposition["fixtureOnly"])
        self.assertFalse(disposition["verified"])

        def invalid_stub(*args, **kwargs):
            return {"structurallyValid": True}

        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db,
                evidence_payload(sourceEvidenceId="stub-invalid", detail=None),
                now="2026-12-20T12:05:00+00:00", verifier=invalid_stub)
        self.assertEqual(caught.exception.code, "EVIDENCE_VERIFIER_INVALID")

        def failing_stub(*args, **kwargs):
            raise RuntimeError("verifier unavailable")

        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db,
                evidence_payload(sourceEvidenceId="stub-failing", detail=None),
                now="2026-12-20T12:05:00+00:00", verifier=failing_stub)
        self.assertEqual(caught.exception.code, "EVIDENCE_VERIFIER_FAILED")

    # -- Conservative append-only migration and C05/C04 handoff --------------

    def test_old_v2_inline_and_retained_migration_append_only_with_audit(self):
        method_cases = (
            ("legacy-v2-inline-001", "sleeper_decision_export_adapter",
             "sleeper_official_export", "p1", GAME,
             "legacy_v2_inline_export_downgraded",
             "LEGACY_INLINE_EXPORT_UNVERIFIED"),
            ("legacy-v2-retained-002", "trusted_retained_artifact_adapter",
             "trusted_retained_artifact", "p2", "0022600002",
             "legacy_v2_retained_artifact_downgraded",
             "LEGACY_RETAINED_ARTIFACT_UNVERIFIED"),
        )
        decisions = []
        old_record_payloads = {}
        old_decision_payloads = {}
        for (source_id, old_method, channel, player, game_id,
             new_method, legacy_blocker) in method_cases:
            payload = verified_evidence_payload(
                sourceEvidenceId=source_id, detail=None,
                playerId=player, gameIds=[game_id])
            payload["channel"] = "sleeper_official_export"
            imported = lock_in.import_evidence(
                self.db, payload, now="2026-12-20T12:05:00+00:00")
            evidence_id = imported["evidenceId"]
            old_payload = json.loads(self.db.execute(
                "SELECT payload FROM lock_in_evidence_records "
                "WHERE evidence_id=?", (evidence_id,)).fetchone()[0])
            old_payload.update({
                "evidenceVersion": "lock-in-evidence-record-2",
                "channel": channel,
                "verificationStatus": "independently_verified",
                "verificationMethod": old_method,
                "verificationResult": "independently_verified",
                "verificationBlockers": [],
                "structuralStatus": "structurally_valid",
            })
            old_payload_text = json.dumps(
                old_payload, ensure_ascii=False, sort_keys=True,
                allow_nan=False)
            old_record_payloads[evidence_id] = old_payload_text
            self.db.execute(
                "UPDATE lock_in_evidence_records SET payload=?, "
                "evidence_version='lock-in-evidence-record-2', "
                "verification_contract_version="
                "'lock-in-evidence-verification-2', "
                "verification_status='independently_verified', "
                "verification_method=?, verified=1, "
                "verification_blockers='[]', "
                "structural_status='structurally_valid', "
                "verification_result='independently_verified', "
                "verification_disposition='{}', "
                "verified_source_published_at='2026-12-10T12:02:00+00:00', "
                "verified_at='2026-12-20T12:05:00+00:00', synthetic=0 "
                "WHERE evidence_id=?",
                (old_payload_text, old_method, evidence_id))
            decision = record_decision(
                self.db, player=player, game_id=game_id,
                now="2026-12-10T12:10:00+00:00", decision_at=DECISION_AT,
                evidence_id=evidence_id)
            decision_id = decision["decisionId"]
            decision_payload = json.loads(self.db.execute(
                "SELECT payload FROM lock_in_decision_evidence "
                "WHERE decision_id=? AND evidence_revision=1",
                (decision_id,)).fetchone()[0])
            decision_payload["version"] = "lock-in-decision-evidence-2"
            decision_payload.setdefault("classification", {}).update({
                "evidenceClass": "independently_verified_contemporaneous",
                "timingClass": "contemporaneous",
                "verificationClass": "independently_verified",
            })
            decision_payload.setdefault("verification", {}).update({
                "verificationStatus": "independently_verified",
                "verificationClass": "independently_verified",
                "authoritativeVerified": True,
                "independentSourceVerified": True,
                "scoreVerified": True,
                "eligibilityVerified": True,
                "sourceLabelOnly": False,
                "verificationBasis": "verified_backing_artifact_evidence",
            })
            decision_payload.setdefault("prospectiveEligibility", {}).update({
                "eligible": True,
                "authoritativeEligible": True,
                "evidenceClass": "independently_verified_contemporaneous",
                "blockers": [],
            })
            for field in ("score", "eligibility"):
                entry = decision_payload.setdefault(
                    "sources", {}).setdefault(field, {})
                entry.update({
                    "verificationStatus": "verified_authoritative",
                    "authoritativeVerified": True,
                    "sourceLabelOnly": False,
                    "verifiedSource": "sleeper_verified",
                    "evidenceId": evidence_id,
                    "verifiedSourcePublishedAt":
                        "2026-12-10T12:02:00+00:00",
                })
            decision_payload_text = json.dumps(
                decision_payload, ensure_ascii=False, sort_keys=True,
                allow_nan=False)
            old_decision_payloads[(decision_id, 1)] = decision_payload_text
            self.db.execute(
                "UPDATE lock_in_decision_evidence SET "
                "evidence_version='lock-in-decision-evidence-2', "
                "evidence_class='independently_verified_contemporaneous', "
                "verification_status='independently_verified', "
                "authoritative_verified=1, payload=? "
                "WHERE decision_id=? AND evidence_revision=1",
                (decision_payload_text, decision_id))
            decisions.append((decision_id, player, game_id, evidence_id,
                              new_method, legacy_blocker))
        self.db.commit()
        decision_rows_before = {
            decision_id: self.db.execute(
                "SELECT * FROM lock_in_decisions WHERE decision_id=?",
                (decision_id,)).fetchone()
            for decision_id, *_ in decisions
        }
        original_evidence_rows = {
            (decision_id, revision): self.db.execute(
                "SELECT * FROM lock_in_decision_evidence "
                "WHERE decision_id=? AND evidence_revision=?",
                (decision_id, revision)).fetchone()
            for (decision_id, revision) in old_decision_payloads
        }
        migration_time = "2026-12-24T01:00:00+00:00"
        result = lock_in_migrations.migrate(self.db, now=migration_time)
        self.assertEqual(result["schemaVersion"], 4)
        self.assertEqual(result["verificationContractVersion"],
                         "lock-in-evidence-verification-3")
        self.assertEqual(result["migrationPolicy"],
                         "append_only_conservative_downgrade")
        audit = lock_in.list_evidence_migration_audit(self.db)
        self.assertEqual(audit["count"], 4)
        for decision_id, player, game_id, evidence_id, new_method, \
                legacy_blocker in decisions:
            row = self.db.execute(
                "SELECT verified, verification_status, verification_method, "
                "verification_blockers, structural_status, "
                "verification_result, evidence_version, "
                "source_identity FROM lock_in_evidence_records "
                "WHERE evidence_id=?", (evidence_id,)).fetchone()
            self.assertEqual(row[0], 0)
            self.assertEqual(row[1], "legacy_unverified")
            self.assertEqual(row[2], new_method)
            blockers = json.loads(row[3])
            self.assertIn(legacy_blocker, blockers)
            self.assertIn("NO_INDEPENDENT_CAPTURE_PROOF", blockers)
            self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE", blockers)
            self.assertEqual(row[4], "legacy_unvalidated")
            self.assertEqual(row[5], "legacy_downgraded")
            self.assertEqual(row[6], "lock-in-evidence-record-3")
            self.assertTrue(json.loads(row[7])["legacyClaimOnly"])
            # Original revision untouched; downgrade appended at migration time.
            self.assertEqual(
                self.db.execute(
                    "SELECT * FROM lock_in_decision_evidence "
                    "WHERE decision_id=? AND evidence_revision=1",
                    (decision_id,)).fetchone(),
                original_evidence_rows[(decision_id, 1)])
            latest = self.db.execute(
                "SELECT evidence_revision, evidence_class, "
                "verification_status, authoritative_verified, payload, "
                "recorded_at FROM lock_in_decision_evidence "
                "WHERE decision_id=? ORDER BY evidence_revision DESC LIMIT 1",
                (decision_id,)).fetchone()
            self.assertEqual(latest[0], 2)
            self.assertEqual(latest[1], "contemporaneous_local")
            self.assertEqual(latest[2], "self_reported_unverified")
            self.assertEqual(latest[3], 0)
            self.assertEqual(latest[5], migration_time)
            migrated_payload = json.loads(latest[4])
            self.assertTrue(migrated_payload["migration"]
                            ["appendOnlyDowngrade"])
            self.assertEqual(
                migrated_payload["migration"]["previousEvidenceRevision"], 1)
            self.assertEqual(
                migrated_payload["migration"]["previousEvidenceClass"],
                "independently_verified_contemporaneous")
            self.assertIn("NO_INDEPENDENT_CAPTURE_PROOF",
                          migrated_payload["verification"]
                          ["verificationBlockers"])
            self.assertFalse(migrated_payload["prospectiveEligibility"]
                             ["authoritativeEligible"])
            # Decision row IDs/times/forecast/score preserved exactly.
            self.assertEqual(
                self.db.execute(
                    "SELECT * FROM lock_in_decisions WHERE decision_id=?",
                    (decision_id,)).fetchone(),
                decision_rows_before[decision_id])
            evidence_audit = lock_in.list_evidence_migration_audit(
                self.db, evidence_id=evidence_id)
            self.assertEqual(evidence_audit["count"], 1)
            self.assertEqual(evidence_audit["rows"][0]["previousPayload"],
                             old_record_payloads[evidence_id])
            decision_audit = lock_in.list_evidence_migration_audit(
                self.db, decision_id=decision_id)
            self.assertEqual(decision_audit["count"], 1)
            self.assertEqual(decision_audit["rows"][0]["previousPayload"],
                             old_decision_payloads[(decision_id, 1)])
            self.assertEqual(
                decision_audit["rows"][0]["previousEvidenceClass"],
                "independently_verified_contemporaneous")
            disposition = lock_in.decision_evidence_verification_disposition(
                lock_in.list_decisions(
                    self.db, decision_id=decision_id)["decisions"][0])
            self.assertTrue(disposition["migrationDowngraded"])
            self.assertEqual(disposition["previousEvidenceClass"],
                             "independently_verified_contemporaneous")
            self.assertFalse(disposition["authoritativeVerified"])
        # Repeat migration is idempotent (including appended history/audit).
        rows_before_repeat = self.db.execute(
            "SELECT decision_id, evidence_revision, evidence_class, "
            "verification_status, authoritative_verified, payload, recorded_at "
            "FROM lock_in_decision_evidence ORDER BY decision_id, "
            "evidence_revision").fetchall()
        lock_in_migrations.migrate(self.db, now="2026-12-24T02:00:00+00:00")
        rows_after_repeat = self.db.execute(
            "SELECT decision_id, evidence_revision, evidence_class, "
            "verification_status, authoritative_verified, payload, recorded_at "
            "FROM lock_in_decision_evidence ORDER BY decision_id, "
            "evidence_revision").fetchall()
        self.assertEqual(rows_before_repeat, rows_after_repeat)
        self.assertEqual(
            lock_in.list_evidence_migration_audit(self.db)["count"], 4)
        # Prospective sampler reloads canonical linked records and ignores old
        # forged summary booleans; current safety excludes historic authority.
        decisions_now = lock_in.list_decisions(self.db)["decisions"]
        for item in decisions_now:
            self.assertEqual(item["evidenceClass"], "contemporaneous_local")
            self.assertFalse(item["authoritativeVerified"])
            self.assertFalse(item["authoritativeProspectiveEligible"])
            self.assertIn("NO_INDEPENDENT_CAPTURE_PROOF",
                          item["evidenceVerificationBlockers"])
        report = fr.prospective_report(
            self.db, now="2026-12-22T00:00:00+00:00")
        self.assertEqual(report["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(report["verifiedCoverage"]
                         ["verifiedContemporaneousDecisions"], 0)
        # Historical revision 1 remains labelled as originally recorded for
        # C05 as-of consumers; current revision 2 is conservatively local.
        pre_forge_history = lock_in.list_decisions(
            self.db, decision_id=decisions[0][0])["decisions"][0][
                "evidenceHistory"]
        self.assertEqual(pre_forge_history[0]["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertEqual(pre_forge_history[0]["persistedAt"],
                         "2026-12-10T12:10:00+00:00")
        self.assertEqual(pre_forge_history[1]["evidenceClass"],
                         "contemporaneous_local")
        self.assertEqual(pre_forge_history[1]["persistedAt"], migration_time)
        # Forge even the latest stored classification/authority booleans while
        # leaving linked records downgraded; canonical reload still refuses.
        decision_id = decisions[0][0]
        self.db.execute(
            "UPDATE lock_in_decision_evidence SET "
            "evidence_class='independently_verified_contemporaneous', "
            "verification_status='independently_verified', "
            "authoritative_verified=1, payload=? "
            "WHERE decision_id=? AND evidence_revision=2",
            (json.dumps({
                **json.loads(old_decision_payloads[(decision_id, 1)]),
                "version": "lock-in-decision-evidence-3",
                "classification": {
                    "evidenceClass":
                        "independently_verified_contemporaneous",
                    "timingClass": "contemporaneous",
                    "verificationClass": "independently_verified",
                    "excludedFromEvidence": False,
                },
                "verification": {
                    "contractVersion": "lock-in-evidence-verification-3",
                    "verificationStatus": "independently_verified",
                    "verificationClass": "independently_verified",
                    "authoritativeVerified": True,
                    "independentSourceVerified": True,
                    "scoreVerified": True,
                    "eligibilityVerified": True,
                },
                "prospectiveEligibility": {
                    "eligible": True,
                    "authoritativeEligible": True,
                    "evidenceClass":
                        "independently_verified_contemporaneous",
                    "blockers": [],
                },
            }), decision_id))
        self.db.commit()
        forged = lock_in.list_decisions(
            self.db, decision_id=decision_id)["decisions"][0]
        # Sampling/report drives effective authority from canonical records.
        forged_report = prospective_sample.analyze_decisions(
            [forged], db=self.db)
        row = forged_report["rows"][0]
        self.assertNotEqual(row["prospectiveCategory"],
                            "independently_verified_contemporaneous")
        self.assertFalse(row["authoritativePreOutcomeEligible"])
        self.assertFalse(row["authoritativeVerified"])
        self.assertIn("LEGACY_DECLARATION_ONLY_UNVERIFIED",
                      row["evidenceVerificationBlockers"])
        # Original historical revision and migration audit remain intact even
        # after the forged current row; current safety already excluded it.
        history = lock_in.list_decisions(
            self.db, decision_id=decision_id)["decisions"][0][
                "evidenceHistory"]
        self.assertEqual(history[0]["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertEqual(history[0]["persistedAt"],
                         "2026-12-10T12:10:00+00:00")
        self.assertEqual(
            lock_in.list_evidence_migration_audit(
                self.db, decision_id=decision_id)["rows"][0]
            ["previousEvidenceClass"],
            "independently_verified_contemporaneous")


if __name__ == "__main__":
    unittest.main()
