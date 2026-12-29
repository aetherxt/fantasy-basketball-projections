"""Regression tests for weekly grade revision."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import contextlib
import copy
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest

from . import absence_pilot
from . import backtest
from . import calibration
from . import form_replay
from . import form_validation
from . import joint_validation
from . import lead_calibration_replay
from . import lock_in
from . import ml_features as mf
from . import ml_replay as mr
from . import replay_origin as replay
from . import role_validation
from . import schedule
from . import service
from . import short_game
from . import sources
from . import thin_history
from . import weekly_gate as wg
from . import weekly_validation
from .model import VERSION
from .model import forecast
from .model import score
from .model import scoring_version
from .service import connect
from .test_c04_weekly_gate_binding import EVAL_CUTOFF
from .test_c04_weekly_gate_binding import GRADE_CUTOFF
from .test_c04_weekly_gate_binding import _played_row
from .test_c04_weekly_gate_binding import _refresh_fixture
from .test_c04_weekly_gate_binding import make_fixture


# Weekly grade revision

REV1_RECORDED_AT = "2026-12-14T11:00:00+00:00"
CORRECTION_KNOWN_AT = "2026-12-14T11:30:00+00:00"
LATE_CORRECTION_KNOWN_AT = "2026-12-14T18:00:00+00:00"


def _decision_id(fixture):
    return fixture["primaryDecision"]["decisionId"]


def _persist_result(fixture, *, now=GRADE_CUTOFF, execution=GRADE_CUTOFF,
                    decision_id=None):
    decision_id = decision_id or _decision_id(fixture)
    db = connect(fixture["dbPath"])
    original_now = lock_in._utc_now_iso
    lock_in._utc_now_iso = lambda: execution
    try:
        output = lock_in.finalize(db, decision_id, now=now)
    finally:
        lock_in._utc_now_iso = original_now
    db.commit()
    rows = db.execute(
        "SELECT result_revision, recorded_at, finalization_cutoff, "
        "result_identity, payload FROM lock_in_decision_results "
        "WHERE decision_id=? ORDER BY recorded_at", (decision_id,)).fetchall()
    db.close()
    _refresh_fixture(fixture)
    summaries = []
    for row in rows:
        payload = json.loads(row[4]) if row[4] else {}
        summaries.append({
            "resultRevision": row[0],
            "recordedAt": row[1],
            "finalizationCutoff": row[2],
            "resultIdentity": row[3],
            "payload": payload,
        })
    return output, summaries


def _add_appearance(fixture, *, game_id, pts, known):
    decision = fixture["primaryDecision"]
    game = next(item for item in fixture["games"]
                if item["gameId"] == game_id)
    row = _played_row(game, {"player": decision["playerId"], "pts": pts})
    row["pts"] = pts
    db = connect(fixture["dbPath"])
    service._save_appearances(db, [row], known)
    db.commit()
    db.close()


def _mutate_result_payload(fixture, mutate, *, result_revision=None,
                           decision_id=None):
    decision_id = decision_id or _decision_id(fixture)
    conn = sqlite3.connect(fixture["dbPath"])
    rows = conn.execute(
        "SELECT recorded_at, result_revision, payload "
        "FROM lock_in_decision_results WHERE decision_id=? "
        "ORDER BY recorded_at", (decision_id,)).fetchall()
    chosen = None
    for recorded_at, revision, payload_text in rows:
        if result_revision is not None and str(revision) != str(result_revision):
            continue
        chosen = (recorded_at, json.loads(payload_text or "{}"))
        break
    if chosen is None:
        conn.close()
        raise AssertionError("no stored result row to mutate")
    payload = chosen[1]
    mutate(payload)
    conn.execute(
        "UPDATE lock_in_decision_results SET payload=? "
        "WHERE decision_id=? AND recorded_at=?",
        (json.dumps(payload), decision_id, chosen[0]))
    conn.commit()
    conn.close()
    _refresh_fixture(fixture)


def _resolve(fixture, manifest=None):
    return wg.resolve_reference_manifest(
        manifest if manifest is not None else fixture["manifest"],
        evidence_kind="synthetic_fixture", base_dir=fixture["tmp"])


def _reasons(resolution):
    return [reason for item in (resolution.get("rejected") or [])
            for reason in (item.get("reasons") or [])]


def _all_event_reasons(resolution):
    """Reasons from both event-level rejections and manifest-level entries."""
    return _reasons(resolution)


def _canonical_event_reasons(evaluation):
    return _reasons(evaluation)


class D24WeeklyGradeRevisionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_saved_revision_one_resolves_with_and_without_reference(self):
        fixture = make_fixture(self.tmp / "saved1")
        output, rows = _persist_result(fixture)
        self.assertEqual(output["resultRevision"], 1)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["resultRevision"], 1)
        decision_id = _decision_id(fixture)
        db_path = Path(fixture["dbPath"])
        before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
        db = connect(db_path)
        try:
            before_count = len(wg._result_rows(db, decision_id))
        finally:
            db.close()

        res_no_ref = _resolve(fixture)
        self.assertEqual(res_no_ref["usableEvents"], 1)
        self.assertEqual(res_no_ref["rejected"], [])
        event = res_no_ref["canonicalEvents"][0]
        binding = event["canonicalBinding"]
        grade = binding["grade"]
        self.assertEqual(grade["resultRevision"], 1)
        self.assertEqual(grade["resultRevisionContractVersion"],
                         wg.GRADE_RESULT_REVISION_CONTRACT_VERSION)
        self.assertEqual(grade["resultIdentity"], row["resultIdentity"])
        self.assertEqual(grade["resultPersistence"], "persisted_result_row")
        self.assertEqual(grade["resultRevisionStatus"],
                         "visible_authoritative_at_cutoff")
        self.assertEqual(grade["resultRevisionBasis"],
                         "authoritative_visible_result_at_cutoff")
        self.assertTrue(wg._is_hex64(grade["resultRowSha256"]))
        self.assertTrue(wg._is_hex64(grade["resultPayloadSha256"]))
        self.assertEqual(grade["resultRecordedAt"], row["recordedAt"])
        self.assertEqual(grade["resultFinalizationCutoff"],
                         row["finalizationCutoff"])
        hash_key = f"gradeResultRevision:{decision_id}:1"
        self.assertEqual(res_no_ref["sourceRowHashes"][hash_key],
                         grade["resultRowSha256"])
        self.assertEqual(
            res_no_ref["sourceRowHashes"][f"latestResult:{decision_id}"],
            grade["resultRowSha256"])
        grading = event["gradingEvidence"]
        self.assertEqual(grading["resultRevisionId"], row["resultIdentity"])
        self.assertEqual(grading["resultRevision"], 1)
        self.assertEqual(grading["resultRowSha256"], grade["resultRowSha256"])
        self.assertEqual(grading["resultRecordedAt"], row["recordedAt"])
        self.assertEqual(grading["resultFinalizationCutoff"],
                         row["finalizationCutoff"])
        self.assertEqual(event["resultRevision"], 1)
        self.assertEqual(event["resultRevisionId"], row["resultIdentity"])
        self.assertEqual(event["resultRevisionContractVersion"],
                         wg.GRADE_RESULT_REVISION_CONTRACT_VERSION)
        self.assertEqual(event["resultPersistence"], "persisted_result_row")

        # Exact visible reference passes the structural fixture.
        explicit = copy.deepcopy(fixture["manifest"])
        explicit["events"][0]["gradeRevision"] = 1
        res_explicit = _resolve(fixture, explicit)
        self.assertEqual(res_explicit["usableEvents"], 1)
        self.assertEqual(res_explicit["rejected"], [])
        grade_explicit = (
            res_explicit["canonicalEvents"][0]["canonicalBinding"]["grade"])
        self.assertEqual(grade_explicit["resultRevision"], 1)
        self.assertEqual(grade_explicit["resultRevisionBasis"],
                         "revision_number")
        self.assertEqual(grade_explicit["resultRowSha256"],
                         grade["resultRowSha256"])

        # Exact identity (full, digest suffix, resultRevisionId, both) also passes.
        identity_formats = [
            ({"gradeRevisionId": row["resultIdentity"]}, "result_identity"),
            ({"gradeRevisionId": row["resultIdentity"].split(":")[-1]},
             "result_identity"),
            ({"resultRevisionId": row["resultIdentity"]}, "result_identity"),
            ({"gradeRevisionId": row["resultIdentity"], "gradeRevision": 1},
             "revision_number_and_identity"),
        ]
        for overrides, expected_basis in identity_formats:
            manifest = copy.deepcopy(fixture["manifest"])
            manifest["events"][0].update(overrides)
            resolution = _resolve(fixture, manifest)
            self.assertEqual(resolution["usableEvents"], 1, overrides)
            self.assertEqual(resolution["rejected"], [], overrides)
            resolved_grade = (
                resolution["canonicalEvents"][0]["canonicalBinding"]["grade"])
            self.assertEqual(resolved_grade["resultRevision"], 1)
            self.assertEqual(resolved_grade["resultRevisionBasis"],
                             expected_basis)
            self.assertEqual(resolved_grade["resultRowSha256"],
                             grade["resultRowSha256"])

        # Evaluation remains structural/diagnostic-only and non-mutating.
        evaluation = wg.evaluate_reference_manifest(
            explicit, evidence_kind="synthetic_fixture", base_dir=fixture["tmp"])
        self.assertTrue(evaluation["evaluated"])
        self.assertTrue(evaluation["passed"])
        self.assertEqual(evaluation["usableSavedEvents"], 1)
        self.assertFalse(evaluation["fullEvidencePass"])
        self.assertFalse(evaluation["realEvidenceBound"])
        self.assertFalse(evaluation["authoritativeEligible"])
        self.assertFalse(evaluation["activationAllowed"])
        self.assertTrue(evaluation["diagnosticOnly"])
        self.assertIn(row["resultIdentity"],
                      evaluation["binding"]["gradeResultIdentities"])
        self.assertEqual(
            evaluation["binding"]["sourceRowHashes"][hash_key],
            grade["resultRowSha256"])
        validation = wg.validate_weekly_gate_summary(evaluation)
        self.assertFalse(validation["realFullPass"])

        after_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
        self.assertEqual(before_sha, after_sha)
        db = connect(db_path)
        try:
            self.assertEqual(len(wg._result_rows(db, decision_id)),
                             before_count)
        finally:
            db.close()

    def test_unpersisted_reconstruction_and_unknown_references(self):
        fixture = make_fixture(self.tmp / "unpersisted")
        decision_id = _decision_id(fixture)
        # No persisted result exists: fresh recomputation is a diagnostic
        # reconstruction path with no invented revision number.
        res_no_ref = _resolve(fixture)
        self.assertEqual(res_no_ref["usableEvents"], 1)
        grade = res_no_ref["canonicalEvents"][0]["canonicalBinding"]["grade"]
        self.assertIsNone(grade["resultRevision"])
        self.assertEqual(grade["resultPersistence"],
                         "unpersisted_recomputation")
        self.assertEqual(grade["resultRevisionStatus"],
                         "reconstruction_no_visible_persisted_result")
        self.assertIsNone(grade["resultRowSha256"])
        self.assertIsNone(grade["resultRecordedAt"])
        fresh_identity = grade["resultIdentity"]
        self.assertTrue(fresh_identity.startswith("b07-result-idempotency-1:"))
        self.assertFalse(any(key.startswith(wg.GRADE_RESULT_ROW_HASH_PREFIX)
                             for key in res_no_ref["sourceRowHashes"]))

        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevision"] = 1
        res_number = _resolve(fixture, manifest)
        self.assertEqual(res_number["usableEvents"], 0)
        reasons = _all_event_reasons(res_number)
        self.assertIn("grade_result_revision_unknown", reasons)
        self.assertIn("grade_revision_number_mismatch", reasons)

        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevisionId"] = fresh_identity
        res_identity = _resolve(fixture, manifest)
        self.assertEqual(res_identity["usableEvents"], 1)
        identity_grade = (
            res_identity["canonicalEvents"][0]["canonicalBinding"]["grade"])
        self.assertIsNone(identity_grade["resultRevision"])
        self.assertEqual(identity_grade["resultRevisionBasis"],
                         "fresh_recomputation_identity")
        self.assertEqual(identity_grade["resultRevisionStatus"],
                         "reconstruction_declared_identity_matched_fresh")
        self.assertIsNone(identity_grade["resultRowSha256"])

        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevisionId"] = (
            "b07-result-idempotency-1:" + "0" * 64)
        res_unknown_identity = _resolve(fixture, manifest)
        self.assertEqual(res_unknown_identity["usableEvents"], 0)
        reasons = _all_event_reasons(res_unknown_identity)
        self.assertIn("grade_result_revision_unknown", reasons)
        self.assertIn("grade_revision_mismatch", reasons)

        # Once a persisted row exists, wrong references are classified precisely.
        _persist_result(fixture)
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevision"] = 2
        res_wrong_number = _resolve(fixture, manifest)
        self.assertEqual(res_wrong_number["usableEvents"], 0)
        reasons = _all_event_reasons(res_wrong_number)
        self.assertIn("grade_result_revision_unknown", reasons)
        self.assertIn("grade_revision_number_mismatch", reasons)

        for bad_number in ("not-a-number", True):
            manifest = copy.deepcopy(fixture["manifest"])
            manifest["events"][0]["gradeRevision"] = bad_number
            res_bad = _resolve(fixture, manifest)
            self.assertEqual(res_bad["usableEvents"], 0)
            self.assertIn("invalid_declared_grade_revision_number",
                          _all_event_reasons(res_bad))

        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevisionId"] = "f" * 64
        res_wrong_identity = _resolve(fixture, manifest)
        self.assertEqual(res_wrong_identity["usableEvents"], 0)
        reasons = _all_event_reasons(res_wrong_identity)
        self.assertIn("grade_result_revision_unknown", reasons)
        self.assertIn("grade_revision_mismatch", reasons)

        # Backward-compatible numeric resultRevision as identity reference.
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevisionId"] = "1"
        res_identity_numeric = _resolve(fixture, manifest)
        self.assertEqual(res_identity_numeric["usableEvents"], 1)
        self.assertEqual(
            res_identity_numeric["canonicalEvents"][0]["canonicalBinding"][
                "grade"]["resultRevision"], 1)

        # Non-mutation on rejected and accepted resolutions.
        db_path = Path(fixture["dbPath"])
        db = connect(db_path)
        try:
            self.assertEqual(
                len(wg._result_rows(db, decision_id)), 1)
            audit_rows = db.execute(
                "SELECT COUNT(*) FROM lock_in_decision_result_audit"
            ).fetchone()[0]
            self.assertEqual(audit_rows, 0)
        finally:
            db.close()

    def test_legacy_row_without_revision_number_never_invents_number(self):
        fixture = make_fixture(self.tmp / "legacy")
        decision_id = _decision_id(fixture)
        _persist_result(fixture)
        conn = sqlite3.connect(fixture["dbPath"])
        recorded_at, payload_text = conn.execute(
            "SELECT recorded_at, payload FROM lock_in_decision_results "
            "WHERE decision_id=?", (decision_id,)).fetchone()
        payload = json.loads(payload_text)
        payload.pop("resultRevision", None)
        conn.execute(
            "UPDATE lock_in_decision_results SET payload=?, result_revision=NULL "
            "WHERE decision_id=? AND recorded_at=?",
            (json.dumps(payload), decision_id, recorded_at))
        conn.commit()
        conn.close()
        _refresh_fixture(fixture)
        res_no_ref = _resolve(fixture)
        self.assertEqual(res_no_ref["usableEvents"], 1)
        grade = res_no_ref["canonicalEvents"][0]["canonicalBinding"]["grade"]
        self.assertIsNone(grade["resultRevision"])
        self.assertEqual(grade["resultPersistence"], "persisted_result_row")
        self.assertEqual(grade["resultRevisionStatus"],
                         "visible_authoritative_at_cutoff")
        self.assertTrue(wg._is_hex64(grade["resultRowSha256"]))
        self.assertIn(f"gradeResult:{decision_id}:{recorded_at}",
                      res_no_ref["sourceRowHashes"])
        self.assertFalse(any(":None" in key
                             for key in res_no_ref["sourceRowHashes"]))
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevision"] = 1
        res_number = _resolve(fixture, manifest)
        self.assertEqual(res_number["usableEvents"], 0)
        reasons = _all_event_reasons(res_number)
        self.assertIn("grade_result_revision_unknown", reasons)
        self.assertIn("grade_revision_number_mismatch", reasons)

    def test_future_recorded_and_out_of_time_results_classified(self):
        # Future-recorded: cutoff-visible evidence cutoff but executed after the
        # declared grade cutoff.
        fixture = make_fixture(self.tmp / "future-recorded")
        decision_id = _decision_id(fixture)
        _persist_result(fixture, now=GRADE_CUTOFF,
                        execution="2026-12-14T12:00:01+00:00")
        res_auto = _resolve(fixture)
        self.assertEqual(res_auto["usableEvents"], 0)
        reasons = _all_event_reasons(res_auto)
        self.assertIn("grade_result_recorded_after_cutoff", reasons)
        self.assertNotIn("grade_result_revision_out_of_time", reasons)
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevision"] = 1
        res_explicit = _resolve(fixture, manifest)
        self.assertEqual(res_explicit["usableEvents"], 0)
        self.assertIn("grade_result_recorded_after_cutoff",
                      _all_event_reasons(res_explicit))

        # Out-of-time: result evidence cutoff after the declared grade cutoff.
        fixture = make_fixture(self.tmp / "out-of-time")
        decision_id = _decision_id(fixture)
        _persist_result(fixture, now=EVAL_CUTOFF, execution=GRADE_CUTOFF)
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevision"] = 1
        res_explicit = _resolve(fixture, manifest)
        self.assertEqual(res_explicit["usableEvents"], 0)
        reasons = _all_event_reasons(res_explicit)
        self.assertIn("grade_result_revision_out_of_time", reasons)
        self.assertNotIn("grade_result_recorded_after_cutoff", reasons)
        res_auto = _resolve(fixture)
        self.assertEqual(res_auto["usableEvents"], 1)
        grade = res_auto["canonicalEvents"][0]["canonicalBinding"]["grade"]
        self.assertIsNone(grade["resultRevision"])
        self.assertEqual(grade["resultPersistence"],
                         "unpersisted_recomputation")
        self.assertEqual(grade["resultRevisionStatus"],
                         "reconstruction_no_cutoff_visible_result")
        self.assertIsNone(grade["resultRowSha256"])

        # Visibility at the declared cutoff vs current global authority: an
        # older revision superseded by a later-cutoff correction is still the
        # authoritative visible result at the earlier cutoff.
        fixture = make_fixture(self.tmp / "authority-vs-visibility")
        decision_id = _decision_id(fixture)
        _persist_result(fixture, now=GRADE_CUTOFF,
                        execution=REV1_RECORDED_AT)
        _add_appearance(fixture, game_id="g1", pts=15,
                        known=LATE_CORRECTION_KNOWN_AT)
        _persist_result(fixture, now=EVAL_CUTOFF, execution=EVAL_CUTOFF)
        manifest_early = copy.deepcopy(fixture["manifest"])
        manifest_early["events"][0]["gradeRevision"] = 1
        res_early = _resolve(fixture, manifest_early)
        self.assertEqual(res_early["usableEvents"], 1)
        grade_early = (
            res_early["canonicalEvents"][0]["canonicalBinding"]["grade"])
        self.assertEqual(grade_early["resultRevision"], 1)
        self.assertAlmostEqual(grade_early["realizedBestFpts"], 25.0)
        event = res_early["canonicalEvents"][0]
        history = event["canonicalBinding"]["grade"]
        # Resolve canonical history metadata through a fresh resolve of the
        # auto path and inspect the storedResultHistory details on the event
        # via the internal resolver contract.
        res_early_auto = _resolve(fixture)
        self.assertEqual(res_early_auto["usableEvents"], 1)
        self.assertEqual(
            res_early_auto["canonicalEvents"][0]["canonicalBinding"]["grade"][
                "resultRevision"], 1)
        # Inspect the canonical stored history directly.
        db = connect(fixture["dbPath"])
        try:
            entries, _raw = wg._canonical_result_history_rows(
                db, decision_id)
        finally:
            db.close()
        self.assertEqual([entry["resultRevision"] for entry in entries],
                         [1, 2])
        self.assertFalse(entries[0]["authoritativeCurrent"])
        self.assertTrue(entries[0]["supersededByLaterResult"])
        self.assertTrue(entries[1]["authoritativeCurrent"])
        self.assertFalse(entries[1]["supersededByLaterResult"])
        # Later grade cutoff sees the correction: revision 2 is authoritative.
        manifest_late = copy.deepcopy(fixture["manifest"])
        manifest_late["gradeCutoff"] = EVAL_CUTOFF
        manifest_late["events"][0]["gradeRevision"] = 2
        res_late = _resolve(fixture, manifest_late)
        self.assertEqual(res_late["usableEvents"], 1)
        grade_late = (
            res_late["canonicalEvents"][0]["canonicalBinding"]["grade"])
        self.assertEqual(grade_late["resultRevision"], 2)
        self.assertAlmostEqual(grade_late["realizedBestFpts"], 15.0)
        manifest_late_old = copy.deepcopy(manifest_late)
        manifest_late_old["events"][0]["gradeRevision"] = 1
        res_late_old = _resolve(fixture, manifest_late_old)
        self.assertEqual(res_late_old["usableEvents"], 0)
        self.assertIn("grade_result_revision_superseded_at_cutoff",
                      _all_event_reasons(res_late_old))
        manifest_early_later = copy.deepcopy(fixture["manifest"])
        manifest_early_later["events"][0]["gradeRevision"] = 2
        res_early_later = _resolve(fixture, manifest_early_later)
        self.assertEqual(res_early_later["usableEvents"], 0)
        self.assertIn("grade_result_revision_out_of_time",
                      _all_event_reasons(res_early_later))
        self.assertEqual(
            history["resultPersistence"], "persisted_result_row")

    def test_same_cutoff_correction_supersedes_earlier_revision(self):
        fixture = make_fixture(self.tmp / "same-cutoff")
        decision_id = _decision_id(fixture)
        _persist_result(fixture, now=GRADE_CUTOFF,
                        execution=REV1_RECORDED_AT)
        _add_appearance(fixture, game_id="g1", pts=15,
                        known=CORRECTION_KNOWN_AT)
        output2, rows = _persist_result(fixture, now=GRADE_CUTOFF,
                                        execution=GRADE_CUTOFF)
        self.assertEqual(output2["resultRevision"], 2)
        self.assertEqual([row["resultRevision"] for row in rows], [1, 2])
        self.assertEqual(rows[0]["finalizationCutoff"],
                         rows[1]["finalizationCutoff"])
        self.assertNotEqual(rows[0]["resultIdentity"],
                            rows[1]["resultIdentity"])

        manifest_rev1 = copy.deepcopy(fixture["manifest"])
        manifest_rev1["events"][0]["gradeRevision"] = 1
        res_rev1 = _resolve(fixture, manifest_rev1)
        self.assertEqual(res_rev1["usableEvents"], 0)
        self.assertEqual(
            _all_event_reasons(res_rev1),
            ["grade_result_revision_superseded_at_cutoff"])
        manifest_rev1["events"][0]["gradeRevisionId"] = rows[0]["resultIdentity"]
        res_rev1_identity = _resolve(fixture, manifest_rev1)
        self.assertEqual(res_rev1_identity["usableEvents"], 0)
        self.assertIn("grade_result_revision_superseded_at_cutoff",
                      _all_event_reasons(res_rev1_identity))

        manifest_rev2 = copy.deepcopy(fixture["manifest"])
        manifest_rev2["events"][0]["gradeRevision"] = 2
        res_rev2 = _resolve(fixture, manifest_rev2)
        self.assertEqual(res_rev2["usableEvents"], 1)
        grade2 = (
            res_rev2["canonicalEvents"][0]["canonicalBinding"]["grade"])
        self.assertEqual(grade2["resultRevision"], 2)
        self.assertEqual(grade2["resultIdentity"], rows[1]["resultIdentity"])
        self.assertAlmostEqual(grade2["realizedBestFpts"], 15.0)
        self.assertEqual(
            res_rev2["sourceRowHashes"][
                f"gradeResultRevision:{decision_id}:2"],
            grade2["resultRowSha256"])
        self.assertEqual(
            res_rev2["sourceRowHashes"][
                f"gradeResultRevision:{decision_id}:2"],
            res_rev2["sourceRowHashes"][
                f"latestResult:{decision_id}"])
        # Auto resolution selects the authoritative visible revision at cutoff.
        res_auto = _resolve(fixture)
        self.assertEqual(res_auto["usableEvents"], 1)
        self.assertEqual(
            res_auto["canonicalEvents"][0]["canonicalBinding"]["grade"][
                "resultRevision"], 2)
        self.assertAlmostEqual(
            res_auto["canonicalEvents"][0]["canonicalBinding"]["grade"][
                "realizedBestFpts"], 15.0)

    def test_stored_game_set_mismatch_and_contradictory_payload(self):
        fixture = make_fixture(self.tmp / "game-set")
        _persist_result(fixture)

        def _shrink_games(payload):
            payload["selectedGameIds"] = ["g1"]
            payload["eligibleGameIds"] = ["g1"]
            payload["weekly"]["selectedGameIds"] = ["g1"]
            payload["weekly"]["eligibleGameIds"] = ["g1"]
            payload["games"] = [game for game in payload["games"]
                                if str(game.get("gameId")) == "g1"]

        _mutate_result_payload(fixture, _shrink_games, result_revision=1)
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevision"] = 1
        res_game_set = _resolve(fixture, manifest)
        self.assertEqual(res_game_set["usableEvents"], 0)
        self.assertEqual(_all_event_reasons(res_game_set),
                         ["grade_result_game_set_mismatch"])

        fixture2 = make_fixture(self.tmp / "contradictory")
        _persist_result(fixture2)

        def _alter_outcome(payload):
            payload["weekly"]["realizedBestFpts"] = 999.0
            payload["weekly"]["beat"] = False

        _mutate_result_payload(fixture2, _alter_outcome, result_revision=1)
        manifest2 = copy.deepcopy(fixture2["manifest"])
        manifest2["events"][0]["gradeRevision"] = 1
        res_contradictory = _resolve(fixture2, manifest2)
        self.assertEqual(res_contradictory["usableEvents"], 0)
        self.assertEqual(_all_event_reasons(res_contradictory),
                         ["grade_result_contradictory"])

    def test_forged_stored_labels_and_valid_replay_labels(self):
        fixture = make_fixture(self.tmp / "forged")
        _persist_result(fixture)

        def _all_three(payload):
            payload["historicalReplay"] = True
            payload["authoritativeCurrent"] = True
            payload["supersededByLaterResult"] = True

        _mutate_result_payload(fixture, _all_three, result_revision=1)
        res_auto = _resolve(fixture)
        self.assertEqual(res_auto["usableEvents"], 0)
        self.assertEqual(_all_event_reasons(res_auto),
                         ["inconsistent_historical_replay_response_labels"])
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevision"] = 1
        res_explicit = _resolve(fixture, manifest)
        self.assertEqual(res_explicit["usableEvents"], 0)
        self.assertEqual(
            _all_event_reasons(res_explicit),
            ["inconsistent_historical_replay_response_labels"])

        for pair in (
                {"historicalReplay": True, "authoritativeCurrent": True},
                {"authoritativeCurrent": True,
                 "supersededByLaterResult": True}):
            fixture2 = make_fixture(
                self.tmp / ("forged-" + "-".join(sorted(pair))))
            _persist_result(fixture2)

            def _mutate(payload, values=pair):
                payload.update(values)

            _mutate_result_payload(fixture2, _mutate, result_revision=1)
            res_pair = _resolve(fixture2)
            self.assertEqual(res_pair["usableEvents"], 0)
            self.assertEqual(
                _all_event_reasons(res_pair),
                ["inconsistent_historical_replay_response_labels"])

        # Caller-supplied event storedResultView remains rejected.
        clean = make_fixture(self.tmp / "clean")
        _persist_result(clean)
        manifest = copy.deepcopy(clean["manifest"])
        manifest["events"][0]["storedResultView"] = {
            "historicalReplay": True,
            "authoritativeCurrent": True,
            "supersededByLaterResult": True,
        }
        res_view = _resolve(clean, manifest)
        self.assertEqual(res_view["usableEvents"], 0)
        self.assertIn("inconsistent_historical_replay_response_labels",
                      _all_event_reasons(res_view))

        # Distinguish visibility from current authority on a superseded row.
        two = make_fixture(self.tmp / "label-authority")
        _persist_result(two, now=GRADE_CUTOFF, execution=REV1_RECORDED_AT)
        _add_appearance(two, game_id="g1", pts=15,
                        known=LATE_CORRECTION_KNOWN_AT)
        _persist_result(two, now=EVAL_CUTOFF, execution=EVAL_CUTOFF)

        def _forged_current(payload):
            payload["historicalReplay"] = False
            payload["authoritativeCurrent"] = True
            payload["supersededByLaterResult"] = False

        _mutate_result_payload(two, _forged_current, result_revision=1)
        manifest_two = copy.deepcopy(two["manifest"])
        manifest_two["events"][0]["gradeRevision"] = 1
        res_forged_current = _resolve(two, manifest_two)
        self.assertEqual(res_forged_current["usableEvents"], 0)
        self.assertEqual(
            _all_event_reasons(res_forged_current),
            ["inconsistent_historical_replay_response_labels"])

        def _valid_superseded_labels(payload):
            payload["historicalReplay"] = True
            payload["authoritativeCurrent"] = False
            payload["supersededByLaterResult"] = True

        _mutate_result_payload(two, _valid_superseded_labels,
                               result_revision=1)
        manifest_two = copy.deepcopy(two["manifest"])
        manifest_two["events"][0]["gradeRevision"] = 1
        res_valid_labels = _resolve(two, manifest_two)
        self.assertEqual(res_valid_labels["usableEvents"], 1)
        self.assertEqual(
            res_valid_labels["canonicalEvents"][0]["canonicalBinding"]["grade"][
                "resultRevision"], 1)

    def test_reference_conflict_and_declared_row_hash_binding(self):
        fixture = make_fixture(self.tmp / "conflict")
        decision_id = _decision_id(fixture)
        _persist_result(fixture)
        manifest_rev1 = copy.deepcopy(fixture["manifest"])
        manifest_rev1["events"][0]["gradeRevision"] = 1
        resolution = _resolve(fixture, manifest_rev1)
        self.assertEqual(resolution["usableEvents"], 1)
        row_sha = resolution["sourceRowHashes"][
            f"gradeResultRevision:{decision_id}:1"]
        payload_sha = resolution["sourceRowHashes"][
            f"gradePayload:{decision_id}"]
        self.assertTrue(wg._is_hex64(row_sha))

        manifest_bound = copy.deepcopy(manifest_rev1)
        manifest_bound["sourceStore"]["rowHashes"] = {
            f"gradeResultRevision:{decision_id}:1": row_sha,
            f"gradePayload:{decision_id}": payload_sha,
        }
        res_bound = _resolve(fixture, manifest_bound)
        self.assertEqual(res_bound["usableEvents"], 1)
        self.assertEqual(
            res_bound["sourceRowHashVerification"]["verifiedCount"], 2)
        self.assertEqual(
            res_bound["sourceRowHashVerification"]["blockers"], [])
        manifest_bad = copy.deepcopy(manifest_bound)
        manifest_bad["sourceStore"]["rowHashes"][
            f"gradeResultRevision:{decision_id}:1"] = "0" * 64
        res_bad = _resolve(fixture, manifest_bad)
        self.assertEqual(res_bad["usableEvents"], 0)
        self.assertIn(
            f"source_row_hash_mismatch:gradeResultRevision:{decision_id}:1",
            _all_event_reasons(res_bad))

        # Two stored revisions: contradictory number/identity references.
        two = make_fixture(self.tmp / "two-rows")
        _persist_result(two, now=GRADE_CUTOFF, execution=REV1_RECORDED_AT)
        _add_appearance(two, game_id="g1", pts=15,
                        known=CORRECTION_KNOWN_AT)
        _, rows = _persist_result(two, now=GRADE_CUTOFF,
                                  execution=GRADE_CUTOFF)
        manifest = copy.deepcopy(two["manifest"])
        manifest["events"][0]["gradeRevision"] = 1
        manifest["events"][0]["gradeRevisionId"] = rows[1]["resultIdentity"]
        res_conflict = _resolve(two, manifest)
        self.assertEqual(res_conflict["usableEvents"], 0)
        self.assertEqual(
            _all_event_reasons(res_conflict),
            ["grade_result_revision_reference_conflict"])

        manifest = copy.deepcopy(two["manifest"])
        manifest["events"][0]["gradeRevision"] = 2
        manifest["events"][0]["gradeRevisionId"] = rows[0]["resultIdentity"]
        res_conflict_rev = _resolve(two, manifest)
        self.assertEqual(res_conflict_rev["usableEvents"], 0)
        self.assertEqual(
            _all_event_reasons(res_conflict_rev),
            ["grade_result_revision_reference_conflict"])

        manifest = copy.deepcopy(two["manifest"])
        manifest["events"][0]["gradeRevision"] = 3
        manifest["events"][0]["gradeRevisionId"] = rows[1]["resultIdentity"]
        res_conflict_unknown = _resolve(two, manifest)
        self.assertEqual(res_conflict_unknown["usableEvents"], 0)
        reasons = _all_event_reasons(res_conflict_unknown)
        self.assertIn("grade_result_revision_reference_conflict", reasons)
        self.assertIn("grade_revision_number_mismatch", reasons)

    def test_cli_entry_point_and_non_mutating_resolution(self):
        fixture = make_fixture(self.tmp / "cli")
        decision_id = _decision_id(fixture)
        output, rows = _persist_result(fixture)
        self.assertEqual(output["resultRevision"], 1)
        db_path = Path(fixture["dbPath"])
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevision"] = 1
        manifest_path = self.tmp / "d24-manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
        db = connect(db_path)
        try:
            before_results = len(wg._result_rows(db, decision_id))
            before_audit = db.execute(
                "SELECT COUNT(*) FROM lock_in_decision_result_audit"
            ).fetchone()[0]
        finally:
            db.close()

        out_path = self.tmp / "d24-cli-command.json"
        result = wg.cli_command(types.SimpleNamespace(
            input=manifest_path, evidence_kind="synthetic_fixture",
            output=out_path))
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["usableSavedEvents"], 1)
        self.assertFalse(result["fullEvidencePass"])
        self.assertTrue(out_path.is_file())
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["binding"]["resolvedBy"],
                         "weekly_gate.resolve_reference_manifest")
        saved_row_hash = saved["binding"]["sourceRowHashes"][
            f"gradeResultRevision:{decision_id}:1"]
        self.assertTrue(wg._is_hex64(saved_row_hash))
        self.assertEqual(
            saved_row_hash,
            result["binding"]["sourceRowHashes"][
                f"gradeResultRevision:{decision_id}:1"])
        self.assertEqual(rows[0]["resultRevision"], 1)

        cli_out = self.tmp / "d24-cli-subprocess.json"
        proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "weekly-lockin-evaluate", "--input", str(manifest_path),
             "--evidence-kind", "synthetic_fixture",
             "--output", str(cli_out)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli = json.loads(proc.stdout)
        self.assertEqual(cli["usableSavedEvents"], 1)
        self.assertTrue(cli["binding"]["sourceRowHashes"][
            f"gradeResultRevision:{decision_id}:1"])
        self.assertTrue(cli_out.is_file())

        # Rejected resolution is also non-mutating.
        manifest_bad = copy.deepcopy(fixture["manifest"])
        manifest_bad["events"][0]["gradeRevision"] = 2
        res_bad = _resolve(fixture, manifest_bad)
        self.assertEqual(res_bad["usableEvents"], 0)

        after_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
        self.assertEqual(before_sha, after_sha)
        db = connect(db_path)
        try:
            self.assertEqual(len(wg._result_rows(db, decision_id)),
                             before_results)
            after_audit = db.execute(
                "SELECT COUNT(*) FROM lock_in_decision_result_audit"
            ).fetchone()[0]
            self.assertEqual(after_audit, before_audit)
        finally:
            db.close()


# League season scope

LEAGUE_A = "1411448359499075584"
LEAGUE_B = "second-league"
SEASON = "2026"
WEIGHTS_A = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0}
WEIGHTS_B = {
    "pts": 3.0, "reb": 1.0, "ast": 1.5, "stl": 1.5, "blk": 1.5,
    "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0,
}


def _weights_hash(weights):
    return replay._scope_digest(
        {str(k): float(weights[k]) for k in sorted(weights)})


def _snapshot_body(*, league, roster, weights, season=SEASON,
                   issued="2026-12-01T10:00:00+00:00",
                   people=None, schedule_weeks=None, data_through="2026-11-30"):
    body = {
        "schemaVersion": 1, "modelVersion": VERSION,
        "scoringVersion": scoring_version(weights),
        "issuedAt": issued, "leagueId": league, "rosterId": roster,
        "scoringWeights": dict(weights),
        "people": copy.deepcopy(people or {}),
        "roster": [], "forecasts": {}, "results": {}, "forms": {},
        "sources": {}, "state": "partial", "currentWeek": 8,
        "dataThrough": data_through, "validation": None,
        "scheduleWeeksByDate": dict(schedule_weeks or {}),
    }
    if season is not _MISSING:
        body["season"] = season
    return body


_MISSING = object()


def _insert_snapshot(db, league, roster, issued, body):
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (str(league), str(roster), issued, service.pack(body)))
    db.commit()


def _season_scoped_played_row(day, *, game=None, player="p1", team="10", opponent="20",
                minutes=30.0, pts=20, known_from=None):
    row = {
        "game": game or f"g-{day}-{player}", "player": player,
        "date": day, "team": team, "opponent": opponent,
        "status": "played", "min": float(minutes), "starter": True,
        "fgm": 8, "fga": 17, "fg3m": 2, "fg3a": 5, "ftm": 2, "fta": 2,
        "oreb": 1, "dreb": 5, "reb": 6, "ast": 4, "stl": 1, "blk": 0,
        "tov": 1, "pf": 2, "tf": 0, "ff": 0, "pts": int(pts),
        "disciplineVerified": True,
    }
    if known_from:
        row["known_from"] = known_from
    return row


def _team_row(game, day, team, opponent, pace=100.0):
    return {
        "game": game, "date": day, "team": team, "opponent": opponent,
        "pace": pace, "off_rating": 114.0, "def_rating": 108.0,
        "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
        "opp_fta_per100": 20.0,
    }


def _seed_minimal_history(db, day="2026-11-01", *, team="10", opponent="20"):
    row = _season_scoped_played_row(day, player="12345", team=team, opponent=opponent,
                      known_from="2026-11-02T12:00:00+00:00")
    service._save_appearances(db, [row], "2026-11-02T12:00:00+00:00")
    service._save_team_games(
        db, [_team_row(row["game"], day, team, opponent),
             _team_row(row["game"], day, opponent, team)],
        "2026-11-02T12:00:00+00:00")
    db.commit()
    return row


class ScopedSnapshotScoringTest(unittest.TestCase):
    def _two_league_db(self, tmp):
        db = service.connect(Path(tmp) / "scoped.db")
        _insert_snapshot(
            db, LEAGUE_A, "R1", "2026-12-01T10:00:00+00:00",
            _snapshot_body(league=LEAGUE_A, roster="R1", weights=WEIGHTS_A,
                           issued="2026-12-01T10:00:00+00:00",
                           people={"p0": {"id": "p0", "team": "DEN",
                                          "nbaTeamId": "10"}}))
        _insert_snapshot(
            db, LEAGUE_B, "R2", "2026-12-01T11:00:00+00:00",
            _snapshot_body(league=LEAGUE_B, roster="R2", weights=WEIGHTS_B,
                           issued="2026-12-01T11:00:00+00:00",
                           people={"p0": {"id": "p0", "team": "BOS",
                                          "nbaTeamId": "20"}}))
        return db

    def test_evidence_scoring_scoped_by_requested_league_and_exact_provenance(self):
        with TemporaryDirectory() as tmp:
            db = self._two_league_db(tmp)
            try:
                index = replay.EvidenceIndex(db)
                origin = "2026-12-02T12:00:00Z"
                common = dict(
                    origin=origin, target_date="2026-12-02",
                    calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                first = index.evidence(
                    **common, league=LEAGUE_A, season=SEASON)
                self.assertEqual(first["scoring"], WEIGHTS_A)
                meta = first["scoringProvenance"]
                self.assertEqual(meta["source"], "origin_snapshot")
                self.assertEqual(meta["leagueId"], LEAGUE_A)
                self.assertEqual(meta["season"], SEASON)
                self.assertEqual(meta["rosterId"], "R1")
                self.assertEqual(meta["snapshotIssuedAt"],
                                 "2026-12-01T10:00:00+00:00")
                self.assertEqual(meta["scoringVersion"],
                                 scoring_version(WEIGHTS_A))
                self.assertEqual(meta["scoringWeightsSha256"],
                                 _weights_hash(WEIGHTS_A))
                self.assertEqual(meta["snapshotScoringVersion"],
                                 scoring_version(WEIGHTS_A))
                self.assertRegex(meta["snapshotDigest"], r"^[0-9a-f]{64}$")
                self.assertRegex(meta["observationDigest"], r"^[0-9a-f]{64}$")
                self.assertTrue(meta["strictPointInTime"])
                self.assertEqual(meta["scoringMode"], "origin_snapshot")
                self.assertEqual(meta["configurationClass"],
                                 "historical_origin_snapshot")
                self.assertEqual(first["evidenceScope"]["leagueId"], LEAGUE_A)
                self.assertEqual(first["evidenceScope"]["season"], SEASON)
                self.assertEqual(first["evidenceScope"]["rosterId"], "R1")
                self.assertTrue(
                    first["evidenceScope"]["scoringStrictPointInTime"])

                second = index.evidence(
                    **common, league=LEAGUE_B, season=SEASON)
                self.assertEqual(second["scoring"], WEIGHTS_B)
                self.assertEqual(second["scoringProvenance"]["leagueId"],
                                 LEAGUE_B)
                self.assertEqual(second["scoringProvenance"]["rosterId"], "R2")
                self.assertEqual(
                    second["scoringProvenance"]["snapshotIssuedAt"],
                    "2026-12-01T11:00:00+00:00")
                self.assertEqual(
                    second["scoringProvenance"]["scoringWeightsSha256"],
                    _weights_hash(WEIGHTS_B))

                # No requested league + multiple eligible leagues = ambiguous.
                no_league = index.evidence(
                    **common, season=SEASON,
                    fallback_weights={"pts": 9.0})
                self.assertEqual(no_league["scoring"], {"pts": 9.0})
                fallback_meta = no_league["scoringProvenance"]
                self.assertFalse(fallback_meta["strictPointInTime"])
                self.assertEqual(fallback_meta["source"],
                                 "predeclared_default_fallback_no_origin_snapshot")
                self.assertEqual(fallback_meta["selectionReason"],
                                 "AMBIGUOUS_LEAGUE_SNAPSHOTS_NO_REQUESTED_LEAGUE")
                self.assertIn("NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS",
                              no_league["approximations"])
                unavailable = index.evidence(**common, season=SEASON)
                self.assertIsNone(unavailable["scoring"])
                self.assertFalse(
                    unavailable["scoringProvenance"]["strictPointInTime"])
                self.assertEqual(
                    unavailable["scoringProvenance"]["reason"],
                    "AMBIGUOUS_LEAGUE_SNAPSHOTS_NO_REQUESTED_LEAGUE")

                # Requested league with no matching snapshot never borrows B.
                absent = index.evidence(
                    **common, league="absent-league", season=SEASON,
                    fallback_weights={"pts": 7.0})
                self.assertEqual(absent["scoring"], {"pts": 7.0})
                self.assertFalse(absent["scoringProvenance"]["strictPointInTime"])
                self.assertEqual(absent["scoringProvenance"]["selectionReason"],
                                 "NO_SNAPSHOT_FOR_REQUESTED_LEAGUE")
                self.assertEqual(absent["scoringProvenance"]["candidateRejections"],
                                 {"SNAPSHOT_LEAGUE_MISMATCH": 2})
            finally:
                db.close()

    def test_ambiguous_without_league_does_not_cross_certify_and_single_league_compatible(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "single.db")
            try:
                # Single-league legacy snapshot (no season field) remains
                # compatible when the request omits league/season.
                body = _snapshot_body(
                    league=LEAGUE_A, roster="R1", weights=WEIGHTS_A,
                    season=_MISSING, data_through="2026-11-30",
                    schedule_weeks={"2026-12-01": 8})
                _insert_snapshot(db, LEAGUE_A, "R1",
                                 "2026-12-01T10:00:00+00:00", body)
                index = replay.EvidenceIndex(db)
                evidence = index.evidence(
                    "2026-12-02T12:00:00Z", target_date="2026-12-02",
                    calibration_mode="none", include_team=False,
                    include_role_events=False, include_injuries=False,
                    include_schedule=False)
                self.assertEqual(evidence["scoring"], WEIGHTS_A)
                meta = evidence["scoringProvenance"]
                self.assertEqual(meta["source"], "origin_snapshot")
                self.assertEqual(meta["leagueId"], LEAGUE_A)
                self.assertEqual(meta["season"], SEASON)
                self.assertEqual(meta["seasonBasis"], "inferred_content_dates")
                self.assertFalse(meta["seasonProvisional"])
                self.assertTrue(meta["strictPointInTime"])
            finally:
                db.close()

    def test_same_league_later_scoring_correction_before_after_and_cache_order(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "correction.db")
            try:
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-01T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights=WEIGHTS_A,
                                   issued="2026-12-01T10:00:00+00:00"))
                corrected = {**WEIGHTS_A, "pts": 1.5, "bonus_pt_40p": 2.5}
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-03T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights=corrected,
                                   issued="2026-12-03T10:00:00+00:00"))
                index = replay.EvidenceIndex(db)
                before = index.evidence(
                    "2026-12-02T12:00:00Z", target_date="2026-12-02",
                    league=LEAGUE_A, season=SEASON, calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                after = index.evidence(
                    "2026-12-04T12:00:00Z", target_date="2026-12-04",
                    league=LEAGUE_A, season=SEASON, calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                self.assertEqual(before["scoring"], WEIGHTS_A)
                self.assertEqual(after["scoring"], corrected)
                self.assertEqual(before["scoringProvenance"]["snapshotIssuedAt"],
                                 "2026-12-01T10:00:00+00:00")
                self.assertEqual(after["scoringProvenance"]["snapshotIssuedAt"],
                                 "2026-12-03T10:00:00+00:00")
                self.assertNotEqual(
                    before["scoringProvenance"]["snapshotDigest"],
                    after["scoringProvenance"]["snapshotDigest"])
                self.assertEqual(after["scoringProvenance"]["scoringWeightsSha256"],
                                 _weights_hash(corrected))
                weights, meta = replay.weights_and_meta_from_snapshot(
                    db, "2026-12-02T12:00:00Z", fallback_weights={"pts": 9.0},
                    league=LEAGUE_A, season=SEASON)
                self.assertEqual(weights, WEIGHTS_A)
                self.assertEqual(meta["leagueId"], LEAGUE_A)
                self.assertTrue(meta["strictPointInTime"])

                # Cache key includes requested scope and revision: two cases
                # sharing origin/target but different leagues never collide.
                case_a = {"caseId": "a", "origin": "2026-12-02T12:00:00Z",
                          "targetDate": "2026-12-02", "gameId": "g1",
                          "playerId": "p1", "league": LEAGUE_A,
                          "season": SEASON}
                case_b = {**case_a, "caseId": "b", "league": LEAGUE_B}
                _insert_snapshot(
                    db, LEAGUE_B, "R2", "2026-12-01T11:00:00+00:00",
                    _snapshot_body(league=LEAGUE_B, roster="R2",
                                   weights=WEIGHTS_B,
                                   issued="2026-12-01T11:00:00+00:00"))
                index2 = replay.EvidenceIndex(db)
                provider2 = replay.ReleasedProductionComparatorProvider(index2)
                ev_b = provider2._evidence_for_case(case_b, WEIGHTS_B)
                ev_a = provider2._evidence_for_case(case_a, WEIGHTS_A)
                self.assertEqual(ev_a["scoring"], WEIGHTS_A)
                self.assertEqual(ev_b["scoring"], WEIGHTS_B)
                self.assertEqual(ev_a["scoringProvenance"]["leagueId"], LEAGUE_A)
                self.assertEqual(ev_b["scoringProvenance"]["leagueId"], LEAGUE_B)
                self.assertNotEqual(provider2._evidence_key(case_a, WEIGHTS_A),
                                    provider2._evidence_key(case_b, WEIGHTS_B))
                # Same call order/repeat resolves identically.
                self.assertEqual(
                    provider2._evidence_for_case(case_a, WEIGHTS_A)["scoring"],
                    WEIGHTS_A)
            finally:
                db.close()

    def test_roster_ids_same_league_deterministic_and_no_foreign_league(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "rosters.db")
            try:
                people_a = {"p0": {"id": "p0", "team": "DEN",
                                   "nbaTeamId": "10"}}
                people_b = {"p0": {"id": "p0", "team": "BOS",
                                   "nbaTeamId": "20"}}
                people_foreign = {"p0": {"id": "p0", "team": "MIA",
                                         "nbaTeamId": "30"}}
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-01T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights=WEIGHTS_A,
                                   issued="2026-12-01T10:00:00+00:00",
                                   people=people_a))
                _insert_snapshot(
                    db, LEAGUE_A, "R2", "2026-12-02T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R2",
                                   weights={"pts": 2.0},
                                   issued="2026-12-02T10:00:00+00:00",
                                   people=people_b))
                _insert_snapshot(
                    db, LEAGUE_B, "R9", "2026-12-03T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_B, roster="R9",
                                   weights={"pts": 9.0},
                                   issued="2026-12-03T10:00:00+00:00",
                                   people=people_foreign))
                index = replay.EvidenceIndex(db)
                origin = "2026-12-04T12:00:00Z"
                evidence = index.evidence(
                    origin, target_date="2026-12-04", league=LEAGUE_A,
                    season=SEASON, roster="R1", calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                # Latest same-league snapshot (other roster) is allowed and
                # deterministic; the later foreign league is never selected.
                self.assertEqual(evidence["scoring"], {"pts": 2.0})
                meta = evidence["scoringProvenance"]
                self.assertEqual(meta["leagueId"], LEAGUE_A)
                self.assertEqual(meta["rosterId"], "R2")
                self.assertEqual(meta["requestedRoster"], "R1")
                self.assertFalse(meta["rosterMatch"])
                self.assertIn(
                    "LEAGUE_SNAPSHOT_FROM_ANOTHER_ROSTER_SAME_LEAGUE",
                    meta["approximationLabels"])
                self.assertEqual(evidence["peopleAtOrigin"]["p0"]["team"], "BOS")
                self.assertNotIn("MIA", json.dumps(evidence["peopleAtOrigin"]))
                self.assertEqual(evidence["sources"]["identity"]["leagueId"],
                                 LEAGUE_A)
                self.assertEqual(evidence["sources"]["identity"]["snapshotRosterId"],
                                 "R2")
                again = replay.EvidenceIndex(db).evidence(
                    origin, target_date="2026-12-04", league=LEAGUE_A,
                    season=SEASON, roster="R1", calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                self.assertEqual(again["scoring"], evidence["scoring"])
                self.assertEqual(again["scoringProvenance"]["snapshotDigest"],
                                 meta["snapshotDigest"])
            finally:
                db.close()

        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "roster_tie.db")
            try:
                issued = "2026-12-01T10:00:00+00:00"
                _insert_snapshot(
                    db, LEAGUE_A, "R1", issued,
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights={"pts": 1.0}, issued=issued))
                _insert_snapshot(
                    db, LEAGUE_A, "R2", issued,
                    _snapshot_body(league=LEAGUE_A, roster="R2",
                                   weights={"pts": 2.0}, issued=issued))
                index = replay.EvidenceIndex(db)
                # Same issuance with conflicting weights is rejected unless
                # the requested roster disambiguates deterministically.
                conflict = index.scoring_at(
                    "2026-12-02T12:00:00Z", fallback_weights={"pts": 9.0},
                    league=LEAGUE_A, season=SEASON)
                self.assertEqual(conflict[0], {"pts": 9.0})
                self.assertEqual(conflict[1]["selectionReason"],
                                 "SNAPSHOT_SCORING_CONFLICT_AT_ORIGIN")
                preferred = index.scoring_at(
                    "2026-12-02T12:00:00Z", league=LEAGUE_A, season=SEASON,
                    roster="R1")
                self.assertEqual(preferred[0], {"pts": 1.0})
                self.assertEqual(preferred[1]["rosterId"], "R1")
                self.assertTrue(preferred[1]["rosterMatch"])
            finally:
                db.close()

    def test_explicit_scoring_override_is_labelled_alternate_not_strict(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "override.db")
            try:
                index = replay.EvidenceIndex(db)
                alternate = {**WEIGHTS_A, "pts": 4.0,
                             "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0}
                for claimed in ("origin_snapshot", "verified_strict_snapshot",
                                {"source": "origin_snapshot",
                                 "strictPointInTime": True}):
                    evidence = index.evidence(
                        "2026-12-02T12:00:00Z", target_date="2026-12-02",
                        scoring_weights=alternate,
                        scoring_provenance=claimed,
                        league=LEAGUE_A, season=SEASON,
                        calibration_mode="none", include_team=False,
                        include_role_events=False, include_injuries=False,
                        include_schedule=False)
                    meta = evidence["scoringProvenance"]
                    self.assertEqual(evidence["scoring"], alternate)
                    self.assertFalse(meta["strictPointInTime"])
                    self.assertEqual(meta["configurationClass"],
                                     "explicit_alternate_scoring")
                    self.assertEqual(meta["scoringMode"], "explicit_override")
                    self.assertTrue(meta["strictClaimRejected"])
                    self.assertEqual(meta["scoringWeightsSha256"],
                                     _weights_hash(alternate))
                    self.assertEqual(meta["approximation"],
                                     "EXPLICIT_SCORING_STRICT_CLAIM_UNVERIFIED")
                    self.assertIn("EXPLICIT_SCORING_STRICT_CLAIM_UNVERIFIED",
                                  evidence["approximations"])
                    self.assertIsNone(meta["snapshotIssuedAt"])
                    self.assertFalse(evidence["strictProspective"])
                benign = index.evidence(
                    "2026-12-02T12:00:00Z", target_date="2026-12-02",
                    scoring_weights=alternate,
                    scoring_provenance="predeclared_alternate_experiment",
                    league=LEAGUE_A, season=SEASON, calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                self.assertFalse(
                    benign["scoringProvenance"]["strictPointInTime"])
                self.assertEqual(
                    benign["scoringProvenance"]["configurationClass"],
                    "explicit_alternate_scoring")
                self.assertFalse(
                    benign["scoringProvenance"]["strictClaimRejected"])
                self.assertEqual(
                    benign["scoringProvenance"]["source"],
                    "predeclared_alternate_experiment")
                # Exact Sleeper bonus and strict-beat semantics preserved.
                line = {
                    "pts": 45, "ast": 12, "reb": 12, "oreb": 2, "dreb": 10,
                    "blk": 3, "stl": 2, "tov": 1, "fgm": 15, "fga": 25,
                    "fg3m": 5, "fg3a": 10, "ftm": 10, "fta": 10,
                }
                base_score = score(line, alternate)
                self.assertAlmostEqual(
                    base_score,
                    45 * 4.0 + 12 * 1.0 + 12 * 1.0 + 3 * 2.0 + 2 * 2.0 + 2.5)
                self.assertAlmostEqual(score({**line, "pts": 50}, alternate)
                                       - base_score, 5.0 * 4.0 + 5.0)
                strict = __import__("fantasy_projections.model",
                                    fromlist=["comparisons"]).comparisons(
                    [{"gameId": "gx", "week": 8,
                      "forecastBasis": "assumes_playing",
                      "_draws": [20, 20, 20, 20]}], 20.0, 8)
                self.assertEqual(strict[0]["games"][0]["pBeatsScoreIfPlays"], 0.0)
            finally:
                db.close()

    def test_season_mismatch_and_legacy_inference_rules(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "seasons.db")
            try:
                # Explicit declared season mismatch is excluded.
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2025-12-01T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights=WEIGHTS_A, season="2025",
                                   issued="2025-12-01T10:00:00+00:00"))
                index = replay.EvidenceIndex(db)
                mismatch = index.scoring_at(
                    "2026-12-02T12:00:00Z", fallback_weights={"pts": 9.0},
                    league=LEAGUE_A, season=SEASON)
                self.assertEqual(mismatch[0], {"pts": 9.0})
                self.assertEqual(mismatch[1]["selectionReason"],
                                 "NO_SNAPSHOT_FOR_REQUESTED_SEASON")
                self.assertEqual(
                    mismatch[1]["candidateRejections"],
                    {"SNAPSHOT_SEASON_MISMATCH": 1})
                # Legacy missing season whose stored content is far from the
                # requested season is rejected, not silently certified.
                _insert_snapshot(
                    db, LEAGUE_B, "R2", "2026-12-01T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_B, roster="R2",
                                   weights=WEIGHTS_B, season=_MISSING,
                                   issued="2026-12-01T10:00:00+00:00",
                                   data_through="2024-12-01",
                                   schedule_weeks={"2024-12-01": 8}))
                index = replay.EvidenceIndex(db)
                far = index.scoring_at(
                    "2026-12-02T12:00:00Z", fallback_weights={"pts": 9.0},
                    league=LEAGUE_B, season=SEASON)
                self.assertEqual(far[0], {"pts": 9.0})
                self.assertEqual(far[1]["selectionReason"],
                                 "NO_SNAPSHOT_FOR_REQUESTED_SEASON")
                self.assertEqual(
                    far[1]["candidateRejections"].get(
                        "SNAPSHOT_INFERRED_SEASON_MISMATCH"), 1)
                # Legacy missing season with matching stored content season is
                # inferred (not provisional) for the same league/season.
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-02T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights={"pts": 2.0}, season=_MISSING,
                                   issued="2026-12-02T10:00:00+00:00",
                                   data_through="2026-11-30",
                                   schedule_weeks={"2026-12-01": 8}))
                index = replay.EvidenceIndex(db)
                inferred = index.scoring_at(
                    "2026-12-03T12:00:00Z", league=LEAGUE_A, season=SEASON)
                self.assertEqual(inferred[0], {"pts": 2.0})
                self.assertEqual(inferred[1]["seasonBasis"],
                                 "inferred_content_dates")
                self.assertFalse(inferred[1]["seasonProvisional"])
                self.assertTrue(inferred[1]["strictPointInTime"])
            finally:
                db.close()

        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "legacy.db")
            try:
                # Legacy snapshot with no declared/content season but issued
                # inside the requested-season window uses an explicit
                # provisional same-league fallback label.
                body = _snapshot_body(
                    league=LEAGUE_A, roster="R1", weights=WEIGHTS_A,
                    season=_MISSING, issued="2026-12-01T10:00:00+00:00",
                    data_through=None, schedule_weeks={})
                _insert_snapshot(db, LEAGUE_A, "R1",
                                 "2026-12-01T10:00:00+00:00", body)
                index = replay.EvidenceIndex(db)
                provisional = index.scoring_at(
                    "2026-12-02T12:00:00Z", league=LEAGUE_A, season="2027")
                self.assertEqual(provisional[0], WEIGHTS_A)
                meta = provisional[1]
                self.assertTrue(meta["seasonProvisional"])
                self.assertTrue(meta["seasonInferred"])
                self.assertIsNone(meta["snapshotSeason"])
                self.assertEqual(
                    meta["seasonMatchedBy"],
                    "provisional_requested_season_legacy_missing_season")
                self.assertIn("LEGACY_SNAPSHOT_SEASON_PROVISIONAL_SAME_LEAGUE",
                              meta["approximationLabels"])
                outside = index.scoring_at(
                    "2031-01-02T12:00:00Z", fallback_weights={"pts": 9.0},
                    league=LEAGUE_A, season="2031")
                self.assertEqual(outside[0], {"pts": 9.0})
                self.assertEqual(outside[1]["selectionReason"],
                                 "NO_SNAPSHOT_FOR_REQUESTED_SEASON")
                self.assertIn(
                    "SNAPSHOT_SEASON_UNVERIFIABLE_OR_OUTSIDE_REQUESTED_WINDOW",
                    outside[1]["candidateRejections"])
                # Row/body league conflict is rejected rather than claimed.
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("conflict-league", "R1",
                            "2026-12-04T10:00:00+00:00",
                            service.pack(_snapshot_body(
                                league=LEAGUE_B, roster="R1",
                                weights=WEIGHTS_B))))
                db.commit()
                conflict_index = replay.EvidenceIndex(db)
                conflicted = conflict_index.scoring_at(
                    "2026-12-05T12:00:00Z", fallback_weights={"pts": 9.0},
                    league="conflict-league", season=SEASON)
                self.assertEqual(conflicted[0], {"pts": 9.0})
                self.assertIn("SNAPSHOT_LEAGUE_ID_CONFLICT",
                              conflicted[1]["candidateRejections"])
            finally:
                db.close()


class ScopedCalendarResolutionTest(unittest.TestCase):
    def _db_with_boundaries(self, tmp):
        db = service.connect(Path(tmp) / "calendar.db")
        row_2025 = [{
            "week": 1, "startAt": "2025-11-01T00:00:00Z",
            "endAt": "2025-11-08T00:00:00Z"}]
        row_2026 = [{
            "week": 8, "startAt": "2026-12-01T00:00:00Z",
            "endAt": "2026-12-08T00:00:00Z"}]
        rev2025 = schedule.import_boundaries(
            db, league="1", season="2025", boundaries=row_2025,
            known_from="2025-11-01T00:00:00Z",
            observed_at="2025-10-31T12:00:00Z",
            source="sleeper_matchup_calendar", verified=True,
            source_version="calendar-2025-v1")
        rev2026 = schedule.import_boundaries(
            db, league="1", season="2026", boundaries=row_2026,
            known_from="2026-11-01T00:00:00Z",
            observed_at="2026-10-31T12:00:00Z",
            source="sleeper_matchup_calendar", verified=True,
            source_version="calendar-2026-v1")
        other = schedule.import_boundaries(
            db, league="2", season="2025", boundaries=[{
                "week": 1, "startAt": "2025-11-02T00:00:00Z",
                "endAt": "2025-11-09T00:00:00Z"}],
            known_from="2025-11-01T00:00:00Z",
            source="sleeper_matchup_calendar", verified=True)
        return db, rev2025, rev2026, other

    def test_boundary_origin_matches_canonical_scoped_resolver_and_keeps_history(self):
        with TemporaryDirectory() as tmp:
            db, rev2025, rev2026, other = self._db_with_boundaries(tmp)
            try:
                origin = "2026-12-02T12:00:00Z"
                index = replay.EvidenceIndex(db)
                resolved_2025 = index._boundary_at_origin(origin, "1", "2025")
                canonical_2025 = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2025", cutoff=origin)
                self.assertIsNotNone(resolved_2025)
                self.assertEqual(resolved_2025["revisionId"], rev2025["revisionId"])
                self.assertEqual(resolved_2025["revisionId"],
                                 canonical_2025["revisionId"])
                self.assertEqual(resolved_2025["season"], "2025")
                self.assertEqual(
                    [row["week"] for row in resolved_2025["boundaries"]],
                    [row["week"] for row in
                     schedule.boundaries_for_cutoff(
                         db, league="1", season="2025", cutoff=origin)])
                self.assertEqual(resolved_2025["source"],
                                 "sleeper_matchup_calendar")
                self.assertTrue(resolved_2025["verified"])
                self.assertFalse(resolved_2025["provisional"])
                self.assertEqual(resolved_2025["sourceVersion"],
                                 "calendar-2025-v1")
                self.assertEqual(resolved_2025["observedAt"],
                                 "2025-10-31T12:00:00+00:00")
                self.assertEqual(resolved_2025["payloadHash"],
                                 rev2025["payloadHash"])
                self.assertEqual(resolved_2025["knownFrom"],
                                 "2025-11-01T00:00:00+00:00")

                resolved_2026 = index._boundary_at_origin(origin, "1", "2026")
                self.assertEqual(resolved_2026["revisionId"],
                                 rev2026["revisionId"])
                self.assertEqual(
                    [row["week"] for row in resolved_2026["boundaries"]], [8])
                # Different league/season isolation.
                self.assertEqual(
                    index._boundary_at_origin(origin, "2", "2025")["revisionId"],
                    other["revisionId"])
                self.assertIsNone(index._boundary_at_origin(origin, "2", "2026"))
                self.assertIsNone(index._boundary_at_origin(origin, "1", "2024"))
                # Earlier cutoff: 2026 revision not known yet; 2025 remains.
                early = "2026-10-01T12:00:00Z"
                self.assertEqual(
                    index._boundary_at_origin(early, "1", "2025")["revisionId"],
                    rev2025["revisionId"])
                self.assertIsNone(index._boundary_at_origin(early, "1", "2026"))
                self.assertEqual(
                    schedule.boundaries_for_cutoff(
                        db, league="1", season="2026", cutoff=early), [])
                # Older-season correction preserves revisions by cutoff.
                corrected = schedule.import_boundaries(
                    db, league="1", season="2025", boundaries=[{
                        "week": 1, "startAt": "2025-11-01T00:00:00Z",
                        "endAt": "2025-11-09T00:00:00Z"}],
                    known_from="2026-12-01T18:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-2025-v2",
                    revision_id="rev-2025-corrected")
                index2 = replay.EvidenceIndex(db)
                latest = index2._boundary_at_origin(origin, "1", "2025")
                self.assertEqual(latest["revisionId"], corrected["revisionId"])
                self.assertEqual(latest["sourceVersion"], "calendar-2025-v2")
                self.assertEqual(latest["boundaries"][0]["endAt"],
                                 "2025-11-09T00:00:00+00:00")
                before_correction = index2._boundary_at_origin(
                    "2026-11-15T12:00:00Z", "1", "2025")
                self.assertEqual(before_correction["revisionId"],
                                 rev2025["revisionId"])
                self.assertEqual(before_correction["boundaries"][0]["endAt"],
                                 "2025-11-08T00:00:00+00:00")
                self.assertEqual(
                    index2._boundary_at_origin(origin, "1", "2025")["revisionId"],
                    schedule.boundary_revision_for_cutoff(
                        db, league="1", season="2025",
                        cutoff=origin)["revisionId"])
            finally:
                db.close()

    def test_schedule_at_scope_postponement_one_game_week_and_missing_calendar(self):
        with TemporaryDirectory() as tmp:
            db, rev2025, rev2026, _other = self._db_with_boundaries(tmp)
            try:
                schedule.store_schedule_revision(
                    db, {
                        "season": "2025",
                        "games": [{
                            "gameId": "0022500001", "week": 1,
                            "date": "2025-11-02",
                            "tipoff": "2025-11-02T23:00:00Z",
                            "home": "DEN", "away": "LAL", "status": 1,
                            "source": "synthetic_local_fixture"}],
                        "teams": {"10": "DEN", "20": "LAL"},
                        "source": "synthetic_local_fixture",
                    }, source="synthetic_local_fixture",
                    known_from="2025-10-20T00:00:00Z", season="2025",
                    recorded_at="2025-10-20T00:00:00Z")
                schedule.store_schedule_revision(
                    db, {
                        "season": "2026",
                        "games": [
                            # Postponed game moved via verified tipoff across
                            # the week boundary (was 2026-11-30 in week 7,
                            # actually played 2026-12-02 in boundary week 8).
                            {"gameId": "0022600001", "week": 7,
                             "date": "2026-11-30",
                             "tipoff": "2026-12-01T00:30:00Z",
                             "verifiedTipoff": "2026-12-02T00:00:00Z",
                             "verifiedTipoffSource": "nba_official_record",
                             "postponed": True, "rescheduled": True,
                             "home": "DEN", "away": "LAL", "status": 1,
                             "source": "synthetic_local_fixture"},
                            # Single-game week 8 roster (one-game week).
                            {"gameId": "0022600002", "week": 7,
                             "date": "2026-12-03",
                             "tipoff": "2026-12-04T00:00:00Z",
                             "home": "DEN", "away": "BOS", "status": 1,
                             "source": "synthetic_local_fixture"}],
                        "teams": {"10": "DEN", "20": "LAL", "30": "BOS"},
                        "source": "synthetic_local_fixture",
                    }, source="synthetic_local_fixture",
                    known_from="2026-11-15T00:00:00Z", season="2026",
                    recorded_at="2026-11-15T00:00:00Z")
                index = replay.EvidenceIndex(db)
                origin = "2026-12-02T12:00:00Z"
                resolved_2025 = index.schedule_at(
                    origin, league="1", season="2025")
                self.assertTrue(resolved_2025["available"])
                self.assertEqual(resolved_2025["season"], "2025")
                self.assertEqual(resolved_2025["boundaryRevisionId"],
                                 rev2025["revisionId"])
                self.assertTrue(resolved_2025["boundaryVerified"])
                self.assertFalse(resolved_2025["boundaryProvisional"])
                self.assertEqual(resolved_2025["boundarySource"],
                                 "sleeper_matchup_calendar")
                self.assertEqual(resolved_2025["boundaryObservedAt"],
                                 "2025-10-31T12:00:00+00:00")
                self.assertEqual(resolved_2025["boundarySourceVersion"],
                                 "calendar-2025-v1")
                self.assertEqual(resolved_2025["boundarySourceHash"],
                                 rev2025["payloadHash"])
                self.assertEqual(resolved_2025["calendarScope"]["resolvedSeason"],
                                 "2025")
                self.assertEqual(len(resolved_2025["games"]), 1)
                self.assertEqual(resolved_2025["games"][0]["week"], 1)
                self.assertTrue(
                    resolved_2025["games"][0]["weekAssignmentVerified"])

                resolved_2026 = index.schedule_at(
                    origin, league="1", season="2026")
                self.assertEqual(resolved_2026["boundaryRevisionId"],
                                 rev2026["revisionId"])
                games = {g["gameId"]: g for g in resolved_2026["games"]}
                self.assertEqual(len(resolved_2026["boundaries"]), 1)
                self.assertEqual(resolved_2026["boundaries"][0]["week"], 8)
                # Postponed game follows verified actual tipoff across the
                # boundary into week 8, not its stale prior week.
                self.assertEqual(games["0022600001"]["week"], 8)
                self.assertEqual(games["0022600001"]["effectiveTipoff"],
                                 "2026-12-02T00:00:00+00:00")
                self.assertTrue(games["0022600001"]["timingVerified"])
                self.assertTrue(games["0022600001"]["weekAssignmentVerified"])
                self.assertEqual(games["0022600001"]["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries")
                self.assertEqual(games["0022600002"]["week"], 8)
                self.assertTrue(games["0022600002"]["weekAssignmentVerified"])
                # One-game week calendar has exactly one boundary, no week 9.
                self.assertEqual(schedule.next_week_in_calendar(
                    resolved_2026["boundaries"], 8), None)
                # Cache key respects scope: league 2 sees its own 2025 bounds.
                league2 = index.schedule_at(origin, league="2", season="2025")
                self.assertEqual(league2["boundaryRevisionId"],
                                 _other["revisionId"])
                self.assertNotEqual(league2["boundaryRevisionId"],
                                    resolved_2025["boundaryRevisionId"])
                # Missing actual calendar is explicit, never fabricated.
                missing = index.schedule_at(origin, league="9", season="2026")
                self.assertTrue(missing["available"])
                self.assertEqual(missing["boundaries"], [])
                self.assertIsNone(missing["boundaryRevisionId"])
                self.assertEqual(
                    missing["boundaryReason"],
                    "NO_MATCHUP_BOUNDARY_REVISION_FOR_REQUESTED_SCOPE")
                self.assertEqual(missing["calendarScope"]["resolvedLeagueId"],
                                 None)
                self.assertEqual(
                    index._boundary_at_origin(origin, "9", "2026"), None)
            finally:
                db.close()

    def test_evidence_exposes_calendar_revision_quality_and_schedule_boundary_fields(self):
        with TemporaryDirectory() as tmp:
            db, rev2025, _rev2026, _other = self._db_with_boundaries(tmp)
            try:
                schedule.store_schedule_revision(
                    db, {
                        "season": "2025",
                        "games": [{
                            "gameId": "0022500001", "week": 1,
                            "date": "2025-11-02",
                            "tipoff": "2025-11-02T23:00:00Z",
                            "home": "DEN", "away": "LAL", "status": 1,
                            "source": "synthetic_local_fixture"}],
                        "teams": {"10": "DEN", "20": "LAL"},
                        "source": "synthetic_local_fixture",
                    }, source="synthetic_local_fixture",
                    known_from="2025-10-20T00:00:00Z", season="2025",
                    recorded_at="2025-10-20T00:00:00Z")
                index = replay.EvidenceIndex(db)
                evidence = index.evidence(
                    "2026-12-02T12:00:00Z", target_date="2026-12-02",
                    league="1", season="2025", calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=True)
                schedule_source = evidence["sources"]["schedule"]
                self.assertEqual(schedule_source["boundaryRevisionId"],
                                 rev2025["revisionId"])
                self.assertEqual(schedule_source["boundarySource"],
                                 "sleeper_matchup_calendar")
                self.assertTrue(schedule_source["boundaryVerified"])
                self.assertFalse(schedule_source["boundaryProvisional"])
                self.assertTrue(schedule_source["boundaryStrictProspective"])
                self.assertEqual(schedule_source["boundarySourceVersion"],
                                 "calendar-2025-v1")
                self.assertEqual(schedule_source["boundarySourceHash"],
                                 rev2025["payloadHash"])
                self.assertEqual(schedule_source["calendarScope"]["resolvedSeason"],
                                 "2025")
                self.assertTrue(evidence["schedule"]["available"])
                self.assertEqual(evidence["schedule"]["boundaryRevisionId"],
                                 rev2025["revisionId"])
                self.assertEqual(evidence["schedule"]["games"][0]["week"], 1)
            finally:
                db.close()


class ScopedIdentityAndCallerWiringTest(unittest.TestCase):
    def test_identity_people_and_later_team_map_never_cross_leagues(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "identity.db")
            try:
                # Origin snapshot lacks nbaTeamId; later same-league snapshot
                # supplies stable team map; later foreign league must not leak.
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-01T10:00:00+00:00",
                    _snapshot_body(
                        league=LEAGUE_A, roster="R1", weights=WEIGHTS_A,
                        issued="2026-12-01T10:00:00+00:00",
                        people={"p0": {"id": "p0", "team": "DEN"}}))
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-05T10:00:00+00:00",
                    _snapshot_body(
                        league=LEAGUE_A, roster="R1", weights=WEIGHTS_A,
                        issued="2026-12-05T10:00:00+00:00",
                        people={"p0": {"id": "p0", "team": "DEN",
                                       "nbaTeamId": "10"}}))
                _insert_snapshot(
                    db, LEAGUE_B, "R2", "2026-12-04T10:00:00+00:00",
                    _snapshot_body(
                        league=LEAGUE_B, roster="R2", weights=WEIGHTS_B,
                        issued="2026-12-04T10:00:00+00:00",
                        people={"p0": {"id": "p0", "team": "BOS",
                                       "nbaTeamId": "20"}}))
                index = replay.EvidenceIndex(db)
                evidence = index.evidence(
                    "2026-12-02T12:00:00Z", target_date="2026-12-02",
                    league=LEAGUE_A, season=SEASON, calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                self.assertEqual(evidence["peopleAtOrigin"]["p0"]["team"], "DEN")
                identity = evidence["sources"]["identity"]
                self.assertEqual(identity["source"], "origin_snapshot")
                self.assertEqual(identity["leagueId"], LEAGUE_A)
                self.assertEqual(identity["season"], SEASON)
                self.assertEqual(identity["snapshotRosterId"], "R1")
                self.assertRegex(identity["snapshotDigest"], r"^[0-9a-f]{64}$")
                self.assertTrue(identity["strictPointInTime"])
                self.assertEqual(evidence["teamIdByAbbr"].get("DEN"), "10")
                self.assertNotEqual(evidence["teamIdByAbbr"].get("DEN"), "20")
                self.assertEqual(identity["teamIdMapSource"],
                                 "later_snapshot_identity_map_approximation")
                self.assertEqual(identity["teamIdMapApproximation"],
                                 "TEAM_ID_MAP_FROM_LATER_SNAPSHOT")
                self.assertEqual(identity["teamIdMapSnapshotLeagueId"], LEAGUE_A)
                # Requested league with no snapshot has no foreign identity claim.
                absent = index.evidence(
                    "2026-12-02T12:00:00Z", target_date="2026-12-02",
                    league="absent", season=SEASON, calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                self.assertEqual(absent["peopleAtOrigin"], {})
                self.assertEqual(absent["sources"]["identity"]["status"],
                                 "unavailable_no_origin_snapshot")
                self.assertEqual(
                    absent["sources"]["identity"]["selectionReason"],
                    "NO_SNAPSHOT_FOR_REQUESTED_LEAGUE")
                self.assertIn("ROSTER_AT_ORIGIN_UNAVAILABLE",
                              absent["approximations"])
            finally:
                db.close()

    def test_replay_calibration_and_validation_callers_thread_scope(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "callers.db")
            try:
                issued = "2026-11-01T10:00:00+00:00"
                _insert_snapshot(
                    db, LEAGUE_A, "R1", issued,
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights=WEIGHTS_A, issued=issued,
                                   people={"12345": {
                                       "id": "12345", "team": "10",
                                       "nbaTeamId": "10"}}))
                _insert_snapshot(
                    db, LEAGUE_B, "R2", "2026-11-01T11:00:00+00:00",
                    _snapshot_body(league=LEAGUE_B, roster="R2",
                                   weights=WEIGHTS_B,
                                   issued="2026-11-01T11:00:00+00:00",
                                   people={"12345": {
                                       "id": "12345", "team": "10",
                                       "nbaTeamId": "10"}}))
                start = date(2026, 11, 1)
                rows = []
                for i in range(20):
                    day = (start + timedelta(days=i)).isoformat()
                    rows.append(_season_scoped_played_row(
                        day, game=f"g{i}", player="12345",
                        team="10", opponent="20",
                        known_from=(start + timedelta(days=i + 1)).isoformat()
                        + "T12:00:00+00:00"))
                    service._save_team_games(
                        db, [_team_row(f"g{i}", day, "10", "20"),
                             _team_row(f"g{i}", day, "20", "10")],
                        (start + timedelta(days=i + 1)).isoformat()
                        + "T12:00:00+00:00")
                service._save_appearances(
                    db, rows, "2026-11-02T12:00:00+00:00")
                db.commit()
                origin = "2026-12-01T12:00:00+00:00"

                history_a, _pace, scoring_a, _week = form_validation.load_data(
                    db, origin=origin, league=LEAGUE_A, season=SEASON)
                self.assertEqual(scoring_a, WEIGHTS_A)
                _h, _p, scoring_b, _t = thin_history.load_data(
                    db, origin=origin, league=LEAGUE_B, season=SEASON)
                self.assertEqual(scoring_b, WEIGHTS_B)
                _h, scoring_short, meta_short = short_game.load_data(
                    db, origin=origin, league=LEAGUE_A, season=SEASON)
                self.assertEqual(scoring_short, WEIGHTS_A)
                self.assertEqual(meta_short["scoringProvenance"]["leagueId"],
                                 LEAGUE_A)
                store = absence_pilot.load_store(
                    db, origin=origin, league=LEAGUE_B, season=SEASON)
                self.assertEqual(store["scoring"], WEIGHTS_B)
                self.assertEqual(store["scoringProvenance"]["leagueId"],
                                 LEAGUE_B)
                self.assertEqual(store["scheduleSource"]["calendarScope"]
                                 ["requestedLeague"], LEAGUE_B)
                role_loaded = role_validation._load(
                    db, origin=origin, league=LEAGUE_A, season=SEASON)
                self.assertEqual(role_loaded[2], WEIGHTS_A)
                joint_loaded = joint_validation._load(
                    db, origin=origin, target_date="2026-12-01",
                    league=LEAGUE_B, season=SEASON)
                self.assertEqual(joint_loaded[2], WEIGHTS_B)
                weekly_scoring, _config, _key, weekly_meta = (
                    weekly_validation._load_config(
                        db, origin=origin, target_date="2026-12-01",
                        league=LEAGUE_A, season=SEASON))
                self.assertEqual(weekly_scoring, WEIGHTS_A)
                self.assertEqual(weekly_meta["leagueId"], LEAGUE_A)
                self.assertEqual(weekly_meta["scoringWeightsSha256"],
                                 _weights_hash(WEIGHTS_A))
                form_config = form_replay.load_snapshot_config(
                    db, league=LEAGUE_B, season=SEASON)
                self.assertEqual(form_config["scoringWeights"], WEIGHTS_B)
                self.assertEqual(form_config["leagueId"], LEAGUE_B)
                self.assertEqual(form_config["scoringWeightsSha256"],
                                 _weights_hash(WEIGHTS_B))
                # No requested league over two stored leagues is ambiguous.
                self.assertIsNone(form_replay.load_snapshot_config(db))
                lead_scoring = lead_calibration_replay._latest_scoring(
                    db, league=LEAGUE_A, season=SEASON)
                self.assertEqual(lead_scoring["weights"], WEIGHTS_A)
                self.assertEqual(
                    lead_scoring["scoringProvenance"]["leagueId"], LEAGUE_A)
                for loader in (
                        lambda: short_game.load_data(
                            db, origin=origin, league=LEAGUE_A,
                            season=SEASON, roster="R1"),
                        lambda: thin_history.load_data(
                            db, origin=origin, league=LEAGUE_B,
                            season=SEASON, roster="R2")):
                    self.assertIsNotNone(loader())
                # Backtest caller accepts explicit scope and preserves it in
                # reported origin provenance.
                snapshot = service.snapshot(db, LEAGUE_B)
                report = backtest.run(
                    db, snapshot, ["12345"], limit=2, lead_days=1,
                    league=LEAGUE_B, season=SEASON)
                if report["cases"]:
                    self.assertTrue(all(
                        item["requestedLeague"] == LEAGUE_B
                        for item in report["provenance"]["origins"]))
                    self.assertTrue(all(
                        item["evidenceScope"]["requestedLeague"] == LEAGUE_B
                        for item in report["provenance"]["origins"]))
                else:
                    # No playable origin-known identity/schedule yet is an
                    # honest skip, never a cross-league scoring fallback.
                    self.assertTrue(report["provenance"]["origins"] == []
                                    or report["provenance"]["exclusions"])
            finally:
                db.close()

    def test_replay_origin_phase_cache_keys_include_scope_and_revision(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "cache.db")
            try:
                index = replay.EvidenceIndex(db)
                # Different scopes at same origin must not reuse each other.
                first = index.select_snapshot_at(
                    "2026-12-02T12:00:00Z", league=LEAGUE_A, season=SEASON)
                second = index.select_snapshot_at(
                    "2026-12-02T12:00:00Z", league=LEAGUE_B, season=SEASON)
                self.assertNotEqual(first["reason"], None)
                self.assertNotEqual(second["reason"], None)
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-01T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights=WEIGHTS_A,
                                   issued="2026-12-01T10:00:00+00:00"))
                _insert_snapshot(
                    db, LEAGUE_B, "R2", "2026-12-01T11:00:00+00:00",
                    _snapshot_body(league=LEAGUE_B, roster="R2",
                                   weights=WEIGHTS_B,
                                   issued="2026-12-01T11:00:00+00:00"))
                index2 = replay.EvidenceIndex(db)
                a = index2.scoring_at(
                    "2026-12-02T12:00:00Z", league=LEAGUE_A, season=SEASON)
                b = index2.scoring_at(
                    "2026-12-02T12:00:00Z", league=LEAGUE_B, season=SEASON)
                self.assertEqual(a[0], WEIGHTS_A)
                self.assertEqual(b[0], WEIGHTS_B)
                self.assertNotEqual(a[1]["snapshotDigest"],
                                    b[1]["snapshotDigest"])
                # New snapshot revision changes index revision token/cache key.
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-03T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights={"pts": 5.0},
                                   issued="2026-12-03T10:00:00+00:00"))
                index3 = replay.EvidenceIndex(db)
                self.assertNotEqual(index2.revision_token, index3.revision_token)
                c = index3.scoring_at(
                    "2026-12-04T12:00:00Z", league=LEAGUE_A, season=SEASON)
                self.assertEqual(c[0], {"pts": 5.0})
            finally:
                db.close()


class ScopedDatasetComparatorAndLiveRefreshTest(unittest.TestCase):
    def test_build_dataset_from_db_scopes_origin_scoring_and_never_borrows_foreign_league(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "dataset.db"
            db = service.connect(db_path)
            try:
                issued = "2026-11-01T10:00:00+00:00"
                _insert_snapshot(
                    db, LEAGUE_A, "R1", issued,
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights=WEIGHTS_A, issued=issued,
                                   data_through="2026-10-31",
                                   people={"12345": {
                                       "id": "12345", "team": "10",
                                       "nbaTeamId": "10"}}))
                _insert_snapshot(
                    db, LEAGUE_B, "R2", "2026-11-02T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_B, roster="R2",
                                   weights=WEIGHTS_B,
                                   issued="2026-11-02T10:00:00+00:00",
                                   data_through="2026-11-01",
                                   people={"12345": {
                                       "id": "12345", "team": "20",
                                       "nbaTeamId": "20"}}))
                rows = []
                start = date(2026, 10, 20)
                for i in range(10):
                    day = (start + timedelta(days=i)).isoformat()
                    rows.append(_season_scoped_played_row(
                        day, game=f"h{i}", player="12345",
                        team="10", opponent="20",
                        known_from=(start + timedelta(days=i + 1)).isoformat()
                        + "T12:00:00+00:00"))
                    service._save_team_games(
                        db, [_team_row(f"h{i}", day, "10", "20"),
                             _team_row(f"h{i}", day, "20", "10")],
                        "2026-11-01T00:00:00+00:00")
                target = _season_scoped_played_row(
                    "2026-11-20", game="h-target", player="12345",
                    team="10", opponent="20",
                    known_from="2026-11-21T12:00:00+00:00")
                rows.append(target)
                service._save_appearances(db, rows, "2026-11-21T12:00:00+00:00")
                db.commit()
            finally:
                db.close()
            built_a = mr.build_dataset_from_db(
                db_path, start="2026-11-20", end="2026-11-20",
                league=LEAGUE_A, season=SEASON, scoring_weights=None,
                include_optional=False, origins_per_outcome=1)
            built_b = mr.build_dataset_from_db(
                db_path, start="2026-11-20", end="2026-11-20",
                league=LEAGUE_B, season=SEASON, scoring_weights=None,
                include_optional=False, origins_per_outcome=1)
            self.assertTrue(built_a["cases"])
            self.assertTrue(built_b["cases"])
            self.assertTrue(all(case["scoringWeights"] == WEIGHTS_A
                                for case in built_a["cases"]))
            self.assertTrue(all(case["scoringWeights"] == WEIGHTS_B
                                for case in built_b["cases"]))
            self.assertTrue(all(case["league"] == LEAGUE_A
                                for case in built_a["cases"]))
            self.assertTrue(all(case["league"] == LEAGUE_B
                                for case in built_b["cases"]))
            self.assertTrue(all(
                case["sourceVersions"]["scoringSource"] == "origin_snapshot"
                for case in built_a["cases"] + built_b["cases"]))
            # Requested league with no snapshot uses the explicitly labelled
            # non-strict predeclared fallback, never another league's weights.
            built_missing = mr.build_dataset_from_db(
                db_path, start="2026-11-20", end="2026-11-20",
                league="absent-league", season=SEASON,
                scoring_weights=None, include_optional=False,
                origins_per_outcome=1,
                fallback_weights={"pts": 7.0},
                fallback_scoring_provenance="predeclared_test_fallback")
            self.assertTrue(built_missing["cases"])
            self.assertTrue(all(case["scoringWeights"] == {"pts": 7.0}
                                for case in built_missing["cases"]))
            self.assertTrue(all(
                any("NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS" in str(label)
                    or "fallback" in str(label).lower()
                    for label in (case.get("approximations") or []))
                for case in built_missing["cases"]))

    def test_corrected_dataset_cli_scopes_snapshots_under_foreign_newer_league(self):
        from .test_ml_origin_universe import build_fixture_db, load_fixture
        fixture = load_fixture()
        with TemporaryDirectory() as tmp:
            db_path = build_fixture_db(
                Path(tmp) / "origin-universe.sqlite3", fixture)
            conn = sqlite3.connect(str(db_path))
            try:
                foreign_body = {
                    "schemaVersion": 1, "modelVersion": VERSION,
                    "scoringVersion": scoring_version(WEIGHTS_B),
                    "issuedAt": "2027-01-25T00:00:00+00:00",
                    "leagueId": LEAGUE_B, "rosterId": "9", "season": "2027",
                    "scoringWeights": dict(WEIGHTS_B),
                    "people": {},
                }
                conn.execute(
                    "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                    (LEAGUE_B, "9", "2027-01-25T00:00:00+00:00",
                     service.pack(foreign_body)))
                conn.commit()
            finally:
                conn.close()
            built = mr.build_corrected_dataset_from_db(
                db_path, start="2027-01-18", end="2027-02-12",
                league=fixture["league"], season=str(fixture["season"]),
                scoring="snapshot_or_fallback", mode="origin_universe")
            cases = built["cases"]
            self.assertEqual(len(cases),
                             fixture["expected"]["caseCount"])
            self.assertTrue(all(case["league"] == fixture["league"]
                                for case in cases))
            self.assertTrue(all(case["scoringWeights"]
                                == fixture["scoring"]["weights"]
                                for case in cases))
            self.assertTrue(all(
                case["sourceVersions"]["scoringSource"] == "origin_snapshot"
                for case in cases))
            source_meta = built["manifest"]["sourceMetadata"]
            self.assertEqual(source_meta["requestedLeague"], fixture["league"])
            self.assertEqual(source_meta["effectiveLeague"], fixture["league"])
            self.assertEqual(
                source_meta["scoringScopeContractVersion"],
                replay.SNAPSHOT_SCOPE_CONTRACT_VERSION)

    def test_released_comparator_evidence_scope_and_cache_separation(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "comparator.db")
            try:
                _insert_snapshot(
                    db, LEAGUE_A, "R1", "2026-12-01T10:00:00+00:00",
                    _snapshot_body(league=LEAGUE_A, roster="R1",
                                   weights=WEIGHTS_A,
                                   issued="2026-12-01T10:00:00+00:00"))
                _insert_snapshot(
                    db, LEAGUE_B, "R2", "2026-12-01T11:00:00+00:00",
                    _snapshot_body(league=LEAGUE_B, roster="R2",
                                   weights=WEIGHTS_B,
                                   issued="2026-12-01T11:00:00+00:00"))
                provider = replay.ReleasedProductionComparatorProvider(
                    replay.EvidenceIndex(db), fit_models=False,
                    include_calibration=False, include_closing=False,
                    include_context=False)
                base = {
                    "origin": "2026-12-02T12:00:00Z",
                    "targetDate": "2026-12-02", "gameId": "g1",
                    "playerId": "12345", "season": SEASON,
                }
                ev_a = provider._evidence_for_case(
                    {**base, "caseId": "case-a", "league": LEAGUE_A,
                     "roster": "R1"}, WEIGHTS_A)
                ev_b = provider._evidence_for_case(
                    {**base, "caseId": "case-b", "league": LEAGUE_B,
                     "roster": "R2"}, WEIGHTS_B)
                self.assertEqual(ev_a["scoring"], WEIGHTS_A)
                self.assertEqual(ev_b["scoring"], WEIGHTS_B)
                self.assertEqual(ev_a["scoringProvenance"]["leagueId"], LEAGUE_A)
                self.assertEqual(ev_b["scoringProvenance"]["leagueId"], LEAGUE_B)
                self.assertEqual(ev_a["scoringProvenance"]["source"],
                                 "origin_snapshot")
                self.assertTrue(ev_a["scoringProvenance"]["strictPointInTime"])
                self.assertIn(replay.SNAPSHOT_SCOPE_CONTRACT_VERSION,
                              provider._evidence_key(
                                  {**base, "caseId": "case-a",
                                   "league": LEAGUE_A, "roster": "R1"},
                                  WEIGHTS_A))
                self.assertNotEqual(
                    provider._evidence_key(
                        {**base, "caseId": "case-a", "league": LEAGUE_A,
                         "roster": "R1"}, WEIGHTS_A),
                    provider._evidence_key(
                        {**base, "caseId": "case-a", "league": LEAGUE_A,
                         "roster": "R2"}, WEIGHTS_A))
            finally:
                db.close()

    def test_live_refresh_and_lookup_use_each_leagues_actual_api_scoring(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "refresh.db")
            try:
                team_id, opponent_id = "10", "20"
                save_time = "2026-12-01T00:00:00+00:00"
                rows = []
                for i in range(16):
                    day = (date(2026, 11, 1)
                           + timedelta(days=i * 2)).isoformat()
                    game = f"h{i}"
                    rows.append(_season_scoped_played_row(
                        day, game=game, player="12345",
                        team=team_id, opponent=opponent_id,
                        known_from=save_time))
                    service._save_team_games(
                        db, [_team_row(game, day, team_id, opponent_id, 100.0),
                             _team_row(game, day, opponent_id, team_id, 100.0)],
                        save_time)
                service._save_appearances(db, rows, save_time)
                nba_schedule = {
                    "leagueSchedule": {
                        "seasonYear": "2026-27",
                        "gameDates": [
                            {"gameDate": "2026-12-05", "games": [{
                                "gameId": "0022600901",
                                "gameDateEst": "2026-12-05T00:00:00",
                                "gameDateTimeUTC": "2026-12-05T00:30:00Z",
                                "gameStatus": 3, "weekNumber": 8,
                                "homeTeam": {"teamId": int(team_id),
                                             "teamTricode": "DEN"},
                                "awayTeam": {"teamId": int(opponent_id),
                                             "teamTricode": "OPP"},
                            }]},
                            {"gameDate": "2026-12-11", "games": [{
                                "gameId": "0022600902",
                                "gameDateEst": "2026-12-11T00:00:00",
                                "gameDateTimeUTC": "2026-12-11T00:30:00Z",
                                "gameStatus": 1, "weekNumber": 8,
                                "homeTeam": {"teamId": int(team_id),
                                             "teamTricode": "DEN"},
                                "awayTeam": {"teamId": int(opponent_id),
                                             "teamTricode": "OPP"},
                            }]},
                        ],
                    },
                }
                service._put(db, "schedule",
                             [nba_schedule, "2026-12-10T17:00:00+00:00"])
                db.commit()
                issued = "2026-12-10T18:00:00+00:00"
                rosters = [{
                    "roster_id": "7", "owner_id": "owner1",
                    "players": ["sleeper1"], "starters": ["sleeper1"],
                }]
                directory = {"sleeper1": {
                    "full_name": "Test Player", "team": "DEN",
                    "active": True}}
                people = {"12345": {
                    "id": "12345", "name": "Test Player", "team": "DEN"}}
                by_sleeper = {"sleeper1": "12345"}
                for league, weights, label in (
                        (LEAGUE_A, WEIGHTS_A, "League A"),
                        (LEAGUE_B, WEIGHTS_B, "League B")):
                    settings = {
                        "season": SEASON, "name": label,
                        "scoring_settings": dict(weights),
                    }
                    with mock.patch.object(
                            sources, "league_inputs",
                            return_value=(settings, rosters, directory,
                                          "owner1")), \
                            mock.patch.object(
                                sources, "player_directory",
                                return_value={"12345": "Test Player"}), \
                            mock.patch.object(
                                sources, "build_identity",
                                return_value=(people, by_sleeper)), \
                            mock.patch.object(
                                calibration, "fit_release",
                                return_value=None):
                        service._refresh(
                            db, league, "tester", offline=True,
                            archive_dir=None, pdf=None, roster="7",
                            now=replay.parse_timestamp(issued),
                            retention_days=None)
                    snapshot = service.snapshot(db, league, "7")
                    self.assertEqual(snapshot["leagueId"], league)
                    self.assertEqual(snapshot["scoringWeights"], weights)
                    self.assertEqual(snapshot["scoringVersion"],
                                     scoring_version(weights))
                    self.assertEqual(snapshot["season"], SEASON)
                    self.assertEqual(snapshot["rosterId"], "7")
                    self.assertTrue(snapshot["forecasts"]["12345"])
                    # Normal lookup path for that league returns its own
                    # saved snapshot and scoring configuration only.
                    lookup = service.player_view(
                        snapshot, "12345", db=db)
                    self.assertTrue(lookup["games"])
                    self.assertEqual(
                        service.public_meta(snapshot)["leagueId"], league)
                    self.assertEqual(
                        service.public_meta(snapshot)["scoringVersion"],
                        scoring_version(weights))
                    roster_view = service.roster_view(snapshot, db=db)
                    self.assertEqual(roster_view["leagueId"], league)
                    self.assertTrue(roster_view["players"])
                # Replay of each league origin resolves its own snapshot scoring.
                index = replay.EvidenceIndex(db)
                for league, weights in ((LEAGUE_A, WEIGHTS_A),
                                        (LEAGUE_B, WEIGHTS_B)):
                    evidence = index.evidence(
                        issued, policy="refresh",
                        date_bound_inclusive="2026-12-10",
                        include_same_day_finals=True,
                        same_day_date="2026-12-10",
                        allowed_same_day_games=(),
                        fallback_weights=weights,
                        calibration_mode="none", include_team=True,
                        include_role_events=True, include_injuries=True,
                        include_schedule=True, league=league, season=SEASON,
                        roster="7")
                    self.assertEqual(evidence["scoring"], weights)
                    self.assertEqual(
                        evidence["scoringProvenance"]["source"],
                        "origin_snapshot")
                    self.assertEqual(
                        evidence["scoringProvenance"]["leagueId"], league)
                    self.assertEqual(
                        evidence["scoringProvenance"]["scoringWeightsSha256"],
                        _weights_hash(weights))
                # Existing official Doubtful/Out zero behavior is unchanged.
                for status in ("Doubtful", "Out"):
                    result = forecast(
                        {"id": "12345", "team": "DEN"},
                        {"id": "g1", "week": 8, "date": "2026-12-11",
                         "home": "DEN", "away": "OPP",
                         "tipoff": "2026-12-11T00:30:00Z"},
                        [], WEIGHTS_B, {"status": status})
                    self.assertEqual(result["forecastBasis"],
                                     "official_status_zero")
                    self.assertEqual(result["projectedFpts"]["p50"], 0)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
