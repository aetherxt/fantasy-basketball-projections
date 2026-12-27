"""D24 acceptance tests: resolve and verify exact persisted weekly grade revisions.

All databases, manifests and exports created here are synthetic temporary
contract fixtures.  They exercise structural resolution only and never count as
real predictive evidence or model activation.
"""
from __future__ import annotations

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
from pathlib import Path

from . import lock_in, service, weekly_gate as wg
from .service import connect
from .test_c04_weekly_gate_binding import (
    EVAL_CUTOFF, GRADE_CUTOFF, _played_row, _refresh_fixture, make_fixture,
)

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


if __name__ == "__main__":
    unittest.main()
