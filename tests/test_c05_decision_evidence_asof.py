"""Corrective C05 historical as-of decision/evidence resolution tests.

All databases and fixtures in this module are synthetic temporary fixtures.
The trusted ``c05_fixture_verifier_adapter`` below is a test-only diagnostic
verification adapter (explicit diagnostic markers in method/providerProof/
sourceIdentity).  It exercises the C03 configured-verifier contract path and
is NEVER real independently captured evidence, never counts toward real gates
and never activates a model.  No fabricated inline export is treated as real
authority.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import form_replay as fr, lock_in, lock_in_migrations, prospective_sample
from .service import _save_appearances, connect
from .test_finalization_asof import (
    LEAGUE, ROSTER, _played, _record as _asof_record, _store_schedule,
)
from .test_lock_in_evidence import (
    DECISION_AT, GAME, record_decision, standard_snapshot,
    verified_evidence_payload,
)

C05_ADAPTER_MARKER = "C05_TEST_ONLY_FIXTURE_VERIFIER"
C05_METHOD = "c05_fixture_verifier_adapter"
RECORD_AT = "2026-12-20T12:00:00+00:00"
READ_AT = "2026-12-20T12:03:00+00:00"
IMPORT_AT = "2026-12-20T12:05:00+00:00"
ATTACH_AT = "2026-12-20T12:10:00+00:00"


def c05_fixture_verifier(record, *, base, imported_at, artifact_roots,
                         capture_registry):
    """Synthetic test-only verifier adapter with explicit diagnostic markers."""
    source_id = base["sourceEvidenceId"]
    digest = hashlib.sha256(
        f"C05-DIAGNOSTIC-TEST-ONLY:{source_id}".encode("utf-8")).hexdigest()
    observed = base.get("observedAt")
    return {
        "structurallyValid": True,
        "structuralStatus": "structurally_valid",
        "independentVerified": True,
        "metadataVerified": True,
        "fixtureOnly": False,
        "synthetic": False,
        "sourceRecordId": source_id,
        "captureId": "c05-fixture-capture-" + source_id,
        "providerProof": {"diagnosticMarker": C05_ADAPTER_MARKER},
        "artifactDigest": digest,
        "publishedAt": observed,
        "observedAt": observed,
        "verifiedAt": imported_at,
        "method": C05_METHOD,
        "blockers": [],
        "sourceIdentity": {
            "source": base["source"],
            "sourceEvidenceId": source_id,
            "sourceRecordId": source_id,
            "captureId": "c05-fixture-capture-" + source_id,
            "diagnosticMarker": C05_ADAPTER_MARKER,
        },
    }


def c05_fixture_payload(source_id="c05-ev-1", **overrides):
    overrides.setdefault("detail", {
        "provider": "c05-diagnostic",
        "diagnosticMarker": C05_ADAPTER_MARKER,
    })
    return verified_evidence_payload(sourceEvidenceId=source_id, **overrides)


def _import_attach(db, decision_id, payload, *, import_at=IMPORT_AT,
                   attach_at=ATTACH_AT, verifier=c05_fixture_verifier):
    imported = lock_in.import_evidence(
        db, payload, now=import_at, verifier=verifier)
    attached = lock_in.attach_evidence(
        db, decision_id, evidence_ids=[imported["evidenceId"]],
        now=attach_at)
    return imported, attached


def _db_counts(db):
    tables = (
        "lock_in_decisions", "lock_in_decision_evidence",
        "lock_in_evidence_records", "lock_in_decision_results",
        "lock_in_evidence_migration_audit", "snapshots",
    )
    counts = {}
    for table in tables:
        try:
            counts[table] = db.execute(
                f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        except Exception:
            counts[table] = None
    return counts


class C05DecisionEvidenceAsOfTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "c05.db"
        self.db = connect(self.db_path)
        standard_snapshot(self.db)

    def tearDown(self):
        self.db.close()
        self._tmp.cleanup()

    def _record(self, *, now=RECORD_AT, **kwargs):
        return record_decision(
            self.db, now=now, decision_at=DECISION_AT, **kwargs)

    # -- Audit reproduction and timeline ------------------------------------

    def test_audit_reproduction_historical_list_and_grade_stable_after_attach(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        before_list = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=READ_AT)
        before_item = before_list["decisions"][0]
        self.assertEqual(before_item["evidenceClass"], "retrospective_local")
        self.assertEqual(before_item["evidenceRevision"], 1)
        self.assertEqual(before_item["evidenceRevisionCount"], 1)
        self.assertEqual(
            [item["evidenceClass"]
             for item in before_item["evidenceHistory"]],
            ["retrospective_local"])
        before_grade = lock_in.grade_as_of(
            self.db, decision_id, now=READ_AT)
        self.assertEqual(
            before_grade["decisionEvidence"]["evidenceClass"],
            "retrospective_local")
        self.assertEqual(before_grade["evidenceRevision"], 1)
        self.assertEqual(before_grade["decision"]["odds"], decision["odds"])
        self.assertFalse(before_grade["authoritativeVerified"])

        imported, attached = _import_attach(
            self.db, decision_id, c05_fixture_payload("c05-audit-ev-1"))
        self.assertTrue(imported["verified"])
        self.assertEqual(imported["verificationMethod"], C05_METHOD)
        self.assertEqual(imported["providerProof"]["diagnosticMarker"],
                         C05_ADAPTER_MARKER)
        self.assertEqual(attached["evidenceRevision"], 2)
        self.assertEqual(attached["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(attached["authoritativeVerified"])

        # Repeating the Dec 20 12:03 historical read after the 12:10 attach
        # must remain revision 1 with the original local classification/odds.
        after_list = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=READ_AT)
        after_item = after_list["decisions"][0]
        self.assertEqual(after_item["evidenceClass"], "retrospective_local")
        self.assertEqual(after_item["evidenceRevision"], 1)
        self.assertEqual(after_item["evidenceRevisionCount"], 1)
        self.assertEqual(after_item["evidenceClass"],
                         before_item["evidenceClass"])
        self.assertEqual(after_item["odds"], before_item["odds"])
        self.assertEqual(after_item["odds"], decision["odds"])
        self.assertEqual(
            [item["evidenceClass"]
             for item in after_item["evidenceHistory"]],
            ["retrospective_local"])
        self.assertFalse(after_item["authoritativeVerified"])
        self.assertFalse(after_item["authoritativeProspectiveEligible"])
        self.assertNotIn(
            "independently_verified_contemporaneous",
            json.dumps(after_item, default=str))
        after_grade = lock_in.grade_as_of(
            self.db, decision_id, now=READ_AT)
        self.assertEqual(
            after_grade["decisionEvidence"]["evidenceClass"],
            "retrospective_local")
        self.assertEqual(after_grade["evidenceRevision"], 1)
        self.assertEqual(after_grade["decision"]["odds"], decision["odds"])
        self.assertFalse(after_grade["authoritativeVerified"])

        # Equivalent UTC offset cutoffs resolve identically.
        offset_list = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id,
            as_of="2026-12-20T07:03:00-05:00")
        offset_item = offset_list["decisions"][0]
        self.assertEqual(offset_item["evidenceRevision"], 1)
        self.assertEqual(offset_item["evidenceClass"], "retrospective_local")
        offset_grade = lock_in.grade_as_of(
            self.db, decision_id,
            now="2026-12-20T07:03:00-05:00")
        self.assertEqual(offset_grade["evidenceRevision"], 1)
        self.assertEqual(
            offset_grade["decisionEvidence"]["evidenceClass"],
            "retrospective_local")

        # Immediately before / exactly at / after the attachment boundary.
        before_attach = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id,
            as_of="2026-12-20T12:09:59.999999+00:00")
        self.assertEqual(before_attach["decisions"][0]["evidenceRevision"], 1)
        exact_attach = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=ATTACH_AT)
        exact_item = exact_attach["decisions"][0]
        self.assertEqual(exact_item["evidenceRevision"], 2)
        self.assertEqual(exact_item["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(exact_item["authoritativeVerified"])
        self.assertTrue(exact_item["authoritativeProspectiveEligible"])
        exact_grade = lock_in.grade_as_of(
            self.db, decision_id, now=ATTACH_AT)
        self.assertEqual(exact_grade["evidenceRevision"], 2)
        self.assertEqual(
            exact_grade["decisionEvidence"]["evidenceClass"],
            "independently_verified_contemporaneous")
        self.assertTrue(exact_grade["authoritativeVerified"])

        current = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id)
        current_item = current["decisions"][0]
        self.assertEqual(current_item["evidenceRevision"], 2)
        self.assertEqual(current_item["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(current_item["authoritativeVerified"])
        self.assertEqual(current_item["evidenceRevisionCount"], 2)
        self.assertEqual(current_item["odds"], decision["odds"])
        validation = current_item["retrospectiveValidation"]
        self.assertEqual(validation["sourceEventTime"], DECISION_AT)
        self.assertEqual(validation["verifiedAt"], IMPORT_AT)
        self.assertEqual(validation["evidenceAttachedAt"], ATTACH_AT)
        self.assertTrue(validation["verifiedLaterThanSourceEvent"])
        self.assertTrue(validation["verifiedLaterThanDecisionRecord"])

        state = lock_in.resolve_decision_state(
            self.db, decision_id, as_of=READ_AT)
        self.assertTrue(state["decisionAvailable"])
        self.assertEqual(state["evidenceRevision"], 1)
        self.assertEqual(
            state["historicalClassification"]["evidenceClass"],
            "retrospective_local")
        self.assertFalse(
            state["currentSafety"]["effectiveAuthoritativeVerified"])

    def test_c03_unverified_inline_and_fixture_only_never_grant_authority(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        payload = verified_evidence_payload(
            sourceEvidenceId="fabricated-inline-export", detail=None)
        imported = lock_in.import_evidence(
            self.db, payload, now=IMPORT_AT)
        self.assertFalse(imported["verified"])
        self.assertEqual(imported["verificationMethod"],
                         "inline_export_structural_only")
        attached = lock_in.attach_evidence(
            self.db, decision_id, evidence_ids=[imported["evidenceId"]],
            now=ATTACH_AT)
        self.assertEqual(attached["evidenceRevision"], 2)
        self.assertEqual(attached["evidenceClass"], "retrospective_local")
        self.assertFalse(attached["authoritativeVerified"])
        self.assertFalse(attached["authoritativeProspectiveEligible"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      attached["evidenceVerificationBlockers"])
        current = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id)
        current_item = current["decisions"][0]
        self.assertFalse(current_item["authoritativeVerified"])
        self.assertEqual(
            current["summary"]["evidenceProvenance"]
            ["authoritativeVerifiedDecisions"], 0)
        self.assertNotEqual(
            current_item["evidenceClass"],
            "independently_verified_contemporaneous")
        self.assertEqual(
            current["prospectiveSample"]["provenanceCounts"]
            ["independently_verified_contemporaneous"], 0)

        # C03 fixture-only verifier metadata stays synthetic/unverified.
        fixture_decision = self._record(
            player="p2", game_id="0022600002",
            now="2026-12-20T12:20:00+00:00")

        def fixture_only_verifier(record, *, base, imported_at,
                                  artifact_roots, capture_registry):
            result = c05_fixture_verifier(
                record, base=base, imported_at=imported_at,
                artifact_roots=artifact_roots,
                capture_registry=capture_registry)
            result.update({
                "fixtureOnly": True,
                "synthetic": True,
                "captureId": "c05-fixture-only-capture",
            })
            return result

        imported_fixture = lock_in.import_evidence(
            self.db,
            c05_fixture_payload(
                "c05-fixture-only-ev",
                playerId="p2", gameIds=["0022600002"]),
            now="2026-12-20T12:21:00+00:00",
            verifier=fixture_only_verifier)
        self.assertFalse(imported_fixture["verified"])
        self.assertTrue(imported_fixture["fixtureOnly"])
        self.assertTrue(imported_fixture["synthetic"])
        self.assertIn("FIXTURE_ONLY_NOT_AUTHORITATIVE",
                      imported_fixture["verificationBlockers"])
        attached_fixture = lock_in.attach_evidence(
            self.db, fixture_decision["decisionId"],
            evidence_ids=[imported_fixture["evidenceId"]],
            now="2026-12-20T12:22:00+00:00")
        self.assertFalse(attached_fixture["authoritativeVerified"])
        self.assertFalse(attached_fixture["authoritativeProspectiveEligible"])

    def test_cutoff_before_record_hides_decision_and_direct_grade_fails(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        cutoff = "2026-12-20T11:59:00+00:00"
        listed = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER, as_of=cutoff)
        self.assertEqual(listed["decisions"], [])
        self.assertEqual(listed["summary"]["decisions"], 0)
        direct = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=cutoff)
        self.assertEqual(direct["decisions"], [])
        self.assertEqual(len(direct["historicalUnavailable"]), 1)
        unavailable = direct["historicalUnavailable"][0]
        self.assertEqual(unavailable["reason"],
                         "DECISION_NOT_RECORDED_AT_CUTOFF")
        self.assertEqual(unavailable["decisionId"], decision_id)
        self.assertNotIn("recordedAt", unavailable)
        state = lock_in.resolve_decision_state(
            self.db, decision_id, as_of=cutoff)
        self.assertFalse(state["decisionAvailable"])
        self.assertIsNone(state["decision"])
        self.assertEqual(state["reason"], "DECISION_NOT_RECORDED_AT_CUTOFF")
        with self.assertRaises(lock_in.HistoricalDecisionUnavailable) as caught:
            lock_in.grade_as_of(self.db, decision_id, now=cutoff)
        self.assertEqual(caught.exception.code,
                         "DECISION_NOT_RECORDED_AT_CUTOFF")
        with self.assertRaises(lock_in.HistoricalDecisionUnavailable) as caught:
            lock_in.finalize(self.db, decision_id, now=cutoff)
        self.assertEqual(caught.exception.code,
                         "DECISION_NOT_RECORDED_AT_CUTOFF")
        # Inclusive at exact local recording time.
        at_record = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=RECORD_AT)
        self.assertEqual(len(at_record["decisions"]), 1)
        self.assertEqual(at_record["decisions"][0]["evidenceRevision"], 1)
        # Existing claimed-decision cutoff error is preserved when the cutoff
        # also precedes the claimed decision time.
        with self.assertRaises(ValueError) as caught:
            lock_in.finalize(
                self.db, decision_id,
                now="2026-12-09T00:00:00+00:00")
        self.assertEqual(caught.exception.code,
                         "FINALIZATION_BEFORE_DECISION")

    def test_import_attach_eligibility_and_retrospective_recertification(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        imported, attached = _import_attach(
            self.db, decision_id, c05_fixture_payload("c05-ev-1"))
        # Between import and attachment revision 1 remains selected.
        between = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=IMPORT_AT)
        self.assertEqual(between["decisions"][0]["evidenceRevision"], 1)
        self.assertEqual(between["decisions"][0]["evidenceClass"],
                         "retrospective_local")

        # A later independently authenticated provider action with an earlier
        # source-event timestamp: imported/verified at 12:15, attached 12:20.
        later_import = "2026-12-20T12:15:00+00:00"
        later_attach = "2026-12-20T12:20:00+00:00"
        imported2, attached2 = _import_attach(
            self.db, decision_id,
            c05_fixture_payload(
                "c05-recertified-ev",
                observedAt="2026-12-10T12:02:00+00:00"),
            import_at=later_import, attach_at=later_attach)
        self.assertEqual(attached2["evidenceRevision"], 3)
        self.assertEqual(attached2["evidenceClass"],
                         "independently_verified_contemporaneous")
        cutoff_1212 = "2026-12-20T12:12:00+00:00"
        old = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=cutoff_1212)
        old_item = old["decisions"][0]
        self.assertEqual(old_item["evidenceRevision"], 2)
        self.assertEqual(old_item["evidenceRevisionCount"], 2)
        self.assertEqual(
            [item["evidenceRevision"] for item in old_item["evidenceHistory"]],
            [1, 2])
        self.assertNotIn(
            imported2["evidenceId"], old_item["evidenceRecordIds"])
        current = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id)
        current_item = current["decisions"][0]
        self.assertEqual(current_item["evidenceRevision"], 3)
        self.assertEqual(current_item["evidenceRevisionCount"], 3)
        self.assertIn(imported2["evidenceId"],
                      current_item["evidenceRecordIds"])
        validation = current_item["retrospectiveValidation"]
        self.assertEqual(validation["sourceEventTime"], DECISION_AT)
        self.assertEqual(validation["importedAt"], later_import)
        self.assertEqual(validation["verifiedAt"], later_import)
        self.assertEqual(validation["evidenceAttachedAt"], later_attach)
        self.assertTrue(validation["verifiedLaterThanSourceEvent"])
        self.assertFalse(validation["verifiedLaterThanEvidencePersisted"])

        # Rewound attachment before local source import is not eligible at a
        # cutoff before the import; revision 1 remains the local state.
        rewound_decision = self._record(
            player="p2", game_id="0022600002",
            now="2026-12-20T12:00:00+00:00")
        rewound_import = lock_in.import_evidence(
            self.db,
            c05_fixture_payload(
                "c05-rewound-ev", playerId="p2",
                gameIds=["0022600002"]),
            now="2026-12-20T12:05:00+00:00",
            verifier=c05_fixture_verifier)
        lock_in.attach_evidence(
            self.db, rewound_decision["decisionId"],
            evidence_ids=[rewound_import["evidenceId"]],
            now="2026-12-20T12:04:00+00:00")
        before_import = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=rewound_decision["decisionId"],
            as_of="2026-12-20T12:04:30+00:00")
        self.assertEqual(before_import["decisions"][0]["evidenceRevision"], 1)
        self.assertFalse(
            before_import["decisions"][0]["authoritativeVerified"])

    def test_missing_old_revision_never_synthesizes_later_revision(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        _import_attach(
            self.db, decision_id, c05_fixture_payload("c05-missing-ev"))
        # Remove revision 1 from the local evidence table; only the future
        # revision 2 remains persisted at 12:10.
        self.db.execute(
            "DELETE FROM lock_in_decision_evidence "
            "WHERE decision_id=? AND evidence_revision=1",
            (decision_id,))
        self.db.commit()
        historical = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=READ_AT)
        item = historical["decisions"][0]
        self.assertEqual(item["evidenceRevision"], None)
        self.assertEqual(item["evidenceRevisionCount"], 0)
        self.assertEqual(item["evidenceHistory"], [])
        self.assertEqual(item["evidenceAvailability"],
                         "no_evidence_revision_at_cutoff")
        self.assertEqual(item["evidenceClass"], "legacy_unverified")
        self.assertFalse(item["authoritativeVerified"])
        self.assertFalse(item["authoritativeProspectiveEligible"])
        self.assertNotIn(
            "independently_verified_contemporaneous",
            json.dumps(item, default=str))
        grade = lock_in.grade_as_of(self.db, decision_id, now=READ_AT)
        self.assertEqual(grade["evidenceRevision"], None)
        self.assertEqual(grade["decisionEvidence"]["evidenceClass"],
                         "legacy_unverified")
        self.assertFalse(grade["authoritativeVerified"])
        # At/after the later revision's persisted time it becomes visible.
        later = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=ATTACH_AT)
        later_item = later["decisions"][0]
        self.assertEqual(later_item["evidenceRevision"], 2)
        self.assertEqual(later_item["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertNotEqual(
            lock_in._result_identity(
                lock_in.grade_as_of(self.db, decision_id, now=READ_AT)),
            lock_in._result_identity(
                lock_in.grade_as_of(self.db, decision_id, now=ATTACH_AT)))

    def test_expired_source_record_and_missing_linked_record_explicit(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        payload = c05_fixture_payload(
            "c05-expiring-ev",
            retentionExpiresAt="2026-12-20T12:20:00+00:00")
        _import_attach(
            self.db, decision_id, payload,
            attach_at="2026-12-20T12:10:00+00:00")
        valid = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of="2026-12-20T12:15:00+00:00")
        valid_item = valid["decisions"][0]
        self.assertTrue(valid_item["authoritativeVerified"])
        self.assertTrue(valid_item["authoritativeProspectiveEligible"])
        expired = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of="2026-12-20T12:20:00+00:00")
        expired_item = expired["decisions"][0]
        self.assertEqual(expired_item["evidenceRevision"], 2)
        self.assertEqual(expired_item["evidenceAvailability"],
                         "linked_source_expired_at_cutoff")
        self.assertFalse(expired_item["authoritativeVerified"])
        self.assertFalse(expired_item["authoritativeProspectiveEligible"])
        self.assertIn("EVIDENCE_RETENTION_EXPIRED_AT_CUTOFF",
                      expired_item["prospectiveBlockers"])
        expired_grade = lock_in.grade_as_of(
            self.db, decision_id, now="2026-12-20T12:25:00+00:00")
        self.assertFalse(expired_grade["authoritativeVerified"])
        self.assertIn("EVIDENCE_RETENTION_EXPIRED_AT_CUTOFF",
                      expired_grade["prospectiveBlockers"])

        # Delete the linked source record while keeping the local revision:
        # explicit missing record, no fallback authority.
        self.db.execute(
            "DELETE FROM lock_in_evidence_records WHERE evidence_id IN (" +
            ",".join("?" for _ in expired_item["evidenceRecordIds"]) + ")",
            tuple(expired_item["evidenceRecordIds"]))
        self.db.commit()
        missing = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of="2026-12-20T12:15:00+00:00")
        missing_item = missing["decisions"][0]
        self.assertEqual(missing_item["evidenceRevision"], 2)
        self.assertFalse(missing_item["authoritativeVerified"])
        self.assertIn("EVIDENCE_RECORD_MISSING",
                      missing_item["evidenceVerificationBlockers"])

    def test_same_timestamp_ordering_and_canonical_utc_offsets(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        first = lock_in.import_evidence(
            self.db, c05_fixture_payload("c05-same-ts-1"),
            now=IMPORT_AT, verifier=c05_fixture_verifier)
        second = lock_in.import_evidence(
            self.db, c05_fixture_payload("c05-same-ts-2"),
            now=IMPORT_AT, verifier=c05_fixture_verifier)
        lock_in.attach_evidence(
            self.db, decision_id, evidence_ids=[first["evidenceId"]],
            now=ATTACH_AT)
        lock_in.attach_evidence(
            self.db, decision_id, evidence_ids=[second["evidenceId"]],
            now=ATTACH_AT)
        # Give the latest row an equivalent UTC offset spelling to verify
        # canonical comparison rather than raw string ordering.
        self.db.execute(
            "UPDATE lock_in_decision_evidence SET recorded_at=? "
            "WHERE decision_id=? AND evidence_revision=3",
            ("2026-12-20T07:10:00-05:00", decision_id))
        self.db.commit()
        exact = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of="2026-12-20T12:10:00Z")
        exact_item = exact["decisions"][0]
        self.assertEqual(exact_item["evidenceRevision"], 3)
        self.assertEqual(exact_item["evidenceRevisionCount"], 3)
        self.assertEqual(
            [item["evidenceRevision"] for item in exact_item["evidenceHistory"]],
            [1, 2, 3])
        self.assertEqual(
            [item["evidenceClass"] for item in exact_item["evidenceHistory"]],
            ["retrospective_local",
             "independently_verified_contemporaneous",
             "independently_verified_contemporaneous"])
        before = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id,
            as_of="2026-12-20T07:09:59-05:00")
        self.assertEqual(before["decisions"][0]["evidenceRevision"], 1)
        # Repeating equivalent cutoff forms yields stable revision ordering.
        for equivalent in (
                "2026-12-20T12:10:00+00:00",
                "2026-12-20T13:10:00+01:00",
                "2026-12-20T07:10:00-05:00"):
            listed = lock_in.list_decisions(
                self.db, league=LEAGUE, roster=ROSTER,
                decision_id=decision_id, as_of=equivalent)
            self.assertEqual(listed["decisions"][0]["evidenceRevision"], 3)

    def test_c03_migration_downgrade_preserves_history_but_excludes_authority(self):
        decision = self._record(now="2026-12-10T12:10:00+00:00")
        decision_id = decision["decisionId"]
        payload = verified_evidence_payload(
            sourceEvidenceId="legacy-v2-inline-c05", detail=None)
        imported = lock_in.import_evidence(
            self.db, payload, now="2026-12-10T12:05:00+00:00")
        evidence_id = imported["evidenceId"]
        old_record_payload = json.loads(self.db.execute(
            "SELECT payload FROM lock_in_evidence_records "
            "WHERE evidence_id=?", (evidence_id,)).fetchone()[0])
        old_record_payload.update({
            "evidenceVersion": "lock-in-evidence-record-2",
            "channel": "sleeper_official_export",
            "verificationStatus": "independently_verified",
            "verificationMethod": "sleeper_decision_export_adapter",
            "verificationResult": "independently_verified",
            "verificationBlockers": [],
            "structuralStatus": "structurally_valid",
        })
        old_record_text = json.dumps(
            old_record_payload, ensure_ascii=False, sort_keys=True,
            allow_nan=False)
        self.db.execute(
            "UPDATE lock_in_evidence_records SET payload=?, "
            "evidence_version='lock-in-evidence-record-2', "
            "verification_contract_version='lock-in-evidence-verification-2', "
            "verification_status='independently_verified', "
            "verification_method='sleeper_decision_export_adapter', "
            "verified=1, verification_blockers='[]', "
            "structural_status='structurally_valid', "
            "verification_result='independently_verified', "
            "verification_disposition='{}', "
            "verified_source_published_at='2026-12-10T12:02:00+00:00', "
            "verified_at='2026-12-10T12:05:00+00:00', synthetic=0 "
            "WHERE evidence_id=?", (old_record_text, evidence_id))
        # Attach the old v2 record as revision 2, then forge its stored row and
        # decision payload to the pre-C03 independent classification.
        attached = lock_in.attach_evidence(
            self.db, decision_id, evidence_ids=[evidence_id],
            now="2026-12-10T12:10:00+00:00")
        self.assertEqual(attached["evidenceRevision"], 2)
        revision2 = json.loads(self.db.execute(
            "SELECT payload FROM lock_in_decision_evidence "
            "WHERE decision_id=? AND evidence_revision=2",
            (decision_id,)).fetchone()[0])
        revision2["version"] = "lock-in-decision-evidence-2"
        revision2.setdefault("classification", {}).update({
            "evidenceClass": "independently_verified_contemporaneous",
            "timingClass": "contemporaneous",
            "verificationClass": "independently_verified",
        })
        revision2.setdefault("verification", {}).update({
            "verificationStatus": "independently_verified",
            "verificationClass": "independently_verified",
            "authoritativeVerified": True,
            "independentSourceVerified": True,
            "scoreVerified": True,
            "eligibilityVerified": True,
            "sourceLabelOnly": False,
            "verificationBasis": "verified_backing_artifact_evidence",
        })
        revision2.setdefault("prospectiveEligibility", {}).update({
            "eligible": True,
            "authoritativeEligible": True,
            "evidenceClass": "independently_verified_contemporaneous",
            "blockers": [],
        })
        revision2_text = json.dumps(
            revision2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        self.db.execute(
            "UPDATE lock_in_decision_evidence SET "
            "evidence_version='lock-in-decision-evidence-2', "
            "evidence_class='independently_verified_contemporaneous', "
            "verification_status='independently_verified', "
            "authoritative_verified=1, payload=? "
            "WHERE decision_id=? AND evidence_revision=2",
            (revision2_text, decision_id))
        # Remove the local revision 1 so revision 2 is the pre-migration state
        # at local time 12:10; migration appends conservative revision 3.
        self.db.execute(
            "DELETE FROM lock_in_decision_evidence "
            "WHERE decision_id=? AND evidence_revision=1", (decision_id,))
        self.db.commit()
        decision_row_before = self.db.execute(
            "SELECT * FROM lock_in_decisions WHERE decision_id=?",
            (decision_id,)).fetchone()
        revision2_row_before = self.db.execute(
            "SELECT * FROM lock_in_decision_evidence "
            "WHERE decision_id=? AND evidence_revision=2",
            (decision_id,)).fetchone()
        migration_time = "2026-12-24T01:00:00+00:00"
        result = lock_in_migrations.migrate(self.db, now=migration_time)
        self.assertEqual(result["schemaVersion"], 4)
        self.assertEqual(self.db.execute(
            "SELECT * FROM lock_in_decisions WHERE decision_id=?",
            (decision_id,)).fetchone(), decision_row_before)
        self.assertEqual(self.db.execute(
            "SELECT * FROM lock_in_decision_evidence "
            "WHERE decision_id=? AND evidence_revision=2",
            (decision_id,)).fetchone(), revision2_row_before)

        # Historical cutoff before migration sees preserved original class as
        # metadata, but current C03 safety excludes authority/prospective use.
        historical = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id,
            as_of="2026-12-10T12:12:00+00:00")
        item = historical["decisions"][0]
        self.assertEqual(item["evidenceRevision"], 2)
        self.assertEqual(item["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(
            item["historicalClassification"]["recordedAuthoritativeVerified"])
        self.assertFalse(item["authoritativeVerified"])
        self.assertFalse(item["authoritativeProspectiveEligible"])
        self.assertTrue(
            item["currentSafety"]["downgradedFromRecordedAuthority"])
        self.assertIn("CURRENT_SAFETY_DOWNGRADED",
                      item["currentSafety"]["blockers"])
        self.assertIn("NO_INDEPENDENT_CAPTURE_PROOF",
                      item["prospectiveBlockers"])
        self.assertEqual(item["evidenceRevisionCount"], 1)
        self.assertEqual(
            [entry["evidenceClass"] for entry in item["evidenceHistory"]],
            ["independently_verified_contemporaneous"])
        self.assertEqual(
            historical["summary"]["evidenceProvenance"]
            ["authoritativeVerifiedDecisions"], 0)
        self.assertEqual(
            historical["summary"]["evidenceProvenance"]
            ["authoritativeProspectiveEligibleDecisions"], 0)
        self.assertEqual(
            historical["prospectiveSample"]["provenanceCounts"]
            ["independently_verified_contemporaneous"], 0)
        self.assertEqual(
            historical["prospectiveSample"]["authoritativeSample"]
            ["distinctWeeklyEvents"], 0)

        # At/after migration time the conservative append-only downgrade
        # revision is the latest local state; original revision is preserved.
        after_migration = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=migration_time)
        after_item = after_migration["decisions"][0]
        self.assertEqual(after_item["evidenceRevision"], 3)
        self.assertEqual(after_item["evidenceClass"], "contemporaneous_local")
        self.assertFalse(after_item["authoritativeVerified"])
        self.assertEqual(
            [entry["evidenceClass"] for entry in after_item["evidenceHistory"]],
            ["independently_verified_contemporaneous",
             "contemporaneous_local"])
        self.assertEqual(
            after_item["evidenceHistory"][0]["previousEvidenceClass"], None)
        self.assertEqual(
            after_item["evidenceHistory"][1]["previousEvidenceClass"],
            "independently_verified_contemporaneous")
        audit = lock_in.list_evidence_migration_audit(
            self.db, decision_id=decision_id)
        self.assertEqual(audit["count"], 1)
        self.assertEqual(
            audit["rows"][0]["previousPayload"], revision2_text)

    def test_repeat_historical_grade_after_later_attachment_is_deduplicated(self):
        # Use a pre-tip decision (recorded before the relevant cutoff) so both
        # evidence revisions can be graded authoritatively.
        decision = record_decision(
            self.db, now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        decision_id = decision["decisionId"]
        _save_appearances(
            self.db, [_played(GAME, "2026-12-12", pts=25)],
            "2026-12-13T06:00:00+00:00")
        first = lock_in.finalize(
            self.db, decision_id, now="2026-12-20T12:03:00+00:00")
        self.assertTrue(first["appended"])
        self.assertEqual(first["evidenceRevision"], 1)
        self.assertEqual(first["evidenceClass"], "contemporaneous_local")
        self.assertEqual(first["games"][0]["realizedFpts"], 25.0)
        first_identity = first["resultIdentity"]
        rows_before = self.db.execute(
            "SELECT decision_id, recorded_at, payload "
            "FROM lock_in_decision_results WHERE decision_id=?",
            (decision_id,)).fetchall()

        _import_attach(
            self.db, decision_id, c05_fixture_payload("c05-repeat-ev"))
        grade = lock_in.grade_as_of(
            self.db, decision_id, now="2026-12-20T12:03:00+00:00")
        self.assertEqual(grade["evidenceRevision"], 1)
        self.assertEqual(grade["decisionEvidence"]["evidenceClass"],
                         "contemporaneous_local")
        self.assertTrue(grade["storedResultPresent"])
        self.assertEqual(grade["storedResultRecordedAt"], first["recordedAt"])
        self.assertEqual(grade["storedResultFinalizationCutoff"],
                         first["finalizationCutoff"])
        self.assertEqual(grade["games"][0]["realizedFpts"], 25.0)

        repeat = lock_in.finalize(
            self.db, decision_id, now="2026-12-20T12:03:00+00:00")
        self.assertFalse(repeat["appended"])
        self.assertFalse(repeat["changed"])
        self.assertEqual(repeat["resultIdentity"], first_identity)
        self.assertEqual(repeat["evidenceRevision"], 1)
        self.assertEqual(repeat["evidenceClass"], "contemporaneous_local")
        self.assertEqual(repeat["games"][0]["realizedFpts"], 25.0)
        self.assertEqual(
            self.db.execute(
                "SELECT decision_id, recorded_at, payload "
                "FROM lock_in_decision_results WHERE decision_id=?",
                (decision_id,)).fetchall(),
            rows_before)

        # Current/future finalization selects revision 2 metadata; the saved
        # score from revision 1 remains unchanged even if a result revision is
        # appended for the changed evidence metadata.
        current = lock_in.finalize(
            self.db, decision_id, now="2026-12-20T12:10:00+00:00")
        self.assertEqual(current["evidenceRevision"], 2)
        self.assertEqual(current["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(current["authoritativeVerified"])
        self.assertEqual(current["games"][0]["realizedFpts"], 25.0)
        self.assertEqual(current["games"][0]["beat"], first["games"][0]["beat"])
        self.assertNotEqual(current["resultIdentity"], first_identity)
        first_row_after = self.db.execute(
            "SELECT decision_id, recorded_at, payload "
            "FROM lock_in_decision_results WHERE decision_id=? "
            "ORDER BY recorded_at LIMIT 1", (decision_id,)).fetchone()
        self.assertEqual(first_row_after, rows_before[0])
        listed = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of="2026-12-20T12:03:00+00:00")
        self.assertEqual(
            listed["decisions"][0]["latestResult"]["decisionEvidence"]
            ["evidenceRevision"], 1)

    def test_unknown_timing_legacy_rows_marked_uncertain(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        _import_attach(
            self.db, decision_id, c05_fixture_payload("c05-unknown-ev"))
        self.db.execute(
            "UPDATE lock_in_decision_evidence SET recorded_at='' "
            "WHERE decision_id=? AND evidence_revision=2", (decision_id,))
        self.db.commit()
        listed = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of="2026-12-20T12:15:00+00:00")
        item = listed["decisions"][0]
        # The known revision 1 is selected, but the presence of an unknown-
        # timing revision marks the whole historical state uncertain and
        # excludes authoritative claims.
        self.assertEqual(item["evidenceRevision"], 1)
        self.assertTrue(item["evidenceTimingUncertain"])
        self.assertTrue(item["currentSafety"]["evidenceTimingUncertain"])
        self.assertFalse(item["authoritativeVerified"])
        self.assertFalse(item["authoritativeProspectiveEligible"])
        self.assertIn("HISTORICAL_EVIDENCE_TIMING_UNKNOWN",
                      item["prospectiveBlockers"])
        self.assertTrue(item["evidenceHistory"][1]["timingUncertain"])
        self.assertFalse(item["evidenceHistory"][1]["selectableAtAsOf"])
        self.assertEqual(
            listed["summary"]["evidenceProvenance"]
            ["authoritativeVerifiedDecisions"], 0)

        # When every persisted revision has unknown timing, the legacy state
        # is explicitly selected as uncertain and never authoritative.
        unknown_evidence_decision = self._record(
            player="p2", game_id="0022600002",
            now="2026-12-20T12:24:00+00:00")
        lock_in.import_evidence(
            self.db,
            c05_fixture_payload(
                "c05-unknown-only-ev", playerId="p2",
                gameIds=["0022600002"]),
            now="2026-12-20T12:25:00+00:00",
            verifier=c05_fixture_verifier)
        # Attach without any evidence row persisted at a known time by
        # inserting a single unknown-timing row directly after a normal attach.
        imported_unknown = lock_in.import_evidence(
            self.db,
            c05_fixture_payload(
                "c05-unknown-only-ev-2", playerId="p2",
                gameIds=["0022600002"]),
            now="2026-12-20T12:26:00+00:00",
            verifier=c05_fixture_verifier)
        # Remove the earlier revision and force the remaining revision's local
        # persisted time to unknown.
        attached_unknown = lock_in.attach_evidence(
            self.db, unknown_evidence_decision["decisionId"],
            evidence_ids=[imported_unknown["evidenceId"]],
            now="2026-12-20T12:27:00+00:00")
        self.db.execute(
            "UPDATE lock_in_decision_evidence SET recorded_at='' "
            "WHERE decision_id=?",
            (unknown_evidence_decision["decisionId"],))
        self.db.commit()
        unknown_only = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=unknown_evidence_decision["decisionId"],
            as_of="2026-12-20T12:30:00+00:00")
        unknown_only_item = unknown_only["decisions"][0]
        self.assertEqual(unknown_only_item["evidenceAvailability"],
                         "unknown_timing_legacy")
        self.assertTrue(unknown_only_item["evidenceTimingUncertain"])
        self.assertFalse(unknown_only_item["authoritativeVerified"])
        self.assertFalse(unknown_only_item["authoritativeProspectiveEligible"])
        self.assertIn("HISTORICAL_EVIDENCE_TIMING_UNKNOWN",
                      unknown_only_item["prospectiveBlockers"])
        self.assertTrue(
            all(entry["timingUncertain"]
                for entry in unknown_only_item["evidenceHistory"]))

        # A decision row with unknown local recording time is explicitly
        # uncertain/unavailable at a historical cutoff, never authoritative.
        unknown_decision = self._record(
            player="p2", game_id="0022600002",
            now="2026-12-20T12:20:00+00:00")
        self.db.execute(
            "UPDATE lock_in_decisions SET recorded_at='' WHERE decision_id=?",
            (unknown_decision["decisionId"],))
        self.db.commit()
        unknown_listed = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=unknown_decision["decisionId"],
            as_of="2026-12-20T12:30:00+00:00")
        unknown_item = unknown_listed["decisions"][0]
        self.assertTrue(unknown_item["decisionTimingUncertain"])
        self.assertFalse(unknown_item["authoritativeVerified"])
        self.assertIn("DECISION_RECORDED_AT_UNKNOWN",
                      unknown_item["prospectiveBlockers"])
        with self.assertRaises(lock_in.HistoricalDecisionUnavailable) as caught:
            lock_in.grade_as_of(
                self.db, unknown_decision["decisionId"],
                now="2026-12-20T12:30:00+00:00")
        self.assertEqual(caught.exception.code,
                         "DECISION_RECORDED_AT_UNKNOWN")

    def test_old_snapshot_expiry_fails_explicitly_without_latest_fallback(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        _import_attach(
            self.db, decision_id, c05_fixture_payload("c05-snapshot-ev"))
        self.db.execute(
            "DELETE FROM snapshots WHERE league=? AND roster=?",
            (LEAGUE, ROSTER))
        self.db.commit()
        rows_before = _db_counts(self.db)
        with self.assertRaises(lock_in.ForecastRevisionExpired):
            lock_in.grade_as_of(
                self.db, decision_id, now="2026-12-20T12:15:00+00:00")
        with self.assertRaises(lock_in.ForecastRevisionExpired):
            lock_in.finalize(
                self.db, decision_id, now="2026-12-20T12:15:00+00:00")
        self.assertEqual(_db_counts(self.db), rows_before)
        listed = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of="2026-12-20T12:15:00+00:00")
        item = listed["decisions"][0]
        self.assertEqual(item["evidenceRevision"], 2)
        self.assertEqual(item["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(item["authoritativeVerified"])
        row = listed["prospectiveSample"]["results"][0] if (
            isinstance(listed.get("prospectiveSample"), dict)
            and listed["prospectiveSample"].get("results")) else None
        if row is not None:
            self.assertIs(row.get("snapshotVerified"), False)
        else:
            sample = listed["decisions"][0].get("prospectiveSample") or {}
            self.assertIs(sample.get("snapshotVerified"), False)

    def test_stored_result_cutoff_vs_execution_actual_time_labelled(self):
        decision = record_decision(
            self.db, now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        decision_id = decision["decisionId"]
        _save_appearances(
            self.db, [_played(GAME, "2026-12-12", pts=25)],
            "2026-12-13T06:00:00+00:00")
        result = lock_in.finalize(
            self.db, decision_id, now="2026-12-14T00:00:00+00:00")
        self.assertTrue(result["appended"])
        self.assertEqual(result["finalizationCutoff"],
                         "2026-12-14T00:00:00.000000+00:00")
        self.assertNotEqual(result["recordedAt"], result["finalizationCutoff"])
        listed = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of="2026-12-14T12:00:00+00:00")
        item = listed["decisions"][0]
        latest = item["latestResult"]
        self.assertEqual(latest["finalizationCutoff"],
                         "2026-12-14T00:00:00.000000+00:00")
        self.assertEqual(latest["recordedAt"], result["recordedAt"])
        self.assertEqual(latest["actualExecutionTime"], result["recordedAt"])
        self.assertTrue(latest["storedAfterRequestedAsOf"])
        self.assertTrue(latest["reconstructedStoredLater"])
        grade = lock_in.grade_as_of(
            self.db, decision_id, now="2026-12-14T00:00:00+00:00")
        self.assertTrue(grade["storedResultPresent"])
        self.assertEqual(grade["storedResultRecordedAt"], result["recordedAt"])
        self.assertEqual(grade["storedResultFinalizationCutoff"],
                         "2026-12-14T00:00:00.000000+00:00")

    def test_prospective_summary_and_form_replay_cutoff(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        _import_attach(
            self.db, decision_id, c05_fixture_payload("c05-summary-ev"))
        historical = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=READ_AT)
        self.assertEqual(
            historical["summary"]["evidenceProvenance"]
            ["authoritativeVerifiedDecisions"], 0)
        self.assertEqual(
            historical["summary"]["evidenceProvenance"]
            ["authoritativeProspectiveEligibleDecisions"], 0)
        self.assertEqual(
            historical["prospectiveSample"]["provenanceCounts"]
            ["retrospective_local"], 1)
        self.assertEqual(
            historical["prospectiveSample"]["provenanceCounts"]
            ["independently_verified_contemporaneous"], 0)
        current = lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id)
        self.assertEqual(
            current["summary"]["evidenceProvenance"]
            ["authoritativeVerifiedDecisions"], 1)
        self.assertEqual(
            current["summary"]["evidenceProvenance"]
            ["authoritativeProspectiveEligibleDecisions"], 1)
        self.assertEqual(
            current["prospectiveSample"]["provenanceCounts"]
            ["independently_verified_contemporaneous"], 1)

        historical_report = fr.prospective_report(
            self.db, now=READ_AT)
        self.assertEqual(historical_report["decisionCount"], 1)
        historical_row = historical_report["results"][0]
        self.assertEqual(historical_row["evidenceClass"],
                         "retrospective_local")
        self.assertFalse(historical_row["authoritativePreOutcomeEligible"])
        self.assertFalse(historical_row["authoritativeProspectiveEligible"])
        self.assertFalse(historical_row["authoritativeSampleMember"])
        current_report = fr.prospective_report(
            self.db, now="2026-12-20T12:15:00+00:00")
        current_row = current_report["results"][0]
        self.assertEqual(current_row["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(current_row["authoritativePreOutcomeEligible"])

    def test_read_only_db_hash_stability_and_cli_as_of_paths(self):
        decision = self._record()
        decision_id = decision["decisionId"]
        _import_attach(
            self.db, decision_id, c05_fixture_payload("c05-readonly-ev"))
        # Persist a historical result before attachment for read-only checks.
        replayed = self._record(
            player="p2", game_id="0022600002",
            now="2026-12-20T12:00:00+00:00")
        self.db.commit()
        db_hash_before = hashlib.sha256(
            self.db_path.read_bytes()).hexdigest()
        counts_before = _db_counts(self.db)
        lock_in.list_decisions(
            self.db, league=LEAGUE, roster=ROSTER,
            decision_id=decision_id, as_of=READ_AT)
        lock_in.resolve_decision_state(
            self.db, decision_id, as_of=READ_AT)
        lock_in.grade_as_of(self.db, decision_id, now=READ_AT)
        lock_in.list_decisions(self.db, league=LEAGUE, roster=ROSTER,
                               as_of=READ_AT)
        fr.prospective_report(self.db, now=READ_AT)
        self.db.commit()
        self.assertEqual(_db_counts(self.db), counts_before)
        self.assertEqual(
            hashlib.sha256(self.db_path.read_bytes()).hexdigest(),
            db_hash_before)
        self.assertEqual(replayed["decisionId"] != decision_id, True)

        env = {
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
        }

        def run(*args):
            return subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "--db",
                 str(self.db_path), *args],
                capture_output=True, text=True, env=env, check=True)

        listed_cli = json.loads(run(
            "lock-in", "list", "--league", LEAGUE, "--roster", ROSTER,
            "--decision-id", decision_id, "--as-of", READ_AT).stdout)
        cli_item = listed_cli["decisions"][0]
        self.assertEqual(cli_item["evidenceRevision"], 1)
        self.assertEqual(cli_item["evidenceClass"], "retrospective_local")
        self.assertEqual(len(cli_item["evidenceHistory"]), 1)
        grade_cli = json.loads(run(
            "lock-in", "grade-as-of", "--decision-id", decision_id,
            "--as-of", READ_AT).stdout)
        self.assertEqual(grade_cli["gradeMode"], "as_of_read_only")
        self.assertEqual(grade_cli["evidenceRevision"], 1)
        self.assertEqual(grade_cli["decisionEvidence"]["evidenceClass"],
                         "retrospective_local")
        current_cli = json.loads(run(
            "lock-in", "list", "--league", LEAGUE, "--roster", ROSTER,
            "--decision-id", decision_id).stdout)
        current_item = current_cli["decisions"][0]
        self.assertEqual(current_item["evidenceRevision"], 2)
        self.assertEqual(current_item["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(current_item["authoritativeVerified"])
        future_cli = json.loads(run(
            "lock-in", "list", "--league", LEAGUE, "--roster", ROSTER,
            "--decision-id", decision_id,
            "--as-of", "2026-12-20T11:59:00+00:00").stdout)
        self.assertEqual(future_cli["decisions"], [])
        self.assertEqual(future_cli["historicalUnavailable"][0]["reason"],
                         "DECISION_NOT_RECORDED_AT_CUTOFF")


if __name__ == "__main__":
    unittest.main()
