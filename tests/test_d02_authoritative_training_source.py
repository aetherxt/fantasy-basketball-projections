"""D02 regression tests: bind authoritative training outcomes to source evidence.

All fixtures are synthetic/engineering contract data (in-memory or temporary
SQLite revision fixtures).  They verify authority/source-binding behavior only
and never claim real player/game evidence, real OOF validation or activation.
"""
from __future__ import annotations

import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from . import ml_composer_evidence as mce
from . import ml_counts_oof as counts_oof
from . import ml_direct_oof as direct_oof
from . import ml_features as mf
from . import ml_forest_oof as forest_oof
from . import ml_replay as mr
from . import replay_origin as replay
from .test_c25_training_label_source_binding import _case, _outcome

CUTOFF = "2026-10-28T12:00:00+00:00"
DATE_RANGE = ("2025-10-21", "2026-10-28")


def _unbound_store(rows, *, markers=None):
    """Caller-supplied in-memory row mapping store (unbound source)."""
    payload = {"rows": list(rows)}
    if markers:
        payload.update(markers)
    return mf.OutcomeRevisionStore(payload)


def _retained_sqlite_fixture(rows):
    """Create a temporary file-backed retained SQLite revision fixture."""
    tmpdir = tempfile.TemporaryDirectory(prefix="d02-sqlite-")
    db_path = Path(tmpdir.name) / "revisions.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE appearances (game TEXT NOT NULL, player TEXT NOT NULL, "
        "date TEXT NOT NULL, body BLOB NOT NULL, known_from TEXT)")
    conn.execute(
        "CREATE TABLE appearance_revisions (game TEXT NOT NULL, "
        "player TEXT NOT NULL, date TEXT NOT NULL, known_from TEXT, "
        "known_until TEXT, body BLOB NOT NULL)")
    for row in rows:
        body = {key: value for key, value in row.items()
                if key not in ("known_from", "known_until", "current",
                               "knownFrom", "knownUntil")}
        known_from = row.get("known_from", row.get("knownFrom"))
        known_until = row.get("known_until", row.get("knownUntil"))
        current = bool(row.get("current", True))
        if current and known_until in (None, ""):
            conn.execute(
                "INSERT INTO appearances VALUES (?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], replay.pack(body), known_from))
        else:
            conn.execute(
                "INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], known_from, known_until,
                 replay.pack(body)))
    conn.commit()
    return conn, tmpdir


class InMemoryAuthorityDefectTests(unittest.TestCase):
    def setUp(self):
        self.row = _outcome(
            "1", "2025-11-01", game="0022500001",
            known_from="2025-11-02T01:00:00Z")
        self.oid = mf.outcome_id("2025-11-01", "0022500001", "1")
        self.in_memory_store = _unbound_store([self.row])
        self.manifest = mf.build_training_label_source_manifest(
            self.in_memory_store)

    def test_audit_probe_in_memory_row_and_manifest_default_diagnostic(self):
        # Manifest built from a caller mapping must not self-certify.
        self.assertFalse(self.manifest["verification"]["verified"])
        self.assertTrue(
            self.manifest["verification"]["callerClaimedVerified"])
        self.assertEqual(self.manifest["authorityBasis"],
                         "unbound_structural_only")
        no_source = mf.validate_training_label_source_manifest(self.manifest)
        self.assertFalse(no_source["valid"])
        self.assertFalse(no_source["authoritative"])
        self.assertFalse(no_source["externalVerified"])
        self.assertEqual(no_source["externalVerification"]["outcome"],
                         "failed")
        self.assertIn("source_manifest_external_verification_missing",
                      no_source["reasons"])
        # Strict default: raw in-memory store and its manifest are diagnostic.
        for label, source in (("store", self.in_memory_store),
                              ("manifest", self.manifest)):
            snapshot = mf.build_training_label_snapshot(
                source=source, fit_cutoff="2025-12-20T12:00:00Z",
                require_authoritative=True, scoring_weights={"pts": 1})
            self.assertFalse(snapshot["authoritative"], label)
            self.assertTrue(snapshot["diagnosticOnly"], label)
            self.assertEqual(snapshot["outcomeIds"], [], label)
            self.assertEqual(snapshot["trainingOutcomeIds"], [], label)
            self.assertFalse(snapshot["externalVerification"]["verified"],
                             label)
            self.assertEqual(snapshot["externalVerification"]["outcome"],
                             "failed", label)
            self.assertTrue(snapshot["sourceBinding"]["authorityReasons"],
                            label)
            # Readable diagnostic snapshot retains the rejected row/reason.
            self.assertEqual(snapshot["diagnosticCohort"]["outcomeCount"], 1)
            self.assertIn(self.oid,
                          snapshot["diagnosticCohort"]["outcomeIds"])
            self.assertTrue(snapshot["diagnosticCohort"]["reasons"][self.oid])
        # Default non-strict snapshot is diagnostic with the row readable in
        # the diagnostic cohort and excluded from authoritative primary.
        default_snapshot = mf.build_training_label_snapshot(
            store=self.in_memory_store, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1})
        self.assertFalse(default_snapshot["authoritative"])
        self.assertTrue(default_snapshot["diagnosticOnly"])
        self.assertEqual(default_snapshot["outcomeIds"], [])
        self.assertEqual(default_snapshot["diagnosticCohort"]["outcomeCount"], 1)
        self.assertIn("unbound_in_memory_source",
                      default_snapshot["sourceBinding"]["authorityReasons"])
        validated = mf.validate_training_label_snapshot(
            default_snapshot, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1})
        self.assertTrue(validated["valid"])
        self.assertFalse(validated["authoritative"])
        self.assertFalse(validated["sourceBindingVerified"])
        self.assertEqual(validated["externalVerification"]["outcome"],
                         "not_performed")
        with self.assertRaises(ValueError) as ctx:
            mf.validate_training_label_snapshot(
                default_snapshot, fit_cutoff="2025-12-20T12:00:00Z",
                scoring_weights={"pts": 1}, require_authoritative=True)
        self.assertIn("training_label_external_verification_failed",
                      str(ctx.exception))

    def test_raw_dictionary_and_self_cloned_manifest_comparisons_insufficient(self):
        raw_snapshot = mf.build_training_label_snapshot(
            source={"rows": [self.row]}, fit_cutoff="2025-12-20T12:00:00Z",
            require_authoritative=True, scoring_weights={"pts": 1})
        self.assertFalse(raw_snapshot["authoritative"])
        self.assertEqual(raw_snapshot["outcomeIds"], [])
        self.assertEqual(raw_snapshot["sourceBinding"]["sourceKind"],
                         "diagnostic_unverified_source")
        for label, source in (
                ("self", self.manifest),
                ("clone", copy.deepcopy(self.manifest)),
                ("unbound_store", self.in_memory_store),
                ("raw_mapping", {"rows": [self.row]})):
            validation = mf.validate_training_label_source_manifest(
                self.manifest, source=source)
            self.assertFalse(validation["valid"], label)
            self.assertFalse(validation["authoritative"], label)
            self.assertFalse(validation["externalVerified"], label)
            self.assertEqual(validation["externalVerification"]["outcome"],
                             "failed", label)
        self_validation = mf.validate_training_label_source_manifest(
            self.manifest, source=self.manifest)
        self.assertIn("source_manifest_comparison_not_independent",
                      self_validation["reasons"])
        clone_validation = mf.validate_training_label_source_manifest(
            self.manifest, source=copy.deepcopy(self.manifest))
        self.assertIn("source_manifest_comparison_not_independent",
                      clone_validation["reasons"])
        # Snapshot comparison against an in-memory mapping is also
        # insufficient when any authority is claimed.
        verified_snapshot = mf.build_training_label_snapshot(
            store=self.in_memory_store, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1}, source_verifier=lambda **kwargs: {
                "verified": True})
        self.assertTrue(verified_snapshot["authoritative"])
        self.assertEqual(
            verified_snapshot["externalVerification"]["method"],
            "trusted_source_verifier")
        against_store = mf.validate_training_label_snapshot(
            verified_snapshot, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1}, source=self.in_memory_store)
        self.assertTrue(against_store["valid"])
        self.assertFalse(against_store["authoritative"])
        self.assertTrue(against_store["downgradedToDiagnostic"])
        self.assertEqual(against_store["externalVerification"]["outcome"],
                         "failed")
        self.assertTrue(any(
            "not_independent" in reason or "unbound_in_memory_source" in reason
            for reason in against_store["authorityReasons"]))
        against_manifest = mf.validate_training_label_snapshot(
            verified_snapshot, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1}, source=self.manifest)
        self.assertFalse(against_manifest["authoritative"])
        self.assertTrue(against_manifest["externalVerification"]["reasons"])

    def test_synthetic_relabeling_and_verifier_refusal_or_exception(self):
        # Explicit real relabeling of an unbound store cannot promote rows.
        relabeled = mf.build_training_label_snapshot(
            store=self.in_memory_store, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1}, evidence_kind="real",
            require_authoritative=True)
        self.assertFalse(relabeled["authoritative"])
        self.assertEqual(relabeled["outcomeIds"], [])
        self.assertEqual(relabeled["sourceEvidenceKind"],
                         "diagnostic_unverified_source")
        # Fixture markers remain diagnostic even when a verifier accepts.
        fixture_store = _unbound_store(
            [self.row], markers={"contractFixtureOnly": True})
        fixture_snapshot = mf.build_training_label_snapshot(
            store=fixture_store, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1},
            source_verifier=lambda **kwargs: {"verified": True})
        self.assertFalse(fixture_snapshot["authoritative"])
        self.assertFalse(fixture_snapshot["externalVerification"]["verified"])
        fixture_manifest = mf.build_training_label_source_manifest(fixture_store)
        fixture_validation = mf.validate_training_label_source_manifest(
            fixture_manifest,
            verifier=lambda **kwargs: {"verified": True})
        self.assertFalse(fixture_validation["authoritative"])
        self.assertFalse(fixture_validation["externalVerified"])
        self.assertIn("fixture_source_manifest_diagnostic_only",
                      fixture_validation["reasons"])
        # Verifier refusal.
        refused_manifest = mf.validate_training_label_source_manifest(
            self.manifest,
            verifier=lambda **kwargs: {"verified": False, "reason": "nope"})
        self.assertFalse(refused_manifest["valid"])
        self.assertFalse(refused_manifest["externalVerified"])
        self.assertEqual(refused_manifest["externalVerification"]["outcome"],
                         "failed")
        self.assertIn("source_verifier_rejected", refused_manifest["reasons"])
        # Verifier exception.
        def _boom(**kwargs):
            raise RuntimeError("verifier unavailable")
        errored_manifest = mf.validate_training_label_source_manifest(
            self.manifest, verifier=_boom)
        self.assertFalse(errored_manifest["valid"])
        self.assertFalse(errored_manifest["externalVerified"])
        self.assertEqual(errored_manifest["externalVerification"]["outcome"],
                         "failed")
        self.assertIn("source_verifier_error", errored_manifest["reasons"])
        refused_snapshot = mf.build_training_label_snapshot(
            store=self.in_memory_store, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1}, require_authoritative=True,
            source_verifier=lambda **kwargs: {
                "verified": False, "reason": "refused"})
        self.assertFalse(refused_snapshot["authoritative"])
        self.assertEqual(refused_snapshot["outcomeIds"], [])
        self.assertIn("source_verifier_rejected",
                      refused_snapshot["externalVerification"]["reasons"])
        errored_snapshot = mf.build_training_label_snapshot(
            store=self.in_memory_store, fit_cutoff="2025-12-20T12:00:00Z",
            scoring_weights={"pts": 1}, require_authoritative=True,
            source_verifier=_boom)
        self.assertFalse(errored_snapshot["authoritative"])
        self.assertTrue(any(
            "source_verifier_error" in reason
            for reason in errored_snapshot["externalVerification"]["reasons"]))


class RetainedSqlitePositiveControlTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            _outcome("p1", "2026-10-15", game="0022601001", pts=20,
                     known_from="2026-10-16T12:00:00+00:00"),
            _outcome("p2", "2026-10-17", game="0022601002", pts=14,
                     known_from="2026-10-18T12:00:00+00:00"),
        ]
        self.conn, self.tmpdir = _retained_sqlite_fixture(self.rows)
        self.store = mf.OutcomeRevisionStore(self.conn)
        self.snapshot = mf.build_training_label_snapshot(
            store=self.store, fit_cutoff=CUTOFF, date_range=DATE_RANGE,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.cases = [
            _case("2026-10-15", "p1", "0022601001"),
            _case("2026-10-17", "p2", "0022601002"),
        ]

    def tearDown(self):
        self.conn.close()
        self.tmpdir.cleanup()

    def test_retained_sqlite_positive_snapshot_manifest_and_fit_binding(self):
        self.assertEqual(self.store.source_basis, "retained_sqlite_database")
        self.assertTrue(self.store.authority_eligible)
        self.assertTrue(self.snapshot["authoritative"])
        self.assertEqual(len(self.snapshot["outcomeIds"]), 2)
        self.assertEqual(self.snapshot["externalVerification"]["outcome"],
                         "verified")
        self.assertTrue(self.snapshot["externalVerification"]["verified"])
        validation = mf.validate_training_label_snapshot(
            self.snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS, source=self.conn)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["authoritative"])
        self.assertTrue(validation["externalVerified"])
        self.assertEqual(validation["externalVerification"]["outcome"],
                         "verified")
        # Snapshot self-claim alone is insufficient without external source.
        unverified = mf.validate_training_label_snapshot(
            self.snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(unverified["valid"])
        self.assertFalse(unverified["authoritative"])
        self.assertTrue(unverified["downgradedToDiagnostic"])
        self.assertFalse(unverified["externalVerified"])
        self.assertEqual(unverified["externalVerification"]["outcome"],
                         "failed")
        self.assertIn("training_label_external_verification_not_established",
                      unverified["authorityReasons"])
        with self.assertRaises(ValueError) as ctx:
            mf.validate_training_label_snapshot(
                self.snapshot, fit_cutoff=CUTOFF,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)
        self.assertIn("training_label_external_verification_failed",
                      str(ctx.exception))
        # Manifest built from retained DB is verified; self/clone comparisons
        # and no-source validation remain insufficient.
        manifest = mf.build_training_label_source_manifest(self.store)
        self.assertTrue(manifest["verification"]["verified"])
        self.assertEqual(manifest["authorityBasis"],
                         "retained_sqlite_source_verified")
        manifest_validation = mf.validate_training_label_source_manifest(
            manifest, source=self.conn)
        self.assertTrue(manifest_validation["valid"])
        self.assertTrue(manifest_validation["authoritative"])
        self.assertTrue(manifest_validation["externalVerified"])
        for label, source in (("self", manifest),
                              ("clone", copy.deepcopy(manifest))):
            rejected = mf.validate_training_label_source_manifest(
                manifest, source=source)
            self.assertFalse(rejected["valid"], label)
            self.assertFalse(rejected["authoritative"], label)
            self.assertIn("source_manifest_comparison_not_independent",
                          rejected["reasons"], label)
        no_source = mf.validate_training_label_source_manifest(manifest)
        self.assertFalse(no_source["valid"])
        self.assertFalse(no_source["authoritative"])
        self.assertEqual(no_source["externalVerification"]["outcome"],
                         "failed")
        # Frozen manifest built from retained source resolves authoritatively
        # only when retained source/verifier is supplied.
        manifest_snapshot = mf.build_training_label_snapshot(
            source=manifest, fit_cutoff=CUTOFF, date_range=DATE_RANGE,
            scoring_weights=mr.PRIMARY_WEIGHTS, retained_source=self.conn)
        self.assertTrue(manifest_snapshot["authoritative"])
        self.assertTrue(mf.validate_training_label_snapshot(
            manifest_snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            source=self.conn)["authoritative"])
        manifest_no_source_snapshot = mf.build_training_label_snapshot(
            source=manifest, fit_cutoff=CUTOFF, date_range=DATE_RANGE,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(manifest_no_source_snapshot["authoritative"])
        self.assertEqual(manifest_no_source_snapshot["outcomeIds"], [])
        # A manifest-backed store that retains its verified connection can
        # itself be independently re-resolved during snapshot validation.
        manifest_store = mf.OutcomeRevisionStore(
            manifest, retained_source=self.conn)
        self.assertTrue(manifest_store.authority_eligible)
        manifest_store_snapshot = mf.build_training_label_snapshot(
            store=manifest_store, fit_cutoff=CUTOFF, date_range=DATE_RANGE,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(manifest_store_snapshot["authoritative"])
        store_source_validation = mf.validate_training_label_snapshot(
            manifest_store_snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS, source=manifest_store)
        self.assertTrue(store_source_validation["valid"])
        self.assertTrue(store_source_validation["authoritative"])
        self.assertTrue(store_source_validation["externalVerified"])
        # Subset projection remains bound to the same verified source.
        subset = mf.filter_training_label_snapshot_subset(
            self.snapshot, [self.snapshot["outcomeIds"][0]])
        subset_validation = mf.validate_training_label_snapshot(
            subset, fit_cutoff=CUTOFF, scoring_weights=mr.PRIMARY_WEIGHTS,
            source=self.conn)
        self.assertTrue(subset_validation["valid"])
        self.assertTrue(subset_validation["authoritative"])
        self.assertTrue(subset_validation["subsetView"])

    def test_retained_sqlite_changed_row_bytes_and_content_rejected(self):
        # Raw BLOB bytes changed while canonical decoded body is identical.
        original = {key: value for key, value in self.rows[0].items()
                    if key not in ("known_from", "known_until", "current")}
        altered_encoding = json.dumps(original).encode("utf-8")
        self.conn.execute(
            "UPDATE appearances SET body=? WHERE player='p1'",
            (altered_encoding,))
        self.conn.commit()
        changed_bytes = mf.validate_training_label_snapshot(
            self.snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS, source=self.conn)
        self.assertFalse(changed_bytes["valid"])
        self.assertFalse(changed_bytes["authoritative"])
        self.assertTrue(any(
            code in changed_bytes["reasons"]
            for code in ("training_label_source_binding_mismatch",
                         "training_label_source_revision_missing")))
        # Restore and change logical row content -> revision/body mismatch.
        self.conn.execute(
            "UPDATE appearances SET body=? WHERE player='p1'",
            (replay.pack({**original, "pts": 44}),))
        self.conn.commit()
        changed_content = mf.validate_training_label_snapshot(
            self.snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS, source=self.conn)
        self.assertFalse(changed_content["valid"])
        self.assertFalse(changed_content["authoritative"])
        self.assertIn("training_label_source_revision_missing",
                      changed_content["reasons"])
        # Manifest validation against changed retained rows also fails.
        other_conn, other_tmpdir = _retained_sqlite_fixture(self.rows)
        try:
            manifest = mf.build_training_label_source_manifest(other_conn)
            changed_manifest = mf.validate_training_label_source_manifest(
                manifest, source=self.conn)
        finally:
            other_conn.close()
            other_tmpdir.cleanup()
        self.assertFalse(changed_manifest["valid"])
        self.assertFalse(changed_manifest["authoritative"])

    def test_old_unbound_snapshot_and_manifest_claims_downgrade_to_diagnostic(self):
        # Simulate a pre-D02 C25 snapshot artifact: authoritative claim and
        # source binding but no external verification outcome.
        legacy_snapshot = copy.deepcopy(self.snapshot)
        for key in ("externalVerification", "authorityReasons",
                    "downgradedToDiagnostic"):
            legacy_snapshot.pop(key, None)
        legacy_binding = legacy_snapshot["sourceBinding"]
        for key in ("externalVerification", "sourceBasis", "authorityReasons"):
            legacy_binding.pop(key, None)
        validation = mf.validate_training_label_snapshot(
            legacy_snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(validation["valid"])
        self.assertFalse(validation["authoritative"])
        self.assertTrue(validation["downgradedToDiagnostic"])
        self.assertFalse(validation["externalVerified"])
        self.assertEqual(validation["externalVerification"]["outcome"],
                         "failed")
        self.assertIn("training_label_external_verification_not_established",
                      validation["authorityReasons"])
        with self.assertRaises(ValueError) as ctx:
            mf.validate_training_label_snapshot(
                legacy_snapshot, fit_cutoff=CUTOFF,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)
        self.assertIn("training_label_external_verification_failed",
                      str(ctx.exception))
        # A fit manifest built from the downgraded snapshot without an
        # independent source stays diagnostic at every level.
        downgraded_manifest = mr.build_corrected_fit_manifest(
            fit_cutoff=CUTOFF, training_label_snapshot=legacy_snapshot,
            training_cases=self.cases, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(downgraded_manifest["authoritative"])
        label_validation = downgraded_manifest["trainingLabelValidation"]
        self.assertFalse(label_validation["authoritative"])
        self.assertTrue(label_validation["downgradedToDiagnostic"])
        binding = downgraded_manifest["trainingLabelBinding"]
        self.assertFalse(binding["authoritative"])
        self.assertFalse(binding["externalVerified"])
        self.assertFalse(binding["sourceBindingVerified"])
        self.assertEqual(binding["externalVerification"]["outcome"], "failed")
        binding_check = mr.validate_fit_manifest_label_binding(
            downgraded_manifest, snapshot=legacy_snapshot,
            fit_cutoff=CUTOFF, scoring_weights=mr.PRIMARY_WEIGHTS,
            training_cases=self.cases)
        self.assertTrue(binding_check["valid"])
        self.assertFalse(binding_check["authoritative"])
        self.assertFalse(binding_check["externalVerified"])
        with self.assertRaises(ValueError) as ctx:
            mr.validate_fit_manifest_label_binding(
                downgraded_manifest, snapshot=legacy_snapshot,
                fit_cutoff=CUTOFF, scoring_weights=mr.PRIMARY_WEIGHTS,
                training_cases=self.cases, require_authoritative=True)
        self.assertIn("training_label_external_verification_failed",
                      str(ctx.exception))
        # Even a forged old-style binding that claims authority and verified
        # source binding without an external verification outcome is refused.
        forged = copy.deepcopy(downgraded_manifest)
        forged["trainingLabelBinding"]["authoritative"] = True
        forged["trainingLabelBinding"]["sourceBindingVerified"] = True
        with self.assertRaises(ValueError) as ctx:
            mr.validate_fit_manifest_label_binding(
                forged, require_authoritative=True)
        self.assertIn("external_verification_missing", str(ctx.exception))
        # Pre-D02 frozen manifest (verified flag only, no external evidence)
        # reloads as a diagnostic store, never authoritative.
        legacy_manifest = mf.build_training_label_source_manifest(self.store)
        legacy_manifest.pop("authorityBasis", None)
        legacy_manifest.pop("diagnosticOnly", None)
        legacy_manifest["verification"] = {
            "verified": True,
            "method": "direct_retained_outcome_revision_store",
            "sourceContractVersion": mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
            "storeDigest": legacy_manifest["storeDigest"],
        }
        for entry in legacy_manifest.get("entries") or []:
            entry.pop("sourceRowBytesSha256", None)
        legacy_manifest["sourceManifestSha256"] = replay.canonical_sha256({
            key: value for key, value in legacy_manifest.items()
            if key != "sourceManifestSha256"})
        self.assertTrue(legacy_manifest["verification"]["verified"])
        legacy_validation = mf.validate_training_label_source_manifest(
            legacy_manifest)
        self.assertFalse(legacy_validation["externalVerified"])
        self.assertFalse(legacy_validation["authoritative"])
        self.assertIn("source_manifest_external_verification_missing",
                      legacy_validation["reasons"])
        # Supplying the matching independent retained database at reload
        # re-verifies the legacy record content.
        rechecked = mf.validate_training_label_source_manifest(
            legacy_manifest, source=self.conn)
        self.assertTrue(rechecked["externalVerified"])
        self.assertTrue(rechecked["authoritative"])
        reloaded_store = mf.OutcomeRevisionStore(legacy_manifest)
        self.assertFalse(reloaded_store.authority_eligible)
        self.assertEqual(reloaded_store.source_basis,
                         "unverified_frozen_label_source_manifest")
        self.assertEqual(reloaded_store.source_evidence_kind,
                         "diagnostic_unverified_source")
        reloaded_snapshot = mf.build_training_label_snapshot(
            source=legacy_manifest, fit_cutoff=CUTOFF,
            date_range=DATE_RANGE, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(reloaded_snapshot["authoritative"])
        self.assertTrue(reloaded_snapshot["diagnosticOnly"])
        self.assertEqual(reloaded_snapshot["outcomeIds"], [])
        self.assertEqual(
            reloaded_snapshot["sourceBinding"]["sourceKind"],
            "unverified_frozen_label_source_manifest")
        self.assertEqual(
            reloaded_snapshot["externalVerification"]["outcome"], "failed")

    def test_positive_fit_manifest_and_real_mode_consumer_entry_points(self):
        manifest = mr.build_corrected_fit_manifest(
            fit_cutoff=CUTOFF, training_label_snapshot=self.snapshot,
            training_cases=self.cases, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True, label_source=self.conn,
            validate_origin="2026-10-30T12:00:00+00:00",
            evaluated_outcome_ids=[])
        self.assertTrue(manifest["authoritative"])
        binding = manifest["trainingLabelBinding"]
        self.assertTrue(binding["sourceBindingVerified"])
        self.assertTrue(binding["externalVerified"])
        self.assertEqual(binding["externalVerification"]["outcome"],
                         "verified")
        verified = mr.validate_fit_manifest_label_binding(
            manifest, snapshot=self.snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS, training_cases=self.cases,
            source=self.conn, require_authoritative=True)
        self.assertTrue(verified["valid"])
        # Without external source, an old self-claimed manifest binding is not
        # accepted as authoritative.
        without_source = mr.validate_training_label_snapshot(
            self.snapshot, fit_cutoff=CUTOFF,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(without_source["authoritative"])
        # Representative real-mode consumers resolve the same retained rows.
        direct_snapshot = direct_oof._snapshot_for_block(
            {"blockId": "fold_1", "fitCutoff": CUTOFF},
            outcomes={}, revision_store=self.store,
            weights=mr.PRIMARY_WEIGHTS, require_authoritative=True)
        self.assertTrue(direct_snapshot["authoritative"])
        self.assertEqual(sorted(direct_snapshot["outcomeIds"]),
                         sorted(self.snapshot["outcomeIds"]))
        oid = self.snapshot["outcomeIds"][0]
        forest_snapshot = forest_oof._prepare_training_snapshot(
            {"blockId": "fold_1", "fitCutoff": CUTOFF,
             "manifestBlock": {
                 "fitManifest": {"trainingOutcomeIds": [oid]},
                 "training": {"outcomeIds": [oid]}}},
            outcomes={}, revision_store=self.store,
            require_authoritative=True,
            scoring_weights=mr.PRIMARY_WEIGHTS)[0]
        self.assertTrue(forest_snapshot["authoritative"])
        self.assertEqual(forest_snapshot["outcomeIds"], [oid])
        counts_snapshot = counts_oof.resolve_training_label_snapshot(
            {}, cutoff=CUTOFF, revision_store=self.store,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        self.assertTrue(counts_snapshot["authoritative"])
        self.assertEqual(sorted(counts_snapshot["outcomeIds"]),
                         sorted(self.snapshot["outcomeIds"]))
        resolved_outcome, resolution = mce.resolve_outcome_from_revision_store(
            self.store,
            {"gameId": "0022601001", "playerId": "p1",
             "targetDate": "2026-10-15"},
            cutoff=CUTOFF, league="test-league", season="2026",
            require_authoritative=True)
        self.assertIsNotNone(resolved_outcome)
        self.assertTrue(resolution["authoritative"])
        # Counts/forest unbound in-memory store refuses authoritative rows.
        in_memory = _unbound_store(self.rows)
        refused_counts = counts_oof.resolve_training_label_snapshot(
            {}, cutoff=CUTOFF, revision_store=in_memory,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        self.assertFalse(refused_counts["authoritative"])
        self.assertEqual(refused_counts["outcomeIds"], [])
        refused_outcome, refused_resolution = (
            mce.resolve_outcome_from_revision_store(
                in_memory,
                {"gameId": "0022601001", "playerId": "p1",
                 "targetDate": "2026-10-15"},
                cutoff=CUTOFF, league="test-league", season="2026",
                require_authoritative=True))
        self.assertIsNone(refused_outcome)
        self.assertFalse(refused_resolution["authoritative"])
        self.assertIn(refused_resolution["reason"], (
            "no_authoritative_revision_known_at_cutoff",
            "non_authoritative_revision_selected"))


if __name__ == "__main__":
    unittest.main()
