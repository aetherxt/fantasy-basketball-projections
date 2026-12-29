"""Regression tests for training source provenance."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import copy
import importlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest

from . import input_retention
from . import ml_composer_evidence as mce
from . import ml_counts_oof as counts_oof
from . import ml_counts_oof as mo
from . import ml_direct_oof as direct_oof
from . import ml_features as mf
from . import ml_forest_oof as forest_oof
from . import ml_minutes_oof as min_oof
from . import ml_replay as mr
from . import model
from . import replay_origin
from . import replay_origin as replay
from . import revision_store
from .service import _save_appearances
from .service import connect
from .service import pack
from .test_ml_corrected_dataset import _coherent_scoring_counts
from .test_ml_corrected_dataset import make_case
from .test_ml_corrected_dataset import played_row
from .test_revision_store import app_row


# Training label source binding

def _outcome(pid, day, *, game=None, pts=18, minutes=30.0,
             known_from=None, known_until=None, current=True,
             discipline_verified=True, tf=0, ff=0):
    game = game or f"00226{abs(hash(day)) % 1000000:06d}"
    row = played_row(
        pid, day, game=game, pts=pts, minutes=minutes,
        known_from=known_from, known_until=known_until, current=current)
    row["disciplineVerified"] = bool(discipline_verified)
    row["tf"] = int(tf)
    row["ff"] = int(ff)
    return row


def _store(rows, *, markers=None):
    if markers:
        payload = {"rows": list(rows)}
        payload.update(markers)
        return mf.OutcomeRevisionStore(payload)
    # Engineering retained SQLite revision fixture (D02 positive source
    # authority requires an independent retained record source).
    import sqlite3
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE appearances (game TEXT NOT NULL, player TEXT NOT NULL, "
        "date TEXT NOT NULL, body BLOB NOT NULL, known_from TEXT)")
    conn.execute(
        "CREATE TABLE appearance_revisions (game TEXT NOT NULL, "
        "player TEXT NOT NULL, date TEXT NOT NULL, known_from TEXT, "
        "known_until TEXT, body BLOB NOT NULL)")
    for row in rows:
        body = {key: value for key, value in row.items()
                if key not in ("known_from", "known_until", "current")}
        known_from = row.get("known_from", row.get("knownFrom"))
        known_until = row.get("known_until", row.get("knownUntil"))
        current = bool(row.get("current", True))
        if current and known_until in (None, ""):
            conn.execute(
                "INSERT INTO appearances VALUES (?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], replay.pack(body),
                 known_from))
        else:
            conn.execute(
                "INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], known_from, known_until,
                 replay.pack(body)))
    conn.commit()
    store = mf.OutcomeRevisionStore(conn)
    store._test_connection = conn
    return store


def _case(day, pid, game, *, origin=None, outcome_id=None, scoring_weights=None):
    origin = origin or (date.fromisoformat(day) - timedelta(days=1)).isoformat() \
        + "T12:00:00+00:00"
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    case = make_case(
        day, origin, game, pid,
        [{"source": "appearances",
          "revisionId": f"case-app:{day}:{game}:{pid}:{origin}",
          "availableAt": (replay.parse_timestamp(origin)
                          - timedelta(hours=2)).isoformat(),
          "evidenceQuality": "recorded_observation"}],
        split="training")
    if outcome_id:
        case["outcomeId"] = outcome_id
    case["scoringVersion"] = model.scoring_version(weights)
    return case


def _stripped_legacy_outcome():
    fixture = mo.build_synthetic_fold_fixture(players_per_date=1)
    oid = sorted(fixture["outcomes"])[0]
    outcome = copy.deepcopy(fixture["outcomes"][oid])
    for key in ("revisionId", "revisionProvenance", "authoritative",
                "diagnosticOnly", "revisionContractVersion",
                "outcomeRevisionVersion", "sourceRevision",
                "sourceObservation", "revisionSource", "gradingFinal",
                "source"):
        outcome.pop(key, None)
    return oid, outcome


class FallbackSourceBindingTests(unittest.TestCase):
    def test_audit_reproduction_stripped_coherent_outcome_cannot_authorize(self):
        oid, outcome = _stripped_legacy_outcome()
        self.assertIn("revisionKnownFrom", outcome)
        snapshot = mr._fallback_training_label_snapshot(
            {oid: outcome}, fit_cutoff="2025-12-20",
            training_start="2025-10-01", training_end="2025-12-20",
            require_authoritative=True, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(snapshot["authoritative"])
        self.assertTrue(snapshot["diagnosticOnly"])
        self.assertEqual(snapshot["outcomeIds"], [])
        self.assertEqual(snapshot["trainingOutcomeIds"], [])
        self.assertEqual(snapshot["inputs"], [])
        self.assertEqual(snapshot["sourceBinding"]["sourceKind"],
                         "diagnostic_unbound_outcomes")
        self.assertGreater(
            snapshot["counts"]["missingAuthoritativeTrainingLabelSourceCount"], 0)
        self.assertGreater(snapshot["counts"]["missingSourceRevisionIdCount"], 0)
        self.assertGreater(
            snapshot["counts"]["missingSourceRevisionProvenanceCount"], 0)
        serialized = json.dumps(snapshot)
        self.assertNotIn('"recorded_observation"', serialized)
        self.assertNotIn('"source": "appearance_revisions"', serialized)
        # Explicitly diagnostic validation is valid but non-authoritative.
        validated = mf.validate_training_label_snapshot(
            snapshot, fit_cutoff="2025-12-20",
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(validated["valid"])
        self.assertFalse(validated["authoritative"])
        self.assertTrue(validated["diagnosticOnly"])
        self.assertTrue(validated["unboundOutcomeFallback"])
        with self.assertRaises(ValueError) as ctx:
            mf.validate_training_label_snapshot(
                snapshot, fit_cutoff="2025-12-20",
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)
        self.assertIn("not authoritative", str(ctx.exception))

    def test_missing_source_id_and_claimed_authority_never_real(self):
        oid, outcome = _stripped_legacy_outcome()
        outcome["authoritative"] = True
        outcome["diagnosticOnly"] = False
        outcome["revisionKnownFrom"] = "2025-10-28T12:00:00+00:00"
        snapshot = mr._fallback_training_label_snapshot(
            {oid: outcome}, fit_cutoff="2025-12-20",
            training_start="2025-10-01", training_end="2025-12-20",
            require_authoritative=True, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(snapshot["authoritative"])
        self.assertEqual(snapshot["outcomeIds"], [])
        reasons = snapshot["sourceBinding"]["diagnosticReasons"][oid]
        self.assertIn("missing_source_revision_id", reasons)
        self.assertIn("unbound_outcome_dict_no_retained_source_binding", reasons)
        # Diagnostic fallback keeps only unknown/date-level quality, never
        # recorded_observation, and is explicitly non-promoting.
        diagnostic = mr._fallback_training_label_snapshot(
            {oid: outcome}, fit_cutoff="2025-12-20",
            training_start="2025-10-01", training_end="2025-12-20",
            require_authoritative=False, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(diagnostic["authoritative"])
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertTrue(diagnostic["realTrainingAuthority"] is False)
        self.assertTrue(diagnostic["realOofValidation"] is False)
        self.assertIn(oid, diagnostic["outcomes"])
        self.assertEqual(diagnostic["outcomes"][oid]["authoritative"], False)
        self.assertEqual(diagnostic["outcomes"][oid]["diagnosticOnly"], True)
        for entry in diagnostic["inputs"]:
            self.assertNotEqual(entry.get("evidenceQuality"),
                                "recorded_observation")
            self.assertFalse(entry.get("authoritative"))
        validation = mf.validate_training_label_snapshot(
            diagnostic, fit_cutoff="2025-12-20",
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(validation["valid"])
        self.assertFalse(validation["authoritative"])
        with self.assertRaises(ValueError):
            mr.build_corrected_fit_manifest(
                fit_cutoff="2025-12-20", training_label_snapshot=diagnostic,
                training_cases=[_case("2025-10-27", "900000", "0022600000")],
                require_authoritative=True, scoring_weights=mr.PRIMARY_WEIGHTS)

    def test_fixture_marked_outcomes_diagnostic_and_never_relabelled(self):
        oid, outcome = _stripped_legacy_outcome()
        outcome["gradingFinal"] = {
            "version": mf.GRADING_FINAL_VERSION,
            "source": "synthetic_fixture_only_not_real_oof",
            "finalVerified": True,
        }
        outcome["source"] = "fixture_only_diagnostic"
        snapshot = mr._fallback_training_label_snapshot(
            {oid: outcome}, fit_cutoff="2025-12-20",
            training_start="2025-10-01", training_end="2025-12-20",
            require_authoritative=True, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(snapshot["authoritative"])
        self.assertEqual(snapshot["outcomeIds"], [])
        diagnostic = mr._fallback_training_label_snapshot(
            {oid: outcome}, fit_cutoff="2025-12-20",
            training_start="2025-10-01", training_end="2025-12-20",
            require_authoritative=False, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(diagnostic["authoritative"])
        relabeled = copy.deepcopy(diagnostic)
        relabeled["authoritative"] = True
        relabeled["diagnosticOnly"] = False
        relabeled["sourceEvidenceKind"] = "real"
        relabeled["snapshotSha256"] = mf.c25_snapshot_sha256(relabeled)
        relabeled["sourceBinding"]["fullSnapshotSha256"] = relabeled["snapshotSha256"]
        relabeled["sourceBinding"]["snapshotSha256"] = relabeled["snapshotSha256"]
        validated = mf.validate_training_label_snapshot(
            relabeled, fit_cutoff="2025-12-20",
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(validated["valid"])
        self.assertIn("training_label_authority_not_supported_by_consumed_evidence",
                      validated["reasons"])


class SourceBackedSnapshotValidationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            _outcome("p1", "2026-10-15", game="0022601001", pts=20,
                     known_from="2026-10-16T12:00:00+00:00"),
            _outcome("p2", "2026-10-17", game="0022601002", pts=14,
                     known_from="2026-10-18T12:00:00+00:00"),
        ]
        self.store = _store(self.rows)
        self.cutoff = "2026-10-28T12:00:00+00:00"
        self.snapshot = mf.build_training_label_snapshot(
            store=self.store, fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(self.snapshot["authoritative"])

    def test_valid_source_backed_snapshot_and_manifest_binding(self):
        validation = mf.validate_training_label_snapshot(
            self.snapshot, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS, source=self.store)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["authoritative"])
        self.assertTrue(validation["sourceBindingVerified"])
        self.assertEqual(validation["sourceContractVersion"],
                         mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION)
        entries = self.snapshot["sourceBinding"]["entries"]
        self.assertEqual(len(entries), 2)
        for entry in entries:
            for field in ("revisionId", "sourceObservationId",
                          "revisionBodySha256", "knownFromRaw",
                          "knownUntilRaw", "evidenceQuality", "authoritative",
                          "outcomePayloadSha256", "scoringVersion",
                          "scoringWeightsSha256", "labelValue", "leagueId",
                          "season"):
                self.assertIn(field, entry)
        cases = [
            _case("2026-10-15", "p1", "0022601001"),
            _case("2026-10-17", "p2", "0022601002"),
        ]
        manifest = mr.build_corrected_fit_manifest(
            fit_cutoff=self.cutoff, training_label_snapshot=self.snapshot,
            training_cases=cases, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True,
            label_source=self.store,
            validate_origin="2026-10-30T12:00:00+00:00",
            evaluated_outcome_ids=[])
        self.assertTrue(manifest["authoritative"])
        binding = manifest["trainingLabelBinding"]
        self.assertEqual(binding["contractVersion"],
                         mf.TRAINING_LABEL_SOURCE_CONTRACT_VERSION)
        self.assertTrue(binding["sourceBindingVerified"])
        self.assertEqual(binding["scoringVersion"],
                         model.scoring_version(mr.PRIMARY_WEIGHTS))
        self.assertEqual(sorted(binding["trainingOutcomeIds"]),
                         sorted(self.snapshot["outcomeIds"]))
        self.assertEqual(sorted(binding["trainingCaseIds"]),
                         sorted(case["caseId"] for case in cases))
        self.assertEqual(manifest["trainingLabelRevisionMembershipSha256"],
                         binding["revisionMembershipSha256"])
        self.assertIn("computedLabelValuesSha256", binding)
        verified = mr.validate_fit_manifest_label_binding(
            manifest, snapshot=self.snapshot, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS, training_cases=cases,
            source=self.store, require_authoritative=True)
        self.assertTrue(verified["valid"])

    def test_edited_outcome_rehashed_summary_and_source_mismatches_rejected(self):
        tampered = copy.deepcopy(self.snapshot)
        oid = tampered["outcomeIds"][0]
        tampered["outcomes"][oid]["boxScore"]["pts"] = 31
        fgm, fga, fg3m, fg3a, ftm, fta = _coherent_scoring_counts(31)
        tampered["outcomes"][oid]["boxScore"].update(
            fgm=fgm, fga=fga, fg3m=fg3m, fg3a=fg3a, ftm=ftm, fta=fta)
        # Recompute the package's own summary hash after the edit.
        tampered["snapshotSha256"] = mf.c25_snapshot_sha256(tampered)
        tampered["sourceBinding"]["fullSnapshotSha256"] = tampered["snapshotSha256"]
        tampered["sourceBinding"]["snapshotSha256"] = tampered["snapshotSha256"]
        validated = mf.validate_training_label_snapshot(
            tampered, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(validated["valid"])
        self.assertIn("training_label_outcome_payload_hash_mismatch",
                      validated["reasons"])
        self.assertIn("training_label_outcome_source_row_mismatch",
                      validated["reasons"])
        with self.assertRaises(ValueError):
            mr.build_corrected_fit_manifest(
                fit_cutoff=self.cutoff, training_label_snapshot=tampered,
                training_cases=[
                    _case("2026-10-15", "p1", "0022601001"),
                    _case("2026-10-17", "p2", "0022601002")],
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)
        # Missing source ID despite claimed authority.
        no_id = copy.deepcopy(self.snapshot)
        no_id["outcomes"][oid].pop("revisionId", None)
        no_id["outcomes"][oid].pop("sourceObservationId", None)
        self.assertFalse(mf.validate_training_label_snapshot(
            no_id, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS)["valid"])
        # Mismatched player/game/date identity.
        wrong_id = copy.deepcopy(self.snapshot)
        wrong_id["outcomes"][oid]["playerId"] = "other-player"
        wrong_id["outcomes"][oid]["outcomeId"] = mf.outcome_id(
            wrong_id["outcomes"][oid]["targetDate"],
            wrong_id["outcomes"][oid]["gameId"], "other-player")
        wrong = mf.validate_training_label_snapshot(
            wrong_id, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(wrong["valid"])
        # Mismatched body hash/source observation.
        bad_body = copy.deepcopy(self.snapshot)
        bad_body["sourceBinding"]["entries"][0]["revisionBodySha256"] = "0" * 64
        bad_body["sourceBinding"]["sourceManifestSha256"] = \
            mf.c25_source_manifest_digest(
                bad_body["sourceBinding"]["entries"])
        bad_body["snapshotSha256"] = mf.c25_snapshot_sha256(bad_body)
        self.assertFalse(mf.validate_training_label_snapshot(
            bad_body, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS)["valid"])
        # External retained source cross-check rejects forged row binding.
        forged = copy.deepcopy(self.snapshot)
        forged["sourceBinding"]["entries"][0]["rowBody"]["pts"] = 99
        forged["sourceBinding"]["entries"][0]["revisionBodySha256"] = \
            replay.canonical_sha256(forged["sourceBinding"]["entries"][0]["rowBody"])
        forged["sourceBinding"]["sourceManifestSha256"] = \
            mf.c25_source_manifest_digest(forged["sourceBinding"]["entries"])
        forged["snapshotSha256"] = mf.c25_snapshot_sha256(forged)
        forged_validation = mf.validate_training_label_snapshot(
            forged, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS, source=self.store)
        self.assertFalse(forged_validation["valid"])

    def test_cutoff_availability_date_only_future_and_same_cutoff(self):
        rows = [
            _outcome("early", "2026-10-15", game="0022601101", pts=11,
                     known_from="2026-10-16T12:00:00+00:00"),
            _outcome("same", "2026-10-16", game="0022601102", pts=12,
                     known_from="2026-10-28T12:00:00+00:00"),
            _outcome("prior", "2026-10-17", game="0022601103", pts=13,
                     known_from="2026-10-20T12:00:00+00:00",
                     known_until="2026-10-28T12:00:00+00:00", current=False),
            _outcome("future", "2026-10-18", game="0022601104", pts=14,
                     known_from="2026-10-29T12:00:00+00:00"),
            _outcome("date_only", "2026-10-19", game="0022601105", pts=15,
                     known_from="2026-10-20"),
            _outcome("blank", "2026-10-20", game="0022601106", pts=16,
                     known_from=None),
        ]
        store = _store(rows)
        snapshot = mf.build_training_label_snapshot(
            store=store, fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        ids = snapshot["outcomeIds"]
        self.assertIn(mf.outcome_id("2026-10-15", "0022601101", "early"), ids)
        self.assertIn(mf.outcome_id("2026-10-16", "0022601102", "same"), ids)
        self.assertNotIn(mf.outcome_id("2026-10-17", "0022601103", "prior"), ids)
        self.assertNotIn(mf.outcome_id("2026-10-18", "0022601104", "future"), ids)
        self.assertNotIn(mf.outcome_id("2026-10-19", "0022601105", "date_only"), ids)
        self.assertNotIn(mf.outcome_id("2026-10-20", "0022601106", "blank"), ids)
        diag_ids = snapshot["diagnosticCohort"]["outcomeIds"]
        self.assertIn(mf.outcome_id("2026-10-19", "0022601105", "date_only"), diag_ids)
        self.assertIn(mf.outcome_id("2026-10-20", "0022601106", "blank"), diag_ids)
        # A caller snapshot claiming authority for date-only/future rows fails.
        date_only_snapshot = mf.build_training_label_snapshot(
            store=_store([rows[4]]), fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            include_diagnostic_cohort=True,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(date_only_snapshot["authoritative"])
        claimed = copy.deepcopy(date_only_snapshot)
        claimed["authoritative"] = True
        claimed["diagnosticOnly"] = False
        claimed["snapshotSha256"] = mf.c25_snapshot_sha256(claimed)
        self.assertFalse(mf.validate_training_label_snapshot(
            claimed, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS)["valid"])

    def test_two_scoring_versions_and_duplicate_members_rejected(self):
        other = mf.build_training_label_snapshot(
            store=self.store, fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            scoring_weights=mr.ALTERNATE_WEIGHTS)
        self.assertNotEqual(other["scoringVersion"],
                            self.snapshot["scoringVersion"])
        alternate_validation = mf.validate_training_label_snapshot(
            self.snapshot, fit_cutoff=self.cutoff,
            scoring_weights=mr.ALTERNATE_WEIGHTS)
        self.assertFalse(alternate_validation["valid"])
        self.assertIn("training_label_scoring_version_mismatch",
                      alternate_validation["reasons"])
        with self.assertRaises(ValueError):
            mf.validate_training_label_snapshot(
                self.snapshot, fit_cutoff=self.cutoff,
                scoring_weights=mr.ALTERNATE_WEIGHTS,
                require_authoritative=True)
        manifest = mr.build_corrected_fit_manifest(
            fit_cutoff=self.cutoff,
            training_label_snapshot=self.snapshot,
            training_cases=[_case("2026-10-15", "p1", "0022601001"),
                            _case("2026-10-17", "p2", "0022601002")],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True, label_source=self.store)
        with self.assertRaises(ValueError):
            mr.validate_fit_manifest_label_binding(
                manifest, snapshot=self.snapshot, fit_cutoff=self.cutoff,
                scoring_weights=mr.ALTERNATE_WEIGHTS,
                require_authoritative=True)
        mixed = copy.deepcopy(self.snapshot)
        mixed["sourceBinding"]["entries"][0]["scoringVersion"] = \
            other["scoringVersion"]
        mixed["snapshotSha256"] = mf.c25_snapshot_sha256(mixed)
        validated = mf.validate_training_label_snapshot(
            mixed, fit_cutoff=self.cutoff)
        self.assertFalse(validated["valid"])
        self.assertIn("training_label_multiple_scoring_versions",
                      validated["reasons"])
        # Duplicate member IDs.
        dup = copy.deepcopy(self.snapshot)
        dup["outcomeIds"] = dup["outcomeIds"] + [dup["outcomeIds"][0]]
        dup["snapshotSha256"] = mf.c25_snapshot_sha256(dup)
        dup_validation = mf.validate_training_label_snapshot(
            dup, fit_cutoff=self.cutoff)
        self.assertFalse(dup_validation["valid"])
        self.assertIn("training_label_snapshot_duplicate_outcome_members",
                      dup_validation["reasons"])
        # Duplicate source binding outcome/revision entries.
        dup_entries = copy.deepcopy(self.snapshot)
        dup_entries["sourceBinding"]["entries"].append(
            copy.deepcopy(dup_entries["sourceBinding"]["entries"][0]))
        dup_entries["sourceBinding"]["sourceManifestSha256"] = \
            mf.c25_source_manifest_digest(dup_entries["sourceBinding"]["entries"])
        dup_entries["snapshotSha256"] = mf.c25_snapshot_sha256(dup_entries)
        dup_entries_validation = mf.validate_training_label_snapshot(
            dup_entries, fit_cutoff=self.cutoff)
        self.assertFalse(dup_entries_validation["valid"])
        self.assertIn("training_label_duplicate_revision_members",
                      dup_entries_validation["reasons"])

    def test_unverified_discipline_provisional_not_authoritative(self):
        rows = [
            _outcome("prov", "2026-10-15", game="0022601201", pts=18,
                     known_from="2026-10-16T12:00:00+00:00",
                     discipline_verified=False, tf=1, ff=1),
        ]
        store = _store(rows)
        snapshot = mf.build_training_label_snapshot(
            store=store, fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(snapshot["authoritative"])
        self.assertEqual(snapshot["outcomeIds"], [])
        prov_oid = mf.outcome_id("2026-10-15", "0022601201", "prov")
        self.assertIn(prov_oid,
                      snapshot["provisionalScoringCohort"]["outcomeIds"])
        self.assertGreaterEqual(
            snapshot["counts"]["provisionalUnverifiedDisciplineExcluded"], 1)
        # Zero discipline weights make the same fixture authoritative.
        zero_weights = {key: value for key, value in mr.PRIMARY_WEIGHTS.items()
                        if key not in ("tf", "ff")}
        zero = mf.build_training_label_snapshot(
            store=store, fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            scoring_weights=zero_weights)
        self.assertTrue(zero["authoritative"])
        self.assertIn(prov_oid, zero["outcomeIds"])
        # A caller snapshot edited to include the provisional row as
        # authoritative fails scoring-evidence validation.
        tampered = copy.deepcopy(zero)
        tampered["outcomes"][prov_oid]["disciplineVerified"] = False
        tampered["outcomes"][prov_oid]["tf"] = 1
        tampered["outcomes"][prov_oid]["ff"] = 1
        tampered["sourceBinding"]["entries"][0]["outcomePayloadSha256"] = \
            mf.c25_outcome_payload_sha256(tampered["outcomes"][prov_oid])
        tampered["snapshotSha256"] = mf.c25_snapshot_sha256(tampered)
        tampered_validation = mf.validate_training_label_snapshot(
            tampered, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(tampered_validation["valid"])
        self.assertTrue(any(
            reason in tampered_validation["reasons"]
            for reason in ("training_label_unverified_scoring_evidence",
                           "training_label_scoring_weights_mismatch",
                           "training_label_scoring_version_mismatch")))

    def test_fixture_source_snapshot_structural_validation_non_real(self):
        fixture_store = _store(self.rows, markers={"contractFixtureOnly": True})
        snapshot = mf.build_training_label_snapshot(
            store=fixture_store, fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(snapshot["authoritative"])
        self.assertTrue(snapshot["diagnosticOnly"])
        self.assertTrue(snapshot["sourceFixtureMarkers"])
        self.assertEqual(snapshot["sourceEvidenceKind"], "contract_fixture")
        self.assertEqual(len(snapshot["outcomeIds"]), 2)
        for oid in snapshot["outcomeIds"]:
            self.assertFalse(snapshot["outcomes"][oid]["authoritative"])
            self.assertTrue(snapshot["outcomes"][oid]["diagnosticOnly"])
        validation = mf.validate_training_label_snapshot(
            snapshot, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(validation["valid"])
        self.assertFalse(validation["authoritative"])
        self.assertTrue(validation["structuralValidationOnly"])
        self.assertFalse(validation["sourceBindingVerified"])
        # Relabeling fixture snapshot real is rejected.
        relabeled = copy.deepcopy(snapshot)
        relabeled["authoritative"] = True
        relabeled["diagnosticOnly"] = False
        relabeled["sourceEvidenceKind"] = "real"
        relabeled["sourceFixtureMarkers"] = []
        relabeled["sourceBinding"]["fixtureMarkers"] = []
        relabeled["sourceBinding"]["evidenceKind"] = "real"
        for entry in relabeled["sourceBinding"]["entries"]:
            entry["authoritative"] = True
            entry["diagnosticOnly"] = False
            entry["sourceKind"] = "verified_revision_store"
            entry["fixtureDiagnostic"] = False
            entry["sourceIssues"] = []
        for oid, outcome in relabeled["outcomes"].items():
            outcome["authoritative"] = True
            outcome["diagnosticOnly"] = False
            outcome["cohortTag"] = None
        relabeled["snapshotSha256"] = mf.c25_snapshot_sha256(relabeled)
        rejected = mf.validate_training_label_snapshot(
            relabeled, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(rejected["valid"])
        self.assertTrue(any(
            reason in rejected["reasons"]
            for reason in ("training_label_fixture_claims_authority",
                           "training_label_diagnostic_source_claims_authority")))
        with self.assertRaises(ValueError):
            mf.validate_training_label_snapshot(
                relabeled, fit_cutoff=self.cutoff,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)


class FitManifestAndConsumerHandoffTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            _outcome("p1", "2026-10-15", game="0022601001", pts=20,
                     known_from="2026-10-16T12:00:00+00:00"),
            _outcome("p2", "2026-10-17", game="0022601002", pts=14,
                     known_from="2026-10-18T12:00:00+00:00"),
        ]
        self.store = _store(self.rows)
        self.cutoff = "2026-10-28T12:00:00+00:00"
        self.snapshot = mf.build_training_label_snapshot(
            store=self.store, fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.cases = [
            _case("2026-10-15", "p1", "0022601001"),
            _case("2026-10-17", "p2", "0022601002"),
        ]

    def test_membership_stale_legacy_and_case_mismatch_refusals(self):
        unknown_case = copy.deepcopy(self.cases[0])
        unknown_case["caseId"] = "unknown-case"
        unknown_case["outcomeId"] = "2026-10-15|0022609999|p9"
        with self.assertRaises(ValueError):
            mr.build_corrected_fit_manifest(
                fit_cutoff=self.cutoff,
                training_label_snapshot=self.snapshot,
                training_cases=[unknown_case],
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True, label_source=self.store)
        wrong_identity = copy.deepcopy(self.cases[0])
        wrong_identity["playerId"] = "other"
        with self.assertRaises(ValueError):
            mr.build_corrected_fit_manifest(
                fit_cutoff=self.cutoff,
                training_label_snapshot=self.snapshot,
                training_cases=[wrong_identity, self.cases[1]],
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True, label_source=self.store)
        # Legacy/unversioned snapshot rejected with explicit reason.
        legacy = copy.deepcopy(self.snapshot)
        legacy.pop("sourceContractVersion", None)
        legacy.pop("sourceBinding", None)
        legacy["snapshotSha256"] = mr.canonical_sha256({
            "fitInformationCutoff": legacy["fitInformationCutoff"],
            "includedOutcomeIds": legacy["outcomeIds"],
        })
        with self.assertRaises(ValueError) as ctx:
            mr.build_corrected_fit_manifest(
                fit_cutoff=self.cutoff, training_label_snapshot=legacy,
                training_cases=self.cases,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)
        message = str(ctx.exception)
        self.assertTrue(
            "incompatible_training_label_source_contract" in message
            or "missing_training_label_source_binding" in message)
        # Legacy fit manifest without C25 binding rejected for real use.
        legacy_manifest = mr.build_corrected_fit_manifest(
            fit_cutoff=self.cutoff, training_label_snapshot=self.snapshot,
            training_cases=self.cases,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True, label_source=self.store)
        legacy_manifest.pop("trainingLabelBinding", None)
        legacy_manifest.pop("trainingLabelSourceContractVersion", None)
        with self.assertRaises(ValueError) as ctx:
            mr.validate_fit_manifest_label_binding(
                legacy_manifest, snapshot=self.snapshot,
                fit_cutoff=self.cutoff,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)
        self.assertIn("missing_fit_manifest_training_label_binding",
                      str(ctx.exception))

    def test_frozen_source_manifest_and_verifier_seam(self):
        manifest = mf.build_training_label_source_manifest(
            self.store, generated_at_utc="2026-12-24T00:00:00+00:00")
        validated = mf.validate_training_label_source_manifest(
            manifest, source=self.store)
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["authoritative"])
        snapshot = mf.build_training_label_snapshot(
            source=manifest, fit_cutoff=self.cutoff,
            date_range=("2025-10-21", "2026-10-28"),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            retained_source=self.store)
        self.assertTrue(snapshot["authoritative"])
        self.assertEqual(snapshot["sourceKind"], "frozen_label_source_manifest")
        self.assertTrue(mf.validate_training_label_snapshot(
            snapshot, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            source=self.store)["authoritative"])
        self.assertFalse(mf.validate_training_label_snapshot(
            snapshot, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            source=manifest)["authoritative"])
        # Tampered manifest row body rejected.
        tampered = copy.deepcopy(manifest)
        tampered["entries"][0]["rowBody"]["pts"] = 44
        tampered_validation = mf.validate_training_label_source_manifest(
            tampered, source=self.store)
        self.assertFalse(tampered_validation["valid"])
        self.assertTrue(any(
            reason in tampered_validation["reasons"]
            for reason in ("source_manifest_hash_mismatch",
                           "source_manifest_entry_invalid",
                           "source_manifest_conflicts_with_retained_source")))
        # Verifier seam can reject while never clearing fixture markers.
        fixture_snapshot = copy.deepcopy(snapshot)
        fixture_snapshot["sourceEvidenceKind"] = "contract_fixture"
        fixture_snapshot["sourceFixtureMarkers"] = ["fixtureOnly"]
        fixture_snapshot["sourceBinding"]["fixtureMarkers"] = ["fixtureOnly"]
        fixture_snapshot["authoritative"] = False
        fixture_snapshot["diagnosticOnly"] = True
        rejected = mf.validate_training_label_snapshot(
            fixture_snapshot, fit_cutoff=self.cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            verifier=lambda **kwargs: {"verified": True})
        self.assertFalse(rejected["authoritative"])
        self.assertFalse(rejected["sourceBindingVerified"])

    def test_split_manifest_and_features_authority_refuse_unbound_labels(self):
        # A retained DB/source with only blank current rows has no source-bound
        # training labels; strict split membership must stay empty/non-auth.
        rows = [
            _outcome("p1", "2026-10-15", game="0022601001", pts=20,
                     known_from=None),
        ]
        store = _store(rows)
        cases = [
            _case("2026-10-15", "p1", "0022601001"),
            _case("2026-10-29", "p1", "0022601001",
                  origin="2026-10-22T12:00:00+00:00",
                  outcome_id=mf.outcome_id(
                      "2026-10-29", "0022601001", "p1")),
        ]
        outcomes = {
            cases[0]["outcomeId"]: mf.build_outcome_record(
                rows[0], league=mf.DEFAULT_LEAGUE_ID, season="2026"),
            cases[1]["outcomeId"]: mf.build_outcome_record(
                {**rows[0], "date": "2026-10-29"}, league=mf.DEFAULT_LEAGUE_ID,
                season="2026"),
        }
        split = mr.build_corrected_split_manifest(
            cases, outcomes, store=store,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            folds=[{"fold": 1, "trainEnd": "2026-10-20",
                    "validationStart": "2026-10-29",
                    "validationEnd": "2026-11-05"}],
            splits={}, require_authoritative=True,
            include_membership_entries=True, include_outcome_ids=False,
            execution_timestamp="2026-12-24T00:00:00+00:00",
            generated_at_utc="2026-12-24T00:00:00Z",
            validate_each_case=False)
        fold = split["rollingFolds"][0]
        self.assertFalse(fold["fitManifest"]["authoritative"])
        self.assertEqual(fold["fitManifest"]["trainingOutcomeIds"], [])
        self.assertEqual(fold["eligibleCounts"]["caseCount"], 0)
        self.assertFalse(fold["fitManifest"]["trainingLabelValidation"][
            "authoritative"])
        with self.assertRaises(ValueError):
            mr.build_corrected_fit_manifest(
                fit_cutoff="2026-10-28T12:00:00+00:00",
                revision_store=store, outcomes=outcomes,
                training_cases=cases,
                require_authoritative=True,
                scoring_weights=mr.PRIMARY_WEIGHTS)

    def test_c09_final_completion_gate_when_retained_db_has_coverage(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "completion.sqlite3"
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE appearances (game TEXT NOT NULL, player TEXT NOT NULL, "
                "date TEXT NOT NULL, body BLOB NOT NULL, known_from TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE final_game_coverage (game TEXT, verified_final INTEGER, "
                "stale INTEGER, final_known_from TEXT, final_observed_at TEXT, "
                "final_source TEXT, final_revision TEXT, coverage_status TEXT)")
            row = _outcome("p1", "2026-10-15", game="0022601001", pts=20,
                           known_from="2026-10-16T12:00:00+00:00")
            body = {key: value for key, value in row.items()
                    if key not in ("known_from", "known_until", "current")}
            conn.execute(
                "INSERT INTO appearances VALUES (?,?,?,?,?)",
                ("0022601001", "p1", "2026-10-15",
                 replay.pack(body), row["known_from"]))
            conn.execute(
                "INSERT INTO final_game_coverage VALUES (?,?,?,?,?,?,?,?)",
                ("0022601001", 1, 0, "2026-10-29T12:00:00+00:00",
                 "2026-10-29T12:00:00+00:00", "official_final",
                 "final-rev-1", "verified"))
            conn.commit()
            conn.close()
            conn = sqlite3.connect(
                "file:" + str(db_path) + "?mode=ro", uri=True)
            try:
                store = mf.OutcomeRevisionStore(conn)
                snapshot = mf.build_training_label_snapshot(
                    store=store, fit_cutoff="2026-10-28T12:00:00+00:00",
                    date_range=("2025-10-21", "2026-10-28"),
                    scoring_weights=mr.PRIMARY_WEIGHTS)
            finally:
                conn.close()
            self.assertFalse(snapshot["authoritative"])
            self.assertEqual(snapshot["outcomeIds"], [])
            self.assertGreaterEqual(
                snapshot["counts"].get("completionBlockedExcluded", 0), 1)

    def test_direct_forest_counts_minutes_shooting_refuse_unbound_labels(self):
        oid, legacy_outcome = _stripped_legacy_outcome()
        # Direct snapshot fallback refuses authority.
        from . import ml_direct_oof as direct_oof
        block = {"blockId": "fold_1", "fitCutoff": self.cutoff}
        snapshot = direct_oof._snapshot_for_block(
            block, outcomes={oid: legacy_outcome}, revision_store=None,
            weights=mr.PRIMARY_WEIGHTS, require_authoritative=True)
        self.assertFalse(snapshot["authoritative"])
        self.assertEqual(snapshot["outcomeIds"], [])
        # Counts resolver yields zero authoritative rows.
        count_snapshot = mo.resolve_training_label_snapshot(
            {oid: legacy_outcome}, cutoff="2025-12-20",
            revision_store=None, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        self.assertFalse(count_snapshot["authoritative"])
        self.assertEqual(count_snapshot["outcomeIds"], [])
        rows, included_cases, _summary = mo._select_training_rows(
            [], {oid: legacy_outcome}, count_snapshot, cutoff="2025-12-20",
            feature_columns=mf.FEATURE_COLUMNS,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True, require_input_provenance=True)
        self.assertEqual(rows, [])
        self.assertEqual(included_cases, [])
        # Forest snapshot preparation with no store rejects unbound labels.
        from . import ml_forest_oof as forest_oof
        descriptor = {
            "blockId": "fold_1",
            "fitCutoff": self.cutoff,
            "manifestBlock": {
                "fitManifest": {"trainingOutcomeIds": [oid]},
                "training": {"outcomeIds": [oid]},
            },
        }
        snapshot = forest_oof._prepare_training_snapshot(
            descriptor, {oid: legacy_outcome}, revision_store=None,
            require_authoritative=True, scoring_weights=mr.PRIMARY_WEIGHTS)[0]
        self.assertFalse(snapshot["authoritative"])
        self.assertEqual(snapshot["outcomeIds"], [])
        # Minutes membership refuses authoritative unbound outcome fallback.
        minutes_fixture = min_oof.build_synthetic_minutes_corrected_fixture()
        descriptors = min_oof.resolve_artifact_blocks(
            minutes_fixture["manifest"], folds=[1])
        descriptor = descriptors[0]
        with self.assertRaises(min_oof.MinutesOOFError) as ctx:
            min_oof.extract_fold_training_membership(
                descriptor, cases=minutes_fixture["cases"],
                outcomes=minutes_fixture["outcomes"], revision_store=None,
                training_label_snapshot=None,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)
        self.assertTrue(
            "source_binding_required" in str(ctx.exception)
            or "non-authoritative" in str(ctx.exception)
            or "not authoritative" in str(ctx.exception))
        # Shooting real path refuses unbound labels (no synthetic diagnostic
        # compatibility flag active) and blocks the fold.
        from . import ml_shooting as shooting
        result = shooting.fit_shooting_folds(
            minutes_fixture, folds=[1], store=None,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True,
            evidence_kind="real", synthetic_only=False,
            not_real_evidence=False,
            attempt_hgb_params={"max_iter": 2, "max_leaf_nodes": 2,
                                "min_samples_leaf": 1,
                                "learning_rate": 0.1,
                                "l2_regularization": 0.0,
                                "early_stopping": False,
                                "random_state": 1},
            conversion_hgb_params={"max_iter": 2, "max_leaf_nodes": 2,
                                   "min_samples_leaf": 1,
                                   "learning_rate": 0.1,
                                   "l2_regularization": 0.0,
                                   "early_stopping": False,
                                   "random_state": 1},
            execution_timestamp="2026-12-22T00:00:00+00:00")
        self.assertEqual(result["fitFolds"], [])
        self.assertEqual(result["blockedFolds"], [1])
        self.assertIn("non_authoritative_training_labels",
                      result["blockerSummary"])


# Authoritative training source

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


# Fit cutoff protection

FIT_NOON = "2026-12-04T12:00:00+00:00"


def _tmpdir():
    return TemporaryDirectory()


def _save_revisions(db, game, player, revisions, *, day="2026-12-03"):
    for stamp, pts in revisions:
        _save_appearances(
            db, [app_row(pts, day=day, game=game, player=player)], stamp)
    db.commit()


def _store_artifact(db, artifact):
    db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
               (replay_origin.artifact_key(artifact), pack(artifact)))
    db.commit()


def _appearance_versions(db, game, player):
    return [row[0] for row in db.execute(
        """SELECT known_from FROM appearance_revisions
           WHERE game=? AND player=? ORDER BY known_from""",
        (game, player))]


class D29FitCutoffProtectionTest(unittest.TestCase):
    def test_exact_fit_cutoff_protects_consumed_revision_and_reclaims_history(self):
        with _tmpdir() as tmp:
            path = Path(tmp) / "d29-exact.db"
            db = connect(path)
            try:
                _save_revisions(db, "g1", "p1", (
                    ("2026-12-02T00:00:00+00:00", 10),
                    ("2026-12-04T09:00:00+00:00", 20),
                    ("2026-12-04T16:00:00+00:00", 30),
                ))
                _save_revisions(db, "g0", "p0", (
                    ("2026-11-01T00:00:00+00:00", 5),
                    ("2026-11-02T00:00:00+00:00", 6),
                    ("2026-11-03T00:00:00+00:00", 7),
                ), day="2026-11-01")
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0}, fit_cutoff=FIT_NOON,
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1", version="v1")
                _store_artifact(db, artifact)
                before = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1", FIT_NOON)
                self.assertEqual(before["status"], "available")
                self.assertEqual(before["knownFrom"],
                                 "2026-12-04T09:00:00+00:00")
                self.assertEqual(before["body"]["pts"], 20)
                before_digest = before["bodySha256"]
                pins = input_retention.collect_protection_pins(db)
                fit_pins = [pin for pin in pins["asOf"]
                            if pin["reason"] == "artifact_fit_cutoff"]
                self.assertEqual([pin["atText"] for pin in fit_pins],
                                 [FIT_NOON])
                self.assertFalse(fit_pins[0]["dateOnly"])
                self.assertEqual(pins["summary"]["reasons"].get(
                    "artifact_fit_cutoff"), 1)
                self.assertEqual(pins["summary"]["reasons"].get(
                    "artifact_available_at"), 1)
                self.assertGreaterEqual(pins["summary"]["reasons"].get(
                    "artifact_max_input_availability", 0), 1)
                limits = {item["code"]: item for item in pins["limits"]}
                self.assertIn("artifact_without_member_source_identity", limits)
                self.assertFalse(limits[
                    "artifact_without_member_source_identity"]["legacy"])
                before_bytes = path.read_bytes()
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    dry_run=True)
                self.assertEqual(path.read_bytes(), before_bytes)
                appearance = dry["kinds"]["appearance"]
                protected = {entry["entityKey"][0] + "/" +
                                 entry["entityKey"][1] + "@" +
                                 entry["versionKey"]: entry
                             for entry in appearance["protectedSample"]}
                self.assertIn(
                    "g1/p1@2026-12-04T09:00:00+00:00", protected)
                self.assertEqual(
                    protected["g1/p1@2026-12-04T09:00:00+00:00"]
                    ["protectedReason"], "artifact_fit_cutoff")
                eligible = {(entry["entityKey"][0], entry["versionKey"])
                            for entry in appearance["candidateSample"]}
                self.assertIn(("g1", "2026-12-02T00:00:00+00:00"), eligible)
                self.assertIn(("g0", "2026-11-01T00:00:00+00:00"), eligible)
                self.assertNotIn(
                    ("g1", "2026-12-04T09:00:00+00:00"), eligible)
                self.assertGreaterEqual(dry["protectionLimitCount"], 1)
                # Public CLI maintenance dry-run reaches the same protection.
                cli_main = importlib.import_module("fantasy_projections.__main__")
                with mock.patch.dict(os.environ, {}, clear=True):
                    with mock.patch.object(sys, "argv", [
                            "fantasy_projections", "--db", str(path),
                            "maintenance", "--league", "1",
                            "--input-retention-days", "1", "--dry-run"]):
                        buffer = io.StringIO()
                        with redirect_stdout(buffer):
                            cli_main.cli()
                        cli_out = json.loads(buffer.getvalue())
                cli_protected = {
                    entry["versionKey"]
                    for entry in cli_out["inputRetention"]["kinds"]
                    ["appearance"]["protectedSample"]
                    if entry["entityKey"] == ["g1", "p1"]}
                self.assertEqual(
                    cli_protected, {"2026-12-04T09:00:00+00:00"})
                self.assertEqual(path.read_bytes(), before_bytes)
                # Explicit opt-in remains required; omission never writes.
                with self.assertRaises(ValueError):
                    input_retention.expire_compact_inputs(
                        db, now="2026-12-25T00:00:00+00:00")
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 3)
                self.assertEqual(applied["sourceRevisionAuditRowsWritten"], 3)
                self.assertEqual(
                    _appearance_versions(db, "g1", "p1"),
                    ["2026-12-04T09:00:00+00:00"])
                self.assertEqual(_appearance_versions(db, "g0", "p0"), [])
                self.assertEqual(
                    db.execute(
                        """SELECT known_from FROM appearances
                           WHERE game='g0' AND player='p0'""").fetchone()[0],
                    "2026-11-03T00:00:00+00:00")
                audit = input_retention.expiry_audit_trail(db)
                self.assertEqual(
                    sorted((tuple(row["entityKey"]), row["versionKey"])
                           for row in audit
                           if row["entityKey"][0] in ("g1", "g0")),
                    [(("g0", "p0"), "2026-11-01T00:00:00+00:00"),
                     (("g0", "p0"), "2026-11-02T00:00:00+00:00"),
                     (("g1", "p1"), "2026-12-02T00:00:00+00:00")])
                self.assertTrue(input_retention.retention_runs(db))
                for cutoff in (FIT_NOON, "2026-12-04T07:00:00-05:00"):
                    resolved = revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1", cutoff)
                    self.assertEqual(resolved["status"], "available")
                    self.assertEqual(resolved["knownFrom"],
                                     "2026-12-04T09:00:00+00:00")
                    self.assertEqual(resolved["body"]["pts"], 20)
                    self.assertEqual(resolved["bodySha256"], before_digest)
                coverage = input_retention.compact_input_coverage(
                    db, as_of=FIT_NOON, kind="appearance")
                self.assertTrue(coverage["strictPointInTime"])
                self.assertFalse(coverage["kinds"]["appearance"]["expired"])
                lost = input_retention.expired_evidence_at(db, FIT_NOON)
                self.assertNotIn(
                    "APPEARANCE_HISTORICAL_REVISION_EXPIRED",
                    lost["approximations"])
            finally:
                db.close()

    def test_offset_fit_cutoff_and_date_only_subsecond_inclusive_policy(self):
        with _tmpdir() as tmp:
            offset_db = connect(Path(tmp) / "offset.db")
            try:
                _save_revisions(offset_db, "g1", "p1", (
                    ("2026-12-02T00:00:00+00:00", 10),
                    ("2026-12-04T04:00:00-05:00", 20),
                    ("2026-12-04T11:00:00-05:00", 30),
                ))
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0},
                    fit_cutoff="2026-12-04T07:00:00-05:00",
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1")
                _store_artifact(offset_db, artifact)
                pins = input_retention.collect_protection_pins(offset_db)
                fit_pin = next(pin for pin in pins["asOf"]
                               if pin["reason"] == "artifact_fit_cutoff")
                self.assertEqual(fit_pin["atText"], FIT_NOON)
                self.assertFalse(fit_pin["dateOnly"])
                before = revision_store.resolve_at(
                    offset_db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-04T07:00:00-05:00")
                self.assertEqual(before["body"]["pts"], 20)
                dry = input_retention.expire_compact_inputs(
                    offset_db, retention_days=1,
                    now="2026-12-25T00:00:00+00:00", dry_run=True)
                self.assertEqual(
                    [entry["versionKey"] for entry in
                     dry["kinds"]["appearance"]["protectedSample"]],
                    ["2026-12-04T09:00:00+00:00"])
                applied = input_retention.expire_compact_inputs(
                    offset_db, retention_days=1,
                    now="2026-12-25T00:00:00+00:00")
                offset_db.commit()
                self.assertEqual(
                    _appearance_versions(offset_db, "g1", "p1"),
                    ["2026-12-04T09:00:00+00:00"])
                after = revision_store.resolve_at(
                    offset_db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-04T07:00:00-05:00")
                self.assertEqual(after["status"], "available")
                self.assertEqual(after["body"]["pts"], 20)
                self.assertEqual(after["bodySha256"], before["bodySha256"])
            finally:
                offset_db.close()
        with _tmpdir() as tmp:
            date_db = connect(Path(tmp) / "date-only.db")
            try:
                _save_revisions(date_db, "g1", "p1", (
                    ("2026-12-04T16:00:00+00:00", 10),
                    ("2026-12-04T23:59:59.500000+00:00", 20),
                    ("2026-12-05T01:00:00+00:00", 30),
                ))
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0},
                    fit_cutoff="2026-12-04",
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1")
                _store_artifact(date_db, artifact)
                pins = input_retention.collect_protection_pins(date_db)
                fit_pin = next(pin for pin in pins["asOf"]
                               if pin["reason"] == "artifact_fit_cutoff")
                self.assertEqual(
                    fit_pin["atText"], "2026-12-04T23:59:59.999999+00:00")
                self.assertTrue(fit_pin["dateOnly"])
                dry = input_retention.expire_compact_inputs(
                    date_db, retention_days=1,
                    now="2026-12-25T00:00:00+00:00", dry_run=True)
                protected = {
                    entry["versionKey"]: entry["protectedReason"]
                    for entry in dry["kinds"]["appearance"]["protectedSample"]}
                self.assertEqual(
                    protected,
                    {"2026-12-04T23:59:59.500000+00:00":
                     "artifact_fit_cutoff"})
                applied = input_retention.expire_compact_inputs(
                    date_db, retention_days=1,
                    now="2026-12-25T00:00:00+00:00")
                date_db.commit()
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(
                    _appearance_versions(date_db, "g1", "p1"),
                    ["2026-12-04T23:59:59.500000+00:00"])
                resolved = revision_store.resolve_at(
                    date_db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-04T23:59:59.999999+00:00")
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["body"]["pts"], 20)
            finally:
                date_db.close()

    def test_later_calibration_and_component_cutoffs_stay_separate(self):
        with _tmpdir() as tmp:
            db = connect(Path(tmp) / "cutoffs.db")
            try:
                _save_revisions(db, "g1", "p1", (
                    ("2026-12-03T10:00:00+00:00", 10),
                    ("2026-12-04T09:00:00+00:00", 20),
                    ("2026-12-04T16:00:00+00:00", 30),
                    ("2026-12-04T20:00:00+00:00", 40),
                ), day="2026-12-03")
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0}, fit_cutoff=FIT_NOON,
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1",
                    calibration_information_cutoff=(
                        "2026-12-04T17:00:00+00:00"),
                    artifact_cutoffs={
                        "threshold_grid": "2026-12-03T12:00:00+00:00"})
                _store_artifact(db, artifact)
                pins = input_retention.collect_protection_pins(db)
                reasons = pins["summary"]["reasons"]
                for reason in ("artifact_fit_cutoff",
                               "artifact_calibration_cutoff",
                               "artifact_component_cutoff:threshold_grid",
                               "artifact_available_at"):
                    self.assertEqual(reasons.get(reason), 1, reason)
                by_reason = {pin["reason"]: pin for pin in pins["asOf"]}
                self.assertEqual(
                    by_reason["artifact_fit_cutoff"]["atText"], FIT_NOON)
                self.assertEqual(
                    by_reason["artifact_calibration_cutoff"]["atText"],
                    "2026-12-04T17:00:00+00:00")
                self.assertEqual(
                    by_reason["artifact_component_cutoff:threshold_grid"]
                    ["atText"], "2026-12-03T12:00:00+00:00")
                self.assertEqual(
                    by_reason["artifact_available_at"]["atText"],
                    "2026-12-06T00:00:00+00:00")
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    dry_run=True)
                protected = {
                    entry["versionKey"]: entry["protectedReason"]
                    for entry in dry["kinds"]["appearance"]["protectedSample"]}
                self.assertEqual(protected, {
                    "2026-12-03T10:00:00+00:00":
                        "artifact_component_cutoff:threshold_grid",
                    "2026-12-04T09:00:00+00:00":
                        "artifact_fit_cutoff",
                    "2026-12-04T16:00:00+00:00":
                        "artifact_calibration_cutoff",
                })
                self.assertEqual(
                    dry["kinds"]["appearance"]["candidateRows"], 0)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 0)
                self.assertEqual(len(_appearance_versions(db, "g1", "p1")), 3)
            finally:
                db.close()

    def test_precise_member_version_pins_protect_fitted_member(self):
        with _tmpdir() as tmp:
            db = connect(Path(tmp) / "member.db")
            try:
                _save_revisions(db, "g1", "p1", (
                    ("2026-12-02T00:00:00+00:00", 10),
                    ("2026-12-04T09:00:00+00:00", 20),
                    ("2026-12-04T16:00:00+00:00", 30),
                    ("2026-12-04T20:00:00+00:00", 40),
                ))
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0},
                    fit_cutoff="2026-12-04T18:00:00+00:00",
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1",
                    max_input_availability="2026-12-04T18:00:00+00:00",
                    inputs=[{
                        "source": "appearances",
                        "revisionId": "appearances:retained-member",
                        "availableAt": "2026-12-04T04:00:00-05:00",
                        "knownFrom": "2026-12-04T04:00:00-05:00",
                        "evidenceQuality": "recorded_observation",
                        "gameId": "g1", "playerId": "p1",
                        "role": "player_history",
                    }])
                _store_artifact(db, artifact)
                pins = input_retention.collect_protection_pins(db)
                member_pins = [
                    pin for pin in pins["exact"]
                    if pin["reason"] == "artifact_member_version_pin"]
                self.assertEqual(len(member_pins), 1)
                self.assertEqual(member_pins[0]["kind"], "appearance")
                self.assertEqual(member_pins[0]["entityKey"],
                                 ("g1", "p1"))
                self.assertEqual(member_pins[0]["versionKey"],
                                 "2026-12-04T09:00:00+00:00")
                self.assertEqual(pins["summary"]["memberVersionPins"], 1)
                self.assertEqual(pins["limits"], [])
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    dry_run=True)
                protected = {
                    entry["versionKey"]: entry["protectedReason"]
                    for entry in dry["kinds"]["appearance"]["protectedSample"]}
                self.assertEqual(protected, {
                    "2026-12-04T09:00:00+00:00":
                        "artifact_member_version_pin",
                    "2026-12-04T16:00:00+00:00":
                        "artifact_fit_cutoff",
                })
                self.assertEqual(
                    [entry["versionKey"] for entry in
                     dry["kinds"]["appearance"]["candidateSample"]],
                    ["2026-12-02T00:00:00+00:00"])
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(
                    _appearance_versions(db, "g1", "p1"),
                    ["2026-12-04T09:00:00+00:00",
                     "2026-12-04T16:00:00+00:00"])
                fitted = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-04T09:00:00+00:00")
                self.assertEqual(fitted["status"], "available")
                self.assertEqual(fitted["body"]["pts"], 20)
            finally:
                db.close()

    def test_old_artifacts_without_member_identity_report_limits(self):
        with _tmpdir() as tmp:
            db = connect(Path(tmp) / "old.db")
            try:
                _save_revisions(db, "g_legacy", "p_legacy", (
                    ("2026-12-03T00:00:00+00:00", 10),
                    ("2026-12-04T16:00:00+00:00", 20),
                    ("2026-12-05T00:00:00+00:00", 30),
                ), day="2026-12-04")
                _save_revisions(db, "g_exact", "p_exact", (
                    ("2026-12-02T00:00:00+00:00", 5),
                    ("2026-12-04T09:00:00+00:00", 15),
                    ("2026-12-04T16:00:00+00:00", 25),
                ))
                legacy = {
                    "modelVersion": "legacy-model", "through": "2026-12-04",
                    "scoreThresholds": [], "cdf": [], "trainCases": 1,
                }
                db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                           ("validation:s1:legacy-model", pack(legacy)))
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0}, fit_cutoff=FIT_NOON,
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1")
                _store_artifact(db, artifact)
                pins = input_retention.collect_protection_pins(db)
                limits = pins["limits"]
                self.assertEqual(
                    sorted(item["artifact"] for item in limits),
                    sorted([replay_origin.artifact_key(artifact),
                            "validation:s1:legacy-model"]))
                self.assertTrue(all(
                    item["code"] == "artifact_without_member_source_identity"
                    for item in limits))
                legacy_limit = next(item for item in limits
                                    if item["legacy"])
                self.assertEqual(legacy_limit["fitCutoff"], "2026-12-04")
                versioned_limit = next(item for item in limits
                                       if not item["legacy"])
                self.assertEqual(versioned_limit["fitCutoff"], FIT_NOON)
                self.assertEqual(
                    pins["summary"]["protectionLimits"], 2)
                self.assertTrue(any("protection limit" in warning
                                    for warning in pins["warnings"]))
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    dry_run=True)
                protected = {
                    (entry["entityKey"][0], entry["versionKey"]):
                        entry["protectedReason"]
                    for entry in dry["kinds"]["appearance"]["protectedSample"]}
                self.assertEqual(protected, {
                    ("g_legacy", "2026-12-03T00:00:00+00:00"):
                        "artifact_fit_cutoff",
                    ("g_legacy", "2026-12-04T16:00:00+00:00"):
                        "artifact_fit_cutoff",
                    ("g_exact", "2026-12-04T09:00:00+00:00"):
                        "artifact_fit_cutoff",
                })
                self.assertEqual(dry["protectionLimitCount"], 2)
                self.assertEqual(len(dry["protectionLimits"]), 2)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertEqual(_appearance_versions(
                    db, "g_legacy", "p_legacy"),
                    ["2026-12-03T00:00:00+00:00",
                     "2026-12-04T16:00:00+00:00"])
                self.assertEqual(_appearance_versions(
                    db, "g_exact", "p_exact"),
                    ["2026-12-04T09:00:00+00:00"])
            finally:
                db.close()

    def test_external_predeclaration_exact_dateonly_refs_and_limits(self):
        with _tmpdir() as tmp:
            db = connect(Path(tmp) / "manifest.db")
            manifest = Path(tmp) / "predeclaration.json"
            try:
                _save_revisions(db, "g_fit", "p_fit", (
                    ("2026-12-04T09:00:00+00:00", 10),
                    ("2026-12-04T16:00:00+00:00", 20),
                    ("2026-12-05T00:00:00+00:00", 30),
                ))
                _save_revisions(db, "g_ref", "p_ref", (
                    ("2026-12-02T00:00:00+00:00", 11),
                    ("2026-12-03T00:00:00+00:00", 12),
                    ("2026-12-04T00:00:00+00:00", 13),
                ))
                _save_revisions(db, "g_sub", "p_sub", (
                    ("2026-12-04T16:00:00+00:00", 21),
                    ("2026-12-04T23:59:59.500000+00:00", 22),
                    ("2026-12-05T02:00:00+00:00", 23),
                ))
                db.execute("""CREATE TABLE opportunity_feature_revisions (
                    game TEXT NOT NULL, team TEXT NOT NULL,
                    feature_version TEXT NOT NULL, date TEXT NOT NULL,
                    known_from TEXT NOT NULL, known_until TEXT,
                    body BLOB NOT NULL,
                    PRIMARY KEY(game,team,feature_version,known_from)
                  ) WITHOUT ROWID""")
                for stamp, until, usage in (
                        ("2026-12-04T16:00:00+00:00",
                         "2026-12-05T00:00:00+00:00", 0.2),
                        ("2026-12-05T00:00:00+00:00", None, 0.4)):
                    db.execute(
                        """INSERT INTO opportunity_feature_revisions
                           (game,team,feature_version,date,known_from,
                            known_until,body) VALUES (?,?,?,?,?,?,?)""",
                        ("g1", "DEN", "v1", "2026-12-04", stamp, until,
                         pack({"usage": usage})))
                db.commit()
                manifest.write_text(json.dumps({
                    "fitInformationCutoff": "2026-12-04T12:00:00Z",
                    "calibrationInformationCutoff": "2026-12-04",
                    "artifactCutoffs": {
                        "component": "2026-12-04T18:00:00Z"},
                    "retainedVersionReferences": [
                        {"kind": "appearance",
                         "entityKey": ["g_ref", "p_ref"],
                         "versionKey": "2026-12-02T00:00:00Z"},
                        {"kind": "opportunity_features",
                         "entityKey": ["g1", "DEN", "v1"],
                         "versionKey": "2026-12-04T16:00:00Z"},
                    ],
                }), encoding="utf-8")
                pins = input_retention.collect_protection_pins(
                    db, extra_manifests=[manifest])
                reasons = pins["summary"]["reasons"]
                self.assertEqual(reasons.get("manifest:fitInformationCutoff"), 1)
                self.assertEqual(
                    reasons.get("manifest:calibrationInformationCutoff"), 1)
                self.assertEqual(
                    reasons.get("manifest:artifactCutoffs:component"), 1)
                self.assertGreaterEqual(reasons.get("manifest:memberVersionPin"), 1)
                date_pin = next(
                    pin for pin in pins["asOf"]
                    if pin["reason"] == "manifest:calibrationInformationCutoff")
                self.assertEqual(
                    date_pin["atText"], "2026-12-04T23:59:59.999999+00:00")
                self.assertTrue(date_pin["dateOnly"])
                exact_pairs = {
                    (pin["kind"], tuple(pin["entityKey"]), pin["versionKey"])
                    for pin in pins["exact"]
                    if pin["reason"] == "manifest:memberVersionPin"}
                self.assertIn(
                    ("appearance", ("g_ref", "p_ref"),
                     "2026-12-02T00:00:00+00:00"), exact_pairs)
                self.assertIn(
                    ("opportunity_features", ("g1", "DEN", "v1"),
                     "2026-12-04T16:00:00+00:00"), exact_pairs)
                self.assertEqual(pins["limits"], [])
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest], dry_run=True)
                protected = {
                    (entry["kind"], entry["entityKey"][0],
                     entry["versionKey"]): entry["protectedReason"]
                    for kind in ("appearance", "opportunity_feature_revision")
                    for entry in dry["kinds"][kind]["protectedSample"]}
                self.assertEqual(protected.get(
                    ("appearance", "g_ref",
                     "2026-12-02T00:00:00+00:00")),
                    "manifest:memberVersionPin")
                self.assertEqual(protected.get(
                    ("appearance", "g_sub",
                     "2026-12-04T23:59:59.500000+00:00")),
                    "manifest:calibrationInformationCutoff")
                self.assertEqual(protected.get(
                    ("appearance", "g_fit",
                     "2026-12-04T09:00:00+00:00")),
                    "manifest:fitInformationCutoff")
                self.assertEqual(protected.get(
                    ("appearance", "g_fit",
                     "2026-12-04T16:00:00+00:00")),
                    "manifest:artifactCutoffs:component")
                self.assertEqual(protected.get(
                    ("appearance", "g_sub",
                     "2026-12-04T16:00:00+00:00")),
                    "manifest:artifactCutoffs:component")
                self.assertEqual(protected.get(
                    ("opportunity_feature_revision", "g1",
                     "2026-12-04T16:00:00+00:00")),
                    "manifest:memberVersionPin")
                eligible_appearance = {
                    (entry["entityKey"][0], entry["versionKey"])
                    for entry in dry["kinds"]["appearance"]["candidateSample"]}
                self.assertEqual(
                    eligible_appearance,
                    {("g_ref", "2026-12-03T00:00:00+00:00")})
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest])
                db.commit()
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(
                    _appearance_versions(db, "g_ref", "p_ref"),
                    ["2026-12-02T00:00:00+00:00"])
                self.assertEqual(
                    _appearance_versions(db, "g_fit", "p_fit"),
                    ["2026-12-04T09:00:00+00:00",
                     "2026-12-04T16:00:00+00:00"])
                self.assertEqual(
                    _appearance_versions(db, "g_sub", "p_sub"),
                    ["2026-12-04T16:00:00+00:00",
                     "2026-12-04T23:59:59.500000+00:00"])
                # A predeclaration without retained member references reports
                # the protection limit explicitly.
                old_manifest = Path(tmp) / "old-manifest.json"
                old_manifest.write_text(json.dumps({
                    "fitCutoff": "2026-12-04"}), encoding="utf-8")
                old_pins = input_retention.collect_protection_pins(
                    db, extra_manifests=[old_manifest])
                limit = next(
                    item for item in old_pins["limits"]
                    if item["code"] ==
                    "manifest_without_member_version_references")
                self.assertEqual(limit["manifestCutoffPins"], 1)
                self.assertIn("old-manifest.json", limit["manifest"])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
