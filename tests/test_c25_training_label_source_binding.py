"""C25 regression tests: authoritative training-label source binding.

All fixtures are synthetic contract data.  They verify engineering source
binding/refusal behavior only and never claim real player/game evidence,
real OOF validation, release authority or model activation.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from . import ml_counts_oof as mo
from . import ml_features as mf
from . import ml_minutes_oof as min_oof
from . import ml_replay as mr
from . import model
from . import replay_origin as replay
from .test_ml_corrected_dataset import (
    _coherent_scoring_counts, make_case, played_row)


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


if __name__ == "__main__":
    unittest.main()
