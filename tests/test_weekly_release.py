"""Regression tests for weekly release."""
from __future__ import annotations

from datetime import date
from datetime import timedelta
from pathlib import Path
from unittest import mock
import contextlib
import copy
import hashlib
import json
import shutil
import tempfile
import unittest

import numpy as np

from . import lock_in
from . import ml_candidate_identity as mci
from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_ensemble_evidence as mee
from . import ml_evidence_kind as mek
from . import ml_features as mf
from . import ml_replay as mr
from . import service
from . import test_c04_weekly_gate_binding as c04
from . import weekly_gate as wg
from .service import connect
from .service import pack
from .test_c04_weekly_gate_binding import make_fixture


# Weekly release verdicts

# Same realized best 25 / threshold 20 / baseline probability 0.625 as the
# audit fixture; candidate probability is 0.25 so the frozen checks fail with
# Brier deterioration 0.421875 and calibration deterioration 0.375.
FAILED_GAMES = (
    {"gameId": "g1", "tipoff": "2026-12-12T23:00:00+00:00",
     "date": "2026-12-12", "week": 8,
     "baselineDraws": [10, 20, 20, 30],
     "candidateDraws": [30, 10, 10, 10],
     "pts": 25, "known": "2026-12-13T06:00:00+00:00"},
    {"gameId": "g2", "tipoff": "2026-12-13T23:00:00+00:00",
     "date": "2026-12-13", "week": 8,
     "baselineDraws": [20, 40], "candidateDraws": [10, 10],
     "pts": 10, "known": "2026-12-14T06:00:00+00:00"},
)

CLEAN_DISPOSITION = {
    "evidenceKind": "real", "syntheticOnly": False,
    "notRealEvidence": False, "fixtureOnly": False,
    "contractFixtureOnly": False, "diagnosticOnly": False,
    "structuralValidationOnly": False, "authoritativeEligible": True,
    "realEvidenceBound": True, "sourceIdentityVerified": True,
    "markerNames": [], "markers": [], "blockerCodes": [],
}


def _weekly_identity(*, candidate_version="v1", fit_identity_sha256="2" * 64):
    """Canonical candidate identity matching the C04 weekly fixture labels."""
    return mci.build_candidate_identity(
        candidate_id="cand-c04",
        candidate_version=candidate_version,
        ensemble_kind="score_only",
        ensemble_version=me.ENSEMBLE_VERSION,
        pipeline_version=a10b.A10B_PIPELINE_VERSION,
        league_id="1",
        baseline_component_id="w",
        component_ids=["w"],
        component_manifests=[{
            "componentId": "w", "componentVersion": "v-dir-1",
            "componentRole": "direct", "outputKinds": ["score"],
            "trainingCutoff": "2026-12-01T00:00:00+00:00",
            "fitManifestHashes": ["d" * 64], "sourceVersions": {},
        }],
        weights={"w": 1.0},
        calibration_configuration={
            "calibrationMode":
                "predeclared_fixed_thresholds_identity_distribution",
            "calibrationMetadataVersion": me.CALIBRATION_METADATA_VERSION,
            "thresholds": {
                "byBlock": {"development": [10.0, 20.0, 30.0]}},
            "thresholdProvenanceByBlock": {
                "development": {"source": "predeclared_configuration"}},
        },
        scoring_version="s1",
        scoring_weights={"pts": 1.0},
        fit_information_cutoff="2026-12-01T00:00:00+00:00",
        path_model_version=mci.DEFAULT_WEEKLY_PATH_MODEL_VERSION,
        fit_identity_sha256=fit_identity_sha256,
        fit_ledger_sha256="5" * 64,
    )


def _source_verifier(binding, context=None):
    return {"verified": True, "sourceId": "d04b-metadata-source-1"}


def _bind_manifest_identity(manifest, identity):
    """Attach a canonical identity to a C04 fixture manifest and export."""
    digest = identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
    fields = {
        "candidateId": identity["candidateId"],
        "candidateVersion": identity["candidateVersion"],
        "artifactSha256": identity["artifactSha256"],
        "fitInformationCutoff": identity["fitInformationCutoff"],
        "scoringVersion": identity["scoringVersion"],
        "scoringWeights": dict(identity["scoringWeights"]),
        "pathModelVersion": identity["pathModelVersion"],
    }
    candidate = manifest["candidate"]
    candidate.update(copy.deepcopy(fields))
    candidate["candidateIdentity"] = copy.deepcopy(identity)
    candidate["candidateIdentitySha256"] = digest
    export = candidate["forecastExport"]
    export.update(copy.deepcopy(fields))
    export["candidateIdentity"] = copy.deepcopy(identity)
    export["candidateIdentitySha256"] = digest
    for row in export["rows"]:
        row.update(copy.deepcopy(fields))
        row["candidateIdentity"] = copy.deepcopy(identity)
        row["candidateIdentitySha256"] = digest
    candidate["forecastExportSha256"] = wg.sha256_canonical(export)
    return manifest


def _promote_real_resolution(synthetic):
    """Mark a synthetic C04 resolution as real at the resolver seam."""
    real = copy.deepcopy(synthetic)
    events = list(real.get("canonicalEvents") or [])
    all_resolved = bool(
        events
        and not real.get("rejected")
        and not real.get("deduplicated")
        and len(events) == int(
            real.get("eventsProvided", len(events)) or 0))
    real.update({
        "evidenceKind": "real",
        "resolutionEvidenceKind": "real",
        "diagnosticOnly": False,
        "authoritativeEligible": all_resolved,
        "realEvidenceBound": all_resolved,
        "validationMode": "production",
    })
    for event in real["canonicalEvents"]:
        event["verificationStatus"] = "independently_verified"
    return real


def _make_real_fixture(tmp, *, games=None, players=("p1",),
                       manifest_overrides=None, fixture_markers=True,
                       evidence_kind="synthetic_fixture",
                       clean_disposition=False, candidate_identity=None):
    fixture = make_fixture(
        tmp, games=games, players=players,
        evidence_kind=evidence_kind,
        manifest_overrides=manifest_overrides,
        fixture_markers=fixture_markers)
    if candidate_identity is not None:
        _bind_manifest_identity(fixture["manifest"], candidate_identity)
    synthetic = wg.resolve_reference_manifest(
        fixture["manifest"], evidence_kind="synthetic_fixture",
        base_dir=tmp)
    real = _promote_real_resolution(synthetic)
    if clean_disposition:
        real["evidenceDisposition"] = copy.deepcopy(CLEAN_DISPOSITION)
        real["evidenceDispositionFull"] = copy.deepcopy(CLEAN_DISPOSITION)
    return fixture, real


@contextlib.contextmanager
def _resolver(real_resolution, *, side_effect=None):
    if side_effect is None:
        def side_effect(*args, **kwargs):
            return copy.deepcopy(real_resolution)
    with mock.patch.object(
            wg, "resolve_reference_manifest", side_effect=side_effect):
        yield


def _evaluate(with_resolver, fixture, *, manifest=None, evidence_kind="real"):
    return wg.evaluate_reference_manifest(
        manifest if manifest is not None else fixture["manifest"],
        evidence_kind=evidence_kind, base_dir=fixture["tmp"])


def _record_hashes(resolution):
    records = []
    for event in resolution["canonicalEvents"]:
        binding = event["canonicalBinding"]
        records.append({
            "decisionId": event["decisionId"],
            "canonicalBindingSha256": wg.sha256_canonical({
                "decisionId": event["decisionId"],
                "evidenceRevisionId": binding["evidenceRevisionId"],
                "evidenceRowSha256": binding["evidenceRowSha256"],
                "baselineSnapshotSha256":
                    binding["baselineForecast"]["snapshotSha256"],
                "candidateArtifactSha256":
                    binding["candidateForecast"]["artifactSha256"],
                "candidateDrawsSha256":
                    binding["candidateForecast"]["drawsSha256"],
                "gradePayloadSha256":
                    binding["grade"]["payloadSha256"],
            }),
            "savedProbability": float(
                binding["candidateForecast"]["probability"]),
            "baselineSavedProbability": float(
                binding["baselineForecast"]["probability"]),
            "actualWeeklyBest": float(
                binding["grade"]["realizedBestFpts"]),
            "beaten": (1.0 if float(
                binding["grade"]["realizedBestFpts"]) > float(
                    event["scoreToBeat"]) else 0.0),
        })
    return records


def _rehash_summary(summary, resolution):
    """Recompute the two binding hashes from the summary's own fields."""
    evaluation_sha = wg.sha256_canonical({
        "metrics": summary["metrics"],
        "checks": summary["checks"],
        "canonicalEventSetSha256":
            summary["binding"]["canonicalEventSetSha256"],
        "records": _record_hashes(resolution),
        "evaluationVersion": wg.WEEKLY_EVALUATION_VERSION,
        "gatePolicyVersion": me.GATE_POLICY_VERSION,
        "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
    })
    binding = copy.deepcopy(summary["binding"])
    binding["metricsSha256"] = evaluation_sha
    binding["summaryPayloadSha256"] = wg.sha256_canonical({
        "status": summary["status"],
        "passed": bool(summary["passed"]),
        "partial": summary["partial"],
        "metrics": summary["metrics"],
        "checks": summary["checks"],
        "canonicalEventSetSha256":
            binding["canonicalEventSetSha256"],
        "evaluationVersion": wg.WEEKLY_EVALUATION_VERSION,
    })
    summary["binding"] = binding
    summary["canonicalSummaryBinding"] = copy.deepcopy(binding)
    return summary


def _forge_checks_and_hashes(failed, resolution, *, declare_pass=True):
    forged = copy.deepcopy(failed)
    for check in forged["checks"].values():
        check["pass"] = True
        check["maxDeterioration"] = 100.0
    if declare_pass:
        forged["status"] = "evaluated_passed"
        forged["passed"] = True
        forged["gatePass"] = True
        forged["fullEvidencePass"] = True
        forged["verifiedProspectiveEvidence"] = True
        forged["partial"] = False
        forged["partialGateStatus"] = {
            **forged["partialGateStatus"],
            "status": "evaluated_passed",
            "partial": False,
            "partialChecksPass": True,
            "fullRequiredEvidencePass": True,
        }
    return _rehash_summary(forged, resolution)


class D04bWeeklyReleaseVerdictTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_failed_gate_mutations_cannot_grant_full_pass(self):
        fixture, real = _make_real_fixture(
            self.tmp, games=FAILED_GAMES)
        with _resolver(real):
            failed = _evaluate(True, fixture)
            self.assertEqual(failed["status"], "evaluated_failed")
            self.assertIs(failed["passed"], False)
            self.assertIs(failed["fullEvidencePass"], False)
            self.assertIs(failed["verifiedProspectiveEvidence"], False)
            self.assertIs(failed["partial"], False)
            self.assertIs(failed["realEvidenceBound"], True)
            self.assertAlmostEqual(
                failed["checks"]["savedWeeklyLockInBrierDeterioration"]
                ["observedDeterioration"], 0.421875)
            self.assertAlmostEqual(
                failed["checks"][
                    "savedWeeklyLockInMeanCalibrationErrorDeterioration"]
                ["observedDeterioration"], 0.375)
            self.assertFalse(failed["checks"][
                "savedWeeklyLockInBrierDeterioration"]["pass"])
            self.assertFalse(failed["checks"][
                "savedWeeklyLockInMeanCalibrationErrorDeterioration"]["pass"])
            # A coherent failed summary stays readable as failed.
            validation = wg.validate_weekly_gate_summary(failed)
            self.assertTrue(validation["valid"])
            self.assertFalse(validation["realFullPass"])
            self.assertEqual(validation["verdict"], "failed")
            self.assertEqual(validation["status"], "evaluated_failed")
            self.assertFalse(validation["pendingCoverage"])
            metadata_validation = me._validate_weekly_metadata_payload(
                {"weeklyLockIn": failed, "evidenceKind": "real"},
                evidence_kind="real")
            self.assertFalse(
                metadata_validation[0]["realFullPass"])
            # A valid failed summary cannot authorize metadata activation.
            with self.assertRaises(ValueError):
                me._validate_weekly_metadata_payload(
                    {"weeklyLockIn": failed, "evidenceKind": "real",
                     "activationAllowed": True},
                    evidence_kind="real")
            # Attempt 1: mutate only the three verdict flags.
            forged_flags = copy.deepcopy(failed)
            forged_flags.update({
                "passed": True, "fullEvidencePass": True,
                "verifiedProspectiveEvidence": True,
            })
            with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                wg.validate_weekly_gate_summary(forged_flags)
            self.assertEqual(
                ctx.exception.code,
                "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")
            self.assertEqual(
                ctx.exception.details.get("classification"),
                "forged_claim")
            with self.assertRaises(wg.WeeklyGateResolutionError):
                me._validate_weekly_metadata_payload(
                    {"weeklyLockIn": forged_flags, "evidenceKind": "real"},
                    evidence_kind="real")
            # Attempt 2: mutate checks and recompute metric/summary hashes.
            forged_checks = _forge_checks_and_hashes(
                failed, real, declare_pass=True)
            with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                wg.validate_weekly_gate_summary(forged_checks)
            self.assertEqual(
                ctx.exception.code,
                "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")
            self.assertIn(
                ctx.exception.details.get("classification"),
                ("forged_claim", "invalid_binding"))
            # A checks-only change with honest verdict flags is still invalid.
            forged_checks_only = _forge_checks_and_hashes(
                failed, real, declare_pass=False)
            with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                wg.validate_weekly_gate_summary(forged_checks_only)
            self.assertEqual(
                ctx.exception.details.get("classification"),
                "invalid_binding")
            # The forged flags/checks are also rejected at the activation gate.
            package = mee.build_synthetic_evidence_package(
                ensemble_kind="score_only")
            validated = mee.validate_ensemble_package(package)
            cases = validated["cohort"]["cases"]
            dev = [c for c in cases if c["split"] == "development"]
            conf = [c for c in cases if c["split"] == "confirmation"]
            hold = [c for c in cases if c["split"] == "untouched_holdout"]
            component_ids = validated["componentIds"]
            baseline = validated["baselineComponentId"]
            weights = {
                cid: (1.0 if cid == "task2_direct_score" else 0.0)
                for cid in component_ids}
            weights.setdefault(baseline, 0.0)
            diagnostics = {"minima": {
                "development": (1, 1), "confirmation": (1, 1),
                "untouchedHoldout": (1, 1)}}
            with self.assertRaises(wg.WeeklyGateResolutionError):
                a10b.evaluate_candidate_a10b(
                    dev, conf, weights, component_ids=component_ids,
                    baseline_component_id=baseline,
                    evidence_kind="synthetic_fixture",
                    untouched_holdout_cases=hold,
                    diagnostic_options=diagnostics,
                    weekly_lock_in_result=forged_flags)
            # The unmodified failed summary is readable but never passes.
            failed_activation = a10b.evaluate_candidate_a10b(
                dev, conf, weights, component_ids=component_ids,
                baseline_component_id=baseline,
                evidence_kind="synthetic_fixture",
                untouched_holdout_cases=hold,
                diagnostic_options=diagnostics,
                weekly_lock_in_result=failed)
            self.assertFalse(
                failed_activation["savedWeeklyLockInGatePass"])
            self.assertFalse(
                failed_activation["weeklyGateSummaryValidation"]
                ["realFullPass"])
            self.assertEqual(
                failed_activation["weeklyGateSummaryValidation"]["verdict"],
                "failed")
            self.assertFalse(failed_activation["activationAllowed"])
        # Remove additive D04b producer fields to emulate an older valid
        # failed summary produced from the same canonical binding.
        legacy_failed = copy.deepcopy(failed)
        for key in ("partialReasons", "verdict", "deduplicatedEvents"):
            legacy_failed.pop(key, None)
        with _resolver(real):
            legacy_validation = wg.validate_weekly_gate_summary(
                legacy_failed)
        self.assertTrue(legacy_validation["valid"])
        self.assertFalse(legacy_validation["realFullPass"])
        self.assertEqual(legacy_validation["verdict"], "failed")

    def test_coherent_passing_fixture_through_metadata_and_activation(self):
        identity = _weekly_identity()
        fixture, real = _make_real_fixture(
            self.tmp, fixture_markers=False, evidence_kind="real",
            clean_disposition=True, candidate_identity=identity)
        with _resolver(real):
            passing = _evaluate(True, fixture)
            self.assertEqual(passing["status"], "evaluated_passed")
            self.assertIs(passing["passed"], True)
            self.assertIs(passing["fullEvidencePass"], True)
            self.assertIs(passing["verifiedProspectiveEvidence"], True)
            self.assertIs(passing["partial"], False)
            self.assertIs(passing["realEvidenceBound"], True)
            self.assertIs(passing["authoritativeEligible"], True)
            # Exact zero metrics survive the canonical derivation/round-trip.
            self.assertEqual(passing["metrics"]["meanBrier"], 0.0)
            self.assertEqual(passing["metrics"]["meanCalibrationError"], 0.0)
            self.assertEqual(passing["metrics"]["observedStrictBeatRate"], 1.0)
            validation = wg.validate_weekly_gate_summary(passing)
            self.assertTrue(validation["valid"])
            self.assertTrue(validation["realFullPass"])
            self.assertEqual(validation["verdict"], "passed")
            self.assertEqual(validation["status"], "evaluated_passed")
            self.assertFalse(validation["pendingCoverage"])
            self.assertEqual(validation["eventCount"], 1)
            self.assertEqual(validation["verifiedProspectiveEvents"], 1)
            self.assertEqual(
                validation["metricsSha256"],
                passing["binding"]["metricsSha256"])
            self.assertEqual(
                validation["summaryPayloadSha256"],
                passing["binding"]["summaryPayloadSha256"])
            # Metadata consumer validation and save/load round-trip.
            metadata_validation = me._validate_weekly_metadata_payload(
                {"weeklyLockIn": passing, "evidenceKind": "real",
                 "activationAllowed": True},
                evidence_kind="real")
            self.assertTrue(metadata_validation[0]["valid"])
            self.assertTrue(metadata_validation[0]["realFullPass"])
            payload = {
                "weights": {
                    "weights": {"w": 1.0},
                    "fitIdentity": {
                        "fitIdentitySha256":
                            identity["fitIdentitySha256"],
                        "fitLedgerSha256": identity["fitLedgerSha256"],
                    },
                },
                "weeklyLockIn": passing,
                "ensembleVersion": identity["ensembleVersion"],
                "pipelineVersion": identity["pipelineVersion"],
                "ensembleKind": identity["ensembleKind"],
                "baselineComponentId": identity["baselineComponentId"],
                "leagueId": identity["leagueId"],
                "validation": {
                    "ensembleKind": identity["ensembleKind"],
                    "leagueId": identity["leagueId"],
                    "baselineComponentId": identity[
                        "baselineComponentId"],
                },
                "componentManifests": copy.deepcopy(
                    identity["componentManifests"]),
                "calibration": {
                    "calibrationMode": identity[
                        "calibrationConfiguration"]["calibrationMode"],
                    "calibrationMetadataVersion": identity[
                        "calibrationConfiguration"][
                        "calibrationMetadataVersion"],
                    "thresholdsByBlock": copy.deepcopy(
                        identity["calibrationConfiguration"][
                            "thresholdsByBlock"]),
                    "thresholdProvenanceByBlock": copy.deepcopy(
                        identity["calibrationConfiguration"][
                            "thresholdProvenanceByBlock"]),
                },
                "evidenceDisposition": copy.deepcopy(CLEAN_DISPOSITION),
                "activationAllowed": False,
                "activationStatus": "experimental_not_activated",
            }
            common = {
                "scoring_version": "s1",
                "scoring_weights": {"pts": 1.0},
                "component_ids": ["w"],
                "training_cutoff": identity["fitInformationCutoff"],
                "evidence_kind": "real",
                "created_utc": "2026-12-20T00:00:00Z",
                "source_verifier": _source_verifier,
            }
            other = _weekly_identity(candidate_version="v2")
            # Missing expected identity cannot authorize a claimed full pass.
            with self.assertRaisesRegex(
                    ValueError, "weekly_candidate_identity_mismatch"):
                me.save_ensemble_metadata(
                    self.tmp / "missing-meta", copy.deepcopy(payload),
                    expected_candidate_identity=None, **common)
            # A deliberately different expected candidate is rejected too.
            with self.assertRaisesRegex(
                    ValueError, "weekly_candidate_identity_mismatch"):
                me.save_ensemble_metadata(
                    self.tmp / "mismatched-meta", copy.deepcopy(payload),
                    expected_candidate_identity=other, **common)
            saved = me.save_ensemble_metadata(
                self.tmp / "passing-meta", copy.deepcopy(payload),
                expected_candidate_identity=identity, **common)
            self.assertIn("payload.json", saved["files"])
            saved_payload = json.loads(
                (self.tmp / "passing-meta" / "payload.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(
                saved_payload["candidateIdentity"][
                    mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
            loaded = me.load_ensemble_metadata(
                self.tmp / "passing-meta",
                source_verifier=_source_verifier,
                expected_candidate_identity=identity)
            self.assertEqual(
                loaded["payload"]["weeklyLockIn"]["verdict"], "passed")
            with self.assertRaisesRegex(
                    ValueError, "disagrees with expected candidate identity"):
                me.load_ensemble_metadata(
                    self.tmp / "passing-meta",
                    source_verifier=_source_verifier,
                    expected_candidate_identity=other)
            # Activation consumer accepts the coherent weekly clause while
            # non-real candidate evidence still keeps activation false.
            package = mee.build_synthetic_evidence_package(
                ensemble_kind="score_only")
            validated = mee.validate_ensemble_package(package)
            cases = validated["cohort"]["cases"]
            dev = [c for c in cases if c["split"] == "development"]
            conf = [c for c in cases if c["split"] == "confirmation"]
            hold = [c for c in cases if c["split"] == "untouched_holdout"]
            component_ids = validated["componentIds"]
            baseline = validated["baselineComponentId"]
            weights = {
                cid: (1.0 if cid == "task2_direct_score" else 0.0)
                for cid in component_ids}
            weights.setdefault(baseline, 0.0)
            diagnostics = {"minima": {
                "development": (1, 1), "confirmation": (1, 1),
                "untouchedHoldout": (1, 1)}}
            activation = a10b.evaluate_candidate_a10b(
                dev, conf, weights, component_ids=component_ids,
                baseline_component_id=baseline,
                evidence_kind="synthetic_fixture",
                untouched_holdout_cases=hold,
                diagnostic_options=diagnostics,
                weekly_lock_in_result=passing,
                expected_candidate_identity=identity)
            self.assertTrue(
                activation["weeklyGateSummaryValidation"]["realFullPass"])
            self.assertTrue(activation["savedWeeklyLockInGatePass"])
            self.assertTrue(activation["weeklyCandidateIdentityMatched"])
            self.assertEqual(
                activation["weeklyCandidateIdentityStatus"], "matched")
            self.assertTrue(
                activation["weeklyCandidateIdentityEligibleForRelease"])
            self.assertFalse(activation["activationAllowed"])
            self.assertEqual(
                activation["activationStatus"],
                "experimental_blocked_non_real_evidence")
            # Deterministic derivation across repeated evaluation.
            again = _evaluate(True, fixture)
            self.assertEqual(
                again["binding"]["metricsSha256"],
                passing["binding"]["metricsSha256"])
            self.assertEqual(
                again["binding"]["summaryPayloadSha256"],
                passing["binding"]["summaryPayloadSha256"])

    def test_partial_duplicate_missing_unresolved_evidence(self):
        # Partial: one unresolved event alongside a usable event.
        partial_tmp = self.tmp / "partial"
        fixture, real = _make_real_fixture(
            partial_tmp, players=("p1", "p2"))
        fixture["manifest"]["events"].append({
            "referenceId": "ref-missing", "decisionId": "missing-decision",
            "evidenceRevision": 1})
        synthetic = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=partial_tmp)
        real = _promote_real_resolution(synthetic)
        with _resolver(real):
            partial = _evaluate(True, fixture)
            self.assertEqual(
                partial["status"],
                "partial_insufficient_or_unverified_events")
            self.assertIs(partial["partial"], True)
            self.assertIs(partial["passed"], False)
            self.assertIs(partial["fullEvidencePass"], False)
            self.assertIs(partial["realEvidenceBound"], False)
            self.assertIn("rejected_events_present",
                          partial["partialReasons"])
            validation = wg.validate_weekly_gate_summary(partial)
            self.assertTrue(validation["valid"])
            self.assertFalse(validation["realFullPass"])
            self.assertTrue(validation["pendingCoverage"])
            self.assertEqual(validation["verdict"], "pending")
            self.assertIn("rejected_events_present",
                          validation["pendingReasons"])
            self.assertEqual(validation["rejectedEvents"], 1)
            self.assertFalse(me._validate_weekly_metadata_payload(
                {"weeklyLockIn": partial, "evidenceKind": "real"},
                evidence_kind="real")[0]["realFullPass"])
            forged = copy.deepcopy(partial)
            forged.update({
                "passed": True, "fullEvidencePass": True,
                "verifiedProspectiveEvidence": True})
            with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                wg.validate_weekly_gate_summary(forged)
            self.assertEqual(
                ctx.exception.details.get("classification"),
                "pending_coverage")
        # Duplicate decision reference: deduplicated and partial.
        dup_tmp = self.tmp / "duplicate"
        fixture, _ = _make_real_fixture(dup_tmp, players=("p1", "p2"))
        fixture["manifest"]["events"].append(
            copy.deepcopy(fixture["manifest"]["events"][0]))
        synthetic = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=dup_tmp)
        duplicate_real = _promote_real_resolution(synthetic)
        self.assertEqual(len(duplicate_real["deduplicated"]), 1)
        with _resolver(duplicate_real):
            duplicate = _evaluate(True, fixture)
            self.assertIs(duplicate["partial"], True)
            self.assertEqual(
                duplicate["status"],
                "partial_insufficient_or_unverified_events")
            self.assertIn("deduplicated_events_present",
                          duplicate["partialReasons"])
            validation = wg.validate_weekly_gate_summary(duplicate)
            self.assertTrue(validation["valid"])
            self.assertFalse(validation["realFullPass"])
            self.assertTrue(validation["pendingCoverage"])
            self.assertIn("deduplicated_events_present",
                          validation["pendingReasons"])
            self.assertEqual(validation["deduplicatedEvents"], 1)
            forged = copy.deepcopy(duplicate)
            forged.update({
                "passed": True, "fullEvidencePass": True,
                "verifiedProspectiveEvidence": True})
            with self.assertRaises(wg.WeeklyGateResolutionError):
                wg.validate_weekly_gate_summary(forged)
        # Missing evidence: zero events stays pending.
        missing_tmp = self.tmp / "missing"
        fixture, _ = _make_real_fixture(missing_tmp)
        fixture["manifest"]["events"] = []
        synthetic = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=missing_tmp)
        missing_real = _promote_real_resolution(synthetic)
        with _resolver(missing_real):
            missing = _evaluate(True, fixture)
            self.assertEqual(
                missing["status"],
                "pending_no_saved_weekly_lock_in_decisions")
            self.assertIs(missing["evaluated"], False)
            self.assertIs(missing["pending"], True)
            validation = wg.validate_weekly_gate_summary(missing)
            self.assertTrue(validation["valid"])
            self.assertFalse(validation["realFullPass"])
            self.assertTrue(validation["pendingCoverage"])
            forged = copy.deepcopy(missing)
            forged.update({
                "passed": True, "fullEvidencePass": True,
                "verifiedProspectiveEvidence": True})
            with self.assertRaises(wg.WeeklyGateResolutionError):
                wg.validate_weekly_gate_summary(forged)
        # Unresolved evidence: supplied event references an unknown decision.
        unresolved_tmp = self.tmp / "unresolved"
        fixture, _ = _make_real_fixture(unresolved_tmp)
        fixture["manifest"]["events"] = [{
            "referenceId": "ref-unknown", "decisionId": "unknown-decision",
            "evidenceRevision": 1}]
        synthetic = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=unresolved_tmp)
        unresolved_real = _promote_real_resolution(synthetic)
        with _resolver(unresolved_real):
            unresolved = _evaluate(True, fixture)
            self.assertEqual(
                unresolved["status"],
                "pending_no_usable_saved_weekly_lock_in_events")
            self.assertIs(unresolved["evaluated"], False)
            self.assertIs(unresolved["partial"], True)
            validation = wg.validate_weekly_gate_summary(unresolved)
            self.assertTrue(validation["valid"])
            self.assertFalse(validation["realFullPass"])
            self.assertTrue(validation["pendingCoverage"])
            forged = copy.deepcopy(unresolved)
            forged.update({
                "passed": True, "fullEvidencePass": True,
                "verifiedProspectiveEvidence": True})
            with self.assertRaises(wg.WeeklyGateResolutionError):
                wg.validate_weekly_gate_summary(forged)

    def test_below_minimum_coverage_cannot_pass(self):
        fixture, real = _make_real_fixture(self.tmp)
        criteria = copy.deepcopy(me.frozen_gate_criteria())
        criteria["weeklyLockInMinimumVerifiedEvents"] = 2
        with mock.patch.object(
                wg, "_frozen_criteria_for_gate", return_value=criteria):
            with _resolver(real):
                summary = _evaluate(True, fixture)
                self.assertIs(summary["checks"][
                    "savedWeeklyLockInBrierDeterioration"]["pass"], True)
                self.assertIs(summary["checks"][
                    "savedWeeklyLockInMeanCalibrationErrorDeterioration"]
                    ["pass"], True)
                self.assertIs(summary["partial"], True)
                self.assertIs(summary["passed"], False)
                self.assertIs(summary["fullEvidencePass"], False)
                self.assertEqual(
                    summary["status"],
                    "partial_insufficient_or_unverified_events")
                self.assertEqual(
                    summary["partialGateStatus"]
                    ["requiredMinimumVerifiedEvents"], 2)
                self.assertIn(
                    "below_minimum_verified_events",
                    summary["partialReasons"])
                validation = wg.validate_weekly_gate_summary(summary)
                self.assertTrue(validation["valid"])
                self.assertFalse(validation["realFullPass"])
                self.assertTrue(validation["pendingCoverage"])
                self.assertEqual(
                    validation["requiredMinimumVerifiedEvents"], 2)
                self.assertEqual(validation["verifiedProspectiveEvents"], 1)
                self.assertIn(
                    "below_minimum_verified_events",
                    validation["pendingReasons"])
                # Claiming a full pass with passing checks but insufficient
                # coverage fails even after recomputing summary hashes.
                forged = copy.deepcopy(summary)
                forged.update({
                    "passed": True, "gatePass": True,
                    "fullEvidencePass": True,
                    "verifiedProspectiveEvidence": True,
                    "partial": False,
                    "status": "evaluated_passed",
                })
                forged["partialGateStatus"] = {
                    **forged["partialGateStatus"],
                    "partial": False,
                    "status": "evaluated_passed",
                    "fullRequiredEvidencePass": True,
                }
                _rehash_summary(forged, real)
                with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                    wg.validate_weekly_gate_summary(forged)
                self.assertEqual(
                    ctx.exception.details.get("classification"),
                    "pending_coverage")
                with self.assertRaises(wg.WeeklyGateResolutionError):
                    me._validate_weekly_metadata_payload(
                        {"weeklyLockIn": forged, "evidenceKind": "real"},
                        evidence_kind="real")

    def test_stale_policy_version_manifest_and_source_rejected(self):
        fixture, real = _make_real_fixture(self.tmp)
        with _resolver(real):
            passing = _evaluate(True, fixture)
            self.assertTrue(
                wg.validate_weekly_gate_summary(passing)["realFullPass"])
            # Stale summary/binding policy or evaluation version.
            for mutate in (
                    lambda s: s.__setitem__(
                        "gatePolicyVersion", "old-policy-1"),
                    lambda s: s.__setitem__(
                        "gateCriteriaSha256", "0" * 64),
                    lambda s: s.__setitem__(
                        "evaluationVersion", "old-evaluation-1"),
                    lambda s: (
                        s["binding"].__setitem__(
                            "gatePolicyVersion", "old-policy-1"),
                        s["canonicalSummaryBinding"].__setitem__(
                            "gatePolicyVersion", "old-policy-1")),
                    lambda s: (
                        s.__setitem__("gatePolicyVersion", "old-policy-1"),
                        s.__setitem__("gateCriteriaSha256", "0" * 64))):
                stale = copy.deepcopy(passing)
                mutate(stale)
                with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                    wg.validate_weekly_gate_summary(stale)
                self.assertEqual(
                    ctx.exception.code,
                    "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")
                self.assertEqual(
                    ctx.exception.details.get("classification"),
                    "invalid_binding")
            # Stale canonical event-set binding digest.
            stale_events = copy.deepcopy(passing)
            stale_events["binding"]["canonicalEventSetSha256"] = "1" * 64
            stale_events["canonicalSummaryBinding"]["canonicalEventSetSha256"] = (
                "1" * 64)
            with self.assertRaises(wg.WeeklyGateResolutionError):
                wg.validate_weekly_gate_summary(stale_events)
            # Stale source-store digest in the binding.
            stale_store = copy.deepcopy(passing)
            stale_store["binding"]["sourceStoreSha256"] = "2" * 64
            stale_store["canonicalSummaryBinding"]["sourceStoreSha256"] = (
                "2" * 64)
            with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                wg.validate_weekly_gate_summary(stale_store)
            self.assertEqual(
                ctx.exception.details.get("reason"),
                "source_store_digest_mismatch")
            # Stale manifest file: digest no longer matches binding.
            manifest_path = self.tmp / "stale-manifest.json"
            manifest_path.write_text('{"placeholder": true}',
                                     encoding="utf-8")
            stale_file = copy.deepcopy(passing)
            file_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            for copy_key in ("binding", "canonicalSummaryBinding"):
                stale_file[copy_key]["manifestPath"] = str(manifest_path)
                stale_file[copy_key]["manifestSha256"] = file_sha
            self.assertTrue(
                wg.validate_weekly_gate_summary(stale_file)["realFullPass"])
            manifest_path.write_text('{"placeholder": false}',
                                     encoding="utf-8")
            with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                wg.validate_weekly_gate_summary(stale_file)
            self.assertEqual(
                ctx.exception.details.get("reason"),
                "manifest_file_stale")
        # Changed frozen source store fails fresh resolution.
        db_path = Path(fixture["dbPath"])
        original_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()
        with db_path.open("ab") as handle:
            handle.write(b"\x00")
        changed_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()
        self.assertNotEqual(original_hash, changed_hash)
        with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
            wg.resolve_reference_manifest(
                fixture["manifest"], evidence_kind="synthetic_fixture",
                base_dir=fixture["tmp"])
        self.assertEqual(
            ctx.exception.code, "WEEKLY_GATE_SOURCE_STORE_HASH_MISMATCH")

        def stale_source_side_effect(*args, **kwargs):
            raise wg.WeeklyGateResolutionError(
                "source store file SHA-256 disagrees with reference manifest",
                code="WEEKLY_GATE_SOURCE_STORE_HASH_MISMATCH")
        with _resolver(real, side_effect=stale_source_side_effect):
            with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                wg.validate_weekly_gate_summary(passing)
        self.assertEqual(
            ctx.exception.details.get("reason"), "resolution_failed")
        self.assertEqual(
            ctx.exception.details.get("resolutionCode"),
            "WEEKLY_GATE_SOURCE_STORE_HASH_MISMATCH")

    def test_numeric_normalization_missing_nonfinite_and_exact_zero(self):
        fixture, real = _make_real_fixture(self.tmp)
        failed_fixture, failed_real = _make_real_fixture(
            self.tmp / "failed", games=FAILED_GAMES)
        with _resolver(real):
            passing = _evaluate(True, fixture)
            self.assertTrue(
                wg.validate_weekly_gate_summary(passing)["realFullPass"])
            self.assertEqual(passing["metrics"]["meanBrier"], 0.0)
            self.assertEqual(
                passing["metrics"]["meanCalibrationError"], 0.0)
            for mutation in (
                    lambda m: m.__setitem__("meanBrier", None),
                    lambda m: m.__setitem__("meanBrier", float("nan")),
                    lambda m: m.__setitem__(
                        "observedStrictBeatRate", float("inf")),
                    lambda m: m.__setitem__("meanCalibrationError", "abc"),
                    lambda m: m.__setitem__("brierDeterioration", True),
                    lambda m: m.pop("baselineMeanBrier")):
                corrupted = copy.deepcopy(passing)
                mutation(corrupted["metrics"])
                with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                    wg.validate_weekly_gate_summary(corrupted)
                self.assertEqual(
                    ctx.exception.code,
                    "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")
                self.assertEqual(
                    ctx.exception.details.get("classification"),
                    "invalid_binding")
                self.assertIn(
                    ctx.exception.details.get("reason"),
                    ("metric_missing_or_nonfinite", "metric_keys_mismatch"))
        # Non-finite or missing observed metric values in a failed
        # summary are also rejected even without pass claims.
        with _resolver(failed_real):
            failed = _evaluate(True, failed_fixture)
            self.assertEqual(failed["status"], "evaluated_failed")
            for bad_value in (None, float("nan"), float("inf")):
                corrupted = copy.deepcopy(failed)
                corrupted["metrics"]["brierDeterioration"] = bad_value
                with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
                    wg.validate_weekly_gate_summary(corrupted)
                self.assertEqual(
                    ctx.exception.details.get("reason"),
                    "metric_missing_or_nonfinite")

    def test_source_store_remains_read_only_and_defaults_preserved(self):
        fixture, real = _make_real_fixture(self.tmp, games=FAILED_GAMES)
        db_path = Path(fixture["dbPath"])
        before = hashlib.sha256(db_path.read_bytes()).hexdigest()
        with _resolver(real):
            summary = _evaluate(True, fixture)
            validation = wg.validate_weekly_gate_summary(summary)
            self.assertFalse(validation["realFullPass"])
            self.assertTrue(validation["validBinding"])
        after = hashlib.sha256(db_path.read_bytes()).hexdigest()
        self.assertEqual(before, after)
        self.assertEqual(summary["activationAllowed"], False)
        self.assertEqual(summary["defaultModelUnchanged"], True)
        self.assertEqual(summary["gatePolicyVersion"],
                         me.GATE_POLICY_VERSION)
        self.assertEqual(summary["gateCriteriaSha256"],
                         me.FROZEN_GATE_CRITERIA_SHA256)


# Exact-zero weekly probabilities and metrics

ALL_MISS_GAMES = (
    {"gameId": "g1", "tipoff": c04.TIP1, "date": "2026-12-12", "week": 8,
     "baselineDraws": [10, 20, 20, 30], "candidateDraws": [10, 20],
     "pts": 10, "known": "2026-12-13T06:00:00+00:00"},
    {"gameId": "g2", "tipoff": c04.TIP2, "date": "2026-12-13", "week": 8,
     "baselineDraws": [20, 40], "candidateDraws": [10, 20],
     "pts": 10, "known": "2026-12-14T06:00:00+00:00"},
)
EQUAL_ERROR_GAMES = (
    {"gameId": "g1", "tipoff": c04.TIP1, "date": "2026-12-12", "week": 8,
     "baselineDraws": [10, 20, 20, 30],
     "candidateDraws": [10, 20, 20, 30],
     "pts": 25, "known": "2026-12-13T06:00:00+00:00"},
    {"gameId": "g2", "tipoff": c04.TIP2, "date": "2026-12-13", "week": 8,
     "baselineDraws": [20, 40], "candidateDraws": [20, 40],
     "pts": 25, "known": "2026-12-14T06:00:00+00:00"},
)


def _authoritative_seam(fixture, result):
    """Exercise the metric validator using a controlled resolver seam."""
    resolution = wg.resolve_reference_manifest(
        fixture["manifest"], evidence_kind="synthetic_fixture",
        base_dir=fixture["tmp"])
    auth_resolution = _promote_real_resolution(resolution)
    for key in ("evidenceDisposition", "evidenceDispositionFull"):
        auth_resolution[key] = copy.deepcopy(CLEAN_DISPOSITION)
    with mock.patch.object(
            wg, "resolve_reference_manifest", return_value=auth_resolution):
        summary = wg.evaluate_reference_manifest(
            fixture["manifest"], evidence_kind="real", base_dir=fixture["tmp"])
    # The structural seam may alter the verdict, but never the metrics.
    if summary.get("metrics") != result.get("metrics"):
        raise AssertionError("fixture metric arithmetic changed at the resolver seam")
    return summary, auth_resolution


class D04aExactZeroWeeklyMetricsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _validate_at_seam(self, summary, resolution):
        with mock.patch.object(
                wg, "resolve_reference_manifest", return_value=resolution):
            return wg.validate_weekly_gate_summary(summary)

    def _assert_forged(self, summary, resolution, *,
                       message_contains=None):
        with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
            self._validate_at_seam(summary, resolution)
        self.assertEqual(ctx.exception.code,
                         "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")
        if message_contains is not None:
            self.assertIn(message_contains, str(ctx.exception))
        return ctx.exception

    def test_perfect_zero_brier_and_calibration_survive_round_trip(self):
        fixture = c04.make_fixture(self.tmp / "perfect")
        result = c04._evaluate(fixture)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        self.assertEqual(result["metrics"]["meanBrier"], 0.0)
        self.assertEqual(result["metrics"]["meanCalibrationError"], 0.0)
        self.assertIsInstance(result["metrics"]["meanBrier"], float)
        # Diagnostic arithmetic never becomes real authority.
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["verifiedProspectiveEvidence"])
        self.assertFalse(result["realEvidenceBound"])
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticOnly"])
        summary, resolution = _authoritative_seam(fixture, result)
        validation = self._validate_at_seam(summary, resolution)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["realFullPass"])
        self.assertEqual(validation["eventCount"], 1)
        self.assertEqual(validation["canonicalEventSetSha256"],
                         result["binding"]["canonicalEventSetSha256"])
        # JSON summary round-trip keeps exact zero and the bound digests.
        round_trip = json.loads(json.dumps(summary, allow_nan=False))
        for key in ("meanBrier", "meanCalibrationError"):
            self.assertEqual(summary["metrics"][key], 0.0)
            self.assertEqual(round_trip["metrics"][key], 0.0)
            self.assertIsInstance(round_trip["metrics"][key], float)
        self.assertEqual(
            wg.sha256_canonical(round_trip["metrics"]),
            wg.sha256_canonical(summary["metrics"]))
        self.assertEqual(
            round_trip["binding"]["metricsSha256"],
            summary["binding"]["metricsSha256"])
        round_validation = self._validate_at_seam(round_trip, resolution)
        self.assertTrue(round_validation["valid"])
        self.assertTrue(round_validation["realFullPass"])
        # The same flagged summary cannot pass without the authoritative seam.
        with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
            wg.validate_weekly_gate_summary(summary)
        self.assertEqual(ctx.exception.code,
                         "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")

    def test_all_miss_sample_zero_strict_beat_rate(self):
        fixture = c04.make_fixture(
            self.tmp / "all-miss", games=ALL_MISS_GAMES)
        result = c04._evaluate(fixture)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        metrics = result["metrics"]
        self.assertEqual(metrics["observedStrictBeatRate"], 0.0)
        self.assertEqual(metrics["meanSavedProbability"], 0.0)
        self.assertEqual(metrics["meanBrier"], 0.0)
        self.assertEqual(metrics["meanCalibrationError"], 0.0)
        self.assertGreater(metrics["baselineMeanBrier"], 0.0)
        self.assertGreater(metrics["baselineMeanCalibrationError"], 0.0)
        summary, resolution = _authoritative_seam(fixture, result)
        round_trip = json.loads(json.dumps(summary, allow_nan=False))
        self.assertEqual(round_trip["metrics"]["observedStrictBeatRate"], 0.0)
        self.assertEqual(round_trip["metrics"]["meanSavedProbability"], 0.0)
        validation = self._validate_at_seam(round_trip, resolution)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["realFullPass"])
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["activationAllowed"])

    def test_equal_baseline_candidate_errors_zero_deterioration(self):
        fixture = c04.make_fixture(
            self.tmp / "equal", games=EQUAL_ERROR_GAMES)
        result = c04._evaluate(fixture)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        metrics = result["metrics"]
        self.assertEqual(metrics["brierDeterioration"], 0.0)
        self.assertEqual(metrics["calibrationErrorDeterioration"], 0.0)
        self.assertGreater(metrics["meanBrier"], 0.0)
        self.assertGreater(metrics["meanCalibrationError"], 0.0)
        for check in result["checks"].values():
            self.assertTrue(check["pass"])
            self.assertEqual(check["observedDeterioration"], 0.0)
        summary, resolution = _authoritative_seam(fixture, result)
        round_trip = json.loads(json.dumps(summary, allow_nan=False))
        self.assertEqual(
            round_trip["metrics"]["brierDeterioration"], 0.0)
        self.assertEqual(
            round_trip["metrics"]["calibrationErrorDeterioration"], 0.0)
        validation = self._validate_at_seam(round_trip, resolution)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["realFullPass"])
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["activationAllowed"])

    def test_missing_nonfinite_and_boolean_metrics_fail_closed(self):
        fixture = c04.make_fixture(self.tmp / "invalid")
        result = c04._evaluate(fixture)
        base_summary, resolution = _authoritative_seam(fixture, result)
        for key in result["metrics"]:
            with self.subTest(missing=key):
                summary = copy.deepcopy(base_summary)
                summary["metrics"].pop(key)
                self._assert_forged(
                    summary, resolution,
                    message_contains="metric set disagrees")
        for value in (None, float("nan"), float("inf"), float("-inf"),
                      "nan", "inf", True, False):
            with self.subTest(nonfinite=repr(value)):
                summary = copy.deepcopy(base_summary)
                summary["metrics"]["meanBrier"] = value
                self._assert_forged(
                    summary, resolution,
                    message_contains="missing/non-finite")
        for bad_metrics in (None, [], ["meanBrier", 0.0], "0.0"):
            with self.subTest(metrics=repr(bad_metrics)):
                summary = copy.deepcopy(base_summary)
                summary["metrics"] = bad_metrics
                self._assert_forged(
                    summary, resolution,
                    message_contains="metrics are missing or malformed")

    def test_tampered_metrics_tolerance_and_binding_checks_preserved(self):
        fixture = c04.make_fixture(self.tmp / "tamper")
        result = c04._evaluate(fixture)
        base_summary, resolution = _authoritative_seam(fixture, result)
        # Metric tolerance remains 1e-9, including around finite zero.
        within = copy.deepcopy(base_summary)
        within["metrics"]["meanSavedProbability"] = 1.0 + 5e-10
        within["metrics"]["meanBrier"] = 5e-10
        validation = self._validate_at_seam(within, resolution)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["realFullPass"])
        for mutation in (
                {"meanSavedProbability": 1.0 + 1e-6},
                {"meanBrier": 0.5},
                {"meanCalibrationError": 1e-5},
                {"brierDeterioration": 1e-5},
                {"observedStrictBeatRate": 0.5}):
            with self.subTest(tampered=mutation):
                summary = copy.deepcopy(base_summary)
                summary["metrics"].update(mutation)
                self._assert_forged(
                    summary, resolution,
                    message_contains="disagrees with fresh canonical resolution")
        # Hash, event-set, identity and count binding checks are unchanged.
        summary = copy.deepcopy(base_summary)
        summary["binding"]["metricsSha256"] = "0" * 64
        summary["canonicalSummaryBinding"]["metricsSha256"] = "0" * 64
        self._assert_forged(
            summary, resolution,
            message_contains="binding field 'metricsSha256' disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["canonicalEventSetSha256"] = "0" * 64
        summary["canonicalSummaryBinding"]["canonicalEventSetSha256"] = "0" * 64
        self._assert_forged(
            summary, resolution,
            message_contains="canonical event set digest disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["sourceStoreSha256"] = "0" * 64
        summary["canonicalSummaryBinding"]["sourceStoreSha256"] = "0" * 64
        self._assert_forged(
            summary, resolution,
            message_contains="source store digest disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["eventCount"] = 2
        summary["canonicalSummaryBinding"]["eventCount"] = 2
        self._assert_forged(
            summary, resolution,
            message_contains="binding field 'eventCount' disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["decisionIds"] = ["other-decision"]
        summary["canonicalSummaryBinding"]["decisionIds"] = ["other-decision"]
        self._assert_forged(
            summary, resolution,
            message_contains="binding field 'decisionIds' disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["evidenceRevisionIds"] = ["other-revision"]
        summary["canonicalSummaryBinding"]["evidenceRevisionIds"] = ["other-revision"]
        self._assert_forged(
            summary, resolution,
            message_contains="binding field 'evidenceRevisionIds' disagrees")
        # Full-pass claims still require a complete authoritative binding.
        summary = copy.deepcopy(base_summary)
        summary.pop("binding", None)
        summary.pop("canonicalSummaryBinding", None)
        self._assert_forged(
            summary, resolution,
            message_contains="without canonical summary binding")

    def test_package_level_weekly_consumer_preserves_zero_and_authority(self):
        fixture = c04.make_fixture(self.tmp / "consumer")
        result = a10b.evaluate_weekly_lock_in_events(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=str(fixture["tmp"]))
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        self.assertEqual(result["metrics"]["meanBrier"], 0.0)
        self.assertEqual(result["metrics"]["meanCalibrationError"], 0.0)
        self.assertEqual(result["metrics"]["observedStrictBeatRate"], 1.0)
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["verifiedProspectiveEvidence"])
        self.assertFalse(result["realEvidenceBound"])
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticOnly"])
        self.assertEqual(result["binding"]["resolvedBy"],
                         "weekly_gate.resolve_reference_manifest")
        validation = wg.validate_weekly_gate_summary(result)
        self.assertFalse(validation["realFullPass"])


# Weekly candidate identity

STAMP = "2026-12-10T10:00:00+00:00"
DECISION_AT = "2026-12-10T12:00:00+00:00"
TIP1 = "2026-12-12T23:00:00+00:00"
TIP2 = "2026-12-13T23:00:00+00:00"
DEADLINE = "2026-12-12T22:00:00+00:00"
EVAL_CUTOFF = "2026-12-15T00:00:00+00:00"
GRADE_CUTOFF = "2026-12-14T12:00:00+00:00"
CALENDAR = {
    "revisionId": "cal-d04c-1", "verified": True, "knownFrom": STAMP,
    "source": "sleeper_matchup_calendar", "sourceVersion": "d04c-cal-1",
    "sourceHash": "c" * 64, "weekOrder": [8],
    "boundaries": [{
        "week": 8, "startAt": "2026-12-07T00:00:00+00:00",
        "endAt": "2026-12-14T00:00:00+00:00"}],
}
DEFAULT_GAMES = (
    {"gameId": "g1", "tipoff": TIP1, "date": "2026-12-12", "week": 8,
     "baselineDraws": [10, 20, 20, 30], "candidateDraws": [30, 30, 30, 30],
     "pts": 25, "known": "2026-12-13T06:00:00+00:00"},
    {"gameId": "g2", "tipoff": TIP2, "date": "2026-12-13", "week": 8,
     "baselineDraws": [20, 40], "candidateDraws": [30, 30], "pts": 10,
     "known": "2026-12-14T06:00:00+00:00"},
)


def _played_row(game):
    points = int(game.get("pts", 10))
    fgm = points // 2
    return {
        "game": game["gameId"], "player": "p1", "date": game["date"],
        "team": "DEN", "opponent": "LAL", "status": "played",
        "statusSource": "nba_final_box", "statusRaw": "1", "min": 30.0,
        "pts": points, "fgm": fgm, "fga": max(15, fgm + 5), "fg3m": 0,
        "fg3a": 5, "ftm": points % 2, "fta": 5, "oreb": 1, "dreb": 4,
        "ast": 3,
        "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
        "disciplineVerified": True,
    }


def _component_manifest(component_id="task2_direct_score", **overrides):
    entry = {
        "componentId": component_id, "componentVersion": "v-dir-1",
        "componentRole": "direct", "outputKinds": ["score"],
        "trainingCutoff": "2026-12-01T00:00:00+00:00",
        "fitManifestHashes": ["d" * 64], "sourceVersions": {},
    }
    entry.update(overrides)
    return entry


def _calibration():
    return {
        "calibrationMode":
            "predeclared_fixed_thresholds_identity_distribution",
        "calibrationMetadataVersion": me.CALIBRATION_METADATA_VERSION,
        "thresholds": {"byBlock": {"development": [10.0, 20.0, 30.0]}},
        "thresholdProvenanceByBlock": {
            "development": {"source": "predeclared_fixture"}},
    }


def _build_identity(
    *, candidate_id="cand-c04", candidate_version="v1",
    ensemble_kind="score_only", pipeline_version=None,
    component_ids=("task2_direct_score",), weights=None,
    component_manifests=None, calibration=None, scoring_version="s1",
    scoring_weights=None,
    fit_information_cutoff="2026-12-01T00:00:00+00:00",
    fit_identity_sha256="2" * 64, fit_ledger_sha256="5" * 64,
    path_model_version=None,
):
    ids = list(component_ids)
    if weights is None:
        weights = ({ids[0]: 1.0} if len(ids) == 1
                   else {cid: 1.0 / len(ids) for cid in ids})
    if component_manifests is None:
        component_manifests = [_component_manifest(cid) for cid in ids]
    return mci.build_candidate_identity(
        candidate_id=candidate_id, candidate_version=candidate_version,
        ensemble_kind=ensemble_kind, ensemble_version=me.ENSEMBLE_VERSION,
        pipeline_version=pipeline_version or a10b.A10B_PIPELINE_VERSION,
        league_id="1", baseline_component_id=ids[0], component_ids=ids,
        component_manifests=component_manifests, weights=weights,
        calibration_configuration=calibration or _calibration(),
        scoring_version=scoring_version,
        scoring_weights=dict(scoring_weights or {"pts": 1.0}),
        fit_information_cutoff=fit_information_cutoff,
        path_model_version=path_model_version
        or mci.DEFAULT_WEEKLY_PATH_MODEL_VERSION,
        fit_identity_sha256=fit_identity_sha256,
        fit_ledger_sha256=fit_ledger_sha256,
    )


def _rebuild_identity(identity, **overrides):
    return mci.build_candidate_identity(
        candidate_id=overrides.get("candidate_id", identity["candidateId"]),
        candidate_version=overrides.get(
            "candidate_version", identity["candidateVersion"]),
        ensemble_kind=overrides.get(
            "ensemble_kind", identity["ensembleKind"]),
        ensemble_version=overrides.get(
            "ensemble_version", identity["ensembleVersion"]),
        pipeline_version=overrides.get(
            "pipeline_version", identity["pipelineVersion"]),
        league_id=overrides.get("league_id", identity["leagueId"]),
        baseline_component_id=overrides.get(
            "baseline_component_id", identity["baselineComponentId"]),
        component_ids=overrides.get(
            "component_ids", identity["componentIds"]),
        component_manifests=overrides.get(
            "component_manifests", identity["componentManifests"]),
        weights=overrides.get("weights", identity["weights"]),
        calibration_configuration=overrides.get(
            "calibration_configuration",
            identity["calibrationConfiguration"]),
        scoring_version=overrides.get(
            "scoring_version", identity["scoringVersion"]),
        scoring_weights=overrides.get(
            "scoring_weights", identity["scoringWeights"]),
        fit_information_cutoff=overrides.get(
            "fit_information_cutoff", identity["fitInformationCutoff"]),
        path_model_version=overrides.get(
            "path_model_version", identity["pathModelVersion"]),
        fit_identity_sha256=overrides.get(
            "fit_identity_sha256", identity["fitIdentitySha256"]),
        fit_ledger_sha256=overrides.get(
            "fit_ledger_sha256", identity["fitLedgerSha256"]),
        fit_ledger_input_digest=overrides.get(
            "fit_ledger_input_digest", identity["fitLedgerInputDigest"]),
        fit_case_membership_sha256=overrides.get(
            "fit_case_membership_sha256",
            identity["fitCaseMembershipSha256"]),
        fit_outcome_ids_sha256=overrides.get(
            "fit_outcome_ids_sha256", identity["fitOutcomeIdsSha256"]),
        fit_manifest_sha256=overrides.get(
            "fit_manifest_sha256", identity["fitManifestSha256"]),
    )


def _write_weekly_fixture(base, *, scoring_version="s1",
                          scoring_weights=None, finalize=True,
                          skip_appearance_games=()):
    """Create a temporary synthetic canonical weekly source store."""
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    db_path = base / "d04c-weekly-source.sqlite3"
    db = connect(db_path)
    weights = dict(scoring_weights or {"pts": 1.0})
    games = [dict(item) for item in DEFAULT_GAMES]
    snapshot = {
        "leagueId": "1", "rosterId": "7", "issuedAt": STAMP,
        "modelVersion": "m1", "scoringVersion": scoring_version,
        "scoringWeights": weights, "scheduleVersion": "sched-1",
        "season": "2026", "roster": [{"playerId": "p1"}],
        "forecasts": {"p1": []},
        "scheduleCalendar": copy.deepcopy(CALENDAR),
    }
    for game in games:
        snapshot["forecasts"]["p1"].append({
            "gameId": game["gameId"], "date": game["date"], "week": 8,
            "tipoff": game["tipoff"], "forecastBasis": "assumes_playing",
            "forecastId": f"f-p1-{game['gameId']}", "issuedAt": STAMP,
            "_draws": list(game["baselineDraws"]),
        })
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
               ("1", "7", STAMP, pack(snapshot)))
    db.commit()
    decision = lock_in.record(
        db, league="1", roster="7", player="p1", week=8,
        decision_at=DECISION_AT, score_to_beat=20.0, game_ids="g1,g2",
        deadline=DEADLINE, forecast_issued_at=STAMP, action="lock",
        eligibility_source="sleeper_verified", now=DECISION_AT)
    for game in games:
        if game["gameId"] in skip_appearance_games:
            continue
        service._save_appearances(db, [_played_row(game)], game["known"])
    if finalize:
        original_now = lock_in._utc_now_iso
        lock_in._utc_now_iso = lambda: GRADE_CUTOFF
        try:
            lock_in.finalize(
                db, decision["decisionId"], now=GRADE_CUTOFF)
        finally:
            lock_in._utc_now_iso = original_now
    db.commit()
    db.close()
    return {
        "base": base, "dbPath": db_path, "snapshot": snapshot,
        "decision": decision, "games": games, "weights": weights,
        "scoringVersion": scoring_version,
    }


def _weekly_manifest(fixture, identity, *, bind_export=True,
                     include_identity_in_manifest=True,
                     candidate_overrides=None, export_overrides=None,
                     row_overrides=None):
    """Build a canonical reference manifest bound to ``identity``."""
    fields = {
        "candidateId": identity["candidateId"],
        "candidateVersion": identity["candidateVersion"],
        "artifactSha256": identity["artifactSha256"],
        "fitInformationCutoff": identity["fitInformationCutoff"],
        "scoringVersion": identity["scoringVersion"],
        "scoringWeights": dict(identity["scoringWeights"]),
        "pathModelVersion": identity["pathModelVersion"],
    }
    rows = []
    for game in fixture["games"]:
        row = {
            "decisionId": fixture["decision"]["decisionId"],
            "gameId": game["gameId"], "playerId": "p1",
            "leagueId": "1", "rosterId": "7", "season": "2026", "week": 8,
            "forecastId": f"cand-p1-{game['gameId']}",
            "issuedAt": "2026-12-10T11:00:00+00:00",
            "tipoff": game["tipoff"], "draws": list(game["candidateDraws"]),
            **fields,
        }
        if bind_export:
            digest = identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
            row["candidateIdentity"] = identity
            row["candidateIdentitySha256"] = digest
        if row_overrides:
            row.update(copy.deepcopy(row_overrides))
        rows.append(row)
    export = {
        "forecastVersion": wg.WEEKLY_CANDIDATE_FORECAST_EXPORT_VERSION,
        "rows": rows, **fields,
    }
    if bind_export:
        export["candidateIdentity"] = identity
        export["candidateIdentitySha256"] = identity[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
    if export_overrides:
        export.update(copy.deepcopy(export_overrides))
    candidate = {
        **fields,
        "forecastExport": export,
        "forecastExportSha256": wg.sha256_canonical(export),
        "protocol": "paired_pretip_as_issued",
    }
    if include_identity_in_manifest:
        candidate["candidateIdentity"] = identity
        candidate["candidateIdentitySha256"] = identity[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
    if candidate_overrides:
        candidate.update(copy.deepcopy(candidate_overrides))
    db_path = Path(fixture["dbPath"])
    return {
        "manifestVersion": wg.WEEKLY_REFERENCE_MANIFEST_VERSION,
        "contractVersion": wg.WEEKLY_GATE_CONTRACT_VERSION,
        "evidenceKind": "synthetic_fixture",
        "evaluationCutoff": EVAL_CUTOFF, "gradeCutoff": GRADE_CUTOFF,
        "sourceStore": {
            "kind": "sqlite_read_only", "path": str(db_path),
            "sha256": hashlib.sha256(db_path.read_bytes()).hexdigest(),
        },
        "candidate": candidate,
        "events": [{
            "referenceId": f"ref-{fixture['decision']['decisionId']}",
            "decisionId": fixture["decision"]["decisionId"],
            "evidenceRevision": 1,
        }],
        "contractFixtureOnly": True, "syntheticOnly": True,
        "provenance": {"contractFixtureOnly": True},
    }


def _evaluate_weekly(manifest, base, *, expected=None,
                     evidence_kind="synthetic_fixture"):
    return a10b.evaluate_weekly_lock_in_events(
        manifest, evidence_kind=evidence_kind, base_dir=base,
        expected_candidate_identity=expected)


def _rewrite_artifact_payload(artifact_dir, payload):
    """Replace payload.json while preserving the original artifact manifest."""
    artifact_dir = Path(artifact_dir)
    payload_bytes = mr.canonical_json(me.to_json_safe(payload)).encode("utf-8")
    (artifact_dir / "payload.json").write_bytes(payload_bytes)
    manifest_path = artifact_dir / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["payload.json"] = hashlib.sha256(
        payload_bytes).hexdigest()
    manifest["manifestSha256"] = mr.canonical_sha256({
        key: value for key, value in manifest.items()
        if key != "manifestSha256"})
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


def _legacy_package(dev_count=36, conf_count=16, folds_count=4, seed=17):
    """Small synthetic legacy (non-A10a) bundle package for pipeline tests."""
    rng = np.random.default_rng(seed)
    weights = dict(mr.PRIMARY_WEIGHTS)
    rows = {cid: [] for cid in ("baseline", "c2", "c3")}

    def add(target_day, split, fold=None, strata=None):
        mu = float(rng.uniform(8.0, 30.0))
        actual = float(np.round(mu + rng.normal(0, 4.0), 1))
        origin = (date.fromisoformat(target_day)
                  - timedelta(days=1)).isoformat() + "T12:00:00+00:00"
        index = len(rows["baseline"])
        base = {"origin": origin, "targetDate": target_day,
                "gameId": f"synthetic_game_{index}",
                "playerId": f"synthetic_player_{index}",
                "actual": actual, "evaluationSplit": split}
        if fold is not None:
            base["fold"] = fold
            spec = next(item for item in mf.ROLLING_FOLDS
                        if item["fold"] == fold)
            earliest = date.fromisoformat(spec["validationStart"]) \
                - timedelta(days=1)
            base["trainingCutoff"] = (
                earliest - timedelta(days=1)).isoformat() \
                + "T00:00:00+00:00"
        elif split == "development":
            base["trainingCutoff"] = "2026-09-29T00:00:00+00:00"
        elif split in ("confirmation", "untouched_holdout"):
            base["trainingCutoff"] = "2026-12-15T00:00:00+00:00"
        if strata:
            base.update(strata)
        for cid, center, sd in (
                ("baseline", mu, 10.0), ("c2", mu + 1.0, 4.0),
                ("c3", mu - 1.0, 4.0)):
            draws = np.round(rng.normal(center, sd, size=16), 2).tolist()
            rows[cid].append(dict(base, scoreDraws=draws))

    for spec in mf.ROLLING_FOLDS[:folds_count]:
        start = date.fromisoformat(spec["validationStart"])
        end = date.fromisoformat(spec["validationEnd"])
        span = (end - start).days
        for i in range(10):
            add((start + timedelta(days=int(i * span / 9))).isoformat(),
                "fold_validation", fold=spec["fold"])
    for i in range(dev_count):
        day = date(2026, 10, 1) + timedelta(
            days=int(i * 60 / max(1, dev_count - 1)))
        add(day.isoformat(), "development",
            strata={"roleBucket": "starter" if i % 2 == 0 else "bench",
                    "historyBucket": "history_3_9",
                    "leadBucket": "lead_0_48h"})
    for i in range(conf_count):
        day = date(2027, 1, 4) + timedelta(
            days=(i % 4) * 7 + (i // 4) % 2)
        add(day.isoformat(), "confirmation")
    bundles = [
        me.make_synthetic_bundle(
            cid, row_list, scoring_weights=weights,
            component_version="synthetic-1")
        for cid, row_list in rows.items()
    ]
    return {
        "components": bundles, "scoringWeights": weights,
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
        "ensembleKind": "score_only", "baselineComponentId": "baseline",
        "evidenceKind": "synthetic_fixture",
    }


class D04cCandidateIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(
            prefix="d04c-test-")
        cls.tmp = Path(cls._tmp.name)
        cls.legacy_package = _legacy_package()
        cls.legacy_meta = cls.tmp / "legacy-pipeline-meta"
        cls.legacy_result = me.run_package_pipeline(
            copy.deepcopy(cls.legacy_package), bootstrap_replicates=30,
            created_utc="2026-12-22T00:00:00Z",
            metadata_output=cls.legacy_meta)
        cls.legacy_identity = cls.legacy_result["candidateIdentity"]
        cls.legacy_payload = json.loads(
            (cls.legacy_meta / "payload.json").read_text(encoding="utf-8"))
        cls.a10b_package = mee.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        cls.a10b_meta = cls.tmp / "a10b-pipeline-meta"
        cls.a10b_result = a10b.run_package_pipeline(
            copy.deepcopy(cls.a10b_package), bootstrap_replicates=20,
            created_utc="2026-12-22T00:00:00Z",
            metadata_output=cls.a10b_meta)
        cls.a10b_identity = cls.a10b_result["candidateIdentity"]
        cls.a10b_payload = json.loads(
            (cls.a10b_meta / "payload.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _dir(self, name):
        path = self.tmp / f"{self._testMethodName}-{name}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _weekly_for(self, name, identity, *, fixture_scoring=None,
                    **manifest_kwargs):
        base = self._dir(name)
        scoring_version = (fixture_scoring or {}).get(
            "scoring_version", identity["scoringVersion"])
        scoring_weights = (fixture_scoring or {}).get(
            "scoring_weights", identity["scoringWeights"])
        fixture = _write_weekly_fixture(
            base, scoring_version=scoring_version,
            scoring_weights=scoring_weights)
        manifest = _weekly_manifest(fixture, identity, **manifest_kwargs)
        return base, fixture, manifest

    # ------------------------------------------------------------------
    # 1. Canonical identity reference shape
    def test_candidate_identity_reference_shape_and_tamper(self):
        identity = _build_identity()
        self.assertEqual(identity["identityVersion"],
                         mci.CANDIDATE_IDENTITY_VERSION)
        self.assertIn("ensemble:score_only:", identity["modelArm"])
        self.assertIn("task2_direct_score", identity["modelArm"])
        self.assertEqual(identity["weightsSha256"],
                         mci.sha256_canonical(identity["weights"]))
        core = {key: identity[key] for key in (
            "identityVersion", "modelArm", "candidateId",
            "candidateVersion", "ensembleKind", "ensembleVersion",
            "pipelineVersion", "leagueId", "pathModelVersion",
            "baselineComponentId", "componentIds", "componentManifestsSha256",
            "weightsSha256", "calibrationSha256", "scoringVersion",
            "scoringWeightsSha256", "scoringIdentitySha256",
            "fitInformationCutoff", "fitIdentitySha256", "fitLedgerSha256",
            "fitLedgerInputDigest", "fitCaseMembershipSha256",
            "fitOutcomeIdsSha256", "fitManifestSha256")}
        self.assertEqual(identity["artifactSha256"],
                         mci.sha256_canonical(core))
        self.assertEqual(identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                         mci.candidate_identity_digest(identity))
        normalized = mci.normalize_candidate_identity(identity)
        self.assertEqual(mci.canonical_json(normalized),
                         mci.canonical_json(identity))
        # Every semantic dimension changes the digest.
        variants = {
            "candidate_id": _rebuild_identity(
                identity, candidate_id="cand-other"),
            "candidate_version": _rebuild_identity(
                identity, candidate_version="v2"),
            "weights": _rebuild_identity(
                _build_identity(component_ids=("baseline", "c2")),
                weights={"baseline": 0.4, "c2": 0.6}),
            "fit_hash": _rebuild_identity(
                identity, fit_identity_sha256="e" * 64),
            "cutoff": _rebuild_identity(
                identity,
                fit_information_cutoff="2026-11-01T00:00:00+00:00"),
            "scoring_version": _rebuild_identity(
                identity, scoring_version="s2"),
            "scoring_weights": _rebuild_identity(
                identity, scoring_weights={"pts": 2.0}),
            "pipeline_version": _rebuild_identity(
                identity, pipeline_version="other-pipeline"),
        }
        digests = {identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]}
        for label, variant in variants.items():
            digest = variant[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
            self.assertNotIn(digest, digests, label)
            digests.add(digest)
        tampered = copy.deepcopy(identity)
        tampered[mci.CANDIDATE_IDENTITY_DIGEST_FIELD] = "0" * 64
        with self.assertRaisesRegex(ValueError, "disagrees"):
            mci.normalize_candidate_identity(tampered)
        tampered = copy.deepcopy(identity)
        tampered["weights"] = {"task2_direct_score": 0.9}
        with self.assertRaises(ValueError):
            mci.normalize_candidate_identity(tampered)
        tampered = copy.deepcopy(identity)
        tampered["unexpectedField"] = True
        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            mci.normalize_candidate_identity(tampered)
        missing_digest = copy.deepcopy(identity)
        del missing_digest[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
        with self.assertRaises(ValueError):
            mci.normalize_candidate_identity(missing_digest)
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            _build_identity(weights={"task2_direct_score": 0.5})
        with self.assertRaises(ValueError):
            _build_identity(component_manifests=[
                {"componentId": "task2_direct_score"}])
        compact = mci.compact_candidate_identity_reference(identity)
        self.assertTrue(compact["compactReference"])
        self.assertEqual(
            compact[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
            identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])

    # ------------------------------------------------------------------
    # 2. Exact matching identity: structurally matched but inactive
    def test_weekly_export_binding_exact_match_stays_inactive(self):
        identity = _build_identity()
        base, _fixture, manifest = self._weekly_for("match", identity)
        unmatched = _evaluate_weekly(manifest, base)
        self.assertTrue(unmatched["evaluated"])
        self.assertTrue(unmatched["passed"])
        self.assertIsNone(unmatched["candidateIdentityMatched"])
        self.assertEqual(unmatched["candidateIdentityStatus"],
                         "missing_expected_identity")
        self.assertFalse(unmatched["candidateIdentityEligibleForRelease"])
        self.assertFalse(unmatched["releaseEligible"])
        self.assertFalse(unmatched["fullEvidencePass"])
        self.assertFalse(unmatched["activationAllowed"])
        result = _evaluate_weekly(manifest, base, expected=identity)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertTrue(result["candidateIdentityMatched"])
        self.assertEqual(result["candidateIdentityStatus"], "matched")
        self.assertTrue(result["candidateIdentityEligibleForRelease"])
        self.assertEqual(result["candidateIdentityFitRelation"],
                         "same_fit_exact_identity")
        self.assertEqual(result["candidateIdentityMismatchFields"], [])
        self.assertFalse(result["candidateIdentityPriorFrozenFit"])
        binding = result["candidateIdentityBinding"]
        self.assertEqual(binding["expectedCandidateIdentitySha256"],
                         identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        self.assertEqual(binding["resolvedCandidateIdentitySha256"],
                         identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        self.assertTrue(binding["resolvedCandidateIdentityFreshResolution"])
        self.assertEqual(binding["resolvedCandidateIdentityErrors"], [])
        self.assertIn("weekly_gate.resolve_reference_manifest",
                      binding["resolvedCandidateIdentitySource"])
        # Positive structural fixture stays inactive: diagnostic arithmetic
        # never certifies full prospective evidence or release authority.
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["verifiedProspectiveEvidence"])
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticOnly"])
        self.assertFalse(result["releaseEligible"])

    # ------------------------------------------------------------------
    # 2b. Pending final control: an unfinalized decision stays unusable
    def test_pending_final_control_reports_pending_grade(self):
        identity = _build_identity()
        base = self._dir("pending")
        fixture = _write_weekly_fixture(
            base, scoring_version=identity["scoringVersion"],
            scoring_weights=identity["scoringWeights"],
            skip_appearance_games=("g2",))
        manifest = _weekly_manifest(fixture, identity)
        result = _evaluate_weekly(manifest, base, expected=identity)
        self.assertFalse(result["evaluated"])
        reasons = [
            reason for item in (result.get("rejected") or [])
            for reason in (item.get("reasons") or [])]
        self.assertIn("pending_or_blocked_grade", reasons)
        self.assertIn("pending_final", reasons)
        self.assertFalse(result["candidateIdentityMatched"])
        self.assertFalse(result["candidateIdentityEligibleForRelease"])
        self.assertFalse(result["releaseEligible"])
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["activationAllowed"])

    # ------------------------------------------------------------------
    # 3. Unbound export / manifest / row tampering is rejected
    def test_weekly_export_unbound_or_tampered_rejected(self):
        identity = _build_identity()
        base, _fixture, unbound = self._weekly_for(
            "unbound", identity, bind_export=False)
        result = _evaluate_weekly(unbound, base, expected=identity)
        self.assertFalse(result["candidateIdentityMatched"])
        self.assertEqual(result["candidateIdentityStatus"],
                         "unresolved_weekly_identity")
        self.assertFalse(result["candidateIdentityEligibleForRelease"])
        errors = result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"]
        self.assertIn("weekly_export_not_bound_to_candidate_identity", errors)
        # Manifest candidate header tamper: identity declares {"pts": 1.0}
        # scoring weights but the manifest candidate header claims {"pts": 2.0}.
        base, _fixture, header_tampered = self._weekly_for(
            "header", identity,
            candidate_overrides={"scoringWeights": {"pts": 2.0}})
        result = _evaluate_weekly(header_tampered, base, expected=identity)
        self.assertFalse(result["candidateIdentityMatched"])
        errors = result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"]
        self.assertIn("weekly_manifest_identity_scoringWeights_mismatch",
                      errors)
        # Export header carries a different hash for the same identity.
        base, _fixture, export_tampered = self._weekly_for(
            "export", identity,
            export_overrides={"weightsSha256": "f" * 64})
        result = _evaluate_weekly(export_tampered, base, expected=identity)
        self.assertEqual(result["candidateIdentityStatus"],
                         "unresolved_weekly_identity")
        errors = result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"]
        self.assertIn("weekly_export_identity_weightsSha256_mismatch", errors)
        # One row tampered with a different fit hash.
        base, _fixture, row_tampered = self._weekly_for(
            "row", identity, row_overrides={"fitIdentitySha256": "e" * 64})
        result = _evaluate_weekly(row_tampered, base, expected=identity)
        self.assertEqual(result["candidateIdentityStatus"],
                         "unresolved_weekly_identity")
        errors = result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"]
        self.assertTrue(any(
            "weekly_export_row_identity_fitIdentitySha256_mismatch" in item
            for item in errors), errors)
        # Reference manifest without candidateIdentity cannot bind.
        base, _fixture, no_identity = self._weekly_for(
            "no-identity", identity, include_identity_in_manifest=False)
        result = _evaluate_weekly(no_identity, base, expected=identity)
        self.assertFalse(result["candidateIdentityMatched"])
        self.assertTrue(result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"])
        self.assertFalse(result["candidateIdentityEligibleForRelease"])

    # ------------------------------------------------------------------
    # 4. Equal human-readable IDs with mismatched identity components
    def test_equal_labels_mismatched_identity_fields_ineligible(self):
        expected = _build_identity()
        two_expected = _build_identity(
            component_ids=("baseline", "c2"),
            weights={"baseline": 0.5, "c2": 0.5})

        def check(name, resolved, expected_identity, relation, fields,
                  *, fixture_scoring=None, prior=False):
            base, _fixture, manifest = self._weekly_for(
                name, resolved, fixture_scoring=fixture_scoring)
            result = _evaluate_weekly(
                manifest, base, expected=expected_identity)
            self.assertTrue(result["evaluated"], name)
            self.assertTrue(result["passed"], name)
            self.assertFalse(result["candidateIdentityMatched"], name)
            self.assertEqual(result["candidateIdentityStatus"], "mismatch",
                             name)
            self.assertFalse(result["candidateIdentityEligibleForRelease"],
                             name)
            self.assertEqual(result["candidateIdentityFitRelation"],
                             relation, name)
            self.assertEqual(result["candidateIdentityPriorFrozenFit"],
                             prior, name)
            self.assertFalse(result["releaseEligible"], name)
            self.assertFalse(result["activationAllowed"], name)
            for field in fields:
                self.assertIn(field,
                              result["candidateIdentityMismatchFields"],
                              f"{name}:{field}")
            binding = result["candidateIdentityBinding"]
            self.assertEqual(binding["resolvedCandidateIdentitySha256"],
                             resolved[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                             name)
            self.assertEqual(binding["expectedCandidateIdentitySha256"],
                             expected_identity[
                                 mci.CANDIDATE_IDENTITY_DIGEST_FIELD], name)
            return result

        # Same readable labels but a different weight vector.
        changed_weights = _rebuild_identity(
            two_expected, weights={"baseline": 0.4, "c2": 0.6})
        check("weights", changed_weights, two_expected,
              "alternate_arm_ineligible",
              ("weights", "weightsSha256", "artifactSha256",
               "candidateIdentitySha256"))
        # Same labels + weights but a different fit identity hash.
        check("fit-hash", _rebuild_identity(
            expected, fit_identity_sha256="e" * 64), expected,
            "different_fit_ineligible",
            ("fitIdentitySha256", "artifactSha256",
             "candidateIdentitySha256"))
        # Same labels, different candidateVersion.
        check("version", _rebuild_identity(
            expected, candidate_version="v2"), expected,
            "candidate_label_mismatch_ineligible",
            ("candidateVersion", "artifactSha256",
             "candidateIdentitySha256"))
        # Weekly evidence scored under a different scoring version.
        check("scoring-version", _rebuild_identity(
            expected, scoring_version="s2"), expected,
            "scoring_mismatch_ineligible",
            ("scoringVersion", "scoringIdentitySha256"),
            fixture_scoring={"scoring_version": "s2",
                             "scoring_weights": {"pts": 1.0}})
        # Different scoring weights under the same scoring version.
        check("scoring-weights", _rebuild_identity(
            expected, scoring_weights={"pts": 2.0}), expected,
            "scoring_mismatch_ineligible",
            ("scoringWeights", "scoringWeightsSha256",
             "scoringIdentitySha256"),
            fixture_scoring={"scoring_version": "s1",
                             "scoring_weights": {"pts": 2.0}})
        # Alternate arm / pipeline version.
        check("arm", _rebuild_identity(
            expected, pipeline_version="other-pipeline"), expected,
            "alternate_arm_ineligible",
            ("pipelineVersion", "modelArm", "artifactSha256",
             "candidateIdentitySha256"))
        # Genuine prior frozen fit: earlier fit cutoff + different fit hash.
        check("prior-fit", _rebuild_identity(
            expected, fit_identity_sha256="e" * 64,
            fit_information_cutoff="2026-11-01T00:00:00+00:00"), expected,
            "prior_frozen_fit_ineligible",
            ("fitInformationCutoff", "fitIdentitySha256", "artifactSha256",
             "candidateIdentitySha256"), prior=True)
        # Exact matching identity: structurally eligible, still inactive.
        base, _fixture, match_manifest = self._weekly_for("exact", expected)
        matched = _evaluate_weekly(match_manifest, base, expected=expected)
        self.assertTrue(matched["candidateIdentityMatched"])
        self.assertEqual(matched["candidateIdentityStatus"], "matched")
        self.assertTrue(matched["candidateIdentityEligibleForRelease"])
        self.assertFalse(matched["fullEvidencePass"])
        self.assertFalse(matched["activationAllowed"])

    # ------------------------------------------------------------------
    # 5. Fresh resolver identity vs caller labels / copied summary digest
    def test_fresh_resolver_identity_ignores_caller_labels_and_digest(self):
        expected = _build_identity()
        other = _build_identity(candidate_version="v2",
                                fit_identity_sha256="e" * 64)
        other_base, _f, other_manifest = self._weekly_for("other", other)
        match_base, _f, match_manifest = self._weekly_for("match", expected)
        other_summary = _evaluate_weekly(other_manifest, other_base)
        match_summary = _evaluate_weekly(match_manifest, match_base)
        # Caller labels / digests copied into the summary cannot override the
        # fresh resolution of the embedded manifest/export.
        forged = copy.deepcopy(other_summary)
        forged["resolvedCandidateIdentity"] = expected
        forged["candidateIdentity"] = expected
        forged["candidateVersion"] = expected["candidateVersion"]
        forged[mci.CANDIDATE_IDENTITY_DIGEST_FIELD] = expected[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
        forged["binding"] = copy.deepcopy(forged["binding"])
        forged["binding"]["candidateIdentitySha256"] = expected[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
        forged["binding"]["candidateVersion"] = expected["candidateVersion"]
        binding = mci.evaluate_weekly_candidate_binding(
            forged, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture")
        self.assertFalse(binding["candidateIdentityMatched"])
        self.assertEqual(binding["identityStatus"], "mismatch")
        self.assertEqual(binding["resolvedCandidateIdentitySha256"],
                         other[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        self.assertFalse(binding["identityEligibleForRelease"])
        # D04b validator seam: the fresh identity returned by the canonical
        # summary validator is authoritative over summary labels/digests.
        mismatch_via_validator = mci.evaluate_weekly_candidate_binding(
            match_summary, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture",
            summary_validation={
                "valid": True, "realFullPass": True,
                "resolvedCandidateIdentity": other,
                "resolvedCandidateIdentitySha256": other[
                    mci.CANDIDATE_IDENTITY_DIGEST_FIELD]})
        self.assertFalse(mismatch_via_validator["candidateIdentityMatched"])
        self.assertEqual(mismatch_via_validator["identityStatus"], "mismatch")
        self.assertIn("validate_weekly_gate_summary",
                      mismatch_via_validator[
                          "resolvedCandidateIdentitySource"])
        matched_via_validator = mci.evaluate_weekly_candidate_binding(
            other_summary, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture",
            summary_validation={
                "valid": True, "realFullPass": True,
                "resolvedCandidateIdentity": expected,
                "resolvedCandidateIdentitySha256": expected[
                    mci.CANDIDATE_IDENTITY_DIGEST_FIELD]})
        self.assertTrue(matched_via_validator["candidateIdentityMatched"])
        self.assertEqual(matched_via_validator["identityStatus"], "matched")
        # Validator identity with a mismatched declared digest is rejected.
        bad_digest = mci.evaluate_weekly_candidate_binding(
            match_summary, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture",
            summary_validation={
                "valid": True, "realFullPass": True,
                "resolvedCandidateIdentity": expected,
                "resolvedCandidateIdentitySha256": "0" * 64})
        self.assertFalse(bad_digest["candidateIdentityMatched"])
        self.assertEqual(bad_digest["identityStatus"],
                         "unresolved_weekly_identity")
        self.assertFalse(bad_digest["identityEligibleForRelease"])
        self.assertTrue(any("weekly_validator_identity_invalid" in err
                            for err in bad_digest[
                                "resolvedCandidateIdentityErrors"]))
        # Tampered manifest digest in the summary binding fails re-resolution.
        tampered_summary = copy.deepcopy(match_summary)
        tampered_summary["binding"]["manifestCanonicalSha256"] = "0" * 64
        tampered = mci.evaluate_weekly_candidate_binding(
            tampered_summary, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture")
        self.assertFalse(tampered["candidateIdentityMatched"])
        self.assertIn("weekly_summary_manifest_digest_mismatch",
                      tampered["resolvedCandidateIdentityErrors"])

    # ------------------------------------------------------------------
    # 6. Both activation evaluators accept/pass the expected identity
    def test_activation_evaluators_diagnostic_identity_fields(self):
        from .test_ml_release_gates_b05 import (
            _build_real_gate_dataset, _gate_cases_for_split)
        _c, _o, _s, split_manifest = _build_real_gate_dataset(
            development_weeks=8, development_outcomes=40,
            confirmation_outcomes=20, holdout_outcomes=20)
        dev = _gate_cases_for_split(split_manifest, "development")
        conf = _gate_cases_for_split(split_manifest, "confirmation")
        hold = _gate_cases_for_split(split_manifest, "untouched_holdout")
        expected = _build_identity()
        other = _build_identity(candidate_version="v2",
                                fit_identity_sha256="e" * 64)
        base, _f, manifest = self._weekly_for("expected", expected)
        weekly_match = _evaluate_weekly(manifest, base, expected=expected)
        base_other, _f2, manifest_other = self._weekly_for("other", other)
        weekly_mismatch = _evaluate_weekly(
            manifest_other, base_other, expected=expected)
        self.assertTrue(weekly_match["candidateIdentityMatched"])
        self.assertFalse(weekly_mismatch["candidateIdentityMatched"])
        weights = {"baseline": 0.0, "good": 1.0}

        def run_legacy(weekly, expected_identity=expected):
            return me.evaluate_activation_candidate(
                dev, conf, weights, component_ids=["baseline", "good"],
                baseline_component_id="baseline",
                evidence_kind="synthetic_fixture",
                untouched_holdout_cases=hold,
                best_single_fit_component="good",
                bootstrap_replicates=50, bootstrap_seed=20261220,
                split_manifest=split_manifest,
                weekly_lock_in_result=weekly,
                expected_candidate_identity=expected_identity)

        def run_a10b(weekly, expected_identity=expected):
            return a10b.evaluate_candidate_a10b(
                dev, conf, weights, component_ids=["baseline", "good"],
                baseline_component_id="baseline",
                evidence_kind="synthetic_fixture",
                untouched_holdout_cases=hold,
                best_single_fit_component="good",
                bootstrap_replicates=50, bootstrap_seed=20261220,
                split_manifest=split_manifest,
                weekly_lock_in_result=weekly,
                expected_candidate_identity=expected_identity)

        for label, runner in (("legacy", run_legacy), ("a10b", run_a10b)):
            matched = runner(weekly_match)
            self.assertEqual(matched["candidateIdentity"], expected, label)
            self.assertEqual(matched["candidateIdentitySha256"],
                             expected[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
            self.assertTrue(matched["weeklyCandidateIdentityMatched"], label)
            self.assertEqual(matched["weeklyCandidateIdentityStatus"],
                             "matched", label)
            self.assertTrue(
                matched["weeklyCandidateIdentityEligibleForRelease"], label)
            self.assertEqual(matched["weeklyCandidateIdentityFitRelation"],
                             "same_fit_exact_identity", label)
            self.assertFalse(matched["activationAllowed"], label)
            self.assertFalse(matched["savedWeeklyLockInGatePass"], label)
            self.assertFalse(matched["weeklyLockInFullEvidencePass"], label)
            self.assertEqual(matched["defaultModelUnchanged"], True, label)
            mismatched = runner(weekly_mismatch)
            self.assertFalse(
                mismatched["weeklyCandidateIdentityMatched"], label)
            self.assertEqual(mismatched["weeklyCandidateIdentityStatus"],
                             "mismatch", label)
            self.assertFalse(
                mismatched["weeklyCandidateIdentityEligibleForRelease"], label)
            self.assertEqual(
                mismatched["weeklyCandidateIdentityFitRelation"],
                "different_fit_ineligible", label)
            self.assertFalse(mismatched["activationAllowed"], label)
            self.assertIn("candidateVersion",
                          mismatched["weeklyCandidateIdentityMismatchFields"])
            missing = runner(weekly_match, expected_identity=None)
            self.assertFalse(
                missing["weeklyCandidateIdentityEligibleForRelease"], label)
            self.assertEqual(missing["weeklyCandidateIdentityStatus"],
                             "missing_expected_identity", label)
            self.assertIsNone(missing["weeklyCandidateIdentityMatched"], label)
            self.assertFalse(missing["activationAllowed"], label)

    # ------------------------------------------------------------------
    # 7. Real-evidence branch: prior-fit / mismatched identity blocks release
    def test_activation_evaluators_block_real_weekly_identity_mismatch(self):
        from .test_ml_release_gates_b05 import (
            _build_real_gate_dataset, _gate_cases_for_split,
            _provenance_with_grid)
        _c, _o, _s, split_manifest = _build_real_gate_dataset()
        dev = _gate_cases_for_split(split_manifest, "development")
        conf = _gate_cases_for_split(split_manifest, "confirmation")
        hold = _gate_cases_for_split(split_manifest, "untouched_holdout")
        expected = _build_identity()
        prior_fit = _rebuild_identity(
            expected, fit_identity_sha256="e" * 64,
            fit_information_cutoff="2026-11-01T00:00:00+00:00")
        weekly = {
            "evaluated": True, "pending": False, "passed": True,
            "partial": False, "fullEvidencePass": True,
            "verifiedProspectiveEvidence": True,
            "verificationRequired": True, "diagnosticOnly": False,
            "realEvidenceBound": True, "authoritativeEligible": True,
            "evidenceKind": "real",
            "gatePolicyVersion": me.GATE_POLICY_VERSION,
            "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
            "activationAllowed": False, "usableSavedEvents": 3,
        }
        verifier = lambda binding, context=None: {"verified": True}
        validation = {
            "valid": True, "bindingPresent": True, "realFullPass": True,
            "resolvedCandidateIdentity": prior_fit,
            "resolvedCandidateIdentitySha256": prior_fit[
                mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
        }
        weights = {"baseline": 0.0, "good": 1.0}
        with mock.patch.object(
                wg, "validate_weekly_gate_summary",
                lambda summary, **kwargs: dict(validation)):
            a10b_result = a10b.evaluate_candidate_a10b(
                dev, conf, weights, component_ids=["baseline", "good"],
                baseline_component_id="baseline", evidence_kind="real",
                source_verifier=verifier, untouched_holdout_cases=hold,
                best_single_fit_component="good",
                bootstrap_replicates=2000, bootstrap_seed=20261220,
                threshold_provenance_by_block=_provenance_with_grid(),
                split_manifest=split_manifest,
                weekly_lock_in_result=copy.deepcopy(weekly),
                expected_candidate_identity=expected)
            legacy_result = me.evaluate_activation_candidate(
                dev, conf, weights, component_ids=["baseline", "good"],
                baseline_component_id="baseline", evidence_kind="real",
                source_verifier=verifier, untouched_holdout_cases=hold,
                best_single_fit_component="good",
                bootstrap_replicates=2000, bootstrap_seed=20261220,
                split_manifest=split_manifest,
                weekly_lock_in_result=copy.deepcopy(weekly),
                expected_candidate_identity=expected)
        for label, result in (("a10b", a10b_result),
                              ("legacy", legacy_result)):
            self.assertEqual(
                result["activationStatus"],
                "experimental_ineligible_weekly_candidate_identity", label)
            self.assertFalse(result["activationAllowed"], label)
            self.assertFalse(result["savedWeeklyLockInGatePass"], label)
            self.assertFalse(result["weeklyLockInFullEvidencePass"], label)
            self.assertFalse(result["weeklyCandidateIdentityMatched"], label)
            self.assertFalse(
                result["weeklyCandidateIdentityEligibleForRelease"], label)
            self.assertEqual(result["weeklyCandidateIdentityStatus"],
                             "mismatch", label)
            self.assertEqual(result["weeklyCandidateIdentityFitRelation"],
                             "prior_frozen_fit_ineligible", label)
            self.assertTrue(
                result["weeklyCandidateIdentityPriorFrozenFit"], label)
            self.assertIn("fitInformationCutoff",
                          result["weeklyCandidateIdentityMismatchFields"],
                          label)
            self.assertEqual(result["candidateIdentitySha256"],
                             expected[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                             label)
            self.assertIn("ineligible",
                          result["activationReason"].lower(), label)

    # ------------------------------------------------------------------
    # 8. Trusted game-level workflows derive + pass the same identity
    def test_pipelines_derive_identity_and_bind_weekly_evidence(self):
        legacy_again = me.run_package_pipeline(
            copy.deepcopy(self.legacy_package), bootstrap_replicates=30,
            created_utc="2026-12-22T00:00:00Z")
        legacy_identity = legacy_again["candidateIdentity"]
        self.assertEqual(
            legacy_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
            self.legacy_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        self.assertEqual(legacy_again["candidateIdentitySha256"],
                         self.legacy_identity[
                             mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        # Legacy fit cutoffs are date-only inclusive values.  A weekly
        # manifest must use a timestamp cutoff, so weekly evidence for the
        # same labels/fit hash at the same-day timestamp is still ineligible
        # (exact identity comparison, never silently relaxed).
        legacy_other_ts = _rebuild_identity(
            legacy_identity, fit_identity_sha256="e" * 64,
            fit_information_cutoff=(
                legacy_identity["fitInformationCutoff"]
                + "T23:59:59.999999+00:00"))
        base = self._dir("legacy-mismatch")
        fixture = _write_weekly_fixture(
            base, scoring_version=legacy_identity["scoringVersion"],
            scoring_weights=legacy_identity["scoringWeights"])
        manifest = _weekly_manifest(fixture, legacy_other_ts)
        package = copy.deepcopy(self.legacy_package)
        package["_weeklyLockInBaseDir"] = str(base)
        out = self._dir("legacy-mismatch-meta")
        result = me.run_package_pipeline(
            package, bootstrap_replicates=30,
            created_utc="2026-12-22T00:00:00Z", metadata_output=out,
            weekly_lock_in_events=manifest)
        activation = result["activation"]
        self.assertFalse(activation["weeklyCandidateIdentityMatched"])
        self.assertEqual(activation["weeklyCandidateIdentityStatus"], "mismatch")
        self.assertFalse(
            activation["weeklyCandidateIdentityEligibleForRelease"])
        self.assertEqual(activation["weeklyCandidateIdentityFitRelation"],
                         "different_fit_ineligible")
        self.assertIn("fitInformationCutoff",
                      activation["weeklyCandidateIdentityMismatchFields"])
        self.assertFalse(activation["activationAllowed"])
        self.assertEqual(result["candidateIdentitySha256"],
                         legacy_identity[
                             mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        loaded = me.load_ensemble_metadata(
            out, expected_candidate_identity=legacy_identity)
        loaded_binding = loaded["weeklyCandidateIdentityBinding"]
        self.assertFalse(loaded_binding["candidateIdentityMatched"])
        self.assertEqual(loaded_binding["identityStatus"], "mismatch")
        a10b_again = a10b.run_package_pipeline(
            copy.deepcopy(self.a10b_package), bootstrap_replicates=20,
            created_utc="2026-12-22T00:00:00Z")
        a10b_identity = a10b_again["candidateIdentity"]
        self.assertEqual(
            a10b_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
            self.a10b_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        a10b_other = _rebuild_identity(
            a10b_identity, fit_identity_sha256="e" * 64)
        for label, identity, expect_match in (
                ("match", a10b_identity, True),
                ("mismatch", a10b_other, False)):
            base = self._dir(f"a10b-{label}")
            fixture = _write_weekly_fixture(
                base, scoring_version=identity["scoringVersion"],
                scoring_weights=identity["scoringWeights"])
            manifest = _weekly_manifest(fixture, identity)
            out = self._dir(f"a10b-{label}-meta")
            result = a10b.run_package_pipeline(
                copy.deepcopy(self.a10b_package),
                bootstrap_replicates=20,
                created_utc="2026-12-22T00:00:00Z", metadata_output=out,
                weekly_lock_in_events=manifest, base_dir=str(base))
            activation = result["activation"]
            self.assertEqual(activation["weeklyCandidateIdentityMatched"],
                             expect_match, f"a10b:{label}")
            self.assertEqual(activation["weeklyCandidateIdentityStatus"],
                             "matched" if expect_match else "mismatch",
                             f"a10b:{label}")
            self.assertEqual(
                activation["weeklyCandidateIdentityEligibleForRelease"],
                expect_match, f"a10b:{label}")
            self.assertFalse(activation["activationAllowed"],
                             f"a10b:{label}")
            self.assertFalse(activation["savedWeeklyLockInGatePass"])
            self.assertEqual(result["candidateIdentitySha256"],
                             a10b_identity[
                                 mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
            loaded = me.load_ensemble_metadata(
                out, expected_candidate_identity=a10b_identity)
            self.assertEqual(loaded["candidateIdentity"][
                mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                a10b_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
            self.assertIs(
                loaded["weeklyCandidateIdentityBinding"][
                    "candidateIdentityMatched"], expect_match)

    # ------------------------------------------------------------------
    # 9. Metadata persistence identity binding, tamper and legacy artifacts
    def test_metadata_identity_persistence_tamper_and_legacy_artifact(self):
        identity = self.a10b_identity
        payload_base = self.a10b_payload
        meta_dir_base = self.a10b_meta
        other = _rebuild_identity(identity, fit_identity_sha256="e" * 64)
        common = {
            "scoring_version": identity["scoringVersion"],
            "scoring_weights": identity["scoringWeights"],
            "component_ids": identity["componentIds"],
            "training_cutoff": identity["fitInformationCutoff"],
            "evidence_kind": "synthetic_fixture",
            "created_utc": "2026-12-22T00:00:00Z",
        }
        loaded = me.load_ensemble_metadata(
            meta_dir_base, expected_candidate_identity=identity)
        self.assertEqual(
            loaded["candidateIdentity"][
                mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
            identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        with self.assertRaisesRegex(
                ValueError, "disagrees with expected candidate identity"):
            me.load_ensemble_metadata(
                meta_dir_base, expected_candidate_identity=other)
        with self.assertRaisesRegex(ValueError, "identityVersion"):
            me.load_ensemble_metadata(
                meta_dir_base, expected_candidate_identity={"bad": 1})
        with self.assertRaisesRegex(
                ValueError, "disagrees with expected candidate identity"):
            me.save_ensemble_metadata(
                self._dir("save-other"), copy.deepcopy(payload_base),
                expected_candidate_identity=other, **common)
        saved = me.save_ensemble_metadata(
            self._dir("save-match"), copy.deepcopy(payload_base),
            expected_candidate_identity=identity, **common)
        self.assertIn("payload.json", saved["files"])
        base, _fixture, manifest_other = self._weekly_for(
            "meta-other", other)
        weekly_mismatch = _evaluate_weekly(
            manifest_other, base, expected=identity)
        self.assertFalse(weekly_mismatch["candidateIdentityMatched"])
        authority = copy.deepcopy(payload_base)
        authority["weeklyLockIn"] = copy.deepcopy(weekly_mismatch)
        authority["savedWeeklyLockInGatePass"] = True
        with self.assertRaisesRegex(
                ValueError, "weekly_candidate_identity_mismatch"):
            me.save_ensemble_metadata(
                self._dir("save-authority"), authority,
                expected_candidate_identity=identity, **common)
        diagnostic = copy.deepcopy(payload_base)
        diagnostic["weeklyLockIn"] = copy.deepcopy(weekly_mismatch)
        diagnostic["activationAllowed"] = False
        meta_dir = self._dir("save-diagnostic")
        me.save_ensemble_metadata(
            meta_dir, diagnostic, expected_candidate_identity=identity,
            **common)
        saved_payload = json.loads(
            (meta_dir / "payload.json").read_text(encoding="utf-8"))
        self.assertFalse(saved_payload["weeklyCandidateIdentityMatched"])
        self.assertEqual(saved_payload["weeklyCandidateIdentityStatus"],
                         "mismatch")
        self.assertFalse(
            saved_payload["weeklyCandidateIdentityEligibleForRelease"])
        self.assertFalse(saved_payload["activationAllowed"])
        self.assertFalse(saved_payload["savedWeeklyLockInGatePass"])
        self.assertFalse(saved_payload["weeklyLockInFullEvidencePass"])
        diagnostic_loaded = me.load_ensemble_metadata(
            meta_dir, expected_candidate_identity=identity)
        self.assertFalse(diagnostic_loaded[
            "weeklyCandidateIdentityBinding"]["candidateIdentityMatched"])
        self.assertFalse(diagnostic_loaded["payload"]["activationAllowed"])
        # Older artifacts without candidateIdentity stay readable unbound,
        # but cannot be loaded against an expected identity.
        old_payload = copy.deepcopy(payload_base)
        for key in list(old_payload):
            if key.startswith("weeklyCandidateIdentity") \
                    or key == "candidateIdentity":
                del old_payload[key]
        old_dir = self._dir("legacy-artifact")
        me.save_ensemble_metadata(old_dir, old_payload, **common)
        old_loaded = me.load_ensemble_metadata(old_dir)
        self.assertIsNone(old_loaded.get("candidateIdentity"))
        with self.assertRaisesRegex(
                ValueError, "lacks candidateIdentity required"):
            me.load_ensemble_metadata(
                old_dir, expected_candidate_identity=identity)
        # Tampered compact candidateIdentity digest fails load.
        tampered_payload = copy.deepcopy(payload_base)
        tampered_payload["candidateIdentity"][
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD] = "0" * 64
        tampered_dir = self._dir("tampered-digest")
        shutil.copytree(
            meta_dir_base, tampered_dir, dirs_exist_ok=True)
        _rewrite_artifact_payload(tampered_dir, tampered_payload)
        with self.assertRaisesRegex(
                ValueError, "metadata_candidate_identity_sha_mismatch"):
            me.load_ensemble_metadata(tampered_dir)
        # Tampering the weights fit identity also alters the D06 source
        # identity binding (weights artifact hash), so it is rejected at that
        # earlier integrity boundary before candidate identity reconstruction.
        tampered_fit = copy.deepcopy(payload_base)
        tampered_fit["weights"] = copy.deepcopy(tampered_fit["weights"])
        tampered_fit["weights"]["fitIdentity"] = {
            "fitIdentitySha256": "f" * 64}
        fit_dir = self._dir("tampered-fit")
        shutil.copytree(meta_dir_base, fit_dir, dirs_exist_ok=True)
        _rewrite_artifact_payload(fit_dir, tampered_fit)
        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            me.load_ensemble_metadata(fit_dir)


if __name__ == "__main__":
    unittest.main()
