"""D04b acceptance tests: recompute the weekly release verdict from evidence.

All source stores, manifests and forecast exports are synthetic temporary
contract fixtures built with the C04 canonical event fixture helpers.  The
resolver seam is substituted only to isolate post-resolution producer and
verifier logic where genuine C03/C05/C09 evidence is unavailable.  No test
establishes real predictive evidence or activates a candidate.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_ensemble_evidence as mee
from . import ml_candidate_identity as mci
from . import weekly_gate as wg
from .test_c04_weekly_gate_binding import make_fixture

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


if __name__ == "__main__":
    unittest.main()
