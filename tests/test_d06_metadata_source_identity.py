"""D06 focused regression tests: ensemble metadata source identity authority.

These tests are synthetic/contract-only engineering evidence.  The positive
real-shaped package is built from the C02 scrubbed contract fixture with a
test-only independent verifier; it is not real prediction evidence and cannot
activate any candidate.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_evidence_kind as mek
from . import ml_replay as mr




def _authoritative_fit_manifest(*, cutoff, outcome_ids=(), date_range=None,
                                execution_timestamp="2026-12-20T00:00:00Z"):
    """Build an independently retained, authoritative consumer fit manifest."""
    cutoff_res = me.replay.resolve_cutoff(
        cutoff, label="D06 fit information cutoff")
    available = cutoff_res["latestAllowedInputAvailability"]
    return mr.make_consumer_fit_manifest(
        model_version=me.ENSEMBLE_VERSION,
        training_cutoff=cutoff,
        training_outcome_ids=list(outcome_ids),
        training_outcome_date_range=date_range,
        feature_version=me.mf.FEATURE_VERSION,
        preprocessing_version="ensemble_metadata_preprocessing_1",
        calibration_version="none",
        calibration_information_cutoff=None,
        execution_timestamp=execution_timestamp,
        inputs=[{
            "source": "official_box_publication",
            "revisionId": "d06-retained-fit-input-1",
            "availableAt": available,
            "evidenceQuality": "verified_publication",
        }],
        context="D06 authoritative metadata fixture")


def _rewrite_payload(artifact_dir, payload):
    """Rewrite payload.json and re-hash the artifact manifest legitimately."""
    artifact_dir = Path(artifact_dir)
    payload_path = artifact_dir / "payload.json"
    payload_bytes = mr.canonical_json(me.to_json_safe(payload)).encode("utf-8")
    payload_path.write_bytes(payload_bytes)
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


def _raw_metadata_artifact(artifact_dir, payload, *, cutoff="2026-04-30T00:00:00+00:00"):
    """Write a hash-valid legacy/unbound metadata artifact without a binding."""
    fit_manifest = payload.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        fit_manifest = _authoritative_fit_manifest(
            cutoff=cutoff, outcome_ids=[],
            execution_timestamp="2026-12-20T00:00:00Z")
    payload = copy.deepcopy(payload)
    payload.setdefault("fitManifest", fit_manifest)
    payload.setdefault("weightMetadataVersion", me.WEIGHT_METADATA_VERSION)
    payload.setdefault(
        "calibrationMetadataVersion", me.CALIBRATION_METADATA_VERSION)
    payload.setdefault("gatePolicyVersion", me.GATE_POLICY_VERSION)
    payload.setdefault("gateCriteriaSha256", me.FROZEN_GATE_CRITERIA_SHA256)
    payload.setdefault("rawPredictiveDrawsRetained", False)
    payload.setdefault("defaultModelUnchanged", True)
    payload.setdefault("activationAllowed", False)
    payload.setdefault("activationStatus", "experimental_not_activated")
    payload.setdefault("componentIds", ["baseline"])
    payload.setdefault("scoringVersion", "league-scoring-1")
    payload.setdefault("scoringWeights", {"pts": 1.0})
    mr.save_artifact(
        artifact_dir, me.to_json_safe(payload),
        candidate_id=me.METADATA_CANDIDATE_ID,
        candidate_version=me.ENSEMBLE_VERSION,
        training_cutoff=cutoff, fit_manifest=fit_manifest,
        source_versions={
            "evidenceKind": str(payload.get("evidenceKind") or "real")},
        scoring_version=str(payload["scoringVersion"]), arrays=None)


class D06MetadataSourceIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .test_ml_ensemble_evidence import build_real_contract_package
        from .test_ml_evidence_kind_c02 import _scrub_fixture_markers

        def pipeline_verifier(binding, context=None):
            return {"verified": True, "sourceId": "d06-pipeline-source-1"}

        package = _scrub_fixture_markers(build_real_contract_package())
        result = a10b.run_package_pipeline(
            package, bootstrap_replicates=2000,
            source_verifier=pipeline_verifier,
            created_utc="2026-12-22T00:00:00Z")
        payload = copy.deepcopy(result["metadataPayload"])
        # Pending weekly Lock-In metadata is owned by D04b/D04c; strip its
        # diagnostic status blocks so this test isolates D06 source identity.
        payload.pop("weeklyLockIn", None)
        payload.pop("gateReport", None)
        if isinstance(payload.get("calibration"), dict):
            payload["calibration"].pop("weeklyLockIn", None)
        assert mek.collect_evidence_markers(payload) == [], (
            mek.collect_evidence_markers(payload))
        cls.base_payload = payload
        cls.pipeline_result = result
        cls.scoring_weights = copy.deepcopy(
            payload["validation"]["scoringWeights"])
        cls.scoring_version = payload["validation"]["scoringVersion"]
        cls.component_ids = list(payload["validation"]["componentIds"])
        cls.fit_cutoff = payload["weights"]["fitInformationCutoff"]
        final_fit = cls.base_payload["weights"].get("finalFit") or {}
        date_range = None
        if final_fit.get("fitTargetDateMin") and final_fit.get(
                "fitTargetDateMax"):
            date_range = {
                "from": final_fit["fitTargetDateMin"],
                "to": final_fit["fitTargetDateMax"],
            }
        cls.base_payload["fitManifest"] = _authoritative_fit_manifest(
            cutoff=cls.fit_cutoff,
            outcome_ids=cls.base_payload["weights"].get(
                "trainingOutcomeIds") or [],
            date_range=date_range)
        cls.created = "2026-12-22T00:00:00Z"
        cls.source_versions = {
            "ensemble": me.ENSEMBLE_VERSION,
            "weightMetadata": me.WEIGHT_METADATA_VERSION,
            "calibrationMetadata": me.CALIBRATION_METADATA_VERSION,
            "inputContract": me.ENSEMBLE_INPUT_CONTRACT_VERSION,
            "featureVersion": me.mf.FEATURE_VERSION,
            "replayVersion": mr.REPLAY_VERSION,
            "originVersion": me.replay.ORIGIN_VERSION,
            "evidenceKind": "real",
        }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(
            prefix="d06-test-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _expected_facts(self):
        payload = self.base_payload
        validation = payload["validation"]
        case_manifest = validation["caseManifest"]
        split_summary = validation["splitManifest"]
        identity = payload["identity"]
        weights = payload["weights"]
        calibration = payload["calibration"]
        normalized_weights = {
            str(key): float(value)
            for key, value in sorted(self.scoring_weights.items())}
        return {
            "scoringVersion": str(self.scoring_version),
            "scoringWeightsSha256": mr.canonical_sha256(normalized_weights),
            "componentIds": [str(cid) for cid in self.component_ids],
            "identitySha256": identity.get("identitySha256"),
            "caseManifestSha256": case_manifest.get("manifestSha256"),
            "splitManifestSha256": split_summary.get("manifestSha256"),
            "trainingCutoff": me.replay.resolve_cutoff(
                self.fit_cutoff)["value"],
            "weightsFitManifestSha256": mr.canonical_sha256(
                weights["fitManifest"]),
            "weightsFitLedgerSha256": weights["fitLedgerSha256"],
            "calibrationFitManifestSha256": mr.canonical_sha256(
                calibration["fitManifest"]),
            "calibrationFitLedgerSha256": calibration["fitLedgerSha256"],
            "source": payload["source"],
            "sourceVersions": copy.deepcopy(self.source_versions),
        }

    def _retained_verifier(self, expected=None, calls=None):
        expected = expected or self._expected_facts()
        calls = calls if calls is not None else []

        def verifier(binding, context=None):
            calls.append((copy.deepcopy(binding), context))
            if binding.get("scope") != me.METADATA_SOURCE_IDENTITY_SCOPE:
                return {"verified": False, "errors": ["wrong_scope"],
                        "reason": "verifier invoked for a non-metadata scope"}
            identity = binding.get("sourceIdentity") or {}
            schema = identity.get("schema") or {}
            cases = identity.get("cases") or {}
            fit = identity.get("fit") or {}
            export = identity.get("export") or {}
            weights = fit.get("weights") or {}
            calibration = fit.get("calibration") or {}
            checks = {
                "scoringVersion":
                    schema.get("scoringVersion")
                    == expected["scoringVersion"],
                "scoringWeightsSha256":
                    schema.get("scoringWeightsSha256")
                    == expected["scoringWeightsSha256"],
                "componentIds":
                    list(schema.get("componentIds") or [])
                    == expected["componentIds"],
                "identitySha256":
                    cases.get("identitySha256")
                    == expected["identitySha256"],
                "caseManifestSha256":
                    cases.get("caseManifestSha256")
                    == expected["caseManifestSha256"],
                "splitManifestSha256":
                    cases.get("splitManifestSha256")
                    == expected["splitManifestSha256"],
                "trainingCutoff":
                    fit.get("trainingCutoff")
                    == expected["trainingCutoff"],
                "weightsFitManifestSha256":
                    weights.get("fitManifestSha256")
                    == expected["weightsFitManifestSha256"],
                "weightsFitLedgerSha256":
                    weights.get("fitLedgerSha256")
                    == expected["weightsFitLedgerSha256"],
                "calibrationFitManifestSha256":
                    calibration.get("fitManifestSha256")
                    == expected["calibrationFitManifestSha256"],
                "calibrationFitLedgerSha256":
                    calibration.get("fitLedgerSha256")
                    == expected["calibrationFitLedgerSha256"],
                "source": export.get("source") == expected["source"],
                "sourceVersions":
                    export.get("sourceVersions")
                    == expected["sourceVersions"],
                "evidenceKind": export.get("evidenceKind") == "real",
            }
            failed = sorted(key for key, passed in checks.items() if not passed)
            if failed:
                return {
                    "verified": False,
                    "errors": ["retained_source_mismatch"],
                    "reason": "binding disagrees with retained package/fit "
                              f"source: {failed}",
                }
            return {
                "verified": True,
                "sourceId": "d06-retained-package-source-1",
                "scope": me.METADATA_SOURCE_IDENTITY_SCOPE,
                "bindingSha256": identity.get("bindingSha256"),
            }
        return verifier, calls

    def _save_positive(self, name="meta", *, verifier=None,
                       payload=None, expected_source_identity=None):
        path = self.tmp / name
        return me.save_ensemble_metadata(
            path, copy.deepcopy(payload or self.base_payload),
            scoring_version=self.scoring_version,
            scoring_weights=self.scoring_weights,
            component_ids=self.component_ids,
            training_cutoff=self.fit_cutoff,
            evidence_kind="real", created_utc=self.created,
            source_verifier=verifier or self._retained_verifier()[0],
            expected_source_identity=expected_source_identity), path

    def test_two_flag_self_assertion_rejected_on_save_and_old_load(self):
        weights = {"pts": 1.0}
        payload = {
            "evidenceKind": "real",
            "evidenceDisposition": {
                "authoritativeEligible": True,
                "sourceIdentityVerified": True,
            },
            "activationAllowed": False,
        }
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.save_ensemble_metadata(
                self.tmp / "self-asserted", payload,
                scoring_version="league-scoring-1",
                scoring_weights=weights, component_ids=["baseline"],
                training_cutoff="2026-04-30",
                evidence_kind="real", created_utc=self.created)
        # An old hash-valid artifact with the same two-flag self-assertion is
        # never promoted on load: authoritative access is rejected, and the
        # default load also rejects the persisted authority claim.
        legacy = self.tmp / "legacy-two-flag"
        _raw_metadata_artifact(legacy, payload)
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(
                legacy, require_authoritative=True)
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(legacy)

    def test_positive_fixture_save_load_requires_current_verifier(self):
        calls = []
        _manifest, path = self._save_positive(
            "positive", verifier=self._retained_verifier(calls=calls)[0])
        self.assertEqual(calls[0][1], "ensemble metadata save")
        saved = json.loads((path / "payload.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["evidenceKind"], "real")
        self.assertTrue(saved["authoritativeEligible"])
        self.assertTrue(saved["realEvidenceBound"])
        self.assertTrue(saved["sourceIdentityVerified"])
        self.assertEqual(saved["blockerCodes"], [])
        self.assertTrue(
            saved["evidenceDisposition"]["sourceVerification"]["verified"])
        self.assertEqual(
            saved["evidenceDisposition"]["sourceVerification"]["sourceId"],
            "d06-retained-package-source-1")
        record = saved["sourceIdentity"]
        self.assertEqual(
            record["contractVersion"], me.METADATA_SOURCE_IDENTITY_VERSION)
        self.assertEqual(record["scope"], me.METADATA_SOURCE_IDENTITY_SCOPE)
        for section in ("schema", "cases", "fit", "export"):
            self.assertIn(section, record)
        self.assertEqual(len(record["bindingSha256"]), 64)
        # Positive load with the independent verifier.
        load_calls = []
        loaded = me.load_ensemble_metadata(
            path, require_authoritative=True,
            source_verifier=self._retained_verifier(calls=load_calls)[0])
        self.assertEqual(load_calls[0][1], "ensemble metadata load")
        self.assertTrue(loaded["payload"]["authoritativeEligible"])
        self.assertTrue(loaded["payload"]["realEvidenceBound"])
        self.assertTrue(loaded["payload"]["sourceIdentityVerified"])
        self.assertEqual(loaded["payload"]["blockerCodes"], [])
        self.assertTrue(loaded["sourceIdentityVerified"])
        self.assertTrue(loaded["authoritativeEligible"])
        self.assertTrue(loaded["realEvidenceBound"])
        full = loaded["sourceIdentity"]
        for section in ("schema", "cases", "fit", "export"):
            self.assertEqual(full[section], record[section])
        self.assertEqual(full["bindingSha256"], record["bindingSha256"])
        # Reload without any verifier: saved verification flags are not proof.
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(path)
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(
                path, require_authoritative=True)
        # A refusing verifier and a raising verifier both fail closed.
        def refusing(binding, context=None):
            return {"verified": False, "errors": ["retained_source_refused"],
                    "reason": "retained source rejected"}

        with self.assertRaisesRegex(ValueError, "retained_source_refused"):
            me.load_ensemble_metadata(
                path, require_authoritative=True, source_verifier=refusing)
        with self.assertRaisesRegex(ValueError, "retained_source_refused"):
            me.load_ensemble_metadata(path, source_verifier=refusing)

        def raising(binding, context=None):
            raise RuntimeError("source store unavailable")

        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_ERROR_CODE):
            me.load_ensemble_metadata(
                path, require_authoritative=True, source_verifier=raising)

    def test_wrong_verifier_scope_and_expected_identity_rejected(self):
        # Verifier echoing a different scope cannot qualify metadata.
        def wrong_scope(binding, context=None):
            return {"verified": True, "scope": "other_candidate_metadata",
                    "sourceId": "d06-wrong-scope"}

        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            self._save_positive("wrong-returned-scope", verifier=wrong_scope)

        def wrong_binding(binding, context=None):
            return {"verified": True, "bindingSha256": "0" * 64,
                    "scope": me.METADATA_SOURCE_IDENTITY_SCOPE}

        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            self._save_positive("wrong-binding-digest",
                                verifier=wrong_binding)

        _, path = self._save_positive("scope-target")
        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            me.load_ensemble_metadata(
                path, require_authoritative=True,
                source_verifier=wrong_scope)
        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            me.load_ensemble_metadata(
                path, require_authoritative=True,
                source_verifier=self._retained_verifier()[0],
                expected_source_identity={
                    "candidateId": "different_candidate"})
        # Verifier that resolves a different candidate/scoring scope refuses.
        def wrong_candidate_verifier(binding, context=None):
            identity = binding.get("sourceIdentity") or {}
            if identity.get("candidateId") != "another_candidate":
                return {"verified": False,
                        "errors": ["wrong_candidate_scope"],
                        "reason": "verifier only accepts another candidate"}
            return {"verified": True}

        with self.assertRaisesRegex(ValueError, "wrong_candidate_scope"):
            self._save_positive(
                "wrong-candidate", verifier=wrong_candidate_verifier)
        with self.assertRaisesRegex(ValueError, "wrong_candidate_scope"):
            me.load_ensemble_metadata(
                path, require_authoritative=True,
                source_verifier=wrong_candidate_verifier)

    def test_tampered_case_fit_export_source_rejected(self):
        _, original = self._save_positive("tamper-base")
        verifier = self._retained_verifier()[0]

        def assert_tamper(name, mutate):
            artifact = self.tmp / f"tamper-{name}"
            import shutil
            shutil.copytree(original, artifact)
            payload = json.loads(
                (artifact / "payload.json").read_text(encoding="utf-8"))
            mutate(payload)
            _rewrite_payload(artifact, payload)
            with self.subTest(tamper=name):
                with self.assertRaisesRegex(
                        ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
                    me.load_ensemble_metadata(
                        artifact, require_authoritative=True,
                        source_verifier=verifier)
                # Diagnostic access without authority still rejects the
                # tampered source identity binding.
                with self.assertRaisesRegex(
                        ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
                    me.load_ensemble_metadata(artifact)

        assert_tamper(
            "case",
            lambda p: p["validation"]["caseManifest"].update(
                {"casesSha256": "0" * 64}))
        assert_tamper(
            "fit",
            lambda p: p["weights"]["fitLedger"].update(
                {"consumedInputDigest": "0" * 64}))
        assert_tamper(
            "fit-artifact-link",
            lambda p: p["weights"].update({"fitLedgerSha256": "0" * 64}))
        assert_tamper(
            "export",
            lambda p: p.update({
                "source": {
                    "packageSource": "tampered_package_source",
                    "packageSha256": "0" * 64}}))
        assert_tamper(
            "identity-record",
            lambda p: p["sourceIdentity"]["schema"].update(
                {"scoringVersion": "tampered-scoring"}))
        assert_tamper(
            "identity-binding",
            lambda p: p["sourceIdentity"].update(
                {"bindingSha256": "0" * 64}))

    def test_fixtures_marked_real_rejected_even_with_verifier(self):
        always_verified = lambda binding, context=None: {
            "verified": True, "sourceId": "d06-always-verified"}
        marked = copy.deepcopy(self.base_payload)
        marked["contractFixtureOnly"] = True
        with self.assertRaisesRegex(
                ValueError, "synthetic_real_evidence_conflict"):
            self._save_positive(
                "fixture-marked", payload=marked,
                verifier=always_verified)
        marked_source = copy.deepcopy(self.base_payload)
        marked_source["provenance"]["source"] = "synthetic_fixture_builder"
        with self.assertRaisesRegex(
                ValueError, "synthetic_real_evidence_conflict"):
            self._save_positive(
                "fixture-source", payload=marked_source,
                verifier=always_verified)
        legacy = self.tmp / "legacy-fixture-real"
        _raw_metadata_artifact(legacy, {
            "evidenceKind": "real",
            "contractFixtureOnly": True,
            "syntheticOnly": True,
            "activationAllowed": False,
            "evidenceDisposition": {"fixtureOnly": True},
        })
        with self.assertRaisesRegex(
                ValueError, "synthetic_real_evidence_conflict"):
            me.load_ensemble_metadata(
                legacy, require_authoritative=True,
                source_verifier=always_verified)
        with self.assertRaisesRegex(
                ValueError, "synthetic_real_evidence_conflict"):
            me.load_ensemble_metadata(
                legacy, source_verifier=always_verified)

    def test_diagnostic_readability_old_unbound_downgrade_and_resave(self):
        # Completed diagnostic fixture metadata remains readable without any
        # verification capability.
        diagnostic_path = self.tmp / "diagnostic"
        diagnostic_payload = {
            "weights": {"weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
                        "evidenceKind": "synthetic_fixture",
                        "weights": {"baseline": 1.0}},
            "calibration": {
                "calibrationMetadataVersion": me.CALIBRATION_METADATA_VERSION,
                "rawPredictiveDrawsRetained": False,
            },
            "activationStatus": "experimental_not_activated",
            "activationAllowed": False,
        }
        me.save_ensemble_metadata(
            diagnostic_path, diagnostic_payload,
            scoring_version="league-scoring-1",
            scoring_weights={"pts": 1.0}, component_ids=["baseline"],
            training_cutoff="2026-04-30",
            evidence_kind="synthetic_fixture", created_utc=self.created)
        diagnostic = me.load_ensemble_metadata(diagnostic_path)
        self.assertEqual(
            diagnostic["payload"]["evidenceKind"], "synthetic_fixture")
        self.assertFalse(diagnostic["payload"]["activationAllowed"])
        self.assertFalse(diagnostic["payload"]["authoritativeEligible"])
        self.assertFalse(diagnostic["payload"]["sourceIdentityVerified"])
        self.assertIn("sourceIdentity", diagnostic["payload"])
        cli = me.cli_command(SimpleNamespace(
            action="ml", ml_action="ensemble-validate-metadata",
            artifact=diagnostic_path))
        self.assertEqual(cli["evidenceKind"], "synthetic_fixture")
        self.assertFalse(cli["sourceIdentityVerified"])
        self.assertEqual(len(cli["sourceIdentityBindingSha256"]), 64)
        # Old unbound real metadata that makes no authority claim is readable
        # only as an explicit diagnostic downgrade.
        old_diagnostic = self.tmp / "old-unbound-diagnostic"
        _raw_metadata_artifact(old_diagnostic, {
            "evidenceKind": "real",
            "activationAllowed": False,
            "authoritativeEligible": False,
            "realEvidenceBound": False,
            "sourceIdentityVerified": False,
            "evidenceDisposition": {
                "authoritativeEligible": False,
                "sourceIdentityVerified": False,
            },
        })
        downgraded = me.load_ensemble_metadata(old_diagnostic)
        self.assertEqual(
            downgraded["payload"]["evidenceKind"], "unverified_real_claim")
        self.assertFalse(downgraded["payload"]["authoritativeEligible"])
        self.assertFalse(downgraded["payload"]["realEvidenceBound"])
        self.assertFalse(downgraded["payload"]["sourceIdentityVerified"])
        self.assertTrue(downgraded["payload"]["diagnosticOnly"])
        self.assertFalse(downgraded["payload"]["activationAllowed"])
        self.assertIn(
            mek.UNVERIFIED_SOURCE_IDENTITY_CODE,
            downgraded["payload"]["blockerCodes"])
        # Even a permissive verifier cannot promote an old unbound artifact.
        still_diagnostic = me.load_ensemble_metadata(
            old_diagnostic,
            source_verifier=lambda binding, context=None: {
                "verified": True, "sourceId": "d06-diagnostic-control"})
        self.assertEqual(
            still_diagnostic["payload"]["evidenceKind"],
            "unverified_real_claim")
        self.assertFalse(still_diagnostic["payload"]["activationAllowed"])
        self.assertFalse(still_diagnostic["sourceIdentityVerified"])
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(
                old_diagnostic, require_authoritative=True)
        # Re-saving a previous verified artifact after clearing its authority
        # flags does not preserve the stored verdicts: no verifier still
        # rejects, and a current positive verifier recomputes them.
        _, positive = self._save_positive("resave-source")
        cleared = json.loads(
            (positive / "payload.json").read_text(encoding="utf-8"))
        cleared.pop("sourceIdentity", None)
        for key in ("authoritativeEligible", "realEvidenceBound",
                    "sourceIdentityVerified"):
            cleared[key] = False
            if isinstance(cleared.get("evidenceDisposition"), dict):
                cleared["evidenceDisposition"][key] = False
        if isinstance(cleared.get("evidenceDisposition"), dict):
            cleared["evidenceDisposition"]["sourceVerification"] = {
                "verified": True, "verifier": "stale_claim",
                "sourceId": "stale-source", "errors": [], "reason": None}
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.save_ensemble_metadata(
                self.tmp / "resave-no-verifier", cleared,
                scoring_version=self.scoring_version,
                scoring_weights=self.scoring_weights,
                component_ids=self.component_ids,
                training_cutoff=self.fit_cutoff, evidence_kind="real",
                created_utc=self.created)
        manifest, resaved = self._save_positive(
            "resave-verified", payload=cleared)
        self.assertTrue(manifest["files"]["payload.json"])
        resaved_payload = json.loads(
            (resaved / "payload.json").read_text(encoding="utf-8"))
        self.assertTrue(resaved_payload["authoritativeEligible"])
        self.assertTrue(resaved_payload["sourceIdentityVerified"])
        self.assertEqual(
            resaved_payload["evidenceDisposition"]["sourceVerification"]
            ["sourceId"], "d06-retained-package-source-1")

    def test_a10b_producer_handoff_carries_verifier_and_binding(self):
        from . import ml_ensemble_evidence as mee
        dummy_verifier = lambda binding, context=None: {
            "verified": True, "sourceId": "d06-handoff-verifier"}
        captured = {}
        original_save = me.save_ensemble_metadata

        def spy_save(*args, **kwargs):
            captured.update(kwargs)
            return original_save(*args, **kwargs)

        output = self.tmp / "handoff-meta"
        package = mee.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        with mock.patch.object(me, "save_ensemble_metadata",
                               side_effect=spy_save):
            result = a10b.run_package_pipeline(
                package, bootstrap_replicates=20,
                metadata_output=output,
                source_verifier=dummy_verifier,
                created_utc="2026-12-22T00:00:00Z")
        self.assertIs(captured.get("source_verifier"), dummy_verifier)
        self.assertEqual(captured.get("validation_mode"), "production")
        self.assertEqual(
            result["metadataManifest"]["manifestSha256"],
            json.loads((output / "artifact_manifest.json").read_text(
                encoding="utf-8"))["manifestSha256"])
        saved = json.loads(
            (output / "payload.json").read_text(encoding="utf-8"))
        record = saved["sourceIdentity"]
        self.assertEqual(
            record["contractVersion"], me.METADATA_SOURCE_IDENTITY_VERSION)
        for key in ("schemaSha256", "casesSha256", "fitSha256",
                    "exportSha256", "bindingSha256"):
            self.assertEqual(len(record[key]), 64)
        loaded = me.load_ensemble_metadata(output)
        self.assertFalse(loaded["payload"]["authoritativeEligible"])
        self.assertFalse(loaded["payload"]["sourceIdentityVerified"])
        full = loaded["sourceIdentity"]
        self.assertIn("cases", full)
        self.assertIn("fit", full)
        self.assertIn("export", full)
        self.assertEqual(
            mr.canonical_sha256(full["cases"]), record["casesSha256"])
        self.assertEqual(
            full["bindingSha256"], record["bindingSha256"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
