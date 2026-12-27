"""C02 acceptance tests: reject explicitly fixture-marked data as real evidence.

All real-format packages here are synthetic contract fixtures only.  They run
structural checks exclusively in the explicit non-authoritative
``contract_fixture`` validation mode; production real mode must reject them
with an explicit conflict reason.  No test asserts real-fit success or
activation from fixture provenance.
"""
from __future__ import annotations

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_ensemble_evidence as ev
from . import ml_ensemble_fit_ledger as mfl
from . import ml_evidence_kind as mek
from . import ml_features as mf
from . import ml_replay as mr
from . import replay_origin as replay
from .test_ml_ensemble_evidence import (
    _rehash_manifest_row_and_case_manifest, build_real_contract_package)

CONFLICT = "synthetic_real_evidence_conflict"


def _fictional_weekly_events():
    """The C04 audit fictional three-event fixture (contract fixture only)."""
    digest = "a" * 64
    rows = (
        ("li-w8", 8, 25.0, 20.0, 0.8, 0.5),
        ("li-w9", 9, 20.0, 20.0, 0.1, 0.5),
        ("li-w10", 10, 18.0, 15.5, 0.75, 0.4),
    )
    events = []
    for i, (decision_id, week, actual, beat, prob, base_prob) in enumerate(rows):
        events.append({
            "decisionId": decision_id,
            "evidenceKind": "real",
            "evidenceType": "saved_lock_in_decision",
            "verificationStatus": "independently_verified",
            "evidenceClass": "independently_verified_contemporaneous",
            "authoritativeVerified": True,
            "prospectiveEligible": True,
            "authoritativeProspectiveEligible": True,
            "prospectiveBlockers": [],
            "excludedFromEvidence": False,
            "source": "trusted_retained_provider_artifact",
            "sourceEvidenceId": f"provider-record-{i}-{digest[:8]}",
            "contentSha256": digest,
            "payloadHash": digest,
            "verificationMethod": "trusted_retained_provider_artifact_sha256",
            "decisionAt": "2026-12-19T18:00:00+00:00",
            "observedAt": "2026-12-19T18:00:05+00:00",
            "deadline": "2026-12-20T13:00:00+00:00",
            "syntheticOnly": False,
            "notRealEvidence": False,
            "season": "2026", "week": week,
            "periodVerified": True, "weekAssignmentVerified": True,
            "groupKey": f"group-{i}",
            "savedEligibleGameIds": [f"g{i}a", f"g{i}b"],
            "gradedGameIds": [f"g{i}a", f"g{i}b"],
            "gameSetVerified": True,
            "scoreToBeat": beat,
            "actualWeeklyBest": actual,
            "verifiedFinal": True, "gradeStatus": "graded",
            "gradingEvidence": {
                "finalVerified": True, "completionVerified": True,
                "gradeStatus": "graded",
                "resultRevisionId": f"grade-rev-{i}"},
            "resultRevisionId": f"grade-rev-{i}",
            "pBeatsScoreIfPlaysSelectedGames": prob,
            "baselinePBeatsScoreIfPlaysSelectedGames": base_prob,
            "pathModelVersion": "weekly-lockin-independent-2",
        })
    return events


def _marker_positive(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().casefold() not in (
            "", "false", "0", "no", "none", "null", "off")
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, dict):
        return any(_marker_positive(item) for item in value.values())
    if isinstance(value, list):
        return any(_marker_positive(item) for item in value)
    return bool(value)


_SCRUB_MARKER_KEYS = {
    "syntheticonly", "notrealevidence", "contractfixtureonly",
    "contractfixture", "fixtureonly", "diagnosticonly", "synthetic",
    "fixture", "syntheticfixture", "syntheticfixtureonly",
}
_SCRUB_NORMATIVE_SEGMENTS = (
    ".predeclaration", ".splits", ".membershipDeclaration",
    ".correctedSplits", ".developmentExtension", ".rollingFolds",
)


_SCRUB_IDENTITY_KEYS = {
    "source", "sourcename", "sourcekind", "sourcetype", "sourceid",
    "provider", "providerkind", "producer", "producerkind", "builder",
    "generator", "datasource", "datasetsource", "revisionsource",
    "fittype", "componentversion", "modelversion", "candidateversion",
    "bundleversion", "version", "fixtureversion", "exportkind",
}


def _scrub_text(value):
    text = re.sub(r"synthetic", "recorded", value, flags=re.IGNORECASE)
    text = re.sub(r"fixture", "observed", text, flags=re.IGNORECASE)
    return text


def _scrub_fixture_markers(value, path="package"):
    """Return a deep copy with positive explicit fixture markers removed.

    Explicit false booleans and normative manifest governance fields are
    preserved so manifest hashes remain consistent.  Only identity/version
    strings are rewritten; unrelated values such as team labels are preserved.
    """
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            norm = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
            norm = "".join(ch for ch in norm.casefold() if ch.isalnum())
            child_path = f"{path}.{key}"
            if path in ("package.splitManifest", "package.caseManifest"):
                # Do not mutate manifest content; marker placement tests reject
                # before hash validation and structural tests reuse manifests.
                cleaned[key] = copy.deepcopy(item)
                continue
            normative = norm in (
                "diagnosticonly", "retrospectivedevelopmentdiagnosticonly",
                "diagnosticsubset") and any(
                    segment in path for segment in _SCRUB_NORMATIVE_SEGMENTS)
            looks_marker = (
                norm in _SCRUB_MARKER_KEYS or "fixture" in norm
                or "synthetic" in norm)
            if looks_marker and not normative and _marker_positive(item):
                continue
            if isinstance(item, str) and (
                    norm in _SCRUB_IDENTITY_KEYS
                    or "sourceversions" in path
                    or "fallbackmetadata" in path
                    or "predictionoutcome" in path and norm in ("source", "version", "candidateversion")):
                cleaned[key] = _scrub_text(item)
                continue
            cleaned[key] = _scrub_fixture_markers(item, child_path)
        return cleaned
    if isinstance(value, list):
        return [_scrub_fixture_markers(item, f"{path}[]") for item in value]
    return value


def _marker_names(document):
    disposition = mek.inspect_evidence(document)
    return set(disposition["markerNames"])


class C02EvidenceKindClassifierTests(unittest.TestCase):
    def test_audit_probe_build_real_contract_package_is_rejected_in_real_mode(self):
        package = build_real_contract_package()
        disposition = mek.inspect_evidence(
            package, requested_evidence_kind="real")
        self.assertEqual(disposition["evidenceKind"], "contract_fixture")
        self.assertTrue(disposition["syntheticOnly"])
        self.assertTrue(disposition["fixtureOnly"])
        self.assertTrue(disposition["diagnosticOnly"])
        self.assertFalse(disposition["authoritativeEligible"])
        self.assertFalse(disposition["realEvidenceBound"])
        self.assertTrue(disposition["conflict"])
        self.assertIn(CONFLICT, disposition["blockerCodes"])
        # Recognizes both explicitly declared marker placements.
        names = set(disposition["markerNames"])
        self.assertIn("contractFixtureOnly", names)
        self.assertIn("contractFixture", names)
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(package, min_draw_count=4)
        self.assertEqual(ctx.exception.code, CONFLICT)
        message = str(ctx.exception)
        self.assertIn("contractFixtureOnly", message)
        self.assertIn("contractFixture", message)

    def test_normalized_disposition_fields_and_no_contradictory_real_binding(self):
        package = build_real_contract_package()
        disposition = mek.inspect_evidence(
            package, requested_evidence_kind="real")
        for key in (
                "evidenceKind", "syntheticOnly", "diagnosticOnly",
                "authoritativeEligible", "realEvidenceBound", "markerSet",
                "markers", "blockerCodes", "sourceVersions",
                "manifestIdentities", "sourceIdentityValues",
                "sourceVerification", "activationAllowed"):
            self.assertIn(key, disposition)
        self.assertFalse(disposition["activationAllowed"])
        self.assertTrue(disposition["defaultModelUnchanged"])
        self.assertEqual(disposition["requestedEvidenceKind"], "real")
        self.assertEqual(disposition["validationMode"], "production")
        self.assertTrue(disposition["sourceVersions"])
        self.assertTrue(disposition["manifestIdentities"])

    def test_marker_placement_matrix_across_producer_levels(self):
        base = _scrub_fixture_markers(build_real_contract_package())
        # The scrubbed package has no explicit fixture/diagnostic markers.
        self.assertEqual(mek.collect_evidence_markers(base), [])
        mutation_cases = {
            "package_top_level": lambda p: p.update(
                {"contractFixtureOnly": True}),
            "package_provenance": lambda p: p["provenance"].update(
                {"contractFixtureOnly": True}),
            "package_source_versions": lambda p: p.update(
                {"sourceVersions": {"contractFixture": "c02-1"}}),
            "bundle_provenance": lambda p: p["components"]["released_baseline"][
                "provenance"].update({"diagnosticOnly": True}),
            "bundle_source_versions": lambda p: p["components"][
                "released_baseline"]["sourceVersions"].update(
                    {"contractFixture": "c02-1"}),
            "bundle_configuration": lambda p: p["components"][
                "released_baseline"].update(
                    {"configuration": {"fixtureOnly": True}}),
            "per_case_provenance": lambda p: p["components"][
                "released_baseline"]["cases"][0].setdefault(
                    "provenance", {}).update({"syntheticOnly": True}),
            "per_case_outcome": lambda p: p["components"][
                "released_baseline"]["cases"][0]["outcome"].update(
                    {"diagnosticOnly": True}),
            "per_case_fit_manifest": lambda p: p["components"][
                "released_baseline"]["cases"][0]["fitManifest"].update(
                    {"contractFixtureOnly": True}),
            "split_manifest_provenance": lambda p: p["splitManifest"].update(
                {"provenance": {"contractFixtureOnly": True}}),
            "split_manifest_source_versions": lambda p: p["splitManifest"].update(
                {"sourceVersions": {"contractFixture": "c02-1"}}),
            "case_manifest_provenance": lambda p: p["caseManifest"].update(
                {"provenance": {"syntheticOnly": True}}),
            "known_fixture_source_name": lambda p: p["provenance"].update(
                {"source": "synthetic_fixture_builder"}),
            "known_fixture_bundle_source": lambda p: p["components"][
                "released_baseline"]["provenance"].update(
                    {"source": "fixture_stub_non_production"}),
            "producer_configuration": lambda p: p.update(
                {"producerConfiguration": {"fixtureOnly": True}}),
            "output_artifact_flag": lambda p: p.update(
                {"diagnosticOnly": True}),
        }
        baseline_markers = set(ev._real_evidence_synthetic_markers(base))
        baseline_b04 = set(ev.package_synthetic_markers(base))
        baseline_a10b = set(a10b._package_synthetic_markers(base, "real"))
        self.assertEqual(baseline_markers, baseline_b04)
        self.assertEqual(baseline_a10b, baseline_markers)
        for name, mutate in mutation_cases.items():
            with self.subTest(placement=name):
                package = copy.deepcopy(base)
                mutate(package)
                markers = ev.package_synthetic_markers(package)
                self.assertTrue(markers, name)
                # All marker scanners share the canonical allowlist.
                self.assertEqual(
                    set(ev._real_evidence_synthetic_markers(package)),
                    set(markers))
                self.assertTrue(
                    set(markers) <= set(
                        a10b._package_synthetic_markers(package, "real")))
                if not name.startswith(("package_", "known_")):
                    self.assertTrue(set(markers) - baseline_markers, name)
                # Production real mode rejects before structural validation,
                # including when the fixture is correctly rehashed/packaged.
                with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                    ev.validate_ensemble_package(
                        package, min_draw_count=4,
                        source_verifier=lambda binding, context=None: {
                            "verified": True,
                            "sourceId": "mock-frozen-source-1"})
                self.assertEqual(ctx.exception.code, CONFLICT)

    def test_explicit_false_booleans_and_unrelated_text_no_false_positives(self):
        base = _scrub_fixture_markers(build_real_contract_package())
        base["syntheticOnly"] = False
        base["notRealEvidence"] = False
        base["contractFixtureOnly"] = False
        base["fixtureOnly"] = False
        base["diagnosticOnly"] = False
        base["provenance"]["realEvidence"] = True
        base["provenance"]["contractFixtureOnly"] = False
        base["provenance"]["syntheticOnly"] = False
        base["provenance"]["note"] = (
            "fixture-free unrelated narrative text is not a marker")
        base["components"]["released_baseline"]["sourceVersions"] = {
            "synthetic": "",
            "contractFixture": False,
        }
        self.assertEqual(mek.collect_evidence_markers(base), [])
        # Explicit realEvidence=False also marks diagnostic/non-real data.
        non_real = copy.deepcopy(base)
        non_real["provenance"]["realEvidence"] = False
        self.assertTrue(mek.collect_evidence_markers(non_real))
        self.assertTrue(mek.inspect_evidence(
            non_real, requested_evidence_kind="real")["conflict"])
        # Absent markers are not positive proof of real observations: real
        # mode still requires an independently resolving source verifier.
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(base, min_draw_count=4)
        self.assertIn(ctx.exception.code, (
            mek.UNVERIFIED_SOURCE_IDENTITY_CODE,
            mek.MISSING_REAL_PROVENANCE_CODE))

    def test_mock_source_verifier_cannot_clear_fixture_markers(self):
        package = build_real_contract_package()
        calls = []

        def verifier(binding, context=None):
            calls.append((binding, context))
            return {"verified": True, "sourceId": "mock-frozen-source-1",
                    "sourceManifestSha256": "a" * 64}

        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(
                package, min_draw_count=4, source_verifier=verifier)
        self.assertEqual(ctx.exception.code, CONFLICT)
        self.assertTrue(calls)  # verifier invoked but markers still win
        structural = ev.validate_ensemble_package(
            package, min_draw_count=4, source_verifier=verifier,
            validation_mode="contract_fixture")
        self.assertFalse(structural["sourceIdentityVerified"])
        self.assertFalse(structural["authoritativeEligible"])
        self.assertFalse(structural["realEvidenceBound"])
        self.assertTrue(structural["structuralValidationOnly"])
        self.assertTrue(structural["syntheticOnly"])
        self.assertFalse(structural["activationAllowed"])

    def test_structural_validation_never_grants_activation_or_real_authority(self):
        package = build_real_contract_package()
        validated = ev.validate_ensemble_package(
            package, min_draw_count=4, validation_mode="contract_fixture")
        self.assertEqual(validated["evidenceKind"], "contract_fixture")
        self.assertTrue(validated["syntheticOnly"])
        self.assertTrue(validated["fixtureOnly"])
        self.assertTrue(validated["diagnosticOnly"])
        self.assertTrue(validated["structuralValidationOnly"])
        self.assertFalse(validated["authoritativeEligible"])
        self.assertFalse(validated["realEvidenceBound"])
        self.assertTrue(validated["diagnosticFixturePath"])
        self.assertFalse(validated["activationAllowed"])
        self.assertTrue(validated["defaultModelUnchanged"])
        self.assertEqual(
            validated["evidenceDisposition"]["evidenceKind"],
            "contract_fixture")
        self.assertFalse(
            validated["evidenceDisposition"]["authoritativeEligible"])

    def test_c04_fabricated_weekly_fixture_and_weekly_marker_rejection(self):
        events = _fictional_weekly_events()
        self.assertEqual(mek.collect_evidence_markers(events), [])
        # Mark one fictional event with an explicit fixture marker; production
        # real mode rejects before grading, even with explicit false flags.
        marked = copy.deepcopy(events)
        marked[0]["provenance"] = {"contractFixtureOnly": True}
        marked[1]["source"] = "synthetic_fixture_builder"
        marked[2]["syntheticOnly"] = False
        with self.assertRaises(ValueError) as ctx:
            a10b.evaluate_weekly_lock_in_events(marked, evidence_kind="real")
        self.assertIn(CONFLICT, str(ctx.exception))
        self.assertIn("synthetic/fixture", str(ctx.exception))
        diagnostic = a10b.evaluate_weekly_lock_in_events(
            marked, evidence_kind="synthetic_fixture")
        self.assertFalse(diagnostic["activationAllowed"])
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertFalse(diagnostic["fullEvidencePass"])
        self.assertTrue(diagnostic["evidenceDisposition"]["fixtureOnly"])
        self.assertFalse(
            diagnostic["evidenceDisposition"]["authoritativeEligible"])


class C02RealModeIntakeAndIntegrationTests(unittest.TestCase):
    def test_direct_fitter_pipeline_and_cli_reject_fixture_real_mode(self):
        package = build_real_contract_package()
        # Structural validation is used only to collect cohort cases/folds;
        # the direct fitter is then invoked in production real mode.
        structural = ev.validate_ensemble_package(
            package, min_draw_count=4, validation_mode="contract_fixture")
        cases = structural["cohort"]["cases"]
        folds = {str(fold): [case for case in cases
                             if case.get("fold") == fold]
                 for fold in (1, 2, 3, 4)}
        dev = [case for case in cases if case["split"] == "development"]
        with self.assertRaises(mfl.FitLedgerError) as ctx:
            a10b.fit_weights_on_earlier_folds(
                folds, component_ids=structural["componentIds"],
                baseline_component_id="released_baseline",
                development_cases_for_boundary=dev,
                earliest_evaluated_origin=min(
                    (case["origin"] for case in dev),
                    key=replay.parse_timestamp),
                earliest_evaluated_target=min(
                    case["targetDate"] for case in dev),
                scoring_weights=structural["scoringWeights"],
                scoring_version=structural["scoringVersion"],
                league_id=structural["leagueId"],
                ensemble_kind="score_only", evidence_kind="real",
                package=package, created_utc="2026-12-22T00:00:00Z",
                evaluated_outcome_ids=sorted({
                    case["outcomeId"] for case in dev}))
        self.assertEqual(ctx.exception.code, CONFLICT)
        # Direct older fitter also rejects fixture-marked case input.
        marked_cases = copy.deepcopy(dev)
        marked_cases[0]["provenance"] = {"contractFixtureOnly": True}
        with self.assertRaises(ValueError) as fit_ctx:
            me.fit_ensemble_weights(
                folds, component_ids=structural["componentIds"],
                baseline_component_id="released_baseline",
                development_cases_for_scale=marked_cases,
                scoring_weights=structural["scoringWeights"],
                scoring_version=structural["scoringVersion"],
                league_id=structural["leagueId"], ensemble_kind="score_only",
                evidence_kind="real", created_utc="2026-12-22T00:00:00Z")
        self.assertIn(CONFLICT, str(fit_ctx.exception))
        # Actual package pipelines reject before fit or metadata output.
        with tempfile.TemporaryDirectory(prefix="c02-cli-") as tmp:
            tmp_path = Path(tmp)
            pkg_path = tmp_path / "innocuous-renamed-input.json"
            pkg_path.write_text(json.dumps(package), encoding="utf-8")
            meta_path = tmp_path / "must_not_exist_metadata"
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                me.run_package_pipeline(
                    package, evidence_kind="real",
                    bootstrap_replicates=2000,
                    created_utc="2026-12-22T00:00:00Z")
            self.assertEqual(ctx.exception.code, CONFLICT)
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                a10b.run_package_pipeline(
                    package, evidence_kind="real",
                    bootstrap_replicates=2000,
                    created_utc="2026-12-22T00:00:00Z")
            self.assertEqual(ctx.exception.code, CONFLICT)
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.load_ensemble_package(
                    pkg_path, evidence_kind="real", min_draw_count=4)
            self.assertEqual(ctx.exception.code, CONFLICT)
            options = SimpleNamespace(
                action="ml", ml_action="ensemble-fit", input=pkg_path,
                output=meta_path, scoring=None, ensemble_kind=None,
                fallback_policy=None, evidence_kind=None,
                optimizer_method="slsqp", bootstrap_replicates=2000,
                earlier_folds=None)
            with self.assertRaises(ValueError) as cli_ctx:
                me.cli_command(options)
            self.assertIn(CONFLICT, str(cli_ctx.exception))
            self.assertFalse(meta_path.exists())
            # Malformed real package (missing manifests / malformed JSON).
            malformed = _scrub_fixture_markers(package)
            malformed.pop("splitManifest")
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.validate_ensemble_package(malformed, min_draw_count=4)
            self.assertEqual(ctx.exception.code,
                             "missing_corrected_dataset_manifest")
            bad_json = tmp_path / "malformed.json"
            bad_json.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.load_ensemble_package(bad_json)
            self.assertEqual(ctx.exception.code, "invalid_package")

    def test_correctly_rehashed_fixture_and_renamed_paths_still_rejected(self):
        package = build_real_contract_package()
        # Remove the declared package provenance marker, move an explicit
        # marker into a per-case outcome/provenance row, rehash the row and
        # manifest, and rename the file path.
        mutated = _scrub_fixture_markers(package)
        cm = mutated["caseManifest"]
        row = cm["cases"][0]
        row["outcome"]["provenance"] = {"contractFixtureOnly": True}
        _rehash_manifest_row_and_case_manifest(cm, row)
        for bundle in mutated["components"].values():
            for record in bundle["cases"]:
                if record["caseId"] == row["caseId"]:
                    record["outcome"]["provenance"] = {
                        "contractFixtureOnly": True}
        # Structural manifest hashes are internally consistent/rehashed.
        with tempfile.TemporaryDirectory(prefix="c02-renamed-") as tmp:
            path = Path(tmp) / "nested" / "renamed-real-looking-package.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(mutated), encoding="utf-8")
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.load_ensemble_package(
                    path, evidence_kind="real", min_draw_count=4)
            self.assertEqual(ctx.exception.code, CONFLICT)
            options = SimpleNamespace(
                action="ml", ml_action="ensemble-fit", input=path,
                output=Path(tmp) / "meta", scoring=None, ensemble_kind=None,
                fallback_policy=None, evidence_kind="real",
                optimizer_method="slsqp", bootstrap_replicates=2000,
                earlier_folds=None)
            with self.assertRaises(ValueError) as cli_ctx:
                me.cli_command(options)
            self.assertIn(CONFLICT, str(cli_ctx.exception))

    def test_structural_pipeline_metadata_and_exports_remain_non_real(self):
        package = build_real_contract_package()
        structural_view = ev.validate_ensemble_package(
            package, min_draw_count=4, validation_mode="contract_fixture")
        eval_cases = [
            case for case in structural_view["cohort"]["cases"]
            if case.get("fold") not in (1, 2, 3, 4)]
        with tempfile.TemporaryDirectory(prefix="c02-struct-") as tmp:
            meta_path = Path(tmp) / "metadata"
            result = me.run_package_pipeline(
                package, evidence_kind="real",
                validation_mode="contract_fixture",
                bootstrap_replicates=2000,
                created_utc="2026-12-22T00:00:00Z",
                metadata_output=meta_path)
            self.assertEqual(result["evidenceKind"], "contract_fixture")
            self.assertTrue(result["structuralValidationOnly"])
            self.assertTrue(result["syntheticOnly"])
            self.assertTrue(result["diagnosticOnly"])
            self.assertFalse(result["authoritativeEligible"])
            self.assertFalse(result["realEvidenceBound"])
            self.assertFalse(result["activationAllowed"])
            self.assertFalse(result["activation"]["activationAllowed"])
            self.assertTrue(result["activation"]["diagnosticMode"])
            prefit = result["preFitReport"]
            self.assertFalse(prefit["realEvidenceBound"])
            self.assertFalse(prefit["authoritativeEligible"])
            self.assertTrue(prefit["diagnosticFixturePath"])
            self.assertTrue(prefit["structuralValidationOnly"])
            weights = result["weights"]
            calibration = result["calibration"]
            self.assertTrue(weights["structuralValidationOnly"])
            self.assertFalse(weights["authoritative"])
            self.assertFalse(weights["fitManifest"]["authoritative"])
            self.assertTrue(weights["fitLedger"]["structuralValidationOnly"])
            self.assertFalse(weights["fitLedger"]["authoritative"])
            self.assertFalse(calibration["authoritative"])
            self.assertEqual(weights["evidenceKind"], "contract_fixture")
            self.assertEqual(calibration["evidenceKind"], "contract_fixture")
            # Emitted marker/provenance is preserved on derived artifacts.
            self.assertIn("contractFixtureOnly",
                          _marker_names(weights))
            self.assertIn("contractFixtureOnly",
                          _marker_names(calibration))
            self.assertTrue(weights["provenance"]["contractFixtureOnly"])
            self.assertTrue(calibration["provenance"]["contractFixtureOnly"])
            # Ledger/calibration validation in real mode rejects markers even
            # though structural pipeline artifacts are deterministic/valid.
            structural_ledger = copy.deepcopy(weights["fitLedger"])
            structural_ledger["sourceVersions"] = {
                "contractFixture": "c02-rehashed"}
            # Correctly rehash the mutated ledger: the marker is still
            # recognized and blocked in real mode even with valid digests.
            rehashed_ledger = mfl._finalize_ledger(structural_ledger)
            self.assertIn("contractFixture",
                          _marker_names(rehashed_ledger))
            non_real_validation = mfl.validate_fit_consumed_input_ledger(
                rehashed_ledger, expected_role="ensemble_weights")
            self.assertTrue(non_real_validation["valid"])
            self.assertFalse(non_real_validation["authoritativeEligible"])
            self.assertFalse(non_real_validation["realEvidenceBound"])
            with self.assertRaises(mfl.FitLedgerError) as ctx:
                mfl.validate_fit_consumed_input_ledger(
                    rehashed_ledger, expected_role="ensemble_weights",
                    require_authoritative=True)
            self.assertEqual(ctx.exception.code, CONFLICT)
            with self.assertRaises(mfl.FitLedgerError) as ctx:
                mfl.validate_fit_artifact_ledger(
                    calibration, role="threshold_grid",
                    require_authoritative=True)
            self.assertEqual(ctx.exception.code, CONFLICT)
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.validate_ensemble_weight_artifact(
                    weights, eval_cases,
                    component_ids=weights["componentIds"],
                    scoring_version=weights["scoringVersion"],
                    scoring_weights=weights["scoringWeights"],
                    baseline_component_id=weights["baselineComponentId"],
                    require_authoritative=True)
            self.assertEqual(ctx.exception.code, CONFLICT)
            # Persisted metadata loads only as non-real/diagnostic fixture.
            loaded = me.load_ensemble_metadata(meta_path)
            payload = loaded["payload"]
            self.assertEqual(payload["evidenceKind"], "contract_fixture")
            self.assertTrue(payload["syntheticOnly"])
            self.assertTrue(payload["fixtureOnly"])
            self.assertTrue(payload["diagnosticOnly"])
            self.assertTrue(payload["structuralValidationOnly"])
            self.assertFalse(payload["authoritativeEligible"])
            self.assertFalse(payload["realEvidenceBound"])
            self.assertFalse(payload["activationAllowed"])
            self.assertFalse(payload["defaultModelUnchanged"] is False)

    def test_old_contradictory_persisted_metadata_is_rejected(self):
        # Simulate a legacy persisted metadata artifact that claims real
        # evidence/activation while carrying fixture markers.
        with tempfile.TemporaryDirectory(prefix="c02-old-meta-") as tmp:
            path = Path(tmp) / "old_contradictory_metadata"
            fit_manifest = replay.make_fit_manifest(
                fit_information_cutoff="2026-04-30",
                training_outcome_ids=["o1"],
                training_outcome_date_range={
                    "from": "2025-10-21", "to": "2026-04-30"},
                model_version="m", preprocessing_version="p",
                execution_timestamp="2026-04-30T00:00:00+00:00")
            payload = {
                "weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
                "calibrationMetadataVersion":
                    me.CALIBRATION_METADATA_VERSION,
                "gatePolicyVersion": me.GATE_POLICY_VERSION,
                "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
                "gateCriteria": me.frozen_gate_criteria(),
                "correctedSplitManifestVersion":
                    mr.CORRECTED_SPLIT_MANIFEST_VERSION,
                "correctedPredeclarationVersion":
                    mr.CORRECTED_PREDECLARATION_VERSION,
                "createdUtc": "2026-12-22T00:00:00Z",
                "evidenceKind": "real",
                "activationStatus": "experimental_not_activated",
                "activationAllowed": True,
                "defaultModelUnchanged": True,
                "syntheticOnly": True,
                "contractFixtureOnly": True,
                "provenance": {"contractFixtureOnly": True},
                "weights": {"weights": {"baseline": 1.0}},
                "calibration": {
                    "calibrationMetadataVersion":
                        me.CALIBRATION_METADATA_VERSION,
                    "rawPredictiveDrawsRetained": False},
                "rawPredictiveDrawsRetained": False,
                "fitManifest": fit_manifest,
            }
            mr.save_artifact(
                path, me.to_json_safe(payload),
                candidate_id="part2-task8_distribution_ensemble",
                candidate_version=me.ENSEMBLE_VERSION,
                training_cutoff="2026-04-30",
                fit_manifest=fit_manifest,
                source_versions={"evidenceKind": "real"},
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                arrays=None)
            with self.assertRaisesRegex(ValueError,
                                        "synthetic_real_evidence_conflict"):
                me.load_ensemble_metadata(path)
            with self.assertRaisesRegex(ValueError,
                                        "synthetic_real_evidence_conflict"):
                me.load_ensemble_metadata(
                    path, validation_mode="contract_fixture")
            # Saving new contradictory metadata fails closed too.
            with self.assertRaisesRegex(ValueError,
                                        "synthetic_real_evidence_conflict"):
                me.save_ensemble_metadata(
                    Path(tmp) / "must_not_save", payload,
                    scoring_version=mr.PRIMARY_SCORING_VERSION,
                    scoring_weights=mr.PRIMARY_WEIGHTS,
                    component_ids=["baseline"],
                    training_cutoff="2026-04-30",
                    evidence_kind="real",
                    created_utc="2026-12-22T00:00:00Z")

    def test_gate_fixture_metadata_cannot_activate_even_if_metrics_pass(self):
        # Small hand-crafted candidate where all gate arithmetic can pass:
        # diagnostic/fixture mode still reports activationAllowed=False.
        base_case = {
            "caseId": "c02-case-1", "outcomeId": "c02-outcome-1",
            "gameId": "g1", "playerId": "p1",
            "targetDate": "2026-10-07",
            "origin": "2026-10-06T12:00:00+00:00",
            "featureVersion": mf.FEATURE_VERSION,
            "originVersion": replay.ORIGIN_VERSION,
            "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
            "caseWeight": 1.0, "split": "development",
            "fold": None, "trainingCutoff": "2026-09-29",
            "actual": 20.0, "playedVerified": True,
            "officialZeroOverride": False, "playedEligible": True,
            "ineligibleReason": None, "outcomeLine": None,
            "weekBlock": "2026-W41",
            "strata": {"roleBucket": "starter",
                       "historyBucket": "history_3_9",
                       "leadBucket": "lead_0_48h"},
            "provenance": {"contractFixtureOnly": True},
            "components": {
                "baseline": {
                    "available": True, "status": "usable",
                    "explicitFallback": False, "outputKind": "score_only",
                    "scoreDraws": [19.0, 21.0], "boxFields": None,
                    "minutesDraws": None, "drawCount": 2,
                    "outputScoringVersion": mr.PRIMARY_SCORING_VERSION},
                "good": {
                    "available": True, "status": "usable",
                    "explicitFallback": False, "outputKind": "score_only",
                    "scoreDraws": [20.0, 20.0], "boxFields": None,
                    "minutesDraws": None, "drawCount": 2,
                    "outputScoringVersion": mr.PRIMARY_SCORING_VERSION},
            },
        }
        result = a10b.evaluate_candidate_a10b(
            [base_case], [copy.deepcopy(dict(
                base_case, caseId="c02-case-2", outcomeId="c02-outcome-2",
                split="confirmation", targetDate="2027-01-05",
                weekBlock="2027-W01"))],
            {"baseline": 0.0, "good": 1.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline",
            evidence_kind="synthetic_fixture",
            best_single_fit_component="good",
            bootstrap_replicates=10, bootstrap_seed=20261220,
            diagnostic_options={"minima": {
                "development": (1, 1), "confirmation": (1, 1)}})
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticMode"])
        self.assertTrue(result["syntheticOnly"])
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["realEvidenceBound"])
        # Real mode on the same explicitly marked fixture is rejected.
        with self.assertRaises(ValueError) as ctx:
            a10b.evaluate_candidate_a10b(
                [base_case], [base_case], {"baseline": 0.0, "good": 1.0},
                component_ids=["baseline", "good"],
                baseline_component_id="baseline", evidence_kind="real",
                best_single_fit_component="good",
                bootstrap_replicates=2000, bootstrap_seed=20261220)
        self.assertIn(CONFLICT, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
