"""D01a origin-aware release selection and single release-check gate tests.

All fixtures here are synthetic contract-only.  No real evidence, coverage,
OOF folds, release gate or activation authority is claimed.
"""
from __future__ import annotations

import copy
from datetime import date
import json
import unittest
from unittest import mock

from . import calibration, calibration_origin, replay_origin
from .test_calibration_selection_gate import (
    CDF_FIXTURE, PRIMARY_FIXTURE, _cdf_transform, _primary_transform,
    fixture_cases, load_fixture)
from .test_calibration_target_labels import (
    _fit_fixture, _target_opportunities)
from .test_replay_origin import STANDARD_WEIGHTS


CALLER_FROZEN_SOURCE = "caller_supplied"
SYNTHETIC_SOURCE = "fixture_predeclared"


def _stub_report(cases, *, kwargs, scoring_version_value,
                 scoring_sources=None):
    cases = list(cases)
    authoritative = []
    legacy = []
    provisional = []
    label_status_counts = {}
    for case in cases:
        status = (getattr(case, "provenance", {}) or {}).get(
            "labelStatus", "authoritative")
        label_status_counts[status] = label_status_counts.get(status, 0) + 1
        if status == "legacy_diagnostic":
            legacy.append(case)
        elif status == "provisional":
            provisional.append(case)
        elif status == "authoritative":
            authoritative.append(case)
    source_counts = {
        "opportunitySourceCounts": {
            calibration_origin.ORIGIN_OPPORTUNITY_SOURCE: len(cases)},
        "scoringSourceCounts": dict(
            scoring_sources or {"synthetic_stub_scoring": len(cases)}),
        "opportunityFixedPregameCount": len(cases),
        "opportunityDiagnosticOnlyCount": 0,
    }
    counts = {
        "authoritativeCases": len(authoritative),
        "casesReturned": len(cases),
        "candidateOpportunities": len(cases),
        "possibleDates": len({case.day for case in cases}),
    }
    provenance = {
        "opportunitySourceCounts": copy.deepcopy(
            source_counts["opportunitySourceCounts"]),
        "opportunityReport": {
            "opportunitySetDigest": "synthetic-d01a-opportunity-digest",
            "coverage": {
                "candidateOpportunities": len(cases),
                "selectedCandidates": len(cases),
            },
        },
        "outcomeAttachmentCounts": {"matched": len(cases)},
        "revisionRowsSelected": len(cases),
        "legacyBlankKnownFromRows": 0,
        "legacyDiagnosticFallback": False,
    }
    fit_metadata = {
        "version": "c10a-fit-metadata-1",
        "originContextVersion": calibration_origin.ORIGIN_CONTEXT_VERSION,
        "fitInformationCutoff": kwargs.get("fit_information_cutoff"),
        "fitInformationCutoffSource": kwargs.get("fit_cutoff_source"),
        "scoringVersion": scoring_version_value,
        "modelVersion": kwargs.get("model_version"),
        "counts": dict(counts),
        "labelStatusCounts": dict(label_status_counts),
        "labelEligibilityCounts": {},
        "sourceCounts": copy.deepcopy(source_counts),
        "originEvidenceAuthoritative": True,
        "originEvidenceCounts": copy.deepcopy(
            source_counts["opportunitySourceCounts"]),
        "originApproximationLabels": [],
        "diagnosticOnly": False,
        "authoritativeFitEligible": bool(authoritative),
        "diagnosticActualTargetMatching": False,
        "legacyDiagnosticFallback": False,
        "missingOlderRevisions": False,
    }
    return {
        "cases": cases,
        "authoritativeCases": authoritative,
        "legacyDiagnosticCases": legacy,
        "provisionalCases": provisional,
        "provisionalLabels": [],
        "pendingLabels": [],
        "excludedLabels": [],
        "unavailableLabels": [],
        "counts": counts,
        "labelCounts": dict(counts),
        "labelStatusCounts": label_status_counts,
        "labelEligibilityCounts": {},
        "sourceCounts": source_counts,
        "originEvidenceCounts": copy.deepcopy(
            source_counts["opportunitySourceCounts"]),
        "fitInformationCutoff": kwargs.get("fit_information_cutoff"),
        "scoringVersion": scoring_version_value,
        "fitMetadata": fit_metadata,
        "provenance": provenance,
    }


def _origin_cases(fixture, *, mode=None, arm_offset=0.0,
                  dev_mutation=False, trial_mutation=None,
                  cdf_transform=False, mark_legacy_release=False):
    release_start = fixture["split"]["releaseCheckStart"]
    development_start = fixture["split"]["developmentStart"]
    if cdf_transform:
        transform = _cdf_transform
    elif dev_mutation:
        def transform(item, actual, trials, fixture_value, mode_value):
            if development_start <= item["day"] < release_start:
                # Positive control: worsen development-only ast trial errors
                # and actuals so selection cannot stay identical.
                if "ast" in trials:
                    trials["ast"] = calibration.np.asarray(
                        [[1.0, 0.2], [1.4, 0.35]], dtype=float)
                actual = 17.0
            return actual, trials
    else:
        transform = _primary_transform
    base = fixture_cases(
        fixture, mode=mode, arm_offset=0.0, transform=transform)
    if arm_offset:
        arm = fixture_cases(
            fixture, mode=mode, arm_offset=arm_offset, transform=transform)
    else:
        arm = [copy.deepcopy(case) for case in base]
    if mark_legacy_release:
        legacy_id = None
        for case in base:
            if case.day >= release_start:
                case.provenance["labelStatus"] = "legacy_diagnostic"
                legacy_id = case.provenance.get("caseId")
                break
        for case in arm:
            if case.provenance.get("caseId") == legacy_id:
                case.provenance["labelStatus"] = "legacy_diagnostic"
    if trial_mutation == "changed_case_id":
        for case in arm:
            if development_start <= case.day < release_start:
                case.provenance["caseId"] = "trial-unequal-case-id"
                break
    elif trial_mutation == "missing_case_id":
        release_indices = [
            index for index, case in enumerate(arm)
            if development_start <= case.day < release_start]
        if release_indices:
            arm.pop(release_indices[0])
    return base, arm


def _make_predeclaration(fixture, cases, *, source=CALLER_FROZEN_SOURCE,
                         frozen_before_outcomes=True, synthetic_fixture=False,
                         real_evidence=False, scoring=None):
    return calibration.predeclare_selection(
        cases, through=fixture["split"]["endDate"],
        scoring=scoring or fixture["scoringWeights"],
        source=source, frozen_before_outcomes=frozen_before_outcomes,
        synthetic_fixture=synthetic_fixture, real_evidence=real_evidence)


def run_origin_fit(
        *, mode=None, arm_offset=0.5, predeclaration="auto",
        synthetic_fixture=False, real_evidence=False,
        fit_information_cutoff=None, fit_cutoff=None,
        fit_cutoff_source="d01a_fixture_cutoff",
        scoring=None, manifest_identity=None, scoring_provenance=None,
        league=None, season=None, roster=None, dev_mutation=False,
        trial_mutation=None, scoring_sources=None, trigger="evidence_index",
        fixture=None, fixture_name=PRIMARY_FIXTURE, cdf_transform=False,
        mark_legacy_release=False, allow_diagnostic=False):
    fixture = fixture or load_fixture(fixture_name)
    weights = scoring or fixture["scoringWeights"]
    base_cases, arm_cases = _origin_cases(
        fixture, mode=mode, arm_offset=arm_offset,
        dev_mutation=dev_mutation, trial_mutation=trial_mutation,
        cdf_transform=cdf_transform,
        mark_legacy_release=mark_legacy_release)
    if predeclaration == "auto":
        pre_value = _make_predeclaration(
            fixture, base_cases, source=CALLER_FROZEN_SOURCE,
            frozen_before_outcomes=True,
            synthetic_fixture=synthetic_fixture,
            real_evidence=real_evidence, scoring=weights)
    elif predeclaration == "fixture":
        pre_value = _make_predeclaration(
            fixture, base_cases, source=SYNTHETIC_SOURCE,
            frozen_before_outcomes=True, synthetic_fixture=True,
            real_evidence=False, scoring=weights)
    elif predeclaration == "derived":
        pre_value = None
    elif callable(predeclaration):
        pre_value = predeclaration(fixture, base_cases, weights)
    else:
        pre_value = predeclaration
    calls = []
    report_provenance = None

    def fake_report(**kwargs):
        nonlocal report_provenance
        calls.append(bool(kwargs.get("count_stats")))
        cases = arm_cases if kwargs.get("count_stats") else base_cases
        report_provenance = kwargs
        return _stub_report(
            cases, kwargs=kwargs,
            scoring_version_value=calibration.scoring_version(weights),
            scoring_sources=scoring_sources)

    call_kwargs = dict(
        production=False, predeclaration=pre_value,
        synthetic_fixture=synthetic_fixture,
        real_evidence=real_evidence,
        scoring_provenance=scoring_provenance,
        manifest_identity=manifest_identity,
        league=league, season=season, roster=roster,
        fit_cutoff_source=fit_cutoff_source,
        allow_diagnostic=allow_diagnostic,
        target_dates=[fixture["split"]["startDate"]],
    )
    if fit_information_cutoff is not None:
        call_kwargs["fit_information_cutoff"] = fit_information_cutoff
    if fit_cutoff is not None:
        call_kwargs["fit_cutoff"] = fit_cutoff
    if trigger == "evidence_index":
        call_kwargs["evidence_index"] = object()
    elif trigger == "opportunities":
        call_kwargs["opportunities"] = [{"caseId": "synthetic"}]
    elif trigger == "origin_context":
        call_kwargs["origin_context"] = True
    diagnostics = {}
    call_kwargs["diagnostics"] = diagnostics
    original = calibration_origin.replay_cases_origin_report
    calibration_origin.replay_cases_origin_report = fake_report
    try:
        result = calibration.fit_release(
            None, None, weights, fixture["split"]["endDate"], **call_kwargs)
    finally:
        calibration_origin.replay_cases_origin_report = original
    return result, diagnostics, calls, report_provenance


class OriginReleaseSelectionGateTest(unittest.TestCase):
    def test_final_outcome_mutation_flips_gate_only_and_development_mutation_changes_selection(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pass_result, pass_diag, pass_calls, _ = run_origin_fit(mode=None)
        conflict_result, conflict_diag, conflict_calls, _ = run_origin_fit(
            mode="conflict")
        self.assertIsNotNone(pass_result)
        self.assertIsNotNone(conflict_result)
        self.assertEqual(pass_calls, [False, True])
        self.assertEqual(conflict_calls, [False, True])
        # Selected channels/combined arm are frozen in the manifest.
        self.assertEqual(
            pass_result["fitManifest"]["candidateConfig"]["countStats"],
            ["dreb", "ast", "stl"])
        self.assertEqual(
            pass_result["fitManifest"]["candidateConfig"][
                "boxScoreCountStats"],
            ["dreb", "ast", "stl"])
        self.assertEqual(
            pass_result["fitManifest"]["selection"]["combinedCountSelection"][
                "selectedStats"],
            ["dreb", "ast", "stl"])
        self.assertTrue(pass_result["releaseCheck"]["gatePassed"])
        self.assertEqual(pass_result["releaseCheck"]["gateStatus"],
                         "CANDIDATE_PASSED_RELEASE_GATE")
        self.assertFalse(pass_result["releaseCheck"]["retainedDefault"])
        self.assertEqual(pass_result["countStats"],
                         ["dreb", "ast", "stl"])
        # Only release-check outcomes/count errors changed: frozen candidate,
        # selection hashes, predeclaration, thresholds and gate settings are
        # byte-for-byte identical; only release metrics/gate disposition move.
        self.assertEqual(
            pass_result["fitManifest"]["manifestSha256"],
            conflict_result["fitManifest"]["manifestSha256"])
        self.assertEqual(pass_result["fitManifest"],
                         conflict_result["fitManifest"])
        self.assertEqual(
            pass_result["selectionGate"]["predeclaration"],
            conflict_result["selectionGate"]["predeclaration"])
        self.assertEqual(
            pass_result["selectionGate"]["candidateConfig"],
            conflict_result["selectionGate"]["candidateConfig"])
        self.assertEqual(
            pass_result["fitManifest"]["selectionFrozenPredictions"],
            conflict_result["fitManifest"]["selectionFrozenPredictions"])
        self.assertEqual(
            pass_result["fitManifest"]["releaseCheckFrozenPredictions"],
            conflict_result["fitManifest"]["releaseCheckFrozenPredictions"])
        self.assertEqual(pass_result["countTrials"],
                         conflict_result["countTrials"])
        self.assertEqual(pass_result["combinedCountSelection"],
                         conflict_result["combinedCountSelection"])
        self.assertFalse(conflict_result["releaseCheck"]["gatePassed"])
        self.assertEqual(
            conflict_result["releaseCheck"]["gateStatus"],
            "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED")
        self.assertTrue(conflict_result["releaseCheck"]["retainedDefault"])
        self.assertEqual(conflict_result["countStats"], [])
        self.assertEqual(conflict_result["boxScoreCountStats"], [])
        self.assertFalse(conflict_result["matchupEnabled"])
        self.assertEqual(conflict_result["historicalWeight"], 0.0)
        self.assertFalse(conflict_result["calibrated"])
        self.assertIsNone(conflict_result["cdf"])
        self.assertEqual(
            conflict_result["releaseCheck"]["candidateConfig"]["countStats"],
            ["dreb", "ast", "stl"])
        self.assertEqual(
            conflict_result["releaseCheck"]["releasedConfig"]["countStats"],
            [])
        self.assertTrue(pass_diag["gatePassed"])
        self.assertFalse(pass_diag["releasedFallbackRetained"])
        self.assertFalse(conflict_diag["gatePassed"])
        self.assertTrue(conflict_diag["releasedFallbackRetained"])
        # Positive control: changing development outcomes/count errors moves
        # the candidate selection and selection hashes.
        dev_result, dev_diag, _, _ = run_origin_fit(dev_mutation=True)
        self.assertIsNotNone(dev_result)
        self.assertNotEqual(
            pass_result["fitManifest"]["manifestSha256"],
            dev_result["fitManifest"]["manifestSha256"])
        self.assertNotEqual(
            pass_result["fitManifest"]["selectionFrozenPredictions"],
            dev_result["fitManifest"]["selectionFrozenPredictions"])
        self.assertNotEqual(
            pass_result["fitManifest"]["candidateConfig"],
            dev_result["fitManifest"]["candidateConfig"])
        self.assertNotIn("ast", dev_result["combinedCountSelection"][
            "selectedStats"])
        self.assertEqual(pass_result["selectionGate"]["predeclaration"],
                         dev_result["selectionGate"]["predeclaration"])
        json.dumps(pass_result)
        json.dumps(conflict_result)

    def test_inferred_retrospective_missing_predeclaration_and_fixture_labels(self):
        # Missing predeclaration -> derived within call, retrospective labels.
        result, diagnostics, _, _ = run_origin_fit(predeclaration="derived")
        self.assertIsNotNone(result)
        pre = result["selectionGate"]["predeclaration"]
        self.assertEqual(pre["source"], "derived_within_call")
        self.assertFalse(pre["frozenBeforeOutcomes"])
        self.assertFalse(pre["syntheticFixture"])
        release = result["releaseCheck"]
        self.assertFalse(release["untouchedReleaseCheck"])
        self.assertTrue(release["historicalRetrospective"])
        self.assertEqual(release["evidenceClass"],
                         "historical_retrospective_diagnostic")
        self.assertEqual(
            release["accuracyClaimStatus"],
            "no_independent_accuracy_claim_retrospective_diagnostic")
        self.assertFalse(release["independentPerformanceEstimate"])
        self.assertEqual(release["untouchedClaimSource"],
                         "not_declared_frozen_before_outcomes")
        self.assertIn(
            "RETROSPECTIVE_RELEASE_CHECK_DIAGNOSTIC",
            result["replayProvenance"]["approximationLabels"])
        self.assertTrue(diagnostics["historicalRetrospective"])
        self.assertFalse(diagnostics["untouchedReleaseCheck"])
        self.assertEqual(diagnostics["accuracyClaimStatus"],
                         release["accuracyClaimStatus"])
        # Fixture option with derived predeclaration marks synthetic-only and
        # never confers independent performance authority.
        fixture_result, fixture_diag, _, _ = run_origin_fit(
            predeclaration="derived", synthetic_fixture=True)
        self.assertIsNotNone(fixture_result)
        fixture_pre = fixture_result["selectionGate"]["predeclaration"]
        self.assertEqual(fixture_pre["source"], "fixture_predeclared")
        self.assertTrue(fixture_pre["syntheticFixture"])
        fixture_release = fixture_result["releaseCheck"]
        self.assertTrue(fixture_release["syntheticFixture"])
        self.assertFalse(fixture_release["independentPerformanceEstimate"])
        self.assertEqual(fixture_release["evidenceClass"],
                         "synthetic_fixture_contract_only")
        self.assertEqual(
            fixture_release["accuracyClaimStatus"],
            "not_real_evidence_synthetic_fixture_only")
        self.assertTrue(fixture_diag["syntheticFixture"])
        self.assertFalse(fixture_result["fitMetadata"][
            "authoritativeFitEligible"])
        self.assertTrue(fixture_result["fitMetadata"]["diagnosticOnly"])
        # Real-evidence option is preserved in the derived predeclaration and
        # release report, but a retrospective derived split still cannot claim
        # independent performance.
        real_result, real_diag, _, _ = run_origin_fit(
            predeclaration="derived", real_evidence=True)
        self.assertIsNotNone(real_result)
        self.assertTrue(real_result["selectionGate"]["predeclaration"][
            "realEvidence"])
        self.assertTrue(real_result["releaseCheck"]["realEvidence"])
        self.assertTrue(real_result["releaseCheck"]["historicalRetrospective"])
        self.assertFalse(real_result["releaseCheck"][
            "independentPerformanceEstimate"])
        self.assertEqual(
            real_result["releaseCheck"]["accuracyClaimStatus"],
            "no_independent_accuracy_claim_retrospective_diagnostic")
        self.assertTrue(real_diag["historicalRetrospective"])

    def test_bound_predeclared_path_and_disposition_fields(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        bound_pre = _make_predeclaration(
            fixture, fixture_cases(fixture),
            source=CALLER_FROZEN_SOURCE, frozen_before_outcomes=True,
            synthetic_fixture=False, real_evidence=False)
        result, diagnostics, _, _ = run_origin_fit(
            predeclaration=bound_pre,
            fit_information_cutoff="2026-11-01T12:00:00+00:00",
            fit_cutoff_source="fixture_frozen_cutoff")
        self.assertIsNotNone(result)
        release = result["releaseCheck"]
        metadata = result["fitMetadata"]
        self.assertEqual(release["role"], "later_matched_release_check")
        self.assertEqual(release["selectionRole"],
                         "training_plus_development_selection")
        self.assertTrue(release["untouchedReleaseCheck"])
        self.assertEqual(release["untouchedClaimSource"],
                         "caller_declared_frozen_before_outcomes")
        self.assertFalse(release["historicalRetrospective"])
        self.assertEqual(release["evidenceClass"],
                         "predeclared_release_check")
        self.assertFalse(release["independentPerformanceEstimate"])
        self.assertEqual(
            release["accuracyClaimStatus"],
            "predeclared_release_check_no_real_evidence_declaration")
        self.assertFalse(release["syntheticFixture"])
        self.assertFalse(release["realEvidence"])
        self.assertEqual(
            release["predeclarationSha256"],
            bound_pre["predeclarationSha256"])
        self.assertEqual(release["manifestSha256"],
                         result["fitManifest"]["manifestSha256"])
        self.assertEqual(release["matchedCaseCount"], 70)
        self.assertEqual(len(release["matchedCaseIds"]), 70)
        self.assertTrue(release["frozenPredictionsPreserved"])
        self.assertIn("countChannels", {
            rule["rule"] for rule in release["rules"]
            if rule.get("applicable")})
        self.assertIn("combinedCountArm", {
            rule["rule"] for rule in release["rules"]
            if rule.get("applicable")})
        self.assertIn("matchedReleaseCheckSample", {
            rule["rule"] for rule in release["rules"]
            if rule.get("applicable")})
        # Manifest freezes channels/combined arm/source/split/config/gate.
        manifest = result["fitManifest"]
        for key in (
                "gateSettings", "configDigests", "sourceProvenance",
                "sourceProvenanceSha256", "selectionFrozenPredictions",
                "releaseCheckFrozenPredictions"):
            self.assertIn(key, manifest)
        self.assertEqual(
            manifest["configDigests"]["predeclarationSha256"],
            bound_pre["predeclarationSha256"])
        self.assertEqual(
            manifest["sourceProvenance"]["kind"],
            "origin_aware_opportunities_release")
        self.assertEqual(
            manifest["sourceProvenance"]["frozenPregameOpportunityDigest"],
            "synthetic-d01a-opportunity-digest")
        self.assertEqual(
            manifest["gateSettings"]["sampleMinima"],
            calibration.SAMPLE_MINIMA)
        self.assertEqual(manifest["candidateConfig"]["countStats"],
                         ["dreb", "ast", "stl"])
        # Unified diagnostic/fallback disposition fields consumed by D01b.
        self.assertEqual(metadata["fitStatus"], "fit_authoritative_labels")
        self.assertTrue(metadata["authoritativeFitEligible"])
        self.assertFalse(metadata["diagnosticOnly"])
        self.assertEqual(metadata["fitManifestSha256"],
                         manifest["manifestSha256"])
        self.assertEqual(metadata["predeclarationSha256"],
                         bound_pre["predeclarationSha256"])
        self.assertTrue(metadata["gatePassed"])
        self.assertEqual(metadata["gateStatus"],
                         "CANDIDATE_PASSED_RELEASE_GATE")
        self.assertFalse(metadata["retainedDefault"])
        self.assertFalse(metadata["releasedFallbackRetained"])
        self.assertEqual(metadata["evidenceClass"],
                         "predeclared_release_check")
        self.assertEqual(metadata["fitIdentity"]["cacheKey"],
                         result["fitIdentity"]["cacheKey"])
        self.assertTrue(diagnostics["fitResultAvailable"])
        self.assertIsNone(diagnostics["reason"])
        self.assertTrue(diagnostics["gatePassed"])
        self.assertEqual(diagnostics["gateStatus"],
                         "CANDIDATE_PASSED_RELEASE_GATE")
        self.assertEqual(diagnostics["failedReasons"], [])
        self.assertEqual(diagnostics["evidenceClass"],
                         "predeclared_release_check")
        self.assertEqual(diagnostics["accuracyClaimStatus"],
                         release["accuracyClaimStatus"])
        self.assertFalse(diagnostics["releasedFallbackRetained"])
        self.assertEqual(diagnostics["fitManifestSha256"],
                         manifest["manifestSha256"])
        self.assertEqual(diagnostics["predeclarationSha256"],
                         bound_pre["predeclarationSha256"])
        self.assertEqual(diagnostics["releasedConfiguration"],
                         calibration._config_manifest(
                             release["releasedConfig"]))
        self.assertIn("fitMetadata", diagnostics)
        self.assertIn("fitIdentity", diagnostics)
        # The failed-gate bound path keeps the documented reference config
        # while reporting a failed gate disposition (not a fit failure).
        conflict, conflict_diag, _, _ = run_origin_fit(
            mode="conflict", predeclaration=bound_pre,
            fit_information_cutoff="2026-11-01T12:00:00+00:00",
            fit_cutoff_source="fixture_frozen_cutoff")
        self.assertIsNotNone(conflict)
        self.assertFalse(conflict["releaseCheck"]["gatePassed"])
        self.assertTrue(conflict["releaseCheck"]["retainedDefault"])
        self.assertEqual(conflict["releaseCheck"]["releasedConfig"],
                         conflict["releaseCheck"]["referenceConfig"])
        self.assertEqual(conflict["countStats"], [])
        self.assertFalse(conflict_diag["gatePassed"])
        self.assertTrue(conflict_diag["releasedFallbackRetained"])
        self.assertTrue(conflict["fitMetadata"]["retainedDefault"])
        self.assertTrue(conflict["fitMetadata"]["releasedFallbackRetained"])

    def test_predeclaration_case_id_and_scoring_fail_closed(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        base_cases = fixture_cases(fixture)
        valid = _make_predeclaration(fixture, base_cases)

        missing_ids = copy.deepcopy(valid)
        missing_ids["splits"]["releaseCheck"].pop("cases", None)
        missing_ids.pop("predeclarationSha256", None)
        missing_ids["predeclarationSha256"] = \
            replay_origin.canonical_sha256(missing_ids)
        result, diag, _, _ = run_origin_fit(predeclaration=missing_ids)
        self.assertIsNone(result)
        self.assertEqual(diag["reason"],
                         "PREDECLARATION_MISSING_CASE_IDS")
        self.assertFalse(diag["fitResultAvailable"])
        self.assertTrue(diag["releasedFallbackRetained"])
        self.assertFalse(diag["authoritativeFitEligible"])
        self.assertTrue(diag["diagnosticOnly"])
        self.assertEqual(diag["fitMetadata"]["fitStatus"],
                         "PREDECLARATION_MISSING_CASE_IDS")

        unequal_ids = copy.deepcopy(valid)
        unequal_ids["splits"]["development"]["cases"][0]["caseId"] = \
            "unequal-case-id"
        unequal_ids.pop("predeclarationSha256", None)
        unequal_ids["predeclarationSha256"] = \
            replay_origin.canonical_sha256(unequal_ids)
        result, diag, _, _ = run_origin_fit(predeclaration=unequal_ids)
        self.assertIsNone(result)
        self.assertEqual(diag["reason"], "PREDECLARATION_CASE_ID_MISMATCH")
        self.assertTrue(diag["releasedFallbackRetained"])
        self.assertFalse(diag["fitResultAvailable"])

        # Explicit scoring mismatch: predeclaration was frozen for the
        # standard weights but the call declares another scoring version.
        other_weights = {**fixture["scoringWeights"], "bonus_pt_40p": 3.0}
        result, diag, _, _ = run_origin_fit(
            predeclaration=valid, scoring=other_weights)
        self.assertIsNone(result)
        self.assertEqual(diag["reason"], "PREDECLARATION_SCORING_MISMATCH")
        self.assertTrue(diag["releasedFallbackRetained"])

        # Weakened sample minima also fail closed.
        weakened = copy.deepcopy(valid)
        weakened["sampleMinima"]["development"] = 5
        weakened.pop("predeclarationSha256", None)
        weakened["predeclarationSha256"] = \
            replay_origin.canonical_sha256(weakened)
        result, diag, _, _ = run_origin_fit(predeclaration=weakened)
        self.assertIsNone(result)
        self.assertEqual(diag["reason"],
                         "PREDECLARATION_SAMPLE_MINIMA_REDUCED")

    def test_combined_count_arm_requires_identical_eligible_case_ids(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pre = _make_predeclaration(fixture, fixture_cases(fixture))
        for mutation in ("changed_case_id", "missing_case_id"):
            result, _, _, _ = run_origin_fit(
                predeclaration=pre, trial_mutation=mutation)
            self.assertIsNotNone(result)
            combined = result["combinedCountSelection"]
            self.assertFalse(combined["combinedCountArmSelected"])
            self.assertEqual(combined["reason"],
                             "COMBINED_COUNT_ARM_CASE_ID_MISMATCH")
            self.assertFalse(combined["caseIdMatch"]["identical"])
            self.assertTrue(
                combined["caseIdMatch"]["development"][
                    "missingCandidateCaseIds"]
                or combined["caseIdMatch"]["development"][
                    "unexpectedCandidateCaseIds"])
            # Individual channels remain selected from development only, but
            # the combined arm is not chosen on unequal case IDs.
            self.assertEqual(result["combinedCountSelection"]["selectedStats"],
                             ["dreb", "ast", "stl"])
            self.assertEqual(
                result["fitManifest"]["candidateConfig"]["countStats"], [])
            self.assertEqual(
                result["fitManifest"]["candidateConfig"][
                    "boxScoreCountStats"],
                ["dreb", "ast", "stl"])
        # Development comparison of a worse combined arm leaves individual
        # channels selected without consulting final holdout outcomes.
        worse, _, _, _ = run_origin_fit(predeclaration=pre, arm_offset=2.0)
        self.assertIsNotNone(worse)
        self.assertFalse(worse["combinedCountSelection"][
            "combinedCountArmSelected"])
        self.assertEqual(
            worse["combinedCountSelection"]["reason"],
            "COMBINED_COUNT_ARM_NOT_BETTER_ON_DEVELOPMENT")
        self.assertEqual(worse["fitManifest"]["candidateConfig"]["countStats"],
                         [])
        self.assertEqual(
            worse["fitManifest"]["candidateConfig"]["boxScoreCountStats"],
            ["dreb", "ast", "stl"])

    def test_origin_cdf_frozen_choice_and_separate_deployment_refit(self):
        fixture = load_fixture(CDF_FIXTURE)
        pre = _make_predeclaration(fixture, fixture_cases(fixture))
        pass_result, pass_diag, _, _ = run_origin_fit(
            fixture=fixture, fixture_name=CDF_FIXTURE, mode=None,
            arm_offset=0.0, cdf_transform=True, predeclaration=pre)
        conflict_result, conflict_diag, _, _ = run_origin_fit(
            fixture=fixture, fixture_name=CDF_FIXTURE, mode="conflict",
            arm_offset=0.0, cdf_transform=True, predeclaration=pre)
        self.assertIsNotNone(pass_result)
        self.assertIsNotNone(conflict_result)
        self.assertTrue(pass_result["calibrated"])
        self.assertIsNotNone(pass_result["cdf"])
        self.assertTrue(pass_result["releaseCheck"]["gatePassed"])
        self.assertTrue(
            pass_result["releaseCheck"]["candidateConfig"]["calibrated"])
        deployment = pass_result["deploymentRefit"]
        self.assertTrue(deployment["performed"])
        self.assertTrue(deployment["usesReleaseCheckOutcomes"])
        self.assertEqual(deployment["performanceClaim"],
                         "none_requires_future_outcomes")
        self.assertFalse(
            deployment["releaseCheckMetricsDescribeDeploymentRefit"])
        self.assertEqual(pass_result["fitManifest"]["manifestSha256"],
                         conflict_result["fitManifest"]["manifestSha256"])
        self.assertEqual(
            pass_result["fitManifest"]["candidateConfig"][
                "cdfFrozenMapSha256"],
            conflict_result["fitManifest"]["candidateConfig"][
                "cdfFrozenMapSha256"])
        self.assertTrue(
            conflict_result["releaseCheck"]["candidateConfig"]["calibrated"])
        self.assertFalse(conflict_result["releaseCheck"]["gatePassed"])
        self.assertFalse(conflict_result["calibrated"])
        self.assertIsNone(conflict_result["cdf"])
        self.assertFalse(conflict_result["deploymentRefit"]["performed"])
        self.assertEqual(conflict_result["deploymentRefit"]["reason"],
                         "DEFAULT_PRIOR_RETAINED")
        self.assertFalse(pass_diag["releasedFallbackRetained"])
        self.assertTrue(conflict_diag["releasedFallbackRetained"])

    def test_legacy_diagnostic_cohort_options_and_filtering(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        base_cases, _ = _origin_cases(
            fixture, arm_offset=0.5, mark_legacy_release=True)
        legacy_ids = [
            case.provenance["caseId"] for case in base_cases
            if case.provenance.get("labelStatus") == "legacy_diagnostic"]
        self.assertEqual(len(legacy_ids), 1)
        authoritative = [
            case for case in base_cases
            if case.provenance.get("labelStatus") != "legacy_diagnostic"]
        pre_auth = _make_predeclaration(fixture, authoritative)
        result, diag, _, _ = run_origin_fit(
            predeclaration=pre_auth, mark_legacy_release=True,
            fit_information_cutoff="2026-11-01T12:00:00+00:00",
            fit_cutoff_source="fixture_cutoff")
        self.assertIsNotNone(result)
        release = result["releaseCheck"]
        self.assertEqual(release["matchedCaseCount"], 69)
        self.assertNotIn(legacy_ids[0], release["matchedCaseIds"])
        cohorts = result["selectionGate"]["diagnosticCohorts"]
        self.assertEqual(cohorts["legacyDiagnosticCases"], 1)
        self.assertEqual(
            cohorts["excludedCaseIdsByStatus"]["legacy_diagnostic"],
            legacy_ids)
        self.assertEqual(diag["labelStatusCounts"]["legacy_diagnostic"], 1)
        self.assertEqual(result["fitMetadata"]["legacyDiagnosticLabelsUsed"], 0)
        self.assertEqual(result["fitMetadata"]["authoritativeFitLabelsUsed"],
                         309)
        # Explicit allow_diagnostic opts the legacy cohort into the fit when
        # the predeclaration includes its case IDs; labels remain reported.
        pre_all = _make_predeclaration(fixture, base_cases)
        opted, opted_diag, _, _ = run_origin_fit(
            predeclaration=pre_all, mark_legacy_release=True,
            allow_diagnostic=True,
            fit_information_cutoff="2026-11-01T12:00:00+00:00",
            fit_cutoff_source="fixture_cutoff")
        self.assertIsNotNone(opted)
        self.assertEqual(opted["releaseCheck"]["matchedCaseCount"], 70)
        self.assertEqual(opted["fitMetadata"]["legacyDiagnosticLabelsUsed"], 1)
        self.assertEqual(opted["fitMetadata"]["authoritativeFitLabelsUsed"],
                         309)
        self.assertEqual(
            opted["selectionGate"]["diagnosticCohorts"][
                "legacyDiagnosticCases"], 1)
        self.assertEqual(opted_diag["labelStatusCounts"][
            "legacy_diagnostic"], 1)

    def test_cutoff_alias_scope_scoring_and_manifest_identity_routing(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pre = _make_predeclaration(fixture, fixture_cases(fixture))
        alias_result, alias_diag, _, _ = run_origin_fit(
            predeclaration=pre,
            fit_cutoff="2026-11-01T12:00:00+00:00",
            fit_cutoff_source="refresh_issued",
            league="LEAGUE-A", season="2026", roster="R7",
            manifest_identity={"manifestSha256": "caller-manifest-1"})
        explicit_result, _, _, _ = run_origin_fit(
            predeclaration=pre,
            fit_information_cutoff="2026-11-01T12:00:00+00:00",
            fit_cutoff_source="refresh_issued",
            league="LEAGUE-A", season="2026", roster="R7",
            manifest_identity={"manifestSha256": "caller-manifest-1"})
        self.assertIsNotNone(alias_result)
        self.assertEqual(alias_result, explicit_result)
        metadata = alias_result["fitMetadata"]
        self.assertEqual(metadata["fitStatus"], "fit_authoritative_labels")
        self.assertTrue(metadata["authoritativeFitEligible"])
        self.assertFalse(metadata["diagnosticOnly"])
        self.assertEqual(metadata["fitInformationCutoff"],
                         "2026-11-01T12:00:00+00:00")
        self.assertEqual(metadata["fitInformationCutoffBoundary"],
                         "2026-11-01T12:00:00+00:00")
        self.assertFalse(metadata["fitInformationCutoffDateOnly"])
        self.assertEqual(metadata["fitInformationCutoffSource"],
                         "refresh_issued")
        statement = alias_result["replayProvenance"]
        self.assertEqual(statement["fitInformationCutoff"],
                         "2026-11-01T12:00:00+00:00")
        self.assertTrue(statement["fitInformationCutoffAuthoritative"])
        self.assertEqual(statement["evidenceScope"]["requestedLeague"],
                         "LEAGUE-A")
        self.assertEqual(statement["evidenceScope"]["requestedSeason"],
                         "2026")
        self.assertEqual(statement["evidenceScope"]["requestedRoster"], "R7")
        manifest = alias_result["fitManifest"]
        source_scope = manifest["sourceProvenance"]["scope"]
        self.assertEqual(source_scope["requestedLeague"], "LEAGUE-A")
        self.assertEqual(source_scope["requestedSeason"], "2026")
        self.assertEqual(source_scope["requestedRoster"], "R7")
        self.assertTrue(
            manifest["sourceProvenance"]["fitInformationCutoffAuthoritative"])
        self.assertEqual(
            manifest["sourceProvenance"]["fitInformationCutoff"],
            "2026-11-01T12:00:00+00:00")
        # Manifest identity is preserved in the fit identity and changes the
        # cached identity when the caller binding changes.
        identity = alias_result["fitIdentity"]
        self.assertEqual(
            identity["config"]["manifestIdentity"]["manifestSha256"],
            "caller-manifest-1")
        self.assertEqual(metadata["fitIdentity"]["cacheKey"],
                         identity["cacheKey"])
        self.assertEqual(statement["fitIdentity"]["cacheKey"],
                         identity["cacheKey"])
        other_identity, _, _, _ = run_origin_fit(
            predeclaration=pre,
            fit_cutoff="2026-11-01T12:00:00+00:00",
            fit_cutoff_source="refresh_issued",
            league="LEAGUE-A", season="2026", roster="R7",
            manifest_identity={"manifestSha256": "caller-manifest-2"})
        self.assertNotEqual(
            other_identity["fitIdentity"]["cacheKey"], identity["cacheKey"])
        # Explicit scoring strict claim and foreign-scope request cannot be
        # certified as strict origin-snapshot scoring; requested vs actual
        # provenance are both preserved and clearly separated.
        mismatch, mismatch_diag, _, report_kwargs = run_origin_fit(
            predeclaration=pre,
            fit_cutoff="2026-11-01T12:00:00+00:00",
            fit_cutoff_source="refresh_issued",
            league="OTHER-LEAGUE", season="2026", roster="R7",
            scoring_provenance={
                "source": "origin_snapshot",
                "strictPointInTime": True,
                "scoringWeightsSha256": "claimed-weights-hash",
            },
            scoring_sources={"predeclared_fallback": 310})
        self.assertIsNotNone(mismatch)
        self.assertEqual(report_kwargs["league"], "OTHER-LEAGUE")
        self.assertEqual(
            report_kwargs["scoring_provenance"]["source"], "origin_snapshot")
        scope = mismatch["replayProvenance"]["evidenceScope"]
        self.assertEqual(scope["requestedLeague"], "OTHER-LEAGUE")
        self.assertEqual(scope["scoringSource"], "predeclared_fallback")
        self.assertFalse(scope["scoringStrictPointInTime"])
        self.assertEqual(scope["requestedScoringSource"], "origin_snapshot")
        self.assertTrue(scope["requestedScoringStrictPointInTime"])
        self.assertEqual(
            scope["actualScoringSourceCounts"],
            {"predeclared_fallback": 310})
        self.assertEqual(scope["actualScoringStrictPointInTime"],
                         {"any": False, "all": False})
        self.assertEqual(
            mismatch["fitManifest"]["sourceProvenance"]["scope"][
                "requestedLeague"],
            "OTHER-LEAGUE")
        self.assertIn(
            "scoringProvenanceSha256",
            mismatch["fitManifest"]["sourceProvenance"])

    def test_origin_dispatch_triggers_route_through_common_c12_gate(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pre = _make_predeclaration(fixture, fixture_cases(fixture))
        for trigger in ("evidence_index", "opportunities", "origin_context"):
            result, diag, calls, kwargs = run_origin_fit(
                predeclaration=pre, trigger=trigger)
            self.assertIsNotNone(result, trigger)
            self.assertEqual(calls, [False, True], trigger)
            self.assertEqual(
                result["releaseCheck"]["predeclarationSha256"],
                pre["predeclarationSha256"], trigger)
            self.assertEqual(
                result["fitManifest"]["manifestSha256"],
                result["releaseCheck"]["manifestSha256"], trigger)
            self.assertTrue(diag["fitResultAvailable"], trigger)
            self.assertIn(kwargs.get("fit_information_cutoff"),
                          (None, "2026-10-31"), trigger)


class OriginReleaseSelectionContractFixtureTest(unittest.TestCase):
    def test_real_origin_opportunities_contract_fixture_and_bound_predeclaration(self):
        """Contract-only in-memory C10b opportunities + C10a labels fixture."""
        histories, team_history = _fit_fixture(45, 10, known=True)
        opportunities = _target_opportunities(
            start=date(2026, 9, 1), n=45,
            players=tuple(f"p{i}" for i in range(10)),
            min_index=14, daily=True)
        through = "2026-10-15"
        cutoff = "2026-10-16T12:00:00+00:00"
        common = dict(
            opportunities=opportunities, production=False,
            fit_information_cutoff=cutoff,
            fit_cutoff_source="contract_fixture_cutoff",
            max_cases=720)
        diagnostics_derived = {}
        derived = calibration.fit_release(
            histories, team_history, STANDARD_WEIGHTS, through,
            diagnostics=diagnostics_derived, **common)
        self.assertIsNotNone(derived)
        self.assertEqual(derived["fitMetadata"]["fitCasesUsed"], 310)
        self.assertEqual(derived["fitMetadata"]["authoritativeFitLabelsUsed"],
                         310)
        self.assertTrue(
            derived["fitMetadata"]["originEvidenceAuthoritative"])
        self.assertEqual(derived["fitMetadata"]["fitStatus"],
                         "fit_authoritative_labels")
        self.assertEqual(derived["replayProvenance"]["mode"],
                         "chronological_origin_known_opportunities")
        self.assertEqual(derived["releaseCheck"]["matchedCaseCount"], 70)
        self.assertFalse(derived["releaseCheck"]["untouchedReleaseCheck"])
        self.assertTrue(derived["releaseCheck"]["historicalRetrospective"])
        bound_pre = copy.deepcopy(derived["selectionGate"]["predeclaration"])
        bound_pre["source"] = CALLER_FROZEN_SOURCE
        bound_pre["frozenBeforeOutcomes"] = True
        bound_pre["historicalOpened"] = False
        bound_pre.pop("predeclarationSha256", None)
        bound_pre["predeclarationSha256"] = \
            replay_origin.canonical_sha256(bound_pre)
        diagnostics = {}
        manifest_identity = {
            "manifestVersion": "c12-fit-manifest-1",
            "manifestSha256": "contract-fixture-caller-manifest",
            "predeclarationSha256": bound_pre["predeclarationSha256"],
        }
        result = calibration.fit_release(
            histories, team_history, STANDARD_WEIGHTS, through,
            predeclaration=bound_pre, diagnostics=diagnostics,
            manifest_identity=manifest_identity,
            league="CONTRACT-LEAGUE", season="2026", roster="CONTRACT-R7",
            **common)
        self.assertIsNotNone(result)
        release = result["releaseCheck"]
        metadata = result["fitMetadata"]
        self.assertTrue(release["untouchedReleaseCheck"])
        self.assertEqual(release["untouchedClaimSource"],
                         "caller_declared_frozen_before_outcomes")
        self.assertFalse(release["historicalRetrospective"])
        self.assertEqual(release["evidenceClass"],
                         "predeclared_release_check")
        self.assertFalse(release["independentPerformanceEstimate"])
        self.assertEqual(
            release["accuracyClaimStatus"],
            "predeclared_release_check_no_real_evidence_declaration")
        self.assertEqual(release["matchedCaseCount"], 70)
        self.assertEqual(len(release["matchedCaseIds"]), 70)
        self.assertTrue(release["frozenPredictionsPreserved"])
        self.assertEqual(release["predeclarationSha256"],
                         bound_pre["predeclarationSha256"])
        self.assertEqual(release["manifestSha256"],
                         result["fitManifest"]["manifestSha256"])
        self.assertTrue(metadata["originEvidenceAuthoritative"])
        self.assertTrue(metadata["authoritativeFitEligible"])
        self.assertFalse(metadata["diagnosticOnly"])
        self.assertEqual(metadata["fitStatus"], "fit_authoritative_labels")
        self.assertEqual(metadata["fitInformationCutoff"], cutoff)
        self.assertEqual(metadata["fitInformationCutoffSource"],
                         "contract_fixture_cutoff")
        self.assertTrue(metadata["authoritativeFitLabelsUsed"] == 310)
        manifest = result["fitManifest"]
        source = manifest["sourceProvenance"]
        self.assertEqual(source["kind"], "origin_aware_opportunities_release")
        self.assertEqual(
            source["opportunitySourceCounts"],
            {calibration_origin.ORIGIN_OPPORTUNITY_SOURCE: 310})
        self.assertEqual(
            source["originContextVersion"],
            calibration_origin.ORIGIN_CONTEXT_VERSION)
        self.assertIsNotNone(source["frozenPregameOpportunityDigest"])
        self.assertEqual(source["scope"]["requestedLeague"],
                         "CONTRACT-LEAGUE")
        self.assertEqual(source["scope"]["requestedRoster"], "CONTRACT-R7")
        self.assertEqual(manifest["candidateConfig"]["boxScoreCountStats"],
                         result["combinedCountSelection"]["selectedStats"])
        self.assertEqual(manifest["configDigests"]["predeclarationSha256"],
                         bound_pre["predeclarationSha256"])
        self.assertEqual(
            result["fitIdentity"]["config"]["manifestIdentity"][
                "manifestSha256"],
            "contract-fixture-caller-manifest")
        self.assertEqual(metadata["fitIdentity"]["cacheKey"],
                         result["fitIdentity"]["cacheKey"])
        scope = result["replayProvenance"]["evidenceScope"]
        self.assertEqual(scope["requestedLeague"], "CONTRACT-LEAGUE")
        self.assertEqual(scope["requestedRoster"], "CONTRACT-R7")
        self.assertEqual(scope["scoringSource"],
                         "caller_supplied_in_memory_scoring")
        self.assertFalse(scope["scoringStrictPointInTime"])
        self.assertTrue(diagnostics["fitResultAvailable"])
        self.assertIsNone(diagnostics["reason"])
        self.assertEqual(diagnostics["gatePassed"],
                         release["gatePassed"])
        self.assertEqual(diagnostics["gateStatus"], release["gateStatus"])
        self.assertTrue(diagnostics["originEvidenceAuthoritative"])
        self.assertEqual(
            diagnostics["opportunitySourceCounts"],
            {calibration_origin.ORIGIN_OPPORTUNITY_SOURCE: 310})
        self.assertEqual(diagnostics["fitManifestSha256"],
                         manifest["manifestSha256"])
        self.assertEqual(diagnostics["fitMetadata"]["fitIdentity"]["cacheKey"],
                         result["fitIdentity"]["cacheKey"])


if __name__ == "__main__":
    unittest.main()
