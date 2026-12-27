"""C12 chronological selection / untouched release-check separation tests.

Fixtures under ``fixtures/c12`` are synthetic contract-only cases.  They have
31 distinct target dates and enough cases for the existing training (150),
development (65) and release-check (65) sample minima, but they are never real
evidence and cannot count toward real coverage, OOF folds or release gates.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import json
import random
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from . import calibration
from .context import TeamHistory
from .test_replay_origin import (
    STANDARD_WEIGHTS, make_row, team_fixture_rows)

FIXTURES = Path(__file__).with_name("fixtures") / "c12"
PRIMARY_FIXTURE = "conflicting-count-arm-cases.json"
CDF_FIXTURE = "cdf-calibration-selection-cases.json"
PRIMARY_SELECTED = ["dreb", "ast", "stl"]


def load_fixture(name):
    with (FIXTURES / name).open() as stream:
        return json.load(stream)


def _day_index(fixture, day):
    start = date.fromisoformat(fixture["split"]["startDate"])
    return (date.fromisoformat(day) - start).days


def _primary_transform(item, actual, trials, fixture, mode):
    if mode in (None, "pass"):
        return actual, trials
    release_start = fixture["split"]["releaseCheckStart"]
    if item["day"] < release_start:
        return actual, trials
    if mode == "conflict":
        day_index = _day_index(fixture, item["day"])
        player_index = int(item["pid"][1:])
        actual = 21.2 + ((day_index + player_index) % 3 - 1) * 0.05
        for stat in PRIMARY_SELECTED:
            if stat in trials:
                trials[stat] = np.asarray([[1.0, 0.2], [1.2, 0.3]], dtype=float)
    elif mode == "stl_brier":
        if "stl" in trials:
            trials["stl"] = np.asarray([[1.0, 0.2], [0.8, 0.25]], dtype=float)
    elif mode == "ast_crps":
        if "ast" in trials:
            trials["ast"] = np.asarray([[1.0, 0.2], [1.2, 0.2]], dtype=float)
    elif mode == "count_errors_only":
        for stat in PRIMARY_SELECTED:
            if stat in trials:
                trials[stat] = np.asarray([[1.0, 0.2], [1.2, 0.3]], dtype=float)
    else:
        raise ValueError(mode)
    return actual, trials


def _cdf_transform(item, actual, trials, fixture, mode):
    if mode == "conflict" and item["day"] >= fixture["split"]["releaseCheckStart"]:
        actual = 26.0
    return actual, trials


def fixture_cases(fixture, *, mode=None, arm_offset=0.0, transform=None,
                  order="sorted"):
    cases = []
    for item in fixture["cases"]:
        actual = float(item["actual"])
        trials = {
            stat: np.asarray(values, dtype=float)
            for stat, values in (item.get("countTrials") or {}).items()}
        if transform is not None:
            actual, trials = transform(item, actual, trials, fixture, mode)
        base = np.asarray(item["base"], dtype=float)
        matchup = np.asarray(item["matchup"], dtype=float)
        empirical = np.asarray(item["empirical"], dtype=float)
        if arm_offset:
            base = base + arm_offset
            matchup = matchup + arm_offset
        cases.append(calibration.Case(
            item["day"], item["pid"], item["game"], float(actual),
            np.sort(base), np.sort(matchup), np.sort(empirical),
            float(item["pitJitter"]), trials,
            provenance=copy.deepcopy(item["provenance"])))
    if order == "reversed":
        cases = list(reversed(cases))
    elif order == "shuffled":
        random.Random(12).shuffle(cases)
    return cases


def fixture_predeclaration(fixture, *, scoring=None):
    weights = scoring or fixture["scoringWeights"]
    cases = fixture_cases(fixture)
    return calibration.predeclare_selection(
        cases, through=fixture["split"]["endDate"], scoring=weights,
        source="fixture_predeclared", frozen_before_outcomes=True,
        synthetic_fixture=True, real_evidence=False)


def run_fit_release(fixture, *, name=PRIMARY_FIXTURE, mode=None,
                    arm_offset=None, predeclaration="auto",
                    transform="primary", order="sorted", scoring=None,
                    allow_diagnostic=False, synthetic_fixture=False,
                    real_evidence=False, failure=None):
    weights = scoring or fixture["scoringWeights"]
    if arm_offset is None:
        arm_offset = fixture["controlledSelection"].get(
            "armPredictionOffset", 0.5)
    transform_fn = _primary_transform if transform == "primary" else _cdf_transform
    base_cases = fixture_cases(
        fixture, mode=mode, arm_offset=0.0, transform=transform_fn,
        order=order)
    arm_cases = (
        fixture_cases(
            fixture, mode=mode, arm_offset=arm_offset, transform=transform_fn,
            order=order)
        if arm_offset else base_cases)
    if predeclaration == "auto":
        predeclaration_value = fixture_predeclaration(fixture, scoring=weights)
    elif predeclaration is True:
        predeclaration_value = fixture_predeclaration(fixture, scoring=weights)
    else:
        predeclaration_value = predeclaration

    calls = []

    def replay_side_effect(*args, **kwargs):
        calls.append(bool(kwargs.get("count_stats")))
        if failure is not None:
            return failure
        if kwargs.get("count_stats"):
            return list(arm_cases)
        return list(base_cases)

    diagnostics = {}
    with mock.patch.object(
            calibration, "replay_cases", side_effect=replay_side_effect):
        result = calibration.fit_release(
            {"fixture": []}, None, weights, fixture["split"]["endDate"],
            predeclaration=predeclaration_value, diagnostics=diagnostics,
            production=False, allow_diagnostic=allow_diagnostic,
            synthetic_fixture=synthetic_fixture,
            real_evidence=real_evidence)
    return result, diagnostics, calls


def build_case_fixture(
        *, base_center, matchup_center, empirical_center, train_actual,
        development_actual, release_actual, count_trials=None, days=31,
        players=10, scoring=None, label_status="authoritative"):
    weights = scoring or STANDARD_WEIGHTS
    start = date(2026, 10, 1)
    offsets = np.asarray(
        [-1.5, -0.9, -0.4, -0.1, 0.1, 0.4, 0.9, 1.5], dtype=float)
    development_start = (start + timedelta(days=17)).isoformat()
    release_start = (start + timedelta(days=24)).isoformat()
    cases = []
    for day_index in range(days):
        day = (start + timedelta(days=day_index)).isoformat()
        for player_index in range(players):
            pid = f"p{player_index}"
            game = f"g{day_index}-{player_index}"
            if day < development_start:
                actual = train_actual
            elif day < release_start:
                actual = development_actual
            else:
                actual = release_actual
            if callable(actual):
                actual = actual(day_index, player_index)
            trials = {}
            for stat, values in (count_trials or {}).items():
                trials[stat] = np.asarray(values, dtype=float)
            provenance = {
                "caseId": f"test|{day}|{pid}|{game}",
                "predictionOrigin": f"{day}T12:00:00+00:00",
                "labelStatus": label_status,
                "labelRevisionId": f"rev-{day}-{pid}",
                "labelRevisionHash": f"hash-{day}-{pid}",
                "scoringVersion": "test",
            }
            cases.append(calibration.Case(
                day, pid, game, float(actual),
                np.sort(base_center + offsets),
                np.sort(matchup_center + offsets),
                np.sort(empirical_center + offsets),
                0.5, trials, provenance=provenance))
    return cases, weights, {
        "startDate": start.isoformat(),
        "endDate": (start + timedelta(days=days - 1)).isoformat(),
        "developmentStart": development_start,
        "releaseCheckStart": release_start,
        "scoringWeights": weights,
    }


def run_cases_fit_release(cases, weights, meta, *, predeclaration="auto"):
    if predeclaration == "auto":
        predeclaration = calibration.predeclare_selection(
            cases, through=meta["endDate"], scoring=weights,
            source="fixture_predeclared", frozen_before_outcomes=True,
            synthetic_fixture=True, real_evidence=False)
    diagnostics = {}

    def replay_side_effect(*args, **kwargs):
        return [copy.deepcopy(case) for case in cases]

    with mock.patch.object(
            calibration, "replay_cases", side_effect=replay_side_effect):
        result = calibration.fit_release(
            {"fixture": []}, None, weights, meta["endDate"],
            predeclaration=predeclaration, diagnostics=diagnostics,
            production=False)
    return result, diagnostics


class CountSelectionChronologyTest(unittest.TestCase):
    def test_audit_probe_development_only_selection_ignores_final_block(self):
        start = date(2026, 10, 1)
        cases = []
        for day_index in range(30):
            day = (start + timedelta(days=day_index)).isoformat()
            for index in range(12):
                trials = {"ast": np.asarray([[1.0, 0.2], [0.8, 0.1]])}
                cases.append(calibration.Case(
                    day, f"p{index}", f"g{day_index}-{index}", 30.0,
                    np.asarray([28.0, 30.0, 32.0]), None,
                    np.asarray([28.0, 30.0, 32.0]), 0.5, trials))
        bounds = calibration.date_boundaries(cases)
        self.assertEqual(bounds, ("2026-10-18", "2026-10-24"))
        selected, metrics = calibration.choose_count_stats(cases)
        self.assertEqual(selected, ["ast"])
        self.assertEqual(metrics["ast"]["developmentCases"], 72)
        self.assertEqual(metrics["ast"]["developmentCrps"], [1.0, 0.8])
        self.assertEqual(metrics["ast"]["developmentBrierAtLeastOneOrTwo"],
                         [0.2, 0.1])
        self.assertTrue(metrics["ast"]["passed"])
        # Mutating only the final/holdout block count errors must not move
        # selection: the old implementation flipped ast -> [].
        final_block = [case for case in cases if case.day >= bounds[1]]
        for case in final_block:
            case.count_trials["ast"] = np.asarray([[1.0, 0.2], [1.2, 0.3]])
        selected_mutated, metrics_mutated = calibration.choose_count_stats(cases)
        self.assertEqual(selected_mutated, ["ast"])
        self.assertEqual(metrics_mutated["ast"]["developmentCrps"], [1.0, 0.8])
        self.assertEqual(metrics_mutated["ast"]["developmentCases"], 72)

    def test_development_only_count_channels_rare_and_combined_arms(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pass_cases = fixture_cases(
            fixture, transform=_primary_transform)
        conflict_cases = fixture_cases(
            fixture, mode="conflict", transform=_primary_transform)
        pass_pre = fixture_predeclaration(fixture)
        selected, trials = calibration.choose_count_stats(
            pass_cases, predeclaration=pass_pre)
        self.assertEqual(selected, PRIMARY_SELECTED)
        self.assertTrue(trials["ast"]["passed"])
        self.assertTrue(trials["dreb"]["passed"])
        self.assertTrue(trials["stl"]["rare"])
        self.assertTrue(trials["stl"]["passed"])
        self.assertFalse(trials["oreb"]["passed"])
        self.assertIn("CRPS", trials["oreb"]["reason"])
        self.assertFalse(trials["blk"]["passed"])
        self.assertTrue(trials["blk"]["rare"])
        self.assertIn("BRIER", trials["blk"]["reason"])
        self.assertFalse(trials["tov"]["passed"])
        for entry in trials.values():
            self.assertEqual(entry["selectionRole"], "development")
            self.assertFalse(entry["selectionUsesReleaseCheckOutcomes"])
        mutated_selected, mutated_trials = calibration.choose_count_stats(
            conflict_cases, predeclaration=pass_pre)
        self.assertEqual(mutated_selected, selected)
        for stat in trials:
            if "developmentCrps" in trials[stat]:
                self.assertEqual(
                    mutated_trials[stat]["developmentCrps"],
                    trials[stat]["developmentCrps"])
        # Insufficient development samples are reported explicitly, not
        # silently selected.
        small = [case for case in pass_cases if int(case.pid[1:]) < 2]
        selected_small, trials_small = calibration.choose_count_stats(small)
        self.assertEqual(selected_small, [])
        self.assertEqual(
            trials_small["ast"]["reason"], "INSUFFICIENT_DEVELOPMENT_CASES")


class FitReleaseReleaseGateTest(unittest.TestCase):
    def test_predeclaration_records_chronology_identity_minima_and_grid(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pre = fixture_predeclaration(fixture)
        self.assertEqual(pre["version"],
                         calibration.SELECTION_PRECLARATION_VERSION)
        self.assertEqual(pre["selectionGateVersion"],
                         calibration.SELECTION_GATE_VERSION)
        self.assertEqual(pre["scoringVersion"],
                         calibration.scoring_version(
                             fixture["scoringWeights"]))
        self.assertEqual(pre["splits"]["developmentStart"], "2026-10-18")
        self.assertEqual(pre["splits"]["releaseCheckStart"], "2026-10-25")
        self.assertLess(pre["splits"]["developmentStart"],
                        pre["splits"]["releaseCheckStart"])
        self.assertEqual({
            key: pre["splits"][key]["caseCount"]
            for key in ("training", "development", "releaseCheck")},
            {"training": 170, "development": 70, "releaseCheck": 70})
        self.assertEqual(pre["sampleMinima"], {
            "training": 150, "development": 65, "releaseCheck": 65})
        first_case = pre["splits"]["training"]["cases"][0]
        for field in ("caseId", "gameId", "playerId", "targetDate",
                      "predictionOrigin", "outcomeId", "labelStatus",
                      "scoringVersion", "modelVersion"):
            self.assertIn(field, first_case)
        self.assertIn("releaseCheckStart", pre["fitCutoffs"])
        self.assertEqual(pre["fitCutoffs"]["deploymentRefitThrough"],
                         "2026-10-31")
        self.assertEqual(pre["metricGrid"]["thresholdQuantiles"],
                         list(calibration.SCORE_GRID_QUANTILES))
        self.assertEqual(pre["tolerances"], calibration.GATE_TOLERANCES)
        self.assertIn("drawCount", pre["seeds"])
        self.assertEqual(
            pre["predeclarationSha256"],
            calibration.replay_origin.canonical_sha256({
                key: value for key, value in pre.items()
                if key != "predeclarationSha256"}))
        json.dumps(pre)

    def test_conflicting_arm_freezes_manifest_and_failed_gate_retains_default(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pass_result, pass_diag, pass_calls = run_fit_release(
            fixture, mode="pass")
        conflict_result, conflict_diag, conflict_calls = run_fit_release(
            fixture, mode="conflict")
        self.assertIsNotNone(pass_result)
        self.assertIsNotNone(conflict_result)
        self.assertEqual(pass_calls, [False, True])
        self.assertEqual(conflict_calls, [False, True])
        self.assertEqual(pass_result["countStats"], PRIMARY_SELECTED)
        self.assertEqual(pass_result["boxScoreCountStats"], PRIMARY_SELECTED)
        self.assertFalse(pass_result["matchupEnabled"])
        self.assertEqual(pass_result["historicalWeight"], 0.0)
        self.assertFalse(pass_result["calibrated"])
        pass_release = pass_result["releaseCheck"]
        self.assertTrue(pass_release["gatePassed"])
        self.assertEqual(pass_release["gateStatus"],
                         "CANDIDATE_PASSED_RELEASE_GATE")
        self.assertFalse(pass_release["retainedDefault"])
        self.assertTrue(pass_release["frozenPredictionsPreserved"])
        self.assertLess(
            pass_release["candidateMetrics"]["crps"],
            pass_release["referenceMetrics"]["crps"])
        self.assertLessEqual(
            pass_release["candidateMetrics"]["thresholdBrier"],
            pass_release["referenceMetrics"]["thresholdBrier"])
        self.assertTrue(pass_release["syntheticFixture"])
        self.assertFalse(pass_release["independentPerformanceEstimate"])
        self.assertEqual(pass_release["evidenceClass"],
                         "synthetic_fixture_contract_only")
        self.assertEqual(pass_release["accuracyClaimStatus"],
                         "not_real_evidence_synthetic_fixture_only")
        self.assertTrue(pass_diag["gatePassed"])

        # Only release-check actual/count errors changed.  Selection, candidate
        # config, thresholds, CDF choice, manifest and frozen predictions must
        # be byte-for-byte identical; only final metrics/gate decision change.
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
            pass_result["releaseCheck"]["frozenPredictionsPreserved"], True)
        self.assertEqual(
            pass_result["releaseCheck"]["frozenPredictionDigests"]
            if "frozenPredictionDigests" in pass_result["releaseCheck"]
            else pass_result["fitManifest"]["releaseCheckFrozenPredictions"],
            conflict_result["fitManifest"]["releaseCheckFrozenPredictions"])
        self.assertEqual(
            pass_result["countTrials"], conflict_result["countTrials"])
        self.assertEqual(
            pass_result["combinedCountSelection"],
            conflict_result["combinedCountSelection"])
        self.assertEqual(pass_result["scoreThresholds"],
                         conflict_result["scoreThresholds"])

        # Losing holdout retains the existing default prior configuration.
        conflict_release = conflict_result["releaseCheck"]
        self.assertFalse(conflict_release["gatePassed"])
        self.assertEqual(
            conflict_release["gateStatus"],
            "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED")
        self.assertTrue(conflict_release["retainedDefault"])
        self.assertEqual(conflict_result["countStats"], [])
        self.assertEqual(conflict_result["boxScoreCountStats"], [])
        self.assertFalse(conflict_result["matchupEnabled"])
        self.assertEqual(conflict_result["historicalWeight"], 0.0)
        self.assertFalse(conflict_result["calibrated"])
        self.assertIsNone(conflict_result["cdf"])
        self.assertEqual(
            conflict_release["candidateConfig"]["countStats"],
            PRIMARY_SELECTED)
        self.assertEqual(conflict_release["releasedConfig"]["countStats"], [])
        failed_rules = {
            rule["rule"] for rule in conflict_release["rules"]
            if rule["applicable"] and not rule["passed"]}
        self.assertIn("countChannels", failed_rules)
        self.assertIn("combinedCountArm", failed_rules)
        self.assertNotEqual(
            pass_release["candidateMetrics"],
            conflict_release["candidateMetrics"])
        self.assertEqual(pass_result["deploymentRefit"]["performed"], False)
        self.assertFalse(conflict_diag["gatePassed"])
        self.assertEqual(conflict_diag["gateStatus"],
                         "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED")
        json.dumps(pass_result)
        json.dumps(conflict_result)

    def test_individual_arms_can_be_selected_without_combined_count_arm(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        result, diagnostics, _ = run_fit_release(
            fixture, mode="pass", arm_offset=2.0)
        self.assertIsNotNone(result)
        self.assertFalse(result["combinedCountSelection"][
            "combinedCountArmSelected"])
        self.assertEqual(
            result["combinedCountSelection"]["reason"],
            "COMBINED_COUNT_ARM_NOT_BETTER_ON_DEVELOPMENT")
        self.assertEqual(result["countStats"], [])
        self.assertEqual(result["boxScoreCountStats"], PRIMARY_SELECTED)
        self.assertTrue(result["releaseCheck"]["gatePassed"])
        combined_rule = next(
            rule for rule in result["releaseCheck"]["rules"]
            if rule["rule"] == "combinedCountArm")
        self.assertFalse(combined_rule["applicable"])
        self.assertTrue(combined_rule["passed"])
        self.assertEqual(
            result["releaseCheck"]["releasedConfig"]["countStats"], [])
        self.assertEqual(
            result["releaseCheck"]["releasedConfig"]["boxScoreCountStats"],
            PRIMARY_SELECTED)
        self.assertFalse(result["releaseCheck"]["retainedDefault"])
        self.assertTrue(diagnostics["gatePassed"])

    def test_legacy_diagnostic_cohort_excluded_and_preserved(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        base_cases = fixture_cases(fixture, transform=_primary_transform)
        legacy_case = next(
            case for case in base_cases
            if case.day >= fixture["split"]["releaseCheckStart"])
        legacy_case.provenance["labelStatus"] = "legacy_diagnostic"
        legacy_id = legacy_case.provenance["caseId"]
        arm_cases = fixture_cases(
            fixture, arm_offset=0.5, transform=_primary_transform)
        for case in arm_cases:
            if case.provenance["caseId"] == legacy_id:
                case.provenance["labelStatus"] = "legacy_diagnostic"
        authoritative = [
            case for case in base_cases
            if case.provenance["labelStatus"] == "authoritative"]
        pre = calibration.predeclare_selection(
            authoritative, through=fixture["split"]["endDate"],
            scoring=fixture["scoringWeights"],
            source="fixture_predeclared", frozen_before_outcomes=True,
            synthetic_fixture=True)
        diagnostics = {}

        def replay_side_effect(*args, **kwargs):
            return list(arm_cases if kwargs.get("count_stats") else base_cases)
        with mock.patch.object(
                calibration, "replay_cases", side_effect=replay_side_effect):
            result = calibration.fit_release(
                {"fixture": []}, None, fixture["scoringWeights"],
                fixture["split"]["endDate"], predeclaration=pre,
                diagnostics=diagnostics, production=False)
        self.assertIsNotNone(result)
        cohorts = result["selectionGate"]["diagnosticCohorts"]
        self.assertEqual(cohorts["legacyDiagnosticCases"], 1)
        self.assertEqual(
            cohorts["excludedCaseIdsByStatus"]["legacy_diagnostic"],
            [legacy_id])
        self.assertNotIn(legacy_id, result["releaseCheck"]["matchedCaseIds"])
        self.assertEqual(result["releaseCheck"]["matchedCaseCount"], 69)
        self.assertTrue(result["releaseCheck"]["gatePassed"])

    def test_rare_brier_and_individual_channel_release_gate_failures(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pass_result, _, _ = run_fit_release(fixture, mode="pass")
        for mode, part, reason in (
                ("stl_brier", "stl", "RELEASE_CHECK_BRIER_NOT_NON_WORSENING"),
                ("ast_crps", "ast", "RELEASE_CHECK_CRPS_NOT_NON_WORSENING")):
            result, diagnostics, _ = run_fit_release(fixture, mode=mode)
            release = result["releaseCheck"]
            channel_rule = next(
                rule for rule in release["rules"]
                if rule["rule"] == "countChannels")
            self.assertFalse(channel_rule["passed"])
            entry = next(
                item for item in channel_rule["stats"]
                if item["stat"] == part)
            self.assertFalse(entry["passed"])
            self.assertEqual(entry["reason"], reason)
            self.assertEqual(
                result["fitManifest"]["manifestSha256"],
                pass_result["fitManifest"]["manifestSha256"])
            self.assertFalse(release["gatePassed"])
            self.assertEqual(result["countStats"], [])
            self.assertTrue(diagnostics["releasedFallbackRetained"])

    def test_count_errors_only_mutation_keeps_frozen_predictions_and_flips_gate(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        pass_result, _, _ = run_fit_release(fixture, mode="pass")
        result, _, _ = run_fit_release(fixture, mode="count_errors_only")
        self.assertEqual(
            result["fitManifest"]["manifestSha256"],
            pass_result["fitManifest"]["manifestSha256"])
        self.assertEqual(
            result["releaseCheck"]["candidateMetrics"],
            pass_result["releaseCheck"]["candidateMetrics"])
        self.assertEqual(result["releaseCheck"]["referenceMetrics"],
                         pass_result["releaseCheck"]["referenceMetrics"])
        self.assertFalse(result["releaseCheck"]["gatePassed"])
        self.assertEqual(result["countStats"], [])
        self.assertTrue(result["releaseCheck"]["frozenPredictionsPreserved"])

    def test_cdf_fixed_earlier_split_and_separate_deployment_refit(self):
        fixture = load_fixture(CDF_FIXTURE)
        pass_result, _, _ = run_fit_release(
            fixture, name=CDF_FIXTURE, mode="pass", transform="cdf",
            arm_offset=0.0)
        conflict_result, _, _ = run_fit_release(
            fixture, name=CDF_FIXTURE, mode="conflict", transform="cdf",
            arm_offset=0.0)
        self.assertIsNotNone(pass_result)
        self.assertTrue(pass_result["calibrated"])
        self.assertIsNotNone(pass_result["cdf"])
        pass_release = pass_result["releaseCheck"]
        self.assertTrue(pass_release["gatePassed"])
        self.assertTrue(pass_release["candidateConfig"]["calibrated"])
        self.assertEqual(
            pass_release["candidateConfig"]["cdfFrozenMapSha256"],
            pass_result["selectionGate"]["selection"][
                "baselineFitSelection"]["config"][
                    "cdfFrozenMapSha256"])
        selection_detail = pass_result["selectionGate"]["selection"][
            "baselineFitSelection"]["detail"]
        assessment = selection_detail["calibrationAssessment"]
        self.assertTrue(assessment["fixedEarlierSplit"])
        self.assertEqual(assessment["mapFitRole"], "training_only")
        self.assertEqual(assessment["mapFitCases"], 170)
        self.assertEqual(assessment["assessedOn"], "development")
        self.assertEqual(assessment["assessedCases"], 70)
        self.assertTrue(assessment["selected"])
        self.assertTrue(any(
            rule["rule"] == "cdfCalibration" and rule["applicable"]
            and rule["passed"] for rule in pass_release["rules"]))

        # Confirm the frozen map was fitted on training+development only and
        # the deployment refit uses the later cutoff separately.
        cases = fixture_cases(fixture, transform=_cdf_transform)
        pre = fixture_predeclaration(fixture)
        train, development, release = calibration._partition_cases(cases, pre)
        self.assertEqual(len(train), 170)
        self.assertEqual(len(development), 70)
        self.assertEqual(len(release), 70)
        expected_train_only = calibration.training_map(train, False, 0.0)
        expected_frozen = calibration.training_map(
            train + development, False, 0.0)
        expected_deployment = calibration.training_map(cases, False, 0.0)
        self.assertEqual(
            assessment["mapTrainOnlySha256"],
            calibration.replay_origin.canonical_sha256(
                calibration._json_safe(expected_train_only)))
        self.assertEqual(
            pass_result["fitManifest"]["candidateConfig"]["cdfFrozenMap"],
            expected_frozen)
        self.assertEqual(pass_result["cdf"], expected_deployment)
        self.assertNotEqual(
            pass_result["fitManifest"]["candidateConfig"]["cdfFrozenMap"],
            expected_deployment)
        deployment = pass_result["deploymentRefit"]
        self.assertTrue(deployment["performed"])
        self.assertTrue(deployment["conditionalOnFixedSelectionPolicy"])
        self.assertTrue(deployment["usesReleaseCheckOutcomes"])
        self.assertEqual(deployment["fitCutoff"], "2026-10-31")
        self.assertEqual(
            deployment["performanceClaim"], "none_requires_future_outcomes")
        self.assertFalse(deployment["releaseCheckMetricsDescribeDeploymentRefit"])
        self.assertEqual(
            deployment["frozenSelectionMapSha256"],
            pass_result["fitManifest"]["candidateConfig"][
                "cdfFrozenMapSha256"])
        self.assertEqual(
            deployment["deploymentCdfSha256"],
            calibration.replay_origin.canonical_sha256(
                calibration._json_safe(expected_deployment)))

        # Mutating only release outcomes flips the gate and retains default,
        # but the frozen CDF decision/map and manifest are unchanged.
        self.assertEqual(
            pass_result["fitManifest"]["manifestSha256"],
            conflict_result["fitManifest"]["manifestSha256"])
        self.assertEqual(
            pass_result["fitManifest"]["candidateConfig"]["cdfFrozenMapSha256"],
            conflict_result["fitManifest"]["candidateConfig"][
                "cdfFrozenMapSha256"])
        self.assertTrue(
            conflict_result["releaseCheck"]["candidateConfig"]["calibrated"])
        self.assertFalse(conflict_result["releaseCheck"]["gatePassed"])
        self.assertEqual(
            conflict_result["releaseCheck"]["gateStatus"],
            "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED")
        self.assertFalse(conflict_result["calibrated"])
        self.assertIsNone(conflict_result["cdf"])
        self.assertFalse(conflict_result["deploymentRefit"]["performed"])
        self.assertEqual(
            conflict_result["deploymentRefit"]["reason"],
            "DEFAULT_PRIOR_RETAINED")
        self.assertTrue(any(
            rule["rule"] == "cdfCalibration" and rule["applicable"]
            and not rule["passed"]
            for rule in conflict_result["releaseCheck"]["rules"]))

    def test_matchup_and_historical_weight_frozen_across_final_mutation(self):
        for kwargs, expected in (
                (dict(base_center=22.0, matchup_center=22.5,
                      empirical_center=16.0), "matchup"),
                (dict(base_center=22.0, matchup_center=22.0,
                      empirical_center=23.0), "weight")):
            cases, weights, meta = build_case_fixture(
                train_actual=22.0, development_actual=22.8,
                release_actual=22.8, **kwargs)
            pass_result, _ = run_cases_fit_release(cases, weights, meta)
            self.assertIsNotNone(pass_result)
            if expected == "matchup":
                self.assertTrue(pass_result["matchupEnabled"])
                self.assertEqual(pass_result["historicalWeight"], 0.0)
            else:
                self.assertTrue(pass_result["historicalWeight"] > 0.0)
            self.assertTrue(pass_result["releaseCheck"]["gatePassed"])
            # Mutate only release-check actual outcomes.
            mutated = [
                replace(case, actual=21.2)
                if case.day >= meta["releaseCheckStart"] else case
                for case in cases]
            conflict_result, _ = run_cases_fit_release(
                mutated, weights, meta)
            self.assertEqual(
                pass_result["fitManifest"]["manifestSha256"],
                conflict_result["fitManifest"]["manifestSha256"])
            self.assertFalse(conflict_result["releaseCheck"]["gatePassed"])
            self.assertTrue(
                conflict_result["releaseCheck"]["candidateConfig"][
                    "matchupEnabled"] or
                conflict_result["releaseCheck"]["candidateConfig"][
                    "historicalWeight"] > 0)
            self.assertFalse(conflict_result["matchupEnabled"])
            self.assertEqual(conflict_result["historicalWeight"], 0.0)
            self.assertEqual(
                pass_result["scoreThresholds"],
                conflict_result["scoreThresholds"])

    def test_insufficient_samples_and_weakened_predeclaration_fail_closed(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        cases = fixture_cases(fixture, transform=_primary_transform)
        # Fewer than 21 distinct dates -> no predeclaration/date blocks.
        short_dates = [case for case in cases if case.day < "2026-10-16"]

        def short_replay(*args, **kwargs):
            return list(short_dates)
        short_diag = {}
        with mock.patch.object(
                calibration, "replay_cases", side_effect=short_replay):
            short_result = calibration.fit_release(
                {"fixture": []}, None, fixture["scoringWeights"],
                "2026-10-15", diagnostics=short_diag, production=False)
        self.assertIsNone(short_result)
        self.assertEqual(short_diag["reason"], "INSUFFICIENT_LABEL_DATE_BLOCKS")
        self.assertTrue(short_diag["releasedFallbackRetained"])

        # Development below 65 while training >=150 and release >=65.
        no_dev_release = [
            case for case in cases
            if not ("2026-10-18" <= case.day < "2026-10-25")
            or case.pid in {f"p{i}" for i in range(4)}]
        # This actually has 4 players * 7 dev days = 28 < 65 and release 70.
        def no_dev_replay(*args, **kwargs):
            return list(no_dev_release)
        diag_dev = {}
        with mock.patch.object(
                calibration, "replay_cases", side_effect=no_dev_replay):
            result_dev = calibration.fit_release(
                {"fixture": []}, None, fixture["scoringWeights"],
                "2026-10-31", diagnostics=diag_dev, production=False,
                predeclaration=None)
        self.assertIsNone(result_dev)
        self.assertEqual(diag_dev["reason"], "INSUFFICIENT_DEVELOPMENT_SAMPLE")

        # Release-check below 65 while training/development adequate.
        no_release = [
            case for case in cases
            if case.day < "2026-10-25"
            or case.pid in {f"p{i}" for i in range(4)}]
        diag_release = {}
        def no_release_replay(*args, **kwargs):
            return list(no_release)
        with mock.patch.object(
                calibration, "replay_cases", side_effect=no_release_replay):
            result_release = calibration.fit_release(
                {"fixture": []}, None, fixture["scoringWeights"],
                "2026-10-31", diagnostics=diag_release, production=False,
                predeclaration=None)
        self.assertIsNone(result_release)
        self.assertEqual(
            diag_release["reason"], "INSUFFICIENT_RELEASE_CHECK_SAMPLE")

        # Caller cannot lower the predeclared minima to force a result.
        weakened = fixture_predeclaration(fixture)
        weakened["sampleMinima"]["development"] = 5
        weakened.pop("predeclarationSha256", None)
        weakened["predeclarationSha256"] = \
            calibration.replay_origin.canonical_sha256(weakened)
        weakened_result, weakened_diag, _ = run_fit_release(
            fixture, mode="pass", predeclaration=weakened)
        self.assertIsNone(weakened_result)
        self.assertEqual(
            weakened_diag["reason"], "PREDECLARATION_SAMPLE_MINIMA_REDUCED")

    def test_diagnostic_label_cohorts_are_separate_from_authoritative_gate(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        # Mark two release cases provisional: excluded from authoritative
        # selection/gate sample and preserved in diagnostic cohort report.
        base_cases = fixture_cases(fixture, transform=_primary_transform)
        provisional_ids = []
        for case in base_cases:
            if (case.day >= fixture["split"]["releaseCheckStart"]
                    and len(provisional_ids) < 2):
                case.provenance["labelStatus"] = "provisional"
                provisional_ids.append(case.provenance["caseId"])
        arm_cases = fixture_cases(
            fixture, arm_offset=0.5, transform=_primary_transform)
        for case in arm_cases:
            if case.provenance["caseId"] in provisional_ids:
                case.provenance["labelStatus"] = "provisional"
        # A predeclaration built from the authoritative fixture rejects the
        # membership mismatch rather than silently dropping frozen cases.
        pre = fixture_predeclaration(fixture)
        diagnostics = {}

        def replay_side_effect(*args, **kwargs):
            return list(arm_cases if kwargs.get("count_stats") else base_cases)
        with mock.patch.object(
                calibration, "replay_cases", side_effect=replay_side_effect):
            result = calibration.fit_release(
                {"fixture": []}, None, fixture["scoringWeights"],
                fixture["split"]["endDate"], predeclaration=pre,
                diagnostics=diagnostics, production=False)
        self.assertIsNone(result)
        self.assertEqual(diagnostics["reason"],
                         "PREDECLARATION_CASE_ID_MISMATCH")
        # With a predeclaration built from the authoritative subset (68
        # release cases still >=65), the provisional cohort is excluded and
        # reported separately while the replay still returns both cohorts.
        authoritative_cases = [
            case for case in base_cases
            if case.provenance["labelStatus"] == "authoritative"]
        pre_auth = calibration.predeclare_selection(
            authoritative_cases, through=fixture["split"]["endDate"],
            scoring=fixture["scoringWeights"],
            source="fixture_predeclared", frozen_before_outcomes=True,
            synthetic_fixture=True)
        diag = {}

        def replay_auth(*args, **kwargs):
            return list(arm_cases if kwargs.get("count_stats") else base_cases)
        with mock.patch.object(
                calibration, "replay_cases", side_effect=replay_auth):
            result = calibration.fit_release(
                {"fixture": []}, None, fixture["scoringWeights"],
                fixture["split"]["endDate"], predeclaration=pre_auth,
                diagnostics=diag, production=False)
        self.assertIsNotNone(result)
        release = result["releaseCheck"]
        self.assertEqual(release["matchedCaseCount"], 68)
        for case_id in provisional_ids:
            self.assertNotIn(case_id, release["matchedCaseIds"])
        cohorts = result["selectionGate"]["diagnosticCohorts"]
        self.assertEqual(cohorts["provisionalCases"], 2)
        self.assertEqual(cohorts["authoritativeCases"], 308)
        self.assertEqual(
            sorted(cohorts["excludedCaseIdsByStatus"]["provisional"]),
            sorted(provisional_ids))
        self.assertTrue(release["gatePassed"])

    def test_report_labels_historical_retrospective_diagnostic_and_no_false_claim(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        result, diagnostics, _ = run_fit_release(
            fixture, mode="pass", predeclaration=None)
        self.assertIsNotNone(result)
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
        self.assertIn("retrospective", result["legacyDiagnostics"][
            "holdoutFieldRole"])
        self.assertEqual(
            result["deploymentRefit"]["performanceClaim"],
            "none_requires_future_outcomes")
        self.assertFalse(diagnostics["untouchedReleaseCheck"])
        self.assertTrue(diagnostics["historicalRetrospective"])

        # Public fit() also labels a derived historical split as retrospective;
        # a failed CDF gate defaults back to the prior configuration.
        cdf_fixture = load_fixture(CDF_FIXTURE)
        conflict_cases = fixture_cases(
            cdf_fixture, mode="conflict", transform=_cdf_transform)
        fit_diag = {}
        fit_result = calibration.fit(
            conflict_cases, cdf_fixture["split"]["endDate"],
            diagnostics=fit_diag, scoring=cdf_fixture["scoringWeights"])
        self.assertIsNotNone(fit_result)
        self.assertEqual(
            fit_result["releaseCheck"]["evidenceClass"],
            "historical_retrospective_diagnostic")
        self.assertFalse(fit_result["releaseCheck"]["gatePassed"])
        self.assertFalse(fit_result["calibrated"])
        self.assertFalse(fit_diag["untouchedReleaseCheck"])

    def test_multiple_scoring_configurations_have_distinct_identity(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        standard = dict(fixture["scoringWeights"])
        bonus = {**standard, "bonus_pt_40p": 3.0, "bonus_ast_15p": 3.0,
                 "tf": -0.5, "ff": -1.0}
        results = []
        for weights in (standard, bonus, standard):
            result, diagnostics, _ = run_fit_release(
                fixture, mode="pass", scoring=weights)
            self.assertIsNotNone(result)
            self.assertEqual(
                result["releaseCheck"]["scoringVersion"],
                calibration.scoring_version(weights))
            self.assertEqual(
                result["selectionGate"]["predeclaration"]["scoringVersion"],
                calibration.scoring_version(weights))
            results.append(result)
        self.assertNotEqual(
            results[0]["fitManifest"]["scoringVersion"],
            results[1]["fitManifest"]["scoringVersion"])
        self.assertNotEqual(
            results[0]["fitManifest"]["manifestSha256"],
            results[1]["fitManifest"]["manifestSha256"])
        self.assertEqual(results[0], results[2])

    def test_repeat_deterministic_origin_order(self):
        fixture = load_fixture(PRIMARY_FIXTURE)
        first, _, _ = run_fit_release(fixture, mode="pass", order="sorted")
        second, _, _ = run_fit_release(fixture, mode="pass", order="reversed")
        third, _, _ = run_fit_release(fixture, mode="pass", order="shuffled")
        self.assertEqual(first, second)
        self.assertEqual(first, third)
        self.assertEqual(
            first["fitManifest"]["manifestSha256"],
            third["fitManifest"]["manifestSha256"])
        # Selection frozen digests cover sorted identities and arrays.
        self.assertEqual(
            first["fitManifest"]["selectionFrozenPredictions"],
            third["fitManifest"]["selectionFrozenPredictions"])

    def test_actual_replay_cases_fit_release_normal_call_with_fixture(self):
        # Real replay_cases path (no mock) on a deterministic in-memory
        # fixture with 45 days x 10 players and verified period counts.
        start = date(2026, 9, 1)
        histories = {f"p{i}": [] for i in range(10)}
        team_rows = []
        for day_index in range(45):
            day = start + timedelta(days=day_index)
            game = f"g{day_index}"
            team_rows.extend(team_fixture_rows(game, day.isoformat()))
            for player_index, pid in enumerate(histories):
                row = make_row(
                    day.isoformat(), game=game, player=pid, team="DEN",
                    opponent="LAL", fgm=6 + player_index % 3, fga=15,
                    ast=3 + player_index % 4, stl=player_index % 2,
                    blk=player_index % 3, tov=1 + player_index % 2)
                row["periodCounts"] = {
                    stat: [0, 0, value, 0, 0]
                    for stat, value in (
                        ("oreb", row["oreb"]), ("dreb", row["dreb"]),
                        ("ast", row["ast"]), ("stl", row["stl"]),
                        ("blk", row["blk"]), ("tov", row["tov"]))}
                histories[pid].append(row)
        diagnostics = {}
        result = calibration.fit_release(
            histories, TeamHistory(team_rows), STANDARD_WEIGHTS,
            "2026-10-15", production=False, diagnostics=diagnostics)
        self.assertIsNotNone(result)
        self.assertEqual(diagnostics["reason"], None)
        self.assertEqual(result["trainCases"], 170)
        self.assertEqual(result["validationCases"], 70)
        self.assertEqual(result["holdoutCases"], 70)
        self.assertEqual(result["fitManifest"]["version"],
                         calibration.FIT_MANIFEST_VERSION)
        self.assertEqual(
            result["fitManifest"]["predeclaration"]["version"],
            calibration.SELECTION_PRECLARATION_VERSION)
        self.assertFalse(result["releaseCheck"]["untouchedReleaseCheck"])
        self.assertTrue(result["releaseCheck"]["historicalRetrospective"])
        self.assertEqual(
            result["releaseCheck"]["evidenceClass"],
            "historical_retrospective_diagnostic")
        self.assertEqual(
            result["releaseCheck"]["accuracyClaimStatus"],
            "no_independent_accuracy_claim_retrospective_diagnostic")
        self.assertFalse(
            result["releaseCheck"]["independentPerformanceEstimate"])
        self.assertIn(
            "RETROSPECTIVE_RELEASE_CHECK_DIAGNOSTIC",
            result["replayProvenance"]["approximationLabels"])
        self.assertEqual(
            result["deploymentRefit"]["performanceClaim"],
            "none_requires_future_outcomes")
        # Integrated C10a label resolver labels blank legacy known_from rows
        # as legacy_diagnostic rather than unlabelled; both remain diagnostic
        # cohorts and never authoritative release-gate evidence.
        self.assertEqual(
            result["selectionGate"]["diagnosticCohorts"][
                "legacyDiagnosticCases"], 310)
        self.assertEqual(
            result["selectionGate"]["diagnosticCohorts"][
                "unlabelledCompatibilityCases"], 0)
        json.dumps(result)

    def test_fit_public_path_mutation_invariance_and_deployment_refit(self):
        fixture = load_fixture(CDF_FIXTURE)
        pass_cases = fixture_cases(fixture, transform=_cdf_transform)
        conflict_cases = fixture_cases(
            fixture, mode="conflict", transform=_cdf_transform)
        pass_result = calibration.fit(
            pass_cases, fixture["split"]["endDate"],
            scoring=fixture["scoringWeights"])
        conflict_result = calibration.fit(
            conflict_cases, fixture["split"]["endDate"],
            scoring=fixture["scoringWeights"])
        self.assertIsNotNone(pass_result)
        self.assertTrue(pass_result["calibrated"])
        self.assertTrue(pass_result["releaseCheck"]["gatePassed"])
        self.assertIsNotNone(pass_result["cdf"])
        self.assertEqual(
            pass_result["fitManifest"]["manifestSha256"],
            conflict_result["fitManifest"]["manifestSha256"])
        self.assertFalse(conflict_result["releaseCheck"]["gatePassed"])
        self.assertFalse(conflict_result["calibrated"])
        self.assertIsNone(conflict_result["cdf"])
        self.assertEqual(
            pass_result["releaseCheck"]["candidateConfig"]["cdfFrozenMap"],
            conflict_result["releaseCheck"]["candidateConfig"][
                "cdfFrozenMap"])
        self.assertTrue(pass_result["deploymentRefit"]["performed"])
        self.assertTrue(pass_result["deploymentRefit"]["usesReleaseCheckOutcomes"])
        self.assertEqual(
            pass_result["deploymentRefit"]["performanceClaim"],
            "none_requires_future_outcomes")


if __name__ == "__main__":
    unittest.main()
