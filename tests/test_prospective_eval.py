"""Regression tests for the prospective-2027 envelope, metrics and runner.

Covers synthetic envelope loading/selection, metric parity with the Task 2
formulas (CRPS, median MAE, coverage/width, strict-beat Brier), weighted
common-matched comparisons with repeated origins, paired week-block bootstrap
reproducibility, coverage denominators across forecast/outcome categories,
contract-store evaluation (normal pair, official zero, candidate-only debut,
diagnostic provenance), and a bounded check against the retained Task 2
envelope when local data is available.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENVELOPE_FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "envelope"
CONTRACT_FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "contract"

from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402


def _env():
    return pe.load_envelope(ENVELOPE_FIXTURE)


def _draws(center, spread, seed, n=320):
    rng = np.random.default_rng(seed)
    return center + rng.normal(0.0, spread, size=n)


def _fixture_forecasts(env, cases, *, candidate_offset=0.0):
    forecasts = {}
    for arm, offset in (("released_baseline", 0.0),
                        ("recent_workload", candidate_offset)):
        arm_map = {}
        for case in cases:
            f = env.features_for(case)
            seed = int(pc.sha256_canonical(
                {"fixture": arm, "case": case["caseKey"]})[:8], 16)
            arm_map[case["caseKey"]] = {
                "status": "issued",
                "fpts": _draws(f["fptsCenter"] + offset, 7.0, seed),
                "minutes": _draws(f["minutesCenter"], 5.0, seed + 1),
            }
        forecasts[arm] = arm_map
    return forecasts


class MetricFormulaTest(unittest.TestCase):
    def test_crps_matches_empirical_definition(self):
        draws = np.array([[1.0, 2.0, 3.0, 4.0]])
        actual = np.array([2.5])
        # E|X-y| = (1.5+0.5+0.5+1.5)/4 = 1.0
        # 0.5 E|X-X'| = 0.5 * (sum pairwise |xi-xj| / 16)
        pairwise = sum(abs(a - b) for a in draws[0] for b in draws[0])
        expected = 1.0 - 0.5 * pairwise / 16.0
        flat = pe.fpts_flat_metrics(draws, actual)
        self.assertAlmostEqual(flat["fptsCrps"][0], expected, places=12)

    def test_constant_draws_crps_is_absolute_error(self):
        draws = np.full((1, 320), 10.0)
        flat = pe.fpts_flat_metrics(draws, np.array([13.5]))
        self.assertAlmostEqual(flat["fptsCrps"][0], 3.5, places=12)
        self.assertAlmostEqual(flat["fptsMedianMae"][0], 3.5, places=12)
        self.assertEqual(flat["fptsCoverage50"][0], 0.0)
        self.assertEqual(flat["fptsCoverage80"][0], 0.0)

    def test_coverage_and_width_use_central_intervals(self):
        draws = np.arange(100, dtype=float).reshape(1, 100)
        flat = pe.fpts_flat_metrics(draws, np.array([50.0]))
        self.assertAlmostEqual(flat["fptsCoverage50"][0], 1.0)
        self.assertAlmostEqual(flat["fptsCoverage80"][0], 1.0)
        q25, q75 = np.quantile(draws[0], [0.25, 0.75])
        self.assertAlmostEqual(flat["fptsWidth50"][0], q75 - q25, places=12)
        # actual=10 is inside the central 80% interval [9.9, 89.1] but
        # outside the central 50% interval [24.75, 74.25].
        flat = pe.fpts_flat_metrics(draws, np.array([10.0]))
        self.assertAlmostEqual(flat["fptsCoverage50"][0], 0.0)
        self.assertAlmostEqual(flat["fptsCoverage80"][0], 1.0)

    def test_strict_brier_tie_does_not_beat(self):
        # All draws exactly at threshold -> P(FPTS > t) = 0; actual == t does
        # not beat the threshold -> outcome 0 -> zero Brier.
        threshold = 10.6
        draws = np.full((1, 320), threshold)
        flat = pe.fpts_flat_metrics(draws, np.array([threshold]))
        self.assertAlmostEqual(flat["meanBrier"][0], 0.0, places=12)
        # Only the first threshold (10.6) is beaten by actual=10.61; the other
        # three thresholds are not, so mean Brier = 1/4.
        flat = pe.fpts_flat_metrics(draws, np.array([threshold + 0.01]))
        self.assertAlmostEqual(
            flat["meanBrier"][0], 1.0 / len(pc.THRESHOLDS), places=12)
        # Half the draws beat the threshold, actual beats it.
        draws = np.concatenate([np.full(160, threshold + 1.0),
                                np.full(160, threshold)]).reshape(1, -1)
        flat = pe.fpts_flat_metrics(draws, np.array([threshold + 2.0]))
        # Only the beaten threshold contributes 0.25; mean over 4 thresholds.
        self.assertAlmostEqual(
            flat["meanBrier"][0], 0.25 / len(pc.THRESHOLDS), places=12)
        # meanBrier is the mean over the frozen threshold grid: all draws at
        # 12.0 beat only the 10.6 threshold and the actual is also 12.0, so
        # the probability and outcome agree at every threshold.
        draws = np.full((1, 320), 12.0)
        flat = pe.fpts_flat_metrics(draws, np.array([12.0]))
        self.assertAlmostEqual(flat["meanBrier"][0], 0.0, places=12)

    def test_minutes_metrics(self):
        draws = np.full((2, 320), 20.0)
        draws[1] = 40.0
        flat = pe.minutes_flat_metrics(draws, np.array([25.0, 30.0]))
        self.assertAlmostEqual(flat["minutesMedianMae"][0], 5.0)
        self.assertAlmostEqual(flat["minutesMedianMae"][1], 10.0)
        self.assertEqual(flat["minutesCoverage50"][0], 0.0)
        self.assertEqual(flat["minutesCoverage80"][1], 0.0)

    def test_weighted_mean_uses_case_weights(self):
        values = np.array([1.0, 3.0])
        weights = np.array([1.0, 3.0])
        self.assertAlmostEqual(pe.weighted_mean(values, weights), 2.5)
        self.assertIsNone(pe.weighted_mean(np.array([]), np.array([])))


class EnvelopeFixtureTest(unittest.TestCase):
    def test_fixture_counts_and_identity(self):
        env = _env()
        self.assertEqual(len(env.cases), 7)
        self.assertEqual(len(env.outcomes), 6)
        expected = json.loads((ENVELOPE_FIXTURE / "expected.json").read_text())
        self.assertEqual(expected["caseCount"], 7)
        self.assertEqual(expected["distinctOutcomes"], 6)
        self.assertEqual(expected["authoritativePlayedOutcomes"], 4)
        self.assertEqual(expected["isoWeeks"], ["2026-W53", "2027-W01"])
        self.assertEqual(pc.sha256_file(ENVELOPE_FIXTURE / "cases.jsonl"),
                         expected["casesSha256"])
        self.assertEqual(pc.sha256_file(ENVELOPE_FIXTURE / "outcomes.jsonl"),
                         expected["outcomesSha256"])
        # Repeated origins of one outcome share a playerGameKey and differ by
        # canonical case key and origin slot.
        repeated = [case for case in env.cases
                    if case["playerId"] == "1641707"]
        self.assertEqual(len(repeated), 2)
        self.assertEqual(len({case["playerGameKey"] for case in repeated}), 1)
        self.assertEqual({case["canonicalCase"]["originSlot"]
                          for case in repeated},
                         {"H3@2027-01-01T17:00:00Z",
                          "H24@2026-12-31T20:00:00Z"})
        self.assertEqual(sorted({case["caseWeight"] for case in repeated}),
                         [0.5])

    def test_features_and_outcomes(self):
        env = _env()
        cases = env.select(blocks=["diagnostic"])
        features = env.features_for(cases[0])
        self.assertEqual(features["position"], "SF")
        self.assertEqual(len(features["priorMinutes"]), 5)
        vector = env.feature_vector(cases[0])
        self.assertEqual(len(vector), len(env.feature_columns))
        self.assertEqual(env.actual_for(cases[0]), (34.0, 31.0))
        dnp = [case for case in cases if case["playerId"] == "1626156"][0]
        self.assertEqual(env.outcome_for(dnp)["outcomeState"],
                         pc.OUTCOME_VERIFIED_DNP)
        self.assertEqual(env.actual_for(dnp), (None, None))

    def test_select_filters_and_deterministic_sampling(self):
        env = _env()
        self.assertEqual(len(env.select(target_start="2027-01-01",
                                        target_end="2027-01-02")), 2)
        self.assertEqual(len(env.select(lead_offsets=[0])), 1)
        limited = env.select(limit=3, sample_seed="test-seed")
        again = env.select(limit=3, sample_seed="test-seed")
        self.assertEqual([c["caseKey"] for c in limited],
                         [c["caseKey"] for c in again])
        ordered = env.select(limit=3)
        self.assertEqual([c["targetDate"] for c in ordered],
                         sorted(c["targetDate"] for c in ordered))
        dnp_only = env.select(cohorts=["dummy"])  # no such field -> empty
        self.assertEqual(dnp_only, [])
        self.assertEqual(len(env.select(where=lambda c: c["playerId"] == "101108")), 1)


class RunnerTest(unittest.TestCase):
    def test_coverage_denominators_and_common_matched_set(self):
        env = _env()
        cases = env.select(blocks=["diagnostic"])
        outcomes = {case["playerGameKey"]: env.outcome_for(case)
                    for case in cases}
        forecasts = _fixture_forecasts(env, cases)
        scorecard = pe.evaluate_forecasts(
            cases, forecasts, outcomes,
            control_arm="released_baseline",
            candidate_arms=["recent_workload"])
        meta = scorecard["metadata"]
        self.assertEqual(meta["caseCount"], 7)
        self.assertEqual(meta["distinctOutcomes"], 6)
        self.assertEqual(meta["authoritativeCases"], 5)
        self.assertEqual(meta["authoritativeOutcomes"], 4)
        self.assertEqual(meta["isoWeeks"], 2)
        self.assertEqual(meta["drawCount"], 320)
        self.assertEqual(meta["weekKeys"], ["2026-W53", "2027-W01"])
        cov = scorecard["coverage"]["released_baseline"]
        self.assertEqual(cov["outcomeStates"], {
            "verified_played": 5, "verified_dnp": 1, "pending": 0,
            "missing": 0, "unverified": 1})
        self.assertEqual(cov["forecastCategories"]["issued"], 7)
        self.assertEqual(cov["forecastAvailableOnAuthoritative"], 5)
        self.assertEqual(cov["forecastAvailableRate"], 1.0)
        common = scorecard["arms"]["released_baseline"]["common"]
        self.assertEqual(common["counts"]["cases"], 5)
        self.assertEqual(common["counts"]["distinctOutcomes"], 4)
        self.assertEqual(common["counts"]["isoWeeks"], 2)
        # Repeated origins of outcome 1641707 carry weight 0.5 each.
        self.assertAlmostEqual(common["counts"]["weightSum"], 4.0, places=12)
        self.assertEqual(scorecard["arms"]["released_baseline"]
                         ["standalone"]["counts"]["cases"], 5)
        self.assertEqual(scorecard["arms"]["recent_workload"]
                         ["standalone"]["counts"]["cases"], 5)

    def test_missing_forecasts_and_categories(self):
        env = _env()
        cases = env.select(blocks=["diagnostic"])
        outcomes = {case["playerGameKey"]: env.outcome_for(case)
                    for case in cases}
        forecasts = _fixture_forecasts(env, cases)
        first = cases[0]["caseKey"]
        second = cases[1]["caseKey"]
        third = cases[2]["caseKey"]
        absent = cases[5]["caseKey"]
        # Arm has a missing row, an abstention, a fallback and an official zero.
        arm = forecasts["recent_workload"]
        del arm[first]
        arm[second] = {"status": "abstained",
                       "reason": pc.REASON_ABSTAINED_NO_HISTORY}
        arm[third] = {"status": "fallback", "reason": "fallback_pooled",
                      "fpts": np.full(320, 12.0),
                      "minutes": np.full(320, 20.0)}
        arm[absent] = {"status": "official_status_zero",
                       "reason": pc.REASON_OFFICIAL_ZERO,
                       "fpts": np.zeros(320), "minutes": np.zeros(320)}
        scorecard = pe.evaluate_forecasts(
            cases, forecasts, outcomes,
            control_arm="released_baseline",
            candidate_arms=["recent_workload"])
        cov = scorecard["coverage"]["recent_workload"]
        cats = cov["forecastCategories"]
        self.assertEqual(cats["missing"], 1)
        self.assertEqual(cats["abstained"], 1)
        self.assertEqual(cats["fallback"], 1)
        self.assertEqual(cats["official_zero"], 1)
        # Common matched: authoritative played cases where both arms carry a
        # result.  Authoritative cases: 101108 (missing on candidate),
        # 1641705 (fallback result on candidate), 1641707 H24, 1641707 H3,
        # 1641708 -> 4 cases / 3 distinct outcomes.
        contrast = scorecard["contrasts"]["recent_workload - released_baseline"]
        self.assertEqual(contrast["counts"]["cases"], 4)
        self.assertEqual(contrast["counts"]["distinctOutcomes"], 3)
        # Release eligibility: fixture mappings without provenance kind are
        # treated as serving-ish; abstained/missing never count.
        self.assertLess(cov["forecastAvailableRate"], 1.0)

    def test_diagnostic_provenance_is_counted_separately(self):
        env = _env()
        cases = env.select(blocks=["diagnostic"])
        outcomes = {case["playerGameKey"]: env.outcome_for(case)
                    for case in cases}
        forecasts = _fixture_forecasts(env, cases)
        for arm in forecasts:
            for key in forecasts[arm]:
                forecasts[arm][key].update({
                    "diagnostic": True,
                    "provenanceKind": "retrospective_diagnostic"})
        scorecard = pe.evaluate_forecasts(
            cases, forecasts, outcomes,
            control_arm="released_baseline",
            candidate_arms=["recent_workload"])
        cov = scorecard["coverage"]["released_baseline"]
        self.assertEqual(cov["forecastCategories"]["diagnostic"], 7)
        self.assertEqual(cov["forecastCategories"]["issued"], 0)
        self.assertEqual(cov["releaseEligibleRate"], 0.0)
        # Diagnostic results still provide matched performance.
        contrast = scorecard["contrasts"]["recent_workload - released_baseline"]
        self.assertEqual(contrast["counts"]["cases"], 5)
        self.assertFalse(scorecard["labels"]["activationAllowed"])

    def test_paired_bootstrap_is_reproducible_and_ordered(self):
        env = _env()
        cases = env.select(blocks=["diagnostic"])
        outcomes = {case["playerGameKey"]: env.outcome_for(case)
                    for case in cases}
        forecasts = _fixture_forecasts(env, cases, candidate_offset=0.5)
        first = pe.evaluate_forecasts(
            cases, forecasts, outcomes, control_arm="released_baseline",
            candidate_arms=["recent_workload"])
        second = pe.evaluate_forecasts(
            cases, forecasts, outcomes, control_arm="released_baseline",
            candidate_arms=["recent_workload"])
        contrast = first["contrasts"]["recent_workload - released_baseline"]
        again = second["contrasts"]["recent_workload - released_baseline"]
        self.assertEqual(contrast["bootstrap"]["weekBlock"],
                         again["bootstrap"]["weekBlock"])
        self.assertEqual(contrast["bootstrap"]["playerCluster"],
                         again["bootstrap"]["playerCluster"])
        boot = contrast["bootstrap"]["weekBlock"]
        self.assertEqual(boot["blocks"], 2)
        self.assertEqual(boot["replicates"], pc.BOOTSTRAP_REPLICATES)
        self.assertEqual(boot["seed"], pc.BOOTSTRAP_SEED)
        crps = boot["metrics"]["fptsCrps"]
        self.assertLessEqual(crps["lower95"], crps["upper95"])
        # Point estimate equals the weighted mean of per-case CRPS differences
        # computed independently.
        mask = np.array([env.outcome_for(c)["outcomeState"]
                         == pc.OUTCOME_VERIFIED_PLAYED for c in cases])
        matched = [c for c, keep in zip(cases, mask) if keep]
        self.assertEqual(len(matched), 5)
        weights = np.array([case["caseWeight"] for case in matched])
        actual = np.array([env.actual_for(case)[0] for case in matched])
        left = np.stack([forecasts["recent_workload"][c["caseKey"]]["fpts"]
                         for c in matched])
        right = np.stack([forecasts["released_baseline"][c["caseKey"]]["fpts"]
                          for c in matched])
        left_crps = pe.fpts_flat_metrics(left, actual)["fptsCrps"]
        right_crps = pe.fpts_flat_metrics(right, actual)["fptsCrps"]
        expected_point = float((weights * (left_crps - right_crps)).sum()
                               / weights.sum())
        self.assertAlmostEqual(crps["point"], expected_point, places=10)
        self.assertAlmostEqual(contrast["point"]["fptsCrps"], expected_point,
                               places=10)
        # Relative CRPS change is (candidate - control) / control * 100.
        control_crps = float((weights * right_crps).sum() / weights.sum())
        candidate_crps = float((weights * left_crps).sum() / weights.sum())
        self.assertAlmostEqual(contrast["relativeFptsCrpsPct"],
                               100.0 * (candidate_crps - control_crps)
                               / control_crps, places=9)

    def test_by_block_breakdown_and_tables(self):
        env = _env()
        cases = env.select(blocks=["diagnostic"])
        outcomes = {case["playerGameKey"]: env.outcome_for(case)
                    for case in cases}
        forecasts = _fixture_forecasts(env, cases)
        scorecard = pe.evaluate_forecasts(
            cases, forecasts, outcomes, control_arm="released_baseline",
            candidate_arms=["recent_workload"])
        self.assertEqual(list(scorecard["byBlock"]), ["diagnostic"])
        block = scorecard["byBlock"]["diagnostic"]
        self.assertIn("released_baseline", block["arms"])
        self.assertIn("recent_workload - released_baseline",
                      block["contrasts"])
        text = pe.render_scorecard_tables(scorecard)
        self.assertIn("Coverage (full eligible cohort)", text)
        self.assertIn("Paired contrasts", text)
        self.assertIn("recent_workload - released_baseline", text)
        self.assertIn("diagnostic", text)
        with tempfile.TemporaryDirectory() as td:
            written = pe.write_scorecard(scorecard, directory=td)
            self.assertTrue(Path(written["scorecardJson"]).exists())
            self.assertTrue(Path(written["scorecardTables"]).exists())
            loaded = json.loads(
                Path(written["scorecardJson"]).read_text())
            self.assertEqual(
                loaded["metadata"]["caseCount"],
                scorecard["metadata"]["caseCount"])


class StoreEvaluationTest(unittest.TestCase):
    def test_contract_example_store_grades_normal_pair_zero_and_abstention(self):
        env = _env()
        # The three contract example cases are the first three envelope cases:
        # normal pair (101108), official zero (1626156), candidate-only debut
        # (1641705).
        cases = env.select(blocks=["diagnostic"],
                           where=lambda c: c["playerId"] in (
                               "101108", "1626156", "1641705"))
        self.assertEqual(len(cases), 3)
        outcomes = {case["playerGameKey"]: env.outcome_for(case)
                    for case in cases}
        bundle = pc.build_example_bundle()
        with tempfile.TemporaryDirectory() as td:
            pc.append_forecast_records(td, bundle["records"],
                                       manifest=bundle["manifest"])
            scorecard = pe.evaluate_store(
                td, cases, outcomes, control_arm="released_baseline",
                candidate_arms=["recent_workload"])
        base = scorecard["coverage"]["released_baseline"]
        cand = scorecard["coverage"]["recent_workload"]
        self.assertEqual(base["cases"], 3)
        self.assertEqual(base["authoritativeCases"], 2)
        self.assertEqual(base["forecastCategories"]["issued"], 1)
        self.assertEqual(base["forecastCategories"]["official_zero"], 1)
        self.assertEqual(base["forecastCategories"]["abstained"], 1)
        self.assertEqual(cand["forecastCategories"]["issued"], 2)
        self.assertEqual(cand["forecastCategories"]["official_zero"], 1)
        self.assertEqual(cand["forecastCategories"]["abstained"], 0)
        # Candidate-only debut: matched pair only on the normal case.
        contrast = scorecard["contrasts"]["recent_workload - released_baseline"]
        self.assertEqual(contrast["counts"]["cases"], 1)
        self.assertEqual(contrast["counts"]["distinctOutcomes"], 1)
        # Fixture provenance is never release-eligible.
        self.assertEqual(base["releaseEligibleRate"], 0.0)
        self.assertEqual(cand["releaseEligibleRate"], 0.0)

    def test_retrospective_diagnostic_store_from_envelope(self):
        env = _env()
        cases = env.select(blocks=["diagnostic"],
                           where=lambda c: c["playerId"] in (
                               "101108", "1641705", "1641708"))
        outcomes = {case["playerGameKey"]: env.outcome_for(case)
                    for case in cases}
        manifest = pe.retrospective_manifest(
            ["released_baseline", "recent_workload"],
            artifact_versions={"released_baseline": "quarter-role-closing-6",
                               "recent_workload": "recent-workload-ref-1"},
            source_hashes={"fixture:envelope":
                           pc.sha256_file(ENVELOPE_FIXTURE / "cases.jsonl")})
        records = []
        for arm, offset in (("released_baseline", 0.0),
                            ("recent_workload", 0.5)):
            for case in cases:
                f = env.features_for(case)
                seed = int(pc.sha256_canonical(
                    {"retro": arm, "case": case["caseKey"]})[:8], 16)
                records.append(pe.build_retrospective_record(
                    manifest, case, arm,
                    _draws(f["fptsCenter"] + offset, 6.0, seed),
                    _draws(f["minutesCenter"], 4.0, seed + 1),
                    model_version="test-model",
                    source="tests.test_prospective_eval"))
        with tempfile.TemporaryDirectory() as td:
            result = pc.append_forecast_records(
                td, records, manifest=manifest,
                now="2026-12-30T18:00:00Z")
            self.assertEqual(result["appended"], 6)
            replay = pc.append_forecast_records(
                td, records, manifest=manifest,
                now="2026-12-30T18:01:00Z")
            self.assertEqual(replay["appended"], 0)
            self.assertEqual(replay["replayed"], 6)
            scorecard = pe.evaluate_store(
                td, cases, outcomes, control_arm="released_baseline",
                candidate_arms=["recent_workload"])
        cov = scorecard["coverage"]["recent_workload"]
        self.assertEqual(cov["forecastCategories"]["diagnostic"], 3)
        self.assertEqual(cov["forecastCategories"]["issued"], 0)
        self.assertEqual(cov["releaseEligibleRate"], 0.0)
        self.assertEqual(cov["provenanceKinds"],
                         {"retrospective_diagnostic": 3})
        self.assertEqual(
            scorecard["contrasts"]["recent_workload - released_baseline"]
            ["counts"]["cases"], 3)
        self.assertEqual(scorecard["labels"]["activationAllowed"], False)


class RetainedDataTest(unittest.TestCase):
    @unittest.skipUnless(
        (pe.DEFAULT_RETRO_ROOT / "dataset" / "cases.jsonl.gz").exists(),
        "retained Task 2 retrospective data not present")
    def test_bounded_retrospective_slice(self):
        env = pe.load_retrospective_envelope(
            blocks=["diagnostic_repeat"], lead_offsets=[1], limit=24,
            sample_seed="test-prospective-eval")
        self.assertEqual(len(env.cases), 24)
        self.assertTrue(all(c["evidenceRole"] == "diagnostic"
                            for c in env.cases))
        self.assertTrue(all(c["block"] == "diagnostic_repeat"
                            for c in env.cases))
        self.assertTrue(all(c["leadOffsetDays"] == 1 for c in env.cases))
        self.assertTrue(all("canonicalCase" in c for c in env.cases))
        self.assertEqual(env.features.shape[0], 24)
        self.assertEqual(env.features.shape[1], len(env.feature_columns))
        case = env.cases[0]
        self.assertEqual(case["canonicalCase"]["slotName"], "R1")
        self.assertTrue(case["canonicalCase"]["caseKey"].endswith(
            f"|R1@{pc.iso_utc(case['origin'])}"))
        outcome = env.outcome_for(case)
        self.assertIn(outcome["outcomeState"], pc.OUTCOME_STATES)
        features = env.features_for(case)
        self.assertEqual(len(features), len(env.feature_columns))
        self.assertTrue(any(value is not None for value in features.values()))
        # Repeat the same selection: identical bounded slice.
        again = pe.load_retrospective_envelope(
            blocks=["diagnostic_repeat"], lead_offsets=[1], limit=24,
            sample_seed="test-prospective-eval")
        self.assertEqual([c["caseKey"] for c in env.cases],
                         [c["caseKey"] for c in again.cases])

    @unittest.skipUnless(
        (pe.DEFAULT_TASK2_PREDICTIONS).exists(),
        "retained Task 2 predictions not present")
    def test_retained_predictions_are_lazy_paired_arms(self):
        env = pe.load_retrospective_envelope(
            blocks=["confirmation"], lead_offsets=[1], limit=6,
            sample_seed="test-retained", include_features=False)
        retained = env.retained_predictions(
            ["recent_workload", "hmm_current"], verify=False)
        key = pe.eval_key(env.cases[0])
        recent = retained.status("recent_workload", key)
        hmm = retained.status("hmm_current", key)
        self.assertTrue(recent["present"])
        self.assertTrue(hmm["present"])
        self.assertEqual(recent["fpts"].shape, (pc.DRAW_COUNT,))
        self.assertEqual(recent["minutes"].shape, (pc.DRAW_COUNT,))
        self.assertEqual(recent["drawIds"], list(range(pc.DRAW_COUNT)))
        normalized = retained.as_forecast_results("hmm_current", [key])
        self.assertEqual(normalized[key]["provenanceKind"],
                         "retrospective_diagnostic")
        self.assertTrue(normalized[key]["diagnostic"])


if __name__ == "__main__":
    unittest.main()
