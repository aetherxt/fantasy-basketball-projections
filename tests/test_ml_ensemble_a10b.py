"""A10b corrective tests: exact CRPS optimizer, pipeline, sampler and gate.

All ensemble packages used by these tests are synthetic contract fixtures
(``syntheticOnly=True`` / ``notRealEvidence=True``); no real evidence, fitted
model, activation or performance claim is produced.  Tests that need the
dependency-integrated A10a/A04a/A16a/A17a modules skip cleanly on a bare
baseline track and run in the dependency-integrated verification tree.
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay

FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" / "a10b" /
                "a10b_synthetic_fixture.json")

try:
    from . import ml_ensemble_evidence as mee
    from . import ml_prediction_contract as mpc
    from . import scoring_line as sl
    from . import result_evidence as rev  # noqa: F401
    HAVE_DEPS = all((
        hasattr(mee, "validate_ensemble_package"),
        hasattr(mee, "build_synthetic_evidence_package"),
        hasattr(replay, "make_fit_manifest"),
        hasattr(mpc, "build_fallback_metadata"),
        hasattr(sl, "score_box_arrays"),
    ))
except Exception:  # pragma: no cover - bare baseline track
    mee = None
    mpc = None
    sl = None
    HAVE_DEPS = False

PRIMARY_WEIGHTS = dict(mr.PRIMARY_WEIGHTS)
PRIMARY_VERSION = mr.PRIMARY_SCORING_VERSION


def _fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _package(kind="score_only"):
    return mee.build_synthetic_evidence_package(ensemble_kind=kind)


def _records(package, *, component_id=None, target_date=None, player_id=None,
             game_id=None, origin=None, fold=None):
    found = []
    component_ids = ([component_id] if component_id is not None
                     else list(package["components"]))
    for cid in component_ids:
        bundle = package["components"][cid]
        for record in bundle["cases"]:
            if target_date is not None and record["targetDate"] != target_date:
                continue
            if player_id is not None and record["playerId"] != player_id:
                continue
            if game_id is not None and record["gameId"] != game_id:
                continue
            if origin is not None and record["origin"] != origin:
                continue
            if fold is not None and int(record["fold"]) != int(fold):
                continue
            found.append((cid, bundle, record))
    return found


def _one_record(package, **kwargs):
    records = _records(package, **kwargs)
    assert len(records) == 1, f"expected one record for {kwargs}, got {len(records)}"
    return records[0]


def _replace_outcome_line(record, line, weights):
    minutes = record["outcome"].get("minutes", 32.5)
    actual = float(sl.score_scoring_line(line, weights, minutes=minutes))
    record["outcome"]["boxScore"] = {
        field: int(line[field]) for field in model_module.COUNTS}
    record["outcome"]["actualScore"] = actual
    record["outcome"]["actual"] = actual


def _rebuild_manifest(component_id, fold, fit_cutoff, *, training_ids=None,
                      date_from=mf.SPLIT_TRAINING[0], date_to=None,
                      extra_cutoffs=None):
    if date_to is None:
        date_to = replay.resolve_cutoff(
            fit_cutoff, label="fit cutoff")["latestIncludedDate"]
    if training_ids is None:
        training_ids = [
            "synthetic_training_outcome|2025-12-01|ptrain|gtrain"]
        if isinstance(fold, int) and fold > 1:
            for prior in range(1, min(fold, 5)):
                for spec in mee._synthetic_case_specs():
                    if int(spec["fold"]) == prior:
                        oid = mf.outcome_id(
                            spec["targetDate"], spec["gameId"], spec["playerId"])
                        if oid not in training_ids:
                            training_ids.append(oid)
    return mee._synthetic_fit_manifest(
        component_id=component_id, fold=fold, fit_cutoff=fit_cutoff,
        training_ids=training_ids, date_from=date_from, date_to=date_to,
        extra_cutoffs=extra_cutoffs)


def _set_fit_manifest_for_case(package, *, target_date, player_id, game_id,
                               manifest, component_id=None, origin=None):
    for _, _, record in _records(
            package, component_id=component_id, target_date=target_date,
            player_id=player_id, game_id=game_id, origin=origin):
        record["fitManifest"] = copy.deepcopy(manifest)
        record["trainingCutoff"] = manifest["fitInformationCutoff"]
        record["calibrationCutoff"] = manifest.get(
            "calibrationInformationCutoff", manifest["fitInformationCutoff"])
        record["artifactCutoffs"] = copy.deepcopy(
            manifest.get("artifactCutoffs") or {})
        prediction = record.get("prediction")
        if isinstance(prediction, dict):
            prediction["trainingCutoff"] = manifest["fitInformationCutoff"]
    return package


def _make_direct_fallback_valid(package, *, target_date="2026-10-05",
                                player_id="pdevmulti", game_id="gdevm1"):
    for _, _, record in _records(
            package, component_id="task2_direct_score",
            target_date=target_date, player_id=player_id, game_id=game_id):
        pred = record["prediction"]
        scores = [float(value) for value in pred["scoreDraws"]]
        meta = mpc.build_fallback_metadata(
            source="empirical_donor_fallback",
            version="synthetic-donor-1",
            reason="component_unavailable_donor_fallback",
            usable_draw_count=len(scores),
            scoring_version=PRIMARY_VERSION,
            scoring_weights=PRIMARY_WEIGHTS,
            delegated_to_released=False)
        pred["status"] = "fallback"
        pred["reason"] = meta["reason"]
        pred["coverage"] = {
            "status": "fallback", "reason": meta["reason"],
            "fallback": copy.deepcopy(meta),
        }
        pred["fallbackMetadata"] = copy.deepcopy(meta)
        pred.pop("predictionOutcome", None)
        pred["predictionOutcome"] = mpc.build_prediction_outcome(
            pred, scoring_weights=PRIMARY_WEIGHTS)
        assert pred["predictionOutcome"]["status"] == "fallback"


class NumericOptimizerTests(unittest.TestCase):
    def test_hand_crps_mixture_ties_and_bounded_pair_expectations(self):
        fixture = _fixture()
        hand = fixture["handMixture"]
        draws = [np.asarray(hand["componentDraws"][key], dtype=float)
                 for key in ("A", "B")]
        weights = {"A": hand["mixtureWeights"]["A"],
                   "B": hand["mixtureWeights"]["B"]}
        case = {
            "caseId": "synthetic_hand", "outcomeId": "synthetic_out",
            "actual": hand["actual"], "officialZeroOverride": False,
            "caseWeight": 1.0,
            "components": {
                "A": {"available": True, "status": "usable",
                      "scoreDraws": draws[0]},
                "B": {"available": True, "status": "usable",
                      "scoreDraws": draws[1]},
            },
            "outcomeLine": None,
        }
        metrics = me.mixture_case_metrics(
            case, weights, thresholds=tuple(hand["strictThresholds"]))["metrics"]
        explicit = mr.empirical_crps([0.0, 6.0, 6.0, 10.0], hand["actual"])
        self.assertAlmostEqual(metrics["crps"], hand["expectedCrps"], places=12)
        self.assertAlmostEqual(explicit, hand["expectedCrps"], places=12)
        for threshold, expected in hand["strictBeatProbabilities"].items():
            self.assertAlmostEqual(
                metrics["strictBeatProbabilities"][float(threshold)],
                expected, places=12)
        self.assertAlmostEqual(metrics["strictBeatBrier"],
                               hand["strictBeatBrier"], places=12)
        # Ties are exact in pair expectations and strict > ties do not beat.
        x = np.array([0.0, 5.0, 5.0, 10.0])
        y = np.array([5.0, 5.0, 7.0])
        brute = float(np.mean(np.abs(x[:, None] - y[None, :])))
        self.assertAlmostEqual(me.pair_expectation_sorted(x, y), brute, places=12)
        self.assertAlmostEqual(me.pair_expectation_batched(x, y, batch_size=1),
                               brute, places=12)
        matrix = me.pair_expectation_matrix([x, y], batch_size=1)
        self.assertAlmostEqual(matrix[0, 1], brute, places=12)
        self.assertAlmostEqual(matrix[1, 0], brute, places=12)
        self.assertAlmostEqual(matrix[0, 0],
                               float(np.mean(np.abs(x[:, None] - x[None, :]))),
                               places=12)
        full_matrix = me.pair_expectation_matrix([x, y], batch_size=None)
        np.testing.assert_allclose(matrix, full_matrix, atol=1e-12)
        # Unequal mixture weights: explicit mixture-distribution CRPS.
        wA, wB = 0.25, 0.75
        atoms = [(0.0, wA / 2.0), (10.0, wA / 2.0), (6.0, wB)]
        actual = 5.0
        expected = sum(p * abs(v - actual) for v, p in atoms)
        pair_term = sum(
            p * q * abs(v - u)
            for v, p in atoms for u, q in atoms)
        expected_crps = expected - 0.5 * pair_term
        unequal_metrics = me.mixture_case_metrics(
            case, {"A": wA, "B": wB}, thresholds=(5.0,))["metrics"]
        self.assertAlmostEqual(unequal_metrics["crps"], expected_crps, places=12)
        tie = fixture["tieExample"]
        tie_draws = np.asarray(tie["draws"], dtype=float)
        strict = mr.threshold_probabilities(
            tie_draws, [tie["threshold"]], strict=True)[tie["threshold"]]
        non_strict = mr.threshold_probabilities(
            tie_draws, [tie["threshold"]], strict=False)[tie["threshold"]]
        self.assertAlmostEqual(strict, tie["strictBeatProbability"], places=12)
        self.assertAlmostEqual(non_strict, tie["nonStrictProbability"], places=12)
        tie_metrics = mr.case_score_metrics(
            tie_draws, tie["actual"], [tie["threshold"]], strict=True)
        self.assertAlmostEqual(tie_metrics["strictBeatBrier"],
                               (tie["strictBeatProbability"]) ** 2, places=12)

    def test_optimizer_small_weights_all_zero_one_and_deterministic(self):
        fixture = _fixture()
        example = fixture["weightsExample"]
        zero = np.asarray(example["componentDraws"]["zero_model"], dtype=float)
        ten = np.asarray(example["componentDraws"]["ten_model"], dtype=float)
        A = me.a_terms([zero, ten], example["actual"])
        B = me.pair_expectation_matrix([zero, ten])
        solution = me.optimize_from_ab(A, B, 0.0)
        np.testing.assert_allclose(
            solution["weights"],
            [example["expectedOptimalWeights"]["zero_model"],
             example["expectedOptimalWeights"]["ten_model"]], atol=1e-5)
        self.assertAlmostEqual(solution["objective"],
                               example["expectedOptimalCrps"], places=4)
        grid = me.simplex_grid(2, step=0.05)
        grid_values = [me.mean_crps_objective(row, A, B) for row in grid]
        self.assertLessEqual(solution["objective"],
                             float(np.min(grid_values)) + 1e-6)
        # All weight on one (dominated) component.
        dom_A = me.a_terms([zero, ten],
                           example["allWeightOnOneComponentActual"])
        dom_sol = me.optimize_from_ab(dom_A, B, 0.0)
        self.assertAlmostEqual(dom_sol["weights"][0], 0.0, places=6)
        self.assertAlmostEqual(dom_sol["weights"][1], 1.0, places=6)
        self.assertAlmostEqual(dom_sol["objective"], 0.0, places=8)
        # Penalty values and projected-simplex fallback.
        for lam in (0.0, 0.01 * 5.0, 0.05 * 5.0, 0.10 * 5.0):
            first = me.optimize_from_ab(A, B, lam)
            second = me.optimize_from_ab(A, B, lam)
            self.assertTrue(first["success"])
            np.testing.assert_allclose(first["weights"], second["weights"],
                                       atol=0.0)
            self.assertAlmostEqual(float(first["weights"].sum()), 1.0, places=12)
            self.assertTrue(np.all(first["weights"] >= 0.0))
        fallback = me.optimize_from_ab(A, B, 0.0, method="projected_simplex")
        np.testing.assert_allclose(
            fallback["weights"], solution["weights"], atol=1e-4)
        self.assertTrue(fallback["success"])
        with self.assertRaises(ValueError):
            me.optimize_from_ab(A, B, -1.0)
        projected = me.project_simplex(np.array([0.2, -0.3, 0.9]))
        self.assertAlmostEqual(float(projected.sum()), 1.0, places=12)
        self.assertTrue(np.all(projected >= 0.0))
        with self.assertRaises(ValueError):
            me.mean_crps_objective(np.array([0.5]), A, B)

    def test_penalized_objective_penalizes_distance_from_equal(self):
        A = np.array([10.0, 0.0])
        B = np.zeros((2, 2))
        equal = me.penalized_objective(np.array([0.5, 0.5]), A, B, 1.0)
        one = me.penalized_objective(np.array([1.0, 0.0]), A, B, 1.0)
        self.assertAlmostEqual(equal, 5.0, places=12)
        self.assertAlmostEqual(one, 10.0 + 0.5, places=12)
        sol = me.optimize_from_ab(A, B, 1.0)
        self.assertTrue(bool(sol["success"]))
        self.assertLessEqual(sol["objective"], equal + 1e-8)


@unittest.skipUnless(HAVE_DEPS, "dependency-integrated A10a/A04a/A16a tree required")
class PipelineIntegrationTests(unittest.TestCase):
    def assertPipelineRejects(self, package, code, **kwargs):
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            me.run_package_pipeline(
                package, bootstrap_replicates=5,
                created_utc="2026-12-22T00:00:00Z", **kwargs)
        self.assertEqual(ctx.exception.code, code,
                         f"expected {code}, got {ctx.exception.code}: {ctx.exception}")
        self.assertTrue(str(ctx.exception).startswith(code))
        return ctx.exception

    def _run(self, package, **kwargs):
        kwargs.setdefault("created_utc", "2026-12-22T00:00:00Z")
        kwargs.setdefault("bootstrap_replicates", 50)
        return me.run_package_pipeline(package, **kwargs)

    def _evaluation_cases(self, package):
        validated = mee.validate_ensemble_package(package)
        return [case for case in validated["cohort"]["cases"]
                if case["split"] in ("development", "confirmation",
                                     "untouched_holdout")]

    def test_validated_pipeline_fit_calibration_metadata_determinism(self):
        package = _package("score_only")
        with tempfile.TemporaryDirectory(prefix="a10b-test-meta-") as tmp:
            metadata_path = Path(tmp) / "metadata"
            first = self._run(package, metadata_output=metadata_path)
            second = self._run(package)
            self.assertEqual(first["pipelineVersion"], a10b.A10B_PIPELINE_VERSION)
            self.assertEqual(first["activation"]["activationStatus"],
                             "experimental_blocked_non_real_evidence")
            self.assertFalse(first["activation"]["activationAllowed"])
            self.assertTrue(first["activation"]["defaultModelUnchanged"])
            self.assertTrue(first["weights"]["defaultModelUnchanged"])
            prefit = first["preFitReport"]
            self.assertEqual(prefit["commonUsableScoredCases"], 11)
            self.assertEqual(prefit["fallbackScoredCases"], 2)
            self.assertEqual(prefit["allEligibleScoredCases"], 14)
            self.assertEqual(prefit["eligiblePlayedCases"], 14)
            self.assertGreaterEqual(
                prefit["missing"]["missingFeatureReasons"].get(
                    "missing_feature_columns", 0), 1)
            for fold in ("1", "2", "3", "4"):
                before = prefit["foldBeforeFitting"][fold]
                self.assertGreaterEqual(before["distinctGames"], 1)
                self.assertGreaterEqual(before["distinctWeeks"], 1)
                self.assertGreaterEqual(before["distinctOutcomes"], 1)
            self.assertEqual(prefit["foldBeforeFitting"]["1"]["distinctGames"], 3)
            self.assertEqual(prefit["foldBeforeFitting"]["1"]["distinctWeeks"], 3)
            # Weight fit uses folds 1-4 only, strictly before evaluation.
            weight = first["weights"]
            self.assertEqual(set(weight["componentIds"]),
                             {"released_baseline", "task2_direct_score",
                              "task3_forest_box"})
            self.assertAlmostEqual(sum(weight["weights"].values()), 1.0, places=12)
            self.assertTrue(all(value >= 0 for value in weight["weights"].values()))
            self.assertEqual(weight["finalFit"]["fitTargetDateMax"], "2026-04-20")
            self.assertLess(weight["finalFit"]["fitTargetDateMax"], "2026-10-05")
            self.assertEqual(
                weight["penalty"]["lambdaScaleSource"]["scaleCohort"],
                "earlier_fit_folds_only_before_earliest_evaluated_origin")
            self.assertFalse(weight["penalty"]["lambdaScaleSource"][
                "developmentOutcomesUsedForScale"])
            self.assertEqual([item["multiplier"] for item in
                              weight["penalty"]["selection"]["candidates"]],
                             [0.0, 0.01, 0.05, 0.10])
            self.assertEqual(weight["penalty"]["selection"]["validationFolds"],
                             ["2", "3", "4"])
            for candidate in weight["penalty"]["selection"]["candidates"]:
                self.assertEqual(len(candidate["folds"]), 3)
            self.assertEqual(weight["penalty"]["selection"]["selectedMultiplier"],
                             weight["finalFit"]["selectedLambdaMultiplier"])
            self.assertTrue(weight["finalFit"]["fitOutOfFoldOnly"])
            self.assertIn("trainingComponentCrps", weight["finalFit"])
            self.assertIn("bestSingleComponentOnTraining", weight["finalFit"])
            self.assertIn("meanCrpsEqualWeights", weight["finalFit"])
            self.assertLessEqual(
                weight["finalFit"]["objective"],
                me.penalized_objective(
                    np.asarray([weight["equalWeights"][cid]
                                for cid in weight["componentIds"]]),
                    np.asarray(weight["finalFit"]["A"]),
                    np.asarray(weight["finalFit"]["B"]),
                    weight["finalFit"]["lambda"]) + 1e-6)
            # Weight and calibration fit manifests precede evaluation origins.
            eval_cases = self._evaluation_cases(package)
            earliest_origin = min((case["origin"] for case in eval_cases),
                                  key=replay.parse_timestamp)
            for artifact, role in ((weight, "ensemble_weights"),
                                   (first["calibration"], "threshold_grid")):
                manifest = artifact["fitManifest"]
                self.assertEqual(manifest["artifactCutoffs"][role],
                                 manifest["fitInformationCutoff"])
                self.assertTrue(replay.cutoff_precedes_origin(
                    manifest["fitInformationCutoff"], earliest_origin))
                self.assertTrue(manifest.get("trainingOutcomeIds"))
            weight_validation = mee.validate_ensemble_weight_artifact(
                weight, eval_cases, component_ids=weight["componentIds"],
                scoring_version=weight["scoringVersion"],
                scoring_weights=weight["scoringWeights"],
                baseline_component_id=weight["baselineComponentId"],
                require_fit_evidence=True)
            self.assertTrue(weight_validation["valid"])
            self.assertTrue(weight_validation["precedesEarliestEvaluationOrigin"])
            self.assertGreater(weight["penalty"]["lambdaScale"], 0.0)
            self.assertIsInstance(
                first["calibration"]["thresholds"]["provenanceByBlock"][
                    "development"], dict)
            self.assertEqual(first["calibration"]["thresholdGrid"],
                             list(me.DEVELOPMENT_THRESHOLDS))
            self.assertEqual(first["calibration"]["thresholds"]["strictRule"],
                             "FPTS > threshold (ties do not beat)")
            self.assertEqual(
                first["calibration"]["fitIdentity"]["earliestEvaluatedOrigin"],
                earliest_origin)
            # Exact same-case comparisons and gate checks.
            dev = first["activation"]["blocks"]["development"]["common_matched"]
            aligned = dev["alignedComparison"]
            self.assertTrue(aligned["exactSameCaseComparison"])
            self.assertEqual(aligned["cases"], 3)
            self.assertEqual(dev["cohort"]["pairedScoredCases"], aligned["cases"])
            self.assertEqual(aligned["learned"]["cases"], aligned["cases"])
            self.assertEqual(aligned["equalWeights"]["cases"], aligned["cases"])
            self.assertEqual(aligned["baseline"]["cases"], aligned["cases"])
            self.assertEqual(aligned["bestSingleSelectedOnFit"]["cases"],
                             aligned["cases"])
            self.assertEqual(
                aligned["bestSingleSelectedOnFit"],
                first["weights"]["finalFit"]["bestSingleComponentOnTraining"]
                and dev["comparisons"]["bestSingleSelectedOnFitSummary"])
            self.assertIn("worstClaimEligibleSubgroupNonDeterioration",
                          dev["secondaryChecks"])
            self.assertIn("worstSubgroup", dev["subgroups"])
            self.assertEqual(dev["bootstrap"]["seed"], me.BOOTSTRAP_SEED)
            self.assertEqual(dev["bootstrap"]["weekBlockBootstrap"]["replicates"], 50)
            self.assertEqual(dev["thresholds"], list(me.DEVELOPMENT_THRESHOLDS))
            # Sampler report: coherent box sampling and score-only isolation.
            sampler = first["sampler"]
            self.assertEqual(sampler["selfCheck"]["status"], "checked")
            self.assertTrue(sampler["selfCheck"]["allPassed"])
            self.assertTrue(sampler["selfCheck"]["scoreOnlyNoBoxesAndMinutes"])
            self.assertFalse(sampler["rawPredictiveDrawsRetained"])
            # Compact metadata round trip without raw draws.
            loaded = me.load_ensemble_metadata(metadata_path)
            payload = loaded["payload"]
            self.assertEqual(payload["pipelineVersion"],
                             a10b.A10B_PIPELINE_VERSION)
            self.assertFalse(payload["rawPredictiveDrawsRetained"])
            self.assertEqual(payload["weights"]["weights"], weight["weights"])
            self.assertEqual(payload["identity"], first["identity"])
            raw = (metadata_path / "payload.json").read_bytes()
            self.assertNotIn(b"scoreDraws", raw)
            self.assertNotIn(b"boxScoreDraws", raw)
            self.assertNotIn(b"minutesDraws", raw)
            # D additive candidate/source-identity and weekly-candidate-binding
            # metadata raised the synthetic diagnostic payload from ~399KB to
            # ~401KB; raw predictive draws remain excluded by the checks above,
            # so keep a tight compactness bound around the additive contract.
            self.assertLess(len(raw), 410000)
            self.assertEqual(first["metadataManifest"]["manifestSha256"],
                             loaded["manifest"]["manifestSha256"])
            # Determinism with frozen created_utc.
            self.assertEqual(first["weights"]["weights"],
                             second["weights"]["weights"])
            self.assertEqual(first["weights"]["penalty"]["selection"],
                             second["weights"]["penalty"]["selection"])
            self.assertEqual(
                dev["alignedComparison"]["caseIdsSha256"],
                second["activation"]["blocks"]["development"]["common_matched"][
                    "alignedComparison"]["caseIdsSha256"])
            self.assertEqual(first["sampler"]["selfCheck"]["sampleScoreDrawsSha256"],
                             second["sampler"]["selfCheck"]["sampleScoreDrawsSha256"])
            self.assertEqual(first["identity"], second["identity"])
            self.assertEqual(me.BOOTSTRAP_REPLICATES, 2000)
            self.assertEqual(me.BOOTSTRAP_SEED, 20261220)
            self.assertEqual(me.PREDECLARED_GATE["bootstrapReplicates"], 2000)
            self.assertEqual(me.PREDECLARED_GATE["bootstrapSeed"], 20261220)

    def test_variants_score_box_direct_exclusion_and_sampler_coherence(self):
        package = _package("score_only")
        variants = a10b.run_ensemble_variants(
            package, bootstrap_replicates=5,
            created_utc="2026-12-22T00:00:00Z")
        self.assertEqual(variants["variants"]["score_only"]["status"], "completed")
        self.assertEqual(variants["variants"]["rescoreable_box"]["status"],
                         "completed")
        box_variant = variants["variants"]["rescoreable_box"]
        self.assertIn("task2_direct_score", box_variant["excludedComponentIds"])
        box_result = box_variant["result"]
        self.assertEqual(set(box_result["weights"]["componentIds"]),
                         {"released_baseline", "task3_forest_box"})
        self.assertIn("released_baseline", box_result["weights"]["componentIds"])
        self.assertTrue(box_result["sampler"]["selfCheck"]["allPassed"])
        self.assertTrue(box_result["sampler"]["selfCheck"]["coherentBoxLines"])
        self.assertTrue(box_result["sampler"]["selfCheck"]["alignedMinutes"])
        self.assertEqual(box_result["sampler"]["scoringVersion"], PRIMARY_VERSION)
        self.assertEqual(box_result["sampler"]["selfCheck"]["scoringIdentity"], True)
        score_result = variants["variants"]["score_only"]["result"]
        self.assertEqual(score_result["activation"]["activationStatus"],
                         "experimental_blocked_non_real_evidence")
        self.assertIn("released_baseline",
                      score_result["weights"]["componentIds"])
        # Explicit incompatible representation requests reject.
        self.assertPipelineRejects(
            package, "score_only_in_rescoreable_ensemble",
            ensemble_kind="rescoreable_box")
        # Box-only package validates and samples coherent whole lines/minutes.
        box_package = _package("rescoreable_box")
        box_only = self._run(box_package)
        self.assertEqual(box_only["activation"]["activationStatus"],
                         "experimental_blocked_non_real_evidence")
        self.assertTrue(box_only["sampler"]["selfCheck"]["allPassed"])
        validated = mee.validate_ensemble_package(box_package)
        cohort = validated["cohort"]
        case = next(case for case in cohort["cases"]
                    if case["playedEligible"] and not case["officialZeroOverride"]
                    and case.get("split") in (
                        "development", "confirmation", "untouched_holdout")
                    and replay.cutoff_precedes_origin(
                        "2026-04-20", case["origin"])
                    and all((case["components"].get(cid) or {}).get("available")
                            and case["components"][cid].get("boxFields") is not None
                            for cid in cohort["componentIds"]))
        predictions = {
            cid: a10b._component_prediction_from_case(case, cid, cohort)
            for cid in cohort["componentIds"]}
        sampled = me.sample_ensemble_case(
            {"caseId": case["caseId"], "origin": case["origin"],
             "targetDate": case["targetDate"], "gameId": case["gameId"],
             "playerId": case["playerId"], "league": case["leagueId"],
             "featureVersion": case["featureVersion"]},
            predictions, {"released_baseline": 0.5, "task3_forest_box": 0.5},
            ensemble_kind="rescoreable_box", scoring_weights=PRIMARY_WEIGHTS,
            scoring_version=PRIMARY_VERSION, draw_count=24, seed=41,
            training_cutoff="2026-04-20")
        fields = sampled["boxScoreDraws"]
        minutes = sampled["minutesDraws"]
        self.assertEqual(len(minutes), 24)
        allowed_lines = set()
        for cid in ("released_baseline", "task3_forest_box"):
            comp_box = predictions[cid]["boxScoreDraws"]
            comp_minutes = predictions[cid]["minutesDraws"]
            for i in range(len(comp_minutes)):
                allowed_lines.add((
                    tuple(int(comp_box[field][i])
                          for field in sorted(comp_box)),
                    round(float(comp_minutes[i]), 6)))
        for i in range(24):
            line_key = (tuple(int(fields[field][i])
                              for field in sorted(fields)),
                        round(float(minutes[i]), 6))
            self.assertIn(line_key, allowed_lines)
        rescored = sl.score_box_arrays(
            fields, PRIMARY_WEIGHTS, minutes=minutes)
        np.testing.assert_allclose(sampled["scoreDraws"], rescored, atol=1e-9)
        self.assertEqual(sampled["scoringVersion"], PRIMARY_VERSION)
        # Rescoreable whole lines under an alternate canonical scoring config
        # keep the same line/minutes draw and report the rescored identity.
        alternate_config = me.resolve_scoring_config(
            scoring_version=mr.ALTERNATE_SCORING_VERSION)
        alternate_sample = me.sample_ensemble_case(
            {"caseId": case["caseId"], "origin": case["origin"],
             "targetDate": case["targetDate"], "gameId": case["gameId"],
             "playerId": case["playerId"], "league": case["leagueId"],
             "featureVersion": case["featureVersion"]},
            predictions, {"released_baseline": 0.5, "task3_forest_box": 0.5},
            ensemble_kind="rescoreable_box",
            scoring_weights=alternate_config["scoringWeights"],
            scoring_version=alternate_config["scoringVersion"],
            draw_count=24, seed=41, training_cutoff="2026-04-20")
        self.assertEqual(alternate_sample["scoringVersion"],
                         alternate_config["scoringVersion"])
        np.testing.assert_allclose(
            alternate_sample["scoreDraws"],
            sl.score_box_arrays(
                alternate_sample["boxScoreDraws"],
                alternate_config["scoringWeights"],
                minutes=alternate_sample["minutesDraws"]),
            atol=1e-9)
        self.assertTrue(np.array_equal(
            alternate_sample["boxScoreDraws"]["pts"],
            sampled["boxScoreDraws"]["pts"]))
        self.assertTrue(np.array_equal(
            alternate_sample["minutesDraws"], sampled["minutesDraws"]))
        # Score-only ensemble with rescoreable + direct component never exposes
        # box lines or invented minutes, and rescored distributions preserve
        # scoring identity.
        score_pkg = _package("score_only")
        score_validated = mee.validate_ensemble_package(score_pkg)
        score_cohort = score_validated["cohort"]
        s_case = next(c for c in score_cohort["cases"]
                      if c["playedEligible"] and not c["officialZeroOverride"]
                      and c.get("split") in (
                          "development", "confirmation", "untouched_holdout")
                      and replay.cutoff_precedes_origin(
                          "2026-04-20", c["origin"])
                      and all((c["components"].get(cid) or {}).get("available")
                              for cid in score_cohort["componentIds"]))
        s_predictions = {
            cid: a10b._component_prediction_from_case(s_case, cid, score_cohort)
            for cid in score_cohort["componentIds"]}
        score_sample = me.sample_ensemble_case(
            {"caseId": s_case["caseId"], "origin": s_case["origin"],
             "targetDate": s_case["targetDate"], "gameId": s_case["gameId"],
             "playerId": s_case["playerId"], "league": s_case["leagueId"],
             "featureVersion": s_case["featureVersion"]},
            s_predictions, {"released_baseline": 0.3,
                            "task2_direct_score": 0.4,
                            "task3_forest_box": 0.3},
            ensemble_kind="score_only", scoring_weights=PRIMARY_WEIGHTS,
            scoring_version=PRIMARY_VERSION, draw_count=20, seed=42,
            training_cutoff="2026-04-20")
        self.assertNotIn("boxScoreDraws", score_sample)
        self.assertNotIn("minutesDraws", score_sample)
        self.assertTrue(np.all(np.isfinite(score_sample["scoreDraws"])))
        self.assertEqual(score_sample["scoringVersion"], PRIMARY_VERSION)
        # Score-only component cannot enter rescoreable box ensemble.
        direct_pred = {cid: predictions.get(cid) for cid in predictions}
        with self.assertRaisesRegex(ValueError, "score-only"):
            me.sample_ensemble_case(
                {"caseId": s_case["caseId"], "origin": s_case["origin"],
                 "targetDate": s_case["targetDate"], "gameId": s_case["gameId"],
                 "playerId": s_case["playerId"]},
                {"direct": s_predictions["task2_direct_score"]},
                {"direct": 1.0}, ensemble_kind="rescoreable_box",
                scoring_weights=PRIMARY_WEIGHTS,
                scoring_version=PRIMARY_VERSION, draw_count=4, seed=1,
                training_cutoff="2026-04-20")
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            bad_box = _package("rescoreable_box")
            rec = _one_record(bad_box, component_id="released_baseline",
                              target_date="2026-02-02", player_id="p20w",
                              game_id="g20w")[2]
            rec["prediction"]["outputKind"] = "score_only"
            mee.validate_ensemble_package(bad_box)
        self.assertIn(ctx.exception.code, (
            "incompatible_representation", "score_only_in_rescoreable_ensemble"))

    def test_rejections_duplicates_cutoff_scoring_dnp_heads(self):
        package = _package("score_only")
        package = copy.deepcopy(package)
        for bundle in package["components"].values():
            bundle["cases"] = [record for record in bundle["cases"]
                               if int(record["fold"]) > 4]
        error = self.assertPipelineRejects(package, "missing_earlier_fold_coverage")
        self.assertIn("package has no cases for earlier fit fold 1", str(error))
        self.assertPipelineRejects(
            _package("score_only"), "folds_5_6_fit_leakage",
            earlier_fold_numbers=[5, 6])
        package = _package("score_only")
        package["earlierFoldNumbers"] = [1, 2, 3, 5]
        self.assertPipelineRejects(package, "folds_5_6_fit_leakage")
        # Pseudo-fold substitution.
        package = _package("score_only")
        for cid in package["components"]:
            for _, _, record in _records(
                    package, component_id=cid, target_date="2026-10-05",
                    player_id="pdevmulti", game_id="gdevm1"):
                record["fold"] = 1
                record["foldInfo"] = mee._fold_spec_by_number(1)
        self.assertPipelineRejects(package, "pseudo_fold_substitution")
        # Duplicate case and component.
        package = _package("score_only")
        bundle = package["components"]["released_baseline"]
        bundle["cases"].append(copy.deepcopy(bundle["cases"][0]))
        self.assertPipelineRejects(package, "duplicate_case")
        package = _package("score_only")
        package["components"] = list(package["components"].values()) + [
            copy.deepcopy(package["components"]["released_baseline"])]
        self.assertPipelineRejects(package, "duplicate_component")
        # Canonical identity join and case weight mismatch.
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["caseId"] = "bogus"
        self.assertPipelineRejects(package, "canonical_identity_mismatch")
        package = _package("score_only")
        for _, _, record in _records(
                package, component_id="task3_forest_box",
                target_date="2026-02-02", player_id="p20w", game_id="g20w"):
            record["caseWeight"] = 0.9
        self.assertPipelineRejects(package, "case_weight_mismatch")
        package = _package("score_only")
        for _, _, record in _records(
                package, target_date="2026-02-02", player_id="p20w",
                game_id="g20w"):
            record["caseWeight"] = 0.5
        self.assertPipelineRejects(package, "outcome_weight_mismatch")
        # Missing baseline / component head / declared head.
        package = _package("score_only")
        package["components"].pop("released_baseline")
        package["componentIds"] = [cid for cid in package["componentIds"]
                                   if cid != "released_baseline"]
        self.assertPipelineRejects(package, "missing_baseline")
        package = _package("score_only")
        package["componentIds"] = list(package["componentIds"]) + [
            "missing_component_head"]
        self.assertPipelineRejects(package, "missing_component_head")
        package = _package("score_only")
        package["heads"] = [{"headId": "minutes_head",
                             "componentId": "missing_head_component"}]
        self.assertPipelineRejects(package, "missing_head")
        # Missing fit manifest.
        package = _package("score_only")
        for cid in package["components"]:
            bundle = package["components"][cid]
            bundle.pop("fitManifests", None)
            for record in bundle["cases"]:
                record.pop("fitManifest", None)
        self.assertPipelineRejects(package, "missing_fit_manifest")
        # Exact cutoff equality and date-only boundary.
        package = _package("score_only")
        origin = "2026-01-31T12:00:00+00:00"
        manifest = _rebuild_manifest(
            "released_baseline", 2, origin, training_ids=[
                "synthetic_training_outcome|2025-12-01|ptrain|gtrain"],
            date_to="2026-01-31")
        _set_fit_manifest_for_case(
            package, target_date="2026-02-02", player_id="p20w",
            game_id="g20w", manifest=manifest)
        self.assertPipelineRejects(package, "fit_cutoff_leakage")
        package = _package("score_only")
        manifest = _rebuild_manifest(
            "released_baseline", 2, "2026-01-31", training_ids=[
                "synthetic_training_outcome|2025-12-01|ptrain|gtrain"],
            date_to="2026-01-31")
        _set_fit_manifest_for_case(
            package, target_date="2026-02-02", player_id="p20w",
            game_id="g20w", manifest=manifest)
        self.assertPipelineRejects(package, "fit_cutoff_leakage")
        # Same-block weight fit and after-origin artifacts.
        package = _package("score_only")
        package["weights"]["fitManifest"]["trainingOutcomeIds"].append(
            "2026-10-05|gdevm1|pdevmulti")
        self.assertPipelineRejects(package, "same_block_fit")
        package = _package("score_only")
        manifest = _rebuild_manifest(
            "ensemble_weights", "weights", "2026-11-30T23:59:59+00:00",
            training_ids=[], date_to="2026-11-30",
            extra_cutoffs={"ensemble_weights": "2026-11-30T23:59:59+00:00"})
        package["weights"]["fitManifest"] = manifest
        package["weights"]["trainingCutoff"] = manifest["fitInformationCutoff"]
        package["weights"]["artifactCutoffs"] = copy.deepcopy(
            manifest["artifactCutoffs"])
        self.assertPipelineRejects(package, "weight_artifact_after_origin")
        package = _package("score_only")
        manifest = _rebuild_manifest(
            "calibration", "calibration", "2026-11-30T23:59:59+00:00",
            training_ids=[], date_to="2026-11-30",
            extra_cutoffs={"threshold_grid": "2026-11-30T23:59:59+00:00"})
        package["calibration"]["fitManifest"] = manifest
        package["calibration"]["trainingCutoff"] = manifest["fitInformationCutoff"]
        package["calibration"]["artifactCutoffs"] = copy.deepcopy(
            manifest["artifactCutoffs"])
        self.assertPipelineRejects(package, "calibration_artifact_after_origin")
        # Recalculated actual scoring mismatch.
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-02-02",
                player_id="p20w", game_id="g20w")
            record["outcome"]["actualScore"] += 1.0
            record["outcome"]["actual"] += 1.0
        self.assertPipelineRejects(package, "actual_score_mismatch")
        # Played/DNP correction errors.
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-01-12",
                player_id="p1dnp", game_id="g1dnp")
            record["outcome"]["actualScore"] = 0.0
            record["outcome"]["actual"] = 0.0
        self.assertPipelineRejects(package, "outcome_dnp_scored")
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-01-12",
                player_id="p1dnp", game_id="g1dnp")
            record["outcome"]["playedVerified"] = True
        self.assertPipelineRejects(package, "outcome_corrupt")
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-02-02",
                player_id="p20w", game_id="g20w")
            record["outcome"]["disciplineVerified"] = False
        self.assertPipelineRejects(package, "outcome_provisional_unverified")
        # Score mismatch in rescoreable box and incoherent lines.
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["scoreDraws"][0] += 1.0
        self.assertPipelineRejects(package, "score_mismatch")
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["boxScoreDraws"]["pts"][0] += 2
        self.assertPipelineRejects(package, "box_lines_invalid")
        # Score-only box leak and missing fallback metadata.
        package = _package("score_only")
        rec = _one_record(package, component_id="task2_direct_score",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["boxScoreDraws"] = copy.deepcopy(
            rec["prediction"]["scoreDraws"])
        self.assertPipelineRejects(package, "score_only_box_leak")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["status"] = "fallback"
        rec["prediction"]["coverage"]["status"] = "fallback"
        rec["prediction"].pop("predictionOutcome", None)
        self.assertPipelineRejects(package, "fallback_metadata_missing")
        # Real evidence rejects fixture-stub baselines; no synthetic package may
        # masquerade as genuine real evidence.
        package = _package("score_only")
        package["evidenceKind"] = "real"
        package["minDrawCount"] = 320
        package.pop("syntheticOnly", None)
        package.pop("notRealEvidence", None)
        with self.assertRaisesRegex(ValueError, "synthetic/fixture"):
            self._run(package, bootstrap_replicates=2000)

    def test_baseline_label_simple_reference_and_real_stub_checks(self):
        package = _package("score_only")
        rec = _one_record(
            package, component_id="released_baseline",
            target_date="2026-02-02", player_id="p20w", game_id="g20w")[2]
        self.assertIn("synthetic_usable", str(rec.get("prediction", {})))
        bad = copy.deepcopy(package)
        bad["components"]["released_baseline"]["componentRole"] = (
            "recent_score_reference")
        with self.assertRaisesRegex(ValueError, "mislabeled baseline"):
            self._run(bad)
        bad = copy.deepcopy(package)
        bad["components"]["released_baseline"]["provenance"]["source"] = (
            "empirical_recent_scores_baseline")
        with self.assertRaisesRegex(ValueError, "mislabeled baseline"):
            self._run(bad)
        # Helper identifies simple references and fixture stubs without
        # substituting them for the released comparator.
        simple = {"componentId": "recent_score_reference",
                  "componentRole": "simple_reference",
                  "componentVersion": "synthetic-1"}
        self.assertTrue(a10b._looks_like_simple_reference(
            simple, "recent_score_reference"))
        stub = {"componentId": "released_baseline",
                "provenance": {"source": "fixture_stub_non_production",
                               "realEvidence": False}}
        self.assertTrue(a10b._looks_like_fixture_stub(stub, "released_baseline"))
        validated = mee.validate_ensemble_package(package)
        with self.assertRaisesRegex(ValueError, "synthetic/fixture stub"):
            a10b._validate_baseline_and_reference_components(
                {"components": {"released_baseline": stub}},
                validated, baseline_id="released_baseline",
                evidence_kind="real")
        # Variant builder excludes direct/simple-reference arms from box.
        score_pkg = _package("score_only")
        box_variant = a10b.build_variant_package(
            score_pkg, "rescoreable_box")
        self.assertNotIn("task2_direct_score", box_variant["componentIds"])
        self.assertIn("released_baseline", box_variant["componentIds"])
        cloned = copy.deepcopy(score_pkg)
        simple_bundle = copy.deepcopy(
            cloned["components"]["task3_forest_box"])
        simple_bundle["componentId"] = "recent_score_reference"
        simple_bundle["componentRole"] = "simple_reference"
        simple_bundle["componentVersion"] = "synthetic-simple-ref-1"
        for record in simple_bundle["cases"]:
            record["prediction"]["candidateId"] = "recent_score_reference"
            record["prediction"]["candidateVersion"] = "synthetic-simple-ref-1"
        cloned["components"]["recent_score_reference"] = simple_bundle
        cloned["componentIds"] = list(cloned["componentIds"]) + [
            "recent_score_reference"]
        box_simple = a10b.build_variant_package(cloned, "rescoreable_box")
        self.assertNotIn("recent_score_reference", box_simple["componentIds"])
        # A valid package carrying a separate simple reference component fits
        # only the ensemble components and reports the reference separately.
        for fold, manifest in simple_bundle["fitManifests"].items():
            manifest["modelVersion"] = "synthetic-simple-ref-1"
        for record in simple_bundle["cases"]:
            record["fitManifest"]["modelVersion"] = "synthetic-simple-ref-1"
        cloned.pop("weights", None)
        cloned.pop("calibration", None)
        separated = self._run(cloned)
        self.assertIn("recent_score_reference",
                      separated["preFitReport"]["simpleReferenceComponentIds"])
        self.assertNotIn("recent_score_reference",
                         separated["weights"]["componentIds"])
        dev = separated["activation"]["blocks"]["development"]["common_matched"]
        recent = dev["comparisons"]["recentScoreOrSimpleReference"]
        self.assertEqual(recent["componentId"], "recent_score_reference")
        self.assertEqual(recent["status"], "reported_separately")
        self.assertEqual(recent["summary"]["cases"], 3)

    def test_weekly_lockin_saved_events_strict_rules_and_independence(self):
        fixture = _fixture()
        events = fixture["savedWeeklyLockInEvents"]
        result = a10b.evaluate_weekly_lock_in_events(
            events, evidence_kind="synthetic_fixture")
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["usableSavedEvents"], 3)
        self.assertEqual(result["distinctPeriods"], 3)
        self.assertTrue(result["independenceDefault"])
        self.assertEqual(result["savedProbabilitySource"], "saved_decision_odds")
        # Tie (actual == scoreToBeat) does not beat: week9 event p=0.1,
        # observed 0 -> Brier .01; week8/10 beat.
        self.assertEqual(result["metrics"]["observedStrictBeatRate"],
                         2.0 / 3.0)
        self.assertLess(result["metrics"]["brierDeterioration"], 0.0)
        self.assertLess(result["metrics"]["calibrationErrorDeterioration"], 0.0)
        # Fail boundary when model saved odds are worse than baseline.
        bad_events = copy.deepcopy(events)
        for event in bad_events:
            event["pBeatsScoreIfPlaysSelectedGames"] = 0.05
            event["baselinePBeatsScoreIfPlaysSelectedGames"] = 0.95
        failed = a10b.evaluate_weekly_lock_in_events(
            bad_events, evidence_kind="synthetic_fixture")
        self.assertTrue(failed["evaluated"])
        self.assertFalse(failed["passed"])
        self.assertFalse(failed["checks"][
            "savedWeeklyLockInBrierDeterioration"]["pass"])
        # Historical threshold proxies are rejected, never counted.
        proxy = copy.deepcopy(events)
        proxy[0]["historicalThresholdProxy"] = True
        with self.assertRaisesRegex(ValueError, "historical threshold proxy"):
            a10b.evaluate_weekly_lock_in_events(proxy)
        proxy = copy.deepcopy(events)
        proxy[0]["evidenceType"] = "historical_threshold_proxy"
        with self.assertRaisesRegex(ValueError, "historical threshold proxy"):
            a10b.evaluate_weekly_lock_in_events(proxy)
        # Dependence variant requires separately predeclared gate; independence
        # default remains.
        dep = copy.deepcopy(events)
        dep[0]["pathModelVersion"] = "weekly-lockin-shared-role-1"
        with self.assertRaisesRegex(ValueError, "dependence variant"):
            a10b.evaluate_weekly_lock_in_events(dep)
        dep = copy.deepcopy(events)
        dep[0]["pathModelVersion"] = "weekly-lockin-shared-role-1"
        dep[0]["separatelyPredeclaredDependenceGatePassed"] = True
        dep_result = a10b.evaluate_weekly_lock_in_events(dep)
        self.assertEqual(dep_result["usableSavedEvents"], 2)
        self.assertTrue(dep_result["dependenceVariant"]["reopenWeeklyGate"])
        self.assertTrue(dep_result["independenceDefault"])
        # Game set mismatch / unverified period / duplicate decision id.
        mismatch = copy.deepcopy(events)
        mismatch[0]["gradedGameIds"] = ["synthetic_game_1"]
        mismatch_result = a10b.evaluate_weekly_lock_in_events(mismatch)
        self.assertEqual(mismatch_result["usableSavedEvents"], 2)
        self.assertEqual(mismatch_result["rejected"][0]["reason"],
                         "saved_eligible_game_set_mismatch")
        unverified = copy.deepcopy(events)
        unverified[0]["periodVerified"] = False
        unverified_result = a10b.evaluate_weekly_lock_in_events(unverified)
        self.assertEqual(unverified_result["usableSavedEvents"], 2)
        self.assertEqual(unverified_result["pendingReasons"][0]["reason"],
                         "period_not_verified_or_missing")
        duplicate = copy.deepcopy(events)
        duplicate.append(copy.deepcopy(events[0]))
        with self.assertRaisesRegex(ValueError, "duplicate saved"):
            a10b.evaluate_weekly_lock_in_events(duplicate)
        pending = a10b.evaluate_weekly_lock_in_events(None)
        self.assertFalse(pending["evaluated"])
        self.assertIsNone(pending["passed"])
        self.assertIn("historical threshold proxies are never substituted",
                      pending["reason"])
        # Pipeline integration reports saved weekly Lock-In assessment.
        package = _package("score_only")
        package["weeklyLockInEvents"] = copy.deepcopy(events)
        integrated = self._run(package)
        self.assertTrue(integrated["activation"]["weeklyLockIn"]["evaluated"])
        self.assertTrue(integrated["activation"]["weeklyLockIn"]["passed"])
        # Synthetic/unverified events are diagnostic only and can never count
        # as full prospective evidence for activation.
        self.assertFalse(
            integrated["activation"]["weeklyLockIn"][
                "verifiedProspectiveEvidence"])
        self.assertFalse(
            integrated["activation"]["weeklyLockIn"]["fullEvidencePass"])
        self.assertFalse(integrated["activation"]["savedWeeklyLockInGatePass"])
        self.assertEqual(integrated["activation"]["activationStatus"],
                         "experimental_blocked_non_real_evidence")

    def test_gate_pass_fail_boundaries_bootstrap_worst_subgroup_and_pending(self):
        def make_case(i, *, role="starter", good_draws=None, baseline_draws=None,
                      actual=10.0, split="development", day_offset=None):
            day = (date(2026, 10, 5) + timedelta(days=(day_offset if day_offset
                                                      is not None else i * 7))
                   ).isoformat()
            good_draws = (good_draws if good_draws is not None
                          else [9.8, 10.0, 10.0, 10.2])
            baseline_draws = (baseline_draws if baseline_draws is not None
                              else [0.0, 20.0])
            comps = {
                "baseline": {
                    "available": True, "status": "usable",
                    "explicitFallback": False, "outputKind": "score_only",
                    "scoreDraws": np.asarray(baseline_draws, dtype=float),
                    "boxFields": None, "minutesDraws": None,
                    "drawCount": len(baseline_draws),
                    "outputScoringVersion": PRIMARY_VERSION},
                "good": {
                    "available": True, "status": "usable",
                    "explicitFallback": False, "outputKind": "score_only",
                    "scoreDraws": np.asarray(good_draws, dtype=float),
                    "boxFields": None, "minutesDraws": None,
                    "drawCount": len(good_draws),
                    "outputScoringVersion": PRIMARY_VERSION},
            }
            return {
                "caseId": f"gate_{split}_{i}", "outcomeId": f"gate_out_{split}_{i}",
                "gameId": f"gate_game_{i}", "playerId": f"gate_player_{i}",
                "targetDate": day, "origin": f"2026-10-04T12:00:00+00:00",
                "featureVersion": mf.FEATURE_VERSION,
                "originVersion": replay.ORIGIN_VERSION,
                "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                "scoringVersion": PRIMARY_VERSION,
                "scoringWeights": dict(PRIMARY_WEIGHTS),
                "caseWeight": 1.0, "split": split,
                "fold": mr.canonical_fold_for_day(day),
                "trainingCutoff": "2026-09-29", "actual": actual,
                "playedVerified": True, "officialZeroOverride": False,
                "playedEligible": True, "ineligibleReason": None,
                "outcomeLine": None, "weekBlock": mr._week_block(day),
                "strata": {"roleBucket": role,
                           "historyBucket": "history_3_9",
                           "leadBucket": "lead_0_48h"},
                "components": comps,
            }

        cases = [make_case(i) for i in range(8)]
        result = a10b.evaluate_block_a10b(
            cases, {"baseline": 0.0, "good": 1.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline",
            thresholds=me.DEVELOPMENT_THRESHOLDS,
            cohort_kind="common_matched", bootstrap_replicates=2000,
            bootstrap_seed=20261220, min_distinct_outcomes=8, min_weeks=8,
            subgroup_min_outcomes=50, subgroup_min_weeks=4,
            best_single_fit_component="good")
        self.assertTrue(result["launchGatePass"],
                        {key: value for key, value in result["checks"].items()
                         if not value["pass"]})
        self.assertTrue(all(check["pass"]
                            for check in result["checks"].values()))
        self.assertTrue(all(check["pass"]
                            for check in result["secondaryChecks"].values()))
        self.assertEqual(result["cohort"]["pairedScoredCases"], 8)
        self.assertEqual(result["cohort"]["pairedDistinctOutcomes"], 8)
        self.assertEqual(result["cohort"]["pairedDistinctWeeks"], 8)
        self.assertEqual(result["alignedComparison"]["cases"], 8)
        self.assertEqual(result["alignedComparison"]["learned"]["cases"], 8)
        self.assertEqual(result["alignedComparison"]["baseline"]["cases"], 8)
        self.assertEqual(result["alignedComparison"]["equalWeights"]["cases"], 8)
        self.assertEqual(result["alignedComparison"]["bestSingleSelectedOnFit"]["cases"], 8)
        self.assertAlmostEqual(result["comparisons"]["crpsImprovementRelative"],
                               0.995, places=6)
        self.assertLess(result["bootstrapWeekBlockCrps"]["ciUpper95"], 0.0)
        self.assertEqual(result["bootstrapWeekBlockCrps"]["replicates"], 2000)
        self.assertEqual(result["bootstrap"]["seed"], 20261220)
        self.assertIn("widthEnsemble",
                      result["comparisons"]["coverage"]["50"])
        self.assertIn("widthBaseline",
                      result["comparisons"]["coverage"]["50"])
        self.assertIn("worstSubgroup", result["subgroups"])
        # Bootstrap deterministic given seed.
        repeat = a10b.evaluate_block_a10b(
            cases, {"baseline": 0.0, "good": 1.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline",
            thresholds=me.DEVELOPMENT_THRESHOLDS,
            cohort_kind="common_matched", bootstrap_replicates=2000,
            bootstrap_seed=20261220, min_distinct_outcomes=8, min_weeks=8,
            best_single_fit_component="good")
        self.assertEqual(result["bootstrapWeekBlockCrps"],
                         repeat["bootstrapWeekBlockCrps"])
        # CRPS improvement < 1% (all weight on baseline) fails primary gate.
        weak = a10b.evaluate_block_a10b(
            cases, {"baseline": 1.0, "good": 0.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline",
            thresholds=me.DEVELOPMENT_THRESHOLDS,
            cohort_kind="common_matched", bootstrap_replicates=100,
            min_distinct_outcomes=8, min_weeks=8,
            best_single_fit_component="good")
        self.assertFalse(weak["checks"]["crpsImprovementAtLeast1pct"]["pass"])
        self.assertFalse(weak["launchGatePass"])
        # Coverage/Brier primary failures.
        shifted = [make_case(i, good_draws=[0.0, 1.0]) for i in range(8)]
        bad_coverage = a10b.evaluate_block_a10b(
            shifted, {"baseline": 0.0, "good": 1.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline",
            thresholds=me.DEVELOPMENT_THRESHOLDS,
            cohort_kind="common_matched", bootstrap_replicates=100,
            min_distinct_outcomes=8, min_weeks=8,
            best_single_fit_component="good")
        self.assertFalse(bad_coverage["checks"][
            "coverage80ErrorDeteriorationAtMost0.02"]["pass"])
        high_brier = [make_case(i, good_draws=[25.0, 26.0]) for i in range(8)]
        brier_fail = a10b.evaluate_block_a10b(
            high_brier, {"baseline": 0.0, "good": 1.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline",
            thresholds=me.DEVELOPMENT_THRESHOLDS,
            cohort_kind="common_matched", bootstrap_replicates=100,
            min_distinct_outcomes=8, min_weeks=8,
            best_single_fit_component="good")
        self.assertFalse(brier_fail["checks"][
            "strictBrierDeteriorationAtMost0.001"]["pass"])
        self.assertFalse(brier_fail["secondaryChecks"][
            "perThresholdStrictBrierDeterioration"]["pass"])
        # Worst claim-eligible subgroup deterioration fails secondary gate.
        mixed_cases = []
        for i in range(8):
            if i < 4:
                mixed_cases.append(make_case(
                    i, role="starter", good_draws=[9.8, 10.0, 10.0, 10.2],
                    actual=10.0))
            else:
                mixed_cases.append(make_case(
                    i, role="bench", good_draws=[0.0, 20.0],
                    baseline_draws=[9.8, 10.0, 10.0, 10.2], actual=10.0))
        worst_fail = a10b.evaluate_block_a10b(
            mixed_cases, {"baseline": 0.0, "good": 1.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline",
            thresholds=me.DEVELOPMENT_THRESHOLDS,
            cohort_kind="common_matched", bootstrap_replicates=100,
            min_distinct_outcomes=8, min_weeks=8,
            subgroup_min_outcomes=1, subgroup_min_weeks=1,
            best_single_fit_component="good")
        self.assertFalse(worst_fail["secondaryChecks"][
            "worstClaimEligibleSubgroupNonDeterioration"]["pass"])
        self.assertFalse(worst_fail["launchGatePass"])
        # B05 real gate hardening: frozen criteria cannot be weakened by
        # caller params, monkeypatching the public gate dict, or omitting
        # verified prospective weekly evidence.  Full real-gate acceptance is
        # covered in test_ml_release_gates_b05.py with an explicit contract
        # fixture manifest and verified event payloads.
        dev = [make_case(i, split="development") for i in range(8)]
        conf = [make_case(i, split="confirmation",
                          day_offset=77 + (i // 2) * 7) for i in range(8)]
        hold = [make_case(i, split="untouched_holdout",
                          day_offset=119 + (i // 2) * 7) for i in range(8)]
        for group in (conf, hold):
            for case in group:
                origin_day = (date.fromisoformat(case["targetDate"])
                              - timedelta(days=1)).isoformat()
                case["origin"] = origin_day + "T12:00:00+00:00"
                case["trainingCutoff"] = "2026-09-29"
        prov = {
            "development": {
                "source": "synthetic_fixture_development_grid",
                "sourceThrough": "2026-04-12",
                "neverUseEvaluationOutcomes": True,
                "predeclaredThresholds": list(me.DEVELOPMENT_THRESHOLDS)},
            "confirmation": {
                "source": "synthetic_fixture_confirmation_grid",
                "sourceThrough": "2026-12-15",
                "neverUseEvaluationOutcomes": True,
                "predeclaredThresholds": list(me.DEVELOPMENT_THRESHOLDS)},
            "untouchedHoldout": {
                "source": "synthetic_fixture_holdout_grid",
                "sourceThrough": "2027-01-31",
                "neverUseEvaluationOutcomes": True,
                "predeclaredThresholds": list(me.DEVELOPMENT_THRESHOLDS)},
        }
        with self.assertRaisesRegex(ValueError, "frozen bootstrapReplicates"):
            a10b.evaluate_candidate_a10b(
                dev, conf, {"baseline": 0.0, "good": 1.0},
                component_ids=["baseline", "good"],
                baseline_component_id="baseline", evidence_kind="real",
                best_single_fit_component="good",
                bootstrap_replicates=100, bootstrap_seed=20261220,
                threshold_provenance_by_block=prov)
        with self.assertRaisesRegex(ValueError, "corrected split/"):
            a10b.evaluate_candidate_a10b(
                dev, conf, {"baseline": 0.0, "good": 1.0},
                component_ids=["baseline", "good"],
                baseline_component_id="baseline", evidence_kind="real",
                best_single_fit_component="good",
                bootstrap_replicates=2000, bootstrap_seed=20261220,
                threshold_provenance_by_block=prov)
        # Synthetic diagnostics may use explicit small minima but can never
        # activate, including when public PREDECLARED_GATE is monkeypatched.
        synthetic = a10b.evaluate_candidate_a10b(
            dev, conf, {"baseline": 0.0, "good": 1.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline", evidence_kind="synthetic_fixture",
            best_single_fit_component="good",
            bootstrap_replicates=100, bootstrap_seed=20261220,
            diagnostic_options={"minima": {
                "development": (8, 8), "confirmation": (8, 4),
                "untouchedHoldout": (8, 4)}})
        self.assertTrue(synthetic["developmentGatePass"])
        self.assertTrue(synthetic["confirmationGatePass"])
        self.assertFalse(synthetic["activationAllowed"])
        self.assertEqual(synthetic["activationStatus"],
                         "experimental_blocked_non_real_evidence")
        # Missing/corrupt predeclared threshold provenance fails closed.
        bad_prov = copy.deepcopy(prov)
        bad_prov["confirmation"]["sourceThrough"] = "2027-01-05"
        with self.assertRaisesRegex(ValueError, "frozen strictly before"):
            a10b.evaluate_candidate_a10b(
                dev, conf, {"baseline": 0.0, "good": 1.0},
                component_ids=["baseline", "good"],
                baseline_component_id="baseline",
                evidence_kind="synthetic_fixture",
                best_single_fit_component="good",
                bootstrap_replicates=10,
                diagnostic_options={"minima": {
                    "development": (8, 8), "confirmation": (8, 4)}},
                threshold_provenance_by_block=bad_prov)

    def test_real_package_binding_and_pipeline_blockers(self):
        from .test_ml_ensemble_evidence import build_real_contract_package
        package = build_real_contract_package()
        # Audit probe: production real mode rejects the explicitly marked
        # contract fixture before any fit/gate.
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            self._run(package, bootstrap_replicates=2000)
        self.assertEqual(ctx.exception.code, "synthetic_real_evidence_conflict")
        # Structural checks execute only in the explicit non-authoritative
        # contract-fixture validation mode.
        result = self._run(package, bootstrap_replicates=2000,
                           validation_mode="contract_fixture")
        self.assertFalse(result["preFitReport"]["realEvidenceBound"])
        self.assertFalse(result["preFitReport"]["realEvidenceBindingRequired"])
        self.assertTrue(result["preFitReport"]["diagnosticFixturePath"])
        self.assertFalse(result["preFitReport"]["authoritativeEligible"])
        self.assertTrue(result["preFitReport"]["structuralValidationOnly"])
        self.assertEqual(result["evidenceKind"], "contract_fixture")
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["realEvidenceBound"])
        self.assertFalse(result["activationAllowed"])
        self.assertEqual(
            result["preFitReport"]["caseManifest"]["caseCount"], 15)
        self.assertEqual(
            result["validation"]["caseManifest"]["caseManifestVersion"],
            mr.CANONICAL_CASE_MANIFEST_VERSION)
        self.assertFalse(result["activation"]["activationAllowed"])
        self.assertTrue(result["activation"]["defaultModelUnchanged"])
        # Structural fixture lacking any required binding rejects before fit.
        no_split = copy.deepcopy(package)
        no_split.pop("splitManifest")
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            self._run(no_split, bootstrap_replicates=2000,
                      validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code,
                         "missing_corrected_dataset_manifest")
        self.assertIn("splitManifest", str(ctx.exception))
        no_case = copy.deepcopy(package)
        no_case.pop("caseManifest")
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            self._run(no_case, bootstrap_replicates=2000,
                      validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "missing_case_manifest")
        # Tampered per-case universe/provenance fails before fit.
        bad = copy.deepcopy(package)
        record = next(iter(
            bad["components"]["released_baseline"]["cases"]))
        record["caseUniverse"]["forecastOpportunity"] = False
        record["caseUniverse"]["authoritativeActivationEligible"] = False
        record["coverage"]["caseUniverse"] = copy.deepcopy(
            record["caseUniverse"])
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            self._run(bad, bootstrap_replicates=2000,
                      validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "case_universe_ineligible")
        # Synthetic/legacy diagnostic fixture path remains explicit.
        synthetic = self._run(_package("score_only"), bootstrap_replicates=5)
        self.assertTrue(synthetic["preFitReport"]["diagnosticFixturePath"])
        self.assertFalse(synthetic["preFitReport"]["realEvidenceBound"])
        self.assertFalse(synthetic["preFitReport"]["authoritativeEligible"])
        self.assertFalse(synthetic["activation"]["activationAllowed"])

    def test_one_game_multi_game_weekly_score_only_fallback_and_manifest(self):
        package = _package("score_only")
        validated = mee.validate_ensemble_package(package)
        weekly = validated["weeklyCoverage"]
        self.assertEqual(weekly["multiGamePlayerWeeks"], 1)
        self.assertGreaterEqual(weekly["oneGamePlayerWeeks"], 10)
        self.assertEqual(weekly["maxGamesPerPlayerWeek"], 2)
        multi = [item for item in weekly["playerWeeks"].values()
                 if item["playerId"] == "pdevmulti"]
        self.assertEqual(len(multi), 1)
        self.assertEqual(sorted(multi[0]["games"]), ["gdevm1", "gdevm2"])
        self.assertTrue(multi[0]["multiGame"])
        self.assertEqual(
            me.resolve_scoring_config(scoring_version=PRIMARY_VERSION)
            ["scoringWeights"], PRIMARY_WEIGHTS)
        self.assertEqual(me.compare_weekly_game_sets(["g1", "g2"],
                                                     ["g2", "g1"]),
                         ["g1", "g2"])
        with self.assertRaisesRegex(ValueError, "identical game sets"):
            me.compare_weekly_game_sets(["g1", "g2"], ["g1"])
        # Weekly sampling one-game/multi-game keeps independent default.
        box_pkg = _package("rescoreable_box")
        box_validated = mee.validate_ensemble_package(box_pkg)
        cohort = box_validated["cohort"]
        multi_cases = [case for case in cohort["cases"]
                       if case["playerId"] == "pdevmulti"]
        self.assertEqual(len(multi_cases), 2)
        game_cases = {}
        for case in multi_cases:
            preds = {cid: a10b._component_prediction_from_case(
                case, cid, cohort) for cid in cohort["componentIds"]}
            game_cases[case["gameId"]] = {
                "case": {"caseId": case["caseId"], "origin": case["origin"],
                         "targetDate": case["targetDate"],
                         "gameId": case["gameId"],
                         "playerId": case["playerId"],
                         "featureVersion": case["featureVersion"],
                         "league": case["leagueId"]},
                "predictions": preds,
            }
        multi_path = me.sample_weekly_path(
            game_cases, {"released_baseline": 0.5, "task3_forest_box": 0.5},
            ensemble_kind="rescoreable_box", scoring_weights=PRIMARY_WEIGHTS,
            scoring_version=PRIMARY_VERSION, draw_count=12, seed=51,
            training_cutoff="2026-04-20")
        self.assertEqual(multi_path["componentPersistence"], False)
        self.assertEqual(multi_path["weeklyGate"]["defaultPolicy"],
                         "independent_played_game_component_draws")
        self.assertEqual(multi_path["scoringVersion"], PRIMARY_VERSION)
        self.assertFalse(multi_path["weeklyGate"]["reopenRequired"])
        expected_sum = sum(
            multi_path["perGame"][gid]["scoreDraws"]
            for gid in multi_path["gameIds"])
        np.testing.assert_allclose(multi_path["pathScoreDraws"], expected_sum)
        for gid in multi_path["gameIds"]:
            game = multi_path["perGame"][gid]
            self.assertIn("boxScoreDraws", game)
            self.assertIn("minutesDraws", game)
            rescored = sl.score_box_arrays(
                game["boxScoreDraws"], PRIMARY_WEIGHTS,
                minutes=game["minutesDraws"])
            np.testing.assert_allclose(game["scoreDraws"], rescored, atol=1e-9)
        persisted = me.sample_weekly_path(
            game_cases, {"released_baseline": 0.5, "task3_forest_box": 0.5},
            ensemble_kind="rescoreable_box", scoring_weights=PRIMARY_WEIGHTS,
            scoring_version=PRIMARY_VERSION, draw_count=12, seed=51,
            component_persistence=True, training_cutoff="2026-04-20")
        self.assertTrue(persisted["weeklyGate"]["reopenRequired"])
        self.assertEqual(persisted["componentChoiceMethod"],
                         "persisted_once_per_path")
        one_game_path = me.sample_weekly_path(
            {next(iter(game_cases)): next(iter(game_cases.values()))},
            {"released_baseline": 0.5, "task3_forest_box": 0.5},
            ensemble_kind="rescoreable_box", scoring_weights=PRIMARY_WEIGHTS,
            scoring_version=PRIMARY_VERSION, draw_count=12, seed=52,
            training_cutoff="2026-04-20")
        only_gid = next(iter(game_cases))
        np.testing.assert_allclose(
            one_game_path["pathScoreDraws"],
            one_game_path["perGame"][only_gid]["scoreDraws"])
        # Score-only explicit fallback remains counted and scored.
        fallback_package = _package("score_only")
        _make_direct_fallback_valid(fallback_package)
        fallback_result = self._run(fallback_package)
        self.assertEqual(
            fallback_result["preFitReport"]["fallbackScoredCases"], 3)
        self.assertGreaterEqual(
            fallback_result["preFitReport"]["fallbackAccounting"][
                "fallbackReasons"].get(
                    "component_unavailable_donor_fallback", 0), 1)
        self.assertEqual(fallback_result["activation"]["activationStatus"],
                         "experimental_blocked_non_real_evidence")
        # Manifest runner + CLI accept relative packagePath with sha check.
        with tempfile.TemporaryDirectory(prefix="a10b-test-manifest-") as tmp:
            tmp_path = Path(tmp)
            package_path = tmp_path / "package.json"
            package_path.write_text(json.dumps(package), encoding="utf-8")
            import hashlib
            package_sha = hashlib.sha256(
                package_path.read_bytes()).hexdigest()
            manifest = {
                "manifestVersion": a10b.A10B_MANIFEST_VERSION,
                "packagePath": "package.json",
                "packageSha256": package_sha,
                "syntheticOnly": True,
                "notRealEvidence": True,
            }
            manifest_result = a10b.run_package_pipeline_from_manifest(
                manifest, base_dir=tmp, bootstrap_replicates=5,
                created_utc="2026-12-22T00:00:00Z")
            self.assertEqual(manifest_result["source"]["packageSha256"],
                             package_sha)
            package_run = self._run(package, bootstrap_replicates=5)
            self.assertEqual(manifest_result["weights"]["weights"],
                             package_run["weights"]["weights"])
            bad_manifest = dict(manifest, packageSha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "packageSha256 disagrees"):
                a10b.run_package_pipeline_from_manifest(
                    bad_manifest, base_dir=tmp, bootstrap_replicates=5)
            manifest_path = tmp_path / "run_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            options = SimpleNamespace(
                action="ml", ml_action="ensemble-fit",
                input=manifest_path, output=tmp_path / "metadata",
                scoring=None, ensemble_kind=None, fallback_policy=None,
                evidence_kind=None, optimizer_method="slsqp",
                bootstrap_replicates=5, earlier_folds=None)
            cli_result = me.cli_command(options)
            self.assertEqual(cli_result["action"], "ensemble-fit")
            self.assertIn("sampler", cli_result)
            self.assertIn("preFitReport", cli_result)
            self.assertTrue(cli_result["sampler"]["selfCheck"]["allPassed"])
            loaded = me.load_ensemble_metadata(tmp_path / "metadata")
            self.assertEqual(loaded["payload"]["pipelineVersion"],
                             a10b.A10B_PIPELINE_VERSION)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
