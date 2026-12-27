"""A04b acceptance tests for candidate fallback adapters.

Covers forest, composer/real-head seams, shooting/counts outputs and the
direct/ensemble integration using the shared A04a prediction contract and the
A16a canonical coherent-line validator.  All data are synthetic fixtures.
"""
from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np

from . import ml_components as mc
from . import ml_components_real as mcr
from . import ml_counts
from . import ml_direct as md
from . import ml_ensemble as me
from . import ml_features as mf
from . import ml_forest as ff
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import ml_shooting as ms
from . import model
from . import scoring_line as sl
from . import test_ml_components as tc
from . import test_ml_counts as tcnt
from . import test_ml_direct as td
from . import test_ml_prediction_contract as tp
from . import test_ml_replay as tr
from . import test_ml_shooting as tshoot

FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" /
                "part2_task1" / "feature_fixture.json")


def _assert_outcome(test, output, *, expected_status=None, expected_reason=None):
    outcome = output.get("predictionOutcome")
    test.assertIsInstance(outcome, dict)
    if expected_status is not None:
        test.assertEqual(outcome["status"], expected_status)
    if expected_reason is not None:
        test.assertIn(expected_reason, outcome.get("reasons") or [])
    mpc.validate_prediction_outcome(
        outcome, output=output,
        expected_draw_count=(None if outcome["status"] == mpc.STATUS_EXCLUDED
                             else outcome["usableDrawCount"]))
    return outcome


def _assert_box_output(test, output, testcase, *, weights, draw_count, seed,
                       allow_rescore=False):
    outcome = _assert_outcome(test, output)
    validation = mr.validate_candidate_output(
        output, testcase, draw_count=draw_count, scoring_weights=weights,
        expected_seed=int(seed), allow_rescore=allow_rescore)
    test.assertTrue(validation["valid"])
    status = mpc.classify_output(output)
    if status == mpc.STATUS_EXCLUDED:
        test.assertEqual(validation["drawCount"], 0)
        test.assertIsNone(validation["scoreDraws"])
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            test.assertNotIn(key, output)
        return None
    test.assertEqual(validation["contractStatus"], status)
    box = output.get("boxScoreDraws")
    test.assertIsInstance(box, dict)
    resolved = sl.resolve_box_arrays(box, context="test candidate box")
    test.assertEqual(resolved["drawCount"], int(draw_count))
    minutes = sl.validate_minutes_array(
        output["minutesDraws"], label="candidate minutesDraws",
        length=int(draw_count), allow_zero=True)
    rescored = sl.score_box_arrays(
        resolved["fields"], weights, minutes=minutes,
        context="test candidate rescore")
    np.testing.assert_allclose(
        np.asarray(output["scoreDraws"], dtype=float), rescored,
        atol=1e-9, rtol=0)
    if status == mpc.STATUS_FALLBACK:
        meta = output.get("fallbackMetadata") or outcome.get("fallbackMetadata")
        test.assertIsInstance(meta, dict)
        test.assertEqual(meta["source"], meta["source"].strip())
        test.assertTrue(meta["version"])
        test.assertTrue(meta["reason"])
        test.assertGreater(meta["usableDrawCount"], 0)
        test.assertEqual(meta["scoringVersion"],
                         model.scoring_version(weights))
        test.assertEqual(meta["scoringWeightsSha256"],
                         mpc.scoring_identity(
                             model.scoring_version(weights),
                             weights)["scoringWeightsSha256"])
        test.assertEqual(meta["independentEvidence"],
                         not meta["delegatedToReleased"])
        if outcome.get("delegatedToReleased"):
            test.assertFalse(meta["independentEvidence"])
    else:
        test.assertIsNone(output.get("fallbackMetadata"))
    return validation


class DirectFallbackRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = mf.read_feature_dataset(td.FIXTURE_DATASET)
        cls.cases = cls.dataset["cases"]
        cls.outcomes = cls.dataset["outcomes"]
        cls.candidate = td.tiny_fit(
            cls.cases, cls.outcomes, cutoff="2027-01-15",
            feature_matrix=cls.dataset["features"])
        cls.base_case = copy.deepcopy(cls.cases[0])
        cls.base_case["targetDate"] = "2027-01-17"
        cls.base_case["origin"] = "2027-01-16T12:00:00+00:00"
        cls.base_case["informationCutoff"] = cls.base_case["origin"]
        cls.base_case["knownDateBound"] = cls.base_case["origin"]
        cls.base_case["outcomeId"] = mf.outcome_id(
            cls.base_case["targetDate"], cls.base_case["gameId"],
            cls.base_case["playerId"])
        cls.base_case["caseId"] = mr.replay.case_id(
            cls.base_case["origin"], cls.base_case["targetDate"],
            cls.base_case["playerId"], cls.base_case["gameId"])
        cls.base_case["seed"] = mf.case_seed(
            cls.base_case["origin"], cls.base_case["targetDate"],
            cls.base_case["gameId"], cls.base_case["playerId"],
            cls.base_case.get("scoringVersion", mr.PRIMARY_SCORING_VERSION),
            cls.base_case["featureVersion"])
        cls.seed = int(cls.base_case["seed"])
        cls.weights = dict(mr.PRIMARY_WEIGHTS)

    def test_unfitted_invalid_features_cutoff_scoring_and_official_zero(self):
        unfitted = md.DirectQuantileCandidate()
        output = unfitted.predict(
            self.base_case, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        outcome = _assert_outcome(self, output, expected_status="excluded")
        self.assertEqual(outcome["rawStatus"], "unavailable")
        self.assertIn("not_fitted", outcome["reasons"])
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertNotIn(key, output)
        validation = mr.validate_candidate_output(
            output, self.base_case, draw_count=6, scoring_weights=self.weights,
            expected_seed=self.seed, allow_rescore=False)
        self.assertEqual(validation["contractStatus"], "excluded")

        override = copy.deepcopy(self.base_case)
        override["coverage"]["statusOverride"] = True
        override_output = unfitted.predict(
            override, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        override_outcome = _assert_outcome(
            self, override_output, expected_status="official_status_zero")
        self.assertTrue(override_outcome["officialStatusZero"])
        self.assertEqual(override_output["scoreDraws"], [0.0] * 6)
        self.assertNotIn("boxScoreDraws", override_output)
        self.assertNotIn("minutesDraws", override_output)
        self.assertEqual(mr.validate_candidate_output(
            override_output, override, draw_count=6,
            scoring_weights=self.weights, expected_seed=self.seed,
            allow_rescore=False)["contractStatus"], "official_status_zero")

        wrong_case = copy.deepcopy(self.base_case)
        wrong_case["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        with self.assertRaises(ValueError):
            self.candidate.predict(
                wrong_case, draw_count=6, seed=self.seed,
                scoring_weights=self.weights)
        with self.assertRaisesRegex(ValueError, "cannot be rescored"):
            self.candidate.predict(
                self.base_case, draw_count=6, seed=self.seed,
                scoring_weights=mr.ALTERNATE_WEIGHTS)
        stale_case = copy.deepcopy(self.base_case)
        stale_case["targetDate"] = "2027-01-15"
        stale_output = self.candidate.predict(
            stale_case, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        self.assertIn("target_date_not_after_training_cutoff",
                      _assert_outcome(self, stale_output)["reasons"])
        bad_features = copy.deepcopy(self.base_case)
        bad_features["features"] = [None] * len(bad_features["features"])
        bad_output = self.candidate.predict(
            bad_features, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        self.assertIn("no_valid_features",
                      _assert_outcome(self, bad_output)["reasons"])
        truncated = copy.deepcopy(self.base_case)
        truncated["features"] = truncated["features"][:100]
        truncated["featureVectorLength"] = 100
        truncated_output = self.candidate.predict(
            truncated, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        self.assertIn("missing_feature_columns",
                      _assert_outcome(self, truncated_output)["reasons"])

    def test_replayed_played_zero_and_official_override_remain_distinct(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        zero_line = tr.fixed_box_line(
            pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0,
            oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0, tf=0, ff=0)
        cases, outcomes = [], {}
        played_case = tr.make_case(
            "2027-01-10", "pz", "gzero", split="reserved_diagnostic",
            origin="2027-01-09T12:00:00+00:00")
        override_case = tr.make_case(
            "2027-01-12", "po", "gover", split="reserved_diagnostic",
            origin="2027-01-11T12:00:00+00:00", override=True)
        for case in (played_case, override_case):
            cases.append(case)
            outcome = tr.make_outcome(
                case["targetDate"], case["playerId"], case["gameId"],
                line=zero_line, minutes=18.0)
            outcomes[case["outcomeId"]] = outcome
        candidate = tp._SegmentedCandidate({}, draw_value=10.0)
        result = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights, fit=False,
            thresholds=[5.0, 10.0], bootstrap_replicates=3,
            include_case_lists=True)
        counts = result["caseCounts"]
        # Legacy usable metrics include the valid official override, while
        # the contract keeps official_status_zero separate from native usable.
        self.assertEqual(counts["usableScoredCases"], 2)
        self.assertEqual(counts["officialStatusZeroScoredCases"], 1)
        self.assertEqual(counts["contractUsablePredictionCases"], 1)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        statuses = {entry["caseId"]: entry
                    for entry in result["casePredictionStatuses"]}
        played = statuses[played_case["caseId"]]
        self.assertEqual(played["contractStatus"], "usable")
        self.assertEqual(played["predictionStatus"], "usable")
        override = statuses[override_case["caseId"]]
        self.assertEqual(override["contractStatus"], "official_status_zero")
        self.assertTrue(override["overrideApplied"])
        # Actual played zero is scored as zero, not an excluded/DNP outcome.
        self.assertEqual(result["metrics"]["usable"]["cases"], 2)
        self.assertIsNotNone(result["metrics"]["usable"]["metrics"])
        self.assertIsNotNone(result["metrics"]["usable"]["metrics"])
        self.assertIsNotNone(
            result["metrics"]["usable"]["metrics"]["strictBeatBrier"])


class ForestAdapterFallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidate, cls.outcomes, cls.donors = \
            ff.build_synthetic_audit_candidate()
        cls.weights = dict(mr.PRIMARY_WEIGHTS)
        cls.first_col = cls.candidate._selected_columns[0]
        cls.second_col = cls.candidate._selected_columns[1]

    def _thin_case(self, *, target_date="2026-02-01", player="pThin",
                   game="gThin", origin=None):
        case = ff._audit_case(
            "forest_thin", feature_values={self.first_col: 10.0,
                                           self.second_col: 0.0},
            target_date=target_date, origin=origin, player=player,
            team="T1", game=game)
        case["split"] = "forest_eval"
        return case

    def _early_cutoff_candidate(self):
        candidate = copy.deepcopy(self.candidate)
        candidate.training_cutoff = "2025-11-29"
        candidate.fit_manifest = mr.make_consumer_fit_manifest(
            model_version=candidate.candidateVersion,
            training_cutoff="2025-11-29",
            training_outcome_ids=["2025-11-28|gOld|pOld"],
            training_outcome_date_range={"from": "2025-11-28",
                                         "to": "2025-11-28"},
            feature_version=mf.FEATURE_VERSION,
            preprocessing_version="forest_growth_median_flag_preprocessing_1",
            execution_timestamp="2025-11-28T00:00:00+00:00")
        return candidate

    def _append_outcome(self, case):
        outcome = ff._audit_outcome(
            case["targetDate"], case["gameId"], case["playerId"],
            case["team"], 30.0,
            tr.fixed_box_line(pts=16, fgm=6, fga=12, fg3m=1, fg3a=3,
                              ftm=3, fta=4, oreb=1, dreb=4, ast=3, stl=1,
                              blk=1, tov=2, pf=2, tf=0, ff=0))
        self.outcomes[outcome["outcomeId"]] = outcome
        return outcome

    def test_thin_support_missing_features_and_coherent_lines(self):
        thin = self._thin_case()
        output = self.candidate.predict(
            thin, draw_count=10, seed=int(thin["seed"]),
            scoring_weights=self.weights)
        outcome = _assert_outcome(
            self, output, expected_status="fallback",
            expected_reason="thin_support_mixed_raw_simulator")
        meta = output["fallbackMetadata"]
        self.assertEqual(outcome["fallbackMetadata"], meta)
        self.assertEqual(meta["source"], self.candidate.candidateId)
        self.assertEqual(meta["version"], self.candidate.candidateVersion)
        self.assertEqual(meta["reason"], "thin_support_mixed_raw_simulator")
        self.assertEqual(meta["usableDrawCount"], 10)
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        self.assertEqual(meta["provenance"]["boxLinePolicy"],
                         "complete_16_field_observed_donor_box_lines_with_"
                         "aligned_minutes")
        _assert_box_output(self, output, thin, weights=self.weights,
                           draw_count=10, seed=int(thin["seed"]))
        self.assertEqual(output["outputKind"], "rescoreable_box")
        self.assertEqual(output["coverage"]["status"], "fallback")
        self.assertEqual(output["coverage"]["fallbackReason"],
                         "thin_support_mixed_raw_simulator")
        # Forest-only thin support remains a genuine whole-line fallback.
        early_thin = self._thin_case(
            target_date="2025-12-01", player="pOldThin", game="gOldThin",
            origin="2025-11-30T12:00:00+00:00")
        forest_only = self._early_cutoff_candidate().predict(
            early_thin, draw_count=8, seed=int(early_thin["seed"]),
            scoring_weights=self.weights)
        forest_meta = _assert_outcome(
            self, forest_only, expected_status="fallback")["fallbackMetadata"]
        self.assertEqual(forest_meta["reason"],
                         "thin_support_raw_unavailable_forest_only")
        _assert_box_output(self, forest_only, early_thin,
                           weights=self.weights, draw_count=8,
                           seed=int(early_thin["seed"]))
        # Missing/invalid feature rows route to explicit whole-line raw
        # fallback (or exclusion) and never fabricate zero draws.
        missing_features = self._thin_case(player="pMissingFeat",
                                           game="gMissingFeat")
        missing_features["features"] = None
        missing_out = self.candidate.predict(
            missing_features, draw_count=8, seed=int(missing_features["seed"]),
            scoring_weights=self.weights)
        missing_outcome = _assert_outcome(
            self, missing_out, expected_status="fallback")
        self.assertIn("missing_or_invalid_target_features",
                      missing_outcome["reasons"])
        self.assertFalse(missing_out["fallbackMetadata"]["delegatedToReleased"])
        _assert_box_output(self, missing_out, missing_features,
                           weights=self.weights, draw_count=8,
                           seed=int(missing_features["seed"]))
        invalid_features = self._thin_case(
            target_date="2025-12-01", player="pInvalidFeat",
            game="gInvalidFeat", origin="2025-11-30T12:00:00+00:00")
        invalid_features["features"] = ["not-a-number"] * \
            len(invalid_features["features"])
        invalid_out = self._early_cutoff_candidate().predict(
            invalid_features, draw_count=8, seed=int(invalid_features["seed"]),
            scoring_weights=self.weights)
        invalid_outcome = _assert_outcome(
            self, invalid_out, expected_status="excluded")
        self.assertEqual(invalid_outcome["rawStatus"], "unavailable")
        self.assertIn("missing_or_invalid_target_features",
                      invalid_outcome["reasons"])
        self.assertIn("no_forest_or_raw_donors_available",
                      invalid_outcome["reasons"])
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertNotIn(key, invalid_out)

    def test_absent_donor_central_provider_and_official_zero(self):
        no_raw = ff._audit_case(
            "forest_no_raw",
            feature_values={self.first_col: 10.0, self.second_col: 10.0},
            target_date="2025-12-01",
            origin="2025-11-30T12:00:00+00:00",
            player="pNoRaw", team="T1", game="gNoRaw")
        no_raw["split"] = "forest_eval"
        replay_candidate = self._early_cutoff_candidate()
        sim = replay_candidate.simulate_case(
            no_raw, draw_count=10, seed=int(no_raw["seed"]),
            scoring_weights=self.weights)
        self.assertTrue(sim["unavailable"])
        output = sim["output"]
        outcome = _assert_outcome(
            self, output, expected_status="excluded",
            expected_reason="no_forest_or_raw_donors_available")
        self.assertEqual(outcome["rawStatus"], "unavailable")
        self.assertEqual(outcome["usableDrawCount"], 0)
        self.assertIsNone(outcome["fallbackMetadata"])
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertNotIn(key, output)
        validated = mr.validate_candidate_output(
            output, no_raw, draw_count=10, scoring_weights=self.weights,
            expected_seed=int(no_raw["seed"]), allow_rescore=True)
        self.assertEqual(validated["contractStatus"], "excluded")
        self.assertIsNone(validated["scoreDraws"])

        thin = self._thin_case(player="pThinReplay", game="gThinReplay")
        self._append_outcome(thin)
        outcome_no_raw = self._append_outcome(no_raw)
        weights = self.weights
        provider = mpc.StubReleasedProvider(
            base_score=17.0, spread=8.0, seed_salt=5)
        replay = mr.run_replay(
            replay_candidate, cases=copy.deepcopy([thin, no_raw]),
            outcomes=dict(self.outcomes),
            evaluation_split="forest_eval",
            training_split="forest_training", draw_count=10,
            scoring_weights=weights, fit=False,
            released_provider=provider, thresholds=[5.0, 10.0],
            bootstrap_replicates=3, include_case_lists=True)
        counts = replay["caseCounts"]
        self.assertEqual(counts["fallbackPredictionCases"], 2)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        self.assertEqual(counts["releasedFallbackPredictionCases"], 1)
        self.assertEqual(replay["releasedFallback"]
                         ["exactReferenceDistributionMatches"], 1)
        statuses = {entry["caseId"]: entry
                    for entry in replay["casePredictionStatuses"]}
        thin_entry = statuses[thin["caseId"]]
        self.assertFalse(thin_entry["releasedFallback"])
        self.assertEqual(thin_entry["fallbackMetadata"]["reason"],
                         "thin_support_mixed_raw_simulator")
        released_entry = statuses[no_raw["caseId"]]
        self.assertTrue(released_entry["releasedFallback"])
        meta = released_entry["fallbackMetadata"]
        self.assertEqual(meta["source"], "stub_released_simulator")
        self.assertEqual(meta["version"], "stub-released-simulator-1")
        self.assertEqual(meta["reason"], "no_forest_or_raw_donors_available")
        self.assertEqual(meta["usableDrawCount"], 10)
        self.assertTrue(meta["delegatedToReleased"])
        self.assertFalse(meta["independentEvidence"])
        self.assertEqual(meta["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(
            meta["scoringWeightsSha256"],
            mpc.scoring_identity(mr.PRIMARY_SCORING_VERSION,
                                 weights)["scoringWeightsSha256"])
        self.assertFalse(released_entry["releasedFallback"] is False)
        # Score-only released fallback must never invent boxes or minutes.
        reference = mr._released_reference_predict(
            provider, no_raw, 10, int(no_raw["seed"]), weights,
            mr.PRIMARY_SCORING_VERSION)
        provider_draws = provider.predict(
            no_raw, draw_count=10, seed=int(no_raw["seed"]),
            scoring_weights=weights)["scoreDraws"]
        self.assertEqual(reference["scoreDraws"].tolist(),
                         [float(value) for value in provider_draws])
        fallback_output = mr._released_fallback_output(
            replay_candidate, no_raw, reference, 10, int(no_raw["seed"]),
            weights, mr.PRIMARY_SCORING_VERSION, "2025-11-29",
            "no_forest_or_raw_donors_available")
        self.assertEqual(fallback_output["scoreDraws"], provider_draws)
        self.assertNotIn("boxScoreDraws", fallback_output)
        self.assertNotIn("minutesDraws", fallback_output)
        self.assertEqual(fallback_output["coverage"]["boxLinePolicy"],
                         "score_only_no_boxes_or_minutes_invented")
        # Coherent raw-box provider fallback carries whole lines + minutes.
        box_provider = tp._BoxReleasedProvider(minutes=27.5)
        box_reference = mr._released_reference_predict(
            box_provider, no_raw, 10, int(no_raw["seed"]), weights,
            mr.PRIMARY_SCORING_VERSION)
        box_fallback = mr._released_fallback_output(
            replay_candidate, no_raw, box_reference, 10, int(no_raw["seed"]),
            weights, mr.PRIMARY_SCORING_VERSION, "2025-11-29",
            "no_forest_or_raw_donors_available")
        box_validation = _assert_box_output(
            self, box_fallback, no_raw, weights=weights, draw_count=10,
            seed=int(no_raw["seed"]))
        self.assertEqual(box_validation["contractStatus"], "fallback")
        self.assertEqual(box_fallback["coverage"]["boxLinePolicy"],
                         "coherent_whole_released_box_lines")
        self.assertEqual(box_fallback["minutesDraws"], [27.5] * 10)
        self.assertEqual(
            box_fallback["boxScoreDraws"],
            {field: [int(box_provider.line[field])] * 10
             for field in model.COUNTS})
        # Incompatible/incomplete box lines are rejected, never patched.
        incomplete = tp._BoxReleasedProvider(minutes=27.5)
        incomplete.line.pop("tf")
        incomplete_replay = mr.run_replay(
            replay_candidate, cases=copy.deepcopy([no_raw]),
            outcomes={outcome_no_raw["outcomeId"]:
                      outcome_no_raw},
            evaluation_split="forest_eval",
            training_split="forest_training", draw_count=10,
            scoring_weights=weights, fit=False,
            released_provider=incomplete, thresholds=[5.0, 10.0],
            bootstrap_replicates=2, include_case_lists=True)
        self.assertEqual(incomplete_replay["caseCounts"]
                         ["fallbackPredictionCases"], 0)
        self.assertEqual(incomplete_replay["caseCounts"]
                         ["excludedPredictionCases"], 1)
        self.assertTrue(any(
            "released_provider_invalid_box_lines" in key
            for key in incomplete_replay["excludedReasons"]))

        override = copy.deepcopy(thin)
        override["coverage"]["statusOverride"] = True
        override["playerId"] = "pOverride"
        override["gameId"] = "gOverride"
        override["caseId"] = "override-forest-case"
        override_out = self.candidate.predict(
            override, draw_count=6, seed=7, scoring_weights=weights)
        override_outcome = _assert_outcome(
            self, override_out, expected_status="official_status_zero")
        self.assertTrue(override_outcome["officialStatusZero"])
        self.assertEqual(override_out["scoreDraws"], [0.0] * 6)
        self.assertEqual(override_out["minutesDraws"], [0.0] * 6)
        for field in model.COUNTS:
            self.assertEqual(override_out["boxScoreDraws"][field], [0] * 6)
        self.assertFalse(override_out["fallback"])
        validated_override = mr.validate_candidate_output(
            override_out, override, draw_count=6,
            scoring_weights=weights, expected_seed=7,
            allow_rescore=False)
        self.assertEqual(validated_override["contractStatus"],
                         "official_status_zero")


class ComponentsAdapterFallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)
        cls.weights = dict(mr.PRIMARY_WEIGHTS)

    def candidate(self, **overrides):
        options = dict(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=self.donors, evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        options.update(overrides)
        return mc.ComponentsCandidate(**options)

    def test_usable_fixture_component_contract_and_coherent_lines(self):
        output = self.candidate().predict(
            self.case, draw_count=8, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        outcome = _assert_outcome(self, output, expected_status="usable")
        self.assertFalse(outcome["officialStatusZero"])
        self.assertIsNone(outcome["fallbackMetadata"])
        self.assertEqual(output["outputKind"], "rescoreable_box")
        self.assertFalse(output["delegatedToReleased"])
        self.assertFalse(output["provenance"]["delegatedToReleased"])
        self.assertTrue(output["provenance"]["independentEvidence"])
        _assert_box_output(self, output, self.case, weights=self.weights,
                           draw_count=8, seed=int(self.case["seed"]))

    def test_missing_head_baseline_minutes_and_features_policies(self):
        missing_shooting = self.candidate(shooting_head=None,
                                          fallback_mode="exclude")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            missing_shooting.predict(
                self.case, draw_count=6, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "SHOOTING_UNAVAILABLE")
        empirical = self.candidate(shooting_head=None,
                                   fallback_mode="empirical_donor")
        emp_out = empirical.predict(
            self.case, draw_count=6, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        emp_outcome = _assert_outcome(
            self, emp_out, expected_status="fallback",
            expected_reason="all_empirical_donor_fallback")
        meta = emp_out["fallbackMetadata"]
        self.assertEqual(outcome_reason(emp_outcome), "all_empirical_donor_fallback")
        self.assertEqual(meta["source"], mc.CANDIDATE_ID)
        self.assertEqual(meta["version"], mc.COMPOSER_VERSION)
        self.assertEqual(meta["reason"], "all_empirical_donor_fallback")
        self.assertEqual(meta["usableDrawCount"], 6)
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        _assert_box_output(self, emp_out, self.case, weights=self.weights,
                           draw_count=6, seed=int(self.case["seed"]))

        class NoneExposureHead:
            def expose(self, *args, **kwargs):
                return None

        missing_baseline = self.candidate(
            baseline_exposure_provider=NoneExposureHead(),
            ablation="shooting_only", fallback_mode="exclude")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            missing_baseline.predict(
                self.case, draw_count=6, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        self.assertIn(caught.exception.code,
                      ("EXPOSURE_UNAVAILABLE", "BASELINE_EXPOSURE_UNAVAILABLE"))
        missing_baseline_fallback = self.candidate(
            baseline_exposure_provider=NoneExposureHead(),
            ablation="shooting_only", fallback_mode="empirical_donor")
        baseline_out = missing_baseline_fallback.predict(
            self.case, draw_count=6, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        _assert_outcome(self, baseline_out, expected_status="fallback")
        _assert_box_output(self, baseline_out, self.case, weights=self.weights,
                           draw_count=6, seed=int(self.case["seed"]))

        missing_minutes = self.candidate(minutes_head=None,
                                         fallback_mode="exclude")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            missing_minutes.predict(
                self.case, draw_count=6, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "MINUTES_UNAVAILABLE")
        bad_shape = self.candidate(
            minutes_head=tc.BrokenExposureHead("draw_count"),
            fallback_mode="exclude")
        with self.assertRaises(ValueError):
            bad_shape.predict(
                self.case, draw_count=6, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        bad_shape_fallback = self.candidate(
            minutes_head=tc.BrokenExposureHead("draw_count"),
            fallback_mode="empirical_donor")
        shape_out = bad_shape_fallback.predict(
            self.case, draw_count=6, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        _assert_outcome(self, shape_out, expected_status="fallback")
        _assert_box_output(self, shape_out, self.case, weights=self.weights,
                           draw_count=6, seed=int(self.case["seed"]))

        missing_features = copy.deepcopy(self.case)
        missing_features["features"] = None
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            self.candidate(fallback_mode="exclude").predict(
                missing_features, draw_count=6,
                seed=int(missing_features["seed"]),
                scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "INVALID_FEATURES")
        feature_fallback = self.candidate(
            fallback_mode="empirical_donor").predict(
                missing_features, draw_count=6,
                seed=int(missing_features["seed"]),
                scoring_weights=self.weights)
        _assert_outcome(self, feature_fallback, expected_status="fallback")
        _assert_box_output(self, feature_fallback, missing_features,
                           weights=self.weights, draw_count=6,
                           seed=int(missing_features["seed"]))

        stale = copy.deepcopy(self.case)
        stale_candidate = self.candidate(
            training_cutoff="2099-01-01", fallback_mode="exclude")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            stale_candidate.predict(
                stale, draw_count=6, seed=int(stale["seed"]),
                scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "STALE_FIT_CUTOFF")
        stale_fallback = self.candidate(
            training_cutoff="2099-01-01",
            fallback_mode="empirical_donor").predict(
                stale, draw_count=6, seed=int(stale["seed"]),
                scoring_weights=self.weights)
        stale_outcome = _assert_outcome(
            self, stale_fallback, expected_status="excluded")
        self.assertEqual(stale_fallback["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertNotIn("boxScoreDraws", stale_fallback)
        self.assertNotIn("scoreDraws", stale_fallback)

    def test_required_discipline_policy_and_coherent_substitution(self):
        incomplete_line = tc.base_line(pf=2, tf=0, ff=0)
        incomplete_line.pop("pf")
        complete_line = tc.base_line(pf=4, tf=0, ff=1)
        missing_donor = tc.outcome_record(
            "2026-12-20", player_id="p-missing", game_id="g-missing",
            minutes=28.0, starter=False, line=incomplete_line)
        complete_donor = tc.outcome_record(
            "2026-12-20", player_id="p-complete", game_id="g-complete",
            minutes=28.0, starter=False, line=complete_line)
        donors = mc.donor_pool_from_outcomes([missing_donor, complete_donor])
        output = self.candidate(
            minutes_head=tc.ConstantMinutesHead(28.0), donors=donors,
            training_cutoff="2026-12-20").predict(
                self.case, draw_count=32, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        outcome = _assert_outcome(
            self, output, expected_status="fallback",
            expected_reason="discipline_missing_substituted")
        meta = output["fallbackMetadata"]
        self.assertEqual(meta["source"], mc.CANDIDATE_ID)
        self.assertEqual(meta["version"], mc.COMPOSER_VERSION)
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        self.assertIn("DISCIPLINE_FIELDS_MISSING_SKIPPED",
                      output["provenance"]["discipline"]["reasons"])
        self.assertTrue(any(output["fallbackFlags"]))
        self.assertEqual(output["boxScoreDraws"]["pf"], [4] * 32)
        _assert_box_output(self, output, self.case, weights=self.weights,
                           draw_count=32, seed=int(self.case["seed"]))
        # Unverified complete numeric discipline stays tagged, not zeroed.
        unverified = tc.outcome_record(
            "2026-12-20", player_id="p-unverified", minutes=28.0,
            starter=False, line=complete_line, discipline_verified=False)
        unverified_output = self.candidate(
            minutes_head=tc.ConstantMinutesHead(28.0),
            donors=mc.donor_pool_from_outcomes([unverified]),
            training_cutoff="2026-12-20").predict(
                self.case, draw_count=8, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        unverified_outcome = _assert_outcome(
            self, unverified_output, expected_status="usable")
        self.assertIn("DISCIPLINE_PARTIALLY_VERIFIED",
                      unverified_output["provenance"]["discipline"]["reasons"])
        _assert_box_output(self, unverified_output, self.case,
                           weights=self.weights, draw_count=8,
                           seed=int(self.case["seed"]))
        only_missing = mc.donor_pool_from_outcomes([missing_donor])
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            self.candidate(
                minutes_head=tc.ConstantMinutesHead(28.0),
                donors=only_missing, fallback_mode="exclude",
                training_cutoff="2026-12-20").predict(
                    self.case, draw_count=4, seed=int(self.case["seed"]),
                    scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "NO_COMPLETE_DISCIPLINE_DONOR")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            self.candidate(
                minutes_head=tc.ConstantMinutesHead(28.0),
                donors=only_missing, fallback_mode="empirical_donor",
                training_cutoff="2026-12-20").predict(
                    self.case, draw_count=4, seed=int(self.case["seed"]),
                    scoring_weights=self.weights)
        self.assertEqual(caught.exception.code,
                         "ALL_EMPIRICAL_FALLBACK_UNAVAILABLE")

    def test_head_fallback_and_delegated_released_propagation(self):
        fixture_shooting = mc.FixtureShootingHead()

        class FallbackShootingHead:
            source_version = "fallback-shooting-test-1"

            def predict_fragment(self, case, exposure, *, seed=None,
                                 feature_context=None, metadata=None,
                                 **kwargs):
                fields = fixture_shooting.predict_fragment(
                    case, exposure, seed=seed,
                    feature_context=feature_context, metadata=metadata)
                n = len(exposure["gameMinutes"])
                fallback_flags = [True] * n
                return {
                    "shooting": fields,
                    "coverage": {"status": "fallback",
                                 "reason": "shooting_head_fallback"},
                    "fallbackFlags": fallback_flags,
                    "forecastBasis": "fallback_shooting_fixture",
                }

        fallback_output = self.candidate(
            shooting_head=FallbackShootingHead()).predict(
                self.case, draw_count=8, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        fallback_outcome = _assert_outcome(
            self, fallback_output, expected_status="fallback",
            expected_reason="shooting_head_fallback")
        self.assertFalse(fallback_output["fallbackMetadata"]["delegatedToReleased"])
        self.assertTrue(fallback_output["fallbackMetadata"]["independentEvidence"])
        self.assertTrue(any(fallback_output["fallbackFlags"]))
        self.assertTrue(fallback_output["coverage"]["headFallbacks"])
        _assert_box_output(self, fallback_output, self.case,
                           weights=self.weights, draw_count=8,
                           seed=int(self.case["seed"]))

        class DelegatedShootingHead:
            source_version = "delegated-shooting-test-1"

            def predict_fragment(self, case, exposure, *, seed=None,
                                 scoring_weights=None, feature_context=None,
                                 metadata=None, **kwargs):
                fields = fixture_shooting.predict_fragment(
                    case, exposure, seed=seed, feature_context=feature_context,
                    metadata=metadata)
                n = len(exposure["gameMinutes"])
                weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
                sv = model.scoring_version(weights)
                meta = mpc.build_fallback_metadata(
                    source="released_baseline_model", version="released-1",
                    reason="released_baseline_head", usable_draw_count=n,
                    scoring_version=sv, scoring_weights=weights,
                    delegated_to_released=True)
                return {
                    "shooting": fields,
                    "coverage": {"status": "fallback",
                                 "reason": "released_baseline_head"},
                    "fallbackMetadata": copy.deepcopy(meta),
                    "delegatedToReleased": True,
                    "forecastBasis": "released_model_fallback",
                    "fallbackFlags": [True] * n,
                }

        delegated_output = self.candidate(
            shooting_head=DelegatedShootingHead()).predict(
                self.case, draw_count=8, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        delegated_outcome = _assert_outcome(
            self, delegated_output, expected_status="fallback",
            expected_reason="released_baseline_head")
        meta = delegated_output["fallbackMetadata"]
        self.assertTrue(meta["delegatedToReleased"])
        self.assertFalse(meta["independentEvidence"])
        self.assertTrue(delegated_outcome["delegatedToReleased"])
        self.assertTrue(delegated_output["delegatedToReleased"])
        head_fallbacks = meta["provenance"]["headFallbacks"]
        self.assertTrue(head_fallbacks)
        self.assertEqual(head_fallbacks[0]["source"],
                         "released_baseline_model")
        self.assertEqual(head_fallbacks[0]["reason"],
                         "released_baseline_head")
        self.assertTrue(head_fallbacks[0]["delegatedToReleased"])
        _assert_box_output(self, delegated_output, self.case,
                           weights=self.weights, draw_count=8,
                           seed=int(self.case["seed"]))
        validated = me.validate_component_prediction(
            delegated_output,
            target_scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=self.weights)
        self.assertEqual(validated["contractStatus"], "fallback")
        self.assertTrue(validated["delegatedToReleased"])
        self.assertFalse(validated["independentEvidence"])
        self.assertFalse(validated["independence"]["independentEvidence"])
        fit_case = {
            "caseId": self.case["caseId"], "outcomeId": self.case["outcomeId"],
            "actual": 12.0, "caseWeight": 1.0, "playedEligible": True,
            "officialZeroOverride": False,
            "components": {},
        }
        fit_case["components"] = {
            "composer": {
                "available": True, "status": "fallback",
                "explicitFallback": True,
                "scoreDraws": np.asarray(delegated_output["scoreDraws"]),
            }
        }
        self.assertIsNone(me._case_fit_draws(fit_case, ["composer"]))
        with self.assertRaises(ValueError):
            me.fit_case_terms([fit_case], ["composer"])

    def test_replay_provider_fallback_exact_and_box_policy(self):
        missing = self.candidate(shooting_head=None, fallback_mode="exclude")
        replay_kwargs = dict(
            cases=copy.deepcopy(self.dataset["cases"]),
            outcomes=self.dataset["outcomes"],
            evaluation_split="fixture_validation", training_split="training",
            draw_count=6, scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", bootstrap_replicates=2,
            include_case_lists=True)
        provider = mpc.StubReleasedProvider(
            base_score=19.0, spread=9.0, seed_salt=4)
        with_provider = mr.run_replay(
            missing, released_provider=provider, **replay_kwargs)
        counts = with_provider["caseCounts"]
        self.assertEqual(counts["fallbackPredictionCases"], 14)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        self.assertEqual(counts["releasedFallbackPredictionCases"], 14)
        self.assertEqual(counts["releasedFallbackScoredCases"], 11)
        self.assertEqual(with_provider["releasedFallback"]
                         ["exactReferenceDistributionMatches"], 14)
        entry = next(item for item in with_provider["casePredictionStatuses"]
                     if item["predictionStatus"] == "fallback")
        meta = entry["fallbackMetadata"]
        self.assertEqual(meta["source"], "stub_released_simulator")
        self.assertEqual(meta["version"], "stub-released-simulator-1")
        self.assertEqual(meta["usableDrawCount"], 6)
        self.assertTrue(meta["delegatedToReleased"])
        self.assertFalse(meta["independentEvidence"])
        self.assertEqual(with_provider["metrics"]["fallback"]["cases"], 11)
        self.assertEqual(
            with_provider["metrics"]["fallback"]["componentMetrics"], {})
        self.assertIsNone(with_provider["metrics"]["fallback"]["minutesMetrics"])
        # Box-capable released provider supplies coherent whole lines/minutes.
        box_provider = tp._BoxReleasedProvider(minutes=27.5)
        box_replay = mr.run_replay(
            missing, released_provider=box_provider, **replay_kwargs)
        box_entry = next(
            item for item in box_replay["casePredictionStatuses"]
            if item["predictionStatus"] == "fallback")
        self.assertTrue(box_entry["releasedFallback"])
        self.assertGreaterEqual(
            box_replay["releasedFallback"]["exactReferenceDistributionMatches"],
            1)
        self.assertIsNotNone(
            box_replay["metrics"]["fallback"]["minutesMetrics"])


def outcome_reason(outcome):
    return outcome.get("reason") if isinstance(outcome, dict) else None


class HeadShootingCountsAndRealSeamTests(unittest.TestCase):
    def test_shooting_and_counts_contract_outputs(self):
        dataset = tshoot.fixture_dataset()
        exposure = tshoot.exposure_fixture()
        case = next(c for c in dataset["cases"]
                    if c["caseId"] == exposure["caseId"])
        fitted = tshoot.fitted_candidate()
        usable = fitted.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        _assert_box_output(self, usable, case, weights=mr.PRIMARY_WEIGHTS,
                           draw_count=exposure["drawCount"],
                           seed=exposure["seed"])
        self.assertEqual(usable["predictionOutcome"]["status"], "usable")
        empty = ms.ShootingHeads().fit([], {}, training_cutoff="2027-01-12")
        fallback_case = copy.deepcopy(case)
        fallback_case["features"] = [0.0] * len(mf.FEATURE_COLUMNS)
        exposure8 = mr.build_deterministic_exposure_fixture(
            fallback_case, draw_count=8)
        fallback = empty.predict(
            fallback_case, draw_count=8, seed=int(fallback_case["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure8})
        fallback_outcome = _assert_outcome(
            self, fallback, expected_status="fallback",
            expected_reason="head_fallback")
        self.assertEqual(fallback_outcome["fallbackMetadata"]["source"],
                         empty.candidateId)
        self.assertEqual(fallback_outcome["fallbackMetadata"]["version"],
                         empty.candidateVersion)
        self.assertEqual(fallback_outcome["fallbackMetadata"]
                         ["usableDrawCount"], 8)
        _assert_box_output(self, fallback, fallback_case,
                           weights=mr.PRIMARY_WEIGHTS, draw_count=8,
                           seed=int(fallback_case["seed"]))
        override_case = next(
            c for c in dataset["cases"]
            if (c.get("knownStatus") or {}).get("category") == "out")
        override = ms.ShootingHeads().predict(
            override_case, draw_count=8, seed=override_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        override_outcome = _assert_outcome(
            self, override, expected_status="official_status_zero")
        self.assertTrue(override_outcome["officialStatusZero"])
        self.assertEqual(override["scoreDraws"], [0.0] * 8)
        self.assertEqual(override["minutesDraws"], [0.0] * 8)
        for field in model.COUNTS:
            self.assertEqual(override["boxScoreDraws"][field], [0] * 8)
        self.assertEqual(mr.validate_candidate_output(
            override, override_case, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(override_case["seed"]),
            allow_rescore=False)["contractStatus"], "official_status_zero")

        cases, outcomes = tcnt.synthetic_training_set()
        counts_model = tcnt.fit_small(cases, outcomes)
        missing_case = tcnt.make_case(
            "2026-01-15", player="PX", game="GX", features=None, seed=555)
        missing_case["features"] = None
        counts_out = counts_model.predict(
            missing_case, draw_count=16, seed=555)
        counts_outcome = _assert_outcome(
            self, counts_out, expected_status="fallback",
            expected_reason="missing_case_features_role_pooled_prior")
        self.assertEqual(counts_outcome["fallbackMetadata"]["source"],
                         counts_model.candidateId)
        self.assertEqual(counts_outcome["fallbackMetadata"]["version"],
                         counts_model.candidateVersion)
        self.assertEqual(counts_outcome["fallbackMetadata"]
                         ["usableDrawCount"], 16)
        _assert_box_output(self, counts_out, missing_case,
                           weights=mr.PRIMARY_WEIGHTS, draw_count=16,
                           seed=555, allow_rescore=True)
        counts_override = copy.deepcopy(cases[0])
        counts_override["coverage"] = {
            **counts_override.get("coverage", {}), "statusOverride": True}
        counts_override_out = ml_counts.CountHeadModel().predict(
            counts_override, draw_count=6, seed=999,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        override_outcome = _assert_outcome(
            self, counts_override_out, expected_status="official_status_zero")
        self.assertTrue(override_outcome["officialStatusZero"])
        self.assertEqual(counts_override_out["scoreDraws"], [0.0] * 6)
        for field in model.COUNTS:
            self.assertEqual(counts_override_out["boxScoreDraws"][field],
                             [0] * 6)
        self.assertEqual(mr.validate_candidate_output(
            counts_override_out, counts_override, draw_count=6,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=999,
            allow_rescore=False)["contractStatus"], "official_status_zero")

    def test_components_real_override_and_real_head_metadata_propagation(self):
        class DummyCandidate:
            candidateId = mc.CANDIDATE_ID
            candidateVersion = mcr.REAL_HEADS_CANDIDATE_VERSION
            outputKind = mc.ComponentsCandidate.outputKind
            arm = "independent_heads"
            ablation = "combined"
            training_cutoff = "2026-09-30"

        case = tcnt.make_case("2026-11-10", player="P1", game="G1",
                              split="development", seed=4242)
        override_out = mcr._status_override_output(
            DummyCandidate(), case, 6, 4242, dict(mr.PRIMARY_WEIGHTS))
        outcome = _assert_outcome(
            self, override_out, expected_status="official_status_zero")
        self.assertTrue(outcome["officialStatusZero"])
        self.assertEqual(override_out["scoreDraws"], [0.0] * 6)
        self.assertEqual(override_out["minutesDraws"], [0.0] * 6)
        for field in model.COUNTS:
            self.assertEqual(override_out["boxScoreDraws"][field], [0] * 6)
        self.assertEqual(mr.validate_candidate_output(
            override_out, case, draw_count=6,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=4242,
            allow_rescore=False)["contractStatus"], "official_status_zero")

        exposure = mr.build_deterministic_exposure_fixture(case, draw_count=6)
        fixture_fields = mc.FixtureShootingHead().predict_fragment(
            case, exposure, seed=4242)
        meta = mpc.build_fallback_metadata(
            source="released_shooting_baseline", version="released-1",
            reason="real_head_fallback", usable_draw_count=6,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=mr.PRIMARY_WEIGHTS, delegated_to_released=True)

        class StubShootingHeads:
            candidateVersion = "stub-shooting-1"

            def predict(self, case, *, draw_count=320, seed=None,
                        scoring_weights=None, metadata=None):
                n = int(draw_count)
                return {
                    "boxScoreDraws": {
                        field: [int(values[i % len(values)]) for i in range(n)]
                        for field, values in fixture_fields.items()},
                    "coverage": {"status": "fallback",
                                 "reason": "real_head_fallback"},
                    "fallbackMetadata": copy.deepcopy(meta),
                    "delegatedToReleased": True,
                    "forecastBasis": "released_model_fallback",
                    "provenance": {"source": "released_shooting_baseline",
                                   "version": "released-1"},
                }

        adapter = mcr.RealShootingHead(StubShootingHeads())
        fragment = adapter.predict_fragment(
            case, exposure, draw_count=6, seed=4242,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertIn("shooting", fragment)
        self.assertEqual(fragment["coverage"]["status"], "fallback")
        self.assertTrue(fragment["delegatedToReleased"])
        self.assertEqual(fragment["fallbackMetadata"]["source"],
                         "released_shooting_baseline")

        class StubCountsModel:
            candidateVersion = "stub-counts-1"

            def predict_counts(self, case, exposure, *, seed=None,
                               scoring_weights=None):
                counts = {stat: np.zeros(6, dtype=np.int64)
                          for stat in mc.COUNT_FIELDS}
                component = {
                    "coverage": {"status": "fallback",
                                 "reason": "counts_head_fallback"},
                    "fallbackMetadata": copy.deepcopy(meta),
                    "delegatedToReleased": True,
                    "forecastBasis": "released_model_fallback",
                    "provenance": {"source": "released_counts_baseline",
                                   "version": "released-1"},
                }
                return {"counts": counts, "metadata": {"coverage": component["coverage"]},
                        "componentOutput": component}

        counts_fragment = mcr.RealCountsHead(StubCountsModel()).predict_fragment(
            case, exposure, draw_count=6, seed=4242,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertIn("counts", counts_fragment)
        self.assertEqual(counts_fragment["coverage"]["status"], "fallback")
        self.assertTrue(counts_fragment["delegatedToReleased"])
        self.assertEqual(counts_fragment["fallbackMetadata"]["source"],
                         "released_shooting_baseline")


class EnsembleComposerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)
        cls.weights = dict(mr.PRIMARY_WEIGHTS)
        cls.composer = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=cls.donors, evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)

    def _direct_component(self, value=11.0, draw_count=8):
        return {
            "candidateId": "direct_component", "candidateVersion": "1",
            "league": self.case["league"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "featureVersion": self.case["featureVersion"],
            "origin": self.case["origin"], "gameId": self.case["gameId"],
            "playerId": self.case["playerId"],
            "outputKind": "score_only",
            "forecastBasis": "direct_component",
            "coverage": {"status": "usable", "reason": "direct_component"},
            "trainingCutoff": "2027-01-05",
            "sourceVersions": {"direct": "1"},
            "seed": int(self.case["seed"]),
            "scoreDraws": [float(value)] * draw_count,
            "provenance": {"source": "direct_component", "version": "1"},
        }

    def test_score_only_cannot_enter_box_mixture_and_weights_reporting(self):
        composer_out = self.composer.predict(
            self.case, draw_count=8, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        direct = self._direct_component(11.0, 8)
        with self.assertRaisesRegex(ValueError, "rescoreable|score_only"):
            me.sample_ensemble_case(
                self.case, {"composer": composer_out, "direct": direct},
                {"composer": 0.5, "direct": 0.5},
                ensemble_kind="rescoreable_box",
                scoring_weights=self.weights,
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                draw_count=8, seed=int(self.case["seed"]),
                training_cutoff="2027-01-05")
        # A rescoreable component can enter a score-only mixture without
        # exposing boxes/minutes; effective weights and frozen state report.
        score_mix = me.sample_ensemble_case(
            self.case, {"composer": composer_out, "direct": direct},
            {"composer": 0.6, "direct": 0.4},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(self.case["seed"]), training_cutoff="2027-01-05")
        self.assertNotIn("boxScoreDraws", score_mix)
        self.assertNotIn("minutesDraws", score_mix)
        self.assertEqual(score_mix["effectiveWeights"],
                         {"composer": 0.6, "direct": 0.4})
        self.assertTrue(score_mix["coverage"]["frozen"])
        self.assertFalse(score_mix["coverage"]["renormalized"])
        self.assertEqual(
            score_mix["coverage"]["componentRescoring"]["rescoredComponents"],
            ["composer"])
        self.assertEqual(
            score_mix["coverage"]["componentRescoring"]
            ["directScoreComponents"], ["direct"])
        _assert_outcome(self, score_mix, expected_status="usable")
        # Missing component under frozen renormalization: effective weights
        # sum to one and the fallback basis/reason is reported.
        renormalized = me.sample_ensemble_case(
            self.case, {"composer": composer_out},
            {"composer": 0.6, "absent": 0.4},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(self.case["seed"]), training_cutoff="2027-01-05")
        self.assertEqual(renormalized["effectiveWeights"], {"composer": 1.0})
        self.assertTrue(renormalized["coverage"]["renormalized"])
        self.assertTrue(renormalized["coverage"]["frozenRenormalization"])
        self.assertEqual(renormalized["coverage"]["configuredWeights"],
                         {"composer": 0.6, "absent": 0.4})
        self.assertTrue(renormalized["coverage"]["fallbackPolicy"]
                        in ("renormalize",))
        meta = _assert_outcome(
            self, renormalized, expected_status="fallback",
            expected_reason="missing_component_renormalized")["fallbackMetadata"]
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        self.assertEqual(meta["provenance"]["effectiveWeights"],
                         {"composer": 1.0})
        # baseline_fallback policy uses the baseline component only.
        baseline = self._direct_component(9.0, 8)
        baseline["candidateId"] = "baseline"
        baseline["provenance"] = {"source": "baseline", "version": "1"}
        baseline_only = me.sample_ensemble_case(
            self.case, {"baseline": baseline},
            {"composer": 0.5, "baseline": 0.5},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(self.case["seed"]), training_cutoff="2027-01-05",
            fallback_policy="baseline_fallback",
            baseline_component_id="baseline")
        self.assertEqual(baseline_only["effectiveWeights"], {"baseline": 1.0})
        self.assertEqual(baseline_only["coverage"]["fallbackPolicy"],
                         "baseline_fallback")
        self.assertEqual(baseline_only["coverage"]["reason"],
                         "missing_component_baseline_fallback")
        _assert_outcome(self, baseline_only, expected_status="fallback",
                        expected_reason="missing_component_baseline_fallback")
        no_baseline = me.sample_ensemble_case(
            self.case, {}, {"composer": 0.5, "baseline": 0.5},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(self.case["seed"]), training_cutoff="2027-01-05",
            fallback_policy="baseline_fallback",
            baseline_component_id="baseline")
        excluded = _assert_outcome(
            self, no_baseline, expected_status="excluded",
            expected_reason="missing_component_and_baseline_unavailable")
        self.assertEqual(excluded["usableDrawCount"], 0)
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertTrue(no_baseline.get(key) is None)

    def test_all_eligible_vs_common_usable_denominators_with_adapters(self):
        eligible_cases = []
        seen_players = set()
        for case in self.dataset["cases"]:
            if (case.get("coverage") or {}).get("statusOverride"):
                continue
            if not (self.dataset["outcomes"].get(case["outcomeId"]) or {}).get(
                    "playedVerified"):
                continue
            if case["playerId"] in seen_players:
                continue
            seen_players.add(case["playerId"])
            eligible_cases.append(case)
        self.assertGreaterEqual(len(eligible_cases), 3)
        usable_case, fallback_case, excluded_case = [
            copy.deepcopy(case) for case in eligible_cases[:3]]
        fixture_shooting = mc.FixtureShootingHead()
        fallback_player = fallback_case["playerId"]
        excluded_player = excluded_case["playerId"]

        class SelectiveShootingHead:
            source_version = "selective-shooting-test-1"

            def predict_fragment(self, case, exposure, *, seed=None,
                                 feature_context=None, metadata=None,
                                 scoring_weights=None, draw_count=None):
                fields = fixture_shooting.predict_fragment(
                    case, exposure, seed=seed,
                    feature_context=feature_context, metadata=metadata)
                if case.get("playerId") == fallback_player:
                    n = len(exposure["gameMinutes"])
                    return {
                        "shooting": fields,
                        "coverage": {"status": "fallback",
                                     "reason": "selective_head_fallback"},
                        "fallbackFlags": [True] * n,
                    }
                if case.get("playerId") == excluded_player:
                    raise mc.ComponentUnavailableError(
                        "selective shooting head unavailable",
                        code="SHOOTING_UNAVAILABLE")
                return fields

        candidate = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=SelectiveShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=self.donors, evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF,
            fallback_mode="exclude")
        cases = [usable_case, fallback_case, excluded_case]
        outcomes = {
            case["outcomeId"]: copy.deepcopy(
                self.dataset["outcomes"][case["outcomeId"]])
            for case in cases}
        # Add one strictly earlier played outcome so the default empirical
        # paired diagnostic reference is available for every evaluation case.
        prior_day = "2027-01-01"
        prior_case = tr.make_case(
            prior_day, "prior", "gprior", split="training")
        prior_outcome = tr.make_outcome(
            prior_day, "prior", "gprior",
            line=tr.fixed_box_line(pts=12),
            minutes=24.0)
        outcomes[prior_outcome["outcomeId"]] = prior_outcome
        result = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="fixture_validation", training_split="training",
            draw_count=4, scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", fit=False,
            thresholds=[5.0, 10.0], bootstrap_replicates=2,
            include_case_lists=True)
        counts = result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 3)
        self.assertEqual(counts["eligiblePlayedCases"], 3)
        self.assertEqual(counts["usableScoredCases"], 1)
        self.assertEqual(counts["fallbackScoredCases"], 1)
        self.assertEqual(counts["allEligibleScoredCases"], 2)
        self.assertEqual(counts["commonUsableScoredCases"], 1)
        self.assertEqual(counts["excludedPredictionCases"], 1)
        self.assertEqual(result["excludedReasons"], {
            "selective shooting head unavailable|no_origin_valid_released_"
            "comparator:not_configured": 1})
        coverage = result["coverageContract"]
        self.assertEqual(coverage["counts"]["allEligibleScoredCases"], 2)
        self.assertEqual(coverage["counts"]["commonUsableScoredCases"], 1)
        self.assertEqual(coverage["counts"]["fallbackScoredCases"], 1)
        self.assertEqual(coverage["counts"]["excludedEligibleCases"], 1)
        self.assertEqual(coverage["counts"]["eligibleStatusCounts"],
                         {"usable": 1, "fallback": 1, "excluded": 1,
                          "officialStatusZero": 0})
        self.assertEqual(result["baselineComparison"]["commonScoredCases"], 2)
        strata = coverage["strata"]
        for dimension in ("roleBucket", "historyBucket", "leadBucket"):
            self.assertTrue(strata[dimension])
            self.assertEqual(
                sum(item["allEligibleScoredCases"]
                    for item in strata[dimension].values()), 2)
            self.assertEqual(
                sum(item["commonUsableScoredCases"]
                    for item in strata[dimension].values()), 1)
            self.assertEqual(
                sum(item["eligibleStatusCounts"]["excluded"]
                    for item in strata[dimension].values()), 1)
        statuses = {entry["caseId"]: entry
                    for entry in result["casePredictionStatuses"]}
        self.assertEqual(statuses[usable_case["caseId"]]["predictionStatus"],
                         "usable")
        self.assertEqual(statuses[fallback_case["caseId"]]["predictionStatus"],
                         "fallback")
        self.assertEqual(statuses[fallback_case["caseId"]]["fallbackMetadata"]
                         ["reason"], "selective_head_fallback")
        self.assertEqual(statuses[excluded_case["caseId"]]["predictionStatus"],
                         "excluded")

    def test_composer_predictions_flow_into_ensemble_and_forest_replay(self):
        composer_out = self.composer.predict(
            self.case, draw_count=8, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        forest_candidate, _outcomes, _donors = \
            ff.build_synthetic_audit_candidate()
        thin_case = ff._audit_case(
            "forest_thin_ensemble",
            feature_values={forest_candidate._selected_columns[0]: 10.0,
                            forest_candidate._selected_columns[1]: 0.0},
            target_date="2027-02-01", player="pThin", team="T1",
            game="gThin")
        thin_case["split"] = "forest_eval"
        forest_out = forest_candidate.predict(
            thin_case, draw_count=8, seed=int(thin_case["seed"]),
            scoring_weights=self.weights)
        mixture = me.sample_ensemble_case(
            thin_case, {"composer": composer_out, "forest": forest_out},
            {"composer": 0.5, "forest": 0.5},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(thin_case["seed"]), training_cutoff="2027-01-03")
        self.assertNotIn("boxScoreDraws", mixture)
        self.assertEqual(mixture["coverage"]["componentStatuses"],
                         {"composer": "usable", "forest": "fallback"})
        self.assertTrue(mixture["coverage"]["renormalized"] is False)
        self.assertEqual(mixture["effectiveWeights"],
                         {"composer": 0.5, "forest": 0.5})
        meta = _assert_outcome(
            self, mixture, expected_status="fallback",
            expected_reason="component_explicit_fallback")["fallbackMetadata"]
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        self.assertEqual(
            mixture["coverage"]["componentFallbackMetadata"]["forest"]
            ["reason"], "thin_support_mixed_raw_simulator")
        # Every fallback component is non-independent for weight fitting;
        # the forest fallback itself is a genuine non-delegated fallback.
        self.assertFalse(mixture["coverage"]["componentIndependence"]
                         ["forest"]["independentEvidence"])
        self.assertFalse(mixture["coverage"]["componentIndependence"]
                         ["forest"]["delegatedToReleased"])
        self.assertTrue(mixture["coverage"]["componentFallbackMetadata"]
                        ["forest"]["independentEvidence"])
        # Rescoreable box mixture pairs whole lines with aligned minutes under
        # the minute-weighted rule for both real adapter components.
        box_mix = me.sample_ensemble_case(
            thin_case, {"composer": composer_out, "forest": forest_out},
            {"composer": 0.5, "forest": 0.5},
            ensemble_kind="rescoreable_box",
            scoring_weights=mr.MINUTE_WEIGHTS,
            scoring_version=mr.MINUTE_SCORING_VERSION, draw_count=8,
            seed=int(thin_case["seed"]), training_cutoff="2027-01-03")
        self.assertIn("boxScoreDraws", box_mix)
        self.assertEqual(len(box_mix["minutesDraws"]), 8)
        _assert_box_output(self, box_mix, thin_case,
                           weights=mr.MINUTE_WEIGHTS, draw_count=8,
                           seed=int(thin_case["seed"]))
        # Passing the same forest/composer outputs through replay validates
        # both the fallback and usable cases without zero fabrication.
        outcomes = {}
        for case in (thin_case,):
            outcome = tr.make_outcome(
                case["targetDate"], case["playerId"], case["gameId"],
                line=tr.fixed_box_line(pts=16, fgm=6, fga=12, fg3m=1, fg3a=3,
                                       ftm=3, fta=4, oreb=1, dreb=4, ast=3,
                                       stl=1, blk=1, tov=2, pf=2, tf=0, ff=0))
            outcomes[outcome["outcomeId"]] = outcome
        replay = mr.run_replay(
            forest_candidate, cases=[thin_case], outcomes=outcomes,
            evaluation_split="forest_eval", training_split="forest_training",
            draw_count=8, scoring_weights=self.weights, fit=False,
            thresholds=[5.0, 10.0], bootstrap_replicates=2,
            include_case_lists=True)
        self.assertEqual(replay["caseCounts"]["fallbackScoredCases"], 1)
        entry = replay["casePredictionStatuses"][0]
        self.assertFalse(entry["releasedFallback"])
        self.assertEqual(entry["fallbackMetadata"]["reason"],
                         "thin_support_mixed_raw_simulator")


if __name__ == "__main__":
    unittest.main()
