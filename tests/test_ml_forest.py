"""Offline tests for the Part II task 3 forest-weighted box-line simulator."""
from __future__ import annotations

import copy
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_forest as ff
from . import ml_replay as mr
from . import model
from . import replay_origin as replay

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = Path(__file__).resolve().parent
FIXTURE_FILE = PACKAGE_ROOT / "fixtures" / "part2_task1" / "feature_fixture.json"
_FIXTURE_TMP = tempfile.TemporaryDirectory(prefix="p2-t3-fixture-")
FIXTURE_DATASET = Path(_FIXTURE_TMP.name) / "fixture_primary"
mf.write_fixture_dataset_dir(
    FIXTURE_DATASET, mf.load_fixture_package(FIXTURE_FILE))


def _line(**overrides):
    return ff._audit_line(**overrides)


def _outcome(day, game, player, team, minutes, line, **kwargs):
    return ff._audit_outcome(day, game, player, team, minutes, line, **kwargs)


def _case(feature_values, *, target_date="2026-02-01", player="pA", team="T1",
          game="gT", origin=None, weight=1.0, override=False):
    return ff._audit_case(
        "case", feature_values=feature_values, target_date=target_date,
        player=player, team=team, game=game, origin=origin,
        weight=weight, override=override)


class MLForestSyntheticTests(unittest.TestCase):
    def test_default_configuration_and_tuning_grid_match_task_spec(self):
        candidate = ff.ForestDonorCandidate()
        self.assertEqual(candidate.config["nEstimators"], 200)
        self.assertEqual(candidate.config["maxDepth"], 10)
        self.assertEqual(candidate.config["minSamplesLeaf"], 40)
        self.assertEqual(candidate.config["maxFeatures"], 0.75)
        self.assertEqual(ff.FOREST_SEED, 20261220)
        self.assertLessEqual(candidate.config["nJobs"], 2)
        self.assertEqual(set(ff.TUNING_GRID), {(8, 25), (8, 60), (12, 25), (12, 60)})
        self.assertEqual(ff.RESPONSE_NAMES, ("minutes", "pts", "trb", "ast", "stl", "blk", "tov"))
        self.assertEqual(ff.THIN_ESS_THRESHOLD, 20.0)

    def test_synthetic_audit_suite_all_checks_pass(self):
        result = ff.run_synthetic_audits()
        self.assertTrue(result["passed"], json.dumps(result["checks"], indent=2))
        expected_checks = {
            "known_2to1_leaf_weights_and_ess",
            "correlated_stats_whole_lines_not_recombined",
            "thin_support_mixed_raw_with_ess_share",
            "thin_mix_uses_forest_then_raw_whole_lines",
            "zero_donors_raw_fallback_explicit",
            "zero_donors_no_raw_explicit_unavailable",
            "rare_zero_line_preserved",
            "missing_required_discipline_rejected_not_zero_filled",
            "discipline_unverified_tagged_when_scoring_relevant",
            "sparse_weights_on_demand",
            "dual_league_identical_draws_exact_rescore",
            "bonus_stacking_exact_scoring",
            "trade_team_weighting_and_strict_date_cutoff",
            "missing_features_imputed_with_flag",
            "honest_chronological_80_20_partition",
            "no_future_eval_outcome_in_pool_or_donors",
            "repeated_origins_equalized_in_donor_weights",
            "preprocessing_fit_on_growth_rows",
            "artifact_save_load_roundtrip_identical_predictions",
            "artifact_manifest_tamper_rejected",
        }
        self.assertTrue(expected_checks.issubset(result["checks"].keys()))
        for name in expected_checks:
            self.assertTrue(result["checks"][name], name)
        evidence = result["evidence"]
        self.assertAlmostEqual(evidence["known_2to1_leaf"]["ess"], 1.8, places=9)
        self.assertEqual(evidence["known_2to1_leaf"]["donorWeights"],
                         {"2026-01-01|gA|pA": 2.0 / 3.0,
                          "2026-01-02|gB|pB": 1.0 / 3.0})
        self.assertEqual(evidence["known_2to1_leaf"]["nonEmptyTreeFraction"], 0.5)
        self.assertAlmostEqual(evidence["correlated_draws"]["expectedFractionDonorB"], 1.0 / 3.0)
        self.assertEqual(evidence["thin_support"]["forestDraws"], 16)
        self.assertEqual(evidence["thin_support"]["rawDraws"], 304)
        self.assertEqual(evidence["thin_support"]["requestedForestShare"], 0.05)
        self.assertEqual(evidence["zero_donors"]["noRawStatus"], "excluded")
        self.assertEqual(evidence["honest_fit"]["partition"]["growthDateCount"], 4)
        self.assertEqual(evidence["honest_fit"]["partition"]["donorDateCount"], 1)
        self.assertEqual(evidence["honest_fit"]["partition"]["donorOutcomeCount"], 3)
        self.assertTrue(evidence["honest_fit"]["futureOutcomeExcluded"])
        self.assertTrue(evidence["artifact_roundtrip"]["predictionsIdentical"])
        self.assertTrue(evidence["artifact_roundtrip"]["tamperRejected"])

    def test_sparse_weights_on_demand_deterministic_whole_lines(self):
        candidate, _outcomes, donors = ff.build_synthetic_audit_candidate()
        case = _case({candidate._selected_columns[0]: 0.0,
                      candidate._selected_columns[1]: 0.0})
        sparse = candidate.sparse_leaf_weights(case)
        self.assertEqual(len(sparse["donorWeights"]), 2)
        self.assertAlmostEqual(sparse["ess"], 1.8, places=12)
        self.assertEqual(sparse["donorCount"], 2)
        self.assertAlmostEqual(sparse["nonEmptyTreeFraction"], 0.5, places=12)
        first = candidate.simulate_case(
            case, draw_count=1024, seed=1234, scoring_weights=mr.PRIMARY_WEIGHTS)
        second = candidate.simulate_case(
            case, draw_count=1024, seed=1234, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertNotIn("donorWeights", first["output"]["provenance"])
        for field in model.COUNTS:
            np.testing.assert_array_equal(first["output"]["boxScoreDraws"][field],
                                          second["output"]["boxScoreDraws"][field])
        np.testing.assert_array_equal(first["output"]["scoreDraws"],
                                      second["output"]["scoreDraws"])
        output = candidate.predict(
            case, draw_count=1024, seed=1234, scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"includeDonorWeights": True})
        self.assertEqual(output["provenance"]["donorWeights"], sparse["donorWeights"])
        allowed = {tuple(donors[key][field] for field in model.COUNTS)
                   for key in ("A", "B")}
        sampled = {tuple(int(output["boxScoreDraws"][field][index])
                         for field in model.COUNTS) for index in range(1024)}
        self.assertTrue(sampled.issubset(allowed))
        self.assertEqual(len(sampled), 2)
        # Every draw preserves physical identities and nonnegative counts.
        fields = output["boxScoreDraws"]
        self.assertTrue(np.all(fields["fgm"] <= fields["fga"]))
        self.assertTrue(np.all(fields["fg3m"] <= fields["fg3a"]))
        self.assertTrue(np.all(fields["ftm"] <= fields["fta"]))
        self.assertTrue(np.all(fields["fg3m"] <= fields["fgm"]))
        self.assertTrue(np.all(fields["fg3a"] <= fields["fga"]))
        self.assertTrue(np.all(fields["pts"] == 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]))
        for field in model.COUNTS:
            self.assertTrue(np.all(fields[field] >= 0))
        self.assertEqual(len(output["minutesDraws"]), 1024)
        self.assertTrue(np.all(output["minutesDraws"] > 0))
        self.assertEqual(output["provenance"]["statColumnsRecombined"], False)
        self.assertEqual(output["provenance"]["boxLineSource"],
                         "pool_complete_observed_box_lines")

    def test_thin_support_mixed_share_and_forest_only_fallback(self):
        candidate, _outcomes, donors = ff.build_synthetic_audit_candidate()
        thin_case = _case({candidate._selected_columns[0]: 10.0,
                           candidate._selected_columns[1]: 0.0})
        result = candidate.simulate_case(
            thin_case, draw_count=100, seed=44, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(result["support"]["ess"], 1.0)
        self.assertEqual(result["support"]["donorCount"], 1)
        self.assertEqual(result["drawCounts"], {"forest": 5, "raw": 95})
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["reason"], "thin_support_mixed_raw_simulator")
        self.assertEqual(result["output"]["coverage"]["status"], "fallback")
        self.assertEqual(result["output"]["coverage"]["fallbackReason"],
                         "thin_support_mixed_raw_simulator")
        self.assertEqual(result["output"]["coverage"]["forestShare"], 0.05)
        self.assertEqual(result["output"]["coverage"]["forestDrawCount"], 5)
        self.assertEqual(result["output"]["coverage"]["rawDrawCount"], 95)
        lines = candidate._pool_lines[result["sampledPoolIndices"]]
        line_c = np.asarray([donors["C"][field] for field in model.COUNTS])
        line_a = np.asarray([donors["A"][field] for field in model.COUNTS])
        np.testing.assert_array_equal(lines[:5], np.broadcast_to(line_c[None, :], (5, len(model.COUNTS))))
        np.testing.assert_array_equal(lines[5:], np.broadcast_to(line_a[None, :], (95, len(model.COUNTS))))
        self.assertTrue(np.all(lines[:, model.COUNTS.index("pts")][:5] == 0))
        # Thin support with no prior raw history must remain forest-only and tagged.
        no_raw_case = _case({candidate._selected_columns[0]: 10.0,
                             candidate._selected_columns[1]: 0.0},
                            target_date="2025-12-01",
                            origin="2025-11-30T12:00:00+00:00")
        forest_only = candidate.simulate_case(
            no_raw_case, draw_count=80, seed=45, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(forest_only["status"], "excluded")
        self.assertTrue(forest_only["unavailable"])
        self.assertEqual(forest_only["reason"], "fit_cutoff_not_before_origin")
        self.assertEqual(forest_only["drawCounts"], {"forest": 0, "raw": 0})
        self.assertNotIn("boxScoreDraws", forest_only["output"])
        self.assertEqual(
            forest_only["output"]["coverage"]["reasonCode"],
            "fit_cutoff_not_before_origin")

    def test_zero_donors_raw_fallback_and_unavailable_never_invent_stats(self):
        candidate, _outcomes, donors = ff.build_synthetic_audit_candidate()
        zero_case = _case({candidate._selected_columns[0]: 10.0,
                           candidate._selected_columns[1]: 10.0})
        result = candidate.simulate_case(
            zero_case, draw_count=32, seed=9, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(result["support"]["donorCount"], 0)
        self.assertEqual(result["drawCounts"], {"forest": 0, "raw": 32})
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["reason"], "no_forest_donors_raw_simulator_fallback")
        self.assertEqual(result["output"]["coverage"]["rawSimulatorUsed"], True)
        lines = candidate._pool_lines[result["sampledPoolIndices"]]
        line_a = np.asarray([donors["A"][field] for field in model.COUNTS])
        np.testing.assert_array_equal(lines, np.broadcast_to(line_a, lines.shape))
        no_raw_case = _case({candidate._selected_columns[0]: 10.0,
                             candidate._selected_columns[1]: 10.0},
                            target_date="2025-12-01",
                            origin="2025-11-30T12:00:00+00:00")
        unavailable = candidate.simulate_case(
            no_raw_case, draw_count=32, seed=10, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(unavailable["unavailable"])
        self.assertEqual(unavailable["status"], "excluded")
        self.assertEqual(unavailable["drawCounts"], {"forest": 0, "raw": 0})
        self.assertNotIn("boxScoreDraws", unavailable["output"])
        self.assertNotIn("scoreDraws", unavailable["output"])
        self.assertEqual(
            unavailable["output"]["coverage"]["reasonCode"],
            "fit_cutoff_not_before_origin")
        validation = mr.validate_candidate_output(
            unavailable["output"], no_raw_case, draw_count=32,
            scoring_weights=mr.PRIMARY_WEIGHTS, allow_rescore=True)
        self.assertTrue(validation["excluded"])
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["excludedReason"],
                         "fit_cutoff_not_before_origin")
        private = candidate._simulate_forest(
            no_raw_case, 32, 10, dict(mr.PRIMARY_WEIGHTS), None)
        self.assertTrue(private["unavailable"])
        self.assertEqual(private["output"]["forecastBasis"],
                         "unavailable_no_forest_or_raw_donors")
        self.assertNotIn("boxScoreDraws", private["output"])
        # Structured excluded/unavailable outputs are accepted by the shared
        # contract with zero draws and a recorded reason (never silently
        # zero-filled or replaced inside the candidate).
        validation = mr.validate_candidate_output(
            unavailable["output"], no_raw_case, draw_count=32,
            scoring_weights=mr.PRIMARY_WEIGHTS, allow_rescore=True)
        self.assertEqual(validation["contractStatus"], "excluded")
        self.assertEqual(validation["drawCount"], 0)
        self.assertIsNone(validation["scoreDraws"])

    def test_missing_and_invalid_donor_fields_rejected_not_zero_filled(self):
        valid = _outcome("2026-01-01", "g1", "p1", "T1", 30.0,
                         _line(pts=10, fgm=4, fga=9, fg3m=1, fg3a=3, ftm=1, fta=2,
                               oreb=1, dreb=3, ast=2, stl=1, blk=0, tov=1, pf=2))
        record, reason = ff.validate_outcome_donor(valid)
        self.assertIsNone(reason)
        self.assertEqual(record["line"].shape, (len(model.COUNTS),))
        missing_tf = copy.deepcopy(valid)
        missing_tf["outcomeId"] = "2026-01-01|g_missing_tf|p1"
        missing_tf["boxScore"].pop("tf")
        self.assertEqual(ff.validate_outcome_donor(missing_tf),
                         (None, "incomplete_required_scoring_fields"))
        missing_ff = copy.deepcopy(valid)
        missing_ff["outcomeId"] = "2026-01-01|g_missing_ff|p1"
        missing_ff["boxScore"].pop("ff")
        self.assertEqual(ff.validate_outcome_donor(missing_ff),
                         (None, "incomplete_required_scoring_fields"))
        bad_points = copy.deepcopy(valid)
        bad_points["outcomeId"] = "2026-01-01|g_bad_points|p1"
        bad_points["boxScore"]["pts"] = 11
        self.assertEqual(ff.validate_outcome_donor(bad_points),
                         (None, "points_identity_failed"))
        bad_attempts = copy.deepcopy(valid)
        bad_attempts["outcomeId"] = "2026-01-01|g_bad_attempts|p1"
        bad_attempts["boxScore"]["fgm"] = 10
        self.assertEqual(ff.validate_outcome_donor(bad_attempts),
                         (None, "makes_exceed_attempts"))
        not_played = copy.deepcopy(valid)
        not_played["playedVerified"] = False
        self.assertEqual(ff.validate_outcome_donor(not_played),
                         (None, "not_played_verified"))
        no_minutes = copy.deepcopy(valid)
        no_minutes["minutes"] = 0.0
        self.assertEqual(ff.validate_outcome_donor(no_minutes),
                         (None, "missing_or_nonpositive_minutes"))
        unverified = copy.deepcopy(valid)
        unverified["disciplineVerified"] = False
        record, reason = ff.validate_outcome_donor(unverified)
        self.assertIsNone(reason)
        self.assertEqual(record["disciplineVerified"], 0)
        pool, invalid = ff._build_pool_arrays({
            valid["outcomeId"]: valid,
            missing_tf["outcomeId"]: missing_tf,
            bad_points["outcomeId"]: bad_points,
            bad_attempts["outcomeId"]: bad_attempts,
        })
        self.assertEqual(len(pool["poolOutcomeIds"]), 1)
        self.assertEqual(invalid["incomplete_required_scoring_fields"], 1)
        self.assertEqual(invalid["points_identity_failed"], 1)

    def test_discipline_policy_dual_scoring_and_draws_independent_of_weights(self):
        candidate, _outcomes, donors = ff.build_synthetic_audit_candidate()
        case = _case({candidate._selected_columns[0]: 0.0,
                      candidate._selected_columns[1]: 0.0})
        # Force many draws so the unverified line B is certainly sampled.
        primary = candidate.predict(
            case, draw_count=320, seed=4242, scoring_weights=mr.PRIMARY_WEIGHTS)
        alternate = candidate.predict(
            case, draw_count=320, seed=4242, scoring_weights=mr.ALTERNATE_WEIGHTS)
        for field in model.COUNTS:
            np.testing.assert_array_equal(primary["boxScoreDraws"][field],
                                          alternate["boxScoreDraws"][field])
        np.testing.assert_array_equal(primary["minutesDraws"], alternate["minutesDraws"])
        self.assertIn("DISCIPLINE_PARTIALLY_VERIFIED",
                      primary["provenance"].get("reasonCodes", []))
        self.assertEqual(primary["coverage"]["disciplineStatus"],
                         "discipline_unverified")
        self.assertNotIn("DISCIPLINE_PARTIALLY_VERIFIED",
                         alternate["provenance"].get("reasonCodes", []))
        self.assertNotIn("disciplineStatus", alternate["coverage"])
        self.assertEqual(primary["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(alternate["scoringVersion"], mr.ALTERNATE_SCORING_VERSION)
        self.assertNotEqual(primary["scoringVersion"], alternate["scoringVersion"])
        # Exact rescoring under alternate weights from the primary box output.
        rescored = mr.validate_candidate_output(
            primary, case, draw_count=320,
            scoring_weights=mr.ALTERNATE_WEIGHTS, allow_rescore=True)
        self.assertTrue(rescored["rescored"])
        np.testing.assert_allclose(rescored["scoreDraws"],
                                   np.asarray(alternate["scoreDraws"], dtype=float),
                                   atol=1e-12)
        # Donor line B has numeric tf=1 and unverified discipline; its sampled
        # score under primary includes the -0.5 technical foul weight.
        line_b = np.asarray([donors["B"][field] for field in model.COUNTS])
        b_mask = np.all(np.column_stack(
            [primary["boxScoreDraws"][field] for field in model.COUNTS]) == line_b[None, :],
            axis=1)
        self.assertTrue(np.any(b_mask))
        expected_b = model.score(donors["B"], mr.PRIMARY_WEIGHTS)
        expected_b_alt = model.score(donors["B"], mr.ALTERNATE_WEIGHTS)
        self.assertLess(expected_b, expected_b_alt)  # primary penalizes tf
        np.testing.assert_allclose(np.asarray(primary["scoreDraws"])[b_mask],
                                   expected_b, atol=1e-12)
        np.testing.assert_allclose(np.asarray(alternate["scoreDraws"])[b_mask],
                                   expected_b_alt, atol=1e-12)

    def test_bonus_stacking_scoring_exact(self):
        line = _line(pts=52, fgm=17, fga=30, fg3m=6, fg3a=14, ftm=12, fta=14,
                     oreb=5, dreb=16, ast=16, stl=3, blk=2, tov=2, pf=2)
        events = model.events(line)
        for key in ("dd", "td", "bonus_pt_40p", "bonus_pt_50p",
                    "bonus_ast_15p", "bonus_reb_20p"):
            self.assertEqual(events[key], 1, key)
        expected = (
            0.5 * line["pts"] + 0.15 * line["fga"]
            - 0.2 * (line["fga"] - line["fgm"]) + 0.4 * line["fg3m"]
            + 0.5 * line["dreb"] + 0.7 * line["oreb"]
            + 0.75 * line["ast"] + 1.5 * line["stl"] + 1.5 * line["blk"]
            - 0.5 * line["tov"] + 1.25 + 2.5 + 2.5 + 5.0 + 3.0 + 3.0
        )
        self.assertAlmostEqual(model.score(line, mr.PRIMARY_WEIGHTS), expected, places=9)
        self.assertAlmostEqual(
            model.score(line, mr.ALTERNATE_WEIGHTS),
            1.0 * line["pts"] + 1.2 * (line["oreb"] + line["dreb"]) + 1.2 * line["ast"]
            + 2.0 * line["stl"] + 2.0 * line["blk"] - 1.0 * line["tov"]
            + 0.5 * line["fg3m"] + 0.2 * line["oreb"] + 1.0 * line["dreb"],
            places=9)

    def test_honest_fit_repeated_origins_future_exclusion_and_usable_mask(self):
        audit = ff._synthetic_honest_fit_audit()
        for name, value in audit["checks"].items():
            self.assertTrue(value, name)
        partition = audit["evidence"]["partition"]
        self.assertEqual(partition["eligibleDates"], 5)
        self.assertEqual(partition["growthDateCount"], 4)
        self.assertEqual(partition["donorDateCount"], 1)
        self.assertEqual(partition["growthDateRange"], ["2026-01-01", "2026-01-04"])
        self.assertEqual(partition["donorDateRange"], ["2026-01-05", "2026-01-05"])
        self.assertEqual(partition["growthOutcomeCount"], 12)
        self.assertEqual(partition["donorOutcomeCount"], 3)
        self.assertEqual(partition["rejections"], {})
        for weights in audit["evidence"]["leafDonorWeightsPerLeaf"]:
            np.testing.assert_allclose(weights, [1 / 3, 1 / 3, 1 / 3], atol=1e-12)
        # Eligibility is driven by usableForPlayedModeling, not coverage.status.
        dates = ("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05")
        cases, outcomes = [], {}
        for index, day in enumerate(dates):
            line = _line(pts=8, fgm=3, fga=7, fg3m=1, fg3a=2, ftm=1, fta=1,
                         oreb=1, dreb=2, ast=2, tov=1, pf=1)
            outcome = _outcome(day, f"g{index}", f"p{index}", "T1", 24.0, line)
            outcomes[outcome["outcomeId"]] = outcome
            case = _case({0: float(index), 1: 0.0}, target_date=day,
                         player=f"p{index}", game=f"g{index}",
                         origin=(date.fromisoformat(day) - timedelta(days=1)).isoformat()
                         + "T12:00:00+00:00")
            if index == 0:
                case["coverage"]["status"] = "fallback"
                case["coverage"]["usableForPlayedModeling"] = True
            if index == 1:
                case["coverage"]["status"] = "usable"
                case["coverage"]["usableForPlayedModeling"] = False
            cases.append(case)
        # A second origin row for date 0 outcome verifies equal weighting.
        duplicate = copy.deepcopy(cases[0])
        duplicate["origin"] = "2025-12-29T12:00:00+00:00"
        duplicate["caseId"] = replay.case_id(
            duplicate["origin"], duplicate["targetDate"], duplicate["playerId"],
            duplicate["gameId"])
        duplicate["caseWeight"] = 0.5
        cases[0]["caseWeight"] = 0.5
        cases.insert(1, duplicate)
        candidate = ff.ForestDonorCandidate(
            n_estimators=3, max_depth=2, min_samples_leaf=1,
            max_features=1.0, n_jobs=1)
        candidate.fit(cases, outcomes, training_cutoff="2026-01-05")
        part = candidate.partition
        self.assertEqual(part["eligibleDates"], 4)
        self.assertEqual(part["rejections"].get("not_usable_for_played_modeling"), 1)
        # Only date 2026-01-05 is a donor date after date 01-02 is rejected.
        self.assertEqual(part["donorOutcomeCount"], 1)
        self.assertEqual(part["growthOutcomeWeightSum"], 3.0)
        self.assertAlmostEqual(part["eligibleRowWeightSum"], 4.0, places=9)
        donor_ids = {str(candidate._pool_outcome_ids[index])
                     for index in candidate._donor_pool_index}
        self.assertNotIn("2026-01-02|g1|p1", donor_ids)
        self.assertEqual(donor_ids, {"2026-01-05|g4|p4"})

    def test_preprocessing_medians_and_missing_flags_fit_on_growth_only(self):
        dates = ("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05")
        feature_values = [np.nan, 2.0, 6.0, np.nan, 5000.0]
        feature_two = [1.0, 1.0, 1.0, 1.0, 9999.0]
        cases, outcomes = [], {}
        for index, day in enumerate(dates):
            line = _line(pts=7, fgm=2, fga=6, fg3m=1, fg3a=3, ftm=2, fta=2,
                         oreb=1, dreb=2, ast=1, tov=1, pf=1)
            outcome = _outcome(day, f"g{index}", f"p{index}", "T1", 20.0 + index, line)
            outcomes[outcome["outcomeId"]] = outcome
            vector = np.zeros((len(mf.FEATURE_COLUMNS),), dtype=np.float32)
            vector[0] = feature_values[index]
            vector[1] = feature_two[index]
            case = _case({}, target_date=day, player=f"p{index}", game=f"g{index}",
                         origin=(date.fromisoformat(day) - timedelta(days=1)).isoformat()
                         + "T12:00:00+00:00")
            case["features"] = vector
            cases.append(case)
        candidate = ff.ForestDonorCandidate(
            n_estimators=4, max_depth=3, min_samples_leaf=1,
            max_features=1.0, n_jobs=1)
        candidate.fit(cases, outcomes, training_cutoff="2026-01-05")
        # Growth rows are dates 01-01..01-04: col0 finite values [2, 6] -> 4.
        self.assertAlmostEqual(candidate._medians[0], 4.0)
        self.assertAlmostEqual(candidate._medians[1], 1.0)  # donor 9999 ignored
        self.assertIn(0, set(int(x) for x in candidate._flag_local))
        self.assertNotIn(1, set(int(x) for x in candidate._flag_local))
        prep = candidate.partition["featurePreprocessing"]
        self.assertEqual(prep["fitOn"], "tree_growth_rows_only")
        self.assertEqual(prep["transformedFeatureCount"],
                         len(mf.FEATURE_COLUMNS) + len(candidate._flag_local))
        transformed = ff._transform_features(
            np.asarray([np.nan, 1.0], dtype=np.float64),
            candidate._medians[:2], np.asarray([0], dtype=np.int32))
        expected_flags = [int(x == 0) for x in candidate._flag_local]
        self.assertEqual(transformed[0], 4.0)
        self.assertEqual(transformed[-1], float(np.any(expected_flags)))
        # A target with all-NaN feature vector still routes deterministically via imputation.
        target = copy.deepcopy(cases[0])
        target["features"] = np.full((len(mf.FEATURE_COLUMNS),), np.nan, dtype=np.float32)
        target["targetDate"] = "2026-02-01"
        target["origin"] = "2026-01-31T12:00:00+00:00"
        target["caseId"] = replay.case_id(
            target["origin"], target["targetDate"], target["playerId"], target["gameId"])
        sparse = candidate.sparse_leaf_weights(target)
        self.assertIn(sparse["reason"], (None, "donor_leaf_support",
                                         "missing_or_invalid_target_features"))
        self.assertGreaterEqual(sparse["donorCount"], 0)

    def test_trade_and_role_usual_minutes_recency_raw_profile(self):
        # Trade rows and future/same-date exclusion from synthetic audit.
        result = ff.run_synthetic_audits()
        trade = result["evidence"]["trade_raw_profile"]
        self.assertAlmostEqual(trade["ratio"], 1.0 / ff.TEAM_MISMATCH_WEIGHT, places=9)
        self.assertTrue(trade["strictPriorDateCutoff"])
        self.assertEqual(trade["poolType"], "player_recent_history")
        # Role and usual-minutes similarity in an explicit raw comparator profile.
        line = _line(pts=10, fgm=4, fga=8, fg3m=1, fg3a=2, ftm=1, fta=1,
                     oreb=1, dreb=2, ast=2, tov=1, pf=1)
        outcomes = {}
        for index, (minutes, starter) in enumerate(
                ((30.0, True), (30.0, True), (30.0, True), (5.0, True), (30.0, False))):
            outcome = _outcome("2026-01-01", f"g{index}", "pRole", "T1", minutes, line,
                               starter=starter)
            outcomes[outcome["outcomeId"]] = outcome
        raw = ff.RecencyRoleCandidate().fit(
            [], outcomes, training_cutoff="2026-01-02T06:00:00+00:00")
        case = _case({mf.FEATURE_INDEX["hmm_start_probability"]: 0.0},
                     target_date="2026-01-03", player="pRole", team="T1",
                     origin="2026-01-02T12:00:00+00:00")
        profile = raw._raw_profile(case)
        rows = profile["rows"]
        mins = raw._pool_minutes[rows]
        starters = raw._pool_starters[rows]
        weights = dict(zip((str(raw._pool_outcome_ids[row]) for row in rows),
                           profile["weights"]))
        self.assertEqual(profile["info"]["poolType"], "player_recent_history")
        self.assertAlmostEqual(profile["info"]["usualMinutes"], 30.0)
        self.assertEqual(profile["info"]["roleSource"], "origin_hmm_start_probability")
        # Same date/team/recency: 5-minute outlier penalized by usual-minutes similarity;
        # nonstarter receives larger role multiplier than starter when p_start=0.
        weight_by_min = {}
        weight_by_starter = {}
        for row, weight in zip(rows, profile["weights"]):
            key = (float(raw._pool_minutes[row]), int(raw._pool_starters[row]))
            weight_by_min.setdefault(key, []).append(float(weight))
        five_min = sum(weight_by_min.get((5.0, 1), []))
        thirty_starter = weight_by_min.get((30.0, 1), [])[0]
        thirty_bench = weight_by_min.get((30.0, 0), [])[0]
        self.assertLess(five_min, thirty_starter)
        self.assertGreater(thirty_bench, thirty_starter)
        # No player history uses league pool fallback and carries fallback tag.
        unknown_case = copy.deepcopy(case)
        unknown_case["playerId"] = "pUnknown"
        unknown_case["caseId"] = replay.case_id(
            unknown_case["origin"], unknown_case["targetDate"],
            unknown_case["playerId"], unknown_case["gameId"])
        unknown_result = raw.simulate_case(
            unknown_case, draw_count=16, seed=3, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(unknown_result["status"], "fallback")
        self.assertEqual(unknown_result["reason"],
                         "recency_role_league_pool_fallback_no_player_history")
        self.assertEqual(unknown_result["support"]["supportBucket"],
                         "raw_only_comparator")
        # Before any league history the comparator is explicitly unavailable.
        early = copy.deepcopy(unknown_case)
        early["targetDate"] = "2025-12-01"
        early["origin"] = "2025-11-30T12:00:00+00:00"
        early["caseId"] = replay.case_id(
            early["origin"], early["targetDate"], early["playerId"], early["gameId"])
        early_result = raw.simulate_case(
            early, draw_count=16, seed=4, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(early_result["unavailable"])
        self.assertEqual(early_result["status"], "excluded")
        self.assertNotIn("boxScoreDraws", early_result["output"])

    def test_equal_weight_blend_counts_and_fallbacks(self):
        forest, outcomes, _donors = ff.build_synthetic_audit_candidate()
        raw = ff.RecencyRoleCandidate().fit([], outcomes, training_cutoff="2026-01-03")
        blend = ff.EqualWeightBlendCandidate.from_fitted_forest(forest)
        self.assertEqual(blend.fit_id, forest.fit_id)
        self.assertEqual(blend.candidateId, ff.BLEND_CANDIDATE_ID)
        case = _case({forest._selected_columns[0]: 0.0,
                      forest._selected_columns[1]: 0.0})
        result = blend.simulate_case(
            case, draw_count=320, seed=99, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(result["status"], "usable")
        self.assertEqual(result["reason"], "equal_weight_50_50_forest_raw_blend")
        self.assertEqual(result["drawCounts"], {"forest": 160, "raw": 160})
        self.assertEqual(result["output"]["coverage"]["forestShare"], 0.5)
        self.assertEqual(result["output"]["coverage"]["requestedForestShare"], 0.5)
        validation = mr.validate_candidate_output(
            result["output"], case, draw_count=320,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=99,
            allow_rescore=True)
        self.assertTrue(validation["valid"])
        # No raw history -> forest-only blend fallback tag.
        early_case = _case({forest._selected_columns[0]: 0.0,
                            forest._selected_columns[1]: 0.0},
                           target_date="2025-12-01",
                           origin="2025-11-30T12:00:00+00:00")
        early = blend.simulate_case(
            early_case, draw_count=80, seed=100, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(early["status"], "excluded")
        self.assertEqual(early["reason"], "fit_cutoff_not_before_origin")
        self.assertEqual(early["drawCounts"], {"forest": 0, "raw": 0})
        self.assertNotIn("boxScoreDraws", early["output"])
        # Zero forest donors -> raw-only blend fallback tag.
        zero_case = _case({forest._selected_columns[0]: 10.0,
                           forest._selected_columns[1]: 10.0})
        zero = blend.simulate_case(
            zero_case, draw_count=80, seed=101, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(zero["status"], "fallback")
        self.assertEqual(zero["reason"], "equal_weight_blend_no_forest_raw_fallback")
        self.assertEqual(zero["drawCounts"], {"forest": 0, "raw": 80})
        self.assertEqual(zero["output"]["coverage"]["forestShare"], 0.0)
        # Missing forest and raw -> explicit unavailable.
        none_case = copy.deepcopy(zero_case)
        none_case["targetDate"] = "2025-12-01"
        none_case["origin"] = "2025-11-30T12:00:00+00:00"
        none_case["caseId"] = replay.case_id(
            none_case["origin"], none_case["targetDate"],
            none_case["playerId"], none_case["gameId"])
        none_result = blend.simulate_case(
            none_case, draw_count=80, seed=102, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(none_result["unavailable"])
        self.assertEqual(none_result["status"], "excluded")
        self.assertEqual(none_result["reason"], "fit_cutoff_not_before_origin")

    def test_development_evaluation_separates_fallback_grading_and_pairs(self):
        forest, outcomes, _donors = ff.build_synthetic_audit_candidate()
        raw = ff.RecencyRoleCandidate().fit([], outcomes, training_cutoff="2026-01-03")
        blend = ff.EqualWeightBlendCandidate.from_fitted_forest(forest)
        validation_cases = []
        line = _line(pts=14, fgm=5, fga=11, fg3m=2, fg3a=5, ftm=2, fta=2,
                     oreb=1, dreb=4, ast=3, stl=1, blk=1, tov=2, pf=2)
        for player, feature_values in (
                ("pA", {forest._selected_columns[0]: 0.0,
                        forest._selected_columns[1]: 0.0}),
                ("pZ", {forest._selected_columns[0]: 10.0,
                        forest._selected_columns[1]: 10.0})):
            case = _case(feature_values, player=player, game="gEval",
                         origin="2026-01-31T12:00:00+00:00")
            validation_cases.append(case)
            outcome = _outcome("2026-02-01", "gEval", player, "T1", 28.0, line)
            outcomes[outcome["outcomeId"]] = outcome
        no_raw_case = _case({forest._selected_columns[0]: 0.0,
                             forest._selected_columns[1]: 0.0},
                            target_date="2025-12-01", player="pA", game="gOld",
                            origin="2025-11-30T12:00:00+00:00")
        validation_cases.append(no_raw_case)
        fold_context = {
            "spec": {"fold": 5, "trainEnd": "2026-01-03",
                     "validationStart": "2026-02-01", "validationEnd": "2026-02-01"},
            "valCases": validation_cases,
            "thresholdsByScoring": {
                "primary": [0.0, 10.0, 20.0],
                "alternate": [0.0, 10.0, 20.0],
            },
        }
        result = ff._evaluate_development_fold(
            fold_context, forest, raw, blend, outcomes=outcomes,
            draw_count=16, bootstrap_replicates=25, bootstrap_seed=7)
        primary = result["metrics"]
        self.assertEqual(primary["forest"]["primary"]["fallback"]["cases"], 2)
        self.assertEqual(primary["forest"]["primary"]["usable"]["cases"], 0)
        self.assertEqual(primary["rawRecencyRole"]["primary"]["usable"]["cases"], 1)
        self.assertEqual(primary["rawRecencyRole"]["primary"]["fallback"]["cases"], 1)
        self.assertEqual(primary["equalWeightBlend"]["primary"]["usable"]["cases"], 1)
        self.assertEqual(primary["equalWeightBlend"]["primary"]["fallback"]["cases"], 1)
        self.assertIsNotNone(primary["forest"]["primary"]["fallback"]["metrics"]["crps"])
        self.assertEqual(result["coverage"]["forest"]["statusCounts"],
                         {"excluded": 1, "fallback": 2})
        self.assertEqual(result["coverage"]["rawRecencyRole"]["statusCounts"],
                         {"excluded": 1, "fallback": 1, "usable": 1})
        self.assertEqual(result["coverage"]["forest"]["fallbackReasons"],
                         {"no_forest_donors_raw_simulator_fallback": 1,
                          "thin_support_mixed_raw_simulator": 1})
        self.assertIn("forest_minus_rawRecencyRole", result["pairedComparisons"])
        for scoring in ("primary", "alternate"):
            pair = result["pairedComparisons"]["forest_minus_rawRecencyRole"][scoring]
            self.assertEqual(pair["commonCases"], 2)
            self.assertIn("crps", pair["weightedMetricDifferences"])
            self.assertIn("weekBlockBootstrap", pair["pairedBlockBootstrap"])
        self.assertEqual(result["pairedComparisons"][
            "forest_minus_rawRecencyRole"]["primary"]["commonCases"], 2)
        self.assertIn("historyBucket", result["strata"])
        self.assertIn("p10Error", result["metrics"]["forest"]["primary"]["pooled"]["metrics"])
        self.assertIn("forest", result["statMarginalCalibration"])
        self.assertIn("calibration_actual", result["_raw_arrays"])

    def test_tuning_grid_runs_and_selects_on_development_metrics(self):
        # Minimal synthetic dataset inside the declared training date range.
        dates = ("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05")
        cases, outcomes = [], {}
        for index, day in enumerate(dates):
            line = _line(pts=2 * (2 + index) + (index % 2) + 2,
                         fgm=2 + index, fga=8 + index * 2,
                         fg3m=index % 2, fg3a=2 + index, ftm=2, fta=2,
                         oreb=1, dreb=2 + index, ast=2, stl=1, blk=0, tov=1, pf=2)
            outcome = _outcome(day, f"gTune{index}", f"pTune{index}", "T1",
                               20.0 + 2 * index, line)
            outcomes[outcome["outcomeId"]] = outcome
            case = _case({0: float(index), 1: float(index % 2)}, target_date=day,
                         player=f"pTune{index}", game=f"gTune{index}",
                         origin=(date.fromisoformat(day) - timedelta(days=1)).isoformat()
                         + "T12:00:00+00:00")
            cases.append(case)
        val_day = "2026-01-06"
        line = _line(pts=22, fgm=8, fga=15, fg3m=2, fg3a=5, ftm=4, fta=4,
                     oreb=2, dreb=5, ast=4, stl=1, blk=1, tov=2, pf=2)
        outcome = _outcome(val_day, "gVal", "pVal", "T1", 32.0, line)
        outcomes[outcome["outcomeId"]] = outcome
        val_case = _case({0: 2.0, 1: 1.0}, target_date=val_day, player="pVal",
                         game="gVal", origin="2026-01-06T12:00:00+00:00")
        cases.append(val_case)
        spec = {"fold": 99, "trainEnd": "2026-01-05",
                "validationStart": "2026-01-06", "validationEnd": "2026-01-06"}
        with tempfile.TemporaryDirectory() as tmp:
            output_file = Path(tmp) / "tune.json"
            summary = ff.tune_forest(
                cases, outcomes, output_path=output_file, folds=(spec,),
                grid=((2, 1), (3, 1)), draw_count=16, n_estimators=2, n_jobs=1)
            saved = json.loads(output_file.read_text())
        self.assertEqual(saved["folds"], [99])
        self.assertEqual(len(saved["results"]), 2)
        self.assertEqual(len(saved["ranked"]), 2)
        self.assertIn("selectedConfig", saved)
        self.assertIsNotNone(saved["weightedDevelopmentMetrics"] if "weightedDevelopmentMetrics" in saved else
                             saved["results"][0]["weightedDevelopmentMetrics"]["crps"])
        self.assertEqual(saved["selectedConfig"], summary["selectedConfig"])
        fold_result = saved["results"][0]["folds"][0]
        self.assertEqual(fold_result["validationCaseCount"], 1)
        self.assertEqual(len(fold_result["thresholds"]), 4)
        self.assertIn("evaluation", fold_result)

    def test_compact_task8_export_manifest_integrity_and_tamper(self):
        forest, outcomes, _donors = ff.build_synthetic_audit_candidate()
        forest.training_cutoff = "2026-01-03"
        forest.fit_summary = dict(forest.fit_summary or {})
        line = _line(pts=18, fgm=7, fga=14, fg3m=2, fg3a=4, ftm=2, fta=2,
                     oreb=2, dreb=5, ast=4, stl=1, blk=1, tov=2, pf=2)
        actual_outcome = _outcome("2026-02-01", "gT", "pA", "T1", 33.0, line)
        outcomes[actual_outcome["outcomeId"]] = actual_outcome
        case_a = _case({forest._selected_columns[0]: 0.0,
                        forest._selected_columns[1]: 0.0})
        case_thin = _case({forest._selected_columns[0]: 10.0,
                           forest._selected_columns[1]: 0.0},
                          player="pB", game="gB")
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "export"
            summary = ff.export_development_fold_lines(
                {5: forest}, {5: [case_a, case_thin]}, outcomes,
                output_dir=export_dir, draw_count=16,
                artifact_info={"fold5": {"manifestSha256": "synthetic-manifest-sha",
                                         "path": "synthetic-artifact"}})
            verification = ff.verify_development_export(export_dir)
            self.assertTrue(verification["verified"])
            self.assertEqual(verification["caseCount"], 2)
            self.assertEqual(verification["drawCount"], 16)
            self.assertEqual(verification["folds"], [5])
            self.assertEqual(verification["fitIds"]["5"], forest.fit_id)
            manifest = json.loads((export_dir / "manifest.json").read_text())
            self.assertEqual(manifest["exportVersion"], ff.FOREST_EXPORT_VERSION)
            self.assertEqual(manifest["folds"][0]["fitId"], forest.fit_id)
            self.assertEqual(manifest["folds"][0]["trainCutoff"], "2026-01-03")
            self.assertEqual(manifest["folds"][0]["artifactManifestSha256"],
                             "synthetic-manifest-sha")
            self.assertEqual(summary["manifestSha256"], verification["manifestSha256"])
            with np.load(export_dir / "development_lines.npz", allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            self.assertEqual(arrays["drawLineIndex"].shape, (2, 16))
            self.assertEqual(arrays["lineTable"].shape[1], len(model.COUNTS))
            self.assertIn(forest.fit_id, {manifest["folds"][0]["fitId"]})
            metadata = []
            with gzip.open(export_dir / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
                for row in handle:
                    metadata.append(json.loads(row))
            self.assertEqual(len(metadata), 2)
            self.assertEqual(metadata[0]["fitId"], forest.fit_id)
            # Tampered file must fail hash validation.
            lines = {k: int(v) for k, v in _line(pts=30, fgm=10, fga=20, fg3m=2, fg3a=5,
                                                 ftm=8, fta=9, oreb=2, dreb=5, ast=4,
                                                 stl=1, blk=2, tov=3, pf=2).items()}
            self.assertEqual(model.score(lines, mr.PRIMARY_WEIGHTS),
                             model.score(lines, mr.PRIMARY_WEIGHTS))
            payload_file = export_dir / "development_lines.npz"
            original = payload_file.read_bytes()
            payload_file.write_bytes(original + b"tamper")
            with self.assertRaises(ValueError):
                ff.verify_development_export(export_dir)
            payload_file.write_bytes(original)
            self.assertTrue(ff.verify_development_export(export_dir)["verified"])

    def test_artifact_save_load_read_only_and_manifest_contract(self):
        candidate, _outcomes, _donors = ff.build_synthetic_audit_candidate()
        case = _case({candidate._selected_columns[0]: 0.0,
                      candidate._selected_columns[1]: 0.0})
        output = candidate.predict(
            case, draw_count=32, seed=555, scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"includeDonorWeights": True})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifact"
            manifest = candidate.save(path)
            self.assertEqual(manifest["candidateId"], ff.FOREST_CANDIDATE_ID)
            self.assertEqual(manifest["featureVersion"], mf.FEATURE_VERSION)
            self.assertIn("payload.json", manifest["files"])
            self.assertIn("arrays.npz", manifest["files"])
            loaded_artifact = mr.load_artifact(path, read_only=True)
            self.assertEqual(loaded_artifact["payload"]["fitId"], candidate.fit_id)
            self.assertEqual(loaded_artifact["manifest"]["manifestSha256"],
                             manifest["manifestSha256"])
            loaded = ff.ForestDonorCandidate().load(path, read_only=True)
            self.assertTrue(loaded._fitted)
            self.assertEqual(loaded.fit_id, candidate.fit_id)
            self.assertEqual(loaded.config["maxDepth"], candidate.config["maxDepth"])
            second = loaded.predict(
                case, draw_count=32, seed=555, scoring_weights=mr.PRIMARY_WEIGHTS,
                metadata={"includeDonorWeights": True})
            for field in model.COUNTS:
                np.testing.assert_array_equal(output["boxScoreDraws"][field],
                                              second["boxScoreDraws"][field])
            np.testing.assert_allclose(output["scoreDraws"], second["scoreDraws"], atol=1e-12)
            self.assertEqual(output["provenance"]["donorWeights"],
                             second["provenance"]["donorWeights"])
            self.assertFalse(loaded.candidateId == "mutated")
            # Tamper payload bytes -> manifest hash validation rejects.
            tampered = Path(tmp) / "tampered"
            shutil.copytree(path, tampered)
            payload_path = tampered / "payload.json"
            payload_path.write_bytes(payload_path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                mr.load_artifact(tampered, read_only=True)

    def test_recency_role_candidate_shared_replay_and_override(self):
        dataset = ff.load_compact_dataset(FIXTURE_DATASET)
        self.assertEqual(len(dataset["cases"]), 15)
        self.assertEqual(len(dataset["outcomes"]), 5)
        self.assertEqual(dataset["featuresShape"], [15, len(mf.FEATURE_COLUMNS)])
        cases, outcomes = dataset["cases"], dataset["outcomes"]
        forest, training_outcomes, _donors = ff.build_synthetic_audit_candidate()
        raw = ff.RecencyRoleCandidate().fit(
            [], training_outcomes, training_cutoff="2026-01-03")
        blend = ff.EqualWeightBlendCandidate.from_fitted_forest(forest)
        for candidate in (forest, raw, blend):
            interface = mr.validate_candidate_interface(candidate)
            self.assertTrue(interface["valid"])
        fold = {"fold": 99, "trainStart": "2027-01-01", "trainEnd": "2027-01-12",
                "validationStart": "2027-01-14", "validationEnd": "2027-01-15"}
        replay_result = mr.run_replay(
            forest, cases=cases, outcomes=outcomes, fold=fold, draw_count=32,
            fit=False, bootstrap_replicates=10, include_case_lists=True)
        self.assertEqual(replay_result["caseCounts"]["evaluationCases"], 6)
        self.assertEqual(replay_result["caseCounts"]["statusOverrideCases"], 1)
        self.assertEqual(replay_result["caseCounts"]["excludedPredictionCases"], 0)
        self.assertEqual(
            replay_result["caseCounts"]["usablePredictionCases"]
            + replay_result["caseCounts"]["fallbackPredictionCases"], 6)
        self.assertIn("fitEvidence", replay_result)
        raw_case = next(case for case in cases
                        if str(case["targetDate"]) > "2027-01-10"
                        and not case["coverage"].get("statusOverride"))
        raw_output = raw.predict(
            raw_case, draw_count=32, seed=int(raw_case["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        validation = mr.validate_candidate_output(
            raw_output, raw_case, draw_count=32,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=int(raw_case["seed"]),
            allow_rescore=True)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["hasBoxScoreDraws"])
        self.assertIn(raw_output["forecastBasis"],
                      ("raw_recency_role_player_history_box_lines",
                       "raw_recency_role_league_pool_fallback_box_lines"))

    def test_a01c_origin_guard_artifact_placeholder_legacy_and_correction(self):
        candidate, outcomes, _donors = ff.build_synthetic_audit_candidate()
        case_post = _case({candidate._selected_columns[0]: 0.0,
                           candidate._selected_columns[1]: 0.0},
                          target_date="2026-01-05",
                          origin="2026-01-04T12:00:00+00:00")
        usable = candidate.simulate_case(
            case_post, draw_count=32, seed=5,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertNotEqual(usable["status"], "excluded")
        self.assertIn("boxScoreDraws", usable["output"])
        # Date-only cutoff 2026-01-03 ends at 2026-01-04T00:00Z; origin on the
        # same date at noon and equality at the cutoff boundary are rejected.
        for bad_origin in ("2026-01-03T12:00:00+00:00",
                           "2026-01-04T00:00:00+00:00"):
            bad_case = _case({candidate._selected_columns[0]: 0.0,
                              candidate._selected_columns[1]: 0.0},
                             target_date="2026-01-05", origin=bad_origin)
            excluded = candidate.simulate_case(
                bad_case, draw_count=32, seed=5,
                scoring_weights=mr.PRIMARY_WEIGHTS)
            self.assertEqual(excluded["status"], "excluded")
            self.assertTrue(excluded["unavailable"])
            self.assertEqual(excluded["reason"],
                             "fit_cutoff_not_before_origin")
            self.assertNotIn("boxScoreDraws", excluded["output"])
            self.assertNotIn("scoreDraws", excluded["output"])
            validation = mr.validate_candidate_output(
                excluded["output"], bad_case, draw_count=32,
                scoring_weights=mr.PRIMARY_WEIGHTS, allow_rescore=True)
            self.assertTrue(validation["excluded"])
            self.assertEqual(validation["excludedReason"],
                             "fit_cutoff_not_before_origin")
        # Exact timestamp equality and UTC-offset spelling equality reject.
        exact_candidate = copy.deepcopy(candidate)
        exact_candidate.fit_manifest = mr.make_consumer_fit_manifest(
            model_version=ff.FOREST_CANDIDATE_VERSION,
            training_cutoff="2026-01-04T12:00:00+00:00",
            training_outcome_ids=sorted(outcomes),
            feature_version=mf.FEATURE_VERSION,
            preprocessing_version="forest_growth_median_flag_preprocessing_1")
        exact_case = _case({candidate._selected_columns[0]: 0.0,
                            candidate._selected_columns[1]: 0.0},
                           target_date="2026-01-05",
                           origin="2026-01-04T07:00:00-05:00")
        exact = exact_candidate.simulate_case(
            exact_case, draw_count=8, seed=5,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(exact["reason"], "fit_cutoff_not_before_origin")
        # Valid fallback remains scored (thin support mix).
        thin_case = _case({candidate._selected_columns[0]: 10.0,
                           candidate._selected_columns[1]: 0.0})
        fallback = candidate.simulate_case(
            thin_case, draw_count=32, seed=6,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(fallback["status"], "fallback")
        self.assertIn("boxScoreDraws", fallback["output"])
        # Artifact load validates origin; placeholder and legacy artifacts are
        # explicitly rejected for prediction.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forest"
            candidate.save(path)
            loaded = ff.ForestDonorCandidate().load(
                path, origin="2026-01-04T12:00:00+00:00",
                target_date="2026-01-05")
            self.assertEqual(loaded.training_cutoff, "2026-01-03")
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                ff.ForestDonorCandidate().load(
                    path, origin="2026-01-03T12:00:00+00:00",
                    target_date="2026-01-05")
            placeholder = Path(tmp) / "placeholder"
            raw_loaded = mr.load_artifact(path, read_only=True)
            mr.save_artifact(
                placeholder, raw_loaded["payload"],
                candidate_id=ff.FOREST_CANDIDATE_ID,
                candidate_version=ff.FOREST_CANDIDATE_VERSION,
                training_cutoff="fixture_mock_no_training_split",
                source_versions=raw_loaded["payload"].get("sourceVersions") or {},
                arrays=raw_loaded["arrays"])
            with self.assertRaises(mr.ConsumerEvidenceError) as context:
                ff.ForestDonorCandidate().load(placeholder)
            self.assertEqual(context.exception.reason,
                             "placeholder_artifact")
            legacy = Path(tmp) / "legacy"
            shutil.copytree(path, legacy)
            legacy_manifest_path = legacy / "artifact_manifest.json"
            legacy_manifest = json.loads(legacy_manifest_path.read_text())
            legacy_manifest["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            legacy_manifest_path.write_text(json.dumps(legacy_manifest))
            with self.assertRaisesRegex(ValueError, "legacy artifact"):
                ff.ForestDonorCandidate().load(legacy)
        # Mutating later-corrected outcomes cannot alter an already-fitted
        # artifact prediction.
        first_output = candidate.predict(
            case_post, draw_count=16, seed=8,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        mutated_outcomes = copy.deepcopy(outcomes)
        for outcome in mutated_outcomes.values():
            if isinstance(outcome.get("boxScore"), dict):
                outcome["boxScore"]["pts"] = 99
        second_output = candidate.predict(
            case_post, draw_count=16, seed=8,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        np.testing.assert_array_equal(
            first_output["scoreDraws"], second_output["scoreDraws"])
        np.testing.assert_array_equal(
            first_output["minutesDraws"], second_output["minutesDraws"])
        for field in model.COUNTS:
            np.testing.assert_array_equal(
                first_output["boxScoreDraws"][field],
                second_output["boxScoreDraws"][field])
        self.assertEqual(candidate.fit_manifest["trainingOutcomeIds"],
                         sorted(outcomes))

    def test_cli_synthetic_audit_help_and_existing_ml_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "audit.json"
            env = dict(os.environ)
            env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
            audit = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "forest-synthetic-audit", "--output", str(output_path)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(audit.returncode, 0, audit.stderr)
            payload = json.loads(audit.stdout)
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["outputPath"], str(output_path))
            self.assertTrue(output_path.exists())
            saved = json.loads(output_path.read_text())
            self.assertTrue(saved["passed"])
            help_result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml", "forest-replay", "--help"],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(help_result.returncode, 0, help_result.stderr)
            for token in ("--input", "--artifact-dir", "--export-dir", "--draw-count",
                          "--max-depth", "--min-samples-leaf"):
                self.assertIn(token, help_result.stdout)
            existing = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml", "validate-fixture",
                 "--file", str(FIXTURE_FILE)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(existing.returncode, 0, existing.stderr)
            existing_payload = json.loads(existing.stdout)
            self.assertTrue(existing_payload.get("valid", True))

    def test_compact_dataset_loader_strips_heavy_lists_and_filters_splits(self):
        dataset = ff.load_compact_dataset(FIXTURE_DATASET, splits={"fixture_validation"})
        self.assertEqual(len(dataset["cases"]), 15)
        for case in dataset["cases"]:
            self.assertNotIn("missingness", case)
            self.assertNotIn("scoringWeights", case)
            self.assertNotIn("missingColumns", case.get("coverage", {}))
            self.assertEqual(np.asarray(case["features"]).shape,
                             (len(mf.FEATURE_COLUMNS),))
            self.assertEqual(np.asarray(case["features"]).dtype, np.float32)
        filtered = ff.load_compact_dataset(FIXTURE_DATASET, splits={"does_not_exist"})
        self.assertEqual(filtered["cases"], [])
        self.assertEqual(len(filtered["outcomes"]), 5)


if __name__ == "__main__":
    unittest.main()
