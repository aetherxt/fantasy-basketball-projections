"""Behavior tests for the evaluation-only absence redistribution adapter.

Run from the project root with the pinned interpreter:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      -m unittest model.test_challenger_absence

The tests exercise the reusable module against synthetic fixtures and direct
synthetic inputs; the retained-data diagnostic runner is not the only path.
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model import challenger_absence as ca
from model import model as model_module
from model import online_role_eval as oe
from model import scoring_line as sl


def _line(**overrides):
    line = {field: 0 for field in ca.LINE_FIELDS}
    line["min"] = 0.0
    line.update(overrides)
    return line


def _fixture():
    return ca.load_absence_fixture()


def _scenario(fixture, name):
    for item in fixture["cases"]["scenarios"]:
        if item["name"] == name:
            return item
    raise KeyError(name)


class RoleAndSelectionTests(unittest.TestCase):
    def test_role_bin_boundaries(self):
        self.assertEqual(ca.role_bin(19.999), "low")
        self.assertEqual(ca.role_bin(20.0), "mid")
        self.assertEqual(ca.role_bin(27.999), "mid")
        self.assertEqual(ca.role_bin(28.0), "high")
        self.assertIsNone(ca.role_bin(None))
        self.assertIsNone(ca.role_bin(float("nan")))

    def test_trailing_role_evidence_window_and_minimum(self):
        rows = [
            {"targetDate": f"2026-03-{day:02d}", "gameId": f"g{day}", "minutes": 30.0}
            for day in range(1, 13)
        ]
        # 12 games -> trailing 10 are days 3..12, all 30.0 -> high.
        evidence = ca.played_role_evidence(rows, "2026-03-20")
        self.assertEqual(evidence["role"], "high")
        self.assertEqual(evidence["priorGames"], 10)
        self.assertAlmostEqual(evidence["priorMinutes"], 30.0)
        # Fewer than 5 prior games -> role unknown.
        evidence = ca.played_role_evidence(rows[:4], "2026-03-20")
        self.assertIsNone(evidence["role"])
        self.assertEqual(evidence["priorGames"], 4)
        # Rows on/after the origin day are excluded (known-date bound).
        rows_with_origin = rows + [
            {"targetDate": "2026-03-20", "gameId": "g20", "minutes": 45.0},
        ]
        evidence = ca.played_role_evidence(rows_with_origin, "2026-03-20")
        self.assertAlmostEqual(evidence["priorMinutes"], 30.0)
        # DNP / zero-minute rows never count as verified played exposure.
        dnp = {"targetDate": "2026-03-31", "gameId": "g99", "minutes": None,
               "playedVerified": False}
        zero = {"targetDate": "2026-03-30", "gameId": "g98", "minutes": 0.0,
                "playedVerified": True}
        evidence = ca.played_role_evidence(rows[:10] + [dnp, zero], "2026-04-01")
        self.assertEqual(evidence["priorGames"], 10)
        self.assertAlmostEqual(evidence["priorMinutes"], 30.0)

    def test_fixture_selection_scenarios_match_expected(self):
        fixture = _fixture()
        for scenario in fixture["cases"]["scenarios"]:
            index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
            selected = ca.select_case_absence(scenario["case"], index)
            expected = scenario["expected"]
            with self.subTest(scenario=scenario["name"]):
                self.assertEqual(selected["group"], expected["group"])
                self.assertEqual(selected["fallbackReason"], expected["fallbackReason"])
                self.assertEqual(selected["recipientRole"], expected["recipientRole"])
                self.assertEqual(selected["recipientRoleSource"],
                                 expected["recipientRoleSource"])
                self.assertEqual(selected["episodeCoverage"], expected["episodeCoverage"])
                self.assertEqual(selected["unknownRoleCount"], expected["unknownRoleCount"])
                self.assertEqual(sorted(selected["shares"]), sorted(expected["shares"]))
                for role, share in expected["shares"].items():
                    self.assertAlmostEqual(selected["shares"][role], share, places=9)
                self.assertAlmostEqual(selected["shareSum"], expected["shareSum"], places=9)
                self.assertEqual([item["playerId"] for item in selected["absent"]],
                                 [item["playerId"] for item in expected["absent"]])
                for got, want in zip(selected["absent"], expected["absent"]):
                    self.assertEqual(got["role"], want["role"])
                    self.assertEqual(got["priorGames"], want["priorGames"])
                    if want["priorMinutes"] is None:
                        self.assertIsNone(got["priorMinutes"])
                    else:
                        self.assertAlmostEqual(got["priorMinutes"], want["priorMinutes"],
                                               places=9)
                    self.assertAlmostEqual(got["share"], want["share"], places=9)
                for key, value in expected["counts"].items():
                    self.assertEqual(selected["counts"][key], value,
                                     f"count {key} in {scenario['name']}")
                if selected["group"] == "adjusted":
                    self.assertAlmostEqual(sum(selected["shares"].values()), 1.0, places=9)

    def test_late_report_starting_on_target_date_is_excluded(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "late_report_start_target")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertEqual(selected["absent"], [])
        self.assertEqual(selected["group"], "no_absence_control")
        self.assertEqual(selected["counts"]["lateReportExcluded"], 1)
        self.assertEqual(selected["counts"]["lateStartOnTargetDate"], 1)

    def test_origin_day_rule_includes_run_starting_on_origin_day(self):
        # Run starts on 2026-03-19: known at a 2026-03-19 12:00Z origin, late at
        # an earlier 2026-03-18 origin.
        outcomes = [{
            "targetDate": "2026-03-20", "gameId": "9000000001",
            "playerId": "100001", "team": "T", "playedVerified": True,
            "positiveMinutes": True, "minutes": 30.0,
        }]
        for day in range(1, 11):
            outcomes.append({
                "targetDate": f"2026-03-{day:02d}", "gameId": f"g{day}",
                "playerId": "200001", "team": "T", "playedVerified": True,
                "positiveMinutes": True, "minutes": 30.0,
            })
        episodes = [{
            "recordType": "absenceEpisode", "episodeId": "e1", "playerId": "200001",
            "team": "T", "firstMissedDate": "2026-03-19",
            "lastMissedDate": "2026-03-20", "runGameIds": ["9000000001"],
            "returnDate": None, "returnGameId": None,
        }]
        index = ca.index_from_records(episodes, outcomes)
        known_case = {"playerId": "100001", "team": "T", "gameId": "9000000001",
                      "targetDate": "2026-03-20",
                      "origin": "2026-03-19T12:00:00+00:00", "baseMedian": 23.0}
        late_case = dict(known_case, origin="2026-03-18T12:00:00+00:00")
        known = ca.select_case_absence(known_case, index)
        late = ca.select_case_absence(late_case, index)
        self.assertEqual(known["group"], "adjusted")
        self.assertEqual([item["playerId"] for item in known["absent"]], ["200001"])
        self.assertEqual(late["group"], "no_absence_control")
        self.assertEqual(late["counts"]["lateReportExcluded"], 1)

    def test_return_to_lineup_is_not_absent(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "return_to_lineup_teammate")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertEqual(selected["absent"], [])
        self.assertEqual(selected["group"], "no_absence_control")
        self.assertEqual(selected["counts"]["returnToLineupTeammates"], 1)

    def test_trade_team_change_is_excluded(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "trade_team_change")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertEqual(selected["absent"], [])
        self.assertEqual(selected["counts"]["teamChangeExcluded"], 1)

    def test_played_conflict_excluded(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "played_conflict")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertEqual(selected["absent"], [])
        self.assertEqual(selected["counts"]["playedParticipantExcluded"], 1)

    def test_recipient_episode_excluded(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "recipient_episode_excluded")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertEqual(selected["absent"], [])
        self.assertEqual(selected["counts"]["recipientEpisodeExcluded"], 1)

    def test_duplicate_episode_deduped(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "duplicate_episode")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertEqual(len(selected["absent"]), 1)
        self.assertEqual(selected["counts"]["duplicateEpisodeExcluded"], 1)
        self.assertEqual(selected["shares"], {"high": 1.0})

    def test_other_team_episode_excluded(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "other_team_episode")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertEqual(selected["absent"], [])
        self.assertEqual(selected["counts"]["otherTeamEpisodeExcluded"], 1)

    def test_missing_episode_coverage_falls_back(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "missing_episode_coverage")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertEqual(selected["group"], "fallback_absence_evidence_missing")
        self.assertFalse(selected["episodeCoverage"])
        self.assertEqual(selected["fallbackReason"], "episode_coverage_missing")

    def test_unknown_and_partial_role_fallbacks(self):
        fixture = _fixture()
        all_unknown = _scenario(fixture, "all_roles_unknown")
        index = ca.index_from_records(all_unknown["episodes"], all_unknown["outcomes"])
        selected = ca.select_case_absence(all_unknown["case"], index)
        self.assertEqual(selected["group"], "fallback_no_known_absent_role")
        self.assertEqual(selected["unknownRoleCount"], 1)
        self.assertEqual(selected["shares"], {})
        partial = _scenario(fixture, "partial_unknown_role")
        index = ca.index_from_records(partial["episodes"], partial["outcomes"])
        selected = ca.select_case_absence(partial["case"], index)
        self.assertEqual(selected["group"], "adjusted")
        self.assertEqual(selected["unknownRoleCount"], 1)
        self.assertEqual(selected["shares"], {"high": 1.0})

    def test_recipient_role_fallback_and_unknown(self):
        fixture = _fixture()
        trailing = _scenario(fixture, "recipient_role_from_trailing")
        index = ca.index_from_records(trailing["episodes"], trailing["outcomes"])
        selected = ca.select_case_absence(trailing["case"], index)
        self.assertEqual(selected["recipientRole"], "high")
        self.assertEqual(selected["recipientRoleSource"], "trailingMinutes")
        unknown = _scenario(fixture, "recipient_role_unknown")
        index = ca.index_from_records(unknown["episodes"], unknown["outcomes"])
        selected = ca.select_case_absence(unknown["case"], index)
        self.assertEqual(selected["group"], "fallback_recipient_role_unknown")
        self.assertIsNone(selected["recipientRole"])

    def test_multiple_absences_share_weighted_no_double_count(self):
        fixture = _fixture()
        scenario = _scenario(fixture, "multiple_mixed_shares")
        index = ca.index_from_records(scenario["episodes"], scenario["outcomes"])
        selected = ca.select_case_absence(scenario["case"], index)
        self.assertAlmostEqual(selected["shares"]["high"], 30.0 / 45.0, places=9)
        self.assertAlmostEqual(selected["shares"]["low"], 15.0 / 45.0, places=9)
        audit = ca.audit_share_vector(selected)
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["absentCount"], 2)
        self.assertEqual(audit["duplicateAbsentIds"], 0)
        self.assertFalse(audit["recipientInAbsent"])


class FitTests(unittest.TestCase):
    def test_fit_example_golden(self):
        fixture = _fixture()
        example = fixture["fitExample"]
        result = ca.fit_absence_model(example["records"])
        expected = example["expected"]
        self.assertEqual(result["status"], "fitted")
        self.assertEqual(result["keys"], expected["keys"])
        for key in expected["keys"]:
            self.assertAlmostEqual(result["k"][key], expected["k"][key], places=12)
            self.assertAlmostEqual(result["pooled"][key], expected["pooled"][key], places=12)
            self.assertAlmostEqual(result["controlPooled"][key],
                                   expected["controlPooled"][key], places=12)
            for role in ca.ROLE_ORDER:
                self.assertAlmostEqual(result["controlByRole"][role][key],
                                       expected["controlByRole"][role][key], places=12)
                for absent_role in ca.ROLE_ORDER:
                    self.assertAlmostEqual(
                        result["raw"][key][role][absent_role],
                        expected["raw"][key][role][absent_role], places=12)
                    self.assertAlmostEqual(
                        result["effective"][key][role][absent_role],
                        expected["effective"][key][role][absent_role], places=12)
                    self.assertAlmostEqual(
                        result["shrunk"][key][role][absent_role],
                        expected["shrunk"][key][role][absent_role], places=12)
            self.assertEqual([row["k"] for row in result["oof"][key]["table"]],
                             [row["k"] for row in expected["oof"][key]["table"]])
            for got, want in zip(result["oof"][key]["table"],
                                 expected["oof"][key]["table"]):
                self.assertAlmostEqual(got["oofWeightedMse"],
                                       want["oofWeightedMse"], places=12)
            self.assertAlmostEqual(result["oof"][key]["selectedK"],
                                   expected["oof"][key]["selectedK"], places=12)
        self.assertEqual(result["fitSummary"], expected["fitSummary"])

    def test_fit_ignores_fallback_rows(self):
        fixture = _fixture()
        records = fixture["fitExample"]["records"]
        with_fallback = ca.fit_absence_model(records)
        without = ca.fit_absence_model(
            [row for row in records if row["group"] != "fallback_no_known_absent_role"])
        self.assertEqual(with_fallback["k"], without["k"])
        self.assertEqual(with_fallback["pooled"], without["pooled"])
        self.assertEqual(with_fallback["raw"], without["raw"])

    def test_fit_is_deterministic(self):
        fixture = _fixture()
        records = fixture["fitExample"]["records"]
        first = ca.fit_absence_model(records)
        second = ca.fit_absence_model(records)
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))

    def test_control_shrinkage_formula_and_no_controls(self):
        keys = ("y_min",)
        controls = [
            {"group": "control", "recipientRole": "low", "w": 1.0,
             "y_min": 0.1, "shares": {}, "outcomeId": "c1"},
            {"group": "control", "recipientRole": "low", "w": 1.0,
             "y_min": 0.3, "shares": {}, "outcomeId": "c2"},
            {"group": "control", "recipientRole": "high", "w": 1.0,
             "y_min": 0.6, "shares": {}, "outcomeId": "c3"},
        ]
        adjusted = [
            {"group": "adjusted", "recipientRole": "mid", "w": 1.0,
             "y_min": 0.2, "shares": {"high": 1.0}, "outcomeId": "a1",
             "targetDate": "2026-03-21"},
        ]
        result = ca.fit_absence_model(controls + adjusted, keys=keys,
                                      min_pooled=0.0)
        c_pool = (0.1 + 0.3 + 0.6) / 3.0
        k = ca.CONTROL_SHRINK_K
        self.assertAlmostEqual(result["controlPooled"]["y_min"], c_pool, places=12)
        self.assertAlmostEqual(result["controlByRole"]["low"]["y_min"],
                               (2.0 * 0.2 + k * c_pool) / (2.0 + k), places=12)
        self.assertAlmostEqual(result["controlByRole"]["high"]["y_min"],
                               (1.0 * 0.6 + k * c_pool) / (1.0 + k), places=12)
        self.assertAlmostEqual(result["controlByRole"]["mid"]["y_min"], c_pool,
                               places=12)
        # No controls: c_pool = 0 and c_r = 0; pooled effect is raw z mean.
        no_controls = ca.fit_absence_model(adjusted, keys=keys, min_pooled=0.0)
        self.assertEqual(no_controls["controlPooled"]["y_min"], 0.0)
        self.assertEqual(no_controls["controlByRole"]["mid"]["y_min"], 0.0)
        self.assertAlmostEqual(no_controls["pooled"]["y_min"], 0.2, places=12)

    def test_cell_minimum_falls_back_to_pooled(self):
        keys = ("y_min",)
        adjusted = []
        for index in range(2):
            adjusted.append({"group": "adjusted", "recipientRole": "mid", "w": 1.0,
                             "y_min": 0.5, "shares": {"high": 1.0},
                             "outcomeId": f"small-{index}", "targetDate": "2026-03-21"})
        for index in range(40):
            adjusted.append({"group": "adjusted", "recipientRole": "mid", "w": 1.0,
                             "y_min": 0.1, "shares": {"low": 1.0},
                             "outcomeId": f"large-{index}", "targetDate": "2026-03-21"})
        result = ca.fit_absence_model(adjusted, keys=keys, min_pooled=1.0,
                                      min_cell=5.0)
        pooled = result["pooled"]["y_min"]
        self.assertEqual(result["effective"]["y_min"]["mid"]["high"], 2.0)
        self.assertAlmostEqual(result["raw"]["y_min"]["mid"]["high"], pooled, places=12)
        self.assertAlmostEqual(result["raw"]["y_min"]["mid"]["low"], 0.1, places=9)
        self.assertAlmostEqual(pooled, (2 * 0.5 + 40 * 0.1) / 42.0, places=12)

    def test_shrinkage_formula(self):
        fixture = _fixture()
        params = ca.fit_absence_model(fixture["fitExample"]["records"])
        for key in params["keys"]:
            for role in ca.ROLE_ORDER:
                for absent_role in ca.ROLE_ORDER:
                    n_eff = params["effective"][key][role][absent_role]
                    raw = params["raw"][key][role][absent_role]
                    pooled = params["pooled"][key]
                    k = params["k"][key]
                    expected = (n_eff * raw + k * pooled) / (n_eff + k)
                    self.assertAlmostEqual(
                        ca.shrunk_cell(params, role, absent_role, key),
                        expected, places=12)

    def test_zero_signal_selects_smallest_k(self):
        records = []
        for index in range(40):
            records.append({
                "group": "adjusted", "recipientRole": "mid", "w": 1.0,
                "shares": {"high": 1.0}, "targetDate": "2026-03-21",
                "outcomeId": f"a{index}", "y_min": 0.0, "y_fga": 0.0,
                "y_ast": 0.0, "y_fta": 0.0,
            })
        for index in range(10):
            records.append({
                "group": "control", "recipientRole": "mid", "w": 1.0,
                "shares": {}, "targetDate": "2026-03-21",
                "outcomeId": f"c{index}", "y_min": 0.0, "y_fga": 0.0,
                "y_ast": 0.0, "y_fta": 0.0,
            })
        result = ca.fit_absence_model(records, min_pooled=30.0)
        self.assertEqual(result["status"], "fitted")
        for key in result["keys"]:
            values = [row["oofWeightedMse"] for row in result["oof"][key]["table"]]
            self.assertTrue(all(abs(value) < 1e-15 for value in values))
            self.assertEqual(result["k"][key], 0.0)

    def test_insufficient_pooled_sample_disables_adjustment(self):
        records = [{
            "group": "adjusted", "recipientRole": "mid", "w": 1.0,
            "shares": {"high": 1.0}, "targetDate": "2026-03-21",
            "outcomeId": "a1", "y_min": 0.3, "y_fga": 0.1, "y_ast": 0.0,
            "y_fta": 0.0,
        }]
        result = ca.fit_absence_model(records, min_pooled=30.0)
        self.assertEqual(result["status"], "insufficient_pooled_sample")
        absence = {"recipientRole": "mid", "shares": {"high": 1.0},
                   "group": "adjusted", "fallbackReason": None, "absent": []}
        effect = ca.arm_effect(result, absence, "combined")
        self.assertEqual(effect["reason"], "fallback_insufficient_pooled_sample")
        self.assertTrue(effect["identity"])

    def test_baseline_expectations_and_residuals(self):
        counts = np.zeros((2, len(ca.LINE_FIELDS)), dtype=np.int64)
        counts[:, ca.FIELD_INDEX["fga"]] = [10, 14]
        counts[:, ca.FIELD_INDEX["ast"]] = [2, 4]
        counts[:, ca.FIELD_INDEX["fta"]] = [0, 4]
        expectations = ca.baseline_expectations(counts, np.asarray([30.0, 30.0]))
        self.assertAlmostEqual(expectations["minutes"], 30.0)
        self.assertAlmostEqual(expectations["fga"], 12.0)
        self.assertAlmostEqual(expectations["ast"], 3.0)
        self.assertAlmostEqual(expectations["fta"], 2.0)
        residuals = ca.case_residuals(36.0, 15.0, 4.0, 2.0, expectations)
        self.assertAlmostEqual(residuals["y_min"], math.log(36.5 / 30.5))
        self.assertAlmostEqual(residuals["y_fga"],
                               math.log(15.5 / 12.5) - math.log(36.5 / 30.5))
        self.assertAlmostEqual(residuals["y_ast"],
                               math.log(4.5 / 3.5) - math.log(36.5 / 30.5))
        self.assertAlmostEqual(residuals["y_fta"],
                               math.log(2.5 / 2.5) - math.log(36.5 / 30.5))


class ArmAndTransformTests(unittest.TestCase):
    def test_arm_effect_multipliers_and_reasons(self):
        fixture = _fixture()
        apply = fixture["applyExample"]
        params = apply["params"]["base"]
        scenario = next(item for item in apply["scenarios"]
                        if item["name"] == "adjusted_all_arms")
        absence = scenario["absence"]
        raw_effect = ca.arm_effect(params, absence, "raw")
        self.assertTrue(raw_effect["identity"])
        self.assertEqual(raw_effect["reason"], "raw_arm")
        combined = ca.arm_effect(params, absence, "combined")
        self.assertTrue(combined["applied"])
        self.assertFalse(combined["identity"])
        expected_log_min = ca.combined_log_effect(params, "mid",
                                                  absence["shares"], "y_min")
        self.assertAlmostEqual(combined["logEffects"]["min"], expected_log_min)
        self.assertAlmostEqual(combined["multipliers"]["min"],
                               math.exp(expected_log_min))
        self.assertEqual(combined["multipliers"]["fta"], 1.0)
        with_fta = ca.arm_effect(params, absence, "combined_with_fta_secondary")
        self.assertNotEqual(with_fta["multipliers"]["fta"], 1.0)
        attempts = ca.arm_effect(params, absence, "attempts")
        self.assertEqual(attempts["multipliers"]["min"], 1.0)
        self.assertEqual(attempts["multipliers"]["ast"], 1.0)
        self.assertNotEqual(attempts["multipliers"]["fga"], 1.0)
        assists = ca.arm_effect(params, absence, "assists")
        self.assertEqual(assists["multipliers"]["min"], 1.0)
        self.assertEqual(assists["multipliers"]["fga"], 1.0)
        self.assertNotEqual(assists["multipliers"]["ast"], 1.0)

    def test_caps_clip_extreme_effects(self):
        fixture = _fixture()
        apply = fixture["applyExample"]
        extreme = apply["params"]["extreme"]
        scenario = next(item for item in apply["scenarios"]
                        if item["name"] == "adjusted_extreme_caps")
        effect = ca.arm_effect(extreme, scenario["absence"], "combined_with_fta_secondary")
        self.assertTrue(effect["applied"])
        for component in ("min", "fga", "ast", "fta"):
            low, high = ca.MULTIPLIER_CAPS[component]
            self.assertTrue(effect["capped"][component])
            self.assertEqual(effect["multipliers"][component], high)

    def test_no_absence_and_fallback_identity(self):
        fixture = _fixture()
        apply = fixture["applyExample"]
        params = apply["params"]["base"]
        for name in ("no_absence_identity", "fallback_identity"):
            scenario = next(item for item in apply["scenarios"]
                            if item["name"] == name)
            effect = ca.arm_effect(params, scenario["absence"], "combined")
            self.assertTrue(effect["identity"])
            self.assertFalse(effect["applied"])
            self.assertIn(effect["reason"], ("no_absence_control",
                                             "fallback_no_known_absent_role"))

    def test_apply_example_golden(self):
        fixture = _fixture()
        apply = fixture["applyExample"]
        counts = np.asarray(apply["counts"], dtype=np.int64)
        minutes = np.asarray(apply["minutes"], dtype=np.float64)
        base_scores = np.asarray(apply["baseScores"], dtype=np.float64)
        for scenario in apply["scenarios"]:
            params = apply["params"][scenario["paramsKey"]]
            for arm in scenario["arms"]:
                effect = ca.arm_effect(params, scenario["absence"], arm)
                result = ca.transform_case_draws(
                    counts, minutes, apply["profile"], effect["multipliers"],
                    base_scores=base_scores)
                expected = scenario["expected"][arm]
                with self.subTest(scenario=scenario["name"], arm=arm):
                    self.assertEqual(effect["applied"], expected["applied"])
                    self.assertEqual(effect["identity"], expected["identity"])
                    self.assertEqual(effect["reason"], expected["reason"])
                    for component in ca.COMPONENT_ORDER:
                        self.assertAlmostEqual(effect["multipliers"][component],
                                               expected["multipliers"][component],
                                               places=12)
                        self.assertEqual(effect["capped"][component],
                                         expected["capped"][component])
                    self.assertEqual(result["counts"].tolist(), expected["counts"])
                    for got, want in zip(result["minutes"].tolist(),
                                         expected["minutes"]):
                        self.assertAlmostEqual(got, want, places=9)
                    for got, want in zip(result["scores"].tolist(),
                                         expected["scores"]):
                        self.assertAlmostEqual(got, want, places=9)
                    # Dict-in/dict-out adapter agrees with the array path.
                    lines = ca.lines_from_arrays(counts, minutes)
                    applied = ca.apply_absence_adjustment(
                        lines, minutes, apply["profile"], params,
                        scenario["absence"], arm=arm, base_scores=base_scores)
                    self.assertEqual(applied["counts"].tolist(), expected["counts"])
                    self.assertAlmostEqual(float(np.sum(applied["scores"])),
                                           float(np.sum(result["scores"])), places=9)

    def test_identity_paths_bit_for_bit(self):
        fixture = _fixture()
        apply = fixture["applyExample"]
        counts = np.asarray(apply["counts"], dtype=np.int64)
        minutes = np.asarray(apply["minutes"], dtype=np.float64)
        base_scores = np.asarray(apply["baseScores"], dtype=np.float64)
        raw = ca.transform_case_draws(
            counts, minutes, apply["profile"],
            {component: 1.0 for component in ca.COMPONENT_ORDER},
            base_scores=base_scores)
        self.assertTrue(raw["identity"])
        self.assertFalse(raw["resimulated"])
        np.testing.assert_array_equal(raw["counts"], counts)
        np.testing.assert_array_equal(raw["minutes"], minutes)
        np.testing.assert_array_equal(raw["scores"], base_scores)
        # Zero-effect fitted params also return the retained draws unchanged.
        scenario = next(item for item in apply["scenarios"]
                        if item["name"] == "adjusted_zero_effect")
        effect = ca.arm_effect(apply["params"]["zero"], scenario["absence"], "combined")
        self.assertTrue(effect["identity"])
        self.assertEqual(effect["reason"], "zero_effect")
        zero = ca.transform_case_draws(counts, minutes, apply["profile"],
                                       effect["multipliers"], base_scores=base_scores)
        np.testing.assert_array_equal(zero["counts"], counts)
        np.testing.assert_array_equal(zero["minutes"], minutes)
        np.testing.assert_array_equal(zero["scores"], base_scores)

    def test_conversion_preserved_when_attempts_scale(self):
        # twos 10 (5 made -> 0.5), threes 4 (2 made -> 0.5), fta 8 (4 made).
        base = np.asarray([[
            7, 14, 2, 4, 4, 8, 1, 4, 3, 1, 0, 2, 2, 0, 0, 0,
        ]], dtype=np.int64)
        minutes = np.asarray([30.0])
        result = ca.transform_case_draws(base, minutes, None, {"fga": 2.0})
        row = result["counts"][0]
        idx = ca.FIELD_INDEX
        self.assertEqual(row[idx["fga"]], 28)
        self.assertEqual(row[idx["fg3a"]], 8)
        self.assertEqual(row[idx["fgm"]], (7 - 2) * 2 + 2 * 2)
        self.assertEqual(row[idx["fg3m"]], 4)
        self.assertEqual(row[idx["fta"]], 8)
        self.assertEqual(row[idx["ftm"]], 4)
        self.assertEqual(row[idx["pts"]], 2 * 10 + 3 * 4 + 4)
        self.assertEqual(row[idx["ast"]], 3)
        # Realized per-draw conversion is preserved exactly when it is 0.5/1/0.
        self.assertAlmostEqual((row[idx["fgm"]] - row[idx["fg3m"]])
                               / (row[idx["fga"]] - row[idx["fg3a"]]), 0.5)
        self.assertAlmostEqual(row[idx["fg3m"]] / row[idx["fg3a"]], 0.5)

    def test_one_for_one_and_zero_conversion_are_preserved(self):
        # Draw 0: 1/1 two, 0/0 three, 0/0 ft.  Draw 1: 0/2 two, 3/3 three, 0/4 ft.
        base = np.asarray([
            [1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2],
            [3, 5, 3, 3, 0, 4, 0, 2, 2, 0, 0, 1, 1, 0, 0, 9],
        ], dtype=np.int64)
        result = ca.transform_case_draws(base, np.asarray([20.0, 20.0]), None,
                                         {"fga": 2.0})
        counts = result["counts"]
        idx = ca.FIELD_INDEX
        # Draw 0: twos 1 -> 2 (100% conversion -> 2 makes); threes 0 stay 0.
        self.assertEqual(counts[0, idx["fga"]], 2)
        self.assertEqual(counts[0, idx["fgm"]], 2)
        self.assertEqual(counts[0, idx["fg3m"]], 0)
        self.assertEqual(counts[0, idx["pts"]], 4)
        # Draw 1: twos 2 with 0 makes stay 0 makes; threes 3 -> 6 (100% -> 6).
        self.assertEqual(counts[1, idx["fg3a"]], 6)
        self.assertEqual(counts[1, idx["fg3m"]], 6)
        self.assertEqual(counts[1, idx["fgm"]], 6)
        self.assertEqual(counts[1, idx["ftm"]], 0)
        self.assertEqual(counts[1, idx["pts"]], 18)

    def test_minutes_arm_scales_per_minute_counts(self):
        base = np.asarray([[
            7, 14, 2, 4, 3, 6, 2, 5, 4, 1, 1, 2, 2, 0, 0, 0,
        ], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
        minutes = np.asarray([30.0, 0.0])
        result = ca.transform_case_draws(base, minutes, None,
                                         {"min": 1.2, "fga": 1.0, "ast": 1.0,
                                          "fta": 1.0})
        counts = result["counts"]
        idx = ca.FIELD_INDEX
        np.testing.assert_allclose(result["minutes"], [36.0, 0.5])
        # 30 * 1.2 = 36 minutes; twos 10 -> 12; threes 4 -> 4.8 -> 5;
        # fg2m 5 -> 6; fg3m 2 -> 2.4 -> 2; fta 6 -> 7.2 -> 7; ftm 3 -> 3.6 -> 4.
        self.assertEqual(counts[0, idx["fga"]], 17)
        self.assertEqual(counts[0, idx["fg3a"]], 5)
        self.assertEqual(counts[0, idx["fgm"]], 9)
        self.assertEqual(counts[0, idx["fg3m"]], 3)
        self.assertEqual(counts[0, idx["fta"]], 7)
        self.assertEqual(counts[0, idx["ftm"]], 4)
        self.assertEqual(counts[0, idx["ast"]], 5)
        self.assertEqual(counts[0, idx["oreb"]], 2)
        self.assertEqual(counts[0, idx["dreb"]], 6)
        self.assertEqual(counts[0, idx["pts"]], 2 * 6 + 3 * 3 + 4)
        # Zero-minute draw: minutes clip to 0.5, counts stay zero.
        self.assertEqual(int(counts[1].sum()), 0)

    def test_minutes_clip_bounds(self):
        base = np.asarray([[0] * 16, [0] * 16, [0] * 16], dtype=np.int64)
        minutes = np.asarray([0.4, 55.0, 30.0])
        result = ca.transform_case_draws(base, minutes, None,
                                         {"min": 1.2, "fga": 1.0, "ast": 1.0,
                                          "fta": 1.0}, bounds=(0.5, 58.0))
        np.testing.assert_allclose(result["minutes"], [0.5, 58.0, 36.0])
        self.assertEqual(result["lowerClipDraws"], 1)
        self.assertEqual(result["upperClipDraws"], 1)
        audit = ca.audit_minutes_bounds(result["minutes"], (0.5, 58.0), minutes)
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["newOutOfBounds"], 0)

    def test_attempts_arm_only_changes_shooting(self):
        base = np.asarray([[
            7, 14, 2, 4, 3, 6, 2, 5, 4, 1, 1, 2, 2, 0, 0, 19,
        ]], dtype=np.int64)
        minutes = np.asarray([30.0])
        result = ca.transform_case_draws(base, minutes, None,
                                         {"min": 1.0, "fga": 1.5, "ast": 1.0,
                                          "fta": 1.0})
        counts = result["counts"]
        idx = ca.FIELD_INDEX
        np.testing.assert_array_equal(result["minutes"], minutes)
        self.assertEqual(counts[0, idx["fga"]], 21)
        self.assertEqual(counts[0, idx["fg3a"]], 6)
        self.assertEqual(counts[0, idx["fgm"]], 11)
        self.assertEqual(counts[0, idx["fg3m"]], 3)
        for field in ("fta", "ftm", "ast", "oreb", "dreb", "stl", "blk",
                      "tov", "pf"):
            self.assertEqual(counts[0, idx[field]], base[0, idx[field]])

    def test_assists_arm_only_changes_assists(self):
        base = np.asarray([[
            7, 14, 2, 4, 3, 6, 2, 5, 4, 1, 1, 2, 2, 0, 0, 19,
        ]], dtype=np.int64)
        minutes = np.asarray([30.0])
        result = ca.transform_case_draws(base, minutes, None,
                                         {"min": 1.0, "fga": 1.0, "ast": 1.8,
                                          "fta": 1.0})
        counts = result["counts"]
        idx = ca.FIELD_INDEX
        np.testing.assert_array_equal(result["minutes"], minutes)
        self.assertEqual(counts[0, idx["ast"]], 7)
        for field in ca.LINE_FIELDS:
            if field != "ast":
                self.assertEqual(counts[0, idx[field]], base[0, idx[field]])

    def test_fta_rate_only_in_secondary_arm(self):
        fixture = _fixture()
        apply = fixture["applyExample"]
        params = apply["params"]["base"]
        scenario = next(item for item in apply["scenarios"]
                        if item["name"] == "adjusted_all_arms")
        counts = np.asarray(apply["counts"], dtype=np.int64)
        minutes = np.asarray(apply["minutes"], dtype=np.float64)
        base_scores = np.asarray(apply["baseScores"], dtype=np.float64)
        combined = ca.arm_effect(params, scenario["absence"], "combined")
        with_fta = ca.arm_effect(params, scenario["absence"], "combined_with_fta_secondary")
        self.assertEqual(combined["multipliers"]["fta"], 1.0)
        self.assertNotEqual(with_fta["multipliers"]["fta"], 1.0)
        first = ca.transform_case_draws(counts, minutes, apply["profile"],
                                        combined["multipliers"], base_scores=base_scores)
        second = ca.transform_case_draws(counts, minutes, apply["profile"],
                                         with_fta["multipliers"], base_scores=base_scores)
        idx = ca.FIELD_INDEX
        difference = second["counts"] - first["counts"]
        changed = {field for field in ca.LINE_FIELDS
                   if np.any(difference[:, idx[field]] != 0)}
        self.assertTrue(changed.issubset({"fta", "ftm", "pts"}))
        self.assertTrue(changed)

    def test_coherent_lines_and_exact_rescoring(self):
        fixture = _fixture()
        apply = fixture["applyExample"]
        counts = np.asarray(apply["counts"], dtype=np.int64)
        minutes = np.asarray(apply["minutes"], dtype=np.float64)
        base_scores = np.asarray(apply["baseScores"], dtype=np.float64)
        for scenario in apply["scenarios"]:
            params = apply["params"][scenario["paramsKey"]]
            for arm in scenario["arms"]:
                effect = ca.arm_effect(params, scenario["absence"], arm)
                result = ca.transform_case_draws(
                    counts, minutes, apply["profile"], effect["multipliers"],
                    base_scores=base_scores)
                lines = ca.lines_from_arrays(result["counts"], result["minutes"])
                with self.subTest(scenario=scenario["name"], arm=arm):
                    identity_audit = ca.audit_physical_identities(result["counts"])
                    self.assertTrue(identity_audit["ok"])
                    rescoring = ca.audit_exact_rescoring(
                        lines, result["scores"], minutes_bounds=(0.0, 72.0))
                    self.assertEqual(rescoring["invalidLines"], 0)
                    self.assertTrue(rescoring["withinTolerance"])
                    self.assertEqual(rescoring["maxAbsDiff"], 0.0)
                    fast = ca.fast_scores_from_arrays(result["counts"],
                                                      result["minutes"])
                    np.testing.assert_allclose(fast, result["scores"], atol=1e-12)
                    # Exact released scorer parity as well.
                    exact = [sl.score_scoring_line(
                        {key: value for key, value in line.items() if key != "min"},
                        oe.PRIMARY_WEIGHTS, minutes=line["min"])
                        for line in lines]
                    np.testing.assert_allclose(exact, result["scores"], atol=1e-9)
                    model_scores = [model_module.score(
                        {key: value for key, value in line.items() if key != "min"},
                        oe.PRIMARY_WEIGHTS) for line in lines]
                    np.testing.assert_allclose(model_scores, result["scores"],
                                               atol=1e-9)
                    bounds_audit = ca.audit_minutes_bounds(
                        result["minutes"], (0.5, 58.0), minutes)
                    self.assertTrue(bounds_audit["ok"])
                    self.assertEqual(bounds_audit["newOutOfBounds"], 0)

    def test_exact_rescoring_audit_detects_invalid_lines(self):
        bad_line = _line(fgm=5, fga=3, fg3m=1, fg3a=1, ftm=0, fta=0, pts=0,
                         min=20.0)
        bad_lines = [bad_line, _line(fgm=2, fga=4, fg3m=1, fg3a=2, ftm=1, fta=2,
                                     pts=6, min=20.0)]
        scores = [0.0, 0.0]
        report = ca.audit_exact_rescoring(bad_lines, scores)
        self.assertGreaterEqual(report["invalidLines"], 1)
        self.assertFalse(report["withinTolerance"])
        report = ca.audit_exact_rescoring(bad_lines[1:], [999.0])
        self.assertEqual(report["invalidLines"], 0)
        self.assertFalse(report["withinTolerance"])

    def test_lines_arrays_roundtrip_and_determinism(self):
        lines = [
            _line(fgm=3, fga=7, fg3m=1, fg3a=3, ftm=2, fta=2, ast=4, pts=9,
                  min=28.5),
            _line(min=0.0),
        ]
        counts, minutes = ca.arrays_from_lines(lines)
        roundtrip = ca.lines_from_arrays(counts, minutes)
        self.assertEqual(roundtrip, lines)
        result = ca.transform_case_draws(
            counts, minutes, None,
            {"min": 1.1, "fga": 1.1, "ast": 1.1, "fta": 1.1})
        again = ca.transform_case_draws(
            counts, minutes, None,
            {"min": 1.1, "fga": 1.1, "ast": 1.1, "fta": 1.1})
        np.testing.assert_array_equal(result["counts"], again["counts"])
        np.testing.assert_array_equal(result["minutes"], again["minutes"])
        np.testing.assert_array_equal(result["scores"], again["scores"])


class MetricAndBootstrapTests(unittest.TestCase):
    def test_case_metrics_conventions(self):
        scores = np.asarray([0.0, 10.0, 20.0, 30.0])
        minutes = np.asarray([20.0, 25.0, 30.0, 35.0])
        row = ca.case_metrics(
            scores, minutes, actual_fpts=15.0, actual_minutes=30.0,
            fga_draws=[10.0, 12.0], ast_draws=[2.0, 4.0],
            fta_draws=[1.0, 3.0], actual_fga=13.0, actual_ast=5.0,
            actual_fta=1.0)
        self.assertAlmostEqual(row["fptsMeanForecast"], 15.0)
        self.assertAlmostEqual(row["minutesMeanForecast"], 27.5)
        self.assertAlmostEqual(row["minutesMeanSignedError"], 2.5)
        self.assertAlmostEqual(row["minutesMedianSignedError"], 2.5)
        self.assertAlmostEqual(row["minutesAbsErrorMean"], 2.5)
        self.assertAlmostEqual(row["attemptsSignedError"], 2.0)
        self.assertAlmostEqual(row["attemptsAbsError"], 2.0)
        self.assertAlmostEqual(row["assistsSignedError"], 2.0)
        self.assertAlmostEqual(row["ftaSignedError"], -1.0)
        expected_rate = math.log(13.5 / 11.5) - math.log((30.0 + 0.5) / (27.5 + 0.5))
        self.assertAlmostEqual(row["attemptsRateSignedError"], expected_rate)
        # Coverage: q25=7.5, q75=22.5 -> actual 15 inside; q10=3, q90=27 inside.
        self.assertEqual(row["fptsCoverage50"], 1.0)
        self.assertEqual(row["fptsCoverage80"], 1.0)
        self.assertAlmostEqual(row["fptsWidth50"], 15.0)
        self.assertAlmostEqual(row["fptsWidth80"], 24.0)
        # Brier: P(>t) for t in thresholds and actual 15.
        brier = (0.25 + 0.25 + 0.25 + 0.0625) / 4.0
        self.assertAlmostEqual(row["meanBrier"], brier)
        self.assertEqual(row["fptsBelow10"], 0.0)
        self.assertEqual(row["fptsAbove90"], 0.0)

    def test_aggregate_and_paired_contrast(self):
        rows = [
            {"fptsCrps": 1.0, "minutesCrps": 2.0},
            {"fptsCrps": 3.0, "minutesCrps": 4.0},
        ]
        aggregate = ca.aggregate_case_metrics(rows, [1.0, 3.0],
                                              names=("fptsCrps", "minutesCrps"))
        self.assertAlmostEqual(aggregate["fptsCrps"], 2.5)
        self.assertAlmostEqual(aggregate["minutesCrps"], 3.5)
        self.assertEqual(aggregate["cases"], 2)
        self.assertEqual(aggregate["weightSum"], 4.0)
        paired = {
            "a": {"fptsCrps": 1.0},
            "b": {"fptsCrps": 3.0},
        }
        contrast = ca.paired_contrast(paired, ["a", "b"], {"a": 1.0, "b": 3.0},
                                      "fptsCrps")
        self.assertEqual(contrast["n"], 2)
        self.assertAlmostEqual(contrast["delta"], 2.5)
        self.assertEqual(ca.paired_contrast(paired, [], {}, "fptsCrps")["n"], 0)

    def test_paired_cluster_bootstrap(self):
        values = [1.0, 2.0, 3.0, 4.0]
        weeks = ["2026-W12", "2026-W12", "2026-W13", "2026-W13"]
        result = ca.paired_week_bootstrap(values, ["2026-03-20", "2026-03-21",
                                                   "2026-03-25", "2026-03-26"])
        self.assertTrue(result["available"])
        self.assertAlmostEqual(result["point"], 2.5)
        self.assertEqual(result["clusters"], ["2026-W12", "2026-W13"])
        self.assertEqual(result["cases"], 4)
        self.assertLessEqual(result["lower"], result["upper"])
        self.assertEqual(result["replicates"], 2000)
        self.assertEqual(result["seed"], 20261220)
        again = ca.paired_week_bootstrap(values, ["2026-03-20", "2026-03-21",
                                                  "2026-03-25", "2026-03-26"])
        self.assertEqual(again["lower"], result["lower"])
        self.assertEqual(again["upper"], result["upper"])
        # Weighted point estimate.
        weighted = ca.paired_cluster_bootstrap(
            [1.0, 3.0], ["o1", "o2"], [1.0, 3.0])
        self.assertAlmostEqual(weighted["point"], 2.5)
        self.assertTrue(weighted["available"])
        # Fewer than two clusters -> unavailable but point still reported.
        single = ca.paired_cluster_bootstrap([1.0, 2.0], ["o1", "o1"])
        self.assertFalse(single["available"])
        self.assertEqual(single["reason"], "FEWER_THAN_TWO_CLUSTERS")
        self.assertAlmostEqual(single["point"], 1.5)
        # None/NaN values are skipped.
        skipped = ca.paired_outcome_bootstrap(
            [1.0, None, 3.0, float("nan")], ["o1", "o2", "o3", "o4"])
        self.assertEqual(skipped["cases"], 2)
        self.assertEqual(skipped["skipped"], 2)
        self.assertAlmostEqual(skipped["point"], 2.0)
        self.assertEqual(ca.iso_week("2026-12-28"), "2026-W53")

    def test_empty_bootstrap(self):
        result = ca.paired_week_bootstrap([None, None],
                                          ["2026-03-20", "2026-03-21"])
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "NO_VALID_VALUES")


class FeasibleBudgetTests(unittest.TestCase):
    def test_proportional_projection_to_budget(self):
        result = ca.allocate_feasible_minutes([30.0, 30.0, 30.0, 30.0],
                                              budget=100.0, upper=[48.0] * 4)
        self.assertTrue(result["feasible"])
        np.testing.assert_allclose(result["minutes"], [25.0] * 4, atol=1e-9)
        self.assertAlmostEqual(result["achievedSum"], 100.0, places=9)
        self.assertAlmostEqual(result["residual"], 0.0, places=9)

    def test_upper_caps_bind_and_residual_absorbs(self):
        result = ca.allocate_feasible_minutes([40.0, 40.0, 40.0, 40.0],
                                              budget=240.0, upper=[48.0] * 4)
        self.assertTrue(result["feasible"])
        self.assertEqual(result["reason"], "UPPER_CAPS_BELOW_BUDGET")
        np.testing.assert_allclose(result["minutes"], [48.0] * 4)
        self.assertAlmostEqual(result["residual"], 48.0)
        self.assertAlmostEqual(result["achievedSum"], 192.0)

    def test_floors_above_budget_infeasible(self):
        result = ca.allocate_feasible_minutes([10.0, 10.0], budget=100.0,
                                              lower=[55.0, 55.0],
                                              upper=[60.0, 60.0])
        self.assertFalse(result["feasible"])
        self.assertEqual(result["reason"], "FLOORS_ABOVE_BUDGET")
        self.assertAlmostEqual(result["residual"], -10.0)

    def test_weights_and_bounds_validation(self):
        weighted = ca.allocate_feasible_minutes([10.0, 10.0], budget=60.0,
                                                upper=[48.0, 48.0],
                                                weights=[1.0, 2.0])
        self.assertTrue(weighted["feasible"])
        self.assertAlmostEqual(weighted["achievedSum"], 60.0, places=9)
        self.assertLess(weighted["minutes"][0], weighted["minutes"][1])
        with self.assertRaises(ValueError):
            ca.allocate_feasible_minutes([10.0, 10.0], budget=-1.0)
        with self.assertRaises(ValueError):
            ca.allocate_feasible_minutes([10.0], lower=[20.0], upper=[10.0])
        with self.assertRaises(ValueError):
            ca.allocate_feasible_minutes([])


class FixtureAndEndToEndTests(unittest.TestCase):
    def test_fixture_manifest_and_checksums(self):
        fixture = ca.load_absence_fixture()
        self.assertTrue(fixture["checksums"]["ok"])
        self.assertEqual(fixture["manifest"]["fixtureId"], ca.FIXTURE_ID)
        self.assertEqual(fixture["manifest"]["fixtureVersion"], ca.FIXTURE_VERSION)
        self.assertTrue(fixture["manifest"]["synthetic"])
        self.assertEqual(len(fixture["cases"]["scenarios"]), 16)
        self.assertGreater(len(fixture["fitExample"]["records"]), 100)
        self.assertEqual(len(fixture["applyExample"]["scenarios"]), 5)

    def test_fixture_checksum_detects_tampering(self):
        source = ca.FIXTURE_ROOT
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "absence"
            target.mkdir()
            for path in source.iterdir():
                if path.is_file():
                    (target / path.name).write_bytes(path.read_bytes())
            # Tampered content with the original SHA256SUMS must fail.
            payload = json.loads((target / "cases.json").read_text())
            payload["scenarios"] = payload["scenarios"][:-1]
            (target / "cases.json").write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                ca.load_absence_fixture(target)
            # Missing SHA256SUMS must fail explicitly.
            (target / "SHA256SUMS").unlink()
            with self.assertRaises(FileNotFoundError):
                ca.load_absence_fixture(target)

    def test_selection_to_fit_to_adjustment_end_to_end(self):
        fixture = _fixture()
        apply = fixture["applyExample"]
        counts = np.asarray(apply["counts"], dtype=np.int64)
        minutes = np.asarray(apply["minutes"], dtype=np.float64)
        expectations = ca.baseline_expectations(counts, minutes)

        adjusted_scenario = _scenario(fixture, "single_high_absent")
        index = ca.index_from_records(adjusted_scenario["episodes"],
                                      adjusted_scenario["outcomes"])
        adjusted = ca.select_case_absence(adjusted_scenario["case"], index)
        control_scenario = _scenario(fixture, "no_absence_control")
        control_index = ca.index_from_records(control_scenario["episodes"],
                                              control_scenario["outcomes"])
        control = ca.select_case_absence(control_scenario["case"], control_index)

        records = []
        for index_value in range(40):
            residuals = ca.case_residuals(
                31.0 + 0.2 * (index_value % 3), 11.0, 4.5, 3.0, expectations)
            records.append({
                "group": "adjusted", "recipientRole": adjusted["recipientRole"],
                "shares": adjusted["shares"], "w": 1.0,
                "targetDate": "2026-03-21", "outcomeId": f"adj-{index_value}",
                **residuals,
            })
        for index_value in range(10):
            residuals = ca.case_residuals(
                29.0, 10.5, 4.0, 2.5, expectations)
            records.append({
                "group": "control", "recipientRole": control["recipientRole"],
                "shares": {}, "w": 1.0, "targetDate": "2026-03-21",
                "outcomeId": f"ctrl-{index_value}", **residuals,
            })
        params = ca.fit_absence_model(records, min_pooled=30.0)
        self.assertEqual(params["status"], "fitted")
        effect = ca.arm_effect(params, adjusted, "combined")
        self.assertTrue(effect["applied"])
        lines = ca.lines_from_arrays(counts, minutes)
        result = ca.apply_absence_adjustment(
            lines, minutes, apply["profile"], params, adjusted, arm="combined",
            base_scores=np.asarray(apply["baseScores"], dtype=np.float64))
        self.assertFalse(result["identity"])
        self.assertTrue(ca.audit_physical_identities(result["counts"])["ok"])
        rescoring = ca.audit_exact_rescoring(result["lines"], result["scores"])
        self.assertTrue(rescoring["withinTolerance"])
        # Control case stays identity through the same fitted model.
        control_lines = ca.lines_from_arrays(counts, minutes)
        control_result = ca.apply_absence_adjustment(
            control_lines, minutes, apply["profile"], params, control,
            arm="combined",
            base_scores=np.asarray(apply["baseScores"], dtype=np.float64))
        np.testing.assert_array_equal(control_result["counts"], counts)
        np.testing.assert_array_equal(control_result["scores"],
                                      np.asarray(apply["baseScores"]))


if __name__ == "__main__":
    unittest.main()
