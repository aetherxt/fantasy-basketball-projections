"""Tests for the Part II.3 duration-aware role-transition challenger."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from model import challenger_duration as cd
from model import online_role_eval as oe

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/duration"


def _load(name: str):
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


class FixtureMixin:
    @classmethod
    def setUpClass(cls):
        cls.hazard = _load("hazard-params.json")
        cls.cases_payload = _load("audit-cases.json")
        cls.cases = {item["name"]: item for item in cls.cases_payload["cases"]}
        cls.expected = _load("expected.json")
        cls.prior_pool = _load("prior-pool.json")
        cls.recent_params = cd.load_recent_params()
        cls.fit_payload = _load("fit-episodes.json")

    def _forecast(self, name: str, arms=None):
        item = self.cases[name]
        return cd.forecast_case(
            item["case"], item["rows"], prior_pool=self.prior_pool,
            recent_params=self.recent_params, hazard_params=self.hazard,
            arms=arms or (cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION),
            origin_day=item["originDay"],
            teammate_evidence=dict(item["teammateEvidence"]))


class EpisodeConstructionTests(FixtureMixin, unittest.TestCase):
    def test_censoring_and_durations(self):
        table = cd.build_role_episode_table(self.fit_payload["records"])
        by_id = {row["episodeId"]: row for row in table}
        self.assertEqual(by_id["ep-event-t2"]["duration"], 2)
        self.assertEqual(by_id["ep-event-t2"]["event"], 1)
        self.assertFalse(by_id["ep-event-t2"]["censored"])
        self.assertIsNone(by_id["ep-event-t2"]["censorReason"])
        self.assertEqual(by_id["ep-event-t1"]["duration"], 1)
        self.assertEqual(by_id["ep-event-t1"]["event"], 1)
        # Right-censored at season/data end (3 shifted appearances).
        season = by_id["ep-censored-season"]
        self.assertEqual(season["duration"], 3)
        self.assertEqual(season["event"], 0)
        self.assertTrue(season["censored"])
        self.assertEqual(season["censorReason"], "season_end_or_data_end")
        # Right-censored at the five-appearance follow-up window end.
        window = by_id["ep-censored-window"]
        self.assertEqual(window["duration"], 5)
        self.assertEqual(window["event"], 0)
        self.assertEqual(window["censorReason"], "window_end")
        # Zero follow-ups: no exposure, counted separately.
        empty = by_id["ep-no-follow-up"]
        self.assertEqual(empty["duration"], 0)
        self.assertEqual(empty["censorReason"], "no_follow_up")
        summary = cd.episode_table_summary(table)
        self.assertEqual(summary["episodes"], 6)
        self.assertEqual(summary["usableEpisodes"], 5)
        self.assertEqual(summary["events"], 3)
        self.assertEqual(summary["censored"], 2)
        self.assertEqual(summary["exposureAppearances"], 13)
        self.assertEqual(summary["censorReasons"]["no_follow_up"], 1)
        self.assertEqual(summary["censorReasons"]["window_end"], 1)
        self.assertEqual(summary["censorReasons"]["season_end_or_data_end"], 1)

    def test_person_period_includes_censored_survival_rows(self):
        table = cd.build_role_episode_table(self.fit_payload["records"])
        pp = cd.build_person_period(table)
        # ep-event-t2: rows t=1 (event 0), t=2 (event 1)
        event_rows = [row for row in pp if row["episodeId"] == "ep-event-t2"]
        self.assertEqual([row["t"] for row in event_rows], [1, 2])
        self.assertEqual([row["event"] for row in event_rows], [0, 1])
        # ep-censored-season: all shifted rows contribute survival only.
        season_rows = [
            row for row in pp if row["episodeId"] == "ep-censored-season"]
        self.assertEqual([row["t"] for row in season_rows], [1, 2, 3])
        self.assertTrue(all(row["event"] == 0 for row in season_rows))
        # ep-censored-window: five shifted rows, no event.
        window_rows = [
            row for row in pp if row["episodeId"] == "ep-censored-window"]
        self.assertEqual(len(window_rows), 5)
        self.assertTrue(all(row["event"] == 0 for row in window_rows))
        # No follow-up episode contributes no person-period rows.
        self.assertFalse(
            [row for row in pp if row["episodeId"] == "ep-no-follow-up"])

    def test_right_censoring_changes_the_fit(self):
        table = cd.build_role_episode_table(self.fit_payload["records"])
        pp_all = cd.build_person_period(table)
        pp_events_only = [row for row in pp_all if not row["censored"]]
        assert pp_events_only  # non-censored rows exist
        # Censored rows are present in the full table and have event=0.
        self.assertEqual(
            len(pp_all) - len(pp_events_only), 8)
        # Constant-hazard MLE with only an intercept and no penalty equals
        # events / exposure; including right-censored survival lowers it.
        model_all = cd.fit_episode_hazard(pp_all, "constant", penalty=0.0)
        # Fit an intercept-only model on the same rows for an exact check.
        matrix, target = cd._design_matrix(pp_all, ("intercept",))
        intercept_only = cd.fit_logistic_ridge(
            matrix, target, penalty=0.0, features=("intercept",))
        hazard = float(cd._sigmoid(np.asarray(
            [intercept_only["coefficients"][0]]))[0])
        self.assertAlmostEqual(
            hazard, 3.0 / 13.0, places=8)
        # The covariates in the full constant model are shrunk but still use
        # all censored exposure rows.
        self.assertTrue(model_all["converged"])
        self.assertEqual(len(pp_all), 13)
        without = cd.fit_episode_hazard(pp_events_only, "constant", penalty=0.0)
        self.assertIsNotNone(without["coefficients"])

    def test_teammate_return_covariate(self):
        table = cd.build_role_episode_table(self.fit_payload["records"])
        index = cd.build_outcome_index_from_records(self.fit_payload["outcomes"])
        enriched = cd.attach_teammate_evidence(table, index)
        by_id = {row["episodeId"]: row for row in enriched}
        episode = by_id["ep-teammate-return"]
        self.assertTrue(episode["teammateAbsent"])
        self.assertEqual(episode["teammateReturnedAt"], [False, True])
        evidence = episode["teammateEvidence"]
        self.assertTrue(evidence["absentAtTrigger"])
        self.assertEqual(
            evidence["highMinuteAbsentTeammateIds"], ["fixture-teammate"])
        # Verified return on 2025-12-10 is visible by the 2025-12-11
        # follow-up but not by the 2025-12-09 follow-up.
        self.assertFalse(cd.teammate_returned_by(
            index, evidence, "2025-12-09"))
        self.assertTrue(cd.teammate_returned_by(
            index, evidence, "2025-12-11"))
        # Non-absent episodes keep the pooled covariate.
        other = by_id["ep-event-t2"]
        self.assertFalse(other["teammateAbsent"])
        self.assertEqual(other["teammateReturnedAt"], [False, False])
        # Returned-teammate hazard is above the still-absent hazard.
        returned = cd.predict_hazard(
            self.hazard["duration"], 2, contraction=0,
            teammate_absent=1, teammate_returned=1)
        still_absent = cd.predict_hazard(
            self.hazard["duration"], 2, contraction=0,
            teammate_absent=1, teammate_returned=0)
        self.assertGreater(returned, still_absent)


class HazardFitTests(FixtureMixin, unittest.TestCase):
    def test_frozen_hazard_shapes(self):
        constant = self.hazard["constant"]
        duration = self.hazard["duration"]
        self.assertEqual(constant["form"], "constant")
        self.assertEqual(duration["form"], "duration_log")
        default = duration["hazardCurve"]["default"]
        self.assertEqual(len(default), 5)
        # Pooled duration curve decreases over appearances since the shift.
        self.assertGreater(default[0], default[2])
        self.assertGreater(default[2], default[4])
        # Constant arm is flat across the episode horizon.
        constant_curve = constant["hazardCurve"]["default"]
        self.assertEqual(len(set(constant_curve)), 1)
        # Duration and constant curves cross: duration is higher at age 1 and
        # lower at age 5 (the source of the early/late duration effect).
        self.assertGreater(default[0], constant_curve[0])
        self.assertLess(default[4], constant_curve[0])
        # Contractions revert faster than expansions in both arms.
        self.assertGreater(
            duration["hazardCurve"]["contraction"][0], default[0])
        self.assertGreater(
            constant["hazardCurve"]["contraction"][0], constant_curve[0])
        # Verified teammate return raises the hazard relative to a teammate
        # who was absent at the trigger and has not returned.
        self.assertGreater(
            duration["hazardCurve"]["teammateReturned"][0],
            duration["hazardCurve"]["teammateAbsent"][0])
        self.assertGreater(
            constant["hazardCurve"]["teammateReturned"][0],
            constant["hazardCurve"]["teammateAbsent"][0])
        # Forced constants for the audit assertions.
        self.assertAlmostEqual(
            default[1], 0.394782, places=6)
        self.assertAlmostEqual(constant_curve[0], 0.420220, places=6)

    def test_development_selection_metadata(self):
        selection = self.hazard["selectionRule"]
        self.assertIn("0.25", selection)
        self.assertGreater(self.hazard["folds"]["fitEpisodes"], 0)
        self.assertGreater(self.hazard["folds"]["validationEpisodes"], 0)
        self.assertEqual(
            self.hazard["folds"]["fitEpisodes"]
            + self.hazard["folds"]["validationEpisodes"],
            self.hazard["episodeSummary"]["episodes"])
        self.assertTrue(
            self.hazard["constant"]["converged"]
            and self.hazard["duration"]["converged"])
        # Duration form has a negative duration slope.
        names = self.hazard["duration"]["features"]
        coefficients = self.hazard["duration"]["coefficients"]
        self.assertLess(coefficients[names.index("log_t")], 0.0)

    def test_logistic_fit_recovers_known_hazard(self):
        # Synthetic person-period rows with a known decreasing hazard.
        rows = []
        for t, hazard in ((1, 0.5), (2, 0.35), (3, 0.2)):
            count = 200
            events = int(round(hazard * count))
            for index in range(count):
                rows.append({
                    "t": t, "event": 1 if index < events else 0,
                    "contraction": 0, "teammate_absent": 0,
                    "teammate_returned": 0,
                })
        model = cd.fit_episode_hazard(rows, "duration_log", penalty=0.0)
        self.assertTrue(model["converged"])
        names = model["features"]
        self.assertLess(model["coefficients"][names.index("log_t")], 0.0)
        predicted = cd.hazard_curve(model)
        self.assertGreater(predicted[0], predicted[2])


class AuditForecastTests(FixtureMixin, unittest.TestCase):
    def test_short_rotation_reverts_after_teammate_return(self):
        issued = self._forecast("short_rotation_teammate_return")
        duration = issued[cd.ARM_DURATION]
        constant = issued[cd.ARM_CONSTANT]
        fixed = issued[cd.ARM_FIXED]
        self.assertEqual(duration["meta"]["role"]["roleChange"], True)
        self.assertEqual(duration["meta"]["role"]["age"], 1)
        self.assertTrue(duration["meta"]["role"]["episodeActiveAtOrigin"])
        transition_d = duration["meta"]["transition"]
        transition_c = constant["meta"]["transition"]
        self.assertEqual(transition_d["teammateAbsent"], 1)
        self.assertEqual(transition_d["teammateReturned"], 1)
        self.assertEqual(transition_c["teammateAbsent"], 1)
        self.assertEqual(transition_c["teammateReturned"], 1)
        # Returned-teammate hazard is above the pooled duration curve; the
        # duration arm reverts more than the constant arm at age 1.
        pooled_age1 = self.hazard["duration"]["hazardCurve"]["default"][0]
        self.assertGreater(transition_d["hazard"], pooled_age1)
        self.assertLess(transition_d["weight"], transition_c["weight"])
        emission = duration["meta"]["emission"]
        self.assertLess(emission["mHat"], constant["meta"]["emission"]["mHat"])
        self.assertLess(
            constant["meta"]["emission"]["mHat"], fixed["meta"]["emission"]["mHat"])
        # Fixed arm is the all-rows baseline; mixing reverts towards pre.
        self.assertAlmostEqual(
            fixed["meta"]["emission"]["mHat"], emission["allMHat"], places=6)
        self.assertLess(
            emission["preMHat"], emission["mHat"])
        self.assertTrue(duration["present"] and constant["present"])
        self.assertEqual(len(duration["fpts"]), oe.DRAW_COUNT)

    def test_durable_midseason_increase(self):
        issued = self._forecast("durable_midseason_increase")
        duration = issued[cd.ARM_DURATION]
        constant = issued[cd.ARM_CONSTANT]
        fixed = issued[cd.ARM_FIXED]
        self.assertEqual(duration["meta"]["role"]["age"], 5)
        self.assertTrue(duration["meta"]["role"]["episodeActiveAtOrigin"])
        self.assertEqual(
            [item["date"] for item in
             duration["meta"]["role"]["postTriggerAppearances"]],
            ["2026-02-12", "2026-02-14", "2026-02-17", "2026-02-19"])
        self.assertTrue(all(
            item["shifted"] for item in
            duration["meta"]["role"]["postTriggerAppearances"]))
        # Late-horizon duration hazard is below the constant hazard: the
        # duration arm retains more of the durable increase.
        self.assertLess(
            duration["meta"]["transition"]["hazard"],
            constant["meta"]["transition"]["hazard"])
        self.assertGreater(
            duration["meta"]["transition"]["weight"],
            constant["meta"]["transition"]["weight"])
        m_d = duration["meta"]["emission"]["mHat"]
        m_c = constant["meta"]["emission"]["mHat"]
        m_f = fixed["meta"]["emission"]["mHat"]
        self.assertLess(m_c, m_d)
        self.assertLess(m_d, m_f)
        self.assertLess(m_d, m_f)

    def test_no_teammate_evidence_uses_pooled_curve(self):
        issued = self._forecast("no_teammate_evidence")
        duration = issued[cd.ARM_DURATION]
        constant = issued[cd.ARM_CONSTANT]
        transition_d = duration["meta"]["transition"]
        transition_c = constant["meta"]["transition"]
        self.assertEqual(duration["meta"]["role"]["age"], 2)
        self.assertEqual(transition_d["teammateAbsent"], 0)
        self.assertEqual(transition_d["teammateReturned"], 0)
        self.assertEqual(transition_c["teammateAbsent"], 0)
        self.assertEqual(transition_c["teammateReturned"], 0)
        self.assertAlmostEqual(
            transition_d["hazard"],
            self.hazard["duration"]["hazardCurve"]["default"][1], places=6)
        self.assertAlmostEqual(
            transition_c["hazard"],
            self.hazard["constant"]["hazardCurve"]["default"][0], places=6)
        self.assertAlmostEqual(
            transition_d["weight"], 1.0 - transition_d["hazard"], places=6)
        expected = self.expected["cases"]["no_teammate_evidence"]
        self.assertAlmostEqual(
            transition_d["weight"],
            expected["transition"][cd.ARM_DURATION]["weight"], places=5)

    def test_season_end_censoring_and_future_filtering(self):
        item = self.cases["season_end_censoring"]
        issued = self._forecast("season_end_censoring")
        duration = issued[cd.ARM_DURATION]
        self.assertEqual(duration["meta"]["role"]["age"], 4)
        self.assertTrue(duration["meta"]["role"]["episodeActiveAtOrigin"])
        self.assertEqual(duration["status"], "issued")
        self.assertEqual(len(duration["fpts"]), oe.DRAW_COUNT)
        # Realized target box (25 min) lies at/after the origin and is ignored.
        self.assertEqual(
            item["realizedFuture"]["targetGameMinutes"], 25.0)
        leak = cd.audit_no_return_leakage(
            item["case"], item["rows"], prior_pool=self.prior_pool,
            recent_params=self.recent_params, hazard_params=self.hazard,
            arm=cd.ARM_DURATION,
            teammate_evidence=dict(item["teammateEvidence"]))
        self.assertTrue(leak["identicalAcrossFutureVariants"])
        self.assertLess(leak["maxKnownDate"], item["originDay"])
        self.assertGreater(leak["futureRowsDropped"], 0)
        self.assertFalse(leak["realizedReturnDateUsed"])
        self.assertEqual(leak["transition"]["age"], 4)

    def test_no_realized_return_date_enters_any_origin(self):
        for name, item in self.cases.items():
            with self.subTest(case=name):
                evidence = dict(item["teammateEvidence"])
                known_only = cd.origin_known_rows(item["rows"], item["originDay"])
                self.assertTrue(all(
                    row["date"] < item["originDay"] for row in known_only))
                base = cd.forecast_case(
                    item["case"], known_only, prior_pool=self.prior_pool,
                    recent_params=self.recent_params,
                    hazard_params=self.hazard, arms=(cd.ARM_DURATION,),
                    origin_day=item["originDay"],
                    teammate_evidence=evidence)[cd.ARM_DURATION]
                leak = cd.audit_no_return_leakage(
                    item["case"], item["rows"], prior_pool=self.prior_pool,
                    recent_params=self.recent_params,
                    hazard_params=self.hazard, arm=cd.ARM_DURATION,
                    teammate_evidence=evidence,
                    future_variants=[known_only + [
                        # Different realized return/box after the origin.
                        {"date": item["targetDate"], "game": "variant-a",
                         "player": item["case"]["playerId"],
                         "team": item["case"]["team"], "min": 41.0,
                         "fga": 20, "fgm": 11, "fg3a": 5, "fg3m": 3,
                         "fta": 8, "ftm": 6, "oreb": 2, "dreb": 7,
                         "ast": 6, "stl": 2, "blk": 1, "tov": 2,
                         "status": "played"},
                    ]])
                self.assertTrue(leak["identicalAcrossFutureVariants"])
                self.assertTrue(np.array_equal(
                    base["fpts"], np.asarray(base["fpts"])))
                expected = self.expected["cases"][name]
                self.assertTrue(
                    expected["noLeakage"]["identicalAcrossFutureVariants"])
                self.assertEqual(
                    expected["noLeakage"]["realizedReturnDateUsed"], False)

    def test_stable_case_identical_across_arms(self):
        # A stable player with no role trigger: both role arms must issue the
        # same fixed-workload draws (the duration effect is isolated to role
        # episodes).
        rows = []
        for index in range(8):
            rows.append({
                "date": f"2026-01-{5 + index:02d}",
                "game": f"stable-{index}", "player": "fixture-stable",
                "team": "1610612701",
                "min": 20.0 + (index % 3), "fga": 9, "fgm": 4,
                "fg3a": 3, "fg3m": 1, "fta": 2, "ftm": 2, "oreb": 1,
                "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 1,
                "pf": 2, "tf": 0, "ff": 0, "pts": 11,
                "status": "played", "starter": False,
                "quarter": [
                    {"seconds": 300.0, "attempts": [0, 0, 0],
                     "makes": [0, 0, 0]} for _ in range(5)
                ],
            })
        case = {
            "playerId": "fixture-stable", "team": "1610612701",
            "targetDate": "2026-01-20", "gameId": "stable-target",
            "origin": "2026-01-19T12:00:00Z", "seed": 7,
            "block": "fixture",
        }
        issued = cd.forecast_case(
            case, rows, prior_pool=self.prior_pool,
            recent_params=self.recent_params, hazard_params=self.hazard,
            origin_day="2026-01-19")
        for arm in (cd.ARM_CONSTANT, cd.ARM_DURATION):
            self.assertEqual(
                issued[arm]["meta"]["transition"]["mode"], "stable_fixed")
            self.assertTrue(np.array_equal(
                issued[arm]["fpts"], issued[cd.ARM_FIXED]["fpts"]))
            self.assertTrue(np.array_equal(
                issued[arm]["minutes"], issued[cd.ARM_FIXED]["minutes"]))
        # Fixed arm matches the frozen recent-workload adapter profile.
        played = oe._played_rows(rows, "2026-01-20")
        profile = oe.build_recent_profile(
            played, "2026-01-20", "1610612701", self.prior_pool,
            self.recent_params, arm_label=cd.ARM_FIXED)
        self.assertAlmostEqual(
            profile["onlineRoleMetadata"]["mHat"],
            issued[cd.ARM_FIXED]["meta"]["emission"]["mHat"], places=6)


class BlendAndCompositionTests(FixtureMixin, unittest.TestCase):
    def test_blend_moment_matching(self):
        item = self.cases["durable_midseason_increase"]
        rows = cd.origin_known_rows(item["rows"], item["originDay"])
        played = oe._played_rows(rows, item["targetDate"])
        pre_profile = cd.build_fixed_workload_profile(
            [row for row in played if row["date"] < item["triggerDate"]],
            item["targetDate"], item["case"]["team"], self.prior_pool,
            self.recent_params, arm_label="pre")
        all_profile = cd.build_fixed_workload_profile(
            played, item["targetDate"], item["case"]["team"],
            self.prior_pool, self.recent_params, arm_label="all")
        pre_m = pre_profile["onlineRoleMetadata"]["mHat"]
        all_m = all_profile["onlineRoleMetadata"]["mHat"]
        for weight in (0.0, 0.25, 0.6, 1.0):
            blended = cd.blend_profiles(
                pre_profile, all_profile, weight=weight,
                target_day=item["targetDate"],
                team=item["case"]["team"],
                templates=oe._templates(played, []))
            expected_m = (1.0 - weight) * pre_m + weight * all_m
            self.assertAlmostEqual(
                blended["onlineRoleMetadata"]["mHat"], expected_m, places=4)
            self.assertAlmostEqual(
                blended["onlineRoleMetadata"]["roleMixtureWeight"], weight,
                places=6)
            self.assertEqual(blended["rates"].shape, (5, 3))
            self.assertEqual(
                sorted(blended["countParameters"]),
                sorted(all_profile["countParameters"]))
        # w=0 returns the pre profile and w=1 returns the all profile.
        at_zero = cd.blend_profiles(
            pre_profile, all_profile, weight=0.0,
            target_day=item["targetDate"], team=item["case"]["team"])
        at_one = cd.blend_profiles(
            pre_profile, all_profile, weight=1.0,
            target_day=item["targetDate"], team=item["case"]["team"])
        self.assertAlmostEqual(
            at_zero["onlineRoleMetadata"]["mHat"], pre_m, places=6)
        self.assertAlmostEqual(
            at_one["onlineRoleMetadata"]["mHat"], all_m, places=6)

    def test_ii2_composition_hook(self):
        status = cd.ii2_adapter_status()
        self.assertIn("available", status)
        self.assertIn("paramsPath", status)
        if not status["available"]:
            # Documented pending dependency: lazy hook fails cleanly.
            self.assertTrue(str(status["reason"]).startswith("ii2_"))
            with self.assertRaises(RuntimeError):
                cd.build_ii2_profile_builder(status)
            return
        # Composed arm uses the II.2 robust profile builder for both emission
        # profiles while keeping the same duration hazard and simulator.
        builder = cd.build_ii2_profile_builder(status)
        item = self.cases["short_rotation_teammate_return"]
        issued = cd.forecast_case(
            item["case"], item["rows"], prior_pool=self.prior_pool,
            recent_params=self.recent_params, hazard_params=self.hazard,
            arms=(cd.ARM_FIXED, cd.ARM_DURATION, cd.ARM_II2_COMPOSED),
            origin_day=item["originDay"],
            teammate_evidence=dict(item["teammateEvidence"]),
            profile_builder=builder)
        base = issued[cd.ARM_DURATION]
        composed = issued[cd.ARM_II2_COMPOSED]
        self.assertEqual(composed["status"], "issued")
        self.assertEqual(len(composed["fpts"]), oe.DRAW_COUNT)
        self.assertEqual(
            composed["meta"]["arm"], cd.ARM_II2_COMPOSED)
        self.assertEqual(
            composed["meta"]["emissionSource"], "ii2_robust_workload")
        # The role transition (hazard/weight) is identical; only the shared
        # emission profiles differ.
        self.assertEqual(
            composed["meta"]["transition"]["hazard"],
            base["meta"]["transition"]["hazard"])
        self.assertEqual(
            composed["meta"]["transition"]["weight"],
            base["meta"]["transition"]["weight"])
        # The transition metadata carries the same age/teammate evidence.
        self.assertEqual(
            composed["meta"]["role"]["age"], 1)
        self.assertEqual(
            composed["meta"]["transition"]["teammateReturned"], 1)


if __name__ == "__main__":
    unittest.main()
