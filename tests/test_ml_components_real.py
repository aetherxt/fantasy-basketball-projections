"""Focused integration tests for real task 4-6 heads wired into task 7."""
from __future__ import annotations

import copy
import gzip
import json
import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_components as mc
from . import ml_components_real as mcr
from . import ml_minutes as mm
from . import ml_replay as mr


def _synthetic_outcomes(count=24, start="2026-01-05"):
    outcomes = {}
    base_day = date.fromisoformat(start)
    for index in range(count):
        day = (base_day + timedelta(days=index)).isoformat()
        game = f"G{index:04d}"
        player = f"P{index % 7:03d}"
        fgm = 5 + (index % 2)
        fg3m = 1 + (index % 2)
        ftm = 2
        box = {
            # A16a: coherent points identity pts == 2*fgm + fg3m + ftm.
            "pts": 2 * fgm + fg3m + ftm, "fgm": fgm, "fga": 11,
            "fg3m": fg3m, "fg3a": 4, "ftm": ftm, "fta": 2,
            "oreb": 1, "dreb": 4, "ast": 2 + (index % 3), "stl": 1,
            "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
        }
        outcome_id = f"{day}|{game}|{player}"
        outcomes[outcome_id] = {
            "outcomeId": outcome_id, "targetDate": day, "gameId": game,
            "playerId": player, "playedVerified": True,
            "minutes": 24.0 + float(index % 8),
            "boxScore": box, "disciplineVerified": True,
            "starter": bool(index % 2),
        }
    return outcomes


def _real_case(day="2026-11-10", origin="2026-11-09T12:00:00+00:00"):
    from . import test_ml_counts as counts_tests
    return counts_tests.make_case(
        day, target_date=day, origin=origin, split="development",
        player="P001", game="G0001", seed=4242)


class _StubBaselineExposure(mc.FixtureBaselineMinutesHead):
    source_version = "stub-baseline-exposure-1"
    candidateVersion = "stub-baseline-exposure-1"


def _resolve_artifact_root():
    """Prefer the track-local artifact copy; fall back read-only to repo copy."""
    candidates = [mcr.default_artifact_root()]
    env_root = os.environ.get("A16A_REAL_HEADS_ARTIFACT_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(
        Path(__file__).resolve().parents[4] / "implementation" / "artifacts" /
        "part2")
    for root in candidates:
        if all(root.joinpath(*parts).exists()
               for parts in mcr.DEFAULT_ARTIFACT_PATHS.values()):
            return root
    return None


class RealComponentsIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = _resolve_artifact_root()
        if root is None:
            raise unittest.SkipTest(
                "missing copied Part II fitted head artifacts; real-head "
                "integration tests require task 4-6 compact artifacts")
        try:
            cls.heads = mcr.load_real_heads(root)
        except ValueError as error:
            message = str(error)
            if ("legacy" in message.lower()
                    or "featureVersion" in message
                    or "leaked" in message.lower()):
                raise unittest.SkipTest(
                    "stale legacy real-head artifacts rejected by the "
                    f"corrected feature/artifact contract: {message}")
            raise
        cls.outcomes = _synthetic_outcomes()
        cls.donors = mcr.donor_pool_from_training_outcomes(cls.outcomes)
        cls.case = _real_case()

    def test_real_heads_load_versions_and_cutoff(self):
        self.assertEqual(self.heads.minutes.source_version, "part2-task4-minutes-1")
        self.assertEqual(self.heads.shooting.source_version, "part2-task5-shooting-1")
        self.assertEqual(self.heads.counts.source_version, "part2-task6-counts-1")
        self.assertEqual(self.heads.training_cutoff, "2026-09-30")
        self.assertEqual(self.heads.source_versions["evidenceKind"], "real")
        self.assertEqual(self.heads.source_versions["realHeadsPresent"], "true")

    def _candidate(self, arm="independent_heads", ablation="combined"):
        return mcr.build_real_components_candidate(
            self.heads, baseline_exposure_provider=_StubBaselineExposure(),
            donors=self.donors, arm=arm, ablation=ablation,
            dependence_mode="donor_rank")

    def test_real_components_output_is_coherent_and_validated(self):
        candidate = self._candidate()
        output = candidate.predict(self.case, draw_count=32, seed=4242)
        validated = mr.validate_candidate_output(
            output, self.case, draw_count=32,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=4242,
            allow_rescore=True)
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["hasBoxScoreDraws"])
        self.assertEqual(output["trainingCutoff"], "2026-09-30")
        versions = output["sourceVersions"]
        self.assertEqual(versions["minutesHead"], "part2-task4-minutes-1")
        self.assertEqual(versions["shootingHead"], "part2-task5-shooting-1")
        self.assertEqual(versions["countsHead"], "part2-task6-counts-1")
        self.assertEqual(versions["evidenceKind"], "real")
        self.assertEqual(versions["realHeadsPendingIntegration"], "false")
        self.assertEqual(versions["baselineExposureProvider"],
                         "stub-baseline-exposure-1")
        box = output["boxScoreDraws"]
        for index in range(32):
            self.assertEqual(
                box["pts"][index],
                2 * box["fgm"][index] + box["fg3m"][index] + box["ftm"][index])
        self.assertEqual(output["coverage"]["status"], "usable")
        # Real output is deterministic for the same seed.
        repeated = candidate.predict(self.case, draw_count=32, seed=4242)
        self.assertEqual(output["scoreDraws"], repeated["scoreDraws"])

    def test_real_components_ablation_modes_are_valid(self):
        for ablation in ("minutes_only", "shooting_only", "non_shooting_only"):
            with self.subTest(ablation=ablation):
                candidate = self._candidate(ablation=ablation)
                output = candidate.predict(self.case, draw_count=16, seed=777)
                validated = mr.validate_candidate_output(
                    output, self.case, draw_count=16,
                    scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=777,
                    allow_rescore=True)
                self.assertTrue(validated["valid"])
                self.assertIn(ablation, output["forecastBasis"])
                self.assertEqual(output["sourceVersions"]["evidenceKind"], "real")

    def test_donor_pool_eligibility_matches_plain_scan(self):
        plain = list(self.donors.donors)
        view = self.donors.eligible_for(self.case)
        expected = mc.eligible_donors(plain, self.case)
        self.assertEqual(len(view), len(expected))
        self.assertEqual([item["donorId"] for item in view],
                         [item["donorId"] for item in expected])
        self.assertTrue(all(
            donor["targetDate"] < "2026-11-10" for donor in view))
        self.assertEqual(view.complete_discipline_count(),
                         sum(1 for donor in expected
                             if donor.get("disciplineComplete")))
        # Grouped sampler is deterministic and only returns eligible donors.
        rng_a = np.random.default_rng(9)
        rng_b = np.random.default_rng(9)
        minutes = np.asarray([20.0, 28.0, 35.0, 12.0], dtype=float)
        first = view.sample_donors(minutes, self.case, rng_a)
        second = view.sample_donors(minutes, self.case, rng_b)
        self.assertEqual([d["donorId"] for d in first],
                         [d["donorId"] for d in second])
        eligible_ids = {d["donorId"] for d in expected}
        self.assertTrue(all(d["donorId"] in eligible_ids for d in first))

    def test_grouped_sampler_matches_weighted_distribution(self):
        # Beta-binomial-like empirical check on a tiny pool with exact weights.
        small = mcr.RealDonorPool(list(self.donors.donors[:12]))
        view = small.eligible_for(self.case)
        self.assertGreater(len(view), 0)
        target_role = mc._case_role_target(self.case)
        donors = list(view)
        weights = mc._donor_probabilities(donors, 28.0, target_role)
        expected = float(sum(weights[i] * float(donors[i]["minutes"])
                             for i in range(len(donors))))
        rng = np.random.default_rng(12345)
        samples = view.sample_donors(
            np.full(4000, 28.0), self.case, rng)
        observed = float(np.mean([d["minutes"] for d in samples]))
        self.assertAlmostEqual(observed, expected, delta=0.35)

    def test_real_exposure_validation_seam_and_rejection_before_downstream(self):
        exposure = self.heads.minutes.predict_exposure(
            self.case, draw_count=48, seed=4242,
            include_period_profiles=True)
        report = mm.validate_minutes_exposure(
            exposure, expected_draw_count=48)
        self.assertTrue(report["physicalBoundsValid"])
        self.assertLessEqual(report["regulationMaxMinutesObserved"],
                             mm.REGULATION_MAX_MINUTES + 1e-6)
        self.assertGreater(report["minGameMinutes"], 0.0)
        checked, seam_report = mcr.validate_real_exposure(
            exposure, self.case, label="seam_test",
            draw_count=48, seed=4242)
        self.assertIs(checked, exposure)
        self.assertTrue(seam_report["valid"])
        self.assertTrue(seam_report["physicalBoundsValid"])
        self.assertTrue(seam_report["regulationQuarterSumAligned"])
        self.assertEqual(seam_report["adapterLabel"], "seam_test")
        scenario_ids = list(exposure["scenarioIds"])
        digest = mm._exposure_digest(exposure)
        self.assertEqual(exposure["scenarioIds"], scenario_ids)
        # Seed, draw count and identity mismatches are rejected by the seam.
        with self.assertRaises(ValueError):
            mcr.validate_real_exposure(
                exposure, self.case, label="seam_test",
                draw_count=48, seed=4243)
        with self.assertRaises(ValueError):
            mcr.validate_real_exposure(
                exposure, self.case, label="seam_test",
                draw_count=47, seed=4242)
        mismatched = dict(self.case)
        mismatched["caseId"] = "different-case-id"
        with self.assertRaises(ValueError):
            mcr.validate_real_exposure(
                exposure, mismatched, label="seam_test",
                draw_count=48, seed=4242)
        # Impossible physical exposures are rejected by the aligned seam.
        bad_regulation = copy.deepcopy(exposure)
        bad_regulation["regulationMinutes"][0] = 49.0
        bad_regulation["overtimeMinutes"][0] = 0.0
        bad_regulation["gameMinutes"][0] = 49.0
        with self.assertRaises(ValueError):
            mcr.validate_real_exposure(
                bad_regulation, self.case, label="seam_test",
                draw_count=48, seed=4242)
        bad_identity = copy.deepcopy(exposure)
        bad_identity["gameMinutes"][0] += 1.0
        with self.assertRaises(ValueError):
            mcr.validate_real_exposure(
                bad_identity, self.case, label="seam_test",
                draw_count=48, seed=4242)
        bad_quarter_bound = copy.deepcopy(exposure)
        bad_quarter_bound["regulationMinutes"][0] = 48.0
        bad_quarter_bound["overtimeMinutes"][0] = 0.0
        bad_quarter_bound["gameMinutes"][0] = 48.0
        bad_quarter_bound["periodProfiles"][0] = [12.5, 12.5, 12.0, 11.0, 0.0]
        with self.assertRaises(ValueError):
            mcr.validate_real_exposure(
                bad_quarter_bound, self.case, label="seam_test",
                draw_count=48, seed=4242)
        bad_quarter_sum = copy.deepcopy(exposure)
        bad_quarter_sum["regulationMinutes"][0] = 48.0
        bad_quarter_sum["overtimeMinutes"][0] = 0.0
        bad_quarter_sum["gameMinutes"][0] = 48.0
        bad_quarter_sum["periodProfiles"][0] = [12.0, 12.0, 12.0, 11.5, 0.0]
        with self.assertRaises(ValueError):
            mcr.validate_real_exposure(
                bad_quarter_sum, self.case, label="seam_test",
                draw_count=48, seed=4242)
        self.assertEqual(mm._exposure_digest(exposure), digest)

        class _NoCallShooting:
            candidateVersion = "stub-shooting-no-call-1"

            def __init__(self):
                self.calls = 0

            def predict(self, *args, **kwargs):
                self.calls += 1
                raise AssertionError("shooting model called with impossible exposure")

        class _NoCallCounts:
            candidateVersion = "stub-counts-no-call-1"

            def __init__(self):
                self.calls = 0

            def predict_counts(self, *args, **kwargs):
                self.calls += 1
                raise AssertionError("counts model called with impossible exposure")

        shooting_stub = _NoCallShooting()
        counts_stub = _NoCallCounts()
        with self.assertRaises(ValueError):
            mcr.RealShootingHead(shooting_stub).predict_fragment(
                self.case, bad_regulation, draw_count=48, seed=4242)
        self.assertEqual(shooting_stub.calls, 0)
        with self.assertRaises(ValueError):
            mcr.RealCountsHead(counts_stub).predict_fragment(
                self.case, bad_regulation, draw_count=48, seed=4242)
        self.assertEqual(counts_stub.calls, 0)
        # The real minutes and baseline provider wrappers both validate.
        class _FixedExposureCandidate:
            candidateVersion = "fixed-exposure-test-1"

            def __init__(self, fixed):
                self.fixed = fixed
                self.calls = 0

            def predict_exposure(self, *args, **kwargs):
                self.calls += 1
                return copy.deepcopy(self.fixed)

        for wrapper_cls in (mcr.RealMinutesHead,
                            mcr.RealBaselineExposureProvider):
            with self.subTest(wrapper=wrapper_cls.__name__):
                candidate = _FixedExposureCandidate(bad_regulation)
                with self.assertRaises(ValueError):
                    wrapper_cls(candidate).predict_exposure(
                        self.case, draw_count=48, seed=4242)
                self.assertEqual(candidate.calls, 1)

    def test_current_historical_minutes_provider_uses_same_exposure_contract(self):
        from . import test_ml_counts as counts_tests
        outcomes = _synthetic_outcomes(count=16)
        for index, outcome in enumerate(outcomes.values()):
            outcome["status"] = "played"
            outcome["minutes"] = 55.0 if index % 2 == 0 else 40.0
        training_cases = []
        for index, outcome in enumerate(outcomes.values()):
            training_cases.append(counts_tests.make_case(
                outcome["targetDate"], target_date=outcome["targetDate"],
                split="training", player=outcome["playerId"],
                game=outcome["gameId"], seed=900 + index))
        provider = mcr.fit_real_baseline_exposure_provider(
            training_cases, outcomes, training_cutoff="2026-01-20")
        self.assertGreater(provider.donor_row_count, 0)
        exposure = provider.predict_exposure(
            self.case, draw_count=64, seed=4242,
            include_period_profiles=True)
        report = mm.validate_minutes_exposure(
            exposure, expected_draw_count=64)
        self.assertTrue(report["physicalBoundsValid"])
        self.assertLessEqual(max(exposure["gameMinutes"]), 48.0 + 1e-9)
        self.assertLessEqual(max(exposure["regulationMinutes"]),
                             mm.REGULATION_MAX_MINUTES + 1e-9)
        self.assertTrue(all(flag > 0.0
                            for flag in exposure["regulationMinutes"]))
        self.assertTrue(all(
            "whole_game_minutes_fallback" in flag
            for flag in exposure["sourceFlags"]))
        info = exposure["provenance"]["wholeGameFallback"]
        self.assertEqual(info["rawDrawsAbove48"], info["truncatedDraws"])
        self.assertGreater(info["rawDrawsAbove48"], 0)
        self.assertEqual(
            sum(1 for flag in exposure["sourceFlags"]
                if "whole_game_truncated_to_48_regulation_fallback" in flag),
            info["truncatedDraws"])
        repeated = provider.predict_exposure(
            self.case, draw_count=64, seed=4242,
            include_period_profiles=True)
        self.assertEqual(mm._exposure_digest(exposure),
                         mm._exposure_digest(repeated))
        self.assertEqual(exposure["scenarioIds"],
                         repeated["scenarioIds"])

    def test_real_downstream_outputs_align_with_validated_exposure(self):
        draw_count = 2500
        exposure = self.heads.minutes.predict_exposure(
            self.case, draw_count=draw_count, seed=4242,
            include_period_profiles=True)
        report = mm.validate_minutes_exposure(
            exposure, expected_draw_count=draw_count)
        self.assertTrue(report["physicalBoundsValid"])
        digest = mm._exposure_digest(exposure)
        shooting = self.heads.shooting.predict_fragment(
            self.case, exposure, draw_count=draw_count, seed=4242)
        resolved_shooting = mc.validate_shooting_fragment(shooting, draw_count)
        for field in mc.SHOOTING_REQUIRED:
            self.assertEqual(len(resolved_shooting[field]), draw_count)
        counts = self.heads.counts.predict_fragment(
            self.case, exposure, draw_count=draw_count, seed=4242)
        resolved_counts = mc.validate_counts_fragment(counts, draw_count)
        for field in mc.COUNT_FIELDS:
            self.assertEqual(len(resolved_counts[field]), draw_count)
        self.assertGreater(int(resolved_shooting["fga"].sum()), 0)
        self.assertGreater(int(resolved_counts["ast"].sum()), 0)
        self.assertTrue(np.all(
            resolved_counts["reb"] == resolved_counts["oreb"]
            + resolved_counts["dreb"])
            if "reb" in resolved_counts else True)
        # The validated exposure is passed through unmodified.
        self.assertEqual(mm._exposure_digest(exposure), digest)
        self.assertEqual(exposure["scenarioIds"][0],
                         f"{self.case['caseId']}::draw::0000")

    def test_select_chronological_cohort_and_real_export(self):
        cases = []
        outcomes = {}
        days = ["2026-10-20", "2026-10-23", "2026-10-26", "2026-10-29"]
        for day_index, day in enumerate(days):
            origin_day = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
            origin = origin_day + "T12:00:00+00:00"
            for index in range(3):
                game = f"G{day_index}{index}"
                player = f"P{day_index}{index}"
                case_id = f"{origin}|{day}|{player}|{game}"
                outcome_id = f"{day}|{game}|{player}"
                case = {
                    "caseId": case_id, "outcomeId": outcome_id,
                    "gameId": game, "playerId": player, "origin": origin,
                    "targetDate": day, "originLeadOffsetDays": 1,
                    "caseWeight": 1.0, "split": "development",
                    "coverage": {"usableForPlayedModeling": True,
                                 "statusOverride": False},
                    "outcomeId": outcome_id,
                }
                cases.append(case)
                outcomes[outcome_id] = {
                    "outcomeId": outcome_id, "targetDate": day,
                    "playedVerified": True,
                }
        cohort = mcr.select_chronological_cohort(
            cases, outcomes, date_count=3, cap_per_date=2)
        meta = cohort["meta"]
        self.assertEqual(meta["selectedDates"],
                         ["2026-10-20", "2026-10-26", "2026-10-29"])
        self.assertEqual(meta["selectedCases"], 6)
        self.assertEqual(meta["selectedDistinctOutcomes"], 6)
        repeated = mcr.select_chronological_cohort(
            cases, outcomes, date_count=3, cap_per_date=2)
        self.assertEqual([c["caseId"] for c in cohort["cases"]],
                         [c["caseId"] for c in repeated["cases"]])
        # Export one real-head case in fold 6 with full coherent box lines.
        export_outcome = {
            "outcomeId": self.case["outcomeId"],
            "targetDate": self.case["targetDate"], "playedVerified": True,
            "minutes": 27.0,
            "boxScore": {
                "pts": 16, "fgm": 6, "fga": 12, "fg3m": 2, "fg3a": 4,
                "ftm": 2, "fta": 2, "oreb": 1, "dreb": 4, "ast": 2,
                "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
            },
        }
        candidate = self._candidate()
        with tempfile.TemporaryDirectory() as directory:
            result = mcr.export_real_predictions_artifacts(
                directory, candidate, [self.case],
                {self.case["outcomeId"]: export_outcome},
                draw_count=8, cohort_meta={"weekBlocks": ["2026-W46"]})
            self.assertEqual(result["caseCount"], 1)
            self.assertTrue(result["realHeadsPresent"])
            self.assertTrue(result["replacesFixturePlaceholder"])
            manifest = json.loads(
                (Path(directory) / "predictions_manifest.json").read_text())
            self.assertEqual(manifest["evidenceKind"], "real")
            self.assertEqual(manifest["candidateVersion"],
                             mcr.REAL_HEADS_CANDIDATE_VERSION)
            self.assertEqual(manifest["exportedArm"], "independent_heads")
            with np.load(Path(directory) / "predictions.npz") as archive:
                self.assertEqual(archive["scoreDraws"].shape, (1, 8))
                self.assertEqual(archive["drawLineIndex"].shape, (1, 8))
                self.assertEqual(archive["lineTable"].shape[1], 16)
            with gzip.open(Path(directory) / "cases.jsonl.gz", "rt") as handle:
                record = json.loads(handle.readline())
            self.assertEqual(record["caseId"], self.case["caseId"])
            self.assertEqual(record["status"], "usable")
            for line in (Path(directory) / "SHA256SUMS").read_text().splitlines():
                digest, relative = line.split("  ", 1)
                self.assertEqual(mcr._sha256_file(Path(directory) / relative),
                                 digest)


if __name__ == "__main__":
    unittest.main()
