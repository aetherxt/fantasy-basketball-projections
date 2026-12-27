"""Tests for corrective A09a fold-specific minutes/OOF artifacts and exposure."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_minutes as mm
from . import ml_minutes_oof as mo
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import replay_origin as replay

ROOT = Path(__file__).resolve().parent.parent
THREAD_ENV = {
    "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
}
COMPACT_TUNING = {
    "tuning_configs": ((3, 2), (5, 2)),
    "tuning_quantiles": (0.25, 0.5, 0.75),
    "base_hgb_settings": {**mm.HGB_BASE_SETTINGS, "max_iter": 10},
    "minimum_rows": 1,
}


def _run_cli(*args, timeout=180):
    env = {**os.environ, **THREAD_ENV, "PYTHONPATH": str(ROOT)}
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return subprocess.run(
        [sys.executable, "-m", "fantasy_projections", *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        timeout=timeout)


class _OOFBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_minutes_corrected_fixture()
        cls.manifest = mo.load_corrected_manifest(cls.fixture["manifest"])
        cls.cases = cls.fixture["cases"]
        cls.outcomes = cls.fixture["outcomes"]
        cls.store = cls.fixture["store"]
        cls.targets = {
            oid: copy.deepcopy(outcome["minutesTarget"])
            for oid, outcome in cls.outcomes.items()
            if isinstance(outcome.get("minutesTarget"), dict)
        }
        cls.descriptors = {
            item["blockId"]: item for item in mo.resolve_artifact_blocks(
                cls.manifest, include_splits=("development",))}
        cls._tmp = tempfile.TemporaryDirectory(prefix="a09a-oof-test-")
        cls.root = Path(cls._tmp.name) / "bundle"
        cls.built = mo.fit_minutes_oof_bundle(
            cls.cases, cls.outcomes, cls.manifest,
            artifact_root=cls.root, folds=[1, 2],
            include_splits=("development",), revision_store=cls.store,
            targets=cls.targets,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            evidence_kind=mo.OOF_EVIDENCE_SYNTHETIC, synthetic_only=True,
            export_fixtures=True, fixture_draw_count=8,
            execution_timestamp=mo.OOF_FIXTURE_TIMESTAMP,
            **COMPACT_TUNING)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def load_head(self, block_id):
        entry = self.built["manifest"]["folds"][block_id]
        return mo.load_minutes_fold_artifact(
            self.root / entry["artifactDir"], allow_synthetic_fixture=True)

    def validation_case(self, block_id, index=0):
        block = self.descriptors[block_id]["block"]
        entries = mo._block_validation_entries(block)
        case_ids = [entry["caseId"] for entry in entries]
        cases = {case["caseId"]: case for case in self.cases}
        return cases[case_ids[index]]


class MembershipAndTuningTest(_OOFBase):
    def test_bundle_manifest_labels_cutoffs_and_membership(self):
        manifest = self.built["manifest"]
        self.assertEqual(manifest["manifestVersion"], mo.OOF_BUNDLE_VERSION)
        self.assertEqual(manifest["evidenceKind"], mo.OOF_EVIDENCE_SYNTHETIC)
        self.assertTrue(manifest["syntheticOnly"])
        self.assertTrue(manifest["notRealEvidence"])
        self.assertEqual(manifest["fittedCount"], 3)
        self.assertEqual(manifest["blockedCount"], 0)
        self.assertIn("synthetic_fixture_only_not_real_oof",
                      manifest["blockers"])
        # Every fitted artifact uses strictly earlier labels and excludes
        # same-block validation outcomes.
        for block_id, entry in manifest["folds"].items():
            self.assertEqual(entry["status"], "fitted", block_id)
            descriptor = self.descriptors[block_id]
            block_fit = descriptor["fitManifest"]
            head = self.load_head(block_id)
            fit = head.artifact_manifest["fitManifest"]
            cutoff = replay.resolve_cutoff(
                fit["fitInformationCutoff"], label="fit cutoff")
            self.assertLess(
                replay.parse_timestamp(cutoff["boundary"]),
                replay.parse_timestamp(descriptor["block"]
                                       ["earliestValidationOrigin"]))
            self.assertEqual(fit["fitManifestVersion"],
                             replay.FIT_MANIFEST_VERSION)
            training_ids = set(fit["trainingOutcomeIds"])
            self.assertTrue(training_ids)
            self.assertTrue(training_ids.issubset(
                set(block_fit["trainingOutcomeIds"])))
            validation_ids = mo._block_validation_outcome_ids(
                descriptor["block"])
            self.assertFalse(training_ids & validation_ids)
            for oid in training_ids:
                outcome = self.outcomes[oid]
                self.assertLessEqual(
                    str(outcome["targetDate"])[:10],
                    cutoff["latestIncludedDate"])
                target_known = outcome["minutesTarget"]["knownFrom"]
                self.assertLessEqual(
                    replay.parse_timestamp(target_known),
                    replay.parse_timestamp(
                        cutoff["latestAllowedInputAvailability"]))
            for case in self.cases:
                if case["outcomeId"] in training_ids:
                    self.assertLess(
                        replay.parse_timestamp(case["origin"]),
                        replay.parse_timestamp(cutoff["boundary"]))
            for role in mo.OOF_REQUIRED_ARTIFACT_CUTOFF_ROLES:
                self.assertIn(role, fit["artifactCutoffs"])
            self.assertEqual(
                fit["artifactCutoffs"]["component"],
                fit["fitInformationCutoff"])
            self.assertTrue(head.synthetic_only)
            self.assertEqual(head.evidence_kind, mo.OOF_EVIDENCE_SYNTHETIC)
            self.assertEqual(head.calibration_version,
                             mo.OOF_CALIBRATION_VERSION)
            self.assertEqual(head.fit_manifest["featureVersion"],
                             mf.FEATURE_VERSION)
            self.assertEqual(head.artifact_manifest["shapeProvenanceVersion"],
                             "pit-minutes-shape-provenance-1")
            self.assertEqual(entry["validationCoverage"]["usedForFit"], False)

    def test_tuning_is_strictly_earlier_only(self):
        fold1 = self.built["manifest"]["folds"]["fold_1"]
        self.assertEqual(
            fold1["tuningStatus"],
            "default_base_settings_no_earlier_tuning_blocks")
        self.assertEqual(fold1["tuningCompact"]["tuningBlocks"], [])
        excluded_folds = {item["fold"] for item in
                          fold1["tuningCompact"]["excludedTuningBlocks"]}
        self.assertIn(1, excluded_folds)
        fold2 = self.built["manifest"]["folds"]["fold_2"]
        self.assertEqual(fold2["tuningStatus"], "selected_on_earlier_folds")
        blocks = fold2["tuningCompact"]["tuningBlocks"]
        self.assertEqual([item["fold"] for item in blocks], [1])
        self.assertTrue(all(item["validationEnd"] < "2026-01-29"
                            for item in blocks))
        self.assertLess(blocks[0]["fitCutoff"],
                        fold2["trainingCutoff"])
        excluded = {item["fold"]: item["reason"]
                    for item in fold2["tuningCompact"]["excludedTuningBlocks"]}
        self.assertEqual(excluded.get(2), "same_block_fold_excluded")
        self.assertIn(3, excluded)
        dev = self.built["manifest"]["folds"]["split_development"]
        self.assertEqual(dev["tuningStatus"], "selected_on_earlier_folds")
        dev_blocks = dev["tuningCompact"]["tuningBlocks"]
        self.assertTrue(dev_blocks)
        self.assertTrue(all(item["validationEnd"] < "2026-10-01"
                            for item in dev_blocks))
        self.assertNotIn(5, {item["fold"] for item in dev_blocks})
        self.assertNotIn(6, {item["fold"] for item in dev_blocks})
        self.assertTrue(all(item["fold"] in (1, 2, 3, 4)
                            for item in dev_blocks))
        # Compound score/pinball records exist for every earlier fold.
        self.assertTrue(all(item["valOutcomes"] > 0 for item in dev_blocks))

    def test_later_outcome_mutation_does_not_change_earlier_artifact(self):
        descriptor = self.descriptors["fold_1"]
        with tempfile.TemporaryDirectory(prefix="a09a-mut-") as tmp:
            first = mo.fit_minutes_fold_artifact(
                descriptor, manifest=self.manifest, cases=self.cases,
                outcomes=self.outcomes, artifact_dir=Path(tmp) / "a",
                revision_store=self.store, targets=self.targets,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                execution_timestamp=mo.OOF_FIXTURE_TIMESTAMP,
                evidence_kind=mo.OOF_EVIDENCE_SYNTHETIC,
                synthetic_only=True, **COMPACT_TUNING)
            mutated = copy.deepcopy(self.outcomes)
            # Mutate a later fold validation outcome after fold 1's cutoff.
            later_oid = next(
                entry["outcomeId"]
                for entry in mo._block_validation_entries(
                    self.descriptors["fold_2"]["block"]))
            mutated[later_oid]["minutes"] = 44.0
            mutated[later_oid]["minutesTarget"]["regulationMinutes"] = 44.0
            mutated[later_oid]["minutesTarget"]["gameMinutes"] = 44.0
            second = mo.fit_minutes_fold_artifact(
                descriptor, manifest=self.manifest, cases=self.cases,
                outcomes=mutated, artifact_dir=Path(tmp) / "b",
                revision_store=self.store, targets=self.targets,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                execution_timestamp=mo.OOF_FIXTURE_TIMESTAMP,
                evidence_kind=mo.OOF_EVIDENCE_SYNTHETIC,
                synthetic_only=True, **COMPACT_TUNING)
            self.assertEqual(
                first["manifest"]["manifestSha256"],
                second["manifest"]["manifestSha256"])
            self.assertEqual(first["record"]["artifactManifestSha256"],
                             second["record"]["artifactManifestSha256"])
            case = self.validation_case("fold_1")
            self.assertEqual(
                mo.mm._exposure_digest(first["candidate"].predict_exposure(
                    case, draw_count=16, seed=77)),
                mo.mm._exposure_digest(second["candidate"].predict_exposure(
                    case, draw_count=16, seed=77)))

    def test_cutoff_and_same_block_rejections(self):
        descriptor = self.descriptors["fold_1"]
        with tempfile.TemporaryDirectory(prefix="a09a-cutoff-") as tmp:
            # Fit cutoff after earliest validation origin is rejected.
            bad_block = copy.deepcopy(descriptor)
            bad_block["block"]["earliestValidationOrigin"] = \
                "2025-12-01T12:00:00+00:00"
            with self.assertRaises(mo.MinutesOOFCutoffError):
                mo.fit_minutes_fold_artifact(
                    bad_block, manifest=self.manifest, cases=self.cases,
                    outcomes=self.outcomes, artifact_dir=Path(tmp) / "x",
                    targets=self.targets,
                    scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                    execution_timestamp=mo.OOF_FIXTURE_TIMESTAMP,
                    evidence_kind=mo.OOF_EVIDENCE_SYNTHETIC,
                    synthetic_only=True, **COMPACT_TUNING)
            # Same-block validation outcome in fit training membership rejected.
            overlap = copy.deepcopy(descriptor)
            validation_oid = next(iter(mo._block_validation_outcome_ids(
                overlap["block"])))
            overlap["block"]["fitManifest"]["trainingOutcomeIds"] = sorted(
                set(overlap["block"]["fitManifest"]["trainingOutcomeIds"])
                | {validation_oid})
            overlap["fitManifest"] = overlap["block"]["fitManifest"]
            with self.assertRaises(mo.MinutesOOFCutoffError):
                mo.extract_fold_training_membership(
                    overlap, cases=self.cases, outcomes=self.outcomes,
                    revision_store=self.store, targets=self.targets,
                    scoring_weights=dict(mr.PRIMARY_WEIGHTS))
            # Target available after fit cutoff is rejected.
            training_oid = next(iter(
                descriptor["block"]["fitManifest"]["trainingOutcomeIds"]))
            late_targets = copy.deepcopy(self.targets)
            late_targets[training_oid]["knownFrom"] = \
                "2026-02-01T12:00:00+00:00"
            with self.assertRaises(mo.MinutesOOFCutoffError):
                mo.extract_fold_training_membership(
                    descriptor, cases=self.cases, outcomes=self.outcomes,
                    revision_store=self.store, targets=late_targets,
                    scoring_weights=dict(mr.PRIMARY_WEIGHTS))
            # Outcome revision available after cutoff is rejected.
            late_outcomes = copy.deepcopy(self.outcomes)
            late_outcomes[training_oid]["revisionKnownFrom"] = \
                "2026-02-01T12:00:00+00:00"
            with self.assertRaises(mo.MinutesOOFCutoffError):
                mo.extract_fold_training_membership(
                    descriptor, cases=self.cases, outcomes=late_outcomes,
                    targets=self.targets,
                    scoring_weights=dict(mr.PRIMARY_WEIGHTS))
            # Origins on/before the fit cutoff are rejected on load/predict.
            head = self.load_head("fold_1")
            cutoff = head.training_cutoff
            with self.assertRaises(ValueError):
                mo.load_minutes_fold_artifact(
                    self.root / self.built["manifest"]["folds"]["fold_1"]
                    ["artifactDir"], allow_synthetic_fixture=True,
                    origin="2025-12-31T23:59:59.999999+00:00",
                    target_date="2026-01-08")
            stale = copy.deepcopy(self.validation_case("fold_1"))
            stale["origin"] = "2025-12-01T12:00:00+00:00"
            stale["caseId"] = stale["origin"] + "|" + stale["targetDate"] + \
                "|" + stale["playerId"] + "|" + stale["gameId"]
            stale_out = head.predict(stale, draw_count=8, seed=3)
            self.assertTrue(stale_out["excluded"])
            self.assertEqual(stale_out["predictionStatus"], "excluded")
            self.assertEqual(stale_out["coverage"]["reasonCode"],
                             "fit_cutoff_not_before_origin")
            self.assertIsNone(stale_out["exposure"])
            self.assertIsNone(stale_out["minutesDraws"])

    def test_evidence_classifier_a17a_and_synthetic_label_guards(self):
        outcomes = copy.deepcopy(self.outcomes)
        # Pick one authoritative outcome and make a provisional-unverified
        # discipline variant plus unknown/DNP variants.
        base_oid = sorted(outcomes)[0]
        authoritative_oid = sorted(outcomes)[1]
        provisional = copy.deepcopy(outcomes[base_oid])
        provisional["disciplineVerified"] = False
        provisional["tf"] = 1
        dnp = copy.deepcopy(outcomes[base_oid])
        dnp["status"] = "dnp"
        dnp["playedVerified"] = False
        dnp["minutes"] = 0.0
        unknown = copy.deepcopy(outcomes[base_oid])
        unknown["status"] = "unrecognized"
        unknown["playedVerified"] = False
        unknown["minutes"] = None
        sample = {
            "auth": outcomes[authoritative_oid],
            "provisional": provisional,
            "dnp": dnp,
            "unknown": unknown,
        }
        result = mo.classify_minutes_training_outcomes(
            sample, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        self.assertIn("auth", result["eligible"])
        self.assertEqual(result["excluded"]["provisional"]["reason"],
                         "provisional_unverified_discipline")
        self.assertIn("dnp", result["excluded"])
        self.assertIn("unknown", result["excluded"])
        no_discipline_weights = {
            key: value for key, value in mr.PRIMARY_WEIGHTS.items()
            if key not in ("tf", "ff")}
        result2 = mo.classify_minutes_training_outcomes(
            sample, scoring_weights=no_discipline_weights,
            require_authoritative=True)
        self.assertIn("provisional", result2["eligible"])
        # Evidence-kind label guards.
        with tempfile.TemporaryDirectory(prefix="a09a-label-") as tmp:
            with self.assertRaises(mo.MinutesOOFError):
                mo.fit_minutes_fold_artifact(
                    self.descriptors["fold_1"], manifest=self.manifest,
                    cases=self.cases, outcomes=self.outcomes,
                    artifact_dir=Path(tmp) / "bad",
                    evidence_kind=mo.OOF_EVIDENCE_REAL, synthetic_only=True,
                    **COMPACT_TUNING)
            with self.assertRaises(mo.MinutesOOFError):
                mo.fit_minutes_fold_artifact(
                    self.descriptors["fold_1"], manifest=self.manifest,
                    cases=self.cases, outcomes=self.outcomes,
                    artifact_dir=Path(tmp) / "bad2",
                    evidence_kind=mo.OOF_EVIDENCE_REAL,
                    require_authoritative=False, **COMPACT_TUNING)
            blocked = mo.fit_minutes_oof_bundle(
                self.cases, {}, self.manifest,
                artifact_root=Path(tmp) / "blocked", folds=[1],
                evidence_kind=mo.OOF_EVIDENCE_SYNTHETIC,
                synthetic_only=True, export_fixtures=False,
                execution_timestamp=mo.OOF_FIXTURE_TIMESTAMP,
                require_authoritative=True, fail_fast=False, **COMPACT_TUNING)
            self.assertEqual(blocked["summary"]["blockedCount"], 1)
            self.assertEqual(
                blocked["manifest"]["folds"]["fold_1"]["status"], "blocked")
            self.assertIn("reason", blocked["manifest"]["folds"]["fold_1"])


class ExposureFixtureTest(_OOFBase):
    def _package(self, block_id="fold_1"):
        entry = self.built["manifest"]["folds"][block_id]
        return json.loads((self.root / entry["fixturePath"]).read_text())

    def test_fixture_coverage_alignment_and_physical_invariants(self):
        package = self._package()
        self.assertEqual(package["fixtureVersion"], mo.OOF_FIXTURE_VERSION)
        self.assertEqual(package["contractVersion"], mr.EXPOSURE_CONTRACT_VERSION)
        self.assertTrue(package["syntheticOnly"])
        self.assertTrue(package["notRealEvidence"])
        labels = set(package["exposureLabels"])
        for label in (
                "fold_validation_case_1", "sparse_player", "short_game_proxy",
                "documented_cap_18", "documented_tiny_cap_0_5",
                "all_missing_features_fallback", "multi_overtime_55",
                "regulation_48_exact", "whole_game_49_truncated_fallback",
                "very_short_appearance", "partial_shape_fallback",
                "multiple_zero_weight_shape", "no_earlier_donor_truncated_49"):
            self.assertIn(label, labels)
        n = package["drawCount"]
        scenarios = {item["label"]: item for item in package["scenarios"]}
        for scenario in package["scenarios"]:
            exposure = scenario["exposure"]
            alignment = scenario["alignment"]
            report = mm.validate_minutes_exposure(
                exposure, expected_draw_count=n)
            self.assertTrue(report["physicalBoundsValid"], scenario["label"])
            self.assertTrue(report["periodProfilesWithinBounds"])
            self.assertTrue(report["regulationQuarterSumAligned"])
            self.assertTrue(alignment["aligned"], scenario["label"])
            self.assertTrue(alignment["uniqueScenarioIds"], scenario["label"])
            for field in ("gameMinutes", "regulationMinutes",
                          "overtimeMinutes", "scenarioIds", "fallbackFlags",
                          "sourceFlags", "periodProfiles"):
                self.assertEqual(len(exposure[field]), n, scenario["label"])
            self.assertAlmostEqual(
                alignment["maxTotalIdentityDiff"], 0.0, places=9)
            self.assertLessEqual(
                alignment["maxProfileRegulationDiff"], 1e-6)
            self.assertLessEqual(
                alignment["maxProfileOvertimeDiff"], 1e-6)
            self.assertTrue(all(
                reg > 0.0 for reg in exposure["regulationMinutes"]))
            # Downstream A16a/A05 component alignment on every scenario.
            case = {
                **scenario["caseIdentity"],
                "caseId": exposure["caseId"],
                "outcomeId": exposure["outcomeId"],
                "playerId": exposure["playerId"],
                "gameId": exposure["gameId"],
                "origin": exposure["origin"],
                "targetDate": exposure["origin"][:10],
                "seed": exposure["seed"],
            }
            component = mr.component_output_contract_example(case, exposure)
            component_report = mr.validate_component_output(
                component, expected_draw_count=n,
                scenario_ids=exposure["scenarioIds"])
            self.assertTrue(component_report["valid"], scenario["label"])
        # 49 whole-game draws truncate to 48+0 with explicit fallback flags.
        exp49 = scenarios["whole_game_49_truncated_fallback"]["exposure"]
        self.assertTrue(all(abs(x - 48.0) < 1e-9
                            for x in exp49["gameMinutes"]))
        self.assertTrue(all(abs(x - 48.0) < 1e-9
                            for x in exp49["regulationMinutes"]))
        self.assertTrue(all(x == 0.0 for x in exp49["overtimeMinutes"]))
        self.assertTrue(all(exp49["fallbackFlags"]))
        wg = exp49["provenance"]["wholeGameFallback"]
        self.assertEqual(wg["truncatedDraws"], n)
        self.assertEqual(wg["truncatedFromMinutes"], [49.0] * n)
        self.assertTrue(wg["regulationLimitedFallbackApplied"])
        # 48 exact, multi-OT 55/58, very short, caps, partial/zero shapes.
        exp48 = scenarios["regulation_48_exact"]["exposure"]
        self.assertIn(48.0, exp48["regulationMinutes"])
        self.assertTrue(all(x == 0.0 for x in exp48["overtimeMinutes"]))
        exp55 = scenarios["multi_overtime_55"]["exposure"]
        self.assertIn(55.0, exp55["gameMinutes"])
        self.assertIn(58.0, exp55["gameMinutes"])
        for game, reg, ot in zip(exp55["gameMinutes"],
                                 exp55["regulationMinutes"],
                                 exp55["overtimeMinutes"]):
            self.assertAlmostEqual(game, reg + ot, places=9)
            self.assertLessEqual(reg, 48.0 + 1e-9)
            if game > 48.0:
                self.assertGreaterEqual(ot + 1e-9, game - 48.0)
        short = scenarios["very_short_appearance"]["exposure"]
        self.assertAlmostEqual(short["regulationMinutes"][0], 0.001)
        self.assertAlmostEqual(short["gameMinutes"][0], 0.001)
        cap18 = scenarios["documented_cap_18"]["exposure"]
        self.assertLessEqual(max(cap18["gameMinutes"]), 18.0 + 1e-9)
        self.assertTrue(cap18["provenance"]["documentedCap"]["applied"])
        self.assertGreater(
            cap18["provenance"]["documentedCap"]["capAppliedToDraws"], 0)
        tiny = scenarios["documented_tiny_cap_0_5"]["exposure"]
        self.assertLessEqual(max(tiny["gameMinutes"]), 0.5 + 1e-9)
        self.assertTrue(all(x > 0.0 for x in tiny["gameMinutes"]))
        partial = scenarios["partial_shape_fallback"]["exposure"]
        self.assertTrue(
            partial["provenance"]["periodShape"]["fallbackApplied"])
        self.assertEqual(
            partial["provenance"]["periodShape"]["fallbackReason"],
            "shape_absent_or_no_verified_shape_rows")
        zero = scenarios["multiple_zero_weight_shape"]["exposure"]
        self.assertEqual(
            zero["provenance"]["periodShape"]["zeroWeightPeriods"], [1, 3])
        for profile in zero["periodProfiles"]:
            self.assertLessEqual(max(profile[:4]), 12.0 + 1e-9)
            self.assertAlmostEqual(profile[1], 0.0)
            self.assertAlmostEqual(profile[3], 0.0)
        no_donor = scenarios["no_earlier_donor_truncated_49"]["exposure"]
        self.assertTrue(
            no_donor["provenance"]["otDonor"]["originFallback"])
        self.assertFalse(
            no_donor["provenance"]["otDonor"]["observedSupport"])
        self.assertTrue(no_donor["provenance"]["wholeGameFallback"][
            "truncatedDraws"] > 0)

    def test_direct_quarter_shape_bounds_and_zero_weight_handling(self):
        accepted, source, reason, zeros = mm._normalize_quarter_shape(
            [0.6, 0.0, 0.4, 0.0])
        self.assertEqual(source, None)
        self.assertEqual(reason, None)
        self.assertEqual(zeros, [1, 3])
        self.assertAlmostEqual(sum(accepted), 1.0)
        for shape in ([0.6, 0.0, 0.4, 0.0], [0.0, 0.0, 0.5, 0.5],
                      [0.0, 0.0, 0.0, 0.0], [0.25, 0.25]):
            normalized, _source, _reason, _zeros = \
                mm._normalize_quarter_shape(shape)
            self.assertAlmostEqual(sum(normalized), 1.0)
            self.assertTrue(all(x >= 0.0 for x in normalized))
        regs = np.asarray([49.0, 48.0, 36.0, 0.001, 24.0])
        with self.assertRaises(ValueError):
            mm.rescale_regulation_quarters_batch(regs[:1], [0.25] * 4)
        quarters = mm.rescale_regulation_quarters_batch(
            regs[1:], [0.6, 0.0, 0.4, 0.0])
        self.assertTrue(np.all(quarters >= 0.0))
        self.assertTrue(np.all(quarters <= 12.0 + 1e-9))
        np.testing.assert_allclose(quarters.sum(axis=1), regs[1:], atol=1e-6)
        # Valid multiple zero weights stay zero when the positive-weight
        # quarters have enough capacity; above that capacity water-fill uses
        # remaining periods so bounds/sum still hold.
        small = mm.rescale_regulation_quarters_batch(
            [20.0, 24.0], [0.6, 0.0, 0.4, 0.0])
        self.assertTrue(np.allclose(small[:, [1, 3]], 0.0))
        surplus = mm.rescale_regulation_quarters_batch(
            [30.0], [0.6, 0.0, 0.4, 0.0])
        self.assertTrue(np.all(surplus >= 0.0))
        self.assertTrue(np.all(surplus <= 12.0 + 1e-9))
        self.assertAlmostEqual(float(surplus.sum()), 30.0, places=6)
        # No earlier donor provider state for a folded head.
        head = self.load_head("fold_1")
        early = copy.deepcopy(self.validation_case("fold_1"))
        early["origin"] = "2024-01-01T12:00:00+00:00"
        info = head.model._resolve_ot_donor(early, "verified_regulation")
        self.assertFalse(info["observedSupport"])
        self.assertTrue(info["provenance"].get("originFallback") is False or
                        info["provenance"].get("status") in (
                            "no_earlier_ot_games_prior",
                            "no_verified_ot_donor",
                            "origin_context_unavailable_prior"))

    def test_determinism_and_shared_seeding(self):
        head = self.load_head("fold_1")
        descriptor = self.descriptors["fold_1"]
        first = mo.build_fold_exposure_fixtures(
            head, cases=self.cases, block_descriptor=descriptor,
            artifact_manifest=head.artifact_manifest, draw_count=8,
            fold_index=1)
        second = mo.build_fold_exposure_fixtures(
            head, cases=self.cases, block_descriptor=descriptor,
            artifact_manifest=head.artifact_manifest, draw_count=8,
            fold_index=1)
        self.assertEqual(mr.canonical_sha256(first), mr.canonical_sha256(second))
        self.assertEqual(
            json.dumps(mo._json_safe(first), sort_keys=True),
            json.dumps(mo._json_safe(second), sort_keys=True))
        # Repeated seeded predictions are byte-identical; changing seed changes.
        case = self.validation_case("fold_1")
        exp_a = head.predict_exposure(case, draw_count=128, seed=999)
        exp_b = head.predict_exposure(case, draw_count=128, seed=999)
        exp_c = head.predict_exposure(case, draw_count=128, seed=1000)
        self.assertEqual(mm._exposure_digest(exp_a), mm._exposure_digest(exp_b))
        self.assertNotEqual(mm._exposure_digest(exp_a),
                            mm._exposure_digest(exp_c))
        report = mm.validate_minutes_exposure(exp_a, expected_draw_count=128)
        self.assertTrue(report["physicalBoundsValid"])
        self.assertEqual(len(set(exp_a["scenarioIds"])), 128)
        self.assertTrue(all(
            sid == f"{exp_a['caseId']}::draw::{index:04d}"
            for index, sid in enumerate(exp_a["scenarioIds"])))
        # Thousands-scale draw invariants on the serialized fold artifact.
        big = head.predict_exposure(case, draw_count=1200, seed=4242)
        mm.validate_minutes_exposure(big, expected_draw_count=1200)
        self.assertTrue(all(
            0.0 < r <= 48.0 + 1e-9
            for r in big["regulationMinutes"]))
        self.assertTrue(all(
            o + 1e-9 >= max(g - 48.0, 0.0)
            for g, o in zip(big["gameMinutes"], big["overtimeMinutes"])))
        for profile, reg, ot in zip(big["periodProfiles"],
                                    big["regulationMinutes"],
                                    big["overtimeMinutes"]):
            self.assertTrue(all(0.0 <= x <= 12.0 + 1e-9
                                for x in profile[:4]))
            self.assertAlmostEqual(sum(profile[:4]), reg, places=6)
            self.assertAlmostEqual(profile[4], ot, places=9)


class LoaderVerifyAndStatusTest(_OOFBase):
    def test_load_read_only_and_version_rejections(self):
        entry = self.built["manifest"]["folds"]["fold_1"]
        artifact_dir = self.root / entry["artifactDir"]
        before = {path.name: path.read_bytes()
                  for path in artifact_dir.iterdir()}
        head = mo.load_minutes_fold_artifact(
            artifact_dir, allow_synthetic_fixture=True)
        self.assertTrue(head.synthetic_only)
        self.assertEqual(head.fold, 1)
        self.assertEqual(head.candidateId, mm.CANDIDATE_ID)
        self.assertEqual(head.candidateVersion,
                         entry["candidateVersion"])
        self.assertEqual(head.training_cutoff, entry["trainingCutoff"])
        case = self.validation_case("fold_1")
        first = head.predict(case, draw_count=16, seed=5)
        second = head.predict(case, draw_count=16, seed=5)
        self.assertEqual(first["minutesDraws"], second["minutesDraws"])
        self.assertEqual(first["exposure"], second["exposure"])
        after = {path.name: path.read_bytes()
                 for path in artifact_dir.iterdir()}
        self.assertEqual(before, after)
        # Production default rejects synthetic fixture artifacts.
        with self.assertRaises(mo.MinutesOOFVersionError):
            mo.load_minutes_fold_artifact(artifact_dir)
        with self.assertRaises(mo.MinutesOOFVersionError):
            mo.load_minutes_fold_artifact(
                artifact_dir, allow_synthetic_fixture=True, fold=2)

        def copy_and_rehash(tmp_name, mutate):
            target = Path(tmp_name)
            shutil.copytree(artifact_dir, target)
            manifest_path = target / "artifact_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            payload_path = target / "payload.json"
            payload = json.loads(payload_path.read_text())
            mutate(manifest, payload)
            if payload != json.loads(payload_path.read_text()):
                payload_bytes = json.dumps(
                    payload, indent=2, sort_keys=True) + "\n"
                payload_path.write_text(payload_bytes, encoding="utf-8")
                manifest["files"]["payload.json"] = mo._sha256_file(
                    payload_path)
            unsigned = {key: value for key, value in manifest.items()
                        if key != "manifestSha256"}
            manifest["manifestSha256"] = replay.canonical_sha256(unsigned)
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            return target

        with tempfile.TemporaryDirectory(prefix="a09a-tamper-") as tmp:
            tampered = Path(tmp) / "payload_tamper"
            shutil.copytree(artifact_dir, tampered)
            (tampered / "payload.json").write_text('{"tampered": true}')
            with self.assertRaises(ValueError):
                mo.load_minutes_fold_artifact(
                    tampered, allow_synthetic_fixture=True)
            bad_kind = copy_and_rehash(
                Path(tmp) / "kind",
                lambda m, p: m.__setitem__("artifactKind", "other") or
                p.__setitem__("artifactKind", "other"))
            with self.assertRaises(mo.MinutesOOFVersionError):
                mo.load_minutes_fold_artifact(
                    bad_kind, allow_synthetic_fixture=True)
            bad_version = copy_and_rehash(
                Path(tmp) / "version",
                lambda m, p: m.__setitem__(
                    "minutesOOFArtifactVersion", "future-version") or
                p.__setitem__("minutesOOFArtifactVersion", "future-version"))
            with self.assertRaises(mo.MinutesOOFVersionError):
                mo.load_minutes_fold_artifact(
                    bad_version, allow_synthetic_fixture=True)
            bad_exposure = copy_and_rehash(
                Path(tmp) / "exposure",
                lambda m, p: m.__setitem__(
                    "exposureContractVersion", "bad-exposure") or
                p.__setitem__("exposureContractVersion", "bad-exposure"))
            with self.assertRaises(mo.MinutesOOFVersionError):
                mo.load_minutes_fold_artifact(
                    bad_exposure, allow_synthetic_fixture=True)
            bad_cutoff = copy_and_rehash(
                Path(tmp) / "cutoff",
                lambda m, p: m["fitManifest"].__setitem__(
                    "artifactCutoffs", {"component": "2025-12-31"}))
            with self.assertRaises((ValueError, mo.MinutesOOFVersionError)):
                mo.load_minutes_fold_artifact(
                    bad_cutoff, allow_synthetic_fixture=True)
            legacy = copy_and_rehash(
                Path(tmp) / "legacy",
                lambda m, p: m.__setitem__(
                    "artifactContractVersion",
                    mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]))
            with self.assertRaises((ValueError, mo.MinutesOOFVersionError)):
                mo.load_minutes_fold_artifact(
                    legacy, allow_synthetic_fixture=True)
        # Loading validates evaluated-outcome disjointness.
        fold_fit = head.fit_manifest
        training_oid = fold_fit["trainingOutcomeIds"][0]
        with self.assertRaises(ValueError):
            mo.load_minutes_fold_artifact(
                artifact_dir, allow_synthetic_fixture=True,
                origin=self.validation_case("fold_1")["origin"],
                evaluated_outcome_ids=[training_oid])
        # Bundle verify passes and detects tampering/real-requirement.
        report = mo.verify_minutes_oof_bundle(self.root)
        self.assertTrue(report["valid"])
        self.assertEqual(report["fittedCount"], 3)
        self.assertEqual(report["fixtureCount"], 3)
        self.assertGreater(report["exposuresValidated"], 30)
        with self.assertRaises(mo.MinutesOOFVersionError):
            mo.verify_minutes_oof_bundle(self.root, require_real=True)
        copy_root = Path(self.root.parent) / "tampered_bundle"
        if copy_root.exists():
            shutil.rmtree(copy_root)
        shutil.copytree(self.root, copy_root)
        try:
            target = copy_root / "fixtures" / "fold_1_exposures.json"
            payload = json.loads(target.read_text())
            payload["scenarioCount"] = payload["scenarioCount"] + 1
            target.write_text(json.dumps(payload, indent=2, sort_keys=True))
            with self.assertRaises(mo.MinutesOOFVersionError):
                mo.verify_minutes_oof_bundle(copy_root)
        finally:
            shutil.rmtree(copy_root, ignore_errors=True)

    def test_prediction_score_fallback_and_evidence_statuses(self):
        head = self.load_head("fold_1")
        case = self.validation_case("fold_1")
        usable = head.predict(case, draw_count=16, seed=11)
        self.assertEqual(usable["predictionStatus"], "usable")
        self.assertEqual(usable["predictionOutcome"]["status"], "usable")
        self.assertEqual(usable["predictionOutcome"]["usableDrawCount"], 16)
        self.assertEqual(usable["evidenceStatus"]["status"],
                         "point_in_time_valid")
        self.assertEqual(usable["evidenceStatus"]["fold"], 1)
        self.assertTrue(usable["syntheticOnly"])
        self.assertEqual(usable["minutesValidation"]["valid"], True)
        self.assertTrue(mm.validate_minutes_output(
            usable, case, expected_draw_count=16)["valid"])
        self.assertTrue(usable["minutesDraws"]["gameMinutes"])
        self.assertEqual(len(usable["minutesDraws"]["gameMinutes"]), 16)
        # Fallback output (all-missing features).
        missing = copy.deepcopy(case)
        missing["features"] = [None] * len(missing.get("features") or [])
        missing["missingness"] = [1] * len(missing.get("features") or [])
        fallback = head.predict(missing, draw_count=16, seed=11)
        self.assertEqual(fallback["predictionStatus"], "fallback")
        self.assertEqual(fallback["predictionOutcome"]["status"], "fallback")
        self.assertEqual(fallback["coverage"]["status"], "fallback")
        self.assertIsNotNone(
            fallback["predictionOutcome"]["fallbackMetadata"])
        self.assertEqual(fallback["predictionOutcome"]
                         ["fallbackMetadata"]["usableDrawCount"], 16)
        self.assertTrue(fallback["minutesValidation"]["valid"])
        # Excluded output due to stale origin.
        stale = copy.deepcopy(case)
        stale["origin"] = "2025-12-01T12:00:00+00:00"
        stale["caseId"] = stale["origin"] + "|stale"
        excluded = head.predict(stale, draw_count=16, seed=11)
        self.assertEqual(excluded["predictionStatus"], "excluded")
        self.assertEqual(excluded["predictionOutcome"]["status"], "excluded")
        self.assertEqual(excluded["predictionOutcome"]["usableDrawCount"], 0)
        self.assertIsNone(excluded["minutesDraws"])
        self.assertIsNone(excluded["exposure"])
        self.assertEqual(excluded["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertTrue(head.validate_output(
            excluded, stale, expected_draw_count=16)["valid"])
        # Official status override stays outside played exposure sampling.
        override = copy.deepcopy(case)
        override["coverage"] = {**dict(override.get("coverage") or {}),
                                "statusOverride": True}
        override["knownStatus"] = {"reported": True, "category": "out",
                                   "override": True, "raw": "Out"}
        with self.assertRaises(mm.StatusOverrideError):
            head.predict_exposure(override, draw_count=8, seed=1)
        with self.assertRaises(mm.StatusOverrideError):
            head.predict(override, draw_count=8, seed=1)


class CliIntegrationTest(_OOFBase):
    def test_cli_help_fit_verify_and_export(self):
        help_result = _run_cli("ml", "--help")
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("minutes-oof-fit", "minutes-oof-export-fixtures",
                        "minutes-oof-verify",
                        "minutes-oof-build-synthetic-fixture"):
            self.assertIn(command, help_result.stdout)
        with tempfile.TemporaryDirectory(prefix="a09a-cli-") as tmp:
            tmp = Path(tmp)
            dataset_dir = tmp / "dataset"
            mf.write_feature_dataset(
                dataset_dir, self.cases, self.outcomes,
                manifest=self.manifest)
            manifest_path = tmp / "corrected_manifest.json"
            manifest_path.write_text(
                json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            out_root = tmp / "fit_bundle"
            fit_result = _run_cli(
                "ml", "minutes-oof-fit",
                "--input", str(dataset_dir),
                "--manifest", str(manifest_path),
                "--artifact-root", str(out_root),
                "--folds", "1", "--synthetic-fixture",
                "--fixture-draw-count", "4",
                "--execution-timestamp", mo.OOF_FIXTURE_TIMESTAMP,
                "--minimum-rows", "1",
                "--tuning-max-iter", "6",
                "--tuning-configs", "3:2",
                "--tuning-quantiles", "0.5",
                "--output", str(tmp / "fit_summary.json"))
            self.assertEqual(fit_result.returncode, 0, fit_result.stderr)
            fit = json.loads(fit_result.stdout)
            self.assertEqual(fit["fittedCount"], 1)
            self.assertTrue(fit["syntheticOnly"])
            self.assertTrue((out_root / "minutes-oof-manifest.json").exists())
            self.assertTrue((out_root / "SHA256SUMS").exists())
            self.assertTrue((out_root / "fixtures" /
                             "fold_1_exposures.json").exists())
            verify_result = _run_cli(
                "ml", "minutes-oof-verify",
                "--artifact-root", str(out_root))
            self.assertEqual(verify_result.returncode, 0, verify_result.stderr)
            verify = json.loads(verify_result.stdout)
            self.assertTrue(verify["valid"])
            self.assertEqual(verify["fittedCount"], 1)
            refused = _run_cli(
                "ml", "minutes-oof-verify",
                "--artifact-root", str(out_root), "--require-real")
            self.assertNotEqual(refused.returncode, 0)
            # Re-export fixtures from the existing bundle through CLI.
            export_result = _run_cli(
                "ml", "minutes-oof-export-fixtures",
                "--artifact-root", str(out_root),
                "--input", str(dataset_dir),
                "--manifest", str(manifest_path),
                "--folds", "1", "--fixture-draw-count", "4",
                "--allow-synthetic-fixture")
            self.assertEqual(export_result.returncode, 0, export_result.stderr)
            exported = json.loads(export_result.stdout)
            self.assertEqual(exported["status"], "fixtures_exported")
            self.assertEqual(len(exported["updated"]), 1)
            self.assertEqual(
                exported["updated"][0]["fixtureSha256"],
                fit["folds"]["fold_1"]["fixtureSha256"])
            verify_again = _run_cli(
                "ml", "minutes-oof-verify",
                "--artifact-root", str(out_root))
            self.assertEqual(verify_again.returncode, 0, verify_again.stderr)
            # Synthetic fixture builder CLI emits clearly labeled bundle.
            synth_root = tmp / "synth_bundle"
            synth_result = _run_cli(
                "ml", "minutes-oof-build-synthetic-fixture",
                "--output", str(synth_root),
                "--folds", "1", "--include-splits", "",
                "--fixture-draw-count", "4",
                "--tuning-max-iter", "6",
                "--tuning-configs", "3:2",
                "--tuning-quantiles", "0.5")
            self.assertEqual(synth_result.returncode, 0, synth_result.stderr)
            synth = json.loads(synth_result.stdout)
            self.assertTrue(synth["syntheticOnly"])
            self.assertEqual(synth["fittedCount"], 1)
            self.assertTrue((synth_root / "README.md").exists())
            synth_verify = _run_cli(
                "ml", "minutes-oof-verify",
                "--artifact-root", str(synth_root))
            self.assertEqual(synth_verify.returncode, 0,
                             synth_verify.stderr)
            self.assertTrue(json.loads(synth_verify.stdout)["syntheticOnly"])


if __name__ == "__main__":
    unittest.main()
