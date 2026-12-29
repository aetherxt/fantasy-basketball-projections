"""Regression tests for ml components a09d."""
from __future__ import annotations

from datetime import date
from datetime import timedelta
from pathlib import Path
import copy
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from . import ml_components as mc
from . import ml_components_a09d as a09d
from . import ml_components_real as mcr
from . import ml_features as mf
from . import ml_minutes as mm
from . import ml_minutes_oof as mo
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import ml_shooting as ms
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl


# Ml components a09d

FIXED_TS = "2026-12-22T13:27:41+00:00"
FIXED_EXEC = "2026-12-22T13:27:41+00:00"


def _fold_defs(manifest):
    return {item["blockId"]: item for item in manifest["blockDefinitions"]}


class A09dFixtureBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="a09d-test-"))
        cls.bundle_root = cls._tmp / "synthetic_matched_bundle"
        cls.bundle_summary = a09d.build_synthetic_matched_head_bundle(
            cls.bundle_root, draw_count=8, minutes_draw_count=8,
            execution_timestamp=FIXED_EXEC, generated_at_utc=FIXED_TS,
            overwrite=True, fast=True,
            tuning_configs=((15, 40),), minimum_rows=1)
        cls.dataset = mf.read_feature_dataset(cls.bundle_root / "dataset")
        cls.corrected_manifest = json.loads(
            (cls.bundle_root / "corrected_manifest.json").read_text())
        cls.common_manifest = a09d.build_common_case_manifest(
            cls.dataset["cases"],
            corrected_manifest=cls.corrected_manifest,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc=FIXED_TS, seed=20261220)
        cls.fold_bundle = a09d.load_a09d_fold_heads(
            cls.bundle_root / "minutes", cls.bundle_root / "shooting",
            cls.bundle_root / "counts", allow_synthetic_fixture=True,
            require_authoritative=False)
        cls.cases_by_id = {str(case["caseId"]): case
                           for case in cls.dataset["cases"]}
        cls.manifest_by_id = {str(case["caseId"]): case
                              for case in cls.common_manifest["cases"]}
        cls.outcomes = cls.dataset["outcomes"]
        cls.block_defs = _fold_defs(cls.common_manifest)
        cls.scoring = a09d._normalize_scoring_configs()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def _compose(self, *, blocks=None, arm_ids=None, draw_count=8,
                 min_oof_rows=30, fold_bundle=None, common_manifest=None,
                 auto_comparator=False, outcomes=None, cases=None):
        return a09d.run_a09d_composition(
            cases if cases is not None else self.dataset["cases"],
            outcomes if outcomes is not None else self.outcomes,
            fold_bundle=fold_bundle or self.fold_bundle,
            common_manifest=common_manifest or self.common_manifest,
            blocks=blocks, arm_ids=arm_ids, draw_count=draw_count,
            auto_synthetic_comparator=auto_comparator,
            allow_synthetic_fixture=True, min_oof_rows=min_oof_rows,
            min_donor_rows=12, shrinkage=0.5, eig_floor=1e-6,
            generated_at_utc=FIXED_TS, execution_timestamp=FIXED_EXEC)

    def _fold_setup(self, block_id="fold_1", arm_ids=("independent_heads__combined",)):
        entry = self.fold_bundle["blocks"][block_id]
        block_def = self.block_defs[block_id]
        pool, donor_id = a09d.build_fold_donor_pool(
            self.outcomes, block_entry=entry, block_definition=block_def)
        baseline, baseline_id = a09d.fit_fold_baseline_exposure_provider(
            self.dataset["cases"], self.outcomes, block_entry=entry,
            block_definition=block_def)
        candidates, summary = a09d.build_a09d_fold_candidates(
            entry, donor_pool=pool, donor_identity=donor_id,
            baseline_exposure_provider=baseline,
            baseline_exposure_identity=baseline_id,
            arm_ids=list(arm_ids), min_oof_rows=30, min_donor_rows=12)
        return entry, block_def, pool, donor_id, baseline, baseline_id, candidates, summary

    def _fold1_case(self, lead_offset=1):
        for rec in self.common_manifest["cases"]:
            if rec["primaryBlock"] == "fold_1" and \
                    str(rec.get("originLeadOffsetDays")) == str(lead_offset):
                return rec
        raise AssertionError("no fold_1 case found")


class CommonCaseManifestTests(A09dFixtureBase):
    def test_common_manifest_predeclared_sampling_shared_blocks(self):
        manifest = self.common_manifest
        verified = a09d.verify_common_case_manifest(manifest)
        self.assertTrue(verified["valid"])
        block_ids = [item["blockId"] for item in manifest["blockDefinitions"]]
        self.assertEqual(block_ids, [
            "fold_1", "fold_2", "fold_3", "fold_4", "fold_5", "fold_6",
            "split_development"])
        self.assertFalse(manifest["selectionUsesOutcomes"])
        self.assertFalse(manifest["stale1268IntersectionUsed"])
        self.assertFalse(manifest["pastSeventeenWeekTask7CohortUsed"])
        self.assertTrue(manifest["predeclaredBeforeOutcomes"])
        self.assertEqual(manifest["cohort"]["selectedCaseCount"], 204)
        self.assertEqual(manifest["cohort"]["selectedDistinctOutcomeCount"], 68)
        self.assertGreaterEqual(manifest["cohort"]["representedWeekCount"], 8)
        self.assertGreater(
            sum(1 for block in manifest["blockDefinitions"]
                if block.get("developmentExtensionWindow")), 0)
        # A07/A08/A09 shared seam: folds 1-4 + development extension present.
        for fold in ("fold_1", "fold_2", "fold_3", "fold_4"):
            block = next(item for item in manifest["blockDefinitions"]
                         if item["blockId"] == fold)
            self.assertTrue(block["earlierFitFoldEligible"])
            self.assertGreater(block["fullEligibleCaseCount"], 0)
        dev = next(item for item in manifest["blockDefinitions"]
                   if item["blockId"] == "split_development")
        self.assertGreater(dev["fullEligibleCaseCount"], 0)
        # No outcomes/actuals in manifest case records.
        for case in manifest["cases"]:
            for forbidden in ("boxScore", "actual", "actualScore", "playedVerified"):
                self.assertNotIn(forbidden, case)
        # Deterministic and input-order independent.
        again = a09d.build_common_case_manifest(
            list(reversed(self.dataset["cases"])),
            corrected_manifest=self.corrected_manifest,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc=FIXED_TS, seed=20261220)
        self.assertEqual(again["manifestSha256"], manifest["manifestSha256"])
        # Bounded deterministic date/role stratified sample.
        bounded = a09d.build_common_case_manifest(
            self.dataset["cases"], corrected_manifest=self.corrected_manifest,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc=FIXED_TS, seed=20261220,
            max_dates_per_block=2, max_cases_per_date_role=1,
            max_cases_per_block=8)
        self.assertTrue(bounded["samplingRule"]["bounded"])
        for block in bounded["blockDefinitions"]:
            self.assertLessEqual(block["selectedCaseCount"], 8)
            self.assertLessEqual(len(block["selectedDates"]), 2)
        bounded_again = a09d.build_common_case_manifest(
            self.dataset["cases"], corrected_manifest=self.corrected_manifest,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc=FIXED_TS, seed=20261220,
            max_dates_per_block=2, max_cases_per_date_role=1,
            max_cases_per_block=8)
        self.assertEqual(bounded["manifestSha256"],
                         bounded_again["manifestSha256"])
        # Tamper rejection.
        tampered = copy.deepcopy(manifest)
        tampered["cases"][0]["targetDate"] = "2099-01-01"
        with self.assertRaises(a09d.A09DError):
            a09d.verify_common_case_manifest(tampered)
        # Outcome leakage/injection rejection.
        leaky = copy.deepcopy(manifest)
        leaky["cases"][0]["actualScore"] = 10.0
        leaky["manifestSha256"] = a09d._canonical_sha256(
            {k: v for k, v in leaky.items() if k != "manifestSha256"})
        with self.assertRaises(a09d.A09DError):
            a09d.verify_common_case_manifest(leaky)


class AdapterAndLoaderTests(A09dFixtureBase):
    def test_fold_artifact_loader_authority_and_fold_membership(self):
        # Default/reject synthetic as authoritative.
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.load_a09d_fold_heads(
                self.bundle_root / "minutes", self.bundle_root / "shooting",
                self.bundle_root / "counts", allow_synthetic_fixture=False)
        self.assertEqual(ctx.exception.code, "synthetic_artifact_rejected")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.load_a09d_fold_heads(
                self.bundle_root / "minutes", self.bundle_root / "shooting",
                self.bundle_root / "counts", allow_synthetic_fixture=True,
                require_authoritative=True)
        self.assertEqual(ctx.exception.code, "synthetic_artifact_rejected")
        # Fold membership/cutoff validation.
        for fold in ("fold_1", "fold_2", "fold_3", "fold_4", "fold_5", "fold_6"):
            entry = self.fold_bundle["blocks"][fold]
            self.assertTrue(entry["available"])
            result = a09d.validate_fold_head_membership(
                entry, block_definition=self.block_defs[fold],
                cases=self.dataset["cases"], outcomes=self.outcomes)
            self.assertTrue(result["valid"])
            for kind, check in result["headChecks"].items():
                self.assertTrue(check["cutoffStrictlyBeforeValidationWindow"])
                self.assertTrue(check["cutoffStrictlyBeforeEarliestOrigin"])
                self.assertTrue(check["evaluatedOutcomeDisjoint"])
                self.assertEqual(check["validationOutcomeOverlapCount"], 0)
                self.assertEqual(len(check["fitManifestSha256"]), 64)
        # Missing split_development artifacts are preserved as missing, not
        # substituted from a later fold.
        dev = self.fold_bundle["blocks"]["split_development"]
        self.assertFalse(dev["available"])
        self.assertIn("shooting", dev["missing"])
        self.assertIn("counts", dev["missing"])
        # Case outside fold validation window rejected.
        fold1 = self.fold_bundle["blocks"]["fold_1"]
        other_case = next(case for case in self.dataset["cases"]
                          if case["targetDate"][:10] == "2026-03-05")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_case_fold_evidence(
                other_case, fold1, self.block_defs["fold_1"])
        self.assertEqual(ctx.exception.code, "fold_window_violation")
        # Evaluated outcome present in training membership rejected.
        training_id = (fold1["heads"]["minutes"].fit_manifest[
            "trainingOutcomeIds"][0])
        training_outcome = self.outcomes[training_id]
        leaked_case = copy.deepcopy(self._fold1_case())
        leaked_case["outcomeId"] = training_id
        case_full = copy.deepcopy(self.cases_by_id[leaked_case["caseId"]])
        case_full["outcomeId"] = training_id
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_case_fold_evidence(
                case_full, fold1, self.block_defs["fold_1"])
        self.assertEqual(ctx.exception.code, "evaluated_outcome_in_training")
        # Tamper artifact payload rejected.
        tamper_root = self._tmp / "tamper_bundle"
        if tamper_root.exists():
            shutil.rmtree(tamper_root)
        shutil.copytree(self.bundle_root, tamper_root)
        payload_path = tamper_root / "shooting" / "fold_1" / "payload.json"
        payload_path.write_text(
            payload_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaises(a09d.A09DEvidenceError):
            a09d.load_a09d_fold_heads(
                tamper_root / "minutes", tamper_root / "shooting",
                tamper_root / "counts", allow_synthetic_fixture=True)
        # Wrong fold request rejected at dependency loader.
        with self.assertRaises(Exception):
            mo.load_minutes_fold_artifact(
                self.bundle_root / "minutes" / "artifacts" / "fold_1",
                allow_synthetic_fixture=True, fold=2)

    def test_adapters_exposure_validation_alignment_and_identities(self):
        fold1 = self.fold_bundle["blocks"]["fold_1"]
        minutes = fold1["heads"]["minutes"]
        shooting = fold1["heads"]["shooting"]
        counts = fold1["heads"]["counts"]
        case_rec = self._fold1_case()
        case = copy.deepcopy(self.cases_by_id[case_rec["caseId"]])
        seed = int(case_rec["seed"])
        exposure = minutes.predict_exposure(case, draw_count=8, seed=seed)
        report = mm.validate_minutes_exposure(exposure, expected_draw_count=8)
        self.assertTrue(report["valid"])
        self.assertEqual(exposure["contractVersion"], mr.EXPOSURE_CONTRACT_VERSION)
        shooting_fragment = shooting.predict_fragment(
            case, exposure, draw_count=8, seed=seed,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        counts_fragment = counts.predict_fragment(
            case, exposure, draw_count=8, seed=seed,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        sf = shooting_fragment["shooting"]
        cf = counts_fragment["counts"]
        self.assertEqual({field: len(values) for field, values in sf.items()},
                         {field: 8 for field in mc.SHOOTING_REQUIRED})
        self.assertEqual({field: len(values) for field, values in cf.items()},
                         {field: 8 for field in mc.COUNT_FIELDS})
        points = 2 * sf["fgm"] + sf["fg3m"] + sf["ftm"]
        self.assertEqual(int(points[0]), int(2 * sf["fgm"][0]
                                             + sf["fg3m"][0] + sf["ftm"][0]))
        for field in mc.COUNT_FIELDS:
            self.assertTrue(np.all(cf[field] >= 0))
            self.assertTrue(np.issubdtype(cf[field].dtype, np.integer))
        # Shared exposure validation seam rejects impossible profiles.
        bad = copy.deepcopy(exposure)
        bad["regulationMinutes"][0] = 49.0
        bad["gameMinutes"][0] = 49.0
        bad["overtimeMinutes"][0] = 0.0
        with self.assertRaises(Exception):
            a09d.mcr_validate_exposure(bad, case, label="test_bad")
        # Rejection happens before downstream head model call.
        class _SpyHead:
            def __init__(self):
                self.calls = 0
            def predict(self, *args, **kwargs):
                self.calls += 1
                raise AssertionError("should not be called")
        spy = _SpyHead()
        spy_adapter = a09d.A09dShootingAdapter(
            spy, block_id="fold_1", fold=1)
        with self.assertRaises(Exception):
            spy_adapter.predict_fragment(
                case, bad, draw_count=8, seed=seed,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        self.assertEqual(spy.calls, 0)
        # Exposure seed must match the shared prediction seed.
        class _SeedMismatchHead:
            def predict_exposure(self, case, draw_count=8, seed=None, **kwargs):
                bad_exposure = copy.deepcopy(exposure)
                bad_exposure["seed"] = int(seed) + 1
                return bad_exposure
        with self.assertRaises(a09d.A09DEvidenceError):
            a09d.A09dMinutesAdapter(
                _SeedMismatchHead(), block_id="fold_1", fold=1
            ).predict_exposure(case, draw_count=8, seed=seed)
        with self.assertRaises(ValueError):
            a09d.mcr_validate_exposure(
                exposure, case, label="seed_mismatch", draw_count=8,
                seed=seed + 1)


class CompositionAndDependenceTests(A09dFixtureBase):
    def test_composition_arms_whole_line_coherence_and_scoring(self):
        result = self._compose(blocks=["fold_1"], draw_count=8)
        self.assertEqual(set(result["arms"]), set(a09d.PREDECLARED_ARM_IDS))
        self.assertIsNone(result["armSelection"]["selectedArm"])
        self.assertFalse(result["armSelection"]["selectionPerformed"])
        self.assertFalse(result["armSelection"]["selectionUsesValidationOutcomes"])
        statuses = {}
        for arm_id, arm in result["arms"].items():
            counts = {}
            for record in arm["records"]:
                counts[record["status"]] = counts.get(record["status"], 0) + 1
                self.assertEqual(record["armId"], arm_id)
                self.assertTrue(record["cutoffValidation"]["valid"])
                for kind in ("minutes", "shooting", "counts"):
                    evidence = record["cutoffValidation"]["headEvidence"][kind]
                    self.assertTrue(evidence["cutoffStrictlyBeforeOrigin"])
                    self.assertTrue(evidence["evaluatedOutcomeDisjoint"])
                identities = record["artifactIdentities"]
                self.assertEqual(
                    len(identities["candidateFitManifestSha256"]), 64)
                for kind in ("minutes", "shooting", "counts"):
                    self.assertEqual(
                        len(identities["headFitManifestSha256"][kind]), 64)
                    self.assertEqual(
                        len(identities["headArtifactManifestSha256"][kind]), 64)
                if record["status"] == "excluded":
                    self.assertIsNone(record["_raw"])
                    self.assertIsNone(record["distribution"])
                    self.assertTrue(record["noDrawsEmitted"])
                    continue
                raw = record["_raw"]
                resolved = sl.resolve_box_arrays(
                    {field: raw["box"][field] for field in mc.BOX_FIELDS},
                    context="test composition box")
                fields = resolved["fields"]
                minutes = sl.validate_minutes_array(
                    raw["minutes"], label="test minutes", length=8,
                    allow_zero=True)
                self.assertTrue(np.array_equal(
                    fields["pts"],
                    2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]))
                self.assertTrue(np.all(fields["oreb"] + fields["dreb"] >= 0))
                primary = np.asarray(sl.score_box_arrays(
                    fields, result["scoringConfigurations"]["primary"]["weights"],
                    minutes=minutes), dtype=float)
                alternate = np.asarray(sl.score_box_arrays(
                    fields, result["scoringConfigurations"]["alternate"]["weights"],
                    minutes=minutes), dtype=float)
                minute_scores = np.asarray(sl.score_box_arrays(
                    fields,
                    result["scoringConfigurations"]["minute_weighted"]["weights"],
                    minutes=minutes), dtype=float)
                self.assertTrue(np.allclose(primary, raw["scorePrimary"], atol=1e-9))
                self.assertTrue(np.allclose(alternate, raw["scoreAlternate"], atol=1e-9))
                self.assertTrue(np.allclose(
                    minute_scores, raw["scoreMinuteWeighted"], atol=1e-9))
                self.assertNotEqual(
                    result["scoringConfigurations"]["primary"]["scoringVersion"],
                    result["scoringConfigurations"]["alternate"]["scoringVersion"])
                dist = record["distribution"]
                self.assertEqual(dist["drawCount"], 8)
                self.assertIn("primary", dist["score"])
                self.assertIn("alternate", dist["score"])
                self.assertIn("reb", dist["stats"])
                self.assertIn("minutes", dist)
            statuses[arm_id] = counts
            self.assertTrue(all(k in ("usable", "fallback") for k in counts))
        # Fold 1 OOF residual dependence cannot exist and retains independent.
        for record in result["arms"][
                "residual_dependence__oof_residual_rank__combined"]["records"]:
            dep = record["dependence"]
            if record["status"] != "excluded":
                self.assertFalse(dep["available"])
                self.assertFalse(dep["applied"])
                self.assertEqual(dep["reason"], "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
                self.assertTrue(dep["independentReferenceRetained"])
        # Donor-rank coverage is unavailable on the tiny synthetic fixture and
        # records an explicit reason instead of fabricating dependence.
        for record in result["arms"][
                "residual_dependence__donor_rank__combined"]["records"]:
            if record["status"] != "excluded":
                self.assertFalse(record["dependence"]["available"])
                self.assertTrue(record["dependence"]["reason"])

    def test_no_later_outcome_access_and_strictly_earlier_donors(self):
        fold2 = self.fold_bundle["blocks"]["fold_2"]
        _, _, pool, donor_id, _, _, _, _ = self._fold_setup("fold_2")
        self.assertFalse(donor_id["sameFoldValidationOutcomesUsed"])
        self.assertFalse(donor_id["validationOutcomeExposure"])
        self.assertGreater(donor_id["donorCount"], 0)
        training_ids = set()
        for kind in ("minutes", "shooting", "counts"):
            training_ids.update((fold2["heads"][kind].fit_manifest or {}).get(
                "trainingOutcomeIds") or [])
        self.assertEqual(
            donor_id["donorOutcomeIdsSha256"],
            a09d._canonical_sha256(sorted(set(
                str(item) for item in
                ((fold2["heads"]["minutes"].fit_manifest or {}).get(
                    "trainingOutcomeIds") or [])))))
        fold2_block_def = self.block_defs["fold_2"]
        validation_outcomes = {
            case["outcomeId"] for case in self.dataset["cases"]
            if fold2_block_def["validationStart"] <= case["targetDate"][:10]
            <= fold2_block_def["validationEnd"]}
        # Donor availability strict: no fold-2 validation outcome, strictly
        # earlier than case origin/target.
        case_rec = next(rec for rec in self.common_manifest["cases"]
                        if rec["primaryBlock"] == "fold_2"
                        and str(rec.get("originLeadOffsetDays")) == "1")
        case = copy.deepcopy(self.cases_by_id[case_rec["caseId"]])
        view = pool.eligible_for(case)
        self.assertGreater(len(view), 0)
        for donor in view:
            donor_outcome_id = str(donor.get("donorId", "")).split(":", 1)[-1]
            # donorId contains donorId:outcomeId pattern in some fixtures; match
            # by game/player/date identity against validation outcomes instead.
            donor_day = str(donor.get("targetDate") or "")[:10]
            self.assertLess(donor_day, str(case["origin"])[:10])
            self.assertLess(donor_day, str(case["targetDate"])[:10])
            known = donor.get("revisionKnownFrom")
            if known not in (None, ""):
                self.assertLess(replay.parse_timestamp(known),
                                replay.parse_timestamp(case["origin"]))
        # Compose fold_1 with original outcomes and with later fold outcomes
        # mutated: earlier predictions must be identical.
        original = self._compose(blocks=["fold_1"], arm_ids=[
            "independent_heads__combined", "independent_heads__shooting_only"],
            draw_count=6)
        mutated_outcomes = copy.deepcopy(self.outcomes)
        for outcome_id, outcome in mutated_outcomes.items():
            day = str(outcome.get("targetDate") or "")[:10]
            if day >= "2026-01-29":
                outcome["boxScore"] = {
                    "pts": 99, "fgm": 40, "fga": 45, "fg3m": 6,
                    "fg3a": 12, "ftm": 7, "fta": 8, "oreb": 5, "dreb": 9,
                    "ast": 8, "stl": 4, "blk": 3, "tov": 6, "pf": 4,
                    "tf": 0, "ff": 0}
                outcome["minutes"] = 39.0
        repeated = self._compose(blocks=["fold_1"], arm_ids=[
            "independent_heads__combined", "independent_heads__shooting_only"],
            draw_count=6, outcomes=mutated_outcomes)
        for arm_id in original["arms"]:
            for left, right in zip(original["arms"][arm_id]["records"],
                                   repeated["arms"][arm_id]["records"]):
                self.assertEqual(left["status"], right["status"])
                if left["status"] != "excluded":
                    self.assertTrue(np.array_equal(
                        left["_raw"]["scorePrimary"],
                        right["_raw"]["scorePrimary"]))
                    self.assertTrue(np.array_equal(
                        left["_raw"]["box"]["pts"], right["_raw"]["box"]["pts"]))
        # Prior residual rows builder leakage guards: fold 2 rows use only
        # fold 1 predictions/actuals known before fold 2 earliest origin.
        fold1_result = original["arms"]["independent_heads__combined"]["records"]
        preds = {}
        for record in fold1_result:
            if record["status"] in ("usable", "fallback"):
                preds[str(record["caseId"])] = {
                    **record,
                    "box": record["_raw"]["box"],
                    "minutes": record["_raw"]["minutes"],
                    "outOfFold": True,
                    "fold": 1,
                    "blockId": "fold_1",
                    "artifactManifestSha256": (
                        record["artifactIdentities"]["headArtifactManifestSha256"]),
                }
        fold2_cases = [record for record in
                       (self.common_manifest["cases"]) if record["primaryBlock"] == "fold_2"]
        earliest = min(replay.parse_timestamp(
            replay.canonical_origin(rec["origin"])) for rec in fold2_cases)
        rows, identity = a09d.build_earlier_oof_residual_rows(
            preds, self.cases_by_id, self.outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=earliest.isoformat())
        self.assertGreater(len(rows), 0)
        self.assertTrue(all(row["outOfFold"] is True for row in rows))
        self.assertTrue(all(row["fold"] == 1 for row in rows))
        self.assertTrue(all(row["revisionKnownFrom"] is None or
                            replay.parse_timestamp(row["revisionKnownFrom"])
                            < earliest for row in rows))
        self.assertTrue(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertEqual(set(identity["sourceFoldCounts"]), {"1"})
        # Later/current fold predictions are excluded by the builder.
        later_pred = copy.deepcopy(next(iter(preds.values())))
        later_pred["fold"] = 2
        later_pred["outOfFold"] = True
        preds["later-case"] = later_pred
        rows_with_later, identity_later = a09d.build_earlier_oof_residual_rows(
            preds, self.cases_by_id, self.outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=earliest.isoformat())
        self.assertEqual(len(rows_with_later), len(rows))
        self.assertGreater(
            identity_later["excludedCounts"].get("current_or_later_fold_excluded", 0), 0)
        # Actual known after current fold origin is excluded.
        late_outcomes = copy.deepcopy(self.outcomes)
        fold1_outcome_ids = {row["outcomeId"] for row in rows}
        for outcome_id in fold1_outcome_ids:
            late_outcomes[outcome_id]["revisionKnownFrom"] = (
                "2026-06-01T12:00:00+00:00")
        late_rows, late_identity = a09d.build_earlier_oof_residual_rows(
            preds, self.cases_by_id, late_outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=earliest.isoformat())
        self.assertEqual(len(late_rows), 0)
        self.assertGreater(
            late_identity["excludedCounts"].get(
                "actual_not_known_before_current_fold_origin", 0), 0)

    def test_dependence_prior_rows_applied_only_when_strictly_earlier(self):
        result = self._compose(
            blocks=["fold_1", "fold_2"],
            arm_ids=["independent_heads__combined",
                     "residual_dependence__oof_residual_rank__combined"],
            draw_count=6, min_oof_rows=4)
        oof_arm = result["arms"][
            "residual_dependence__oof_residual_rank__combined"]
        fold1_records = [record for record in oof_arm["records"]
                         if record["primaryBlock"] == "fold_1"]
        fold2_records = [record for record in oof_arm["records"]
                         if record["primaryBlock"] == "fold_2"]
        for record in fold1_records:
            self.assertFalse(record["dependence"]["available"])
            self.assertEqual(record["dependence"]["reason"],
                             "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
            self.assertTrue(record["dependence"]["independentReferenceRetained"])
        for record in fold2_records:
            if record["status"] == "excluded":
                continue
            self.assertTrue(record["dependence"]["available"])
            self.assertTrue(record["dependence"]["applied"])
            self.assertEqual(record["dependence"]["estimate"]["rowCount"], 8)
            self.assertLess(
                record["dependence"]["estimate"]["maxTargetDateUsed"],
                "2026-01-29")
        prior = result["dependencePriorResidualRows"]["fold_2"]
        self.assertEqual(prior["identity"]["rowCount"], 8)
        self.assertEqual(prior["identity"]["sourceFoldCounts"], {"1": 8})
        self.assertTrue(all(row["outOfFold"] is True
                            for row in prior["rows"]))
        self.assertTrue(all(row["fold"] == 1 for row in prior["rows"]))
        # Default min_oof_rows=30 retains independent reference with a reason.
        strict = self._compose(
            blocks=["fold_2"],
            arm_ids=["independent_heads__combined",
                     "residual_dependence__oof_residual_rank__combined"],
            draw_count=6, min_oof_rows=30)
        for record in strict["arms"][
                "residual_dependence__oof_residual_rank__combined"]["records"]:
            if record["status"] == "excluded":
                continue
            self.assertFalse(record["dependence"]["available"])
            self.assertEqual(record["dependence"]["reason"],
                             "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
            self.assertTrue(record["dependence"]["independentReferenceRetained"])
            # Independent reference still has full usable draws.
            self.assertIsNotNone(record["_raw"])

    def test_official_status_override_and_empirical_donor_fallback_coherence(self):
        entry, block_def, pool, donor_id, baseline, baseline_id, _, _ = (
            self._fold_setup())
        case_rec = copy.deepcopy(self._fold1_case())
        case_full = copy.deepcopy(self.cases_by_id[case_rec["caseId"]])
        case_rec["knownStatus"]["override"] = True
        case_rec["coverage"]["statusOverride"] = True
        case_full["knownStatus"] = {**case_full.get("knownStatus", {}),
                                    "override": True, "category": "out"}
        case_full["coverage"] = {**case_full.get("coverage", {}),
                                 "statusOverride": True}
        candidates, _ = a09d.build_a09d_fold_candidates(
            entry, donor_pool=pool, donor_identity=donor_id,
            baseline_exposure_provider=baseline,
            baseline_exposure_identity=baseline_id,
            arm_ids=["independent_heads__combined"], min_oof_rows=30)
        override_record = a09d._predict_case_arm(
            "independent_heads__combined",
            a09d.ARM_BY_ID["independent_heads__combined"], case_rec,
            case_full, block_entry=entry, block_definition=block_def,
            candidate=candidates["independent_heads__combined"],
            draw_count=6, seed=int(case_rec["seed"]), scoring_configs=self.scoring,
            thresholds=a09d.DEFAULT_THRESHOLDS,
            fit_manifest_sha_by_head=entry.get("fitManifestSha256s"),
            donor_identity=donor_id, baseline_identity=baseline_id)
        self.assertEqual(override_record["status"], "official_status_zero")
        self.assertEqual(override_record["contractStatus"],
                         mpc.STATUS_OFFICIAL_ZERO)
        self.assertTrue(override_record["overrideApplied"])
        raw = override_record["_raw"]
        for field in mc.BOX_FIELDS:
            self.assertTrue(np.all(raw["box"][field] == 0))
        self.assertTrue(np.all(raw["minutes"] == 0))
        self.assertTrue(np.all(raw["scorePrimary"] == 0))
        self.assertEqual(a09d._status_code_for_record(
            override_record["status"]), 3)
        # Empirical-donor fallback: a missing shooting head in combined mode
        # falls back explicitly (never fabricates a hidden usable line).
        fallback_candidate = mc.ComponentsCandidate(
            minutes_head=entry["heads"]["minutes"],
            shooting_head=None, counts_head=entry["heads"]["counts"],
            baseline_exposure_provider=baseline, donors=pool,
            arm="independent_heads", ablation="combined",
            dependence_mode="donor_rank", fallback_mode="empirical_donor",
            candidate_id="a09d-test-fallback", candidate_version="test-1",
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND,
            training_cutoff=entry["maxHeadCutoff"],
            source_versions={"a09dBlockId": "fold_1"})
        fallback_candidate.fit_manifest = fallback_candidate._build_fit_manifest(
            training_outcome_ids=entry["trainingOutcomeIds"],
            outcome_date_range={"from": "2025-11-05", "to": "2025-12-17"},
            execution_timestamp=entry.get("fitExecutionTimestamp"))
        fallback_rec = a09d._predict_case_arm(
            "independent_heads__combined",
            a09d.ARM_BY_ID["independent_heads__combined"],
            self._fold1_case(), copy.deepcopy(self.cases_by_id[
                self._fold1_case()["caseId"]]),
            block_entry=entry, block_definition=block_def,
            candidate=fallback_candidate, draw_count=6,
            seed=int(self._fold1_case()["seed"]), scoring_configs=self.scoring,
            thresholds=a09d.DEFAULT_THRESHOLDS,
            fit_manifest_sha_by_head=entry.get("fitManifestSha256s"),
            donor_identity=donor_id, baseline_identity=baseline_id)
        self.assertEqual(fallback_rec["status"], "fallback")
        self.assertIn("fallback", fallback_rec["contractStatus"])
        self.assertIsInstance(fallback_rec["fallbackMetadata"], dict)
        self.assertTrue(fallback_rec["fallbackReason"])
        self.assertEqual(a09d._status_code_for_record(fallback_rec["status"]), 1)
        self.assertIsNotNone(fallback_rec["distribution"])


class ExportAndMetricsTests(A09dFixtureBase):
    def _build_export(self, directory, *, blocks=("fold_1", "fold_2", "fold_5",
                                                  "split_development"),
                      arms=None, draw_count=8, min_oof_rows=4):
        result = self._compose(
            blocks=list(blocks), arm_ids=arms, draw_count=draw_count,
            min_oof_rows=min_oof_rows, auto_comparator=True)
        exported = a09d.export_a09d_result(
            result, directory, outcomes=self.outcomes, overwrite=True,
            generated_at_utc=FIXED_TS)
        return result, exported

    def test_export_pipeline_verify_a10_evidence_and_both_scoring_schemes(self):
        export_dir = self._tmp / "export_main"
        if export_dir.exists():
            shutil.rmtree(export_dir)
        # Bounded deterministic date/role sample predeclared before outcomes
        # (same builder/contract as the full broad common manifest).
        export_manifest = a09d.build_common_case_manifest(
            self.dataset["cases"], corrected_manifest=self.corrected_manifest,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc=FIXED_TS, seed=20261220,
            max_dates_per_block=2, max_cases_per_date_role=1,
            max_cases_per_block=4)
        self.assertTrue(export_manifest["samplingRule"]["bounded"])
        result = self._compose(
            blocks=None, draw_count=8, min_oof_rows=4,
            common_manifest=export_manifest, auto_comparator=True)
        exported = a09d.export_a09d_result(
            result, export_dir, outcomes=self.outcomes, overwrite=True,
            generated_at_utc=FIXED_TS)
        expected_cases = export_manifest["cohort"]["selectedCaseCount"]
        excluded_expected = sum(
            1 for case in export_manifest["cases"]
            if case["primaryBlock"] == "split_development")
        usable_expected = expected_cases - excluded_expected
        self.assertGreater(usable_expected, 0)
        self.assertGreater(excluded_expected, 0)
        self.assertEqual(exported["caseCount"], expected_cases)
        self.assertEqual(exported["arms"], sorted(a09d.PREDECLARED_ARM_IDS))
        self.assertEqual(exported["comparatorClassification"],
                         "fixture_stub_non_production")
        self.assertTrue(exported["syntheticOnly"])
        self.assertFalse(exported["authoritative"])
        report = a09d.verify_a09d_export(export_dir)
        self.assertTrue(report["valid"])
        self.assertTrue(report["checks"]["canonicalCaseIdentity"])
        self.assertTrue(report["checks"]["minuteAlignedRescorePrimaryAlternate"])
        self.assertTrue(report["checks"]["pointsReboundShootingIdentities"])
        self.assertTrue(report["checks"]["scoringFallbackCoherence"])
        self.assertTrue(report["checks"]["fitArtifactIdentityAndCutoffValidation"])
        self.assertTrue(report["checks"]["predeclaredArmsNoValidationSelection"])
        self.assertFalse(report["comparator"]["productionComparator"])
        self.assertTrue(report["comparator"]["fixtureStub"])
        self.assertEqual(report["comparator"]["classification"],
                         "fixture_stub_non_production")
        self.assertIsNotNone(report["baselineComparator"])
        self.assertEqual(report["baselineComparator"]["checkedScoredCases"],
                         expected_cases)
        # Top-level manifest fields.
        manifest = json.loads((export_dir / "export_manifest.json").read_text())
        self.assertEqual(manifest["exportVersion"], a09d.A09D_EXPORT_VERSION)
        self.assertEqual(manifest["armSelection"]["selectedArm"], None)
        self.assertFalse(manifest["armSelection"]["selectionUsesValidationOutcomes"])
        self.assertFalse(manifest["defaultForecastChanged"])
        self.assertEqual(manifest["activationStatus"], "inactive_experimental")
        self.assertIn("synthetic_fixture_only_not_real_oof_evidence",
                      manifest["blockers"])
        self.assertIn(
            "released_comparator_is_synthetic_fixture_stub_not_production",
            manifest["blockers"])
        self.assertIn("expectedRealCommands", manifest)
        self.assertTrue(manifest["expectedRealCommands"])
        self.assertEqual(manifest["commonCaseManifest"]["manifestSha256"],
                         export_manifest["manifestSha256"])
        self.assertEqual(manifest["cohortSummary"]["exportedCases"],
                         expected_cases)
        self.assertFalse(manifest["cohortSummary"]["stale1268IntersectionUsed"])
        self.assertGreaterEqual(
            len(manifest["cohortSummary"]["missingReasons"]), 1)
        self.assertIn("missing_shooting_fold_artifact",
                      manifest["blockCoverage"]["split_development"][
                          "membershipValidation"]["missing"].get("shooting", ""))
        self.assertIn("missing_counts_fold_artifact",
                      manifest["blockCoverage"]["split_development"][
                          "membershipValidation"]["missing"].get("counts", ""))
        self.assertTrue(manifest["cutoffValidation"]["allFitCutoffsBeforeOrigins"])
        self.assertEqual(manifest["cutoffValidation"][
            "evaluatedOutcomeOverlapCount"], 0)
        # Per arm manifests/records.
        for arm_id in exported["arms"]:
            arm_dir = export_dir / "arms" / arm_id
            arm_manifest = json.loads((arm_dir / "arm_manifest.json").read_text())
            self.assertEqual(arm_manifest["armId"], arm_id)
            self.assertEqual(arm_manifest["commonCaseManifestSha256"],
                             export_manifest["manifestSha256"])
            self.assertEqual(arm_manifest["caseCount"], expected_cases)
            self.assertEqual(arm_manifest["statusCounts"].get("excluded", 0),
                             excluded_expected)
            arm_usable = (arm_manifest["statusCounts"].get("usable", 0)
                          + arm_manifest["statusCounts"].get("fallback", 0))
            self.assertEqual(arm_usable, usable_expected)
            self.assertTrue(arm_manifest["rescoreVerification"][
                "independentRescoreFromExportedArrays"])
            self.assertLessEqual(
                arm_manifest["rescoreVerification"][
                    "primaryRescoreMaxAbsDiff"], 1e-9)
            self.assertLessEqual(
                arm_manifest["rescoreVerification"][
                    "minuteWeightedRescoreMaxAbsDiff"], 1e-9)
            for kind in ("minutes", "shooting", "counts"):
                identity = arm_manifest["artifactIdentities"]["heads"]["fold_1"][
                    kind]
                self.assertEqual(len(identity["fitManifestSha256"]), 64)
                self.assertEqual(len(identity["canonicalArtifactManifestSha256"]), 64)
                self.assertIn("synthetic", identity["evidenceKind"])
            self.assertIn("donorSources", arm_manifest["artifactIdentities"])
            self.assertIn("dependencePriorResidualRows",
                          arm_manifest["artifactIdentities"])
            self.assertIn("scoringConfigurations",
                          arm_manifest["artifactIdentities"])
            metrics = arm_manifest["metrics"]
            for label in ("primary", "alternate", "minute_weighted"):
                self.assertIn(label, metrics)
                entry = metrics[label]
                self.assertNotEqual(entry["scoringVersion"], "")
                self.assertIn("coverage", entry)
                self.assertIn("arm", entry)
                self.assertIn("perStatMetrics", entry["arm"])
                for stat in ("minutes", "pts", "reb", "fgm", "fga", "fg3m",
                             "fg3a", "ftm", "fta", "oreb", "dreb", "ast",
                             "stl", "blk", "tov", "pf", "tf", "ff"):
                    self.assertIn(stat, entry["arm"]["perStatMetrics"])
                self.assertGreater(
                    entry["pairedComparison"]["commonScoredCases"], 0)
                self.assertTrue(entry["pairedComparison"]["available"])
                self.assertIn("weightedMetricDifferences",
                              entry["pairedComparison"])
                self.assertIn("pairedBlockBootstrap",
                              entry["pairedComparison"])
            self.assertNotEqual(
                metrics["primary"]["scoringVersion"],
                metrics["alternate"]["scoringVersion"])
            # Per-case records & A10 materialization.
            loaded = a09d.load_a09d_arm_export(export_dir, arm_id)
            materialized = loaded["records"]
            self.assertEqual(len(materialized), expected_cases)
            excluded = [row for row in materialized if row["status"] == "excluded"]
            usable = [row for row in materialized
                      if row["status"] in ("usable", "fallback")]
            self.assertEqual(len(excluded), excluded_expected)
            self.assertEqual(len(usable), usable_expected)
            for row in excluded:
                self.assertTrue(row["noDrawsEmitted"])
                self.assertIsNone(row["boxScoreDraws"])
                self.assertTrue(row["reasonCode"])
                self.assertEqual(row["reasonCode"], "missing_fold_head_artifact")
                self.assertIn("missing", row["reason"])
            for row in usable:
                self.assertEqual(len(row["boxScoreDraws"]["pts"]), 8)
                self.assertEqual(len(row["minutesDraws"]), 8)
                self.assertEqual(len(row["scoreDraws"]), 8)
                self.assertIn("distribution", row)
                self.assertIn("primary", row["distribution"]["score"])
                self.assertIn("alternate", row["distribution"]["score"])
                self.assertEqual(row["cutoffValidation"]["valid"], True)
                self.assertTrue(row["artifactIdentities"][
                    "candidateFitManifestSha256"])
        # Both scoring schemes have distinct matched metrics.
        arm_manifest = json.loads(
            (export_dir / "arms" / "independent_heads__combined" /
             "arm_manifest.json").read_text())
        self.assertNotEqual(
            arm_manifest["metrics"]["primary"]["arm"]["metrics"]["crps"],
            arm_manifest["metrics"]["alternate"]["arm"]["metrics"]["crps"])
        # Deterministic repeated export.
        second_dir = self._tmp / "export_main_repeat"
        if second_dir.exists():
            shutil.rmtree(second_dir)
        a09d.export_a09d_result(
            result, second_dir, outcomes=self.outcomes, overwrite=True,
            generated_at_utc=FIXED_TS)
        self.assertEqual(
            (export_dir / "SHA256SUMS").read_text(),
            (second_dir / "SHA256SUMS").read_text())
        # Authoritative/production verification rejects synthetic fixture export.
        with self.assertRaises(a09d.A09DEvidenceError):
            a09d.verify_a09d_export(export_dir, require_authoritative=True)
        with self.assertRaises(a09d.A09DEvidenceError):
            a09d.verify_a09d_export(
                export_dir, require_production_comparator=True)
        # Tampered file detected by checksum verification.
        tampered_dir = self._tmp / "export_tampered"
        if tampered_dir.exists():
            shutil.rmtree(tampered_dir)
        shutil.copytree(export_dir, tampered_dir)
        target = tampered_dir / "arms" / "independent_heads__combined" / \
            "cases.jsonl.gz"
        target.write_bytes(target.read_bytes() + b"\n")
        with self.assertRaises(a09d.A09DError):
            a09d.verify_a09d_export(tampered_dir)
        # CLI verify works and rejects synthetic with --require-real.
        proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml", "a09d-verify",
             "--export-dir", str(export_dir)],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._subprocess_env(), timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["valid"])
        proc_real = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml", "a09d-verify",
             "--export-dir", str(export_dir), "--require-real"],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._subprocess_env(), timeout=120)
        self.assertNotEqual(proc_real.returncode, 0)

    def test_metrics_strict_tie_rule_and_component_stat_evidence(self):
        # Use a fold_1 combined record and actual outcome to test strict > tie.
        result = self._compose(blocks=["fold_1"],
                               arm_ids=["independent_heads__combined"],
                               draw_count=4)
        record = next(item for item in result["arms"][
            "independent_heads__combined"]["records"]
            if item["status"] == "usable")
        outcome = self.outcomes[record["outcomeId"]]
        actual_score = mf.score_outcome(outcome, mr.PRIMARY_WEIGHTS)
        self.assertIsNotNone(actual_score)
        # Draws: two exactly equal to threshold (ties do not beat) and two above
        # -> probability 0.5, outcome 0 -> Brier 0.25.
        scores = np.asarray([actual_score, actual_score,
                             actual_score + 1.0, actual_score + 1.0])
        tie_record = copy.deepcopy(record)
        tie_record["_rawScoreByConfig"] = {
            "primary": scores, "alternate": scores, "minute_weighted": scores}
        evaluation = a09d.evaluate_a09d_metrics(
            [tie_record], "independent_heads__combined", self.outcomes,
            thresholds=(float(actual_score),),
            scoring_configs={
                "primary": dict(mr.PRIMARY_WEIGHTS),
                "alternate": dict(mr.ALTERNATE_WEIGHTS),
                "minute_weighted": dict(mr.MINUTE_WEIGHTS)},
            baseline_entries={}, bootstrap_replicates=10,
            bootstrap_seed=20261220)
        for label in ("primary", "alternate", "minute_weighted"):
            self.assertAlmostEqual(
                evaluation[label]["arm"]["metrics"]["strictBeatBrier"], 0.25)
            self.assertEqual(
                evaluation[label]["strictBeatRule"],
                "FPTS > threshold (ties do not beat)")
        self.assertIn("pts", evaluation["primary"]["arm"]["perStatMetrics"])
        self.assertIn("reb", evaluation["primary"]["arm"]["perStatMetrics"])
        self.assertIn("minutes", evaluation["primary"]["arm"]["perStatMetrics"])
        self.assertTrue(evaluation["primary"]["pairedComparison"]["available"]
                        is False)
        self.assertEqual(
            evaluation["primary"]["pairedComparison"]["reason"],
            "no_released_comparator")

    def test_former_27_exposure_failures_rechecked_via_a05_fixture(self):
        fixture = json.loads((
            Path(__file__).resolve().parent / "fixtures" / "a16a" /
            "canonical_scoring_line_fixture.json").read_text(encoding="utf-8"))
        valid_exposures = fixture["exposureCases"]["valid"]
        self.assertTrue(valid_exposures)
        # Validate A16a/A05 fixture valid exposure payloads and reject invalid.
        for item in valid_exposures:
            payload = {
                "gameMinutes": list(item["gameMinutes"]),
                "regulationMinutes": list(item["regulationMinutes"]),
                "overtimeMinutes": list(item["overtimeMinutes"]),
                "periodProfiles": [
                    [profile["q1Minutes"], profile["q2Minutes"],
                     profile["q3Minutes"], profile["q4Minutes"],
                     profile["overtimeMinutes"]]
                    for profile in item["periodProfiles"]],
            }
            report = sl.validate_exposure_arrays(
                np.asarray(payload["gameMinutes"], dtype=float),
                np.asarray(payload["regulationMinutes"], dtype=float),
                np.asarray(payload["overtimeMinutes"], dtype=float),
                period_profiles=np.asarray(payload["periodProfiles"], dtype=float))
            self.assertTrue(isinstance(report, dict) and report)
            self.assertNotIn("error", report)
            self.assertNotIn("errors", report)
        # Build 27 deterministic A05-valid exposure templates (one late-game
        # stress profile per former-failure case) covering the old failure mode
        # (impossible quarter rescale on >48/tiny/zero-weight shapes).
        def _profile(reg, ot, shape=(0.25, 0.25, 0.25, 0.25)):
            reg_arr = np.asarray([reg], dtype=float)
            ot_arr = np.asarray([ot], dtype=float)
            quarters = mm.rescale_regulation_quarters_batch(
                reg_arr, list(shape))
            return {
                "regulation": float(reg_arr[0]),
                "overtime": float(ot_arr[0]),
                "game": float(reg_arr[0] + ot_arr[0]),
                "periods": [float(quarters[0, 0]), float(quarters[0, 1]),
                            float(quarters[0, 2]), float(quarters[0, 3]),
                            float(ot_arr[0])],
            }
        templates = [
            [_profile(32.5, 0.0), _profile(40.0, 0.0, (0.6, 0.0, 0.4, 0.0)),
             _profile(48.0, 0.0), _profile(45.0, 10.0, (0.2, 0.3, 0.2, 0.3)),
             _profile(48.0, 10.0), _profile(0.5, 0.0),
             _profile(0.001, 0.0), _profile(28.0, 5.0)],
            [_profile(24.0, 0.0, (0.6, 0.0, 0.4, 0.0)), _profile(48.0, 0.0),
             _profile(43.0, 10.0), _profile(38.0, 5.0),
             _profile(12.0, 0.0), _profile(0.001, 0.0),
             _profile(20.0, 0.0, (0.0, 0.5, 0.5, 0.0)), _profile(36.0, 0.0)],
            [_profile(48.0, 0.0), _profile(40.0, 0.0),
             _profile(44.0, 8.0), _profile(30.0, 0.0),
             _profile(18.0, 0.0), _profile(49.0 - 5.0, 5.0),
             _profile(35.0, 0.0, (0.1, 0.2, 0.3, 0.4)),
             _profile(27.0, 0.0)],
        ]
        fold1 = self.fold_bundle["blocks"]["fold_1"]
        fold2 = self.fold_bundle["blocks"]["fold_2"]
        block_defs = self.block_defs
        pool1, donor_id1 = a09d.build_fold_donor_pool(
            self.outcomes, block_entry=fold1,
            block_definition=block_defs["fold_1"])
        pool2, donor_id2 = a09d.build_fold_donor_pool(
            self.outcomes, block_entry=fold2,
            block_definition=block_defs["fold_2"])
        # Pick 27 predeclared cases across fold_1/fold_2 (24 + 3).
        fold1_cases = [rec for rec in self.common_manifest["cases"]
                       if rec["primaryBlock"] == "fold_1"]
        fold2_cases = [rec for rec in self.common_manifest["cases"]
                       if rec["primaryBlock"] == "fold_2"][:3]
        selected = (fold1_cases + fold2_cases)[:27]
        self.assertEqual(len(selected), 27)

        # Precompute one A05-valid exposure per selected case and serve them
        # from a single provider per block (no per-case candidate rebuild).
        exposures_by_case = {}
        for index, case_rec in enumerate(selected):
            template = templates[index % len(templates)]
            n = 8
            template_n = [template[i % len(template)] for i in range(n)]
            exposure = {
                "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
                "fixtureVersion": "a05-former27-recheck-synthetic-1",
                "caseId": case_rec["caseId"],
                "outcomeId": case_rec["outcomeId"],
                "playerId": case_rec["playerId"],
                "gameId": case_rec["gameId"],
                "origin": case_rec["origin"],
                "seed": int(case_rec["seed"]),
                "drawCount": n,
                "gameMinutes": [item["game"] for item in template_n],
                "regulationMinutes": [item["regulation"] for item in template_n],
                "overtimeMinutes": [item["overtime"] for item in template_n],
                "periodProfiles": [item["periods"] for item in template_n],
                "scenarioIds": [f"{case_rec['caseId']}::draw::{i:04d}"
                                for i in range(n)],
                "fallbackFlags": [False] * n,
                "sourceFlags": ["a05_fixture_recheck_valid_profile"] * n,
                "rng": {
                    "algorithm": "numpy.random.Generator(PCG64)",
                    "deterministic": True,
                    "seed": int(case_rec["seed"]),
                    "stream": "a05-former27-recheck-synthetic-1",
                },
                "provenance": {
                    "source": "a05_fixture_recheck_synthetic_only",
                    "fixtureVersion": "a05-former27-recheck-synthetic-1",
                    "fallbackUsed": False,
                    "rngSequence": ["a05_fixture_recheck"],
                },
            }
            report = mm.validate_minutes_exposure(
                exposure, expected_draw_count=n,
                expected_identity={
                    "caseId": case_rec["caseId"],
                    "outcomeId": case_rec["outcomeId"],
                    "playerId": case_rec["playerId"],
                    "gameId": case_rec["gameId"],
                    "origin": case_rec["origin"]})
            self.assertTrue(report["valid"])
            exposures_by_case[case_rec["caseId"]] = exposure

        class _FixedA05ExposureProvider:
            def __init__(self, exposures):
                self.exposures = exposures
                self.calls = 0
            def predict_exposure(self, case, draw_count=8, seed=None, **kwargs):
                self.calls += 1
                return copy.deepcopy(self.exposures[case["caseId"]])
        fold1_provider = _FixedA05ExposureProvider({
            cid: exp for cid, exp in exposures_by_case.items()
            if self.manifest_by_id[cid]["primaryBlock"] == "fold_1"})
        fold2_provider = _FixedA05ExposureProvider({
            cid: exp for cid, exp in exposures_by_case.items()
            if self.manifest_by_id[cid]["primaryBlock"] == "fold_2"})
        fold1_candidates, _ = a09d.build_a09d_fold_candidates(
            fold1, donor_pool=pool1, donor_identity=donor_id1,
            baseline_exposure_provider=fold1_provider,
            baseline_exposure_identity={"available": True,
                                        "source": "a05_fixture_recheck"},
            arm_ids=["independent_heads__shooting_only",
                     "independent_heads__non_shooting_only"],
            min_oof_rows=30)
        fold2_candidates, _ = a09d.build_a09d_fold_candidates(
            fold2, donor_pool=pool2, donor_identity=donor_id2,
            baseline_exposure_provider=fold2_provider,
            baseline_exposure_identity={"available": True,
                                        "source": "a05_fixture_recheck"},
            arm_ids=["independent_heads__shooting_only",
                     "independent_heads__non_shooting_only"],
            min_oof_rows=30)
        checked = 0
        for case_rec in selected:
            block_id = case_rec["primaryBlock"]
            entry = fold1 if block_id == "fold_1" else fold2
            block_def = block_defs[block_id]
            donor_id = donor_id1 if block_id == "fold_1" else donor_id2
            candidates = (fold1_candidates if block_id == "fold_1"
                          else fold2_candidates)
            case_full = copy.deepcopy(self.cases_by_id[case_rec["caseId"]])
            for arm_id in ("independent_heads__shooting_only",
                           "independent_heads__non_shooting_only"):
                record = a09d._predict_case_arm(
                    arm_id, a09d.ARM_BY_ID[arm_id], case_rec, case_full,
                    block_entry=entry, block_definition=block_def,
                    candidate=candidates[arm_id], draw_count=8,
                    seed=int(case_rec["seed"]), scoring_configs=self.scoring,
                    thresholds=a09d.DEFAULT_THRESHOLDS,
                    fit_manifest_sha_by_head=entry.get("fitManifestSha256s"),
                    donor_identity=donor_id,
                    baseline_identity={"source": "a05_fixture_recheck"})
                self.assertIn(record["status"], ("usable", "fallback"),
                              msg=f"{case_rec['caseId']} {arm_id}: {record}")
                self.assertNotIn("unable to rescale",
                                 str(record.get("reason") or ""))
                self.assertNotIn("invalid_output",
                                 str(record.get("reason") or ""))
                raw = record["_raw"]
                resolved = sl.resolve_box_arrays(
                    {field: raw["box"][field] for field in mc.BOX_FIELDS},
                    context="a05 recheck box")
                self.assertTrue(np.array_equal(
                    resolved["fields"]["pts"],
                    2 * resolved["fields"]["fgm"]
                    + resolved["fields"]["fg3m"]
                    + resolved["fields"]["ftm"]))
                minutes = sl.validate_minutes_array(
                    raw["minutes"], label="a05 recheck minutes", length=8,
                    allow_zero=True)
                self.assertTrue(np.all(minutes > 0))
                self.assertTrue(np.all(np.isfinite(raw["scorePrimary"])))
                checked += 1
        self.assertEqual(checked, 27 * 2)
        # Also directly verify the A05 whole-game 49 fallback and direct 49
        # rejection (former rescue/truncation boundary).
        with self.assertRaises(ValueError):
            mm.rescale_regulation_quarters_batch([49.0], [0.25] * 4)
        trunc = _profile(48.0, 0.0)
        self.assertEqual(trunc["game"], 48.0)

    def test_cli_common_manifest_real_blockers_and_missing_fold_not_oof(self):
        out_manifest = self._tmp / "cli_common_manifest.json"
        proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "a09d-common-manifest", "--input",
             str(self.bundle_root / "dataset"), "--manifest",
             str(self.bundle_root / "corrected_manifest.json"), "--output",
             str(out_manifest), "--synthetic-fixture",
             "--generated-at-utc", FIXED_TS],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._subprocess_env(), timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertTrue(summary["syntheticOnly"])
        self.assertEqual(summary["selectedCaseCount"], 204)
        self.assertTrue(out_manifest.exists())
        written = json.loads(out_manifest.read_text())
        self.assertTrue(a09d.verify_common_case_manifest(written)["valid"])
        # Real blocker probe rejects synthetic roots as authoritative and
        # records exact blockers/expected commands.
        blocker_out = self._tmp / "blockers.json"
        proc_block = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "a09d-real-blockers",
             "--minutes-root", str(self.bundle_root / "minutes"),
             "--shooting-root", str(self.bundle_root / "shooting"),
             "--counts-root", str(self.bundle_root / "counts"),
             "--output", str(blocker_out)],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._subprocess_env(), timeout=120)
        self.assertEqual(proc_block.returncode, 0, proc_block.stderr)
        report = json.loads(proc_block.stdout)
        self.assertFalse(report["authoritativeClaim"])
        self.assertFalse(report["activationAllowed"])
        self.assertFalse(report["defaultForecastChanged"])
        self.assertTrue(any("synthetic" in item or "real_fold_head" in item
                            for item in report["blockers"]))
        self.assertTrue(report["expectedRealCommands"])
        # Missing fold shooting artifact is recorded as excluded/missing for
        # that fold only, never substituted from another fold or labeled OOF.
        partial_root = self._tmp / "missing_shooting"
        if partial_root.exists():
            shutil.rmtree(partial_root)
        partial_fold_bundle = a09d.load_a09d_fold_heads(
            self.bundle_root / "minutes", partial_root,
            self.bundle_root / "counts", blocks=["fold_1"],
            allow_synthetic_fixture=True, require_authoritative=False)
        self.assertFalse(partial_fold_bundle["blocks"]["fold_1"]["available"])
        self.assertIn("shooting", partial_fold_bundle["blocks"]["fold_1"]["missing"])
        with self.assertRaises(a09d.A09DEvidenceError):
            a09d.load_a09d_fold_heads(
                self.bundle_root / "minutes", partial_root,
                self.bundle_root / "counts", blocks=["fold_1"],
                allow_synthetic_fixture=True, strict=True)
        partial_result = self._compose(
            blocks=["fold_1"], arm_ids=["independent_heads__combined"],
            draw_count=4, fold_bundle=partial_fold_bundle)
        for record in partial_result["arms"][
                "independent_heads__combined"]["records"]:
            self.assertEqual(record["status"], "excluded")
            self.assertEqual(record["reasonCode"], "missing_fold_head_artifact")
            self.assertIsNone(record["_raw"])
            self.assertFalse(record["noDrawsEmitted"] is False)

    def test_cli_verify_detects_missing_export_directory(self):
        proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml", "a09d-verify",
             "--export-dir", str(self._tmp / "does_not_exist")],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._subprocess_env(), timeout=60)
        self.assertNotEqual(proc.returncode, 0)

    @staticmethod
    def _subprocess_env():
        import os
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS"):
            env.setdefault(key, "2")
        return env


# Ml components real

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
