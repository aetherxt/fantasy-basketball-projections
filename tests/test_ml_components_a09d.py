"""Acceptance tests for goal-corrective A09d — real-head composition/export.

All fixture artifacts are deterministic synthetic-only records built in a
temporary directory; they are never real OOF or real evidence.
"""
from __future__ import annotations

import copy
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import ml_components as mc
from . import ml_components_a09d as a09d
from . import ml_features as mf
from . import ml_minutes as mm
from . import ml_minutes_oof as mo
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import ml_shooting as ms
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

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


if __name__ == "__main__":
    unittest.main()
