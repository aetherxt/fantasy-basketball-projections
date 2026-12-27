"""C19b acceptance tests: canonical count-head training and prediction eligibility.

All fixtures/models here are synthetic structural contract fixtures. They are
explicitly diagnostic/non-authoritative and never real evidence, OOF proof,
fitted production models or activation approval.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np

from . import ml_components_a09d as a09d
from . import ml_counts as mc
from . import ml_counts_oof as mo
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay

ROOT = Path(__file__).resolve().parent.parent
FIXED_TIMESTAMP = "2026-12-22T00:00:00+00:00"
CUTOFF = "2025-12-20"
TINY_HGB_PARAMS = {"max_iter": 2, "min_samples_leaf": 2}
TINY_HGB_GRID = ({"max_leaf_nodes": 3, "min_samples_leaf": 2},)
TINY_SHAPE_GRID = (2.0, 10.0, math.inf)


def strict_loads(text):
    def reject(token):
        raise ValueError(f"non-finite JSON token: {token}")
    return json.loads(text, parse_constant=reject)


def run_cli(args, *, timeout=240):
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return subprocess.run(
        [sys.executable, "-m", "fantasy_projections", *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        timeout=timeout)


def _fold_spec(fold_number):
    for spec in mf.ROLLING_FOLDS:
        if int(spec["fold"]) == int(fold_number):
            return dict(spec)
    raise ValueError(f"unknown fold {fold_number}")


def _real_shaped_exposures(fixture):
    exposures = copy.deepcopy(fixture["exposureFixtures"])
    for exposure in exposures.values():
        n = int(exposure.get("drawCount", len(exposure["gameMinutes"])))
        exposure.pop("fixtureVersion", None)
        exposure["sourceFlags"] = ["shared_sampled_minutes"] * n
        if isinstance(exposure.get("rng"), dict):
            exposure["rng"]["stream"] = "a09a-shared-sampled-minutes-1"
        exposure["provenance"] = {
            "source": "shared_sampled_minutes_exposure",
            "contract": "shared-exposure-1",
            "note": "structural exposure probe",
        }
    return exposures


def _fit_tiny_model(fixture, *, fold_number=1, synthetic_only=True,
                    validation_mode="production", source_verifier=None,
                    require_authoritative=True, outcomes=None,
                    cases=None, exposure_fixtures="default"):
    plan = mo.build_fold_plan(
        cases if cases is not None else fixture["cases"],
        outcomes if outcomes is not None else fixture["outcomes"],
        revision_store=fixture["revisionStore"],
        folds=[_fold_spec(fold_number)],
        scoring_weights=mr.PRIMARY_WEIGHTS,
        require_authoritative=require_authoritative,
        execution_timestamp=FIXED_TIMESTAMP)
    return mo.fit_fold_count_head(
        fold_spec=plan["folds"][0],
        cases=cases if cases is not None else fixture["cases"],
        outcomes=outcomes if outcomes is not None else fixture["outcomes"],
        revision_store=fixture["revisionStore"],
        exposure_fixtures=(
            fixture["exposureFixtures"]
            if exposure_fixtures == "default" else exposure_fixtures),
        scoring_weights=mr.PRIMARY_WEIGHTS, seed=20261220,
        hgb_params=dict(TINY_HGB_PARAMS), hgb_grid=TINY_HGB_GRID,
        shape_grid=TINY_SHAPE_GRID, earlier_oof_folds=1,
        exposure_samples=4, synthetic_only=synthetic_only,
        require_authoritative=require_authoritative,
        validation_mode=validation_mode,
        source_verifier=source_verifier,
        execution_timestamp=FIXED_TIMESTAMP)


def _snapshot_and_cases(fixture, cutoff=CUTOFF):
    snapshot = mo.resolve_training_label_snapshot(
        fixture["outcomes"], cutoff=cutoff,
        revision_store=fixture["revisionStore"],
        scoring_weights=mr.PRIMARY_WEIGHTS,
        require_authoritative=True)
    training_case = next(
        case for case in fixture["cases"]
        if case["outcomeId"] in snapshot["outcomes"])
    return snapshot, training_case


def _select_case(fixture, snapshot, case, *, outcomes=None,
                 require_authoritative=True, diagnostic_fixture=False):
    return mo._select_training_rows(
        [case], outcomes if outcomes is not None else snapshot["outcomes"],
        snapshot, cutoff=CUTOFF, feature_columns=mf.FEATURE_COLUMNS,
        scoring_weights=mr.PRIMARY_WEIGHTS,
        require_authoritative=require_authoritative,
        require_input_provenance=True,
        diagnostic_fixture=diagnostic_fixture)


def _select_cases(fixture, snapshot, cases, *, outcomes=None,
                  require_authoritative=True, diagnostic_fixture=False):
    return mo._select_training_rows(
        cases, outcomes if outcomes is not None else snapshot["outcomes"],
        snapshot, cutoff=CUTOFF, feature_columns=mf.FEATURE_COLUMNS,
        scoring_weights=mr.PRIMARY_WEIGHTS,
        require_authoritative=require_authoritative,
        require_input_provenance=True,
        diagnostic_fixture=diagnostic_fixture)


def _missing_source_case(case, source="scoring"):
    mutated = copy.deepcopy(case)
    prov = copy.deepcopy(mutated["inputProvenance"])
    entries = [entry for entry in (prov.get("inputs") or [])
               if entry.get("source") != source]
    required = sorted(set(
        list(prov.get("requiredInputSources") or [])
        + [str(entry.get("source")) for entry in (prov.get("inputs") or [])]
        + [source]))
    try:
        rebuilt = mf.make_case_input_provenance(
            entries, origin=mutated["origin"],
            player_id=mutated["playerId"], game_id=mutated["gameId"],
            target_date=mutated["targetDate"],
            required_sources=required)
        rebuilt["requiredInputSources"] = required
    except TypeError:
        rebuilt = prov
    if not isinstance(rebuilt, dict) or not rebuilt.get("inputs"):
        rebuilt = prov
    rebuilt = copy.deepcopy(rebuilt)
    rebuilt["inputs"] = entries
    if isinstance(rebuilt.get("sources"), dict):
        rebuilt["sources"] = {
            key: value for key, value in rebuilt["sources"].items()
            if key != source}
    rebuilt["requiredInputSources"] = required
    mutated["inputProvenance"] = rebuilt
    return mutated


class CountCaseEligibilitySelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_fold_fixture(players_per_date=1)
        cls.snapshot, cls.training_case = _snapshot_and_cases(cls.fixture)

    def test_audit_reproduction_missing_universe_excluded_as_universe_invalid(self):
        # Audit reproduction: build_synthetic_fold_fixture(players_per_date=1),
        # earlier snapshot 2025-12-20, remove caseUniverse/coverage from one
        # selected row -> shared classifier case_universe_invalid and
        # real-policy selector excludes it with explicit reason.
        mutated = copy.deepcopy(self.training_case)
        mutated.pop("caseUniverse", None)
        mutated.pop("coverage", None)
        classifier = mr._classify_case_input(mutated)
        universe_validation = classifier.get("universeValidation") or {}
        self.assertIn(classifier["category"], (
            "case_universe_invalid", "input_provenance_invalid"))
        self.assertIn(universe_validation.get("status"), (
            "missing_case_universe", "case_universe_invalid"))
        self.assertIn("missing_case_universe",
                      " ".join(classifier.get("universeReasons") or []))
        rows, included, summary = _select_case(
            self.fixture, self.snapshot, mutated,
            outcomes=self.fixture["outcomes"],
            require_authoritative=True)
        self.assertEqual(rows, [])
        self.assertEqual(included, [])
        self.assertEqual(summary["includedCaseCount"], 0)
        self.assertGreater(
            summary["caseExclusionReasons"].get("case_universe_invalid", 0), 0)
        self.assertNotIn(mutated["caseId"],
                         {case["caseId"] for case in included})
        # Real-shaped authoritative selection still works for the intact case.
        rows_ok, included_ok, summary_ok = _select_case(
            self.fixture, self.snapshot, self.training_case)
        self.assertEqual(len(rows_ok), 1)
        self.assertEqual(summary_ok["includedAuthoritativeCaseCount"], 1)
        self.assertTrue(rows_ok[0]["authoritative"])
        self.assertFalse(rows_ok[0]["diagnosticOnly"])
        self.assertEqual(rows_ok[0]["caseAuthority"], "authoritative")
        self.assertTrue(summary_ok["allOutcomeWeightSumsOne"])

    def test_contradictory_flags_and_future_identity_rejected(self):
        # Contradictory origin-universe flags.
        contradictory = copy.deepcopy(self.training_case)
        contradictory["caseUniverse"] = dict(
            contradictory["caseUniverse"],
            forecastOpportunity=False,
            originMatchupCertified=False)
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, contradictory)
        self.assertEqual(rows, [])
        self.assertGreater(
            summary["caseExclusionReasons"].get("case_universe_invalid", 0), 0)
        # Future/wrong actual identity inside caseUniverse (canonical case ID
        # itself remains correct).
        future_identity = copy.deepcopy(self.training_case)
        future_identity["caseUniverse"] = dict(
            future_identity["caseUniverse"],
            gameId="0022699999", targetDate="2099-01-01")
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, future_identity)
        self.assertEqual(rows, [])
        self.assertGreater(
            summary["caseExclusionReasons"].get("case_universe_invalid", 0), 0)
        # Case/outcome canonical identity mismatch.
        wrong_case_id = copy.deepcopy(self.training_case)
        wrong_case_id["caseId"] = replay.case_id(
            wrong_case_id["origin"], wrong_case_id["targetDate"],
            wrong_case_id["playerId"], "0022699999")
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, wrong_case_id)
        self.assertEqual(rows, [])
        self.assertGreater(
            summary["caseExclusionReasons"].get("case_id_mismatch", 0), 0)
        wrong_outcome_id = copy.deepcopy(self.training_case)
        wrong_outcome_id["outcomeId"] = "2099-01-01|0022699999|bad"
        ok_identity, identity_reason = mo._canonical_case_valid(
            wrong_outcome_id)
        self.assertFalse(ok_identity)
        self.assertEqual(identity_reason, "outcome_id_mismatch")
        rows, _included, _summary = _select_case(
            self.fixture, self.snapshot, wrong_outcome_id)
        self.assertEqual(rows, [])
        # Prediction evidence rejects the same non-canonical outcome ID.
        # (selector cases are indexed by outcome membership and ignored when
        # the ID is not in the snapshot; canonical identity is asserted above)

    def test_wrong_feature_row_hash_and_missing_required_source_rejected(self):
        # Declared frozen feature row digest mismatch.
        wrong_hash = copy.deepcopy(self.training_case)
        wrong_hash["featureRowDigest"] = "0" * 64
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, wrong_hash)
        self.assertEqual(rows, [])
        self.assertGreater(summary["caseExclusionReasons"].get(
            "case_feature_row_hash_mismatch", 0), 0)
        # Mismatched featureRow record.
        wrong_row = copy.deepcopy(self.training_case)
        features = copy.deepcopy(wrong_row["features"])
        features[0] = float(features[0] or 0.0) + 1.0
        wrong_row["featureRow"] = {
            "features": features,
            "rowDigest": "f" * 64,
        }
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, wrong_row)
        self.assertEqual(rows, [])
        self.assertGreater(summary["caseExclusionReasons"].get(
            "case_feature_row_hash_mismatch", 0), 0)
        # Removed required source (scoring).
        missing_source = _missing_source_case(self.training_case, "scoring")
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, missing_source)
        self.assertEqual(rows, [])
        self.assertGreater(
            sum(summary["caseExclusionReasons"].get(reason, 0) for reason in (
                "missing_required_input_sources", "invalid_input_provenance",
                "non_authoritative_input")), 0)
        self.assertIn("missing_required_input_sources",
                      summary["caseExclusionReasons"])

    def test_synthetic_marker_and_diagnostic_fallback_separation(self):
        marked = copy.deepcopy(self.training_case)
        marked["syntheticOnly"] = True
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, marked,
            require_authoritative=True)
        self.assertEqual(rows, [])
        self.assertGreater(summary["caseExclusionReasons"].get(
            "synthetic_real_evidence_conflict", 0), 0)
        # Whole synthetic fixture outcome is rejected in strict authoritative
        # selection with explicit evidence marker reason.
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, self.training_case,
            outcomes=self.fixture["outcomes"],
            require_authoritative=True)
        self.assertEqual(rows, [])
        self.assertGreater(summary["outcomeExclusionReasons"].get(
            "synthetic_real_evidence_conflict", 0), 0)
        self.assertTrue(summary["fixtureMarkers"])
        # Explicit diagnostic fixture mode selects rows non-authoritatively.
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, marked,
            require_authoritative=True, diagnostic_fixture=True)
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["authoritative"])
        self.assertTrue(rows[0]["diagnosticOnly"])
        self.assertEqual(rows[0]["evidenceKind"], "synthetic_fixture")
        self.assertEqual(summary["includedAuthoritativeCaseCount"], 0)
        self.assertFalse(summary["authoritativeSelection"])
        # Diagnostic selection on authoritative-shaped real data also carries
        # no authority claim.
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, self.training_case,
            require_authoritative=False, diagnostic_fixture=True)
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["authoritative"])
        self.assertTrue(rows[0]["diagnosticOnly"])
        self.assertFalse(summary["authoritativeSelection"])
        self.assertTrue(summary["diagnosticFixtureMode"])

    def test_duplicate_origins_and_recomputed_outcome_weights(self):
        oid = self.training_case["outcomeId"]
        outcome_cases = [case for case in self.fixture["cases"]
                         if case["outcomeId"] == oid]
        self.assertGreater(len(outcome_cases), 1)
        rows, _included, summary = _select_cases(
            self.fixture, self.snapshot, outcome_cases)
        self.assertEqual(len(rows), len(outcome_cases))
        for row in rows:
            self.assertAlmostEqual(
                row["caseWeight"], 1.0 / float(len(outcome_cases)), places=12)
        self.assertAlmostEqual(
            sum(row["caseWeight"] for row in rows), 1.0, places=9)
        self.assertTrue(summary["allOutcomeWeightSumsOne"])
        self.assertEqual(summary["outcomeWeightSums"][oid], 1.0)
        # Duplicate repeated identical origin is excluded, not double counted.
        duplicated = list(outcome_cases) + [copy.deepcopy(outcome_cases[0])]
        rows2, _included2, summary2 = _select_cases(
            self.fixture, self.snapshot, duplicated)
        self.assertEqual(len(rows2), len(outcome_cases))
        self.assertEqual(summary2["duplicateCaseCount"], 1)
        self.assertEqual(summary2["caseExclusionReasons"].get(
            "duplicate_case_id", 0), 1)
        self.assertAlmostEqual(
            sum(row["caseWeight"] for row in rows2), 1.0, places=9)
        for row in rows2:
            self.assertAlmostEqual(
                row["caseWeight"], 1.0 / float(len(outcome_cases)), places=12)

    def test_snapshot_cutoff_and_non_authoritative_snapshot_fail_closed(self):
        # A snapshot built for a later cutoff cannot be used at an earlier fold
        # cutoff.
        later_snapshot = mo.resolve_training_label_snapshot(
            self.fixture["outcomes"], cutoff="2025-12-25",
            revision_store=self.fixture["revisionStore"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        with self.assertRaises(mo.CountOOFBlockerError) as ctx:
            mo._select_training_rows(
                [self.training_case], self.snapshot["outcomes"],
                later_snapshot, cutoff=CUTOFF,
                feature_columns=mf.FEATURE_COLUMNS,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                require_authoritative=True)
        self.assertEqual(ctx.exception.code,
                         "training_label_snapshot_cutoff_mismatch")
        # Explicit non-authoritative snapshot yields no authoritative rows.
        non_auth_snapshot = copy.deepcopy(self.snapshot)
        non_auth_snapshot["authoritative"] = False
        non_auth_snapshot["diagnosticOnly"] = True
        rows, _included, summary = _select_cases(
            self.fixture, non_auth_snapshot, [self.training_case])
        self.assertEqual(rows, [])
        self.assertGreater(summary["outcomeExclusionReasons"].get(
            "non_authoritative_training_label_snapshot", 0), 0)

    def test_scoring_scope_mismatch_rejected(self):
        case = copy.deepcopy(self.training_case)
        case["scoringVersion"] = "alternate-scoring"
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, case)
        self.assertEqual(rows, [])
        self.assertIn("scoring_version_mismatch",
                      summary["caseScopeReasons"])
        # Explicit mismatched source league scope field in provenance.
        scoped = copy.deepcopy(self.training_case)
        prov = copy.deepcopy(scoped["inputProvenance"])
        for entry in prov.get("inputs") or []:
            if entry.get("source") == "scoring":
                entry["leagueId"] = "other-league"
        scoped["inputProvenance"] = prov
        rows, _included, summary = _select_case(
            self.fixture, self.snapshot, scoped)
        self.assertEqual(rows, [])
        self.assertIn("source_scope_league_mismatch",
                      summary["caseScopeReasons"])


class CountPredictionEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_fold_fixture(players_per_date=2)
        cls.model = _fit_tiny_model(cls.fixture, fold_number=1)
        cls.validation_case = next(
            case for case in cls.fixture["cases"]
            if "2026-01-01" <= case["targetDate"] <= "2026-01-28")
        cls.exposure = cls.fixture["exposureFixtures"][
            cls.validation_case["caseId"]]

    def test_validate_prediction_evidence_diagnostic_fixture_and_binding(self):
        result = self.model._validate_prediction_evidence(self.validation_case)
        self.assertTrue(result["canonicalCaseId"])
        self.assertEqual(result["caseAuthority"], "authoritative")
        self.assertFalse(result["artifactAuthoritative"])
        self.assertFalse(result["artifactEvidenceKind"] !=
                         mo.SYNTHETIC_EVIDENCE_KIND)
        self.assertEqual(len(result["trainingBindingSha256"]), 64)
        self.assertTrue(result["caseEligibleAuthoritative"])
        self.assertIn("featureRowDigest", result)
        # Synthetic fixture artifact is diagnostic-only; require authoritative
        # load rejects with explicit evidence reason.
        with tempfile.TemporaryDirectory() as tmp:
            artifact_dir = Path(tmp) / "artifact"
            self.model.save_artifact(artifact_dir)
            loaded, _manifest = mo.load_fold_artifact(artifact_dir)
            self.assertFalse(loaded.artifact_authoritative)
            self.assertTrue(loaded.synthetic_only)
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mo.load_fold_artifact(artifact_dir,
                                      require_authoritative=True)
            self.assertEqual(ctx.exception.reason, "non_authoritative_fit")
        # Diagnostic fixture-marked case is allowed for the synthetic model but
        # every output remains non-authoritative; markers are returned.
        marked_case = copy.deepcopy(self.validation_case)
        marked_case["syntheticOnly"] = True
        result_marked = self.model._validate_prediction_evidence(marked_case)
        self.assertEqual(result_marked["caseEvidenceKind"],
                         "synthetic_fixture")
        self.assertTrue(any(
            "synthetic" in marker.casefold()
            for marker in result_marked["caseEvidenceMarkers"]))
        self.assertFalse(result_marked["artifactAuthoritative"])
        # A synthetic/fixture artifact forced to claim authority is rejected.
        forced = copy.deepcopy(self.model)
        forced.artifact_authoritative = True
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            forced._validate_prediction_evidence(self.validation_case)
        self.assertIn(ctx.exception.reason, (
            "synthetic_real_evidence_conflict", "non_authoritative_fit"))

    def test_validate_prediction_evidence_rejects_universe_identity_feature_source(self):
        # Correct canonical case ID/outcome ID but incorrect origin universe.
        bad_universe = copy.deepcopy(self.validation_case)
        bad_universe.pop("caseUniverse", None)
        bad_universe.pop("coverage", None)
        self.assertTrue(mo._canonical_case_valid(bad_universe)[0])
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            self.model._validate_prediction_evidence(bad_universe)
        self.assertEqual(ctx.exception.reason, "case_universe_invalid")
        out = self.model.predict_counts(
            bad_universe, self.exposure, seed=bad_universe["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(out.get("excluded"))
        self.assertEqual(out["reasonCode"], "case_universe_invalid")
        # Correct canonical IDs but contradictory universe flags.
        contradictory = copy.deepcopy(self.validation_case)
        contradictory["caseUniverse"] = dict(
            contradictory["caseUniverse"], forecastOpportunity=False)
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            self.model._validate_prediction_evidence(contradictory)
        self.assertEqual(ctx.exception.reason, "case_universe_invalid")
        # Wrong canonical identity IDs.
        wrong_case = copy.deepcopy(self.validation_case)
        wrong_case["caseId"] = replay.case_id(
            wrong_case["origin"], wrong_case["targetDate"],
            wrong_case["playerId"], "0022600000")
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            self.model._validate_prediction_evidence(wrong_case)
        self.assertEqual(ctx.exception.reason, "case_id_mismatch")
        wrong_outcome = copy.deepcopy(self.validation_case)
        wrong_outcome["outcomeId"] = "2026-01-01|0022699999|bad"
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            self.model._validate_prediction_evidence(wrong_outcome)
        self.assertEqual(ctx.exception.reason, "outcome_id_mismatch")
        # Wrong feature row/hash.
        wrong_hash = copy.deepcopy(self.validation_case)
        wrong_hash["featureRowDigest"] = "0" * 64
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            self.model._validate_prediction_evidence(wrong_hash)
        self.assertEqual(ctx.exception.reason,
                         "case_feature_row_hash_mismatch")
        # Missing required source.
        missing_source = _missing_source_case(
            self.validation_case, "scoring")
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            self.model._validate_prediction_evidence(missing_source)
        self.assertIn(ctx.exception.reason, (
            "missing_required_input_sources", "invalid_input_provenance",
            "non_authoritative_input", "invalid_evidence"))
        # Scoring version/scope mismatch.
        wrong_scoring = copy.deepcopy(self.validation_case)
        wrong_scoring["scoringVersion"] = "other-scoring"
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            self.model._validate_prediction_evidence(wrong_scoring)
        self.assertEqual(ctx.exception.reason, "scoring_version_mismatch")
        # Scoring provenance scope field mismatch.
        scoped = copy.deepcopy(self.validation_case)
        prov = copy.deepcopy(scoped["inputProvenance"])
        for entry in prov.get("inputs") or []:
            if entry.get("source") == "scoring":
                entry["leagueId"] = "other-league"
        scoped["inputProvenance"] = prov
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            self.model._validate_prediction_evidence(scoped)
        self.assertEqual(ctx.exception.reason,
                         "source_scope_league_mismatch")

    def test_prediction_training_membership_and_adapter_consumer(self):
        binding = self.model.fit_manifest["countHeadTrainingBinding"]
        training_case = next(
            case for case in self.fixture["cases"]
            if str(case["caseId"]) in binding["selectedCaseIds"])
        overlap_case = copy.deepcopy(self.validation_case)
        overlap_case["outcomeId"] = training_case["outcomeId"]
        overlap_exposure = copy.deepcopy(self.exposure)
        overlap_exposure["outcomeId"] = training_case["outcomeId"]
        out = self.model.predict_counts(
            overlap_case, overlap_exposure, seed=overlap_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(out.get("excluded"))
        self.assertEqual(out["reasonCode"], "fit_outcome_overlap")
        # Downstream A09d adapter consumes the same membership/universe contract.
        adapter = a09d.A09dCountsAdapter(
            self.model, block_id="fold_1", fold=1)
        fragment = adapter.predict_fragment(
            self.validation_case, self.exposure, draw_count=8,
            seed=self.validation_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertIn("counts", fragment)
        bad = copy.deepcopy(self.validation_case)
        bad["caseUniverse"] = dict(
            bad["caseUniverse"],
            targetIdentificationSource="historical_final_outcome_target",
            retrospectiveMatchedCohort=True,
            forecastOpportunity=False,
            diagnosticRetrospective=True,
            originIdentityCertified=False,
            originMatchupCertified=False,
            originKnownPlayerUniverse=False,
            originKnownGameUniverse=False,
            authoritativeTeamClaimEligible=False,
            authoritativeMatchupClaimEligible=False,
            authoritativeActivationEligible=False,
            cohort="diagnostic_retrospective_unknown_identity")
        bad["coverage"] = dict(
            bad.get("coverage") or {},
            caseUniverse=copy.deepcopy(bad["caseUniverse"]))
        with self.assertRaises(Exception) as ctx:
            adapter.predict_fragment(
                bad, self.exposure, draw_count=8,
                seed=bad["seed"], scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertIn("counts", str(ctx.exception).casefold())


class CountArtifactBindingAndCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_fold_fixture(players_per_date=2)
        cls.model = _fit_tiny_model(cls.fixture, fold_number=1)
        cls.tmp = tempfile.TemporaryDirectory(prefix="c19b-binding-")
        cls.artifact_dir = Path(cls.tmp.name) / "artifact"
        cls.model.save_artifact(cls.artifact_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _copy_artifact(self, name):
        target = Path(self.tmp.name) / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(self.artifact_dir, target)
        return target

    def _rewrite_artifact(self, path, *, payload_mutator=None,
                          manifest_mutator=None, sync_fit_manifest=False):
        payload_path = Path(path) / "payload.json"
        manifest_path = Path(path) / "artifact_manifest.json"
        payload = strict_loads(payload_path.read_text(encoding="utf-8"))
        if payload_mutator:
            payload_mutator(payload)
        payload_path.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")) + "\n", encoding="utf-8")
        manifest = strict_loads(manifest_path.read_text(encoding="utf-8"))
        import hashlib
        if sync_fit_manifest and isinstance(payload.get("fitManifest"), dict):
            manifest["fitManifest"] = copy.deepcopy(payload["fitManifest"])
        manifest["files"]["payload.json"] = hashlib.sha256(
            payload_path.read_bytes()).hexdigest()
        if manifest_mutator:
            manifest_mutator(manifest)
        unsigned = {key: value for key, value in manifest.items()
                    if key != "manifestSha256"}
        manifest["manifestSha256"] = mo.canonical_sha256(unsigned)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                       indent=2) + "\n", encoding="utf-8")

    def test_fit_manifest_binds_selected_cases_and_source_hashes(self):
        fit = self.model.fit_manifest
        binding = fit["countHeadTrainingBinding"]
        membership = self.model.training_metadata["foldMembership"]
        self.assertEqual(fit["countHeadTrainingBindingSha256"],
                         mo.canonical_sha256(binding))
        self.assertEqual(binding["selectedCaseIds"],
                         membership["includedCaseIds"])
        self.assertEqual(binding["selectedCaseIdsSha256"],
                         mo.canonical_sha256(binding["selectedCaseIds"]))
        self.assertEqual(binding["outcomeIds"], fit["trainingOutcomeIds"])
        self.assertEqual(binding["selectedCaseCount"],
                         len(binding["selectedCases"]))
        self.assertTrue(binding["allOutcomeWeightSumsOne"])
        self.assertFalse(binding["authoritative"])
        self.assertTrue(binding["diagnosticOnly"])
        self.assertTrue(binding["syntheticOnly"])
        self.assertEqual(binding["evidenceDispositionSha256"],
                         mo.canonical_sha256(binding["evidenceDisposition"]))
        cutoff_boundary = replay.parse_timestamp(
            replay.resolve_cutoff(binding["fitCutoff"])["boundary"])
        for entry in binding["selectedCases"]:
            for field in mo.C19B_REQUIRED_CASE_BINDING_FIELDS:
                self.assertTrue(entry.get(field), field)
            self.assertLess(
                replay.parse_timestamp(entry["origin"]), cutoff_boundary)
            self.assertLessEqual(
                entry["targetDate"], binding["fitCutoffLatestIncludedDate"])
        for oid, weight in binding["outcomeWeights"].items():
            self.assertEqual(weight["weightSum"], 1.0)
            self.assertTrue(weight["weightSumEqualsOne"])
            self.assertTrue(weight["allOriginsWeightedEqually"])
            self.assertEqual(weight["origins"], len(weight["caseIds"]))
        self.assertTrue(binding["statFallbacks"])
        self.assertTrue(binding["opportunityFallback"]["summarySha256"])
        self.assertTrue(binding["exclusionReasons"])
        self.assertFalse(fit["authoritative"])
        self.assertTrue(fit["syntheticOnly"])
        self.assertFalse(fit["evidenceDisposition"]["authoritativeEligible"])
        self.assertTrue(fit["evidenceDisposition"]["syntheticOnly"])

    def test_tampered_or_absent_binding_rejected_by_consumers(self):
        # Remove selected case binding entirely.
        no_binding = self._copy_artifact("no_binding")
        self._rewrite_artifact(
            no_binding, sync_fit_manifest=True,
            payload_mutator=lambda payload: (
                payload["fitManifest"].pop("countHeadTrainingBinding", None),
                payload["fitManifest"].pop(
                    "countHeadTrainingBindingSha256", None),
                payload.pop("countHeadTrainingBindingSha256", None)))
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            mo.load_fold_artifact(no_binding)
        self.assertEqual(ctx.exception.reason, "missing_count_case_binding")
        # Drop one selected case and rehash binding/fitManifest/payload:
        # binding internal consistency fails against membership/data hash.
        dropped = self._copy_artifact("dropped_case")
        def drop_case(payload):
            fit = payload["fitManifest"]
            binding = fit["countHeadTrainingBinding"]
            binding["selectedCases"] = binding["selectedCases"][:-1]
            binding["selectedCaseCount"] = len(binding["selectedCases"])
            binding["selectedCaseIds"] = sorted(
                item["caseId"] for item in binding["selectedCases"])
            binding["selectedCaseIdsSha256"] = mo.canonical_sha256(
                binding["selectedCaseIds"])
            fit["countHeadTrainingBindingSha256"] = mo.canonical_sha256(
                binding)
            payload["countHeadTrainingBindingSha256"] = fit[
                "countHeadTrainingBindingSha256"]
        self._rewrite_artifact(
            dropped, payload_mutator=drop_case, sync_fit_manifest=True)
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            mo.load_fold_artifact(dropped)
        self.assertEqual(ctx.exception.reason, "invalid_count_case_binding")
        # Change a selected case weight but keep recomputed hash -> weight
        # provenance mismatch.
        reweighted = self._copy_artifact("reweighted")
        def mutate_weight(payload):
            fit = payload["fitManifest"]
            binding = fit["countHeadTrainingBinding"]
            for entry in binding["selectedCases"]:
                entry["caseWeight"] = 0.5
                break
            binding["selectedCaseDataSha256"] = mo.canonical_sha256([
                {key: entry.get(key)
                 for key in mo.C19B_REQUIRED_CASE_BINDING_FIELDS}
                for entry in binding["selectedCases"]])
            fit["countHeadTrainingBindingSha256"] = mo.canonical_sha256(
                binding)
            payload["countHeadTrainingBindingSha256"] = fit[
                "countHeadTrainingBindingSha256"]
        self._rewrite_artifact(
            reweighted, payload_mutator=mutate_weight,
            sync_fit_manifest=True)
        with self.assertRaises(mr.ConsumerEvidenceError):
            mo.load_fold_artifact(reweighted)
        # Tampered feature row hash inside binding (binding hash not rehashed).
        feature_tamper = self._copy_artifact("feature_tamper")
        def mutate_feature(payload):
            fit = payload["fitManifest"]
            binding = fit["countHeadTrainingBinding"]
            binding["selectedCases"][0]["featureRowDigest"] = "0" * 64
        self._rewrite_artifact(
            feature_tamper, payload_mutator=mutate_feature,
            sync_fit_manifest=True)
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            mo.load_fold_artifact(feature_tamper)
        self.assertEqual(ctx.exception.reason, "invalid_count_case_binding")
        # Manifest claiming authority for a fixture artifact is rejected.
        forced_auth = self._copy_artifact("forced_auth")
        def force_auth(payload):
            payload["artifactFlags"]["authoritative"] = True
            payload["artifactFlags"]["realOofClaim"] = True
            payload["syntheticOnly"] = False
            payload["artifactFlags"]["syntheticOnly"] = False
        self._rewrite_artifact(
            forced_auth, payload_mutator=force_auth,
            sync_fit_manifest=True)
        with self.assertRaises((mr.ConsumerEvidenceError, ValueError)):
            mo.load_fold_artifact(forced_auth, require_authoritative=True)

    def test_bundle_diagnostic_fixture_and_authority_refusal(self):
        bundle_dir = Path(self.tmp.name) / "bundle"
        result = mo.fit_fold_count_oof_bundle(
            self.fixture["cases"], self.fixture["outcomes"],
            output_dir=bundle_dir,
            revision_store=self.fixture["revisionStore"],
            exposure_fixtures=self.fixture["exposureFixtures"],
            folds=[_fold_spec(1)], scoring_weights=mr.PRIMARY_WEIGHTS,
            hgb_params=dict(TINY_HGB_PARAMS), hgb_grid=TINY_HGB_GRID,
            shape_grid=TINY_SHAPE_GRID, earlier_oof_folds=1,
            exposure_samples=4, synthetic_only=True,
            execution_timestamp=FIXED_TIMESTAMP,
            generated_at_utc=FIXED_TIMESTAMP, overwrite=True)
        self.assertEqual(result["status"], "fitted")
        bundle = result["bundle"]
        self.assertTrue(bundle["syntheticOnly"])
        self.assertFalse(bundle["authoritative"])
        self.assertFalse(bundle["notRealEvidence"] is False)
        self.assertIn("evidenceDisposition", bundle)
        report = result["foldReports"][0]
        self.assertFalse(report["authoritative"])
        self.assertTrue(report["evidenceDisposition"]["syntheticOnly"])
        self.assertEqual(len(report["countHeadTrainingBindingSha256"]), 64)
        verified = mo.verify_fold_bundle(bundle_dir)
        self.assertTrue(verified["valid"])
        self.assertFalse(verified["authoritative"])
        self.assertTrue(verified["syntheticOnly"])
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            mo.verify_fold_bundle(bundle_dir, require_authoritative=True)
        self.assertEqual(ctx.exception.reason, "non_authoritative_fit")
        # CLI verify --require-authoritative fails, default verify succeeds.
        ok_proc = run_cli([
            "ml", "verify-counts-oof", "--bundle", str(bundle_dir)])
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
        bad_proc = run_cli([
            "ml", "verify-counts-oof", "--bundle", str(bundle_dir),
            "--require-authoritative"])
        self.assertNotEqual(bad_proc.returncode, 0)

    def test_cli_fit_synthetic_fixture_and_real_mode_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            input_path = tmp / "input.json"
            mo.write_count_oof_input(input_path, self.fixture)
            exposure_path = tmp / "exposures.json"
            exposure_path.write_text(
                json.dumps(self.fixture["exposureFixtures"]),
                encoding="utf-8")
            bundle_dir = tmp / "bundle"
            proc = run_cli([
                "ml", "fit-counts-oof", "--input", str(input_path),
                "--output-dir", str(bundle_dir), "--exposure",
                str(exposure_path), "--folds", "1", "--hgb-grid", "3:2",
                "--shape-grid", "2,10,inf", "--max-iter", "2",
                "--synthetic-fixture", "--fixed-execution-timestamp",
                FIXED_TIMESTAMP, "--generated-at-utc", FIXED_TIMESTAMP,
                "--skip-validation-evaluation",
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            fit_result = strict_loads(proc.stdout)
            self.assertEqual(fit_result["status"], "fitted")
            self.assertTrue(fit_result["bundle"]["syntheticOnly"])
            self.assertFalse(fit_result["bundle"]["authoritative"])
            self.assertFalse(
                fit_result["bundle"]["evidenceDisposition"][
                    "authoritativeEligible"])
            report = fit_result["foldReports"][0]
            self.assertFalse(report["artifactFlags"]["authoritative"])
            self.assertTrue(report["artifactFlags"]["syntheticOnly"])
            self.assertIn("countHeadTrainingBindingSha256", report)
            # Production real CLI mode (no --synthetic-fixture, metadata
            # stripped) on fixture-marked outcomes must fail closed.
            payload = strict_loads(input_path.read_text(encoding="utf-8"))
            payload["metadata"] = {
                "fixtureVersion": "c19b-real-claim-probe-1",
                "syntheticOnly": False,
            }
            real_input = tmp / "real_claim_input.json"
            real_input.write_text(json.dumps(payload), encoding="utf-8")
            real_bundle = tmp / "real_bundle"
            real_proc = run_cli([
                "ml", "fit-counts-oof", "--input", str(real_input),
                "--output-dir", str(real_bundle), "--exposure",
                str(exposure_path), "--folds", "1", "--hgb-grid", "3:2",
                "--shape-grid", "2,10,inf", "--max-iter", "2",
                "--skip-validation-evaluation", "--allow-blocked",
            ])
            # Either the CLI blocks with explicit conflict or fails closed;
            # no fitted authoritative artifact may be written.
            if real_proc.returncode == 0:
                blocked = strict_loads(real_proc.stdout)
                self.assertEqual(blocked["status"], "blocked")
                self.assertEqual(blocked["artifactCount"], 0)
                codes = [item["blocker"]["code"]
                         for item in blocked["bundle"]["blockers"]]
                self.assertIn("synthetic_real_evidence_conflict", codes)
            else:
                self.assertNotEqual(real_proc.returncode, 0)
                self.assertFalse((real_bundle / "fold_1").exists())

    def test_c02_contract_fixture_mode_and_real_fit_requires_verified_source(self):
        # C02 structural contract_fixture validation mode: fit exercises
        # structural checks but never produces authoritative proof.
        model = _fit_tiny_model(
            self.fixture, fold_number=1, synthetic_only=False,
            validation_mode="contract_fixture")
        self.assertFalse(model.artifact_authoritative)
        self.assertFalse(model.fit_manifest["authoritative"])
        self.assertTrue(model.fit_manifest["structuralValidationOnly"])
        self.assertTrue(model.fit_manifest["evidenceDisposition"][
            "structuralValidationOnly"])
        self.assertFalse(model.fit_manifest["evidenceDisposition"][
            "authoritativeEligible"])
        self.assertTrue(model.fit_manifest["countHeadTrainingBinding"][
            "diagnosticOnly"])
        with self.assertRaises(mr.ConsumerEvidenceError):
            mo._c19b_validate_training_binding(
                model.fit_manifest, model=model,
                require_authoritative=True)
        # Production real mode without an independent source verifier fails
        # closed even for real-shaped (unmarked) cases/outcomes.
        snapshot, _case = _snapshot_and_cases(self.fixture)
        with self.assertRaises(mo.CountOOFBlockerError) as ctx:
            _fit_tiny_model(
                self.fixture, fold_number=1, synthetic_only=False,
                validation_mode="production",
                source_verifier=None,
                outcomes=snapshot["outcomes"],
                exposure_fixtures=_real_shaped_exposures(self.fixture))
        self.assertEqual(
            ctx.exception.code,
            "independently_verified_source_identity_required")
        # Fixture-marked real mode fails with explicit conflict code, even
        # when a source verifier claims verification (fixture markers win).
        with self.assertRaises(mo.CountOOFBlockerError) as ctx:
            _fit_tiny_model(
                self.fixture, fold_number=1, synthetic_only=False,
                validation_mode="production", source_verifier=None)
        self.assertEqual(ctx.exception.code,
                         "synthetic_real_evidence_conflict")
        with self.assertRaises(mo.CountOOFBlockerError) as ctx:
            _fit_tiny_model(
                self.fixture, fold_number=1, synthetic_only=False,
                validation_mode="production",
                source_verifier=lambda binding: {"verified": True})
        self.assertEqual(ctx.exception.code,
                         "synthetic_real_evidence_conflict")

    def test_real_data_missing_blocker_has_no_authoritative_rows(self):
        # Empty / non-authoritative revision store: no hidden fit is possible.
        rows = copy.deepcopy(self.fixture["revisionRows"])
        for row in rows:
            row.pop("known_from", None)
            row.pop("knownFrom", None)
        store = mf._c25_engineering_sqlite_fixture_store(rows)
        fixture = dict(self.fixture)
        fixture["revisionStore"] = store
        with self.assertRaises(mo.CountOOFBlockerError) as ctx:
            _fit_tiny_model(fixture, fold_number=1, synthetic_only=True)
        self.assertEqual(ctx.exception.code, "no_eligible_training_rows")
        self.assertFalse(ctx.exception.details["rowSummary"]["includedCaseCount"])


if __name__ == "__main__":
    unittest.main()
