"""Acceptance tests for A09c fold-specific non-shooting count-head OOF.

All synthetic fixtures are explicitly labelled synthetic-only and are never
real player/game/OOF evidence.  Tests cover strictly earlier fold membership
and cutoff/leakage rejection, positive minutes / zero counts, weighted count
and rate training, earlier-OOF dispersion and rare-event calibration,
integer/rebound identities, deterministic draws/seeds, scoring rules/ties/
negative/bonuses, strict opportunity/per-minute fallback provenance,
artifact load/verify/version rejection, runner/CLI, and synthetic integration
with A09a-compatible shared exposure fixtures.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import fixture_integrity as fi
from . import ml_counts as mc
from . import ml_counts_oof as mo
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "a09c"

TINY_HGB_PARAMS = {"max_iter": 2, "min_samples_leaf": 2}
TINY_HGB_GRID = ({"max_leaf_nodes": 3, "min_samples_leaf": 2},)
TINY_SHAPE_GRID = (2.0, 10.0, math.inf)
FIXED_TIMESTAMP = "2026-12-22T00:00:00+00:00"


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


def fold_spec(fold_number):
    for spec in mf.ROLLING_FOLDS:
        if int(spec["fold"]) == int(fold_number):
            return dict(spec)
    raise ValueError(f"unknown fold {fold_number}")


def fit_fold_for_tests(fixture, fold_number, *, exposure_fixtures=None,
                       hgb_params=None, hgb_grid=None, shape_grid=None,
                       earlier_oof_folds=2, exposure_samples=8,
                       opportunity_min_rows=8, zero_stat=None,
                       include_provisional_diagnostic=False,
                       require_authoritative=True,
                       extra_kwargs=None):
    plan = mo.build_fold_plan(
        fixture["cases"], fixture["outcomes"],
        revision_store=fixture["revisionStore"],
        folds=[fold_spec(fold_number)],
        scoring_weights=mr.PRIMARY_WEIGHTS,
        require_authoritative=require_authoritative,
        execution_timestamp=FIXED_TIMESTAMP)
    kwargs = dict(
        fold_spec=plan["folds"][0], cases=fixture["cases"],
        outcomes=fixture["outcomes"],
        revision_store=fixture["revisionStore"],
        exposure_fixtures=(fixture["exposureFixtures"]
                           if exposure_fixtures is None else exposure_fixtures),
        scoring_weights=mr.PRIMARY_WEIGHTS, seed=20261220,
        hgb_params=dict(hgb_params or TINY_HGB_PARAMS),
        hgb_grid=hgb_grid or TINY_HGB_GRID,
        shape_grid=shape_grid or TINY_SHAPE_GRID,
        earlier_oof_folds=earlier_oof_folds,
        exposure_samples=exposure_samples,
        opportunity_min_rows=opportunity_min_rows,
        include_provisional_diagnostic=include_provisional_diagnostic,
        require_authoritative=require_authoritative,
        synthetic_only=True, execution_timestamp=FIXED_TIMESTAMP)
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    return mo.fit_fold_count_head(**kwargs), plan["folds"][0]


_C01_FALLBACK_STATUS = {
    "appearances_history": "empty_no_history_rows",
    "team_game_context": "empty_or_unavailable",
    "role_events": "no_events_known_at_origin",
    "hmm_role_model": "no_hmm_params_used",
    "schedule_game_state": "unavailable_no_schedule",
    "origin_identity": "unavailable_no_origin_snapshot",
    "team_identity_history": "unavailable_no_origin_snapshot",
    "injury_report": "no_report_for_target",
    "quarter_evidence": "empty_or_unavailable_no_quarter_history",
    "closing_evidence": "empty_or_unavailable_no_closing_history",
    "advanced_stats": "disabled_not_requested",
    "opportunity_features": "disabled_or_unavailable_no_opportunity",
}


def source_complete_provenance_for_case(case, *, available=None):
    """Build structural C01-complete provenance for a synthetic case row."""
    origin = replay.canonical_origin(case["origin"])
    if available is None:
        available = (replay.parse_timestamp(origin)
                     - __import__("datetime").timedelta(hours=6)).isoformat()
    derived = mf.derive_case_source_requirements(case)
    entries = []
    source_map = {}
    for source, requirement in sorted(
            (derived.get("requiredSourceMap") or {}).items()):
        if requirement.get("requirement") != "input_entry":
            continue
        revision_id = (
            f"resign:{source}:{case.get('outcomeId')}:{origin}")
        count = max(1, int(requirement.get("requiredCount") or 0))
        entry = {
            "source": source,
            "revisionId": revision_id,
            "availableAt": available,
            "evidenceQuality": "recorded_observation",
        }
        if source in ("appearances", "teamGames", "roleEvents",
                      "quarterEvidence", "closingEvidence"):
            entry["componentCount"] = count
            entry["componentRevisionIdsSha256"] = replay.canonical_sha256([
                f"{revision_id}:member:{index}" for index in range(count)])
        if source == "scoring" and case.get("scoringVersion") not in (
                None, ""):
            entry["scoringVersion"] = str(case.get("scoringVersion"))
        entries.append(entry)
    for source, specs in sorted(
            (derived.get("fallbackProofMap") or {}).items()):
        if any(entry["source"] == source for entry in entries):
            continue
        family = specs[0].get("family")
        status = _C01_FALLBACK_STATUS.get(
            family, "empty_or_unavailable")
        record = {"status": status, "explicitFallback": True}
        if source == "appearances":
            record.update({
                "rowCount": 0, "eligibleRowCount": 0,
                "emptyHistoryVerified": True,
                "emptyHistoryProof": {
                    "origin": origin, "targetDate": case["targetDate"],
                    "lookupUpperBound": case["targetDate"],
                    "sourceTable": "appearances",
                    "observedRowCount": 0,
                    "eligiblePlayedRowCount": 0, "verified": True}})
        source_map[source] = record
    return mf.make_case_input_provenance(
        entries, origin=origin, player_id=case.get("playerId"),
        game_id=case.get("gameId"), target_date=case.get("targetDate"),
        sources=source_map, features=case.get("features"),
        missingness=case.get("missingness"),
        missingness_flags=case.get("missingnessFlags"),
        case_universe=case.get("caseUniverse"),
        coverage=case.get("coverage"),
        scoring_version=case.get("scoringVersion"))


def resign_case_origin(case, origin, *, seed=None):
    new = copy.deepcopy(case)
    origin_iso = replay.canonical_origin(origin)
    available = (replay.parse_timestamp(origin_iso)
                 - __import__("datetime").timedelta(hours=6)).isoformat()
    new.update({
        "origin": origin_iso, "informationCutoff": origin_iso,
        "knownDateBound": origin_iso[:10],
        "caseId": replay.case_id(
            origin_iso, new["targetDate"], new["playerId"], new["gameId"]),
    })
    prov = source_complete_provenance_for_case(new, available=available)
    new.update({
        "inputProvenance": prov,
        "pointInTime": mf.validate_case_input_provenance(
            prov, origin=origin_iso, require_authoritative=True,
            allow_diagnostic=False, raise_on_leakage=True,
            raise_on_non_authoritative=False, case=new),
    })
    if seed is not None:
        new["seed"] = int(seed)
    return new


class SyntheticFixtureContractTests(unittest.TestCase):
    def test_builder_determinism_contract_and_exposure_validation(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        again = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        self.assertEqual(fixture["metadata"]["caseCount"], 186)
        self.assertEqual(fixture["metadata"]["outcomeCount"], 62)
        self.assertTrue(fixture["metadata"]["syntheticOnly"])
        self.assertTrue(fixture["metadata"]["notRealEvidence"])
        self.assertTrue(fixture["metadata"]["notRealOof"])
        self.assertEqual(fixture["metadata"]["evidenceKind"],
                         mo.SYNTHETIC_EVIDENCE_KIND)
        # Deterministic builder content.
        self.assertEqual(
            mo.canonical_sha256({
                "cases": fixture["cases"],
                "outcomes": fixture["outcomes"],
                "revisionRows": fixture["revisionRows"],
            }),
            mo.canonical_sha256({
                "cases": again["cases"],
                "outcomes": again["outcomes"],
                "revisionRows": again["revisionRows"],
            }))
        contract = mo.build_synthetic_fold_contract(fixture)
        strict_loads(json.dumps(contract))
        self.assertTrue(contract["syntheticOnly"])
        self.assertTrue(contract["notRealOof"])
        self.assertEqual(contract["counts"]["caseCount"], 186)
        self.assertEqual(contract["counts"]["outcomeCount"], 62)
        self.assertEqual(contract["builderContentSha256"],
                         mo.canonical_sha256({
                             "cases": fixture["cases"],
                             "outcomes": fixture["outcomes"],
                             "revisionRows": fixture["revisionRows"],
                         }))
        self.assertEqual(contract["exposureFixturesContentSha256"],
                         mo.canonical_sha256(fixture["exposureFixtures"]))
        # A09a-compatible exposure fixture validation (A16a + A05 bounds).
        case = fixture["cases"][0]
        exposure = fixture["exposureFixtures"][case["caseId"]]
        validated, report = mo.validate_shared_exposure_for_case(
            case, exposure, expected_draw_count=8)
        self.assertIs(validated, exposure)
        self.assertTrue(report["valid"])
        self.assertTrue(report["a05PhysicalBoundsValidated"])
        self.assertTrue(report["physicalBoundsValid"])
        self.assertEqual(exposure["contractVersion"],
                         mr.EXPOSURE_CONTRACT_VERSION)
        self.assertEqual(exposure["fixtureVersion"],
                         "a09a-shared-exposure-synthetic-fixture-1")
        self.assertEqual(exposure["provenance"]["source"],
                         mo.SYNTHETIC_EXPOSURE_SOURCE)
        self.assertEqual(len(set(exposure["scenarioIds"])), 8)
        game = np.asarray(exposure["gameMinutes"])
        reg = np.asarray(exposure["regulationMinutes"])
        ot = np.asarray(exposure["overtimeMinutes"])
        np.testing.assert_allclose(game, reg + ot)
        self.assertTrue(np.all((reg > 0) & (reg <= 48)))
        self.assertTrue(np.all(ot >= 0))
        # Invalid physical exposure is rejected before any head runs.
        bad = copy.deepcopy(exposure)
        bad["gameMinutes"] = [49.0] * 8
        bad["regulationMinutes"] = [49.0] * 8
        bad["overtimeMinutes"] = [0.0] * 8
        with self.assertRaises(ValueError):
            mo.validate_shared_exposure_for_case(case, bad)
        # Wrong-case exposure identity is rejected, never substituted.
        other_case = fixture["cases"][1]
        with self.assertRaises(ValueError):
            mo.validate_shared_exposure_for_case(other_case, exposure)
        # Different seed changes draws; same seed reproduces them.
        exp_a = mo.build_a09c_synthetic_exposure(case, draw_count=8, seed=11)
        exp_b = mo.build_a09c_synthetic_exposure(case, draw_count=8, seed=11)
        exp_c = mo.build_a09c_synthetic_exposure(case, draw_count=8, seed=12)
        self.assertEqual(exp_a["gameMinutes"], exp_b["gameMinutes"])
        self.assertNotEqual(exp_a["gameMinutes"], exp_c["gameMinutes"])
        strict_loads(json.dumps(fixture["exposureFixtures"]))

    def test_fixture_contract_file_matches_builder_if_published(self):
        path = FIXTURE_DIR / "synthetic_fold_contract.json"
        if not path.exists():
            self.skipTest("synthetic fixture contract file not generated yet")
        recorded = strict_loads(path.read_text(encoding="utf-8"))
        built = mo.build_synthetic_fold_contract()
        self.assertEqual(recorded["builderContentSha256"],
                         built["builderContentSha256"])
        self.assertEqual(recorded["exposureFixturesContentSha256"],
                         built["exposureFixturesContentSha256"])
        self.assertEqual(recorded["counts"], built["counts"])
        self.assertTrue(recorded["syntheticOnly"])
        self.assertTrue(recorded["notRealOof"])
        # Full deterministic builder bytes and sibling SHA256SUMS must verify;
        # a stale active fixture checksum fails the count-head suite explicitly.
        integrity = fi.verify_a09c_fixture(ROOT)
        self.assertTrue(integrity["ok"], integrity["problems"])
        self.assertEqual(integrity["contractSha256"],
                         hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertTrue(integrity["checksumMatch"])


class ClassifiedOutcomeAndRowSelectionTests(unittest.TestCase):
    def test_positive_minutes_canonical_box_and_zero_counts(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        outcome = copy.deepcopy(next(iter(fixture["outcomes"].values())))
        weights = mr.PRIMARY_WEIGHTS
        cutoff = "2025-12-25T11:59:59.999999+00:00"
        outcome["revisionKnownFrom"] = "2025-12-19T12:00:00+00:00"
        classification = mo.classify_count_outcome(
            outcome, cutoff=cutoff, scoring_weights=weights)
        self.assertTrue(classification["included"])
        self.assertTrue(classification["authoritative"])
        self.assertGreater(classification["minutes"], 0)
        self.assertEqual(classification["counts"].shape, (6,))
        self.assertTrue(np.all(classification["counts"] >= 0))
        self.assertTrue(np.all(classification["counts"] ==
                               np.rint(classification["counts"])))
        # Zero count values are retained as legitimate training targets.
        zero_outcome = copy.deepcopy(outcome)
        zero_outcome["boxScore"]["stl"] = 0
        zero_classification = mo.classify_count_outcome(
            zero_outcome, cutoff=cutoff, scoring_weights=weights)
        self.assertTrue(zero_classification["included"])
        self.assertEqual(
            float(zero_classification["counts"][mo.STATS.index("stl")]), 0.0)
        # DNP / non-played outcomes are excluded (never zero-filled).
        dnp = copy.deepcopy(outcome)
        dnp.update({"status": "dnp", "playedVerified": False,
                    "positiveMinutes": False, "minutes": None,
                    "boxScore": None})
        self.assertFalse(mo.classify_count_outcome(
            dnp, cutoff=cutoff, scoring_weights=weights)["included"])
        # Zero/minimum minutes cannot train.
        zero_minutes = copy.deepcopy(outcome)
        zero_minutes["minutes"] = 0.0
        c = mo.classify_count_outcome(
            zero_minutes, cutoff=cutoff, scoring_weights=weights)
        self.assertFalse(c["included"])
        self.assertIn(c["reason"], ("zero_or_nonpositive_minutes",
                                    "outcome_evidence_corrupt_contradictory",
                                    "outcome_evidence_unknown_incomplete"))
        missing_minutes = copy.deepcopy(outcome)
        missing_minutes["minutes"] = None
        self.assertFalse(mo.classify_count_outcome(
            missing_minutes, cutoff=cutoff,
            scoring_weights=weights)["included"])
        # D33 rejects contradictory points identity as corrupt evidence before
        # A16a scoring-line reconstruction runs.
        bad_points = copy.deepcopy(outcome)
        bad_points["boxScore"]["pts"] = 99
        c = mo.classify_count_outcome(
            bad_points, cutoff=cutoff, scoring_weights=weights)
        self.assertFalse(c["included"])
        self.assertEqual(c["reason"], "outcome_evidence_corrupt_contradictory")
        self.assertIn("BOX_POINTS_IDENTITY_FAILED",
                      c["evidenceState"]["reasons"])
        # A malformed supplied field that does not break D33's box identities
        # still reaches A16a's invalid-box rejection.
        malformed = copy.deepcopy(outcome)
        malformed["boxScore"]["bogus"] = 1
        c = mo.classify_count_outcome(
            malformed, cutoff=cutoff, scoring_weights=weights)
        self.assertFalse(c["included"])
        self.assertIn("invalid_box", c["reason"])
        incomplete = copy.deepcopy(outcome)
        incomplete["boxScore"].pop("ast")
        c = mo.classify_count_outcome(
            incomplete, cutoff=cutoff, scoring_weights=weights)
        self.assertFalse(c["included"])
        # Non-regular-season rows are excluded.
        nonregular = copy.deepcopy(outcome)
        nonregular["gameId"] = "0032600001"
        self.assertFalse(mo.classify_count_outcome(
            nonregular, cutoff=cutoff,
            scoring_weights=weights)["included"])
        # Provisional unverified-discipline row is excluded by default and
        # reported, never silently treated as authoritative.
        provisional = copy.deepcopy(outcome)
        provisional["disciplineVerified"] = False
        c = mo.classify_count_outcome(
            provisional, cutoff=cutoff, scoring_weights=weights)
        self.assertFalse(c["included"])
        self.assertEqual(c["reason"], "provisional_unverified_discipline")
        self.assertTrue(c["evidenceState"]["provisionalSummaryEligible"])
        self.assertFalse(c["evidenceState"]["authoritativeEligible"])
        # Opt-in diagnostic requires require_authoritative=False.
        diag = mo.classify_count_outcome(
            provisional, cutoff=cutoff, scoring_weights=weights,
            require_authoritative=False,
            include_provisional_diagnostic=True)
        self.assertTrue(diag["included"])
        self.assertFalse(diag["authoritative"])
        self.assertTrue(diag["diagnosticOnly"])

    def test_snapshot_provisional_cohort_and_later_revision_rejection(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        rows = copy.deepcopy(fixture["revisionRows"])
        # Make one played row provisional-discipline and give it a separate
        # revision row known before cutoff.
        target = rows[0]
        provisional_row = copy.deepcopy(target)
        provisional_row["disciplineVerified"] = False
        provisional_row["known_from"] = "2025-10-29T12:00:00+00:00"
        provisional_row["sourceTable"] = "appearance_revisions"
        provisional_row["current"] = False
        provisional_row["game"] = target["game"] + "P"
        provisional_row["player"] = target["player"] + "P"
        rows.append(provisional_row)
        store = mf._c25_engineering_sqlite_fixture_store(rows)
        snapshot = mo.resolve_training_label_snapshot(
            fixture["outcomes"], cutoff="2025-12-25T11:59:59.999999+00:00",
            revision_store=store, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        self.assertGreaterEqual(
            snapshot["counts"].get("provisionalUnverifiedDisciplineExcluded", 0),
            1)
        self.assertIn(mo.mf.outcome_id(
            target["date"], target["game"] + "P", target["player"] + "P"),
            snapshot["provisionalScoringCohort"]["outcomeIds"])
        # Later-known corrections are excluded from an earlier cutoff snapshot.
        later_row = copy.deepcopy(target)
        later_row["game"] = target["game"] + "L"
        later_row["player"] = target["player"] + "L"
        later_row["known_from"] = "2025-12-30T12:00:00+00:00"
        later_row["sourceTable"] = "appearance_revisions"
        later_row["current"] = False
        rows.append(later_row)
        store2 = mf._c25_engineering_sqlite_fixture_store(rows)
        snapshot2 = mo.resolve_training_label_snapshot(
            fixture["outcomes"], cutoff="2025-12-25T11:59:59.999999+00:00",
            revision_store=store2, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        later_oid = mf.outcome_id(
            later_row["date"], later_row["game"], later_row["player"])
        self.assertNotIn(later_oid, snapshot2["outcomes"])
        self.assertEqual(snapshot2["counts"].get("includedOutcomeCount"),
                         snapshot["counts"].get("includedOutcomeCount"))
        self.assertGreaterEqual(
            snapshot2["counts"].get("unavailableRevisionCount", 0), 1)

    def test_row_selection_input_provenance_leakage_and_prior_weighting(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        cutoff = "2025-12-25T11:59:59.999999+00:00"
        snapshot = mo.resolve_training_label_snapshot(
            fixture["outcomes"], cutoff=cutoff,
            revision_store=fixture["revisionStore"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        cases = copy.deepcopy(fixture["cases"])
        # Find one training outcome and corrupt one origin's input provenance
        # (leakage after its origin) and one case's origin after cutoff.
        training_oid = sorted(snapshot["outcomes"])[0]
        target_cases = [case for case in cases
                        if case["outcomeId"] == training_oid]
        leak_case = target_cases[0]
        leak_origin = replay.parse_timestamp(leak_case["origin"])
        leaked_prov = copy.deepcopy(leak_case["inputProvenance"])
        leaked_prov["inputs"][0]["availableAt"] = (
            leak_origin + __import__("datetime").timedelta(hours=2)
        ).isoformat()
        leaked_prov["maxInputAvailability"] = leaked_prov["inputs"][0][
            "availableAt"]
        leaked_prov["authoritative"] = False
        leaked_prov["diagnosticOnly"] = True
        leak_case["inputProvenance"] = leaked_prov
        late_case = target_cases[1]
        late_origin = (replay.parse_timestamp(cutoff) + 
                       __import__("datetime").timedelta(hours=1)).isoformat()
        late_case["origin"] = late_origin
        late_case["informationCutoff"] = late_origin
        late_case["caseId"] = replay.case_id(
            late_origin, late_case["targetDate"], late_case["playerId"],
            late_case["gameId"])
        columns = mf.FEATURE_COLUMNS
        rows, included_cases, summary = mo._select_training_rows(
            cases, snapshot["outcomes"], snapshot, cutoff=cutoff,
            feature_columns=columns, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True, require_input_provenance=True,
            opportunity_min_rows=4)
        self.assertGreater(summary["caseExclusionReasons"].get(
            "input_provenance_leakage", 0), 0)
        self.assertGreater(summary["caseExclusionReasons"].get(
            "origin_not_before_fit_cutoff", 0), 0)
        self.assertTrue(summary["allOutcomeWeightSumsOne"])
        self.assertNotIn(leak_case["caseId"],
                         {case["caseId"] for case in included_cases})
        self.assertNotIn(late_case["caseId"],
                         {case["caseId"] for case in included_cases})
        # Each outcome's repeated lead origins receive equal weights summing 1.
        weights_by_outcome = defaultdict(list)
        for row in rows:
            weights_by_outcome[row["outcomeId"]].append(row["caseWeight"])
        for oid, weights in weights_by_outcome.items():
            self.assertAlmostEqual(sum(weights), 1.0, places=9)
            self.assertAlmostEqual(min(weights), max(weights), places=12)
        # Included rows only carry positive minutes and canonical counts.
        for row in rows:
            self.assertGreater(row["minutes"], 0)
            self.assertTrue(np.all(row["counts"] >= 0))
        self.assertGreater(summary["includedCaseCount"], 0)
        # Missing input provenance is excluded when required.
        bare_cases = copy.deepcopy(fixture["cases"][:3])
        for case in bare_cases:
            case.pop("inputProvenance", None)
        _rows, _inc, bare_summary = mo._select_training_rows(
            bare_cases, snapshot["outcomes"], snapshot, cutoff=cutoff,
            feature_columns=columns, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True, require_input_provenance=True)
        self.assertGreater(bare_summary["caseExclusionReasons"].get(
            "missing_input_provenance", 0), 0)
        self.assertEqual(bare_summary["includedCaseCount"], 0)

    def test_fold_plan_cutoff_leakage_and_overlap_rejection(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        with self.assertRaises(ValueError):
            mo.build_fold_plan(
                fixture["cases"], fixture["outcomes"],
                revision_store=fixture["revisionStore"],
                folds=[
                    {"fold": 1, "trainEnd": "2025-12-31",
                     "validationStart": "2026-01-01",
                     "validationEnd": "2026-01-20"},
                    {"fold": 2, "trainEnd": "2026-01-14",
                     "validationStart": "2026-01-15",
                     "validationEnd": "2026-01-25"},
                ],
                scoring_weights=mr.PRIMARY_WEIGHTS)
        # Static cutoff is strictly before every validation case origin.
        plan = mo.build_fold_plan(
            fixture["cases"], fixture["outcomes"],
            revision_store=fixture["revisionStore"],
            folds=[fold_spec(2)], scoring_weights=mr.PRIMARY_WEIGHTS,
            execution_timestamp=FIXED_TIMESTAMP)
        block = plan["folds"][0]
        self.assertEqual(block["fold"], 2)
        self.assertTrue(block[
            "fitCutoffStrictlyBeforeEarliestValidationOrigin"])
        cutoff_dt = replay.parse_timestamp(block["staticFitCutoffBoundary"])
        validation_cases = [
            case for case in fixture["cases"]
            if block["validationStart"] <= case["targetDate"] <=
            block["validationEnd"]]
        self.assertTrue(validation_cases)
        for case in validation_cases:
            self.assertLess(
                cutoff_dt, replay.parse_timestamp(case["origin"]))
        # Wrongly ordered/non-expanding rolling folds rejected.
        with self.assertRaises(ValueError):
            mo.build_fold_plan(
                fixture["cases"], fixture["outcomes"],
                revision_store=fixture["revisionStore"],
                folds=[
                    {"fold": 1, "trainEnd": "2026-02-01",
                     "validationStart": "2026-02-02",
                     "validationEnd": "2026-02-10"},
                    {"fold": 2, "trainEnd": "2026-01-15",
                     "validationStart": "2026-02-11",
                     "validationEnd": "2026-02-20"},
                ],
                scoring_weights=mr.PRIMARY_WEIGHTS)


class FoldFitCutoffLeakageAndTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        cls.model, cls.fold_block = fit_fold_for_tests(
            cls.fixture, 2)

    def test_fold_training_membership_is_strictly_earlier(self):
        model = self.model
        membership = model.training_metadata["foldMembership"]
        snapshot = mo.resolve_training_label_snapshot(
            self.fixture["outcomes"], cutoff=self.fold_block["staticFitCutoff"],
            revision_store=self.fixture["revisionStore"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        # Membership outcomes are an exact subset of the as-of-cutoff snapshot
        # and are disjoint from fold validation outcomes.
        training_ids = set(membership["includedOutcomeIds"])
        self.assertTrue(training_ids)
        self.assertTrue(training_ids.issubset(
            set(snapshot["trainingOutcomeIds"])))
        self.assertEqual(membership["includedOutcomeIdsSha256"],
                         mo.canonical_sha256(sorted(training_ids)))
        self.assertTrue(membership["allOutcomeWeightSumsOne"])
        cutoff_dt = replay.parse_timestamp(membership[
            "staticFitCutoffBoundary"])
        validation_outcomes = {
            case["outcomeId"] for case in self.fixture["cases"]
            if self.fold_block["validationStart"] <= case["targetDate"] <=
            self.fold_block["validationEnd"]}
        self.assertFalse(training_ids & validation_outcomes)
        for case in self.fixture["cases"]:
            if case["outcomeId"] in training_ids and \
                    self.fold_block["validationStart"] > case["targetDate"]:
                origin_dt = replay.parse_timestamp(case["origin"])
                if origin_dt < replay.parse_timestamp(
                        membership["staticFitCutoffBoundary"]):
                    pass
        # Fit manifest mirrors training IDs/date range and point-in-time
        # cutoff, max input availability and artifact role cutoffs.
        fit_manifest = model.fit_manifest
        self.assertEqual(set(fit_manifest["trainingOutcomeIds"]), training_ids)
        self.assertEqual(fit_manifest["fitInformationCutoff"],
                         self.fold_block["staticFitCutoff"])
        # Synthetic fixture fits run in explicit C02 diagnostic fixture mode:
        # truthful non-authoritative manifest/binding, never a real claim.
        self.assertFalse(fit_manifest["authoritative"])
        self.assertTrue(fit_manifest.get("syntheticOnly"))
        self.assertFalse(fit_manifest["evidenceDisposition"][
            "authoritativeEligible"])
        self.assertTrue(fit_manifest.get("countHeadTrainingBinding"))
        self.assertEqual(
            fit_manifest["countHeadTrainingBinding"]["selectedCaseCount"],
            membership["includedCaseCount"])
        self.assertLess(
            replay.parse_timestamp(fit_manifest["maxInputAvailability"]),
            cutoff_dt)
        for role, role_cutoff in fit_manifest["artifactCutoffs"].items():
            self.assertEqual(role_cutoff, fit_manifest["fitInformationCutoff"])
        self.assertEqual(fit_manifest["calibrationInformationCutoff"],
                         fit_manifest["fitInformationCutoff"])
        self.assertEqual(fit_manifest["modelVersion"], mo.CANDIDATE_VERSION)
        self.assertEqual(fit_manifest["featureVersion"], mf.FEATURE_VERSION)
        self.assertFalse(all(
            item.get("authoritative") for item in fit_manifest["inputs"]))
        self.assertTrue(any(
            item.get("source") == "count_head_evidence_disposition"
            and not item.get("authoritative")
            for item in fit_manifest["inputs"]))
        # Training outcome target dates are all <= cutoff latest included date.
        cutoff_latest = replay.resolve_cutoff(
            self.fold_block["staticFitCutoff"])["latestIncludedDate"]
        for oid in training_ids:
            outcome = self.fixture["outcomes"][oid]
            self.assertLessEqual(outcome["targetDate"][:10], cutoff_latest)
        # Synthetic fixture rows are diagnostic only (never authoritative).
        self.assertEqual(membership["includedAuthoritativeOutcomeCount"], 0)
        self.assertEqual(membership["includedDiagnosticOutcomeCount"],
                         membership["includedOutcomeCount"])
        self.assertFalse(membership["authoritativeSelection"])
        self.assertTrue(membership["diagnosticFixtureMode"])
        self.assertGreaterEqual(
            membership["provisionalDisciplineExcludedCount"], 0)

    def test_weighted_count_rate_training_metadata(self):
        model = self.model
        membership = model.training_metadata["foldMembership"]
        training_ids = set(membership["includedOutcomeIds"])
        cases = [case for case in self.fixture["cases"]
                 if case["outcomeId"] in training_ids]
        counts_by_outcome = defaultdict(lambda: np.zeros(len(mo.STATS)))
        minutes_by_outcome = defaultdict(float)
        weights_by_outcome = defaultdict(list)
        for case in cases:
            oid = case["outcomeId"]
            outcome = self.fixture["outcomes"][oid]
            line = mf.outcome_line_for_scoring(outcome)
            counts_by_outcome[oid] = np.asarray(
                [line[stat] for stat in mo.STATS], dtype=float)
            minutes_by_outcome[oid] = float(outcome["minutes"])
            weights_by_outcome[oid].append(1.0 / 3.0)
        for stat_index, stat in enumerate(mo.STATS):
            meta = model.stat_metadata[stat]
            expected_weighted_count = sum(
                float(counts_by_outcome[oid][stat_index]) *
                sum(weights_by_outcome[oid]) for oid in training_ids)
            expected_weighted_minutes = sum(
                minutes_by_outcome[oid] * sum(weights_by_outcome[oid])
                for oid in training_ids)
            self.assertAlmostEqual(meta["weightedCountSum"],
                                   expected_weighted_count, places=6)
            self.assertAlmostEqual(meta["weightedMinutes"],
                                   expected_weighted_minutes, places=6)
            self.assertGreater(meta["weightedMinutes"], 0)
            self.assertEqual(meta["rateTarget"],
                             "count / positive_minutes")
            self.assertEqual(meta["sampleWeightRule"],
                             "positive_minutes * caseWeight")
            role_entry = model.role_prior.params[stat]
            self.assertAlmostEqual(
                role_entry["pooled"]["trainingEvents"],
                expected_weighted_count, places=6)
            self.assertAlmostEqual(
                role_entry["pooled"]["trainingMinutes"],
                expected_weighted_minutes, places=6)
            raw_rate = expected_weighted_count / expected_weighted_minutes
            self.assertAlmostEqual(
                meta["weightedMeanRatePerMinute"], raw_rate, places=6)
            default_rate = model.role_prior.default_rates[stat]
            prior_exp = model.role_prior.prior_exposure_minutes
            prior_shape = model.role_prior.prior_shape
            pooled_rate = ((expected_weighted_count +
                            prior_exp * default_rate) /
                           (expected_weighted_minutes + prior_exp))
            expected_mean_rate = (
                (expected_weighted_count + prior_shape) /
                (expected_weighted_minutes + prior_shape / pooled_rate))
            self.assertAlmostEqual(
                role_entry["pooled"]["meanRatePerMinute"],
                expected_mean_rate, places=6)
            if model.modes[stat] == "boosted_poisson":
                self.assertIn(stat, model.models)
                self.assertTrue(meta["hgbFitted"])
            else:
                self.assertEqual(model.modes[stat], "role_pooled_prior")
                self.assertNotIn(stat, model.models)
        # Each stat's training target rate uses minutes as exposure.
        for row in [r for r in model.training_metadata["statTraining"].values()]:
            self.assertGreater(row["eligibleRows"], 0)

    def test_later_outcome_mutation_and_late_revision_invariance(self):
        fixture = self.fixture
        # Mutate validation-period and future outcomes arbitrarily.
        mutated_outcomes = copy.deepcopy(fixture["outcomes"])
        for oid, outcome in mutated_outcomes.items():
            day = outcome["targetDate"][:10]
            if day > "2026-01-22":
                outcome["minutes"] = 44.0
                if isinstance(outcome.get("boxScore"), dict):
                    outcome["boxScore"]["ast"] = 99
                    outcome["boxScore"]["tov"] = 77
        mutated_rows = copy.deepcopy(fixture["revisionRows"])
        # Add a later-known correction to an earlier outcome; it must not enter
        # the fold-2 snapshot at its cutoff.
        first_row = mutated_rows[0]
        late = copy.deepcopy(first_row)
        late["sourceTable"] = "appearance_revisions"
        late["current"] = False
        late["known_from"] = "2026-02-01T12:00:00+00:00"
        late["ast"] = 25
        mutated_rows.append(late)
        mutated_store = mf._c25_engineering_sqlite_fixture_store(mutated_rows)
        mutated = dict(fixture)
        mutated["outcomes"] = mutated_outcomes
        mutated["revisionRows"] = mutated_rows
        mutated["revisionStore"] = mutated_store
        model2, block2 = fit_fold_for_tests(mutated, 2)
        self.assertEqual(self.model.training_metadata["foldMembership"],
                         model2.training_metadata["foldMembership"])
        self.assertEqual(self.model.dispersion, model2.dispersion)
        self.assertEqual(self.model.modes, model2.modes)
        self.assertEqual(mo.canonical_sha256(self.model.fit_manifest),
                         mo.canonical_sha256(model2.fit_manifest))
        case = next(c for c in fixture["cases"]
                    if "2026-01-29" <= c["targetDate"] <= "2026-02-25")
        exposure = fixture["exposureFixtures"][case["caseId"]]
        out_a = self.model.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        out_b = model2.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            np.testing.assert_array_equal(
                out_a["counts"][stat], out_b["counts"][stat])

    def test_stale_origin_overlap_leakage_and_exposure_failures(self):
        model = self.model
        validation_case = next(
            c for c in self.fixture["cases"]
            if "2026-01-29" <= c["targetDate"] <= "2026-02-25")
        exposure = self.fixture["exposureFixtures"][validation_case["caseId"]]
        # Stale origin before fold cutoff fails closed with no draws.
        stale = resign_case_origin(
            validation_case, "2026-01-22T11:59:59+00:00")
        stale_exp = copy.deepcopy(exposure)
        for field in ("caseId", "origin"):
            stale_exp[field] = stale[field]
        stale_exp["outcomeId"] = stale["outcomeId"]
        stale_exp["playerId"] = stale["playerId"]
        stale_exp["gameId"] = stale["gameId"]
        stale_exp["scenarioIds"] = [
            f"{stale['caseId']}::draw::{i:04d}"
            for i in range(stale_exp["drawCount"])]
        stale_out = model.predict(
            stale, draw_count=stale_exp["drawCount"],
            seed=stale["seed"], metadata={"exposure": stale_exp})
        self.assertTrue(stale_out["coverage"]["status"] == "excluded")
        self.assertEqual(stale_out["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertNotIn("boxScoreDraws", stale_out)
        self.assertNotIn("scoreDraws", stale_out)
        validation = mr.validate_candidate_output(
            stale_out, stale, draw_count=stale_exp["drawCount"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=stale["seed"], allow_rescore=True)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["excluded"])
        # Evaluated outcome overlap with training IDs rejected.
        training_oid = model.training_metadata["foldMembership"][
            "includedOutcomeIds"][0]
        overlap_case = copy.deepcopy(validation_case)
        overlap_case["outcomeId"] = training_oid
        overlap_exp = copy.deepcopy(exposure)
        overlap_exp["outcomeId"] = training_oid
        overlap_out = model.predict_counts(
            overlap_case, overlap_exp, seed=overlap_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(overlap_out.get("excluded"))
        self.assertEqual(overlap_out["reasonCode"], "fit_outcome_overlap")
        # Input provenance leakage rejected on prediction.
        leak_case = copy.deepcopy(validation_case)
        origin_dt = replay.parse_timestamp(leak_case["origin"])
        leak_prov = copy.deepcopy(leak_case["inputProvenance"])
        leak_prov["inputs"][0]["availableAt"] = (
            origin_dt + __import__("datetime").timedelta(minutes=30)
        ).isoformat()
        leak_prov["maxInputAvailability"] = leak_prov["inputs"][0][
            "availableAt"]
        leak_prov["authoritative"] = False
        leak_case["inputProvenance"] = leak_prov
        leak_out = model.predict_counts(
            leak_case, exposure, seed=leak_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(leak_out.get("excluded"))
        self.assertIn("input", leak_out["reasonCode"])
        # Mismatched exposure identity raises (never substitutes).
        other_case = next(
            c for c in self.fixture["cases"]
            if c["caseId"] != validation_case["caseId"])
        with self.assertRaises(ValueError):
            model.predict_counts(
                other_case, exposure, seed=other_case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
        # Missing A09a shared exposure is a structured excluded outcome with no
        # fabricated independent minutes.
        missing = model.predict(
            validation_case, draw_count=8, seed=validation_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(missing["coverage"]["status"], "excluded")
        self.assertEqual(missing["coverage"]["reasonCode"],
                         "missing_shared_exposure")
        self.assertEqual(missing["predictionOutcome"]["status"], "excluded")
        self.assertNotIn("boxScoreDraws", missing)
        mr.validate_candidate_output(
            missing, validation_case, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=validation_case["seed"], allow_rescore=True)
        # Explicit generated fallback is available only when opted in and is
        # labelled as fallback/generated (never A09a shared minutes).
        generated_model = copy.deepcopy(model)
        generated_model.allow_generated_exposure_fallback = True
        gen_out = generated_model.predict(
            validation_case, draw_count=8, seed=validation_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(gen_out["coverage"]["status"], "fallback")
        self.assertIn("generated", gen_out["exposureResolution"])
        self.assertIn("generated_pregame_exposure_fallback_not_task4",
                      gen_out["countMetadata"]["exposure"]["sourceFlags"])
        mr.validate_candidate_output(
            gen_out, validation_case, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=validation_case["seed"], allow_rescore=True)


class EarlierOofDispersionAndCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        cls.model, cls.fold_block = fit_fold_for_tests(cls.fixture, 3)

    def test_earlier_oof_protocol_strictly_before_fold_cutoff(self):
        protocol = self.model.dispersion_protocol
        self.assertEqual(protocol["protocolVersion"],
                         mo.DISPERSION_PROTOCOL_VERSION)
        self.assertFalse(protocol["laterFoldOutcomesUsed"])
        self.assertFalse(protocol["validationOutcomesUsedForFit"])
        self.assertFalse(protocol["reservedDiagnosticUsed"])
        self.assertEqual(protocol["foldStaticFitCutoff"],
                         self.fold_block["staticFitCutoff"])
        splits = protocol["earlierOofSplits"]
        self.assertGreaterEqual(len(splits), 1)
        cutoff_dt = replay.parse_timestamp(
            self.fold_block["staticFitCutoffBoundary"])
        allowed_dt = replay.parse_timestamp(replay.resolve_cutoff(
            self.fold_block["staticFitCutoff"])[
                "latestAllowedInputAvailability"])
        training_ids = set(self.model.training_metadata[
            "foldMembership"]["includedOutcomeIds"])
        for split in splits:
            self.assertLess(
                replay.parse_timestamp(split["innerFitCutoffBoundary"]),
                replay.parse_timestamp(split["earliestValidationOrigin"]))
            self.assertLessEqual(
                replay.parse_timestamp(split["maxValidationLabelAvailability"]),
                allowed_dt)
            self.assertLess(
                replay.parse_timestamp(split["innerFitCutoffBoundary"]),
                cutoff_dt)
            self.assertLessEqual(
                max(split["validationDates"]),
                replay.resolve_cutoff(
                    self.fold_block["staticFitCutoff"])[
                        "latestIncludedDate"])
            # Every inner training outcome is strictly earlier than its
            # validation block and all OOF label outcomes belong to the fold's
            # already-available training snapshot.
            self.assertLess(max(split["trainDates"]),
                            min(split["validationDates"]))
            self.assertEqual(len(split["valOutcomeIdsSha256"]), 64)
        self.assertLessEqual(
            replay.parse_timestamp(protocol["maxEarlierOofLabelAvailability"]),
            allowed_dt)
        self.assertEqual(len(protocol["earlierOofOutcomeIdsSha256"]), 64)
        # OOF observations only use earlier training labels, never the fold's
        # validation-period outcomes.
        validation_outcomes = {
            case["outcomeId"] for case in self.fixture["cases"]
            if self.fold_block["validationStart"] <= case["targetDate"] <=
            self.fold_block["validationEnd"]}
        self.assertTrue(set(self.model.training_metadata["foldMembership"][
            "includedOutcomeIds"]).isdisjoint(validation_outcomes))
        obs_counts = self.model.training_metadata[
            "earlierOofObservationCounts"]
        for stat in mo.STATS:
            self.assertGreater(obs_counts[stat], 0)
            entry = self.model.dispersion["stats"][stat]
            self.assertEqual(entry["source"],
                             mo.DISPERSION_PROTOCOL_VERSION)
            self.assertEqual(entry["earlierOofCaseCount"],
                             obs_counts[stat])
            loss_keys = set(entry["lossByShape"])
            self.assertEqual(
                loss_keys,
                {str(mc.shape_label(v)) for v in TINY_SHAPE_GRID})
            best = min(entry["lossByShape"],
                       key=lambda label: entry["lossByShape"][label])
            self.assertEqual(
                str(mc.shape_label(mc.shape_value(entry["pooledShape"]))),
                best)
            for label in entry["groupShapes"].values():
                self.assertIn(
                    str(mc.shape_label(mc.shape_value(label))), loss_keys)
            calibration = self.model.rare_event_calibration[stat]
            self.assertEqual(calibration["cases"], obs_counts[stat])
            self.assertTrue(calibration[
                "predictedGreaterOrEqualP2PlusLeP1Plus"])
            self.assertIsNotNone(calibration["p1Plus"]["brier"])
            self.assertIsNotNone(calibration["p2Plus"]["brier"])
            self.assertTrue(calibration["p1Plus"]["weightSum"] > 0)
        # Tuning selected exactly one grid param set and recorded comparisons.
        tuning = self.model.tuning_metadata
        self.assertEqual(tuning["tuningVersion"], mo.TUNING_VERSION)
        self.assertEqual(len(tuning["hgbGridResults"]), 1)
        self.assertEqual(set(tuning["fallbackByStat"]), set(mo.STATS))
        self.assertEqual(set(tuning["fallbackComparison"]), set(mo.STATS))

    def test_later_fold_outcomes_do_not_change_earlier_dispersion(self):
        # Mutating fold-3 validation outcomes must not change fold-3 artifact.
        mutated = copy.deepcopy(self.fixture["outcomes"])
        for oid, outcome in mutated.items():
            if "2026-02-26" <= outcome["targetDate"] <= "2026-03-25":
                outcome["boxScore"]["stl"] = 5
                outcome["minutes"] = 41.0
        fixture2 = dict(self.fixture)
        fixture2["outcomes"] = mutated
        model2, _ = fit_fold_for_tests(fixture2, 3)
        self.assertEqual(self.model.dispersion, model2.dispersion)
        self.assertEqual(self.model.tuning_metadata["dispersionConfig"],
                         model2.tuning_metadata["dispersionConfig"])
        self.assertEqual(self.model.rare_event_calibration,
                         model2.rare_event_calibration)
        self.assertEqual(self.model.training_metadata["foldMembership"],
                         model2.training_metadata["foldMembership"])

    def test_no_earlier_oof_observations_explicit_fallback(self):
        # Construct rows all on one target date -> no earlier OOF splits.
        snapshot = mo.resolve_training_label_snapshot(
            self.fixture["outcomes"], cutoff=self.fold_block["staticFitCutoff"],
            revision_store=self.fixture["revisionStore"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        columns = mf.FEATURE_COLUMNS
        rows, _cases, _summary = mo._select_training_rows(
            self.fixture["cases"], snapshot["outcomes"], snapshot,
            cutoff=self.fold_block["staticFitCutoff"],
            feature_columns=columns, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True, require_input_provenance=True)
        single_date = min(row["targetDate"] for row in rows)
        single_rows = [row for row in rows if row["targetDate"] == single_date]
        self.assertTrue(single_rows)
        tuning, extra = mo.run_earlier_oof_tuning(
            single_rows, columns=columns,
            fold_cutoff=self.fold_block["staticFitCutoff"],
            scoring_weights=mr.PRIMARY_WEIGHTS, seed=7,
            base_params=dict(TINY_HGB_PARAMS), hgb_grid=TINY_HGB_GRID,
            shape_grid=TINY_SHAPE_GRID, earlier_oof_folds=2,
            exposure_fixtures=self.fixture["exposureFixtures"],
            exposure_samples=8, exposure_fallback="error")
        self.assertEqual(tuning["protocol"]["earlierOofSplits"], [])
        self.assertEqual(extra["earlierOofSplitMeta"]["reason"],
                         "insufficient_distinct_target_dates")
        for stat in mo.STATS:
            entry = tuning["dispersionConfig"]["stats"][stat]
            self.assertEqual(entry["pooledShape"], "inf")
            self.assertEqual(entry["selectionMethod"],
                             "no_earlier_oof_observations_default_poisson")
            self.assertEqual(tuning["fallbackByStat"][stat],
                             "role_pooled_prior")
            self.assertEqual(tuning["rareEventCalibration"][stat]["cases"], 0)

    def test_rare_event_calibration_math_and_prediction_probabilities(self):
        means = np.asarray([[0.2, 0.5, 0.9], [1.5, 2.0, 2.5],
                            [0.0, 0.1, 0.2]])
        actuals = np.asarray([0.0, 2.0, 0.0])
        weights = np.asarray([1.0, 2.0, 0.5])
        groups = ["starter:established_20_plus", "starter:established_20_plus",
                  "bench:developing_5_19"]
        selection = mo.mc.select_dispersion_grid(
            "stl", means, actuals, weights, groups,
            grid=TINY_SHAPE_GRID)
        calibration = mo._rare_event_calibration(
            means, actuals, weights, groups, selection)
        shape_labels = [selection["groupShapes"].get(group,
                                                     selection["pooledShape"])
                        for group in groups]
        shape_arr = np.asarray([mc.shape_value(label)
                                for label in shape_labels], dtype=float)
        p1, p2 = mc._mixture_zero_one_probs(means, shape_arr)
        p1 = np.clip(p1, 0.0, 1.0)
        p2 = np.clip(np.minimum(p2, p1), 0.0, 1.0)
        total = weights.sum()
        self.assertAlmostEqual(
            calibration["p1Plus"]["predictedMean"],
            float(np.sum(weights * p1) / total), places=10)
        self.assertAlmostEqual(
            calibration["p1Plus"]["observedRate"],
            float(np.sum(weights * (actuals >= 1)) / total), places=10)
        self.assertAlmostEqual(
            calibration["p2Plus"]["predictedMean"],
            float(np.sum(weights * p2) / total), places=10)
        self.assertAlmostEqual(
            calibration["p1Plus"]["brier"],
            float(np.sum(weights * (p1 - (actuals >= 1)) ** 2) / total),
            places=10)
        self.assertAlmostEqual(
            calibration["p2Plus"]["brier"],
            float(np.sum(weights * (p2 - (actuals >= 2)) ** 2) / total),
            places=10)
        self.assertTrue(np.all(p2 <= p1 + 1e-12))
        self.assertTrue(calibration["p1Plus"]["logLoss"] >= 0)
        self.assertEqual(sum(b["cases"]
                             for b in calibration["p1Plus"]["reliabilityBins"]),
                         len(actuals))
        # Prediction analytic P(1+)/P(2+) match large-draw empirical mixture.
        model, _block = self.model, self.fold_block
        case = next(c for c in self.fixture["cases"]
                    if "2026-02-26" <= c["targetDate"] <= "2026-03-25")
        large_exposure = mo.build_a09c_synthetic_exposure(
            case, draw_count=3000, seed=case["seed"])
        out = model.predict_counts(
            case, large_exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            meta = out["metadata"]["perStat"][stat]
            draws = np.asarray(out["counts"][stat])
            self.assertTrue(0.0 <= meta["predictedP1Plus"] <= 1.0)
            self.assertTrue(0.0 <= meta["predictedP2Plus"] <= 1.0)
            self.assertLessEqual(meta["predictedP2Plus"],
                                 meta["predictedP1Plus"] + 1e-12)
            self.assertAlmostEqual(meta["predictedP1Plus"],
                                   float(np.mean(draws >= 1)), delta=0.06)
            self.assertAlmostEqual(meta["predictedP2Plus"],
                                   float(np.mean(draws >= 2)), delta=0.06)


class IntegerIdentitiesScoringAndDeterminismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        cls.model, _ = fit_fold_for_tests(cls.fixture, 1)

    def _case_and_exposure(self):
        case = next(c for c in self.fixture["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        exposure = self.fixture["exposureFixtures"][case["caseId"]]
        return case, exposure

    def test_integer_bounds_separate_rebounds_and_box_identities(self):
        model = self.model
        case, exposure = self._case_and_exposure()
        out = model.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            draws = out["counts"][stat]
            self.assertEqual(draws.dtype, np.int64)
            self.assertTrue(np.all(draws >= 0))
            self.assertEqual(len(draws), exposure["drawCount"])
            np.testing.assert_array_equal(
                draws, np.asarray(out["boxScoreDraws"][stat]))
        # Separate oreb/dreb identities; rebounds computed as oreb + dreb.
        oreb = np.asarray(out["boxScoreDraws"]["oreb"])
        dreb = np.asarray(out["boxScoreDraws"]["dreb"])
        reb = np.asarray(out["boxScoreDraws"]["reb"])
        np.testing.assert_array_equal(reb, oreb + dreb)
        self.assertNotIn("reb", model.models)
        self.assertNotIn("reb", model.modes)
        self.assertNotIn("trb", model.models)
        self.assertEqual(set(model.modes), set(mo.STATS))
        self.assertEqual(set(out["componentOutput"]["boxScoreDraws"]),
                         set(model_module.COUNTS) | {"reb"})
        # Component contract, aligned minutes/scenario ids and A16a scoring.
        component = out["componentOutput"]
        validated = mr.validate_candidate_output(
            component, case, draw_count=exposure["drawCount"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=case["seed"], allow_rescore=True)
        self.assertTrue(validated["valid"])
        self.assertEqual(component["scenarioIds"], exposure["scenarioIds"])
        np.testing.assert_allclose(out["minutesDraws"],
                                   exposure["gameMinutes"])
        rescored = sl.score_box_arrays(
            out["boxScoreDraws"], mr.PRIMARY_WEIGHTS,
            minutes=np.asarray(exposure["gameMinutes"], dtype=float))
        np.testing.assert_allclose(out["scoreDraws"], rescored, atol=1e-9)
        # Base fields cannot inject owned count or rebound fields.
        n = exposure["drawCount"]
        base = {
            "pts": np.full(n, 20, dtype=int),
            "fgm": np.full(n, 8, dtype=int),
            "fga": np.full(n, 16, dtype=int),
            "fg3m": np.full(n, 2, dtype=int),
            "fg3a": np.full(n, 5, dtype=int),
            "ftm": np.full(n, 2, dtype=int),
            "fta": np.full(n, 2, dtype=int),
            "pf": np.full(n, 2, dtype=int),
            "tf": np.zeros(n, dtype=int),
            "ff": np.zeros(n, dtype=int),
        }
        fields = mc.assemble_box_fields(out["counts"], n, base_fields=base)
        np.testing.assert_array_equal(fields["reb"],
                                      fields["oreb"] + fields["dreb"])
        for forbidden in ("oreb", "dreb", "reb", "trb", "tov", "ast"):
            with self.assertRaises(ValueError):
                mc.assemble_box_fields(
                    out["counts"], n, base_fields={
                        forbidden: np.zeros(n, dtype=int)})
        # Near-zero exposure yields zero counts within bounds; huge conditional
        # mean remains bounded nonnegative int64.
        tiny = mo.build_a09c_synthetic_exposure(
            case, draw_count=8, seed=case["seed"])
        tiny_means = [0.0] * 8
        tiny.update({
            "gameMinutes": [0.001] * 8,
            "regulationMinutes": [0.001] * 8,
            "overtimeMinutes": [0.0] * 8,
            "scenarioIds": [f"{case['caseId']}::tiny::{i:04d}"
                            for i in range(8)],
        })
        tiny_out = model.predict_counts(
            case, tiny, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            self.assertTrue(np.all(tiny_out["counts"][stat] >= 0))
            self.assertTrue(np.any(tiny_out["counts"][stat] == 0))
        huge = mc.gamma_poisson_draws(
            np.full(4, 1e18), 2.0, np.random.default_rng(3))
        self.assertEqual(huge.dtype, np.int64)
        self.assertTrue(np.all(huge >= 0))
        # Zero-stat training falls back to role-pooled prior explicitly.
        zero_fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, zero_stat="blk")
        zero_model, _ = fit_fold_for_tests(zero_fixture, 1)
        self.assertEqual(zero_model.modes["blk"], "role_pooled_prior")
        self.assertTrue(zero_model.stat_metadata["blk"]["zeroTarget"])
        zero_case = next(c for c in zero_fixture["cases"]
                         if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        zero_out = zero_model.predict_counts(
            zero_case, zero_fixture["exposureFixtures"][zero_case["caseId"]],
            seed=zero_case["seed"], scoring_weights=mr.PRIMARY_WEIGHTS)
        blk_draws = zero_out["counts"]["blk"]
        self.assertTrue(np.all(blk_draws >= 0))
        self.assertEqual(blk_draws.dtype, np.int64)
        blk_meta = zero_out["metadata"]["perStat"]["blk"]
        self.assertTrue(blk_meta["fallback"])
        self.assertIn("zero_training_target", blk_meta["fallbackReason"])
        self.assertEqual(blk_meta["denominator"],
                         "per_minute_role_pooled_prior")

    def test_deterministic_draws_streams_and_artifact_reproducibility(self):
        model = self.model
        case, exposure = self._case_and_exposure()
        seed = case["seed"]
        first = model.predict_counts(
            case, exposure, seed=seed, scoring_weights=mr.PRIMARY_WEIGHTS)
        second = model.predict_counts(
            copy.deepcopy(case), copy.deepcopy(exposure), seed=seed,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            np.testing.assert_array_equal(first["counts"][stat],
                                          second["counts"][stat])
        other_seed = model.predict_counts(
            case, exposure, seed=seed + 1,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(np.array_equal(
            first["counts"]["stl"], other_seed["counts"]["stl"]))
        # Removing one boosted head does not perturb unrelated stat streams.
        boosted_stat = next(
            stat for stat in mo.STATS
            if model.modes[stat] == "boosted_poisson")
        mutated = copy.deepcopy(model)
        mutated.modes[boosted_stat] = "role_pooled_prior"
        mutated.models.pop(boosted_stat, None)
        after = mutated.predict_counts(
            case, exposure, seed=seed, scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            if stat == boosted_stat:
                self.assertFalse(np.array_equal(
                    first["counts"][stat], after["counts"][stat]))
            else:
                np.testing.assert_array_equal(
                    first["counts"][stat], after["counts"][stat])
        # Stat stream tags are explicit and distinct.
        self.assertEqual(len(set(mc.STAT_STREAM_TAGS.values())),
                         len(mo.STATS))
        for mapping in (mc.BASELINE_ROLE_STREAM_TAGS,
                        mc.BASELINE_HIST_STREAM_TAGS,
                        mc.OPPORTUNITY_DENOM_STREAM_TAGS):
            self.assertEqual(set(mapping), set(mo.STATS))
            self.assertEqual(len(set(mapping.values())), len(mo.STATS))
        # Order independence: predicting another case in between does not
        # perturb this case's stream.
        other_case = next(
            c for c in self.fixture["cases"]
            if c["caseId"] != case["caseId"] and
            "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        _ = model.predict_counts(
            other_case, self.fixture["exposureFixtures"][other_case["caseId"]],
            seed=other_case["seed"], scoring_weights=mr.PRIMARY_WEIGHTS)
        repeated = model.predict_counts(
            case, exposure, seed=seed, scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            np.testing.assert_array_equal(first["counts"][stat],
                                          repeated["counts"][stat])
        # Artifact save is byte-reproducible with fixed execution timestamp and
        # load reproduces draws exactly.
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            manifest_a = model.save_artifact(dir_a)
            manifest_b = model.save_artifact(dir_b)
            self.assertEqual(manifest_a["manifestSha256"],
                             manifest_b["manifestSha256"])
            for name in ("payload.json", "arrays.npz",
                         "artifact_manifest.json"):
                self.assertEqual((dir_a / name).read_bytes(),
                                 (dir_b / name).read_bytes())
            loaded, manifest = mo.load_fold_artifact(dir_a)
            self.assertEqual(manifest["manifestSha256"],
                             manifest_a["manifestSha256"])
            loaded_out = loaded.predict_counts(
                case, exposure, seed=seed, scoring_weights=mr.PRIMARY_WEIGHTS)
            for stat in mo.STATS:
                np.testing.assert_array_equal(
                    first["counts"][stat], loaded_out["counts"][stat])
            self.assertEqual(loaded.training_metadata["foldMembership"],
                             model.training_metadata["foldMembership"])

    def test_scoring_rules_ties_negative_bonuses_and_arithmetic(self):
        # A complete coherent line with 40+ points, 15+ assists, 20+ rebounds
        # exercises td/dd and all scoring bonuses; counts/points identities are
        # validated centrally by A16a.
        line = {
            "pts": 40, "fgm": 16, "fga": 28, "fg3m": 5, "fg3a": 10,
            "ftm": 3, "fta": 4, "oreb": 8, "dreb": 12, "ast": 15,
            "stl": 2, "blk": 1, "tov": 3, "pf": 2, "tf": 0, "ff": 0,
        }
        canonical = sl.validate_scoring_line(line)
        self.assertEqual(canonical["oreb"] + canonical["dreb"], 20)
        self.assertEqual(canonical["pts"], 2 * canonical["fgm"] +
                         canonical["fg3m"] + canonical["ftm"])
        self.assertEqual(canonical["ast"], 15)
        boxes = {field: np.asarray([canonical[field]], dtype=np.int64)
                 for field in model_module.COUNTS}
        minutes = np.asarray([32.5], dtype=float)
        for weights in (mr.PRIMARY_WEIGHTS, mr.ALTERNATE_WEIGHTS,
                        mr.MINUTE_WEIGHTS):
            rescored = sl.score_box_arrays(
                boxes, weights, minutes=minutes)
            expected = float(model_module.score(
                {**canonical, **({"min": 32.5}
                                 if sl.requires_minutes(weights) else {})},
                weights))
            self.assertAlmostEqual(float(rescored[0]), expected, places=9)
        # Primary score includes td/dd + pt40 + ast15 + reb20 bonuses.
        primary = float(sl.score_box_arrays(
            boxes, mr.PRIMARY_WEIGHTS, minutes=minutes)[0])
        no_bonus_line = dict(canonical)
        no_bonus_line.update({"pts": 20, "fgm": 8, "fg3m": 1, "ftm": 3,
                              "oreb": 4, "dreb": 5, "ast": 9})
        no_bonus = float(model_module.score(no_bonus_line, mr.PRIMARY_WEIGHTS))
        self.assertNotAlmostEqual(primary, no_bonus)
        self.assertGreater(primary, 30.0)
        # Negative discipline/turnover weights and exact Decimal rounding.
        negative_weights = {"to": -1.0, "tf": -0.5, "ff": -1.0}
        negative_line = {"pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
                         "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
                         "stl": 0, "blk": 0, "tov": 2, "pf": 0, "tf": 1,
                         "ff": 1}
        value = float(model_module.score(negative_line, negative_weights))
        self.assertLess(value, 0.0)
        self.assertAlmostEqual(
            value, -3.5, places=9)
        decimal_score = float(model_module.score(
            {"pts": 10, "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 2, "ftm": 1,
             "fta": 2, "oreb": 1, "dreb": 3, "ast": 2, "stl": 1, "blk": 0,
             "tov": 1, "pf": 2, "tf": 0, "ff": 0, "min": 32.25},
            {"min": 0.1, "pts": 1.0}))
        self.assertAlmostEqual(decimal_score, 13.23, places=9)
        # Impossible two-point line / wrong points identity rejected.
        with self.assertRaises(sl.ScoringLineError):
            sl.validate_scoring_line({
                "pts": 10, "fgm": 5, "fga": 5, "fg3m": 0, "fg3a": 4,
                "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
                "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": 0, "ff": 0})
        # Strict tie rule: FPTS == threshold does not beat.
        draws = np.asarray([22.0, 22.0, 22.01, 22.0])
        probabilities = mr.threshold_probabilities(
            draws, np.asarray([22.0]), strict=True)
        self.assertAlmostEqual(float(probabilities[22.0]), 0.25, places=12)
        metrics = mr.case_score_metrics(
            draws, 22.0, np.asarray([22.0]), strict=True)
        self.assertAlmostEqual(
            metrics["strictBeatProbabilities"][22.0], 0.25, places=12)
        self.assertAlmostEqual(metrics["strictBeatBrier"], 0.0625,
                               places=12)
        # Count-head output scored with coherent base fields matches A16a
        # rescore under primary and minute weights.
        model = self.model
        case, exposure = self._case_and_exposure()
        n = exposure["drawCount"]
        base = {
            "pts": np.full(n, 20, dtype=int),
            "fgm": np.full(n, 8, dtype=int),
            "fga": np.full(n, 16, dtype=int),
            "fg3m": np.full(n, 2, dtype=int),
            "fg3a": np.full(n, 5, dtype=int),
            "ftm": np.full(n, 2, dtype=int),
            "fta": np.full(n, 2, dtype=int),
            "pf": np.full(n, 2, dtype=int),
            "tf": np.zeros(n, dtype=int),
            "ff": np.zeros(n, dtype=int),
        }
        out = model.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, base_fields=base)
        component = out["componentOutput"]
        mr.validate_candidate_output(
            component, case, draw_count=n,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=case["seed"], allow_rescore=True)
        expected = sl.score_box_arrays(
            out["boxScoreDraws"], mr.PRIMARY_WEIGHTS,
            minutes=np.asarray(exposure["gameMinutes"], dtype=float))
        np.testing.assert_allclose(out["scoreDraws"], expected, atol=1e-9)
        # Rescore same box under minute weights via component validation.
        minute_weights = dict(mr.MINUTE_WEIGHTS)
        rescored = sl.score_box_arrays(
            out["boxScoreDraws"], minute_weights,
            minutes=np.asarray(exposure["gameMinutes"], dtype=float))
        mr.validate_candidate_output(
            component, case, draw_count=n, scoring_weights=minute_weights,
            expected_seed=case["seed"], allow_rescore=True)
        self.assertEqual(len(rescored), n)


class OpportunityAndFallbackProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.empty_fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=False)
        cls.empty_model, _ = fit_fold_for_tests(cls.empty_fixture, 1)
        cls.opp_fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        cls.opp_model, _ = fit_fold_for_tests(
            cls.opp_fixture, 1, opportunity_min_rows=4)

    def test_empty_opportunity_table_explicit_per_minute_fallback(self):
        model = self.empty_model
        self.assertFalse(model.opportunity_table_available)
        summary = model.training_metadata["opportunity"]
        self.assertFalse(summary["tableAvailable"])
        self.assertEqual(summary["reason"], "opportunity_table_empty")
        self.assertEqual(summary["perMinuteFallbackReason"],
                         "opportunity_table_empty_per_minute_fallback")
        self.assertFalse(summary["verifiedAvailable"])
        self.assertEqual(set(summary["verifiedRowsByStat"]), set(mo.STATS))
        self.assertTrue(all(value == 0 for value in
                            summary["verifiedRowsByStat"].values()))
        for stat in mo.STATS:
            entry = model.opportunity_metadata[stat]
            self.assertFalse(entry["available"])
            self.assertFalse(entry["opportunity_available"])
            self.assertEqual(entry["denominator"], "per_minute")
            self.assertTrue(entry["perMinuteFallbackRetained"])
            if stat != "tov":
                self.assertEqual(
                    entry["reason"],
                    "opportunity_table_empty_per_minute_fallback")
            else:
                self.assertEqual(
                    entry["reason"],
                    "no_verified_opportunity_denominator_defined")
        case = next(c for c in self.empty_fixture["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        out = model.predict_counts(
            case, self.empty_fixture["exposureFixtures"][case["caseId"]],
            seed=case["seed"], scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(out["metadata"]["opportunityTableAvailable"])
        for stat in mo.STATS:
            meta = out["metadata"]["perStat"][stat]
            self.assertFalse(meta["opportunity_available"])
            self.assertFalse(meta["opportunity_used"])
            self.assertTrue(meta["per_minute_fallback"])
            self.assertEqual(meta["denominator"],
                             "per_minute_role_pooled_prior"
                             if meta["fallback"] else "per_minute")
            self.assertTrue(meta["opportunityFallbackReason"])
            opp_meta = out["metadata"]["opportunity"][stat]
            self.assertFalse(opp_meta["used"])
            self.assertFalse(opp_meta["available"])
            self.assertTrue(opp_meta["denominator"].startswith("per_minute"))
        # Target-game opportunity fields never affect predictions.
        altered = copy.deepcopy(case)
        altered["opportunityExposure"] = {
            "potentialAssists": 99.0, "reboundChances": 99.0,
            "opponentLiveBallTurnovers": 99.0, "opponentNearRimFga": 99.0}
        altered["opportunityVerified"] = True
        altered_out = model.predict_counts(
            altered, self.empty_fixture["exposureFixtures"][case["caseId"]],
            seed=case["seed"], scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            np.testing.assert_array_equal(out["counts"][stat],
                                          altered_out["counts"][stat])

    def test_verified_opportunity_heads_and_case_fallback_provenance(self):
        model = self.opp_model
        self.assertTrue(model.opportunity_table_available)
        summary = model.training_metadata["opportunity"]
        self.assertTrue(summary["tableAvailable"])
        self.assertTrue(summary["verifiedAvailable"])
        self.assertEqual(summary["source"],
                         "outcome_opportunity_exposure_as_of_fit_cutoff")
        for stat in ("oreb", "dreb", "ast", "stl", "blk"):
            entry = model.opportunity_summary()[stat]
            self.assertTrue(entry["available"])
            self.assertEqual(entry["verifiedRows"], 42)
            self.assertTrue(entry["targetGameOpportunitiesUsedAsPredictors"]
                            is False)
            self.assertTrue(entry["originValidatedAtCutoff"])
        self.assertFalse(model.opportunity_summary()["tov"]["available"])
        self.assertEqual(model.opportunity_summary()["tov"]["denominator"],
                         "per_minute")
        case = next(c for c in self.opp_fixture["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        exposure = self.opp_fixture["exposureFixtures"][case["caseId"]]
        out = model.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(out["metadata"]["opportunityTableAvailable"])
        usable_opportunity = []
        for stat in mo.STATS:
            meta = out["metadata"]["perStat"][stat]
            if stat == "tov":
                self.assertFalse(meta["opportunity_available"])
                self.assertFalse(meta["opportunity_used"])
                continue
            self.assertTrue(meta["opportunity_available"])
            if meta["opportunity_used"]:
                usable_opportunity.append(stat)
                self.assertFalse(meta["per_minute_fallback"])
                self.assertEqual(meta["denominator"],
                                 mc.OPPORTUNITY_SPECS[stat]["denominator"])
                self.assertTrue(meta["opportunity_evidence_available_for_case"])
        self.assertTrue(usable_opportunity)
        # Case lacking pregame opportunity evidence falls back to per-minute
        # while the model-level opportunity evidence remains available.
        missing_opp_case = copy.deepcopy(case)
        missing_opp_case["features"] = mo.synthetic_feature_vector(
            30.0, role="starter", opportunity=False)
        missing_opp_case["inputProvenance"] = (
            source_complete_provenance_for_case(missing_opp_case))
        missing_opp_case["pointInTime"] = mf.validate_case_input_provenance(
            missing_opp_case["inputProvenance"],
            origin=missing_opp_case["origin"], require_authoritative=True,
            allow_diagnostic=False, raise_on_leakage=True,
            require_identity=True,
            expected_identity={
                "playerId": missing_opp_case["playerId"],
                "gameId": missing_opp_case["gameId"],
                "targetDate": missing_opp_case["targetDate"]},
            case=missing_opp_case)
        missing_out = model.predict_counts(
            missing_opp_case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in usable_opportunity:
            meta = missing_out["metadata"]["perStat"][stat]
            self.assertTrue(meta["opportunity_available"])
            self.assertFalse(meta["opportunity_used"])
            self.assertTrue(meta["per_minute_fallback"])
            self.assertEqual(meta["denominator"], "per_minute")
            self.assertIn("case_opportunity_evidence_unavailable",
                          meta["opportunityFallbackReason"])

    def test_opportunity_availability_cutoff_and_stale_evidence_rejected(self):
        fixture = self.opp_fixture
        # Move numeric opportunity availability after fold-1 cutoff; heads must
        # not fit from origin-invalid evidence.
        stale_outcomes = copy.deepcopy(fixture["outcomes"])
        for outcome in stale_outcomes.values():
            if "2026-01-01" <= outcome["targetDate"] <= "2026-01-28":
                continue
            outcome["opportunityAvailableFrom"] = (
                outcome["targetDate"] + "T12:00:00+00:00")
            outcome["opportunityAvailableFrom"] = "2026-12-26T00:00:00+00:00"
        stale_fixture = dict(fixture)
        stale_fixture["outcomes"] = stale_outcomes
        stale_model, _ = fit_fold_for_tests(
            stale_fixture, 1, opportunity_min_rows=4)
        self.assertTrue(all(
            not entry["available"]
            for entry in stale_model.opportunity_summary().values()))
        for stat in ("oreb", "dreb", "ast", "stl", "blk"):
            self.assertFalse(
                stale_model.opportunity_summary()[stat]["available"])
        # Date-only opportunity availability is rejected as non-authoritative.
        date_only = copy.deepcopy(next(iter(fixture["outcomes"].values())))
        date_only["opportunityAvailableFrom"] = date_only["targetDate"]
        value, reason = mo.extract_verified_opportunity_exposure(
            date_only, "oreb", cutoff="2025-12-25T11:59:59.999999+00:00")
        self.assertIsNone(value)
        self.assertEqual(
            reason,
            "verified_opportunity_date_only_availability_non_authoritative")
        # Missing availability timestamp rejected, never assumed.
        no_timestamp = copy.deepcopy(date_only)
        no_timestamp.pop("opportunityAvailableFrom", None)
        no_timestamp.pop("opportunityAvailableAt", None)
        if isinstance(no_timestamp.get("opportunityEvidence"), dict):
            no_timestamp["opportunityEvidence"].pop("observedAt", None)
        value, reason = mo.extract_verified_opportunity_exposure(
            no_timestamp, "oreb", cutoff="2025-12-25T11:59:59.999999+00:00")
        self.assertIsNone(value)
        self.assertEqual(
            reason, "verified_opportunity_missing_availability_timestamp")
        # Unverified opportunity rows are rejected.
        unverified = copy.deepcopy(next(iter(fixture["outcomes"].values())))
        unverified["opportunityVerified"] = False
        value, reason = mo.extract_verified_opportunity_exposure(
            unverified, "oreb", cutoff="2025-12-25T11:59:59.999999+00:00")
        self.assertIsNone(value)
        self.assertEqual(reason, "verified_opportunity_not_marked_true")


class ArtifactVersionAndBundleVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        cls.model, cls.fold_block = fit_fold_for_tests(cls.fixture, 1)
        cls.tmp = tempfile.TemporaryDirectory(prefix="a09c-artifacts-")
        cls.artifact_dir = Path(cls.tmp.name) / "fold_1"
        cls.manifest = cls.model.save_artifact(cls.artifact_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _copy_artifact(self, tmp_path, name="art"):
        import shutil
        target = Path(tmp_path) / name
        shutil.copytree(self.artifact_dir, target)
        return target

    def _rewrite_artifact(self, artifact_dir, *, payload_mutator=None,
                          manifest_mutator=None):
        manifest_path = Path(artifact_dir) / "artifact_manifest.json"
        payload_path = Path(artifact_dir) / "payload.json"
        manifest = strict_loads(manifest_path.read_text(encoding="utf-8"))
        payload = strict_loads(payload_path.read_text(encoding="utf-8"))
        if payload_mutator:
            payload_mutator(payload)
        payload_text = json.dumps(
            payload, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"))
        payload_path.write_text(payload_text, encoding="utf-8")
        manifest["files"]["payload.json"] = _sha256_bytes(
            payload_path.read_bytes())
        if manifest_mutator:
            manifest_mutator(manifest)
        unsigned = {key: value for key, value in manifest.items()
                    if key != "manifestSha256"}
        manifest["manifestSha256"] = mo.canonical_sha256(unsigned)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                       indent=2) + "\n", encoding="utf-8")

    def test_artifact_verify_and_origin_validation(self):
        verified = mo.verify_fold_artifact(self.artifact_dir)
        self.assertTrue(verified["valid"])
        self.assertEqual(verified["fold"], 1)
        self.assertEqual(verified["artifactVersion"],
                         mo.FOLD_ARTIFACT_VERSION)
        self.assertEqual(verified["manifestSha256"],
                         self.manifest["manifestSha256"])
        self.assertEqual(verified["fitManifestSha256"],
                         mo.canonical_sha256(self.model.fit_manifest))
        self.assertTrue(verified["syntheticOnly"])
        self.assertFalse(verified["authoritative"])
        self.assertEqual(verified["modes"], self.model.modes)
        descriptor = self.model.component_descriptor()
        self.assertEqual(descriptor["bundleVersion"],
                         "part2-task8-component-bundle-2")
        self.assertEqual(descriptor["componentId"], "a09c_counts_fold_1")
        self.assertEqual(descriptor["fitManifestSha256"],
                         mo.canonical_sha256(self.model.fit_manifest))
        self.assertTrue(descriptor["outOfFold"])
        self.assertTrue(descriptor["syntheticOnly"])
        self.assertTrue(descriptor["notRealOof"])
        self.assertFalse(descriptor["provenance"]["laterFoldOutcomesUsed"])
        self.assertFalse(descriptor["provenance"][
            "validationOutcomesUsedForFit"])
        # Origin validation: stale origin rejected; valid origin accepted.
        with self.assertRaises(ValueError):
            mo.load_fold_artifact(
                self.artifact_dir, origin="2025-12-25T11:59:59+00:00")
        case = next(c for c in self.fixture["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        loaded, manifest = mo.load_fold_artifact(
            self.artifact_dir, origin=case["origin"],
            target_date=case["targetDate"])
        self.assertEqual(loaded.fold, 1)
        self.assertEqual(manifest["manifestSha256"],
                         self.manifest["manifestSha256"])
        # Evaluated training outcome overlap rejected at load time.
        training_oid = self.model.training_metadata["foldMembership"][
            "includedOutcomeIds"][0]
        with self.assertRaises(ValueError):
            mo.load_fold_artifact(
                self.artifact_dir, origin=case["origin"],
                target_date=case["targetDate"],
                evaluated_outcome_ids=[training_oid])
        # Authoritative load rejects synthetic fixture artifact.
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mo.load_fold_artifact(
                self.artifact_dir, require_authoritative=True)
        self.assertEqual(context.exception.reason, "non_authoritative_fit")
        # Legacy task 6 versions are rejected.
        for version in ("part2-task6-ml-counts-2", "part2-task6-counts-2"):
            with tempfile.TemporaryDirectory() as tmp:
                legacy = self._copy_artifact(tmp, f"legacy_{version}")
                self._rewrite_artifact(
                    legacy,
                    payload_mutator=lambda payload, v=version: payload.update(
                        {"moduleVersion": v}))
                with self.assertRaisesRegex(ValueError,
                                            "unsupported fold count module"):
                    mo.load_fold_artifact(legacy)

    def test_artifact_tamper_and_version_rejection(self):
        # Payload tamper rejected by artifact hash verification.
        with tempfile.TemporaryDirectory() as tmp:
            tampered = self._copy_artifact(tmp, "tampered")
            payload_path = tampered / "payload.json"
            payload_path.write_text(
                payload_path.read_text(encoding="utf-8") + " ",
                encoding="utf-8")
            with self.assertRaises(ValueError):
                mo.load_fold_artifact(tampered)
        # Arrays tamper rejected.
        with tempfile.TemporaryDirectory() as tmp:
            tampered = self._copy_artifact(tmp, "arrays")
            array_path = tampered / "arrays.npz"
            raw = bytearray(array_path.read_bytes())
            raw[-1] = (raw[-1] + 1) % 256
            array_path.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                mo.load_fold_artifact(tampered)
        # Structured version/kind rejection with consistent hashes.
        with tempfile.TemporaryDirectory() as tmp:
            base = self._copy_artifact(tmp, "base")
            for field, value, match in (
                    ("foldArtifactVersion",
                     "goal-corrective-a09c-fold-count-artifact-0",
                     "unsupported fold count artifact version"),
                    ("artifactKind", "part2-task6-count-head-artifact-1",
                     "not an A09c fold count-head artifact"),
                    ("moduleVersion", "part2-task6-ml-counts-2",
                     "unsupported fold count module version")):
                target = Path(tmp) / f"bad_{field}"
                import shutil
                shutil.copytree(base, target)
                self._rewrite_artifact(
                    target,
                    payload_mutator=lambda payload, f=field, v=value:
                    payload.update({f: v}))
                with self.assertRaisesRegex(ValueError, match):
                    mo.load_fold_artifact(target)
        # Legacy artifact contract manifest rejected.
        with tempfile.TemporaryDirectory() as tmp:
            legacy = self._copy_artifact(tmp, "legacy_contract")
            manifest_path = legacy / "artifact_manifest.json"
            manifest = strict_loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            unsigned = {key: value for key, value in manifest.items()
                        if key != "manifestSha256"}
            manifest["manifestSha256"] = mo.canonical_sha256(unsigned)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises((ValueError, mr.ConsumerEvidenceError)):
                mo.load_fold_artifact(legacy)
        # Placeholder / stale feature contract artifacts rejected.
        with tempfile.TemporaryDirectory() as tmp:
            placeholder = Path(tmp) / "placeholder"
            mr.save_artifact(
                placeholder, {"artifactKind": mo.ARTIFACT_KIND},
                candidate_id=mo.CANDIDATE_ID,
                candidate_version=mo.CANDIDATE_VERSION,
                training_cutoff="unspecified",
                feature_version=mf.FEATURE_VERSION)
            with self.assertRaises((ValueError, mr.ConsumerEvidenceError)):
                mo.load_fold_artifact(placeholder)
        with tempfile.TemporaryDirectory() as tmp:
            stale_feature = self._copy_artifact(tmp, "stale_feature")
            self._rewrite_artifact(
                stale_feature,
                payload_mutator=lambda payload: payload.update(
                    {"featureVersion": "pit-ml-features-1"}),
                manifest_mutator=lambda manifest: manifest.update(
                    {"featureVersion": "pit-ml-features-1"}))
            with self.assertRaises(ValueError):
                mo.load_fold_artifact(stale_feature)

    def test_bundle_write_verify_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            written = mo.write_fold_bundle(
                bundle_dir, [(1, self.model)],
                [{"fold": 1, "status": "fitted"}],
                synthetic_only=True,
                generated_at_utc=FIXED_TIMESTAMP,
                metadata={"test": True})
            self.assertEqual(written["status"], "fitted")
            self.assertEqual(written["artifactCount"], 1)
            self.assertTrue((bundle_dir / "bundle_manifest.json").exists())
            self.assertTrue((bundle_dir / "SHA256SUMS").exists())
            verified = mo.verify_fold_bundle(bundle_dir)
            self.assertTrue(verified["valid"])
            self.assertEqual(verified["artifactCount"], 1)
            self.assertTrue(verified["syntheticOnly"])
            self.assertTrue(verified["notRealOof"])
            self.assertEqual(verified["status"], "fitted")
            self.assertIn(1, verified["models"])
            with self.assertRaises(mr.ConsumerEvidenceError):
                mo.verify_fold_bundle(
                    bundle_dir, require_authoritative=True)
            # Load model from bundle and compare draws.
            loaded_bundle = mo.load_fold_bundle(bundle_dir)
            model2 = loaded_bundle["models"][1]
            case = next(c for c in self.fixture["cases"]
                        if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
            exp = self.fixture["exposureFixtures"][case["caseId"]]
            out1 = self.model.predict_counts(
                case, exp, seed=case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
            out2 = model2.predict_counts(
                case, exp, seed=case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
            for stat in mo.STATS:
                np.testing.assert_array_equal(out1["counts"][stat],
                                              out2["counts"][stat])
            selected_fold, selected_model = mo.select_fold_for_case(
                loaded_bundle["models"], case)
            self.assertEqual(selected_fold, 1)
            self.assertEqual(selected_model.fold, 1)
            # Tampered bundle manifest rejected.
            tampered_manifest = Path(tmp) / "tampered_manifest"
            import shutil
            shutil.copytree(bundle_dir, tampered_manifest)
            manifest_path = tampered_manifest / "bundle_manifest.json"
            manifest = strict_loads(manifest_path.read_text(encoding="utf-8"))
            manifest["status"] = "partial"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                mo.verify_fold_bundle(tampered_manifest)
            # Tampered artifact payload rejected (also SHA256SUMS mismatch).
            tampered_artifact = Path(tmp) / "tampered_artifact"
            shutil.copytree(bundle_dir, tampered_artifact)
            payload_path = tampered_artifact / "fold_1" / "payload.json"
            payload_path.write_text(
                payload_path.read_text(encoding="utf-8") + "\n",
                encoding="utf-8")
            with self.assertRaises(ValueError):
                mo.verify_fold_bundle(tampered_artifact)
            # Missing artifact directory rejected.
            missing_artifact = Path(tmp) / "missing_artifact"
            shutil.copytree(bundle_dir, missing_artifact)
            shutil.rmtree(missing_artifact / "fold_1")
            with self.assertRaises(ValueError):
                mo.verify_fold_bundle(missing_artifact)
            # Legacy bundle version rejected even with recomputed manifest hash.
            legacy_bundle = Path(tmp) / "legacy_bundle"
            shutil.copytree(bundle_dir, legacy_bundle)
            legacy_manifest_path = legacy_bundle / "bundle_manifest.json"
            legacy_manifest = strict_loads(
                legacy_manifest_path.read_text(encoding="utf-8"))
            legacy_manifest["bundleVersion"] = \
                "goal-corrective-a09c-count-oof-bundle-0"
            unsigned = {key: value for key, value in legacy_manifest.items()
                        if key != "manifestSha256"}
            legacy_manifest["manifestSha256"] = mo.canonical_sha256(unsigned)
            legacy_manifest_path.write_text(
                json.dumps(legacy_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported bundle version"):
                mo.verify_fold_bundle(legacy_bundle)


def _sha256_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


class SyntheticIntegrationAndCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        cls.tmp = tempfile.TemporaryDirectory(prefix="a09c-bundle-")
        cls.bundle_dir = Path(cls.tmp.name) / "bundle"
        cls.result = mo.fit_fold_count_oof_bundle(
            cls.fixture["cases"], cls.fixture["outcomes"],
            output_dir=cls.bundle_dir,
            revision_store=cls.fixture["revisionStore"],
            exposure_fixtures=cls.fixture["exposureFixtures"],
            scoring_weights=mr.PRIMARY_WEIGHTS, seed=20261220,
            hgb_params=dict(TINY_HGB_PARAMS),
            hgb_grid=TINY_HGB_GRID, shape_grid=TINY_SHAPE_GRID,
            earlier_oof_folds=2, exposure_samples=8,
            synthetic_only=True, execution_timestamp=FIXED_TIMESTAMP,
            generated_at_utc=FIXED_TIMESTAMP)
        cls.loaded_bundle = mo.load_fold_bundle(cls.bundle_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_synthetic_six_fold_bundle_coverage_and_a09a_integration(self):
        result = self.result
        self.assertEqual(result["status"], "fitted")
        self.assertEqual(result["artifactCount"], 6)
        self.assertEqual(result["foldCount"], 6)
        bundle = result["bundle"]
        self.assertTrue(bundle["syntheticOnly"])
        self.assertTrue(bundle["notRealOof"])
        self.assertTrue(bundle["notRealEvidence"])
        self.assertEqual(bundle["evidenceKind"], mo.SYNTHETIC_EVIDENCE_KIND)
        self.assertEqual(bundle["featureVersion"], mf.FEATURE_VERSION)
        self.assertEqual(bundle["featureContractVersion"],
                         mf.CORRECTED_FEATURE_CONTRACT_VERSION)
        strict_loads(json.dumps(bundle))
        # Per-fold counts/coverage and mode/dispersion provenance exported.
        reports = result["foldReports"]
        self.assertEqual(len(reports), 6)
        training_counts = []
        for report in reports:
            self.assertEqual(report["status"], "fitted")
            self.assertTrue(report["staticFitCutoff"])
            self.assertGreater(report["trainingOutcomeCount"], 0)
            self.assertGreater(report["trainingCaseCount"], 0)
            self.assertTrue(report["allOutcomeWeightSumsOne"])
            self.assertFalse(report["opportunityTableAvailable"])
            self.assertEqual(set(report["modes"]), set(mo.STATS))
            self.assertEqual(set(report["dispersionSummary"]), set(mo.STATS))
            training_counts.append(report["trainingOutcomeCount"])
            evaluation = report["validationEvaluation"]
            self.assertTrue(evaluation["componentValidation"]["allValid"])
            self.assertGreater(evaluation["coverage"]["scoredCases"], 0)
            self.assertEqual(evaluation["syntheticOnly"], True)
            self.assertFalse(evaluation["artifactAuthoritative"])
            for stat in mo.STATS:
                stat_summary = evaluation["stats"][stat]
                self.assertGreater(stat_summary["cases"], 0)
                self.assertTrue(stat_summary["integerBoundsValid"])
                self.assertEqual(
                    stat_summary["rareEventMetrics"][
                        "predictedGreaterOrEqualP2PlusLeP1Plus"], True)
                self.assertIsNotNone(
                    stat_summary["rareEventMetrics"]["p1Plus"]["brier"])
            if report["fold"] in (5, 6):
                self.assertIsNotNone(
                    evaluation["stats"]["oreb"]["scoreMetrics"])
        self.assertEqual(training_counts, sorted(training_counts))
        self.assertLess(training_counts[0], training_counts[-1])
        # Folder/artifacts checksums and bundle verification.
        verified = mo.verify_fold_bundle(self.bundle_dir)
        self.assertTrue(verified["valid"])
        self.assertEqual(verified["status"], "fitted")
        self.assertEqual(verified["artifactCount"], 6)
        self.assertEqual(sorted(verified["models"]), [1, 2, 3, 4, 5, 6])
        # A09a shared exposure fixture inference through loaded fold models.
        validation_case = next(
            c for c in self.fixture["cases"]
            if "2026-10-29" <= c["targetDate"] <= "2026-11-30")
        fold, model = mo.select_fold_for_case(
            verified["models"], validation_case)
        self.assertEqual(fold, 6)
        exposure = self.fixture["exposureFixtures"][validation_case["caseId"]]
        out = model.predict_counts(
            validation_case, exposure, seed=validation_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(out["componentOutput"]["fold"], 6)
        self.assertTrue(mr.validate_candidate_output(
            out["componentOutput"], validation_case,
            draw_count=exposure["drawCount"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=validation_case["seed"],
            allow_rescore=True)["valid"])
        self.assertEqual(out["metadata"]["fold"], 6)
        self.assertEqual(out["metadata"]["exposure"]["source"],
                         mo.SYNTHETIC_EXPOSURE_SOURCE)
        # Wrong fold artifact refuses to predict out-of-window case.
        wrong_model = verified["models"][1]
        wrong = wrong_model.predict(
            validation_case, draw_count=exposure["drawCount"],
            seed=validation_case["seed"],
            metadata={"exposure": exposure})
        self.assertEqual(wrong["coverage"]["status"], "excluded")
        self.assertEqual(wrong["coverage"]["reasonCode"], "fold_violation")

    def test_cli_help_fit_verify_predict_and_blocker(self):
        help_proc = run_cli(["ml", "--help"])
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        for command in ("fit-counts-oof", "verify-counts-oof",
                        "predict-counts-oof"):
            self.assertIn(command, help_proc.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            input_path = tmp / "input.json"
            mo.write_count_oof_input(input_path, self.fixture)
            exposure_path = tmp / "exposures.json"
            exposure_path.write_text(
                json.dumps(self.fixture["exposureFixtures"]),
                encoding="utf-8")
            bundle_dir = tmp / "cli_bundle"
            output_path = tmp / "fit_output.json"
            proc = run_cli([
                "ml", "fit-counts-oof", "--input", str(input_path),
                "--output-dir", str(bundle_dir), "--exposure",
                str(exposure_path), "--folds", "1", "--hgb-grid", "3:2",
                "--shape-grid", "2,10,inf", "--max-iter", "2",
                "--synthetic-fixture", "--fixed-execution-timestamp",
                FIXED_TIMESTAMP, "--generated-at-utc", FIXED_TIMESTAMP,
                "--output", str(output_path),
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            fit_result = strict_loads(proc.stdout)
            self.assertEqual(fit_result["status"], "fitted")
            self.assertEqual(fit_result["artifactCount"], 1)
            self.assertTrue(output_path.exists())
            strict_loads(output_path.read_text(encoding="utf-8"))
            verify_proc = run_cli([
                "ml", "verify-counts-oof", "--bundle", str(bundle_dir)])
            self.assertEqual(verify_proc.returncode, 0, verify_proc.stderr)
            verify_result = strict_loads(verify_proc.stdout)
            self.assertTrue(verify_result["valid"])
            self.assertEqual(verify_result["status"], "fitted")
            self.assertTrue(verify_result["syntheticOnly"])
            # Predict fold-1 validation cases from the CLI bundle.
            val_cases = [
                c for c in self.fixture["cases"]
                if "2026-01-01" <= c["targetDate"] <= "2026-01-28"]
            cases_path = tmp / "val_cases.json"
            cases_path.write_text(json.dumps({"cases": val_cases,
                                              "outcomes": []}),
                                  encoding="utf-8")
            val_exposure_path = tmp / "val_exposures.json"
            val_exposure_path.write_text(json.dumps({
                c["caseId"]: self.fixture["exposureFixtures"][c["caseId"]]
                for c in val_cases}), encoding="utf-8")
            pred_output = tmp / "predictions.json"
            pred_proc = run_cli([
                "ml", "predict-counts-oof", "--bundle", str(bundle_dir),
                "--input", str(cases_path), "--exposure",
                str(val_exposure_path), "--fold", "1", "--output",
                str(pred_output),
            ])
            self.assertEqual(pred_proc.returncode, 0, pred_proc.stderr)
            pred_result = strict_loads(pred_proc.stdout)
            self.assertEqual(pred_result["casesSelected"], len(val_cases))
            self.assertEqual(pred_result["scoredCases"], len(val_cases))
            self.assertTrue(pred_result["componentValidation"]["allValid"])
            self.assertTrue(pred_output.exists())
            full_payload = strict_loads(
                pred_output.read_text(encoding="utf-8"))
            self.assertEqual(len(full_payload["outputs"]), len(val_cases))
            strict_loads(json.dumps(full_payload))
        # Blocked authoritative run: blank known_from revision rows yield no
        # eligible labels; record explicit blockers rather than fabricating.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fixture_rows = copy.deepcopy(self.fixture["revisionRows"])
            for row in fixture_rows:
                row.pop("known_from", None)
                row.pop("knownFrom", None)
            blocker_payload = {
                "metadata": {
                    "syntheticOnly": True, "notRealEvidence": True,
                    "notRealOof": True,
                },
                "cases": self.fixture["cases"],
                "outcomes": [self.fixture["outcomes"][oid]
                             for oid in sorted(self.fixture["outcomes"])],
                "revisionRows": fixture_rows,
                "exposureFixtures": self.fixture["exposureFixtures"],
            }
            input_path = tmp / "blocked_input.json"
            input_path.write_text(json.dumps(blocker_payload),
                                  encoding="utf-8")
            exposure_path = tmp / "exposures.json"
            exposure_path.write_text(
                json.dumps(self.fixture["exposureFixtures"]),
                encoding="utf-8")
            blocked_dir = tmp / "blocked_bundle"
            allow_proc = run_cli([
                "ml", "fit-counts-oof", "--input", str(input_path),
                "--output-dir", str(blocked_dir), "--exposure",
                str(exposure_path), "--folds", "1", "--hgb-grid", "3:2",
                "--shape-grid", "2,10,inf", "--max-iter", "2",
                "--synthetic-fixture", "--allow-blocked",
                "--skip-validation-evaluation",
            ])
            self.assertEqual(allow_proc.returncode, 0, allow_proc.stderr)
            blocked_result = strict_loads(allow_proc.stdout)
            self.assertEqual(blocked_result["status"], "blocked")
            self.assertEqual(blocked_result["artifactCount"], 0)
            blockers = blocked_result["bundle"]["blockers"]
            self.assertTrue(blockers)
            self.assertEqual(blockers[0]["blocker"]["code"],
                             "no_eligible_training_rows")
            self.assertEqual(
                blocked_result["bundle"]["expectedInputsForAuthoritativeRun"],
                list(mo.AUTHORITATIVE_INPUT_REQUIREMENTS))
            self.assertTrue((blocked_dir / "bundle_manifest.json").exists())
            self.assertFalse((blocked_dir / "fold_1").exists())
            # Without --allow-blocked the CLI fails closed with structured code.
            blocked_dir2 = tmp / "blocked_bundle2"
            fail_proc = run_cli([
                "ml", "fit-counts-oof", "--input", str(input_path),
                "--output-dir", str(blocked_dir2), "--exposure",
                str(exposure_path), "--folds", "1", "--hgb-grid", "3:2",
                "--shape-grid", "2,10,inf", "--max-iter", "2",
                "--synthetic-fixture", "--skip-validation-evaluation",
            ])
            self.assertEqual(fail_proc.returncode, 1)
            error = strict_loads(fail_proc.stderr)
            self.assertEqual(error["code"], "a09c_fold_fit_blocked")
            self.assertIn("expectedInputs", error["details"])

    def test_runner_rejects_missing_exposure_and_stale_evidence(self):
        # Bundle runner with exposure_fallback=error must record blocker rather
        # than silently synthesizing exposure for earlier OOF calibration.
        with tempfile.TemporaryDirectory() as tmp:
            partial_exposures = {
                case_id: fixture for case_id, fixture in
                list(self.fixture["exposureFixtures"].items())[:5]}
            result = mo.fit_fold_count_oof_bundle(
                self.fixture["cases"], self.fixture["outcomes"],
                output_dir=Path(tmp) / "bundle",
                revision_store=self.fixture["revisionStore"],
                folds=[fold_spec(1)],
                exposure_fixtures=partial_exposures,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                hgb_params=dict(TINY_HGB_PARAMS), hgb_grid=TINY_HGB_GRID,
                shape_grid=TINY_SHAPE_GRID, earlier_oof_folds=2,
                exposure_samples=8, exposure_fallback="error",
                synthetic_only=True, execution_timestamp=FIXED_TIMESTAMP,
                generated_at_utc=FIXED_TIMESTAMP,
                evaluate_validation=False)
            self.assertEqual(result["status"], "blocked")
            blocker = result["bundle"]["blockers"][0]["blocker"]
            self.assertEqual(blocker["code"], "missing_shared_exposure_fixture")
        # Non-authoritative input cannot produce an authoritative artifact.
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8)
        cases = copy.deepcopy(fixture["cases"])
        for case in cases:
            prov = copy.deepcopy(case["inputProvenance"])
            prov["inputs"][0]["evidenceQuality"] = "date_level_approximation"
            prov["authoritative"] = False
            prov["diagnosticOnly"] = True
            case["inputProvenance"] = prov
        with tempfile.TemporaryDirectory() as tmp:
            result = mo.fit_fold_count_oof_bundle(
                cases, fixture["outcomes"],
                output_dir=Path(tmp) / "bundle",
                revision_store=fixture["revisionStore"],
                folds=[fold_spec(1)],
                exposure_fixtures=fixture["exposureFixtures"],
                scoring_weights=mr.PRIMARY_WEIGHTS,
                hgb_params=dict(TINY_HGB_PARAMS), hgb_grid=TINY_HGB_GRID,
                shape_grid=TINY_SHAPE_GRID, earlier_oof_folds=2,
                exposure_samples=8, synthetic_only=False,
                execution_timestamp=FIXED_TIMESTAMP,
                generated_at_utc=FIXED_TIMESTAMP,
                evaluate_validation=False)
            self.assertEqual(result["status"], "blocked")
            blocker = result["bundle"]["blockers"][0]["blocker"]
            self.assertIn(blocker["code"],
                          ("no_eligible_training_rows",
                           "non_authoritative_fit_evidence",
                           "synthetic_real_evidence_conflict"))


if __name__ == "__main__":
    unittest.main()
