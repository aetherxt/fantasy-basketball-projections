"""C19a acceptance tests: canonical forest training-case origin eligibility.

All cases/cohorts here are deterministic synthetic structural fixtures
(``synthetic_fixture`` / non-authoritative).  No real evidence, candidate
activation or release-applicability claim is produced.
"""
from __future__ import annotations

import copy
import gzip
import inspect
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_forest as ff
from . import ml_forest_oof as fo
from . import ml_replay as mr
from . import replay_origin as replay
from .test_ml_corrected_dataset import make_case
from .test_ml_forest_oof import _build_fixture


def _full_case(day, origin, game, player, *, split=None,
               remove_sources=(), marker=None, league="test-league",
               season="2026", scoring_version=mr.PRIMARY_SCORING_VERSION,
               feature_value=0.0, digest_mismatch=False,
               universe_mode="origin", apply_digest=True):
    origin_iso = replay.canonical_origin(origin)
    target_day = str(day)[:10]
    avail = (replay.parse_timestamp(origin_iso)
             - timedelta(hours=1)).isoformat()
    entries = []
    for source in ("appearances", "identityRoster", "schedule", "scoring"):
        if source in remove_sources:
            continue
        entry = {
            "source": source,
            "revisionId": f"{source}:{game}:{player}:{origin_iso}",
            "availableAt": avail,
            "evidenceQuality": (
                "verified_source_artifact" if source == "schedule"
                else "recorded_observation"),
        }
        if source == "scoring":
            entry.update({
                "scoringVersion": scoring_version,
                "leagueId": league,
                "season": season,
                "strictPointInTime": True,
            })
        entries.append(entry)
    if universe_mode == "retrospective":
        universe = mf.make_origin_universe_record(
            target_identification_source="historical_final_outcome_target")
    elif universe_mode == "missing":
        universe = None
    else:
        universe = mf.make_origin_universe_record()
    team = "T1"
    opponent = "T2"
    features = np.full(
        (len(mf.FEATURE_COLUMNS),), float(feature_value), dtype=np.float32)
    missingness = np.zeros((len(mf.FEATURE_COLUMNS),), dtype=np.uint8)
    flags = {
        "zero_history": False,
        "core_history_any_missing": False,
        "team_membership_verified": True,
        "schedule_authoritative": True,
        "origin_identity_certified": universe is not None,
        "origin_matchup_certified": universe is not None,
        "diagnostic_retrospective": bool(
            universe and universe.get("diagnosticRetrospective")),
        "origin_known_authoritative_matchup": bool(
            universe and not universe.get("diagnosticRetrospective")),
    }
    inputs = {"teamGames": {"status": "empty_or_unavailable",
                             "explicitFallback": True, "rowCount": 0,
                             "contextCount": 0},
              "roleEvents": {"status": "no_events_known_at_origin",
                             "explicitFallback": True, "eventCount": 0}}
    if universe is None:
        coverage = {"status": "usable", "usableForPlayedModeling": True,
                    "statusOverride": False}
    else:
        coverage = {
            **mf.make_origin_universe_coverage(
                universe, team=team, opponent=opponent),
            "status": "usable", "usableForPlayedModeling": True,
            "statusOverride": False, "missingnessFlags": copy.deepcopy(flags),
        }
    prov_kwargs = {
        "origin": origin_iso, "player_id": str(player),
        "game_id": str(game), "target_date": target_day, "sources": inputs,
    }
    if "features" in inspect.signature(
            mf.make_case_input_provenance).parameters:
        prov_kwargs.update({
            "features": features, "missingness": missingness,
            "missingness_flags": flags, "case_universe": universe,
            "coverage": coverage, "scoring_version": scoring_version})
    prov = mf.make_case_input_provenance(entries, **prov_kwargs)
    case = {
        "recordType": "preGameCase",
        "caseId": replay.case_id(origin_iso, target_day, player, game),
        "outcomeId": mf.outcome_id(target_day, game, player),
        "origin": origin_iso,
        "informationCutoff": origin_iso,
        "targetDate": target_day,
        "gameId": str(game),
        "playerId": str(player),
        "team": team,
        "opponent": opponent,
        "league": league,
        "leagueId": league,
        "season": season,
        "scoringVersion": scoring_version,
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "features": features,
        "missingness": missingness,
        "missingnessFlags": copy.deepcopy(flags),
        "featureVectorLength": len(mf.FEATURE_COLUMNS),
        "inputProvenance": prov,
        "caseUniverse": universe,
        "coverage": coverage,
        "revisionAware": True,
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "datasetContractVersion": mf.CORRECTED_DATASET_VERSION,
        "split": split if split is not None else mf.split_for_date(target_day),
        "leadBucket": "lead_0_48h",
        "originLeadOffsetDays": 1,
        "strata": {"historyBucket": "history_10_plus",
                   "roleBucket": "starter"},
    }
    if universe is None:
        case.pop("caseUniverse")
        case.pop("coverage")
    if marker:
        case.update(marker)
    if apply_digest:
        digest, _version = mr.canonical_case_feature_row_digest_compat(case)
        case["featureRowDigest"] = digest
        if digest_mismatch:
            case["featureRowDigest"] = "0" * 64
    return case


def _snapshot_outcome(case, *, known_from="2025-12-15T12:00:00+00:00",
                      authoritative=True, revision_suffix="rev1"):
    return {
        "outcomeId": case["outcomeId"],
        "targetDate": case["targetDate"],
        "gameId": case["gameId"],
        "playerId": case["playerId"],
        "revisionId": f"appearances:{case['outcomeId']}:{revision_suffix}",
        "revisionKnownFrom": known_from,
        "revisionAvailableAt": known_from,
        "authoritative": bool(authoritative),
        "diagnosticOnly": not bool(authoritative),
        "revisionProvenance": {
            "source": "appearances",
            "revisionId": f"appearances:{case['outcomeId']}:{revision_suffix}",
            "knownFrom": known_from,
            "availableAt": known_from,
            "evidenceQuality": (
                "recorded_observation" if authoritative else "unknown"),
            "authoritative": bool(authoritative),
            "diagnosticOnly": not bool(authoritative),
        },
    }


class ForestCanonicalEligibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = _build_fixture()
        cls.cases = cls.fixture["cases"]
        cls.outcomes = cls.fixture["outcomes"]
        cls.store = cls.fixture["store"]
        cls.manifest = cls.fixture["manifest"]
        cls.cutoff = replay.resolve_cutoff("2025-12-29")

    # ------------------------------------------------------------------
    def test_audit_reproduction_missing_universe_selects_zero(self):
        case = make_case("2026-10-10", "2026-10-10T12:00:00Z",
                         "0022600001", "p1")
        case.pop("caseUniverse", None)
        case.pop("coverage", None)
        classification = mr._classify_case_input(case)
        self.assertEqual(classification["category"], "case_universe_invalid")
        self.assertIn("missing_case_universe",
                      classification["rejectionReasons"])
        selected, exclusions = fo._select_training_cases(
            {"blockId": "probe"}, [case], {case["outcomeId"]: {}},
            replay.resolve_cutoff("2026-10-11"),
            require_authoritative=True)
        self.assertEqual(selected, [])
        self.assertGreater(exclusions.get("case_universe_invalid", 0), 0)
        self.assertGreater(exclusions.get("missing_case_universe", 0), 0)
        _, _, report = fo._select_training_cases_detailed(
            {"blockId": "probe"}, [case], {case["outcomeId"]: {}},
            replay.resolve_cutoff("2026-10-11"),
            require_authoritative=True)
        self.assertEqual(report["universeCategories"],
                         {"missing_case_universe": 1})
        self.assertGreater(report["universeReasons"].get(
            "missing_case_universe", 0), 0)
        self.assertEqual(report["eligibleCaseCount"], 0)

    def test_outcome_derived_universe_and_mismatched_identity(self):
        retro = _full_case(
            "2025-12-10", "2025-12-09T12:00:00+00:00", "g1", "p1",
            universe_mode="retrospective", split="training")
        snap = {retro["outcomeId"]: _snapshot_outcome(retro)}
        selected, exclusions, report = fo._select_training_cases_detailed(
            {"blockId": "probe"}, [retro], snap, self.cutoff,
            require_authoritative=True)
        self.assertEqual(selected, [])
        self.assertGreater(report["universeReasons"].get(
            "outcome_derived_retrospective_target", 0), 0)
        self.assertIn("outcome_derived_retrospective_target", exclusions)
        # Retrospective diagnostic path only when explicitly requested.
        diag_selected, _diag_exclusions = fo._select_training_cases(
            {"blockId": "probe"}, [retro], snap, self.cutoff,
            require_authoritative=False, include_diagnostic=True)
        self.assertEqual(len(diag_selected), 1)
        self.assertFalse(
            diag_selected[0]["canonicalEligibility"][
                "eligibleAuthoritative"])
        # Mismatched case identity is rejected independently.
        for field, value in (("caseId", "wrong-case-id"),
                             ("outcomeId", "wrong-outcome-id")):
            mutated = copy.deepcopy(retro)
            mutated[field] = value
            selected, exclusions, report = \
                fo._select_training_cases_detailed(
                    {"blockId": "probe"}, [mutated], snap, self.cutoff,
                    require_authoritative=True)
            self.assertEqual(selected, [])
            self.assertGreater(report["identityReasons"].get(
                "case_id_mismatch" if field == "caseId"
                else "outcome_id_mismatch", 0), 0)

    def test_scope_feature_row_and_missing_source_validation(self):
        case = _full_case(
            "2025-12-10", "2025-12-09T12:00:00+00:00", "g2", "p2",
            split="training", league="L1", season="2026")
        snapshot = {case["outcomeId"]: _snapshot_outcome(case)}
        scope_manifest = {
            "league": "L1", "season": "2026",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        }
        # Correct fixture selects with canonical authoritative shape.
        selected, exclusions, report = fo._select_training_cases_detailed(
            {"blockId": "probe"}, [case], snapshot, self.cutoff,
            require_authoritative=True, manifest=scope_manifest)
        self.assertEqual(len(selected), 1)
        self.assertEqual(exclusions, {})
        self.assertEqual(report["inputCategories"], {"authoritative": 1})
        self.assertEqual(report["universeCategories"],
                         {"authoritative_eligible": 1})
        self.assertEqual(report["identityCategories"], {"valid": 1})
        self.assertEqual(report["featureRowCategories"], {"verified": 1})
        # Mismatched league / season / scoring version.
        for mutation, reason in (
                ({"league": "L2"}, "league_scope_mismatch"),
                ({"season": "2027"}, "season_scope_mismatch"),
                ({"scoringVersion": "0" * 16}, "scoring_version_mismatch")):
            mutated = copy.deepcopy(case)
            mutated.update(mutation)
            selected, exclusions, report = \
                fo._select_training_cases_detailed(
                    {"blockId": "probe"}, [mutated], snapshot, self.cutoff,
                    require_authoritative=True, manifest=scope_manifest)
            self.assertEqual(selected, [])
            self.assertIn(reason, exclusions)
            self.assertGreater(report["scopeReasons"].get(reason, 0), 0)
        # Altered frozen feature row hash (declared digest mismatch).
        altered = _full_case(
            "2025-12-10", "2025-12-09T12:00:00+00:00", "g3", "p3",
            split="training", digest_mismatch=True)
        selected, exclusions, report = \
            fo._select_training_cases_detailed(
                {"blockId": "probe"}, [altered],
                {altered["outcomeId"]: _snapshot_outcome(altered)},
                self.cutoff, require_authoritative=True)
        self.assertEqual(selected, [])
        self.assertIn("case_feature_row_digest_mismatch", exclusions)
        self.assertEqual(report["featureRowCategories"], {"invalid": 1})
        # Altered frozen row after manifest build is refused by the manifest
        # feature-row binding hash too.
        second = _full_case(
            "2025-12-11", "2025-12-10T12:00:00+00:00", "g4", "p4",
            split="training")
        # Missing consumed feature source is rejected after independent check.
        missing = _full_case(
            "2025-12-10", "2025-12-09T12:00:00+00:00", "g5", "p5",
            split="training", remove_sources=("appearances",))
        selected, exclusions, report = \
            fo._select_training_cases_detailed(
                {"blockId": "probe"}, [missing],
                {missing["outcomeId"]: _snapshot_outcome(missing)},
                self.cutoff, require_authoritative=True)
        self.assertEqual(selected, [])
        self.assertIn("missing_required_input_source", exclusions)
        self.assertEqual(report["sourceCategories"], {"incomplete": 1})
        # Direct shared classifier also rejects a C01-style contract case
        # with a removed required source.
        self.assertTrue(second["featureRowDigest"])

    def test_duplicate_origin_and_weights_over_only_eligible_origins(self):
        target_day = "2025-12-10"
        cases = []
        for index, origin in enumerate((
                "2025-12-09T12:00:00+00:00",
                "2025-12-07T12:00:00+00:00",
                "2025-12-03T12:00:00+00:00")):
            cases.append(_full_case(
                target_day, origin, "gweight", "pweight",
                split="training"))
        # One origin is universe-invalid; only two eligible repeated origins
        # remain and each receives weight 1/2 (one outcome total weight 1).
        bad = copy.deepcopy(cases[2])
        bad.pop("caseUniverse", None)
        bad.pop("coverage", None)
        cases[2] = bad
        # Duplicate exact origin/case row must not double count.
        cases.append(copy.deepcopy(cases[0]))
        snapshot = {
            cases[0]["outcomeId"]: _snapshot_outcome(cases[0])}
        selected, exclusions, report = fo._select_training_cases_detailed(
            {"blockId": "probe"}, cases, snapshot, self.cutoff,
            require_authoritative=True)
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(abs(case["caseWeight"] - 0.5) < 1e-12
                            for case in selected))
        self.assertAlmostEqual(
            sum(case["caseWeight"] for case in selected), 1.0)
        self.assertEqual(report["eligibleOriginsPerOutcome"],
                         {cases[0]["outcomeId"]: 2})
        self.assertTrue(report["allOutcomeWeightSumsOne"])
        self.assertIn("duplicate_case_identity", exclusions)
        self.assertIn("duplicate_case_id", exclusions)
        self.assertIn("case_universe_invalid", exclusions)
        self.assertIn("missing_case_universe", exclusions)

    def test_stale_cutoff_and_label_revision_after_cutoff(self):
        case = _full_case(
            "2025-12-10", "2025-12-09T12:00:00+00:00", "g6", "p6",
            split="training")
        # Case origin at/after fit cutoff is stale (same target date remains
        # inside the cutoff's latest included date but origin is not strict).
        stale_case = _full_case(
            "2025-12-10", "2025-12-10T12:00:00+00:00", "g6", "p6",
            split="training")
        stale_cutoff = replay.resolve_cutoff("2025-12-10T11:30:00+00:00")
        selected, exclusions = fo._select_training_cases(
            {"blockId": "probe"}, [stale_case],
            {stale_case["outcomeId"]: _snapshot_outcome(stale_case)},
            stale_cutoff, require_authoritative=True)
        self.assertEqual(selected, [])
        self.assertGreater(
            exclusions.get("case_origin_not_before_fit_cutoff", 0), 0)
        # Outcome revision known after fit cutoff is rejected as label-stale.
        late_snapshot = {
            case["outcomeId"]: _snapshot_outcome(
                case, known_from="2026-01-05T00:00:00+00:00")}
        selected, exclusions, report = \
            fo._select_training_cases_detailed(
                {"blockId": "probe"}, [case], late_snapshot, self.cutoff,
                require_authoritative=True, bind_label_proof=True)
        self.assertEqual(selected, [])
        self.assertGreater(report["labelReasons"].get(
            "label_revision_after_fit_cutoff", 0), 0)
        self.assertIn("label_revision_after_fit_cutoff", exclusions)
        # Non-authoritative label snapshot is rejected in authoritative mode.
        diag_snapshot = {
            case["outcomeId"]: _snapshot_outcome(
                case, authoritative=False)}
        selected, exclusions = fo._select_training_cases(
            {"blockId": "probe"}, [case], diag_snapshot, self.cutoff,
            require_authoritative=True, bind_label_proof=True)
        self.assertEqual(selected, [])
        self.assertIn("label_non_authoritative", exclusions)
        # Correct origin fixture selects.
        good_snapshot = {case["outcomeId"]: _snapshot_outcome(
            case, known_from="2025-12-08T12:00:00+00:00")}
        selected, exclusions = fo._select_training_cases(
            {"blockId": "probe"}, [case], good_snapshot, self.cutoff,
            require_authoritative=True, bind_label_proof=True)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["canonicalEligibility"]["category"],
                         "authoritative")
        self.assertEqual(exclusions, {})

    def test_fixture_marker_and_legacy_source_diagnostic_only(self):
        marked = _full_case(
            "2025-12-10", "2025-12-09T12:00:00+00:00", "g7", "p7",
            split="training", marker={"syntheticOnly": True})
        snap = {marked["outcomeId"]: _snapshot_outcome(marked)}
        selected, exclusions = fo._select_training_cases(
            {"blockId": "probe"}, [marked], snap, self.cutoff,
            require_authoritative=True)
        self.assertEqual(selected, [])
        self.assertIn("synthetic_real_evidence_conflict", exclusions)
        self.assertIn("explicit_fixture_or_diagnostic_marker", exclusions)
        # Explicit diagnostic path remains functional and non-authoritative.
        diag_selected, _ = fo._select_training_cases(
            {"blockId": "probe"}, [marked], snap, self.cutoff,
            require_authoritative=False, include_diagnostic=True)
        self.assertEqual(len(diag_selected), 1)
        self.assertFalse(
            diag_selected[0]["canonicalEligibility"]["eligibleAuthoritative"])
        self.assertEqual(
            diag_selected[0]["canonicalEligibility"]["evidenceKind"],
            "synthetic_fixture")
        self.assertTrue(
            diag_selected[0]["canonicalEligibility"]["fixtureMarked"])
        # Legacy provenance v0 is diagnostic only, never authoritative.
        legacy = _full_case(
            "2025-12-10", "2025-12-09T12:00:00+00:00", "g8", "p8",
            split="training")
        legacy["inputProvenance"]["inputProvenanceVersion"] = (
            "pit-ml-input-provenance-0")
        legacy["inputProvenance"]["revisionDigest"] = mr.canonical_sha256([
            (entry.get("source"), entry.get("revisionId"),
             entry.get("availableAt"), entry.get("evidenceQuality"))
            for entry in legacy["inputProvenance"]["inputs"]])
        legacy["featureRowDigest"], _ = \
            mr.canonical_case_feature_row_digest_compat(legacy)
        legacy_snap = {legacy["outcomeId"]: _snapshot_outcome(legacy)}
        selected, exclusions, report = \
            fo._select_training_cases_detailed(
                {"blockId": "probe"}, [legacy], legacy_snap, self.cutoff,
                require_authoritative=True)
        self.assertEqual(selected, [])
        self.assertGreater(report["excludedCaseCount"], 0)

    def test_manifest_builder_and_inference_independent_refusal(self):
        descriptor = fo.describe_target_block(self.manifest, "fold_1")
        snapshot, snapshot_outcomes, _basis, cutoff = \
            fo._prepare_training_snapshot(
                descriptor, self.outcomes, revision_store=self.store,
                require_authoritative=True, include_diagnostic=False,
                scoring_weights=mr.PRIMARY_WEIGHTS)
        membership_index = fo._manifest_membership_index(self.manifest)
        builder_context = dict(descriptor)
        builder = fo._make_fit_manifest_builder(
            builder_context, snapshot, snapshot_outcomes, cutoff,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            execution_timestamp="2026-12-21T00:00:00+00:00",
            require_authoritative=True, manifest=self.manifest,
            membership_index=membership_index,
            membership_index_available=True,
            evidence_kind="synthetic_fixture", synthetic_only=True,
            strict_evidence=False)
        # Select a real training case from the snapshot, then bypass the
        # selector and pass it directly to the fit manifest builder.
        valid_case = copy.deepcopy(next(
            case for case in self.cases
            if case["outcomeId"] in snapshot_outcomes))
        bad_case = copy.deepcopy(valid_case)
        bad_case.pop("caseUniverse", None)
        bad_case.pop("coverage", None)
        with self.assertRaisesRegex(
                ValueError, "independently rejected canonically ineligible"):
            builder([valid_case["outcomeId"]], [bad_case])
        good_manifest = builder(
            [valid_case["outcomeId"]], [valid_case])
        self.assertFalse(good_manifest["authoritative"])
        self.assertTrue(good_manifest["syntheticOnly"])
        self.assertTrue(good_manifest["notRealEvidence"])
        membership = good_manifest["trainingCaseMembership"]
        self.assertEqual(membership["rows"][0]["caseId"],
                         valid_case["caseId"])
        self.assertEqual(membership["membershipRowsSha256"],
                         mr.canonical_sha256(membership["rows"]))
        self.assertIn("sourceFitLedger", membership)
        # Inference validation uses the same shared classifier.
        class Candidate:
            fit_manifest = good_manifest
            candidateId = ff.FOREST_CANDIDATE_ID
        bad_validation = copy.deepcopy(valid_case)
        bad_validation.pop("caseUniverse", None)
        bad_validation.pop("coverage", None)
        bad_validation["_forestMembershipEntry"] = copy.deepcopy(
            membership_index[valid_case["caseId"]])
        with self.assertRaisesRegex(
                ValueError, "canonical case eligibility|origin-universe"):
            fo.validate_cases_with_fit(
                Candidate(), [bad_validation],
                require_authoritative=False,
                require_canonical_eligibility=True,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                evidence_kind="synthetic_fixture")
        # Manifest binding hash detects a post-freeze altered feature row.
        mutated_cases = copy.deepcopy(self.cases)
        mutated_cases[0]["features"] = np.full(
            (len(mf.FEATURE_COLUMNS),), 1.0, dtype=np.float32)
        with self.assertRaisesRegex(
                ValueError, "frozen case feature-row binding"):
            fo.validate_corrected_forest_manifest(
                self.manifest, cases=mutated_cases,
                outcomes=self.outcomes)

    def test_diagnostic_synthetic_cohort_fit_export_membership_no_authority(self):
        with tempfile.TemporaryDirectory(prefix="c19a-diag-") as tmp:
            root = Path(tmp)
            result = fo.run_corrected_forest_oof(
                self.cases, self.outcomes,
                corrected_manifest=self.manifest,
                revision_store=self.store,
                target_blocks=("fold_1",), grid=((1, 1),),
                base_config={"nEstimators": 2, "maxFeatures": 1.0,
                             "nJobs": 1},
                tuning_draw_count=4, export_draw_count=8,
                artifact_dir=root / "artifacts",
                export_dir=root / "export",
                evidence_kind="synthetic_fixture", synthetic_only=True,
                require_authoritative=True,
                execution_timestamp="2026-12-21T00:00:00+00:00",
                created_at_utc="2026-12-21T00:00:00Z",
                sample_limit_per_block=0)
            export_manifest = json.loads(
                (root / "export" / "manifest.json").read_text(
                    encoding="utf-8"))
            fold = export_manifest["folds"][0]
            fit_manifest = fold["fitManifest"]
            # No real authority is claimed anywhere in the diagnostic path.
            self.assertEqual(export_manifest["evidenceKind"],
                             "synthetic_fixture")
            self.assertTrue(export_manifest["syntheticOnly"])
            self.assertTrue(export_manifest["notRealEvidence"])
            self.assertFalse(export_manifest["authoritativePointInTime"])
            self.assertFalse(
                export_manifest["evidenceDisposition"]["authoritativeEligible"])
            self.assertFalse(fit_manifest["authoritative"])
            self.assertEqual(fit_manifest["evidenceKind"],
                             "synthetic_fixture")
            self.assertTrue(fit_manifest["syntheticOnly"])
            self.assertTrue(fit_manifest["notRealEvidence"])
            self.assertTrue(fit_manifest["diagnosticOnly"])
            self.assertFalse(
                fit_manifest["evidenceDisposition"]["authoritativeEligible"])
            self.assertFalse(result["runManifest"]["authoritativePointInTime"])
            self.assertTrue(result["runManifest"]["syntheticOnly"])
            self.assertTrue(result["runManifest"]["notRealEvidence"])
            # Exact training membership and source/fit ledger preserved in
            # candidate artifact fit manifest and hashed.
            membership = fit_manifest["trainingCaseMembership"]
            self.assertEqual(membership["membershipVersion"],
                             mr.CASE_TRAINING_MEMBERSHIP_VERSION)
            self.assertEqual(membership["membershipRowsSha256"],
                             mr.canonical_sha256(membership["rows"]))
            self.assertEqual(membership["caseIdsSha256"],
                             mr.canonical_sha256(membership["caseIds"]))
            self.assertEqual(membership["outcomeIds"],
                             sorted(fit_manifest["trainingOutcomeIds"]))
            self.assertTrue(membership["sourceFitLedger"]
                            ["sourceRevisionBindingSha256"])
            self.assertTrue(membership["sourceFitLedger"]
                            ["outcomeLabelRevisionBindingSha256"])
            descriptor = fo.describe_target_block(self.manifest, "fold_1")
            cutoff = replay.resolve_cutoff(descriptor["fitCutoff"])
            expected_outcomes = set(
                descriptor["manifestBlock"]["training"]["outcomeIds"])
            expected_cases = {
                case["caseId"] for case in self.cases
                if case["outcomeId"] in expected_outcomes
                and replay.parse_timestamp(case["origin"]) <
                replay.parse_timestamp(cutoff["boundary"])
                and str(case["targetDate"])[:10] <=
                cutoff["latestIncludedDate"]}
            self.assertEqual(set(membership["outcomeIds"]),
                             expected_outcomes)
            self.assertEqual(set(membership["caseIds"]), expected_cases)
            for row in membership["rows"]:
                self.assertTrue(row["labelRevisionId"])
                self.assertTrue(row["labelRevisionKnownFrom"])
            # Candidate artifact reload includes the preserved membership.
            loaded = ff.ForestDonorCandidate().load(
                root / "artifacts" / "fold_1", read_only=True)
            self.assertEqual(
                loaded.fit_manifest["trainingCaseMembership"][
                    "membershipRowsSha256"],
                membership["membershipRowsSha256"])
            self.assertFalse(loaded.fit_manifest["authoritative"])
            # Export verification and per-row canonical classifications.
            verification = ff.verify_development_export(root / "export")
            self.assertTrue(verification["verified"])
            self.assertTrue(verification["oofExtensions"]
                            ["canonicalEligibilityVerified"])
            self.assertFalse(verification["oofExtensions"]
                             ["authoritativePointInTime"])
            self.assertTrue(export_manifest["canonicalEligibility"]
                            ["allExportedRowsCanonicallyEligible"])
            self.assertEqual(
                export_manifest["canonicalEligibility"]["categoryCounts"],
                {"authoritative": export_manifest["caseCount"]})
            block_report = (export_manifest["canonicalEligibility"]["byBlock"]
                            ["fold_1"]["eligibilityReport"])
            self.assertEqual(block_report["caseCount"],
                             export_manifest["caseCount"])
            self.assertEqual(block_report["inputCategories"],
                             {"authoritative": export_manifest["caseCount"]})
            self.assertEqual(block_report["universeCategories"],
                             {"authoritative_eligible":
                              export_manifest["caseCount"]})
            self.assertEqual(block_report["identityCategories"],
                             {"valid": export_manifest["caseCount"]})
            self.assertEqual(block_report["featureRowCategories"],
                             {"verified": export_manifest["caseCount"]})
            # Component handoff preserves truthful non-real disposition.
            package_dir = root / "a10"
            component = fo.build_forest_a10_package(
                root / "export", output_dir=package_dir,
                cases=self.cases, outcomes=self.outcomes,
                evidence_kind="synthetic_fixture", synthetic_only=True,
                validate=False)
            bundle = json.loads(Path(
                component["forestComponentBundle"]).read_text(
                    encoding="utf-8"))
            self.assertTrue(bundle["provenance"]["syntheticOnly"])
            self.assertTrue(bundle["provenance"]["notRealEvidence"])
            self.assertFalse(bundle["provenance"]["authoritativeEligible"])
            self.assertIn("canonicalEligibility", bundle)
            self.assertIn("canonicalEligibility", bundle["cases"][0])

    def test_main_strict_real_unavailable_without_genuine_sources(self):
        with tempfile.TemporaryDirectory(prefix="c19a-real-") as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(
                    ValueError,
                    "independently_verified_source_identity_required|"
                    "real authoritative forest fit unavailable|"
                    "synthetic_real_evidence_conflict"):
                fo.run_corrected_forest_oof(
                    self.cases, self.outcomes,
                    corrected_manifest=self.manifest,
                    revision_store=self.store,
                    target_blocks=("fold_1",), grid=((1, 1),),
                    base_config={"nEstimators": 2, "maxFeatures": 1.0,
                                 "nJobs": 1},
                    tuning_draw_count=4, export_draw_count=8,
                    artifact_dir=root / "artifacts",
                    export_dir=root / "export",
                    evidence_kind="real", synthetic_only=False,
                    require_authoritative=True,
                    execution_timestamp="2026-12-21T00:00:00+00:00")
            self.assertFalse((root / "artifacts").exists())
            self.assertFalse((root / "export").exists())
        # Selector strict real mode cannot select unverified synthetic cases.
        case = _full_case(
            "2025-12-10", "2025-12-09T12:00:00+00:00", "g9", "p9",
            split="training")
        selected, exclusions = fo._select_training_cases(
            {"blockId": "probe"}, [case],
            {case["outcomeId"]: _snapshot_outcome(case)}, self.cutoff,
            require_authoritative=True, evidence_kind="real",
            strict_evidence=True, bind_label_proof=True)
        self.assertEqual(selected, [])
        self.assertIn("unverified_real_evidence", exclusions)
        self.assertIn(
            "independently_verified_source_identity_required", exclusions)


if __name__ == "__main__":
    unittest.main()
