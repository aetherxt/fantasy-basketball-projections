"""Regression tests for ml direct oof."""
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

from . import ml_direct as md
from . import ml_direct_oof as oof
from . import ml_ensemble as me
from . import ml_ensemble_evidence as mee
from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import replay_origin as replay


# Ml direct oof

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" / "a07_direct_oof"
                / "direct_oof_synthetic_fixture.json")
FIXED_EXECUTION_TS = "2026-12-22T00:00:00+00:00"
FIXED_SHA = "a07-fixture-only"


def _coherent_counts(pts):
    pts = int(pts or 0)
    ftm = min(2, max(0, pts))
    rem = pts - ftm
    fg3m = 2 if rem >= 3 else 0
    if fg3m > rem or (rem - fg3m) % 2:
        fg3m = 0 if rem % 2 == 0 else 1
    if fg3m > rem:
        fg3m = 0
        ftm = pts % 2
        rem = pts - ftm
        if rem % 2:
            fg3m = 1
    fgm = (rem - fg3m) // 2
    return {
        "fgm": fgm, "fga": max(16, fgm + 8),
        "fg3m": fg3m, "fg3a": max(5, fg3m + 3),
        "ftm": ftm, "fta": max(2, ftm + 1),
    }


def _played_row(player, day, game, *, points=None, negative_line=None,
                known_from=None):
    if negative_line is not None:
        counts = {key: int(negative_line[key]) for key in (
            "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "pts", "oreb",
            "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff")}
        minutes = float(negative_line.get("minutes", 30.0))
    else:
        shot = _coherent_counts(int(points))
        counts = {"pts": int(points), **shot, "oreb": 1, "dreb": 4, "ast": 3,
                  "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0}
        minutes = 30.0
    row = {
        "player": player, "game": game, "date": day, "team": "T1",
        "opponent": "T2", "status": "played", "min": minutes,
        "starter": True, "disciplineVerified": True, "current": True,
        **counts,
    }
    if known_from:
        row["known_from"] = known_from
    return row


def _outcome_from_row(row, league="fixture-league-primary"):
    outcome = mf.build_outcome_record(row, league=league, season=None)
    outcome["gradingFinal"] = {
        "version": mf.GRADING_FINAL_VERSION,
        "source": "current_appearances_final_rows_grading_only",
        "finalVerified": True,
    }
    outcome["outcomeRevisionVersion"] = mf.OUTCOME_REVISION_VERSION
    outcome["revisionContractVersion"] = mf.REVISION_CONTRACT_VERSION
    return outcome


def _make_case(day, origin, game, player, feature_index, *, weight=1.0,
               coverage_usable=True, override=False, features=None,
               known_status=None, scoring_weights=None):
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    target_day = str(day)[:10]
    origin_iso = replay.canonical_origin(origin)
    available = (replay.parse_timestamp(origin_iso)
                 - timedelta(hours=1)).isoformat()
    appearance_revision = f"rev:{game}:{player}:{origin_iso}"
    entries = [
        {
            "source": "appearances",
            "revisionId": appearance_revision,
            "availableAt": available,
            "evidenceQuality": "recorded_observation",
            "componentCount": 1,
            "componentRevisionIdsSha256": replay.canonical_sha256(
                [appearance_revision]),
        },
        {
            "source": "identityRoster",
            "revisionId": f"identity:{origin_iso}",
            "availableAt": available,
            "evidenceQuality": "recorded_observation",
        },
        {
            "source": "schedule",
            "revisionId": f"sched:{origin_iso}",
            "availableAt": available,
            "evidenceQuality": "verified_source_artifact",
        },
        {
            "source": "scoring",
            "revisionId": f"score:{origin_iso}:{model.scoring_version(weights)}",
            "availableAt": available,
            "evidenceQuality": "recorded_observation",
        },
    ]
    provenance = mf.make_case_input_provenance(
        entries, origin=origin_iso, player_id=str(player),
        game_id=str(game), target_date=target_day,
        sources={
            "roleEvents": {
                "status": "no_events_known_at_origin",
                "explicitFallback": True, "eventCount": 0},
            "teamGames": {
                "status": "empty_or_unavailable",
                "explicitFallback": True, "rowCount": 0,
                "contextCount": 0},
        })
    pit = mf.validate_case_input_provenance(
        provenance, origin=origin_iso, require_authoritative=False,
        allow_diagnostic=True, raise_on_leakage=False)
    if features is None:
        features = [0.0] * len(mf.FEATURE_COLUMNS)
        features[0] = float(feature_index)
        features[1] = float(feature_index % 3)
    universe = mf.make_origin_universe_record()
    team = "T1"
    opponent = "T2"
    return {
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
        "caseUniverse": universe,
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": mf.feature_columns_sha256(),
        "featureVectorLength": len(mf.FEATURE_COLUMNS),
        "features": features,
        "scoringVersion": model.scoring_version(weights),
        "scoringWeights": weights,
        "league": "fixture-league-primary",
        "season": mf.season_for_date(target_day),
        "leadBucket": mf.lead_bucket(24.0),
        "originLeadOffsetDays": 1,
        "caseWeight": float(weight),
        "outcomeWeight": 1.0,
        "inputProvenance": provenance,
        "pointInTime": pit,
        "coverage": {
            "status": "usable",
            "usableForPlayedModeling": bool(coverage_usable),
            "statusOverride": bool(override),
            "reasons": [],
            **mf.make_origin_universe_coverage(
                universe, team=team, opponent=opponent),
        },
        "knownStatus": known_status or {
            "reported": False, "raw": None, "category": None,
            "override": False, "publishedAt": None,
            "provenance": "unavailable_no_report",
        },
        "strata": {
            "roleBucket": "starter",
            "historyBucket": "history_3_9",
            "leadBucket": "lead_0_48h",
        },
        "sourceVersions": {
            "featureVersion": mf.FEATURE_VERSION,
            "scoringVersion": model.scoring_version(weights),
        },
    }


def build_synthetic_fixture(fixture_path=FIXTURE_PATH, *,
                            scoring_weights=None):
    fixture = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = model.scoring_version(weights)
    rows, outcomes, cases = [], {}, []
    index = 0
    specs = fixture["syntheticCohort"]
    negative_line = fixture["negativeLine"]

    def add_spec(spec):
        nonlocal index
        index += 1
        day = spec["day"]
        game = f"00226{index:04d}"
        player = f"92{index:03d}"
        known_from = (date.fromisoformat(day) + timedelta(days=1)).isoformat() \
            + "T12:00:00+00:00"
        row = _played_row(
            player, day, game,
            points=spec.get("points", 12),
            negative_line=negative_line if spec.get("negative") else None,
            known_from=known_from)
        rows.append(row)
        outcome = _outcome_from_row(row)
        outcomes[outcome["outcomeId"]] = outcome
        origin = (date.fromisoformat(day) - timedelta(days=1)).isoformat() \
            + "T12:00:00+00:00"
        features = None
        if spec.get("invalidFeatures"):
            features = [None] * len(mf.FEATURE_COLUMNS)
        case = _make_case(
            day, origin, game, player, index,
            coverage_usable=spec.get("coverageUsable", True),
            features=features, scoring_weights=weights)
        cases.append(case)
        return case, outcome

    for spec in specs["training"]:
        add_spec(spec)
    fold_specs = {}
    for fold in ("1", "2", "3", "4"):
        fold_specs[fold] = []
        for spec in specs["folds"][fold]:
            case, outcome = add_spec(spec)
            fold_specs[fold].append((case, outcome))
    dev_cases = []
    for spec in specs["development"]:
        case, outcome = add_spec(spec)
        dev_cases.append((case, outcome))
    # Non-cohort official Out row (manual official outcome).
    official_spec = specs["nonCohortOfficialOut"]
    official_day = official_spec["day"]
    official_game = "0022699900"
    official_player = "9299900"
    official_oid = mf.outcome_id(official_day, official_game, official_player)
    official_outcome = {
        "recordType": "outcome",
        "outcomeVersion": mf.OUTCOME_VERSION,
        "gradingOnly": True,
        "outcomeId": official_oid,
        "gameId": official_game,
        "playerId": official_player,
        "targetDate": official_day,
        "league": "fixture-league-primary",
        "season": mf.season_for_date(official_day),
        "team": "T1", "opponent": "T2",
        "status": "out", "playedVerified": False,
        "positiveMinutes": False, "minutes": 0.0, "boxScore": None,
        "disciplineVerified": None, "starter": None,
        "source": "current_appearances_final_rows_grading_only",
        "revisionKnownFrom": None,
        "statusOverride": True,
        "knownStatus": {"category": "out", "label": "Out", "override": True},
        "actualScore": 0.0, "actual": 0.0,
    }
    outcomes[official_oid] = official_outcome
    official_case = _make_case(
        official_day,
        (date.fromisoformat(official_day) - timedelta(days=1)).isoformat()
        + "T12:00:00+00:00",
        official_game, official_player, index + 1,
        override=True,
        known_status={
            "reported": True, "raw": "Out", "category": "out",
            "override": True, "publishedAt": "2026-10-20T12:00:00+00:00",
            "provenance": "fixture"},
        scoring_weights=weights)
    cases.append(official_case)
    store = mf._c25_engineering_sqlite_fixture_store(rows)
    manifest = mr.build_corrected_split_manifest(
        cases, outcomes, store=store, scoring_weights=weights,
        league="fixture-league-primary",
        require_authoritative=False, include_diagnostic_cohort=False,
        include_outcome_ids=False, include_membership_entries=True)
    manifest["evidenceKind"] = "synthetic_fixture"
    manifest["syntheticOnly"] = True
    manifest["notRealEvidence"] = True
    manifest["fixtureVersion"] = fixture["fixtureVersion"]
    _hash_body = copy.deepcopy(manifest)
    _hash_body.setdefault("immutability", {})["generatedManifestSha256"] = None
    manifest.setdefault("immutability", {})["generatedManifestSha256"] = (
        replay.canonical_sha256(_hash_body))
    features_matrix = np.asarray([
        [np.nan if value is None else float(value)
         for value in (case.get("features") or [])]
        for case in cases], dtype=np.float32)
    return {
        "fixture": fixture,
        "cases": cases,
        "outcomes": outcomes,
        "rows": rows,
        "store": store,
        "manifest": manifest,
        "features": features_matrix,
        "official_case": official_case,
        "official_outcome": official_outcome,
        "fold_cases": fold_specs,
        "dev_cases": [case for case, _ in dev_cases],
        "scoring_weights": weights,
    }


class _ScoreOnlyFixtureComparatorProvider:
    """Explicitly non-production score-only A03b fixture stub for tests."""

    providerId = "a07_fixture_stub_comparator"
    providerVersion = "a07-fixture-stub-1"
    providerKind = "fixture_stub"
    authoritative = False
    productionEquivalent = False
    capabilities = {
        "minutes": False,
        "disciplineEvidence": False,
        "officialStatusZero": False,
        "coveragePolicy": True,
        "scoreOnlyView": True,
        "rescoreableView": False,
        "alternateScoringWeights": False,
        "deterministicSeed": True,
        "originAware": True,
        "completeLines": False,
        "scoreOnly": True,
        "nonProduction": True,
    }

    def describe(self):
        manifest = self.source_fit_manifest()
        return {
            "contractVersion": replay.PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": "fixture_stub",
            "authoritative": False,
            "productionEquivalent": False,
            "stub": True,
            "capabilities": dict(self.capabilities),
            "sourceFitManifestSha256": replay.canonical_sha256(manifest),
            "sourceFingerprint": manifest.get("sourceFingerprint"),
        }

    def source_fit_manifest(self):
        manifest = {
            "contractVersion": replay.PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": "fixture_stub",
            "stub": True,
            "authoritative": False,
            "productionEquivalent": False,
            "fixtureSha256": FIXED_SHA,
            "sourceFitManifest": {"source": "a07_synthetic_fixture"},
        }
        manifest["sourceFingerprint"] = replay.canonical_sha256(manifest)
        return manifest

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        weights_version = model.scoring_version(
            dict(scoring_weights or mr.PRIMARY_WEIGHTS))
        n = int(draw_count)
        seed_value = int(seed if seed is not None else 0)
        rng = np.random.default_rng(
            replay.paired_seed(seed_value, "a07-fixture-comparator"))
        draws = np.round(11.0 + rng.normal(0.0, 4.0, size=n), 2).tolist()
        scenario_ids = [
            f"{case['caseId']}::stubdraw::{i:04d}" for i in range(n)]
        return {
            "contractVersion": replay.PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": "fixture_stub",
            "caseId": str(case["caseId"]),
            "outcomeId": case.get("outcomeId"),
            "playerId": str(case["playerId"]),
            "gameId": str(case["gameId"]),
            "origin": str(case["origin"]),
            "targetDate": str(case.get("targetDate"))[:10],
            "scoringVersion": weights_version,
            "scoringWeights": dict(scoring_weights or mr.PRIMARY_WEIGHTS),
            "modelVersion": "a07-fixture-stub-model-1",
            "seed": seed_value,
            "drawCount": n,
            "forecastBasis": "fixture_stub_score_only_diagnostic",
            "scenarioIds": scenario_ids,
            "trainingCutoff": "2026-10-19T11:59:59.999999+00:00",
            "sourceVersions": {
                "providerVersion": self.providerVersion,
                "fixtureOnly": True,
            },
            "coverage": {
                "status": "usable",
                "reason": "fixture_stub_score_only",
            },
            "configuration": {
                "classification": "fixture_stub_non_production",
                "authoritative": False,
                "productionEquivalent": False,
                "verifiedProduction": False,
                "diagnosticOnly": True,
                "reasons": ["FIXTURE_STUB_NOT_PRODUCTION"],
            },
            "flags": {
                "calibrationApplied": False,
                "fixtureStub": True,
            },
            "provenance": {
                "source": "a07_fixture_stub_comparator",
                "fixtureOnly": True,
                "realEvidence": False,
            },
            "scoreDraws": draws,
            "externalZeroOverride": False,
            "overrideApplied": False,
        }


class CorrectedDirectOOFTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="a07-direct-oof-")
        cls.root = Path(cls.tmp.name)
        cls.data = build_synthetic_fixture()
        cls.cases = cls.data["cases"]
        cls.outcomes = cls.data["outcomes"]
        cls.manifest = cls.data["manifest"]
        cls.store = cls.data["store"]
        cls.features = cls.data["features"]
        cls.weights = cls.data["scoring_weights"]
        cls.scoring_version = model.scoring_version(cls.weights)
        cls.dataset_dir = cls.root / "dataset"
        mf.write_feature_dataset(
            cls.dataset_dir, cls.cases, cls.outcomes,
            manifest=cls.manifest)
        cls.read_dataset = mf.read_feature_dataset(cls.dataset_dir)
        cls.export_dir = cls.root / "export"
        cls.summary = oof.fit_and_export_corrected_oof(
            cls.read_dataset["cases"], cls.read_dataset["outcomes"],
            feature_matrix=cls.read_dataset["features"],
            dataset_manifest=cls.manifest,
            corrected_manifest=cls.manifest,
            output_dir=cls.export_dir,
            scoring_weights=cls.weights, draw_count=320,
            evidence_kind="synthetic_fixture",
            revision_store=cls.store,
            model_config_overrides={"max_iter": 1},
            execution_timestamp=FIXED_EXECUTION_TS)
        cls.loaded = oof.load_corrected_oof_export(cls.export_dir)
        cls.blocks, cls.blockers = oof._collect_corrected_blocks(
            cls.cases, cls.outcomes, cls.manifest)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _block(self, block_id):
        return next(item for item in self.loaded["payload"]["fitBlocks"]
                    if item["blockId"] == block_id)

    def _rows_for_block(self, block_id):
        payload = self.loaded["payload"]
        arrays = self.loaded["arrays"]
        index = next(i for i, item in enumerate(payload["fitBlocks"])
                     if item["blockId"] == block_id)
        return [i for i in range(len(arrays["caseIds"]))
                if int(arrays["fitBlockIndex"][i]) == index]

    def test_fold_specific_fit_membership_cutoffs_and_no_leakage(self):
        payload = self.loaded["payload"]
        arrays = self.loaded["arrays"]
        fixture_expected = self.data["fixture"]["expected"]
        self.assertEqual(payload["caseCount"], fixture_expected["caseCount"])
        self.assertEqual(payload["playedVerifiedCaseCount"],
                         fixture_expected["playedVerifiedCaseCount"])
        self.assertEqual(payload["rawStatusCounts"],
                         fixture_expected["rawStatusCounts"])
        self.assertEqual(payload["evidenceKind"], "synthetic_fixture")
        self.assertTrue(payload["syntheticOnly"])
        self.assertTrue(payload["notRealEvidence"])
        self.assertFalse(payload["authorization"]["activationAllowed"])
        self.assertEqual(
            [item["blockId"] for item in payload["fitBlocks"]],
            ["fold_1", "fold_2", "fold_3", "fold_4", "fold_5", "fold_6",
             "diagnostic_extension"])
        self.assertEqual(
            {item["blockId"]: item["caseCount"] for item in payload["fitBlocks"]},
            fixture_expected["blockCaseCounts"])
        self.assertEqual(self.blockers, [])
        fold5_block = self._block("fold_5")
        self.assertEqual(fold5_block["rawWindowCaseCount"],
                         fixture_expected["fold5RawWindowCaseCount"])
        self.assertEqual(fold5_block["notInCanonicalCohortCaseCount"], 1)
        self.assertEqual(fold5_block["missingOutcomeCaseCount"], 0)
        self.assertEqual(self._block("fold_6")["rawWindowCaseCount"], 3)
        self.assertTrue(all(
            len(item["modelStateSha256"]) == 64
            for item in payload["fitBlocks"]))
        self.assertEqual(
            set(payload["prospectiveBlocks"]),
            {"confirmation", "untouched_holdout", "prospectiveOutcomesEvaluated"})
        self.assertEqual(
            payload["prospectiveBlocks"]["prospectiveOutcomesEvaluated"], 0)
        self.assertFalse(any(
            item["split"] in ("confirmation", "untouched_holdout")
            for item in payload["fitBlocks"]))
        self.assertEqual(
            self._block("diagnostic_extension")["rawWindowCaseCount"], 1)
        self.assertEqual(
            self._block("diagnostic_extension")[
                "notInCanonicalCohortCaseCount"], 0)
        # Duplicate outcome/origin entry in a corrected block is rejected.
        dup_manifest = copy.deepcopy(self.manifest)
        entries = dup_manifest["rollingFolds"][0]["validation"]["entries"]
        entries.append(copy.deepcopy(entries[0]))
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._collect_corrected_blocks(
                self.cases, self.outcomes, dup_manifest)
        self.assertEqual(context.exception.code,
                         "duplicate_outcome_origin")
        # A corrected manifest whose cutoff falls after an exported origin is
        # rejected before any artifact can be written.
        late_manifest = copy.deepcopy(self.manifest)
        late_manifest["rollingFolds"][0]["staticFitCutoff"] = \
            "2026-01-05T12:00:00+00:00"
        _late_body = copy.deepcopy(late_manifest)
        _late_body.setdefault("immutability", {})["generatedManifestSha256"] = None
        late_manifest.setdefault("immutability", {})["generatedManifestSha256"] = (
            replay.canonical_sha256(_late_body))
        outdir = self.root / "late-cutoff-export"
        with self.assertRaises(oof.DirectOOFError) as context:
            oof.fit_and_export_corrected_oof(
                self.cases, self.outcomes, feature_matrix=self.features,
                dataset_manifest=late_manifest,
                corrected_manifest=late_manifest, output_dir=outdir,
                scoring_weights=self.weights, draw_count=320,
                evidence_kind="synthetic_fixture", revision_store=self.store,
                model_config_overrides={"max_iter": 1},
                execution_timestamp=FIXED_EXECUTION_TS)
        self.assertEqual(context.exception.code, "fit_cutoff_leakage")
        self.assertFalse((outdir / "artifact_manifest.json").exists())
        # Development split outcomes are never in dev-era training sets.
        dev_outcomes = {
            str(case["outcomeId"]) for case in self.cases
            if "2026-10-01" <= str(case["targetDate"])[:10] <= "2026-12-15"}
        fold6_raw_manifest = next(
            item for item in self.manifest["rollingFolds"]
            if int(item["fold"]) == 6)["fitManifest"]
        self.assertTrue(
            any(str(oid).startswith("2026-10-20|")
                for oid in fold6_raw_manifest["trainingOutcomeIds"]),
            "fixture must demonstrate A01b fold-6 raw manifest includes a "
            "development outcome that A07 must exclude")
        for item in payload["fitBlocks"]:
            block_id = item["blockId"]
            origin_floor = min(
                replay.parse_timestamp(str(arrays["origins"][i]))
                for i in self._rows_for_block(block_id))
            earliest_origin = item["earliestValidationOrigin"]
            self.assertLess(
                replay.parse_timestamp(item["trainingCutoffBoundary"]),
                replay.parse_timestamp(earliest_origin))
            fit_manifest = item["rawFitManifest"]
            training_ids = set(fit_manifest["trainingOutcomeIds"])
            validation_ids = set(
                str(arrays["outcomeIds"][i])
                for i in self._rows_for_block(block_id))
            self.assertFalse(training_ids & validation_ids)
            # Every training outcome target date <= cutoff latest included date
            # and strictly before every exported case origin target.
            cutoff_latest = fit_manifest[
                "fitInformationCutoffLatestIncludedDate"]
            for oid in training_ids:
                outcome = self.outcomes[oid]
                self.assertLessEqual(
                    str(outcome["targetDate"])[:10], cutoff_latest)
            if item["blockKind"] == "earlier_fold":
                fold_spec = item["foldInfo"]
                self.assertGreaterEqual(
                    cutoff_latest, "2025-01-01")
                self.assertLessEqual(
                    cutoff_latest, fold_spec["trainEnd"])
                self.assertLess(
                    cutoff_latest, fold_spec["validationStart"])
                self.assertEqual(
                    arrays["splitNames"][self._rows_for_block(block_id)[0]],
                    "fold_validation")
            else:
                self.assertEqual(item["split"], "development")
                for oid in training_ids:
                    self.assertLessEqual(
                        str(self.outcomes[oid]["targetDate"])[:10],
                        mf.SPLIT_TRAINING[1])
                self.assertFalse(training_ids & dev_outcomes)
                if item["blockId"] in ("fold_5", "fold_6"):
                    self.assertIsNotNone(item["foldInfo"])
                else:
                    self.assertIsNone(item["foldInfo"])
                    self.assertTrue(item["diagnosticOnly"])
            for row_index in self._rows_for_block(block_id):
                case_id = str(arrays["caseIds"][row_index])
                origin = str(arrays["origins"][row_index])
                target_day = str(arrays["targetDates"][row_index])[:10]
                membership = oof._resolve_fit_membership_for_case(
                    row_index, arrays, payload["fitBlocks"],
                    payload["tuningSelections"], payload["calibrationMaps"],
                    require_authoritative=False)
                self.assertTrue(membership["valid"])
                self.assertLess(
                    replay.parse_timestamp(
                        membership["fitManifestValidation"][
                            "fitInformationCutoffBoundary"]),
                    replay.parse_timestamp(origin))
                self.assertLess(
                    replay.parse_timestamp(
                        membership["fitManifestValidation"][
                            "maxInputAvailability"]),
                    replay.parse_timestamp(origin))
                self.assertNotIn(
                    str(arrays["outcomeIds"][row_index]),
                    membership["fitManifestValidation"]["trainingOutcomeIds"])
                self.assertEqual(case_id, str(arrays["caseIds"][row_index]))
                self.assertGreaterEqual(len(target_day), 10)
                self.assertLess(
                    replay.parse_timestamp(
                        payload["fitBlocks"][
                            int(arrays["fitBlockIndex"][row_index])][
                            "trainingCutoffBoundary"]),
                    replay.parse_timestamp(origin))
            self.assertLess(origin_floor.timestamp(),
                            replay.parse_timestamp(item["trainingCutoffBoundary"])
                            .timestamp() + 10**9)
        # Outcome origin weights sum to one in every block.
        for item in payload["fitBlocks"]:
            weights_by_outcome = {}
            for row_index in self._rows_for_block(item["blockId"]):
                oid = str(arrays["outcomeIds"][row_index])
                weights_by_outcome[oid] = weights_by_outcome.get(oid, 0.0) + \
                    float(arrays["caseWeights"][row_index])
            for oid, total in weights_by_outcome.items():
                self.assertAlmostEqual(total, 1.0, places=9)
        # Exact membership sidecar contains training/tuning/calibration sets.
        membership = self.loaded["membership"]
        self.assertEqual(membership["membershipVersion"],
                         oof.DIRECT_OOF_MEMBERSHIP_VERSION)
        for item in payload["fitBlocks"]:
            block_membership = membership["blocks"][item["blockId"]]
            self.assertEqual(
                block_membership["training"]["eligibleFitOutcomeIds"],
                item["rawFitManifest"]["trainingOutcomeIds"])
            self.assertEqual(
                block_membership["training"]["trainingCaseIdsSha256"],
                item["trainingMembership"]["trainingCaseIdsSha256"])
        # Duplicate/target leakage and duplicate case rejection.
        bad_arrays = {key: copy.deepcopy(value)
                      for key, value in arrays.items()}
        bad_payload = copy.deepcopy(payload)
        bad_arrays["caseIds"][1] = bad_arrays["caseIds"][0]
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_exported_arrays_and_membership(
                bad_arrays, bad_payload["fitBlocks"],
                bad_payload["tuningSelections"],
                bad_payload["calibrationMaps"], weights=self.weights)
        self.assertEqual(context.exception.code, "duplicate_case_id")
        # Target outcome injected into its own fit manifest is rejected.
        leak_payload = copy.deepcopy(payload)
        block_index = 0
        leaked_oid = str(arrays["outcomeIds"][0])
        leak_payload["fitBlocks"][block_index]["rawFitManifest"][
            "trainingOutcomeIds"].append(leaked_oid)
        leak_payload["fitBlocks"][block_index]["calibratedFitManifest"][
            "trainingOutcomeIds"].append(leaked_oid)
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_exported_arrays_and_membership(
                arrays, leak_payload["fitBlocks"],
                leak_payload["tuningSelections"],
                leak_payload["calibrationMaps"], weights=self.weights)
        self.assertEqual(context.exception.code, "target_leakage")
        # Fit cutoff moved after an exported origin is rejected.
        cutoff_payload = copy.deepcopy(payload)
        bad_cutoff = str(arrays["targetDates"][0])[:10]
        cutoff_payload["fitBlocks"][block_index]["rawFitManifest"][
            "fitInformationCutoff"] = bad_cutoff
        cutoff_payload["fitBlocks"][block_index]["calibratedFitManifest"][
            "fitInformationCutoff"] = bad_cutoff
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_exported_arrays_and_membership(
                arrays, cutoff_payload["fitBlocks"],
                cutoff_payload["tuningSelections"],
                cutoff_payload["calibrationMaps"], weights=self.weights)
        self.assertIn(context.exception.code, {
            "fit_cutoff_leakage", "invalid_fit_manifest"})

    def test_empty_earlier_fold_is_explicit_blocker_not_substituted(self):
        tampered = copy.deepcopy(self.manifest)
        fold1 = tampered["rollingFolds"][0]
        fold1["validation"]["entries"] = []
        if isinstance(fold1.get("membership"), dict):
            fold1["membership"]["entries"] = []
        _empty_body = copy.deepcopy(tampered)
        _empty_body.setdefault("immutability", {})["generatedManifestSha256"] = None
        tampered.setdefault("immutability", {})["generatedManifestSha256"] = (
            replay.canonical_sha256(_empty_body))
        blocks, blockers = oof._collect_corrected_blocks(
            self.cases, self.outcomes, tampered)
        self.assertTrue(any(
            item.get("code") == "empty_earlier_fold" and item.get("fold") == 1
            for item in blockers))
        self.assertFalse(any(
            item["blockId"] == "fold_1" for item in blocks))
        outdir = self.root / "empty-fold-export"
        with self.assertRaises(oof.DirectOOFError) as context:
            oof.fit_and_export_corrected_oof(
                self.cases, self.outcomes, feature_matrix=self.features,
                dataset_manifest=tampered, corrected_manifest=tampered,
                output_dir=outdir, scoring_weights=self.weights,
                draw_count=320, evidence_kind="synthetic_fixture",
                revision_store=self.store,
                model_config_overrides={"max_iter": 1},
                execution_timestamp=FIXED_EXECUTION_TS)
        self.assertEqual(context.exception.code, "empty_earlier_fold")
        self.assertFalse((outdir / "artifact_manifest.json").exists())

    def test_tuning_and_calibration_fold_separation(self):
        payload = self.loaded["payload"]
        arrays = self.loaded["arrays"]
        expected = self.data["fixture"]["expected"]
        tuning_by_block = {item["blockId"]: item
                           for item in payload["tuningSelections"]}
        cal_by_id = {item["calibrationId"]: item
                     for item in payload["calibrationMaps"]}
        # Fold 1 uses predeclared default, not tuning on folds 1-4 outcomes.
        fold1_tuning = tuning_by_block["fold_1"]
        self.assertEqual(
            fold1_tuning["selectionMode"],
            "predeclared_default_no_earlier_tuning_records")
        self.assertEqual(fold1_tuning["sourceFolds"], [])
        self.assertEqual(fold1_tuning["sourceCaseCount"], 0)
        self.assertEqual(fold1_tuning["selectedConfig"],
                         {"maxLeafNodes": md.DEFAULT_MAX_LEAF_NODES,
                          "minSamplesLeaf": md.DEFAULT_MIN_SAMPLES_LEAF})
        for block in payload["fitBlocks"]:
            block_id = block["blockId"]
            tuning = tuning_by_block[block_id]
            self.assertEqual(
                tuning["sourceFolds"],
                expected["tuningSourceFoldsByBlock"][block_id])
            self.assertLess(
                tuning["sourceThroughDate"],
                str(block["earliestValidationOrigin"])[:10])
            block_outcomes = {
                str(arrays["outcomeIds"][i])
                for i in self._rows_for_block(block_id)}
            self.assertFalse(
                set(tuning["sourceOutcomeIdsExact"]) & block_outcomes)
            # Fold 2-4 tuning only uses earlier-fold cases, never own/later.
            self.assertFalse(
                any(int(fold) >= int(block["fold"] or 99)
                    for fold in tuning["sourceFolds"]))
            cal = cal_by_id[block["calibrationId"]]
            self.assertEqual(
                cal["sourceFolds"],
                expected["calibrationSourceFoldsByBlock"][block_id])
            if block_id == "fold_1":
                self.assertEqual(cal["mode"], md.CALIBRATION_MODE_NONE)
                self.assertIsNone(cal["calibrationInformationCutoff"])
                self.assertEqual(cal["sourceCaseCount"], 0)
                rows = self._rows_for_block(block_id)
                np.testing.assert_array_equal(
                    arrays["rawDrawsCents"][rows],
                    arrays["calibratedDrawsCents"][rows])
                np.testing.assert_array_equal(
                    arrays["rawQuantiles"][rows],
                    arrays["calibratedQuantiles"][rows])
            else:
                self.assertEqual(cal["mode"], md.CALIBRATION_MODE_PIT)
                cal_block = cal["calibrationBlock"]
                self.assertFalse(cal_block["evaluationOutcomesUsed"])
                self.assertIn("inversePitKnots", cal_block)
                self.assertEqual(len(cal_block["inversePitKnots"]),
                                 md.CALIBRATION_KNOT_COUNT)
                self.assertFalse(set(cal["calibrationOutcomeIds"]) &
                                 block_outcomes)
                self.assertEqual(
                    set(cal["calibrationOutcomeIds"]) &
                    set(cal["sourceOutcomeIdsExact"]),
                    set(cal["calibrationOutcomeIds"]))
                # Calibration cutoff strictly precedes every block origin.
                for row_index in self._rows_for_block(block_id):
                    replay.validate_information_cutoff(
                        cal["calibrationInformationCutoff"],
                        origin=str(arrays["origins"][row_index]),
                        target_date=str(arrays["targetDates"][row_index])[:10],
                        label="calibration",
                        context="A07 calibration test")
                    self.assertEqual(
                        int(arrays["calibrationModeCode"][row_index]), 1)
                # Earlier fold calibration sources are strictly earlier folds.
                self.assertTrue(all(
                    int(src) < int(block["fold"])
                    for src in cal["sourceFolds"])) if block["fold"] else None
        # Development calibration uses only folds 1-4, never dev outcomes.
        dev_outcomes = {
            str(case["outcomeId"]) for case in self.cases
            if "2026-10-01" <= str(case["targetDate"])[:10] <= "2026-12-15"}
        for block_id in ("fold_5", "fold_6", "diagnostic_extension"):
            cal = cal_by_id[self._block(block_id)["calibrationId"]]
            self.assertEqual(cal["sourceFolds"], [1, 2, 3, 4])
            self.assertFalse(set(cal["sourceOutcomeIdsExact"]) & dev_outcomes)
        # Calibration map tampering (same-fold source) is rejected.
        bad_cal = copy.deepcopy(payload["calibrationMaps"])
        fold2_cal_index = self._block("fold_2")["calibrationMapIndex"]
        bad_cal[fold2_cal_index]["sourceFolds"] = [2]
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_exported_arrays_and_membership(
                arrays, payload["fitBlocks"], payload["tuningSelections"],
                bad_cal, weights=self.weights)
        self.assertEqual(context.exception.code, "calibration_fold_leakage")
        # Direct helper rejects calibration outcome overlap with block target.
        block_two = next(b for b in self.blocks if b["blockId"] == "fold_2")
        overlapping_record = {
            "fold": 1,
            "caseId": "prior-case",
            "outcomeId": block_two["validationOutcomeIds"][0],
            "targetDate": "2026-01-05",
            "weight": 1.0,
            "actual": 10.0,
            "rawQuantiles": [10.0] * len(md.QUANTILE_GRID),
        }
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._build_calibration_for_block(
                block_two, [overlapping_record], source_folds=[1],
                weights=self.weights)
        self.assertEqual(context.exception.code, "calibration_outcome_overlap")
        # Calibrated draws differ from raw draws for at least one calibrated
        # fold (proving the map is actually applied on later disjoint folds).
        different = False
        for block_id in ("fold_2", "fold_3", "fold_4", "fold_5", "fold_6"):
            rows = self._rows_for_block(block_id)
            if not np.array_equal(
                    arrays["rawDrawsCents"][rows],
                    arrays["calibratedDrawsCents"][rows]):
                different = True
                break
        self.assertTrue(different)

    def test_compact_representation_exact_reconstruction_and_determinism(self):
        loaded = self.loaded
        payload = loaded["payload"]
        arrays = loaded["arrays"]
        n = len(arrays["caseIds"])
        draw_count = int(payload["drawCount"])
        self.assertGreaterEqual(draw_count, 320)
        self.assertEqual(arrays["rawDrawsCents"].shape, (n, draw_count))
        self.assertEqual(arrays["calibratedDrawsCents"].shape, (n, draw_count))
        self.assertEqual(arrays["rawQuantiles"].shape,
                         (n, len(md.QUANTILE_GRID)))
        self.assertEqual(arrays["calibratedQuantiles"].shape,
                         (n, len(md.QUANTILE_GRID)))
        for name in arrays:
            lowered = name.casefold()
            self.assertNotIn("box", lowered)
            self.assertNotIn("minute", lowered)
        self.assertTrue(payload["scoreEncoding"]["noRawBoxLines"])
        self.assertTrue(payload["scoreEncoding"]["noMinutes"])
        self.assertTrue(payload["scoreEncoding"]["noFabricatedZeroDraws"])
        self.assertEqual(payload["quantileGrid"],
                         [float(q) for q in md.QUANTILE_GRID])
        # Exact reconstruction of every row from sorted quantiles + calibration.
        cal_maps = payload["calibrationMaps"]
        for i in range(n):
            status_code = int(arrays["rawPredictionStatusCode"][i])
            raw_quantiles = np.asarray(
                arrays["rawQuantiles"][i], dtype=np.float64)
            cal_quantiles = np.asarray(
                arrays["calibratedQuantiles"][i], dtype=np.float64)
            calibration_block = cal_maps[
                int(arrays["calibrationMapIndex"][i])].get("calibrationBlock")
            if status_code == 3:
                self.assertTrue(np.all(np.isnan(raw_quantiles)))
                self.assertTrue(np.all(np.isnan(cal_quantiles)))
                self.assertIsNone(oof.reconstruct_score_draws(
                    loaded, i, arm="raw"))
                self.assertIsNone(oof.reconstruct_score_draws(
                    loaded, i, arm="calibrated"))
                self.assertTrue(np.all(
                    arrays["rawDrawsCents"][i] == md.UNAVAILABLE_DRAW_SENTINEL))
                continue
            self.assertTrue(np.all(np.isfinite(raw_quantiles)))
            self.assertTrue(np.all(np.diff(raw_quantiles) >= 0))
            self.assertTrue(np.all(np.diff(cal_quantiles) >= 0))
            raw_recomputed, _ = md.quantile_draws(
                raw_quantiles, draw_count,
                quantile_grid=md.QUANTILE_GRID, calibration_block=None)
            np.testing.assert_array_equal(
                arrays["rawDrawsCents"][i],
                md._score_cents(raw_recomputed))
            cal_recomputed, _ = md.quantile_draws(
                raw_quantiles, draw_count,
                quantile_grid=md.QUANTILE_GRID,
                calibration_block=calibration_block)
            np.testing.assert_array_equal(
                arrays["calibratedDrawsCents"][i],
                md._score_cents(cal_recomputed))
            cal_values = md.calibrated_quantile_values(
                raw_quantiles, calibration_block)
            np.testing.assert_allclose(
                cal_quantiles, cal_values, rtol=0, atol=1e-5)
            raw_draws = oof.reconstruct_score_draws(loaded, i, arm="raw")
            self.assertEqual(len(raw_draws), draw_count)
            for value in raw_draws:
                self.assertAlmostEqual(value * 100.0,
                                       round(value * 100.0), places=6)
            # Seed follows the frozen canonical case seed rule.
            expected_seed = int(mf.case_seed(
                str(arrays["origins"][i]),
                str(arrays["targetDates"][i])[:10],
                str(arrays["gameIds"][i]), str(arrays["playerIds"][i]),
                payload["scoringVersion"], mf.FEATURE_VERSION))
            self.assertEqual(int(arrays["seeds"][i]), expected_seed)
            # Raw/crossing diagnostics semantics.
            if status_code == 1:
                self.assertGreaterEqual(
                    int(arrays["rawQuantileCrossingCount"][i]), 0)
                self.assertLessEqual(
                    int(arrays["rawQuantileCrossingCount"][i]),
                    len(md.QUANTILE_GRID) - 1)
        # Independent refit per block sample matches exported draws.
        blocks, _ = oof._collect_corrected_blocks(
            self.cases, self.outcomes, self.manifest)
        x_selected = md._select_feature_matrix(self.cases, self.features)
        prepared = {}
        for block in blocks:
            prep = oof._prepare_block_training(
                block, cases=self.cases, outcomes=self.outcomes,
                revision_store=self.store, weights=self.weights,
                feature_matrix=self.features,
                require_authoritative=False,
                include_diagnostic_cohort=False)
            prepared[block["blockId"]] = prep
        rows_by_case = {
            str(arrays["caseIds"][i]): i for i in range(n)}
        for item in payload["fitBlocks"]:
            block_id = item["blockId"]
            rows = self._rows_for_block(block_id)
            usable_rows = [
                row for row in rows
                if int(arrays["rawPredictionStatusCode"][row]) == 1]
            if not usable_rows:
                continue
            sample_row = usable_rows[0]
            block = next(b for b in blocks if b["blockId"] == block_id)
            prep = prepared[block_id]
            candidate = md.DirectQuantileCandidate(
                model_config=item["modelConfig"], calibration=None)
            candidate.fit(
                prep["trainingCases"], prep["trainingOutcomes"],
                scoring_weights=self.weights,
                training_cutoff=item["trainingCutoff"],
                feature_matrix=prep["trainingFeatureMatrix"],
                source_versions={"test": True})
            sample_case = next(
                case for case in self.cases
                if str(case["caseId"]) == str(arrays["caseIds"][sample_row]))
            seed = int(arrays["seeds"][sample_row])
            output = candidate.predict(
                oof._public_case(sample_case), draw_count=draw_count,
                seed=seed, scoring_weights=self.weights)
            expected_cents = md._score_cents(np.asarray(
                output["scoreDraws"], dtype=float))
            np.testing.assert_array_equal(
                arrays["rawDrawsCents"][sample_row], expected_cents)
            np.testing.assert_allclose(
                arrays["rawQuantiles"][sample_row],
                np.sort(np.asarray(
                    output["diagnostics"]["rawQuantiles"], dtype=np.float32)),
                rtol=0, atol=1e-5)
            calibrated_candidate = copy.deepcopy(candidate)
            calibrated_candidate.calibration = copy.deepcopy(
                payload["calibrationMaps"][
                    int(arrays["calibrationMapIndex"][sample_row])][
                    "calibrationBlock"])
            calibrated_output = calibrated_candidate.predict(
                oof._public_case(sample_case), draw_count=draw_count,
                seed=seed, scoring_weights=self.weights)
            np.testing.assert_array_equal(
                arrays["calibratedDrawsCents"][sample_row],
                md._score_cents(np.asarray(
                    calibrated_output["scoreDraws"], dtype=float)))
        # Determinism: CLI export under same fixed timestamp is identical.
        cli_out = self.root / "cli-export"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = "2"
        cli_summary_path = self.root / "cli-summary.json"
        revision_db_path = self.root / "cli-revision-store.sqlite3"
        import sqlite3 as _sqlite3
        revision_conn = _sqlite3.connect(revision_db_path)
        try:
            revision_conn.execute(
                "CREATE TABLE appearances (game TEXT, player TEXT, date TEXT, "
                "body BLOB, known_from TEXT)")
            for row in self.data["rows"]:
                body = replay.pack({key: value for key, value in row.items()
                                    if key not in ("known_from", "knownFrom",
                                                   "known_until", "knownUntil")})
                revision_conn.execute(
                    "INSERT INTO appearances (game, player, date, body, known_from) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (str(row.get("game")), str(row.get("player")),
                     str(row.get("date"))[:10], body,
                     row.get("known_from")))
            revision_conn.commit()
        finally:
            revision_conn.close()
        result = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "direct-oof-export", "--input", str(self.dataset_dir),
             "--output", str(cli_out), "--scoring", "primary",
             "--draw-count", "320", "--evidence-kind", "synthetic_fixture",
             "--revision-db", str(revision_db_path),
             "--max-iter", "1", "--execution-timestamp",
             FIXED_EXECUTION_TS, "--output-json", str(cli_summary_path)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        cli_summary = json.loads(cli_summary_path.read_text())
        self.assertTrue(cli_summary["readBackVerified"])
        self.assertEqual(cli_summary["identity"]["identitySha256"],
                         self.summary["identity"]["identitySha256"])
        self.assertEqual(cli_summary["caseIdsSha256"],
                         self.summary["caseIdsSha256"])
        self.assertEqual(cli_summary["membershipFile"]["rawSha256"],
                         self.summary["membershipFile"]["rawSha256"])
        self.assertEqual(cli_summary["outcomesFile"]["rawSha256"],
                         self.summary["outcomesFile"]["rawSha256"])
        cli_loaded = oof.load_corrected_oof_export(cli_out)
        for key in arrays:
            np.testing.assert_array_equal(
                cli_loaded["arrays"][key], arrays[key])
        # Portable artifact: moving the directory under a different root keeps
        # identity and all arrays identical (A06a/A06b handoff contract), and
        # the A06a task-2 validator accepts the artifact/manifest fields.
        moved = self.root / "moved" / "nested" / "export-copy"
        shutil.copytree(self.export_dir, moved)
        moved_loaded = oof.load_corrected_oof_export(moved)
        self.assertEqual(moved_loaded["identitySha256"],
                         loaded["identitySha256"])
        for key in arrays:
            np.testing.assert_array_equal(
                moved_loaded["arrays"][key], arrays[key])
        self.assertEqual(
            moved_loaded["manifest"]["artifactContractVersion"],
            mr.ARTIFACT_CONTRACT_VERSION)
        moved_run_manifest = moved_loaded["runManifest"]
        self.assertEqual(moved_run_manifest["pathBase"], "manifest")
        self.assertIn("checksumSemantics", moved_run_manifest)
        self.assertTrue(all(
            not str(item).startswith("/")
            for item in moved_run_manifest["paths"].values()))
        # Tampering a listed artifact file fails load verification.
        tampered = self.root / "tampered-export"
        shutil.copytree(self.export_dir, tampered)
        payload_path = tampered / "payload.json"
        payload_bytes = payload_path.read_bytes()
        payload_path.write_bytes(payload_bytes[:-1] + b" ")
        with self.assertRaises(ValueError):
            mr.load_artifact(tampered, read_only=True)
        with self.assertRaises(ValueError):
            oof.load_corrected_oof_export(tampered)

    def test_invalid_feature_fallback_status_and_official_zero_encoding(self):
        payload = self.loaded["payload"]
        arrays = self.loaded["arrays"]
        self.assertEqual(payload["rawStatusCounts"],
                         {"excluded": 2, "usable": 11})
        self.assertEqual(payload["calibratedStatusCounts"],
                         {"excluded": 2, "usable": 11})
        expected_labels = self.data["fixture"]["expected"][
            "expectedExcludedReasonLabels"]
        self.assertEqual(payload["fallbackReasonLabels"], expected_labels)
        excluded_rows = [
            i for i in range(len(arrays["caseIds"]))
            if int(arrays["rawPredictionStatusCode"][i]) == 3]
        self.assertEqual(len(excluded_rows), 2)
        reasons = []
        for row in excluded_rows:
            reason_code = int(arrays["rawFallbackReasonCode"][row])
            self.assertGreater(reason_code, 0)
            reasons.append(payload["fallbackReasonLabels"][reason_code - 1])
            self.assertTrue(np.all(
                arrays["rawDrawsCents"][row] == md.UNAVAILABLE_DRAW_SENTINEL))
            self.assertTrue(np.all(
                arrays["calibratedDrawsCents"][row] ==
                md.UNAVAILABLE_DRAW_SENTINEL))
            self.assertTrue(np.all(np.isnan(arrays["rawQuantiles"][row])))
            self.assertTrue(np.all(
                np.isnan(arrays["calibratedQuantiles"][row])))
            self.assertEqual(
                int(arrays["rawPredictionStatusCode"][row]), 3)
            self.assertEqual(
                int(arrays["calibratedPredictionStatusCode"][row]), 3)
        self.assertEqual(sorted(reasons), sorted(expected_labels))
        usable_rows = [
            i for i in range(len(arrays["caseIds"]))
            if int(arrays["rawPredictionStatusCode"][i]) == 1]
        self.assertEqual(len(usable_rows), 11)
        for row in usable_rows:
            self.assertFalse(np.any(
                arrays["rawDrawsCents"][row] == md.UNAVAILABLE_DRAW_SENTINEL))
            self.assertEqual(
                int(arrays["rawFallbackReasonCode"][row]), 0)
            self.assertEqual(
                int(arrays["calibratedFallbackReasonCode"][row]), 0)
        # Official status-zero rows encode status 4 and explicit zero draws.
        official_case = copy.deepcopy(self.data["official_case"])
        official_outcome = copy.deepcopy(self.data["official_outcome"])
        unfitted = md.DirectQuantileCandidate()
        block = {
            "blockId": "official_override_probe",
            "blockKind": "synthetic_override_probe",
            "fold": None,
            "foldInfo": None,
            "split": "development",
            "cohortEntries": [{"case": official_case, "weight": 1.0}],
        }
        result = oof._collect_block_predictions(
            block, unfitted, unfitted, {"mode": md.CALIBRATION_MODE_NONE},
            {official_outcome["outcomeId"]: official_outcome},
            self.weights, self.scoring_version, 4)
        self.assertEqual(result["rawStatusCounts"],
                         {"official_status_zero": 1})
        arr = result["arrays"]
        self.assertEqual(int(arr["rawPredictionStatusCode"][0]), 4)
        self.assertEqual(int(arr["calibratedPredictionStatusCode"][0]), 4)
        self.assertTrue(np.all(arr["rawDrawsCents"][0] == 0))
        self.assertTrue(np.all(arr["calibratedDrawsCents"][0] == 0))
        self.assertTrue(np.all(arr["rawQuantiles"][0] == 0.0))
        self.assertEqual(int(arr["playedVerified"][0]), 0)
        self.assertEqual(int(arr["actualScoreCents"][0]),
                         md.ACTUAL_SCORE_SENTINEL)
        self.assertEqual(int(arr["rawFallbackReasonCode"][0]), 0)

    def test_scoring_variants_tie_negative_and_changed_rules_rejected(self):
        # Negative and fractional actuals are retained without truncation.
        actual_cents = np.asarray(
            self.loaded["arrays"]["actualScoreCents"], dtype=np.int64)
        self.assertTrue(np.any(actual_cents < 0),
                        "fixture cohort must include a negative actual score")
        negative_rows = np.where(actual_cents < 0)[0]
        for row in negative_rows:
            scores = [self.outcomes[str(oid)] for oid in
                      [self.loaded["arrays"]["outcomeIds"][row]]]
            self.assertEqual(int(actual_cents[row]),
                             int(round(mf.score_outcome(
                                 scores[0], self.weights) * 100)))
        self.assertTrue(np.any(actual_cents % 100 != 0),
                        "fractional actual score cents must be retained")
        # Strict threshold tie: 22.00 is not > 22.00.
        draws = [22.0, 22.0, 22.01, 22.0]
        probabilities = mr.threshold_probabilities(
            draws, [22.0], strict=True)
        self.assertAlmostEqual(probabilities[22.0], 0.25)
        metrics = mr.case_score_metrics(
            draws, 22.0, [22.0], strict=True)
        self.assertAlmostEqual(metrics["strictBeatBrier"], 0.0625)
        # ROUND_HALF_UP including negative scores.
        quantized = md.quantize_scores([-0.005, -1.235, 22.005, 0.015])
        self.assertEqual([float(v) for v in quantized],
                         [-0.01, -1.24, 22.01, 0.02])
        # Alternate scoring export uses its own scoringVersion and weights.
        alt_weights = dict(mr.ALTERNATE_WEIGHTS)
        alt_data = build_synthetic_fixture(scoring_weights=alt_weights)
        alt_manifest = alt_data["manifest"]
        alt_dir = self.root / "export-alternate"
        alt_summary = oof.fit_and_export_corrected_oof(
            alt_data["cases"], alt_data["outcomes"],
            feature_matrix=alt_data["features"],
            dataset_manifest=alt_manifest, corrected_manifest=alt_manifest,
            output_dir=alt_dir, scoring_weights=alt_weights,
            draw_count=320, evidence_kind="synthetic_fixture",
            revision_store=alt_data["store"],
            model_config_overrides={"max_iter": 1},
            execution_timestamp=FIXED_EXECUTION_TS)
        alt_loaded = oof.load_corrected_oof_export(alt_dir)
        alt_payload = alt_loaded["payload"]
        self.assertEqual(alt_payload["scoringVersion"],
                         model.scoring_version(alt_weights))
        self.assertNotEqual(alt_payload["scoringVersion"],
                            self.loaded["payload"]["scoringVersion"])
        self.assertEqual(alt_payload["scoringWeights"], alt_weights)
        self.assertEqual(alt_summary["evidenceKind"], "synthetic_fixture")
        self.assertEqual(alt_loaded["arrays"]["actualScoreCents"].shape,
                         self.loaded["arrays"]["actualScoreCents"].shape)
        # Scoring mismatch is rejected on manifest/export/grade paths.
        with self.assertRaises(oof.DirectOOFError) as context:
            oof.fit_and_export_corrected_oof(
                self.cases, self.outcomes, feature_matrix=self.features,
                dataset_manifest=self.manifest,
                corrected_manifest=self.manifest,
                output_dir=self.root / "mismatch", scoring_weights=alt_weights,
                draw_count=320, evidence_kind="synthetic_fixture",
                revision_store=self.store,
                model_config_overrides={"max_iter": 1})
        self.assertIn(context.exception.code,
                      {"scoring_version_mismatch",
                       "scoring_weights_mismatch"})
        with self.assertRaises(oof.DirectOOFError) as context:
            oof.grade_corrected_oof_export(
                self.export_dir, scoring_weights=alt_weights,
                recent_reference=False, bootstrap_replicates=4)
        self.assertEqual(context.exception.code, "scoring_mismatch")
        # Minute-weighted rule contract: canonical minute-aware outcome score
        # differs from counts-only and manifest validation enforces weights.
        minute_weights = dict(mr.MINUTE_WEIGHTS)
        sample_outcome = next(
            outcome for outcome in self.outcomes.values()
            if outcome.get("playedVerified") and outcome.get("boxScore"))
        minute_score = mf.score_outcome(sample_outcome, minute_weights)
        self.assertIsNotNone(minute_score)
        non_minute = {key: value for key, value in minute_weights.items()
                      if key != "min"}
        counts_score = mf.score_outcome(sample_outcome, non_minute)
        self.assertNotAlmostEqual(float(minute_score), float(counts_score))
        minute_manifest = mr.build_corrected_split_manifest(
            self.cases, self.outcomes, store=self.store,
            scoring_weights=minute_weights, league="fixture-league-primary",
            require_authoritative=False, include_diagnostic_cohort=False,
            include_outcome_ids=False, include_membership_entries=True)
        info = oof._validate_manifest_contract(
            minute_manifest, weights=minute_weights)
        self.assertEqual(info["splitManifestVersion"],
                         mr.CORRECTED_SPLIT_MANIFEST_VERSION)
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_manifest_contract(
                minute_manifest, weights=self.weights)
        self.assertEqual(context.exception.code, "scoring_version_mismatch")
        # Score-only candidate refuses rescoring under changed rules.
        tiny_case = self.cases[0]
        tiny_outcome = self.outcomes[tiny_case["outcomeId"]]
        tiny_cases = [tiny_case]
        tiny_candidate = md.DirectQuantileCandidate(
            model_config={"max_iter": 1, "max_leaf_nodes": 2,
                          "min_samples_leaf": 1})
        tiny_candidate.fit(
            tiny_cases, {tiny_outcome["outcomeId"]: tiny_outcome},
            scoring_weights=self.weights,
            training_cutoff="2025-12-31",
            feature_matrix=md._select_feature_matrix(
                tiny_cases, self.features[:1]))
        with self.assertRaises(ValueError):
            tiny_candidate.predict(
                tiny_case, draw_count=4, seed=1,
                scoring_weights=alt_weights)

    def test_real_evidence_fails_closed_and_real_grading_blocker(self):
        with self.assertRaises(oof.DirectOOFError) as context:
            oof.fit_and_export_corrected_oof(
                self.cases, self.outcomes, feature_matrix=self.features,
                dataset_manifest=self.manifest,
                corrected_manifest=self.manifest,
                output_dir=self.root / "real-blocked",
                scoring_weights=self.weights, draw_count=320,
                evidence_kind="real", revision_store=self.store,
                model_config_overrides={"max_iter": 1})
        self.assertEqual(context.exception.code,
                         "non_authoritative_or_unfrozen_dataset")
        self.assertFalse(
            (self.root / "real-blocked" / "artifact_manifest.json").exists())
        # Real mode also fails closed without a frozen corrected manifest.
        with self.assertRaises(oof.DirectOOFError) as context:
            oof.fit_and_export_corrected_oof(
                self.cases, self.outcomes, feature_matrix=self.features,
                output_dir=self.root / "real-no-manifest",
                scoring_weights=self.weights, draw_count=320,
                evidence_kind="real", revision_store=self.store)
        self.assertIn(context.exception.code,
                      {"non_authoritative_or_unfrozen_dataset",
                       "missing_corrected_manifest"})
        # Grading with no genuine comparator returns explicit blocker and no
        # fabricated comparator metrics; recent reference may be absent when
        # no history source is supplied.
        grade = oof.grade_corrected_oof_export(
            self.export_dir, bootstrap_replicates=8,
            recent_reference=False)
        self.assertEqual(
            grade["status"],
            "candidate_diagnostics_only_comparator_blocked")
        self.assertIsNone(grade["comparator"])
        self.assertTrue(any(
            item["code"] == "released_comparator_package_blocked"
            for item in grade["blockers"]))
        self.assertEqual(set(grade["paired"]), set())

    def test_grading_comparator_fixture_diagnostic_and_recent_reference(self):
        payload = self.loaded["payload"]
        export_ids = sorted(
            str(item) for item in self.loaded["arrays"]["caseIds"])
        comparator_cases = [
            case for case in self.cases
            if str(case["caseId"]) in set(export_ids)]
        provider = _ScoreOnlyFixtureComparatorProvider()
        comparator_export = replay.build_comparator_export(
            comparator_cases, provider, scoring_weights=self.weights,
            draw_count=320, thresholds=[10.6, 16.5, 19.95, 22.35])
        replay.validate_comparator_export(comparator_export)
        self.assertEqual(
            sorted(str(item) for item in comparator_export["caseSet"]),
            export_ids)
        comparator_path = self.root / "comparator-export.json"
        replay.save_comparator_export(comparator_export, comparator_path)
        # Gate fails closed for fixture stub: no production metrics by default.
        blocked = oof.grade_corrected_oof_export(
            self.export_dir, comparator_export=comparator_path,
            input_dataset=self.dataset_dir, bootstrap_replicates=8,
            recent_reference=True)
        self.assertIsNone(blocked["comparator"])
        self.assertFalse(blocked["comparatorGate"]["pass"])
        self.assertTrue(any(
            item["code"] == "released_comparator_gate_failed"
            for item in blocked["blockers"]))
        self.assertEqual(blocked["status"],
                         "candidate_diagnostics_only_comparator_blocked")
        # Recent-score diagnostic is separately labelled and graded on its own
        # earlier-history availability, never as the released comparator.
        recent = blocked["recentEmpiricalReference"]
        self.assertIsNotNone(recent)
        self.assertTrue(recent["diagnosticOnly"])
        self.assertFalse(recent["releasedComparator"])
        self.assertGreater(recent["metrics"]["cases"], 0)
        self.assertIn("rawVsRecentReference", blocked["paired"])
        # Explicit diagnostic test mode computes labelled fixture metrics.
        diagnostic = oof.grade_corrected_oof_export(
            self.export_dir, comparator_export=comparator_path,
            input_dataset=self.dataset_dir, allow_diagnostic_comparator=True,
            bootstrap_replicates=8, recent_reference=True)
        comparator = diagnostic["comparator"]
        self.assertIsNotNone(comparator)
        self.assertTrue(comparator["diagnosticOnly"])
        self.assertFalse(comparator["productionEvidence"])
        self.assertFalse(comparator["gatePass"])
        self.assertEqual(comparator["providerKind"], "fixture_stub")
        self.assertEqual(comparator["metrics"]["cases"], 13)
        self.assertIn("crps", comparator["metrics"]["metrics"])
        self.assertIn("strictBeatBrier",
                      comparator["metrics"]["metrics"])
        self.assertIn("coverage50", comparator["metrics"]["metrics"])
        self.assertIn("coverage80", comparator["metrics"]["metrics"])
        self.assertIn("width50", comparator["metrics"]["metrics"])
        self.assertIn("meanPinballOverQuantileGrid",
                      comparator["metrics"])
        self.assertIn("pinballByQuantileGrid", comparator["metrics"])
        self.assertIn("strictBeatBrierByThreshold",
                      comparator["metrics"])
        self.assertIn("byBlock", comparator)
        self.assertIn("bySubgroup", comparator)
        paired = diagnostic["paired"]["rawVsComparator"]
        self.assertEqual(paired["pairedCaseCount"], 11)
        self.assertIn("crps", paired["metricDiffsMeanCandidateMinusReference"])
        self.assertIn("crps",
                      paired["bootstrap"]["weekBlockBootstrap"]["metrics"])
        self.assertTrue(any(
            item["code"] == "diagnostic_comparator_used_not_production"
            for item in diagnostic["blockers"]))
        self.assertIn("raw", diagnostic["candidate"])
        self.assertIn("calibrated", diagnostic["candidate"])
        self.assertIn("bySubgroup",
                      diagnostic["candidate"]["raw"])
        self.assertEqual(
            diagnostic["candidate"]["raw"]["coverage"]["byStatus"],
            {"excluded": 2, "usable": 11})
        # Mismatched comparator case set is rejected explicitly.
        missing_one = copy.deepcopy(comparator_export)
        dropped = missing_one["caseSet"].pop()
        missing_one["entries"].pop(dropped)
        missing_one["caseSetSha256"] = replay.canonical_json_sha256(
            missing_one["caseSet"])
        missing_one["coverage"] = replay._coverage_summary(
            missing_one["entries"])
        missing_one["checksum"] = replay._export_checksum(missing_one)
        missing_path = self.root / "comparator-missing-case.json"
        replay.save_comparator_export(missing_one, missing_path)
        mismatch = oof.grade_corrected_oof_export(
            self.export_dir, comparator_export=missing_path,
            allow_diagnostic_comparator=True, bootstrap_replicates=4,
            recent_reference=False)
        self.assertIsNone(mismatch["comparator"])
        self.assertTrue(any(
            item["code"] == "comparator_case_set_mismatch"
            for item in mismatch["blockers"]))

    def test_a10a_bundle_validation_mixture_inputs_and_representation(self):
        payload = self.loaded["payload"]
        bundle = oof.build_a10_component_bundle(self.export_dir, draws="raw")
        self.assertEqual(bundle["outputKind"], "score_only")
        self.assertEqual(bundle["componentId"], "task2_direct_score")
        self.assertEqual(bundle["bundleVersion"], me.BUNDLE_VERSION)
        self.assertEqual(len(bundle["cases"]), 13)
        self.assertIn("fitManifests", bundle)
        self.assertNotIn("fitManifest", bundle)
        # Build a synthetic score-only baseline component for the same cases.
        baseline_cases = []
        for index, record in enumerate(bundle["cases"]):
            baseline_prediction = {
                "candidateId": "released_baseline",
                "candidateVersion": "synthetic-baseline-1",
                "outputKind": "score_only",
                "status": "usable",
                "scoringVersion": payload["scoringVersion"],
                "featureVersion": mf.FEATURE_VERSION,
                "origin": record["origin"],
                "gameId": record["gameId"],
                "playerId": record["playerId"],
                "seed": record["prediction"]["seed"],
                "scoreDraws": [
                    8.0 + ((index + j) % 5) * 0.75 for j in range(320)],
                "drawCount": 320,
                "trainingCutoff": record["trainingCutoff"],
                "fitManifest": copy.deepcopy(record["fitManifest"]),
                "artifactCutoffs": copy.deepcopy(record["artifactCutoffs"]),
                "coverage": {
                    "status": "usable",
                    "reason": "synthetic_baseline_fixture",
                },
                "fallback": False,
            }
            baseline_record = copy.deepcopy(record)
            baseline_record["prediction"] = baseline_prediction
            baseline_cases.append(baseline_record)
        baseline_bundle = copy.deepcopy(bundle)
        baseline_bundle["componentId"] = "released_baseline"
        baseline_bundle["componentRole"] = "released_baseline"
        baseline_bundle["componentVersion"] = "synthetic-baseline-1"
        baseline_bundle["cases"] = baseline_cases
        package = {
            "packageVersion": mee.EVIDENCE_CONTRACT_VERSION,
            "evidenceKind": "synthetic_fixture",
            "syntheticOnly": True,
            "notRealEvidence": True,
            "ensembleKind": "score_only",
            "leagueId": payload["league"],
            "scoringVersion": payload["scoringVersion"],
            "scoringWeights": payload["scoringWeights"],
            "featureVersion": mf.FEATURE_VERSION,
            "originVersion": replay.ORIGIN_VERSION,
            "baselineComponentId": "released_baseline",
            "componentIds": ["released_baseline", "task2_direct_score"],
            "fallbackPolicy": "renormalize",
            "earlierFoldNumbers": [1, 2, 3, 4],
            "components": {
                "released_baseline": baseline_bundle,
                "task2_direct_score": bundle,
            },
            "activationStatus": "experimental_not_activated",
        }
        validated = mee.validate_ensemble_package(
            package, evidence_kind="synthetic_fixture",
            require_authoritative=False)
        accounting = validated["caseAccounting"]
        self.assertEqual(accounting["evaluationCases"], 13)
        self.assertEqual(accounting["usableStrictScoredCases"], 11)
        self.assertEqual(accounting["distinctEligibleOutcomes"], 13)
        for fold in (1, 2, 3, 4):
            self.assertIn(str(fold), validated["folds"])
            self.assertGreaterEqual(
                validated["folds"][str(fold)]["beforeFitting"][
                    "distinctOutcomes"], 1)
        # Direct score-only component cannot enter a rescoreable-box ensemble.
        box_package = copy.deepcopy(package)
        box_package["ensembleKind"] = "rescoreable_box"
        with self.assertRaises(mee.EnsembleEvidenceError) as context:
            mee.validate_ensemble_package(
                box_package, evidence_kind="synthetic_fixture",
                require_authoritative=False)
        self.assertEqual(context.exception.code,
                         "score_only_in_rescoreable_ensemble")
        # Calibrated variant preserves the same case set and score-only kind.
        calibrated_bundle = oof.build_a10_component_bundle(
            self.export_dir, draws="calibrated")
        self.assertEqual(
            [item["caseId"] for item in calibrated_bundle["cases"]],
            [item["caseId"] for item in bundle["cases"]])
        self.assertEqual(calibrated_bundle["outputKind"], "score_only")
        # Bundle carries complete local outcome records for A10 validation.
        for record in bundle["cases"]:
            self.assertIn(record["outcomeId"], self.outcomes)
            self.assertEqual(set(record["outcome"]),
                             set(self.outcomes[record["outcomeId"]]))

    def test_cli_and_grade_entry_points(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = "2"
        help_result = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml", "--help"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("direct-oof-export", "direct-oof-grade"):
            self.assertIn(command, help_result.stdout)
        lazy = subprocess.run(
            [sys.executable, "-c",
             "import sys; "
             "from fantasy_projections import model, form, replay_origin; "
             "assert 'fantasy_projections.ml_direct_oof' not in sys.modules; "
             "import fantasy_projections.ml_direct_oof as oof; "
             "assert 'sklearn' not in sys.modules; print('lazy')"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(lazy.returncode, 0, lazy.stderr)
        self.assertEqual(lazy.stdout.strip(), "lazy")
        # Grade through CLI on the class export (blocked comparator explicit).
        grade_path = self.root / "cli-grade.json"
        grade_result = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "direct-oof-grade", "--export", str(self.export_dir),
             "--input", str(self.dataset_dir), "--skip-recent-reference",
             "--bootstrap-replicates", "4", "--output", str(grade_path)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
        self.assertEqual(grade_result.returncode, 0, grade_result.stderr[-2000:])
        grade_payload = json.loads(grade_path.read_text())
        self.assertEqual(grade_payload["status"],
                         "candidate_diagnostics_only_comparator_blocked")
        self.assertTrue(any(
            item["code"] == "released_comparator_package_blocked"
            for item in grade_payload["blockers"]))
        # Real-mode CLI export fails closed on the synthetic dataset.
        real_out = self.root / "cli-real-blocked"
        real_result = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "direct-oof-export", "--input", str(self.dataset_dir),
             "--output", str(real_out), "--scoring", "primary",
             "--draw-count", "320", "--evidence-kind", "real",
             "--max-iter", "1"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
        self.assertNotEqual(real_result.returncode, 0)
        combined = (real_result.stdout or "") + (real_result.stderr or "")
        self.assertIn("non_authoritative_or_unfrozen_dataset", combined)
        self.assertFalse((real_out / "artifact_manifest.json").exists())

    def test_fixture_package_checksums_and_fixture_scope(self):
        fixture_dir = FIXTURE_PATH.parent
        sums = (fixture_dir / "SHA256SUMS").read_text(encoding="utf-8")
        for line in sums.strip().splitlines():
            digest, name = line.split()
            record = oof._file_record(fixture_dir / name)
            self.assertEqual(record["sha256"], digest)
        fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        self.assertTrue(fixture["syntheticOnly"])
        self.assertTrue(fixture["notRealEvidence"])
        self.assertEqual(fixture["fixtureVersion"],
                         oof.DIRECT_OOF_FIXTURE_VERSION)


# Ml direct label cutoffs

WEIGHTS = dict(mr.PRIMARY_WEIGHTS)
SCORING_VERSION = model.scoring_version(WEIGHTS)
FIXED_TS = "2026-12-24T00:00:00+00:00"
FIT_SHA = "1" * 64
MODEL_SHA = "2" * 64
PRED_SET = "synthetic-prediction-set-1"
QGRID = md.QUANTILE_GRID
TUNING_Q = md.TUNING_QUANTILES
DEFAULT_RAW = [10.0 + i for i in range(len(QGRID))]


def _row(player, day, game, points=18, *, known_from=None, known_until=None,
         current=True):
    row = _played_row(player, day, game, points=points,
                      known_from=known_from)
    row["current"] = current
    if known_until is not None:
        row["known_until"] = known_until
    return row


def _outcome_score(row, weights=None):
    outcome = mf.build_outcome_record(
        {key: value for key, value in row.items()
         if key not in ("known_from", "known_until", "current")},
        league="fixture-league-primary", season=None)
    return float(mf.score_outcome(outcome, weights or WEIGHTS))


def _store(rows):
    return mf._c25_engineering_sqlite_fixture_store(rows)


def _prediction_record(day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
                       game="0022600101", player="92101", fold=1,
                       raw=None, weight=1.0, outcome_id=None, case_id=None):
    raw = list(DEFAULT_RAW if raw is None else raw)
    origin_iso = replay.canonical_origin(origin)
    target = str(day)[:10]
    game = str(game)
    player = str(player)
    case_id = case_id or replay.case_id(origin_iso, target, player, game)
    outcome_id = outcome_id or mf.outcome_id(target, game, player)
    content_hash = md.prediction_content_sha256(
        case_id=case_id, outcome_id=outcome_id, origin=origin_iso,
        raw_quantiles=raw, fold=int(fold), quantile_grid=QGRID)
    return {
        "fold": int(fold),
        "caseId": case_id,
        "outcomeId": outcome_id,
        "gameId": game,
        "playerId": player,
        "targetDate": target,
        "origin": origin_iso,
        "weight": float(weight),
        "rawQuantiles": [float(v) for v in raw],
        "scoringVersion": SCORING_VERSION,
        "predictionSetId": PRED_SET,
        "predictionContentSha256": content_hash,
        "rawFitManifestSha256": FIT_SHA,
        "sourceFitManifestSha256": FIT_SHA,
        "modelStateSha256": MODEL_SHA,
        "predictionBasis": oof.PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "reconstructionExecutionTimestamp": FIXED_TS,
    }


def _tuning_record(day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
                   game="0022600101", player="92101", fold=1, weight=1.0):
    origin_iso = replay.canonical_origin(origin)
    target = str(day)[:10]
    return {
        "fold": int(fold),
        "caseId": replay.case_id(origin_iso, target, str(player), str(game)),
        "outcomeId": mf.outcome_id(target, str(game), str(player)),
        "gameId": str(game),
        "playerId": str(player),
        "targetDate": target,
        "origin": origin_iso,
        "weight": float(weight),
    }


def _block(block_id="probe", fold=2, origin="2026-11-01T12:00:00+00:00",
           day="2026-11-01", game="0022600200", player="92200"):
    origin_iso = replay.canonical_origin(origin)
    target = str(day)[:10]
    outcome_id = mf.outcome_id(target, game, player)
    return {
        "blockId": block_id,
        "blockKind": "earlier_fold",
        "fold": int(fold),
        "cohortEntries": [{
            "case": {
                "caseId": replay.case_id(origin_iso, target, player, game),
                "outcomeId": outcome_id,
                "gameId": str(game),
                "playerId": str(player),
                "origin": origin_iso,
                "targetDate": target,
            },
            "weight": 1.0,
        }],
        "validationOutcomeIds": [outcome_id],
    }


def _attach_producing_fit_identity(record, *, weights=None):
    """Attach a D19 authoritative synthetic producing-fit identity (contract-only)."""
    scoring_weights = dict(weights or WEIGHTS)
    manifest = replay.make_fit_manifest(
        fit_information_cutoff="2026-10-01T12:00:00+00:00",
        training_outcome_ids=["2026-09-20|synthetic-game|synthetic-player"],
        training_outcome_date_range={"from": "2026-09-01", "to": "2026-09-30"},
        model_version=md.CANDIDATE_VERSION,
        preprocessing_version=oof.DEFAULT_PREPROCESSING_VERSION,
        feature_version=mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        retrospective=True,
        execution_timestamp=FIXED_TS,
        inputs=[{
            "source": "syntheticAppearances",
            "revisionId": "synthetic-rev-1",
            "availableAt": "2026-09-30T12:00:00+00:00",
            "evidenceQuality": "recorded_observation",
        }],
    )
    config = md.normalize_model_config({"max_iter": 1})
    prediction_set_sha = replay.canonical_sha256({
        "syntheticPredictionSet": record["predictionContentSha256"]})
    enriched = dict(record)
    enriched["predictionSetSha256"] = prediction_set_sha
    enriched["rawFitManifestSha256"] = replay.canonical_sha256(manifest)
    enriched["sourceFitManifestSha256"] = enriched["rawFitManifestSha256"]
    identity = oof._build_producing_fit_identity(
        manifest, model_config=config, weights=scoring_weights,
        scoring_version=SCORING_VERSION, evidence_kind="real",
        fold=int(record["fold"]), block_id="fold_1_synthetic",
        prediction_records=[enriched],
        predictions_content_sha256=prediction_set_sha,
        prediction_set_id=record["predictionSetId"],
        prediction_contract_version="d19-test-contract-1",
        training_membership={
            "trainingCaseIdsSha256": replay.canonical_sha256(["synthetic-case"]),
            "trainingCaseCount": 1,
            "snapshotSha256": replay.canonical_sha256({"synthetic": "snapshot"}),
            "snapshotOutcomeIdsSha256": replay.canonical_sha256([
                "synthetic-outcome"]),
            "snapshotOutcomeCount": 1,
        })
    enriched["predictionArtifactIdentity"] = identity
    enriched["predictionArtifactIdentitySha256"] = replay.canonical_sha256(identity)
    return enriched


def _strict_calibration_record(prediction_record, *, store, cutoff,
                               scoring_weights=None):
    weights = dict(scoring_weights or WEIGHTS)
    resolution = oof.resolve_earlier_label_for_cutoff(
        prediction_record, cutoff=cutoff, revision_store=store,
        scoring_weights=weights)
    if not resolution.get("eligible"):
        raise AssertionError(f"test setup label resolution failed: {resolution}")
    record = dict(prediction_record)
    revision_resolution = copy.deepcopy(resolution["revisionResolution"])
    revision_resolution["cutoff"] = resolution["informationCutoff"]
    record.update({
        "weight": float(prediction_record.get("weight", 1.0)),
        "actual": float(resolution["labelValue"]),
        "labelRevisionId": resolution["labelRevisionId"],
        "labelRevisionHash": resolution["labelRevisionHash"],
        "labelRevisionSource": resolution["labelRevisionSource"],
        "labelAvailableAt": resolution["labelAvailableAt"],
        "labelKnownUntil": resolution.get("labelKnownUntil"),
        "labelStatus": resolution["labelStatus"],
        "labelEligibility": resolution["labelEligibility"],
        "labelAuthority": resolution["labelAuthority"],
        "authoritative": True,
        "diagnosticOnly": False,
        "labelValue": float(resolution["labelValue"]),
        "labelResolutionCutoff": resolution["informationCutoff"],
        "revisionResolution": revision_resolution,
        "laterCorrectionExcluded": bool(
            resolution.get("laterCorrectionExcluded")),
        "preservesEarlierRevision": bool(
            resolution.get("preservesEarlierRevision")),
    })
    return _attach_producing_fit_identity(record, weights=weights)


def _make_tuning_cache(records, predictions_by_config, *,
                       tuning_configs=None, tuning_quantiles=TUNING_Q):
    configs = tuning_configs or oof._tuning_config_list(
        {"max_iter": 1}, ((2, 1), (3, 1)))
    cache = {}
    by_fold = {}
    for record in records:
        by_fold.setdefault(int(record["fold"]), []).append(record)
    for fold, fold_records in by_fold.items():
        entries = {}
        for config in configs:
            key = (int(config["max_leaf_nodes"]),
                   int(config["min_samples_leaf"]))
            source_predictions = predictions_by_config[
                f"{key[0]}x{key[1]}"]
            quantile_predictions = {}
            for quantile in tuning_quantiles:
                raw_values = source_predictions[str(float(quantile))]
                if len(raw_values) < len(fold_records):
                    raw_values = list(raw_values) * len(fold_records)
                quantile_predictions[str(float(quantile))] = np.asarray(
                    raw_values[:len(fold_records)], dtype=np.float64)
            content_hash = oof._tuning_predictions_hash(
                fold_records, quantile_predictions, tuning_quantiles)
            fit_identity = {
                "candidateId": md.CANDIDATE_ID,
                "candidateVersion": md.CANDIDATE_VERSION,
                "fold": fold,
                "modelConfigSha256": replay.canonical_sha256(config),
                "tuningQuantiles": [float(q) for q in tuning_quantiles],
            }
            entries[key] = {
                "config": copy.deepcopy(config),
                "predictions": quantile_predictions,
                "predictionsContentSha256": content_hash,
                "predictionSetId": (
                    f"tuningpred:{fold}:{key[0]}x{key[1]}:"
                    f"{content_hash[:16]}"),
                "fitIdentitySha256": replay.canonical_sha256(fit_identity),
                "predictionArtifactIdentity": fit_identity,
            }
        cache[fold] = {
            "fold": fold,
            "configs": entries,
            "configList": copy.deepcopy(configs),
            "predictionRecords": fold_records,
            "predictionCounts": {"predictionEligibleCases": len(fold_records)},
            "validationCounts": {"predictionEligibleCases": len(fold_records)},
            "trainingReady": True,
            "scoringVersion": SCORING_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
        }
    return cache


class DirectLabelCutoffTest(unittest.TestCase):
    def test_late_label_reproduction_excludes_record_and_never_uses_target_cutoff(self):
        block = _block()
        late_row = _row(
            "p1", "2026-10-10", "g1", points=20,
            known_from="2026-11-10T12:00:00+00:00")
        store = _store([late_row])
        record = _prediction_record(
            day="2026-10-10", game="g1", player="p1")
        cutoff = oof.latest_information_cutoff_before_origin(
            block["cohortEntries"][0]["case"]["origin"])
        self.assertEqual(cutoff["value"],
                         "2026-11-01T11:59:59.999999+00:00")
        summary, cal_block = oof._build_calibration_for_block(
            block, [record], source_folds=[1], weights=WEIGHTS,
            revision_store=store)
        self.assertEqual(summary["mode"], md.CALIBRATION_MODE_NONE)
        self.assertEqual(summary["sourceCaseCount"], 0)
        self.assertIsNone(summary["calibrationInformationCutoff"])
        self.assertIsNone(summary["maxConsumedLabelAvailableAt"])
        self.assertEqual(summary["sourceInformationCutoff"],
                         "2026-11-01T11:59:59.999999+00:00")
        self.assertEqual(
            summary["excludedLabelCounts"].get(
                "label_known_after_information_cutoff"), 1)
        self.assertEqual(cal_block, {"mode": md.CALIBRATION_MODE_NONE})
        # Record without prediction binding still reports label unavailability
        # (rather than declaring the Oct 10 target date as a valid cutoff).
        bare = {
            "fold": 1, "caseId": record["caseId"],
            "outcomeId": record["outcomeId"], "gameId": "g1",
            "playerId": "p1", "targetDate": "2026-10-10",
            "origin": record["origin"], "targetDate": "2026-10-10",
            "weight": 1.0, "actual": 20.0,
            "outcomeRevisionKnownFrom": "2026-11-10T12:00:00+00:00",
            "rawQuantiles": list(DEFAULT_RAW),
            "scoringVersion": SCORING_VERSION,
        }
        summary_bare, _ = oof._build_calibration_for_block(
            block, [bare], source_folds=[1], weights=WEIGHTS,
            revision_store=store)
        self.assertEqual(summary_bare["sourceCaseCount"], 0)
        self.assertIsNone(summary_bare["calibrationInformationCutoff"])
        self.assertIn("label_known_after_information_cutoff",
                      summary_bare["excludedLabelCounts"])
        # No frozen revision store: never fall back to current outcome scores.
        summary_no_store, _ = oof._build_calibration_for_block(
            block, [record], source_folds=[1], weights=WEIGHTS,
            revision_store=None)
        self.assertEqual(summary_no_store["sourceCaseCount"], 0)
        self.assertIsNone(summary_no_store["calibrationInformationCutoff"])
        self.assertIn("missing_frozen_revision_store",
                      summary_no_store["excludedLabelCounts"])
        # Tuning selection likewise uses only resolved earlier labels.
        # Cache records for tuning only need identity fields.
        tuning_records = [{key: record[key] for key in (
            "fold", "caseId", "outcomeId", "gameId", "playerId",
            "targetDate", "origin", "weight")}]
        cache = _make_tuning_cache(
            tuning_records,
            {"2x1": {str(float(q)): [20.0] for q in TUNING_Q},
             "3x1": {str(float(q)): [22.0] for q in TUNING_Q}})
        selected, membership = oof._select_tuning_for_block(
            block, [1], cache, TUNING_Q, {"max_iter": 1}, ((2, 1), (3, 1)),
            revision_store=store, weights=WEIGHTS,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        self.assertEqual(membership["selectionMode"],
                         "predeclared_default_no_earlier_tuning_records")
        self.assertEqual(membership["sourceFolds"], [])
        self.assertEqual(membership["sourceCaseCount"], 0)
        self.assertIsNone(membership["maxConsumedLabelAvailableAt"])
        self.assertEqual(
            membership["sourceInformationCutoff"],
            "2026-11-01T11:59:59.999999+00:00")
        self.assertIn("label_known_after_information_cutoff",
                      membership["excludedLabelCounts"])
        self.assertTrue(membership["diagnosticOnly"])

    def test_missing_timestamp_and_date_only_labels_not_authoritative(self):
        block = _block()
        bare_row = _row("p1", "2026-10-10", "g1", points=20)
        date_only_row = _row(
            "p2", "2026-10-10", "g2", points=22,
            known_from="2026-10-10")
        store = _store([bare_row, date_only_row])
        for row, game, player in (
                (bare_row, "g1", "p1"), (date_only_row, "g2", "p2")):
            record = _prediction_record(
                day="2026-10-10", game=game, player=player)
            resolution = oof.resolve_earlier_label_for_cutoff(
                record, cutoff="2026-11-01T11:59:59.999999+00:00",
                revision_store=store, scoring_weights=WEIGHTS)
            self.assertFalse(resolution["eligible"])
            self.assertIsNone(resolution["labelValue"])
            self.assertEqual(resolution["reason"],
                             "missing_label_timestamp_or_source_proof")
            self.assertFalse(resolution["authoritative"])
            self.assertTrue(resolution["diagnosticOnly"])
        summary, _ = oof._build_calibration_for_block(
            block,
            [_prediction_record(day="2026-10-10", game="g1", player="p1")],
            source_folds=[1], weights=WEIGHTS, revision_store=store)
        self.assertEqual(summary["sourceCaseCount"], 0)
        self.assertIsNone(summary["calibrationInformationCutoff"])
        # Strict fit_pit_calibration caller validation rejects missing observed
        # timestamp, date-only timestamp, missing revision/source/hash, stale
        # resolution cutoff, bad prediction content hash and future labels.
        valid_row = _row(
            "p3", "2026-10-10", "g3", points=20,
            known_from="2026-10-11T12:00:00+00:00")
        valid_store = _store([valid_row])
        pred = _prediction_record(day="2026-10-10", game="g3", player="p3")
        cutoff_value = "2026-11-01T11:59:59.999999+00:00"
        valid = _strict_calibration_record(
            pred, store=valid_store, cutoff=cutoff_value)
        valid_block = md.fit_pit_calibration(
            [valid], information_cutoff=cutoff_value,
            fit_metadata={"evidenceKind": "real",
                          "scoringVersion": SCORING_VERSION,
                          "executionTimestamp": FIXED_TS})
        self.assertTrue(valid_block["authoritativeFitEligible"])
        self.assertFalse(valid_block["diagnosticOnly"])
        self.assertEqual(valid_block["calibrationInformationCutoff"],
                         "2026-10-11T12:00:00+00:00")
        self.assertEqual(valid_block["labelResolutionInformationCutoff"],
                         cutoff_value)
        self.assertEqual(valid_block["maxConsumedLabelAvailableAt"],
                         "2026-10-11T12:00:00+00:00")
        invalid_mutations = [
            ("labelAvailableAt", None),
            ("labelAvailableAt", "2026-10-10"),
            ("labelRevisionId", ""),
            ("labelRevisionHash", ""),
            ("labelRevisionSource", ""),
            ("labelResolutionCutoff", "2026-10-31T00:00:00+00:00"),
            ("predictionSetId", ""),
            ("predictionContentSha256", "0" * 64),
            ("rawFitManifestSha256", ""),
            ("modelStateSha256", ""),
            ("labelStatus", "legacy_diagnostic"),
            ("authoritative", False),
            ("diagnosticOnly", True),
            ("labelValue", 999.0),
            ("issuedHistoricalForecast", True),
        ]
        for field, value in invalid_mutations:
            bad = copy.deepcopy(valid)
            bad[field] = value
            if field == "rawFitManifestSha256":
                bad["sourceFitManifestSha256"] = value
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    md.fit_pit_calibration(
                        [bad], information_cutoff=cutoff_value,
                        fit_metadata={"evidenceKind": "real",
                                      "scoringVersion": SCORING_VERSION})

    def test_later_correction_uses_retained_earlier_revision_and_late_cutoff_uses_correction(self):
        block = _block()
        earlier_row = _row(
            "p1", "2026-10-10", "g1", points=18,
            known_from="2026-10-11T12:00:00+00:00",
            known_until="2026-11-10T10:00:00+00:00", current=False)
        later_row = _row(
            "p1", "2026-10-10", "g1", points=25,
            known_from="2026-11-10T10:00:00+00:00", current=True)
        store = _store([earlier_row, later_row])
        record = _prediction_record(
            day="2026-10-10", game="g1", player="p1")
        cutoff = oof.latest_information_cutoff_before_origin(
            block["cohortEntries"][0]["case"]["origin"])
        resolution = oof.resolve_earlier_label_for_cutoff(
            record, cutoff=cutoff["value"], revision_store=store,
            scoring_weights=WEIGHTS,
            evaluated_origin=block["cohortEntries"][0]["case"]["origin"])
        self.assertTrue(resolution["eligible"])
        expected_earlier = _outcome_score(earlier_row)
        expected_later = _outcome_score(later_row)
        self.assertNotAlmostEqual(expected_earlier, expected_later)
        self.assertAlmostEqual(resolution["labelValue"], expected_earlier)
        self.assertEqual(resolution["labelAvailableAt"],
                         "2026-10-11T12:00:00+00:00")
        self.assertTrue(resolution["laterCorrectionExcluded"])
        self.assertTrue(resolution["preservesEarlierRevision"])
        early_rev_id = resolution["labelRevisionId"]
        later_resolution = oof.resolve_earlier_label_for_cutoff(
            record, cutoff="2026-11-10T10:00:00+00:00",
            revision_store=store, scoring_weights=WEIGHTS)
        self.assertTrue(later_resolution["eligible"])
        self.assertAlmostEqual(later_resolution["labelValue"], expected_later)
        self.assertNotEqual(later_resolution["labelRevisionId"], early_rev_id)
        summary, cal_block = oof._build_calibration_for_block(
            block, [record], source_folds=[1], weights=WEIGHTS,
            revision_store=store, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        self.assertEqual(summary["mode"], md.CALIBRATION_MODE_PIT)
        self.assertEqual(summary["sampleCaseCount"], 1)
        self.assertEqual(summary["calibrationInformationCutoff"],
                         "2026-10-11T12:00:00+00:00")
        self.assertEqual(summary["labelResolutionInformationCutoff"],
                         "2026-11-01T11:59:59.999999+00:00")
        self.assertEqual(summary["maxConsumedLabelAvailableAt"],
                         "2026-10-11T12:00:00+00:00")
        self.assertEqual(cal_block["labelEvidence"]["labelRevisionIds"],
                         [early_rev_id])
        self.assertEqual(
            cal_block["labelEvidence"]["laterCorrectionExcludedCount"], 1)
        self.assertEqual(
            cal_block["labelEvidence"]["preservedEarlierRevisionCount"], 1)
        self.assertEqual(
            cal_block["labelEvidence"]["labelRevisions"][0]["labelValue"],
            expected_earlier)
        pit = md.cdf_from_sorted_quantiles(
            expected_earlier, np.sort(np.asarray(DEFAULT_RAW, dtype=float)),
            QGRID)
        self.assertAlmostEqual(cal_block["pitSummary"]["min"], pit)
        self.assertAlmostEqual(cal_block["pitSummary"]["max"], pit)
        # Synthetic evidence is diagnostic only and never claims real authority.
        self.assertTrue(summary["diagnosticOnly"])
        self.assertTrue(summary["syntheticOnly"])
        self.assertTrue(summary["notRealEvidence"])
        self.assertFalse(summary["authoritativeFitEligible"])
        self.assertTrue(cal_block["diagnosticOnly"])
        self.assertFalse(cal_block["authoritativeFitEligible"])
        # Superseded earlier revision with no eligible replacement is excluded.
        gap_earlier = _row(
            "p2", "2026-10-10", "g2", points=18,
            known_from="2026-10-11T12:00:00+00:00",
            known_until="2026-10-20T00:00:00+00:00", current=False)
        gap_later = _row(
            "p2", "2026-10-10", "g2", points=25,
            known_from="2026-11-10T10:00:00+00:00", current=True)
        gap_store = _store([gap_earlier, gap_later])
        gap_record = _prediction_record(
            day="2026-10-10", game="g2", player="p2")
        gap_resolution = oof.resolve_earlier_label_for_cutoff(
            gap_record, cutoff=cutoff["value"], revision_store=gap_store,
            scoring_weights=WEIGHTS)
        self.assertFalse(gap_resolution["eligible"])
        self.assertEqual(gap_resolution["reason"],
                         "earlier_revision_expired_unavailable")
        self.assertIsNone(gap_resolution["labelValue"])

    def test_later_target_date_same_origin_equality_and_fold_overlap(self):
        block = _block()
        later_day_store = _store([_row(
            "p1", "2026-11-05", "g1", points=18,
            known_from="2026-10-11T12:00:00+00:00")])
        later_day_record = _prediction_record(
            day="2026-11-05", origin="2026-11-04T12:00:00+00:00",
            game="g1", player="p1")
        summary, _ = oof._build_calibration_for_block(
            block, [later_day_record], source_folds=[1], weights=WEIGHTS,
            revision_store=later_day_store)
        self.assertEqual(summary["sourceCaseCount"], 0)
        self.assertIn(
            "target_date_not_strictly_before_evaluated_block",
            summary["excludedLabelCounts"])
        # Same-origin equality: label observed exactly at evaluated origin.
        same_origin_row = _row(
            "p2", "2026-10-10", "g2", points=20,
            known_from="2026-11-01T12:00:00+00:00")
        same_store = _store([same_origin_row])
        same_record = _prediction_record(
            day="2026-10-10", game="g2", player="p2")
        same_summary, _ = oof._build_calibration_for_block(
            block, [same_record], source_folds=[1], weights=WEIGHTS,
            revision_store=same_store)
        self.assertEqual(same_summary["sourceCaseCount"], 0)
        self.assertIn("label_known_after_information_cutoff",
                      same_summary["excludedLabelCounts"])
        with self.assertRaises(oof.DirectOOFError) as context:
            oof.resolve_earlier_label_for_cutoff(
                same_record, cutoff="2026-11-01T12:00:00+00:00",
                revision_store=same_store, scoring_weights=WEIGHTS,
                evaluated_origin="2026-11-01T12:00:00+00:00")
        self.assertEqual(context.exception.code,
                         "information_cutoff_not_before_origin")
        # Fold overlap: same fold source is rejected; extra-fold records are
        # excluded when source folds are earlier-only.
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._build_calibration_for_block(
                block, [same_record], source_folds=[2], weights=WEIGHTS,
                revision_store=same_store)
        self.assertEqual(context.exception.code, "calibration_fold_leakage")
        fold_two_record = dict(same_record, fold=2)
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._build_calibration_for_block(
                block, [fold_two_record], source_folds=[1], weights=WEIGHTS,
                revision_store=same_store)
        self.assertEqual(context.exception.code, "calibration_fold_leakage")
        extra_fold_summary, _ = oof._build_calibration_for_block(
            _block(fold=3), [same_record], source_folds=[1], weights=WEIGHTS,
            revision_store=same_store)
        self.assertEqual(extra_fold_summary["sourceCaseCount"], 0)
        self.assertIn("label_known_after_information_cutoff",
                      extra_fold_summary["excludedLabelCounts"])
        # Tuning outcome overlap and fold leakage are explicit errors.
        valid_row = _row(
            "p9", "2026-10-10", "g9", points=18,
            known_from="2026-10-11T12:00:00+00:00")
        tuning_store = _store([valid_row])
        tuning_record = _tuning_record(
            day="2026-10-10", game="g9", player="p9")
        tuning_cache = _make_tuning_cache(
            [tuning_record],
            {"2x1": {str(float(q)): [18.0] for q in TUNING_Q},
             "3x1": {str(float(q)): [19.0] for q in TUNING_Q}})
        overlap_block = copy.deepcopy(block)
        overlap_block["validationOutcomeIds"] = [tuning_record["outcomeId"]]
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._select_tuning_for_block(
                overlap_block, [1], tuning_cache, TUNING_Q,
                {"max_iter": 1}, ((2, 1), (3, 1)),
                revision_store=tuning_store, weights=WEIGHTS,
                evidence_kind="synthetic_fixture",
                execution_timestamp=FIXED_TS)
        self.assertEqual(context.exception.code, "tuning_outcome_overlap")
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._select_tuning_for_block(
                block, [2], {2: dict(tuning_cache[1], fold=2)},
                TUNING_Q, {"max_iter": 1}, ((2, 1), (3, 1)),
                revision_store=tuning_store, weights=WEIGHTS)
        self.assertEqual(context.exception.code, "tuning_fold_leakage")

    def test_competing_tuning_configs_and_pit_unchanged_by_post_cutoff_label(self):
        block = _block()
        origin = block["cohortEntries"][0]["case"]["origin"]
        cutoff = oof.latest_information_cutoff_before_origin(origin)["value"]
        row_a = _row(
            "pa", "2026-10-10", "ga", points=18,
            known_from="2026-10-11T12:00:00+00:00", current=False)
        row_b = _row(
            "pb", "2026-10-10", "gb", points=28,
            known_from="2026-10-11T12:00:00+00:00", current=False)
        actual_a = _outcome_score(row_a)
        actual_b = _outcome_score(row_b)
        late_a = _row(
            "pa", "2026-10-10", "ga", points=40,
            known_from="2026-11-10T12:00:00+00:00", current=True)
        late_b = _row(
            "pb", "2026-10-10", "gb", points=5,
            known_from="2026-11-10T12:00:00+00:00", current=True)
        store_clean = _store([row_a, row_b])
        store_late = _store([row_a, row_b, late_a, late_b])
        rec_a = _tuning_record(day="2026-10-10", game="ga", player="pa")
        rec_b = _tuning_record(day="2026-10-10", game="gb", player="pb")
        predictions = {
            "2x1": {str(float(q)): [actual_a, actual_b] for q in TUNING_Q},
            "3x1": {str(float(q)): [actual_a + 7.0, actual_b - 7.0]
                    for q in TUNING_Q},
        }
        # With the earlier-known labels config 2x1 wins; using the late
        # corrections would flip the winner to 3x1 for the same predictions.
        cache_clean = _make_tuning_cache([rec_a, rec_b], predictions)
        cache_late = _make_tuning_cache(
            [rec_a, rec_b], predictions)
        selected_clean, membership_clean = oof._select_tuning_for_block(
            block, [1], cache_clean, TUNING_Q, {"max_iter": 1},
            ((2, 1), (3, 1)), revision_store=store_clean, weights=WEIGHTS,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        selected_late, membership_late = oof._select_tuning_for_block(
            block, [1], cache_late, TUNING_Q, {"max_iter": 1},
            ((2, 1), (3, 1)), revision_store=store_late, weights=WEIGHTS,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        self.assertEqual(selected_clean, selected_late)
        self.assertEqual(membership_clean["selectedConfig"],
                         membership_late["selectedConfig"])
        self.assertEqual(membership_clean["configs"], membership_late["configs"])
        self.assertEqual(membership_clean["predictionEvidenceSha256"],
                         membership_late["predictionEvidenceSha256"])
        evidence_clean = {
            (item["outcomeId"], item["labelRevisionId"],
             item["labelValue"], item["labelAvailableAt"])
            for item in membership_clean["sourceLabelEvidence"]}
        evidence_late = {
            (item["outcomeId"], item["labelRevisionId"],
             item["labelValue"], item["labelAvailableAt"])
            for item in membership_late["sourceLabelEvidence"]}
        self.assertEqual(evidence_clean, evidence_late)
        self.assertTrue(all(
            item["laterCorrectionExcluded"]
            for item in membership_late["sourceLabelEvidence"]))
        self.assertEqual(
            membership_clean["sourceLabelEvidence"][0]["labelValue"],
            actual_a)
        self.assertEqual(
            membership_clean["sourceLabelEvidence"][1]["labelValue"],
            actual_b)
        # PIT calibration uses the same retained earlier revisions, so knots
        # and deterministic draws stay identical when only late corrections
        # differ.
        pred_a = _prediction_record(day="2026-10-10", game="ga", player="pa")
        pred_b = _prediction_record(day="2026-10-10", game="gb", player="pb")
        summary_clean, cal_clean = oof._build_calibration_for_block(
            block, [pred_a, pred_b], source_folds=[1], weights=WEIGHTS,
            revision_store=store_clean, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        summary_late, cal_late = oof._build_calibration_for_block(
            block, [pred_a, pred_b], source_folds=[1], weights=WEIGHTS,
            revision_store=store_late, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        self.assertEqual(summary_clean["knotsSha256"],
                         summary_late["knotsSha256"])
        self.assertEqual(cal_clean["inversePitKnots"],
                         cal_late["inversePitKnots"])
        self.assertEqual(cal_clean["calibrationInformationCutoff"],
                         cal_late["calibrationInformationCutoff"])
        self.assertEqual(cal_clean["labelResolutionInformationCutoff"],
                         cutoff)
        self.assertEqual(cal_clean["labelResolutionInformationCutoff"],
                         cal_late["labelResolutionInformationCutoff"])
        draws_clean, _ = md.quantile_draws(
            DEFAULT_RAW, 32, calibration_block=cal_clean)
        draws_late, _ = md.quantile_draws(
            DEFAULT_RAW, 32, calibration_block=cal_late)
        np.testing.assert_array_equal(draws_clean, draws_late)
        self.assertEqual(summary_clean["sourceFolds"], [1])
        self.assertEqual(summary_late["sourceFolds"], [1])

    def test_membership_weight_normalization_and_frozen_artifact_hash(self):
        block = _block()
        row = _row(
            "p1", "2026-10-10", "g1", points=20,
            known_from="2026-10-11T12:00:00+00:00")
        store = _store([row])
        record_1 = _prediction_record(
            day="2026-10-10", origin="2026-10-08T12:00:00+00:00",
            game="g1", player="p1", weight=2.0)
        record_2 = _prediction_record(
            day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
            game="g1", player="p1", weight=3.0)
        summary, cal_block = oof._build_calibration_for_block(
            block, [record_1, record_2], source_folds=[1], weights=WEIGHTS,
            revision_store=store, evidence_kind="synthetic_fixture",
            execution_timestamp=FIXED_TS)
        self.assertEqual(summary["sampleCaseCount"], 2)
        self.assertEqual(summary["distinctOutcomeCount"], 1)
        self.assertEqual(summary["weightSum"], 1.0)
        groups = summary["weightNormalization"]["groups"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["originalWeightSum"], 5.0)
        self.assertAlmostEqual(groups[0]["normalizedWeightSum"], 1.0)
        revisions = cal_block["labelEvidence"]["labelRevisions"]
        self.assertEqual(len(revisions), 2)
        self.assertAlmostEqual(sum(r["weight"] for r in revisions), 1.0)
        self.assertEqual(sorted(round(r["weight"], 6) for r in revisions),
                         [0.4, 0.6])
        # Filtering a later fold leaves repeated-origin weights normalized to
        # one for the surviving outcome.
        record_3 = _prediction_record(
            day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
            game="g1", player="p1", fold=2, weight=5.0)
        block_fold_3 = _block(fold=3)
        summary_filtered, cal_filtered = oof._build_calibration_for_block(
            block_fold_3, [dict(record_1, weight=0.4),
                           dict(record_3, weight=0.6)],
            source_folds=[1], weights=WEIGHTS, revision_store=store,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        self.assertEqual(summary_filtered["sourceCaseCount"], 1)
        self.assertEqual(summary_filtered["weightSum"], 1.0)
        self.assertEqual(
            cal_filtered["labelEvidence"]["labelRevisions"][0]["weight"],
            1.0)
        # Tuning selection normalizes repeated-origin weights as well.
        tuning_a = _tuning_record(
            day="2026-10-10", origin="2026-10-08T12:00:00+00:00",
            game="g1", player="p1", weight=2.0)
        tuning_b = _tuning_record(
            day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
            game="g1", player="p1", weight=3.0)
        cache = _make_tuning_cache(
            [tuning_a, tuning_b],
            {"2x1": {str(float(q)): [20.0, 20.0] for q in TUNING_Q},
             "3x1": {str(float(q)): [21.0, 21.0] for q in TUNING_Q}})
        selected, membership = oof._select_tuning_for_block(
            block, [1], cache, TUNING_Q, {"max_iter": 1}, ((2, 1), (3, 1)),
            revision_store=store, weights=WEIGHTS,
            evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
        self.assertEqual(membership["weightNormalization"]["groupCount"], 1)
        self.assertEqual(membership["weightNormalization"][
            "repeatedOriginOutcomeCount"], 1)
        weights = sorted(round(item["weight"], 6)
                         for item in membership["sourceLabelEvidence"])
        self.assertEqual(weights, [0.4, 0.6])
        # Tampered cached predictions without updating the content hash are
        # rejected before selection.
        bad_cache = copy.deepcopy(cache)
        key = next(iter(bad_cache[1]["configs"]))
        bad_cache[1]["configs"][key]["predictions"][
            str(float(TUNING_Q[0]))][0] += 100.0
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._select_tuning_for_block(
                block, [1], bad_cache, TUNING_Q, {"max_iter": 1},
                ((2, 1), (3, 1)), revision_store=store, weights=WEIGHTS)
        self.assertEqual(context.exception.code,
                         "tuning_prediction_hash_mismatch")
        # Frozen calibration artifact hash and strict artifact validation.
        self.assertTrue(md._is_sha256_hex(cal_block["calibrationArtifactSha256"]))
        validated = md._validate_calibration_block(cal_block)
        self.assertEqual(validated["calibrationArtifactSha256"],
                         cal_block["calibrationArtifactSha256"])
        tampered = copy.deepcopy(cal_block)
        tampered["inversePitKnots"][0] = 0.5
        with self.assertRaises(ValueError):
            md._validate_calibration_block(tampered)
        tampered_hash = copy.deepcopy(cal_block)
        tampered_hash["calibrationArtifactSha256"] = "0" * 64
        with self.assertRaises(ValueError):
            md._validate_calibration_block(tampered_hash)
        # Exported-membership validation rejects tampered artifact hash and
        # label evidence hash.
        fake_block = {
            "blockId": block["blockId"],
            "blockKind": block["blockKind"],
            "fold": block["fold"],
            "cohortEntries": block["cohortEntries"],
            "earliestValidationOrigin":
                block["cohortEntries"][0]["case"]["origin"],
        }
        bad_cal_map = copy.deepcopy(summary)
        bad_cal_map["calibrationBlock"]["calibrationArtifactSha256"] = "0" * 64
        with self.assertRaises(oof.DirectOOFError) as context:
            oof._validate_calibration_membership(
                bad_cal_map, fake_block)
        self.assertEqual(context.exception.code,
                         "invalid_calibration_membership")

    def test_completion_check_blocks_pending_outcome_and_supports_verified_result(self):
        block = _block()
        row = _row(
            "p1", "2026-10-10", "g1", points=20,
            known_from="2026-10-11T12:00:00+00:00")
        store = _store([row])
        record = _prediction_record(
            day="2026-10-10", game="g1", player="p1")
        cutoff = oof.latest_information_cutoff_before_origin(
            block["cohortEntries"][0]["case"]["origin"])["value"]
        blocked = oof.resolve_earlier_label_for_cutoff(
            record, cutoff=cutoff, revision_store=store,
            scoring_weights=WEIGHTS,
            completion_check=lambda game, player, as_of: {
                "checked": True, "present": True, "verifiedFinal": False,
                "blocksScoring": True, "reason": "FINAL_COMPLETION_PENDING"})
        self.assertFalse(blocked["eligible"])
        self.assertIsNone(blocked["labelValue"])
        self.assertEqual(blocked["labelStatus"], "pending")
        self.assertEqual(blocked["labelEligibility"],
                         "pending_final_completion")
        self.assertEqual(blocked["reason"], "FINAL_COMPLETION_PENDING")
        summary, _ = oof._build_calibration_for_block(
            block, [record], source_folds=[1], weights=WEIGHTS,
            revision_store=store,
            completion_check=lambda game, player, as_of: {
                "checked": True, "present": True, "verifiedFinal": False,
                "blocksScoring": True, "reason": "FINAL_COMPLETION_PENDING"})
        self.assertEqual(summary["sourceCaseCount"], 0)
        self.assertEqual(
            summary["excludedLabelCounts"].get("FINAL_COMPLETION_PENDING"), 1)
        verified = oof.resolve_earlier_label_for_cutoff(
            record, cutoff=cutoff, revision_store=store,
            scoring_weights=WEIGHTS,
            completion_check=lambda game, player, as_of: {
                "checked": True, "present": True, "verifiedFinal": True,
                "blocksScoring": False})
        self.assertTrue(verified["eligible"])
        self.assertIsNotNone(verified["labelValue"])

    def test_legacy_date_only_calibration_cannot_claim_authority(self):
        knots = np.clip(np.linspace(0.0, 1.0, md.CALIBRATION_KNOT_COUNT) * 0.9,
                        0.0, 1.0)
        legacy = {
            "mode": md.CALIBRATION_MODE_PIT,
            "method": "legacy_linear_knots",
            "calibrationInformationCutoff": "2026-04-30",
            "calibrationVersion": "direct-pit-calibration-1",
            "inversePitKnots": [float(v) for v in knots],
            "knotsSha256": replay.canonical_sha256([float(v) for v in knots]),
            "sampleCaseCount": 4,
            "evaluationOutcomesUsed": False,
        }
        diagnostic = md._validate_calibration_block(legacy)
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertFalse(diagnostic["authoritativeFitEligible"])
        self.assertTrue(diagnostic["legacyCalibrationArtifact"])
        with self.assertRaises(ValueError):
            md._validate_calibration_block(legacy, require_authoritative=True)
        claiming = dict(legacy, authoritativeFitEligible=True)
        with self.assertRaises(ValueError):
            md._validate_calibration_block(claiming)
        with self.assertRaises(ValueError):
            md.fit_pit_calibration(
                [{"fold": 1, "targetDate": "2026-10-10", "actual": 1.0,
                  "weight": 1.0, "rawQuantiles": [0.0] * len(QGRID)}],
                allow_legacy_diagnostic=True)
        # Date-only v2 block cannot claim authority either.
        legacy_records = [{
            "fold": 1, "targetDate": "2026-10-10", "actual": 20.0,
            "weight": 1.0,
            "rawQuantiles": [10.0 + i for i in range(len(QGRID))]}]
        v2 = md.fit_pit_calibration(
            legacy_records, information_cutoff="2026-11-01",
            fit_metadata={"evidenceKind": "real",
                          "scoringVersion": SCORING_VERSION,
                          "executionTimestamp": FIXED_TS},
            allow_legacy_diagnostic=True)
        self.assertFalse(v2["authoritativeFitEligible"])
        self.assertTrue(v2["diagnosticOnly"])
        self.assertTrue(v2["calibrationInformationCutoffDateOnly"])
        with self.assertRaises(ValueError):
            md._validate_calibration_block(v2, require_authoritative=True)

    def test_normal_oof_export_grading_fixture_declares_no_real_authority(self):
        data = build_synthetic_fixture()
        with tempfile.TemporaryDirectory(prefix="c21a-oof-") as tmp:
            outdir = Path(tmp) / "export"
            summary = oof.fit_and_export_corrected_oof(
                data["cases"], data["outcomes"],
                feature_matrix=data["features"],
                dataset_manifest=data["manifest"],
                corrected_manifest=data["manifest"],
                output_dir=outdir, scoring_weights=data["scoring_weights"],
                draw_count=320, evidence_kind="synthetic_fixture",
                revision_store=data["store"],
                model_config_overrides={"max_iter": 1},
                execution_timestamp=FIXED_TS)
            self.assertTrue(summary["syntheticOnly"])
            self.assertTrue(summary["notRealEvidence"])
            loaded = oof.load_corrected_oof_export(outdir)
            payload = loaded["payload"]
            self.assertTrue(payload["syntheticOnly"])
            self.assertFalse(payload["authorization"]["mayClaimRealEvidence"])
            self.assertFalse(payload["authorization"]["activationAllowed"])
            self.assertFalse(payload["historicalIssuedForecastClaim"])
            self.assertEqual(payload["reconstructionExecutionTimestamp"],
                             FIXED_TS)
            calibration_by_id = {
                item["calibrationId"]: item
                for item in payload["calibrationMaps"]}
            tuning_by_id = {
                item["blockId"]: item for item in payload["tuningSelections"]}
            for block in payload["fitBlocks"]:
                cal = calibration_by_id[block["calibrationId"]]
                tuning = tuning_by_id[block["blockId"]]
                self.assertTrue(tuning["diagnosticOnly"])
                self.assertTrue(tuning["syntheticOnly"])
                self.assertTrue(tuning["notRealEvidence"])
                self.assertFalse(tuning["authoritativeTuningEvidence"])
                self.assertEqual(tuning["predictionEvidence"][
                    "issuedHistoricalForecast"], False)
                self.assertEqual(tuning["predictionEvidence"][
                    "reconstructionExecutionTimestamp"], FIXED_TS)
                if block["blockId"] == "fold_1":
                    self.assertEqual(cal["mode"], md.CALIBRATION_MODE_NONE)
                    self.assertIsNone(cal["calibrationInformationCutoff"])
                else:
                    self.assertEqual(cal["mode"], md.CALIBRATION_MODE_PIT)
                    self.assertEqual(cal["calibrationVersion"],
                                     md.CALIBRATION_VERSION)
                    self.assertTrue(cal["diagnosticOnly"])
                    self.assertTrue(cal["syntheticOnly"])
                    self.assertFalse(cal["authoritativeFitEligible"])
                    self.assertTrue(md._is_sha256_hex(
                        cal["calibrationArtifactSha256"]))
                    # Cutoff is actual consumed label availability, never a
                    # max target date or a late label.
                    self.assertEqual(cal["calibrationInformationCutoff"],
                                     cal["maxConsumedLabelAvailableAt"])
                    self.assertLess(
                        replay.parse_timestamp(
                            cal["labelResolutionInformationCutoff"]),
                        replay.parse_timestamp(
                            block["earliestValidationOrigin"]))
                    self.assertTrue(cal["sourceFolds"])
                    self.assertTrue(all(
                        int(src) < int(block["fold"])
                        for src in cal["sourceFolds"])
                        if block["fold"] else True)
                    for revision in cal["calibrationBlock"]["labelEvidence"][
                            "labelRevisions"]:
                        self.assertLessEqual(
                            replay.parse_timestamp(
                                revision["labelAvailableAt"]),
                            replay.parse_timestamp(
                                cal["labelResolutionInformationCutoff"]))
                self.assertFalse(block["predictionAvailability"][
                    "issuedHistoricalForecast"])
                self.assertEqual(block["predictionAvailability"][
                    "reconstructionExecutionTimestamp"], FIXED_TS)
                raw_manifest = block["rawFitManifest"]
                if block["blockId"] != "fold_1":
                    self.assertIsNotNone(raw_manifest[
                        "maxConsumedLabelAvailableAt"])
                    self.assertTrue(raw_manifest["tuningEvidence"][
                        "sourceLabelEvidence"])
                    self.assertTrue(raw_manifest["predictionAvailability"][
                        "tuningPredictionEvidenceSha256"])
                if block["calibrationMode"] == md.CALIBRATION_MODE_PIT:
                    calibrated_manifest = block["calibratedFitManifest"]
                    self.assertEqual(
                        calibrated_manifest["calibrationInformationCutoff"],
                        calibrated_manifest[
                            "calibrationMaxConsumedLabelAvailableAt"])
                    self.assertEqual(
                        calibrated_manifest["calibrationEvidence"][
                            "labelEvidence"]["labelRevisions"],
                        calibrated_manifest["calibrationEvidence"][
                            "labelEvidence"].get("labelRevisions"))
                    self.assertTrue(calibrated_manifest[
                        "calibrationEvidence"]["labelEvidence"][
                            "labelRevisions"])
                    self.assertTrue(calibrated_manifest[
                        "calibrationEvidence"]["predictionEvidence"][
                        "predictionSetIds"])
                # Tuning selection evidence records policy cutoff strictly
                # before block origin and actual max consumed label.
                self.assertLess(
                    replay.parse_timestamp(
                        tuning["sourceInformationCutoff"]),
                    replay.parse_timestamp(block["earliestValidationOrigin"]))
                if tuning["maxConsumedLabelAvailableAt"] is not None:
                    self.assertLess(
                        replay.parse_timestamp(
                            tuning["maxConsumedLabelAvailableAt"]),
                        replay.parse_timestamp(
                            block["earliestValidationOrigin"]))
            fold2_tuning = tuning_by_id["fold_2"]
            self.assertEqual(
                fold2_tuning["sourceInformationCutoff"],
                "2026-02-04T11:59:59.999999+00:00")
            self.assertEqual(
                fold2_tuning["maxConsumedLabelAvailableAt"],
                "2026-01-13T12:00:00+00:00")
            self.assertEqual(fold2_tuning["sourceDateRange"],
                             ["2026-01-05", "2026-01-12"])
            fold2_cal = calibration_by_id["calib_fold_2"]
            self.assertEqual(fold2_cal["calibrationInformationCutoff"],
                             "2026-01-13T12:00:00+00:00")
            self.assertEqual(
                fold2_cal["labelResolutionInformationCutoff"],
                "2026-02-04T11:59:59.999999+00:00")
            self.assertEqual(fold2_cal["sourceDateRange"],
                             ["2026-01-05", "2026-01-12"])
            # Synthetic export cannot request authoritative consumption.
            with self.assertRaises(oof.DirectOOFError) as context:
                oof.load_corrected_oof_export(
                    outdir, require_authoritative=True)
            self.assertEqual(context.exception.code,
                             "non_authoritative_fit_evidence")
            # Tampered label evidence membership fails validation.
            bad_maps = copy.deepcopy(payload["calibrationMaps"])
            for item in bad_maps:
                if item["mode"] == md.CALIBRATION_MODE_PIT:
                    item["calibrationBlock"]["labelEvidence"][
                        "labelRevisions"][0]["labelRevisionHash"] = "0" * 64
                    break
            with self.assertRaises(oof.DirectOOFError):
                oof._validate_exported_arrays_and_membership(
                    loaded["arrays"], payload["fitBlocks"],
                    payload["tuningSelections"], bad_maps,
                    weights=loaded["scoringWeights"],
                    require_authoritative=False)
            # Grading fixture still runs on the fixture-only export.
            grade = oof.grade_corrected_oof_export(
                outdir, bootstrap_replicates=4, recent_reference=False)
            self.assertEqual(
                grade["status"],
                "candidate_diagnostics_only_comparator_blocked")
            self.assertTrue(any(
                item["code"] == "released_comparator_package_blocked"
                for item in grade["blockers"]))
            # Real export remains blocked before fit/export on non-real
            # manifests and cannot use fixture revision rows as authority.
            with self.assertRaises(oof.DirectOOFError) as context:
                oof.fit_and_export_corrected_oof(
                    data["cases"], data["outcomes"],
                    feature_matrix=data["features"],
                    dataset_manifest=data["manifest"],
                    corrected_manifest=data["manifest"],
                    output_dir=Path(tmp) / "real-blocked",
                    scoring_weights=data["scoring_weights"], draw_count=320,
                    evidence_kind="real", revision_store=data["store"],
                    model_config_overrides={"max_iter": 1})
            self.assertEqual(context.exception.code,
                             "non_authoritative_or_unfrozen_dataset")
            # Without a frozen revision store, normal synthetic export still
            # fails closed to default tuning/no calibration with explicit
            # reasons instead of using current outcome scores.
            outdir_no_store = Path(tmp) / "export-no-store"
            summary_no_store = oof.fit_and_export_corrected_oof(
                data["cases"], data["outcomes"],
                feature_matrix=data["features"],
                dataset_manifest=data["manifest"],
                corrected_manifest=data["manifest"],
                output_dir=outdir_no_store,
                scoring_weights=data["scoring_weights"], draw_count=320,
                evidence_kind="synthetic_fixture", revision_store=None,
                model_config_overrides={"max_iter": 1},
                execution_timestamp=FIXED_TS)
            loaded_no_store = oof.load_corrected_oof_export(outdir_no_store)
            payload_no_store = loaded_no_store["payload"]
            for cal in payload_no_store["calibrationMaps"]:
                self.assertEqual(cal["mode"], md.CALIBRATION_MODE_NONE)
                self.assertIsNone(cal["calibrationInformationCutoff"])
                self.assertIn("no strictly earlier eligible OOF calibration",
                              cal.get("reason") or "")
                if cal["calibrationId"] != "calib_fold_1":
                    self.assertIn("no_eligible_earlier_known_labels",
                                  {item["code"] for item in (
                                      cal.get("blockers") or [])})
            for tuning in payload_no_store["tuningSelections"]:
                if tuning["blockId"] != "fold_1":
                    self.assertEqual(
                        tuning["selectionMode"],
                        "predeclared_default_no_earlier_tuning_records")
                    self.assertIn("missing_frozen_revision_store",
                                  tuning["excludedLabelCounts"])
            self.assertTrue(summary_no_store["syntheticOnly"])


if __name__ == "__main__":
    unittest.main()
