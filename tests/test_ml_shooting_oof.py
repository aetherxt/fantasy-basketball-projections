"""A09b acceptance tests: fold-specific shooting OOF fit/calibration/export.

All fixtures used here are synthetic contract fixtures under
``fantasy_projections/fixtures/a09b`` (``syntheticOnly=True``,
``notRealEvidence=True``).  They never represent real OOF evidence.
"""
from __future__ import annotations

import copy
import functools
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import ml_shooting as ms
from . import model
from . import replay_origin as replay
from . import scoring_line as sl

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "a09b"
FIXTURE_PATH = FIXTURE_DIR / "synthetic_fold_oof_fixture.json"
EXPOSURE_PATH = FIXTURE_DIR / "a09a_synthetic_exposure_package.json"
STAMP = "2026-12-22T16:59:15+00:00"
FAST_PARAMS = {
    "learning_rate": 0.1, "max_iter": 30, "max_leaf_nodes": 7,
    "min_samples_leaf": 2, "l2_regularization": 0.0,
    "early_stopping": False, "random_state": 20261220,
}


@functools.lru_cache(maxsize=1)
def load_fixture_json():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def load_exposure_package_json():
    return json.loads(EXPOSURE_PATH.read_text(encoding="utf-8"))


def _feature_vector(fixture, set_name):
    values = [0.0] * len(mf.FEATURE_COLUMNS)
    for name, value in fixture["featureSets"][set_name].items():
        if name not in mf.FEATURE_INDEX:
            raise ValueError(f"unknown fixture feature {name!r}")
        values[mf.FEATURE_INDEX[name]] = float(value)
    return values


def _outcome_from_row(row):
    record = mf.build_outcome_record(
        row, league="fixture-league-primary", season=str(row["date"])[:4])
    oid = mf.outcome_id(row["date"], row["game"], row["player"])
    record["outcomeId"] = oid
    record["source"] = "appearances_as_of_fit_cutoff"
    record["revisionKnownFrom"] = row["known_from"]
    record["revisionProvenance"] = {
        "availableAt": row["known_from"],
        "knownFrom": row["known_from"],
        "evidenceQuality": "recorded_observation",
        "authoritative": True,
        "diagnosticOnly": False,
        "dateOnly": False,
    }
    record["revisionSource"] = "appearances_as_of_fit_cutoff"
    record["revisionId"] = f"rev:{row['player']}:{row['game']}:{row['date']}"
    record["authoritative"] = True
    record["diagnosticOnly"] = False
    return record


def build_dataset_from_fixture(fixture_path=FIXTURE_PATH, *, scoring_weights=None):
    fixture = (load_fixture_json() if Path(fixture_path) == FIXTURE_PATH
               else json.loads(Path(fixture_path).read_text(encoding="utf-8")))
    rows = copy.deepcopy(fixture["revisionRows"])
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = model.scoring_version(weights)
    outcomes = {}
    for row in rows:
        record = _outcome_from_row(row)
        outcomes[record["outcomeId"]] = record
    cases = []
    for spec in fixture["caseSpecs"]:
        origin = replay.canonical_origin(spec["origin"])
        available = (replay.parse_timestamp(origin) - timedelta(hours=2)).isoformat()
        appearance_revision = f"case-app:{spec['outcomeId']}:{origin}"
        quarter_revision = f"case-quarter:{spec['outcomeId']}:{origin}"
        provenance = mf.make_case_input_provenance(
            [
                {
                    "source": "appearances",
                    "revisionId": appearance_revision,
                    "availableAt": available,
                    "evidenceQuality": "recorded_observation",
                    "componentCount": 12,
                    "componentRevisionIdsSha256":
                        replay.canonical_sha256([appearance_revision]),
                },
                {
                    "source": "teamGames",
                    "revisionId": f"case-tg:{spec['gameId']}:{origin}",
                    "availableAt": available,
                    "evidenceQuality": "recorded_observation",
                },
                {
                    "source": "identityRoster",
                    "revisionId": f"case-identity:{origin}",
                    "availableAt": available,
                    "evidenceQuality": "recorded_observation",
                },
                {
                    "source": "schedule",
                    "revisionId": f"case-sched:{origin}",
                    "availableAt": available,
                    "evidenceQuality": "verified_source_artifact",
                },
                {
                    "source": "scoring",
                    "revisionId": f"case-score:{origin}:{scoring_version}",
                    "availableAt": available,
                    "evidenceQuality": "recorded_observation",
                },
                {
                    "source": "quarterEvidence",
                    "revisionId": quarter_revision,
                    "availableAt": available,
                    "evidenceQuality": "recorded_observation",
                    "componentCount": 12,
                    "componentRevisionIdsSha256":
                        replay.canonical_sha256([quarter_revision]),
                },
            ],
            origin=origin, player_id=spec["playerId"],
            game_id=spec["gameId"], target_date=spec["targetDate"],
            sources={
                "roleEvents": {
                    "status": "no_events_known_at_origin",
                    "explicitFallback": True, "eventCount": 0},
            })
        vector = _feature_vector(fixture, spec["featureSet"])
        cases.append({
            "recordType": "preGameCase",
            "caseContractVersion": mf.CONTRACT_VERSION,
            "caseId": spec["caseId"],
            "outcomeId": spec["outcomeId"],
            "league": "fixture-league-primary",
            "season": str(spec["targetDate"])[:4],
            "scoringVersion": scoring_version,
            "scoringWeights": dict(weights),
            "featureVersion": mf.FEATURE_VERSION,
            "featureColumnsSha256": mf.feature_columns_sha256(),
            "featureVectorLength": len(mf.FEATURE_COLUMNS),
            "origin": origin,
            "informationCutoff": origin,
            "knownDateBound": origin,
            "caseWeight": float(spec.get("caseWeight", 1.0)),
            "outcomeWeight": 1.0,
            "targetDate": spec["targetDate"],
            "targetScheduledTipoff": spec["targetDate"] + "T19:00:00+00:00",
            "gameId": spec["gameId"],
            "playerId": spec["playerId"],
            "team": "1610612738",
            "opponent": "1610612747",
            "homeAway": "home",
            "features": vector,
            "missingness": [0] * len(mf.FEATURE_COLUMNS),
            "leadBucket": mf.lead_bucket(float(spec["leadDays"]) * 24.0),
            "originLeadOffsetDays": int(spec["leadDays"]),
            "inputProvenance": provenance,
            "knownStatus": {
                "reported": False, "raw": None, "category": None,
                "override": False, "publishedAt": None,
                "provenance": "unavailable_no_report",
            },
            "caseUniverse": mf.make_origin_universe_record(),
            "coverage": {
                "status": "usable", "reasons": [], "statusOverride": False,
                "historyGames": 6,
                **mf.make_origin_universe_coverage(
                    mf.make_origin_universe_record(),
                    team="1610612738", opponent="1610612747"),
            },
            "strata": {
                "roleBucket": spec["roleBucket"],
                "historyBucket": spec["historyBucket"],
                "leadBucket": mf.lead_bucket(float(spec["leadDays"]) * 24.0),
            },
            "seed": int(spec["seed"]),
            "sourceVersions": {"featureVersion": mf.FEATURE_VERSION},
            "split": spec["split"],
            "fold": spec.get("fold"),
        })
    store = mf._c25_engineering_sqlite_fixture_store(rows)
    return {
        "cases": cases, "outcomes": outcomes, "store": store, "rows": rows,
        "fixture": fixture,
    }


@functools.lru_cache(maxsize=1)
def cached_fit_result():
    dataset = build_dataset_from_fixture()
    return ms.fit_shooting_folds(
        dataset, folds=[1, 2, 3, 4, 5, 6], store=dataset["store"],
        scoring_weights=mr.PRIMARY_WEIGHTS,
        attempt_hgb_params=FAST_PARAMS,
        conversion_hgb_params=FAST_PARAMS,
        evidence_kind=ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
        synthetic_only=True, not_real_evidence=True,
        execution_timestamp=STAMP)


def _fold_entry(result, fold):
    return next(entry for entry in result["folds"]
                if int(entry["fold"]) == int(fold))


def _cases_by_fold_window(dataset, fold):
    spec = ms._rolling_fold_spec(fold)
    return [case for case in dataset["cases"]
            if spec["validationStart"] <= str(case["targetDate"])[:10]
            <= spec["validationEnd"]]


def _exposure_for_case(package, case):
    fixture = ms.resolve_a09a_exposure(
        case, exposure_package=package, require_physical=True)["exposure"]
    return fixture


def _selected_exposure_cases(dataset, package, fold):
    selected_ids = (dataset["fixture"]["expectations"]
                    .get("selectedExposureCaseIds", {}).get(str(fold), []))
    by_id = {case["caseId"]: case for case in dataset["cases"]}
    return [by_id[case_id] for case_id in selected_ids if case_id in by_id]


def _constant_exposure(case, minutes, draw_count=16, seed=777):
    n = int(draw_count)
    minutes = float(minutes)
    regulation = minutes if minutes <= 48.0 else 48.0
    overtime = max(0.0, minutes - 48.0)
    fixture = {
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "fixtureVersion": "a09b-test-constant-exposure-1",
        "caseId": case["caseId"], "outcomeId": case["outcomeId"],
        "playerId": case["playerId"], "gameId": case["gameId"],
        "origin": case["origin"], "seed": int(seed), "drawCount": n,
        "gameMinutes": [minutes] * n,
        "regulationMinutes": [regulation] * n,
        "overtimeMinutes": [overtime] * n,
        "scenarioIds": [f"{case['caseId']}::draw::{i:04d}" for i in range(n)],
        "fallbackFlags": [False] * n,
        "sourceFlags": ["a09b_test_constant_exposure"] * n,
        "periodProfiles": None,
        "rng": {"algorithm": "numpy.random.Generator(PCG64)",
                "seed": int(seed), "stream": "a09b-test",
                "deterministic": True},
        "provenance": {"source": "a09b_test"},
    }
    return fixture


def _rewrite_artifact(path, payload_mutator=None, manifest_mutator=None):
    path = Path(path)
    manifest_path = path / "artifact_manifest.json"
    payload_path = path / "payload.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload_mutator is not None:
        payload_mutator(payload)
    payload_bytes = mr.canonical_json(payload).encode("utf-8")
    payload_path.write_bytes(payload_bytes)
    manifest["files"]["payload.json"] = hashlib.sha256(
        payload_bytes).hexdigest()
    if manifest_mutator is not None:
        manifest_mutator(manifest, payload)
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    manifest["manifestSha256"] = mr.canonical_sha256(unsigned)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return manifest


class FoldMembershipAndLeakageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset_from_fixture()
        cls.result = cached_fit_result()

    def test_fold_membership_strictly_earlier_cutoffs_and_disjoint_outcomes(self):
        self.assertEqual(self.result["fitFolds"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(self.result["blockedFolds"], [])
        self.assertTrue(self.result["syntheticOnly"])
        self.assertTrue(self.result["notRealEvidence"])
        expected_cutoffs = {
            1: "2025-12-31T23:59:59.999999+00:00",
            2: "2026-01-28T23:59:59.999999+00:00",
            3: "2026-02-25T23:59:59.999999+00:00",
            4: "2026-03-25T23:59:59.999999+00:00",
            5: "2026-09-30T23:59:59.999999+00:00",
            6: "2026-10-28T23:59:59.999999+00:00",
        }
        expected_counts = {1: 48, 2: 153, 3: 159, 4: 165, 5: 171, 6: 177}
        for fold in range(1, 7):
            entry = _fold_entry(self.result, fold)
            self.assertEqual(entry["status"], "fitted")
            self.assertEqual(entry["staticFitCutoff"], expected_cutoffs[fold])
            self.assertTrue(entry["fitCutoffStrictlyBeforeEarliestValidationOrigin"])
            cutoff = replay.resolve_cutoff(entry["staticFitCutoff"])
            earliest = replay.parse_timestamp(
                entry["earliestValidationOrigin"])
            self.assertLess(
                replay.parse_timestamp(entry["staticFitCutoffBoundary"]),
                earliest)
            manifest = entry["fitManifest"]
            self.assertEqual(
                manifest["fitInformationCutoff"], expected_cutoffs[fold])
            self.assertTrue(manifest["authoritative"])
            self.assertTrue(entry["fitManifestAuthoritative"])
            self.assertTrue(entry["evidence"]["authoritativePointInTime"])
            self.assertTrue(entry["evidence"]["syntheticOnly"])
            self.assertTrue(entry["evidence"]["notRealEvidence"])
            self.assertEqual(manifest["fitManifestVersion"],
                             replay.FIT_MANIFEST_VERSION)
            self.assertEqual(manifest["modelVersion"],
                             ms.FOLD_MODEL_VERSION)
            self.assertEqual(manifest["calibrationVersion"],
                             ms.FOLD_CALIBRATION_VERSION)
            training_ids = list(manifest["trainingOutcomeIds"])
            self.assertEqual(len(training_ids), expected_counts[fold])
            self.assertEqual(training_ids, sorted(training_ids))
            validation_ids = set(entry["validation"]["outcomeIds"])
            self.assertFalse(set(training_ids) & validation_ids)
            # Every training outcome resolution is known at the fold cutoff.
            for oid in training_ids:
                day, game, player = oid.split("|")
                resolved = self.dataset["store"].resolve_as_of(
                    game, player, day, entry["staticFitCutoff"])
                self.assertEqual(resolved.get("status"), "resolved")
            for case in _cases_by_fold_window(self.dataset, fold):
                if case["outcomeId"] in set(training_ids):
                    self.fail("validation case outcome leaked into training")
            # Training revisions were known at the fold cutoff.
            snapshot = self.dataset["fixture"]["outcomeKinds"]
            for oid in training_ids:
                day, game, player = oid.split("|")
                resolved = self.dataset["store"].resolve_as_of(
                    game, player, day, entry["staticFitCutoff"])
                if resolved.get("status") == "resolved":
                    available = (resolved.get("outcome") or {}).get(
                        "revisionKnownFrom")
                    if available:
                        self.assertLessEqual(
                            replay.parse_timestamp(available),
                            replay.parse_timestamp(
                                replay.resolve_cutoff(
                                    entry["staticFitCutoff"])[
                                        "latestAllowedInputAvailability"]))
            self.assertEqual(
                entry["training"]["trainingLabelSnapshotSha256"],
                manifest.get("trainingLabelSnapshotSha256")
                or entry["evidence"]["trainingLabelSnapshotSha256"])
        fold1_ids = set(_fold_entry(self.result, 1)["training"]["outcomeIds"])
        fold2_ids = set(_fold_entry(self.result, 2)["training"]["outcomeIds"])
        fold1_val_ids = {
            case["outcomeId"] for case in _cases_by_fold_window(self.dataset, 1)}
        self.assertTrue(fold1_val_ids <= fold2_ids)
        self.assertFalse(set(_fold_entry(self.result, 2)["training"]["outcomeIds"])
                         & {case["outcomeId"] for case in
                            _cases_by_fold_window(self.dataset, 2)})
        # Fold 6 training includes fold-5 validation labels known by Oct 28.
        fold6_ids = set(_fold_entry(self.result, 6)["training"]["outcomeIds"])
        fold5_val_ids = {
            case["outcomeId"] for case in _cases_by_fold_window(self.dataset, 5)}
        self.assertTrue(fold5_val_ids <= fold6_ids)
        # Provisional/non-played/non-regular fixture rows never enter training.
        for fold in range(1, 7):
            ids = set(_fold_entry(self.result, fold)["training"]["outcomeIds"])
            for excluded_game_player in (
                    ("2025-12-10", "0022599901", "excl_prov"),
                    ("2025-12-11", "0022599902", "excl_dnp"),
                    ("2025-12-12", "0042599903", "excl_nonreg")):
                self.assertNotIn("|".join(excluded_game_player), ids)

    def test_stale_or_out_of_fold_case_is_excluded_without_draws(self):
        case = _cases_by_fold_window(self.dataset, 2)[0]
        candidate = _fold_entry(self.result, 1)["candidate"]
        exposure = _constant_exposure(case, 30.0)
        output = candidate.predict(
            case, draw_count=16, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure})
        self.assertEqual(output["coverage"]["status"], "excluded")
        self.assertEqual(output["coverage"]["reasonCode"], "fold_violation")
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertNotIn(key, output)
        validation = mr.validate_candidate_output(
            output, case, draw_count=16, scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=case["seed"], allow_rescore=False)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["excluded"])
        # Origin on/before the fold cutoff is also excluded.
        stale = copy.deepcopy(case)
        stale["targetDate"] = "2026-01-10"
        stale["origin"] = "2025-12-30T12:00:00+00:00"
        stale["informationCutoff"] = stale["origin"]
        stale["caseId"] = replay.case_id(
            stale["origin"], stale["targetDate"], stale["playerId"],
            stale["gameId"])
        stale_output = candidate.predict(
            stale, draw_count=16, seed=stale["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": _constant_exposure(stale, 30.0)})
        self.assertEqual(stale_output["coverage"]["status"], "excluded")
        self.assertIn(stale_output["coverage"]["reasonCode"],
                      ("fit_cutoff_not_before_origin", "fold_violation"))
        self.assertNotIn("scoreDraws", stale_output)

    def test_tampered_split_manifest_cutoff_or_membership_rejected(self):
        specs = ms._resolve_fold_specs([1])
        manifest_cases = [dict(case) for case in self.dataset["cases"]]
        manifest = mr.build_corrected_split_manifest(
            manifest_cases, self.dataset["outcomes"], splits={},
            folds=specs, store=self.dataset["store"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            execution_timestamp=STAMP, generated_at_utc=STAMP,
            refit_periods=[])
        bad_cutoff = copy.deepcopy(manifest)
        bad_cutoff["rollingFolds"][0]["staticFitCutoff"] = \
            "2026-01-20T00:00:00+00:00"
        bad_cutoff["rollingFolds"][0]["fitManifest"]["fitInformationCutoff"] = \
            "2026-01-20T00:00:00+00:00"
        with self.assertRaises(ValueError):
            ms.fit_shooting_folds(
                self.dataset, folds=[1], store=self.dataset["store"],
                split_manifest=bad_cutoff, scoring_weights=mr.PRIMARY_WEIGHTS,
                attempt_hgb_params=FAST_PARAMS,
                conversion_hgb_params=FAST_PARAMS,
                execution_timestamp=STAMP)
        bad_membership = copy.deepcopy(manifest)
        validation_ids = sorted({
            case["outcomeId"]
            for case in _cases_by_fold_window(self.dataset, 1)})
        bad_membership["rollingFolds"][0]["fitManifest"][
            "trainingOutcomeIds"] = sorted(
                set(bad_membership["rollingFolds"][0]["fitManifest"][
                    "trainingOutcomeIds"]) | {validation_ids[0]})
        with self.assertRaises(ValueError):
            ms.fit_shooting_folds(
                self.dataset, folds=[1], store=self.dataset["store"],
                split_manifest=bad_membership,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                attempt_hgb_params=FAST_PARAMS,
                conversion_hgb_params=FAST_PARAMS,
                execution_timestamp=STAMP)
        wrong_version = copy.deepcopy(manifest)
        wrong_version["splitManifestVersion"] = "part2-task1-split-manifest-1"
        with self.assertRaises(ValueError):
            ms.fit_shooting_folds(
                self.dataset, folds=[1], store=self.dataset["store"],
                split_manifest=wrong_version,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                attempt_hgb_params=FAST_PARAMS,
                conversion_hgb_params=FAST_PARAMS,
                execution_timestamp=STAMP)

    def test_future_revision_correction_does_not_change_earlier_folds(self):
        # Add a later correction for a fold-4 validation outcome known after
        # fold 3's cutoff (2026-02-25). Earlier fold fits/calibration must not
        # see it; fold 4+ may see it after its own cutoff only if known then.
        rows = copy.deepcopy(self.dataset["rows"])
        target_row = next(
            row for row in rows
            if row["date"] == "2026-04-10" and row["player"] == "v4_00")
        target_row["current"] = False
        target_row["known_until"] = "2026-05-01T06:00:00+00:00"
        corrected = copy.deepcopy(target_row)
        corrected["current"] = True
        corrected.pop("known_until", None)
        corrected["known_from"] = "2026-05-01T06:00:00+00:00"
        corrected["fg3m"] = 6
        corrected["ftm"] = 8
        corrected["fgm"] = 16
        corrected["pts"] = 2 * 16 + 6 + 8
        corrected["fga"] = 24
        corrected["fg3a"] = 10
        corrected["fta"] = 10
        rows.append(corrected)
        store = mf._c25_engineering_sqlite_fixture_store(rows)
        mutated = build_dataset_from_fixture()
        mutated["rows"] = rows
        mutated["store"] = store
        mutated_result = ms.fit_shooting_folds(
            mutated, folds=[1, 2, 3], store=store,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            attempt_hgb_params=FAST_PARAMS,
            conversion_hgb_params=FAST_PARAMS,
            evidence_kind=ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
            synthetic_only=True, not_real_evidence=True,
            execution_timestamp=STAMP)
        self.assertEqual(mutated_result["fitFolds"], [1, 2, 3])
        for fold in (1, 2, 3):
            original = _fold_entry(self.result, fold)
            other = _fold_entry(mutated_result, fold)
            self.assertEqual(
                original["training"]["outcomeIds"],
                other["training"]["outcomeIds"])
            self.assertEqual(
                original["oofCalibration"].get("sourceFolds"),
                other["oofCalibration"].get("sourceFolds"))
            self.assertEqual(original["fitManifestSha256"],
                             other["fitManifestSha256"])
        case = _cases_by_fold_window(mutated, 2)[0]
        exposure = _constant_exposure(case, 30.0, seed=999)
        before = _fold_entry(self.result, 2)["candidate"].predict(
            case, draw_count=16, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure})
        after = _fold_entry(mutated_result, 2)["candidate"].predict(
            case, draw_count=16, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure})
        for key in ("boxScoreDraws", "scoreDraws", "minutesDraws",
                    "scenarioIds"):
            self.assertEqual(before[key], after[key])
        self.assertEqual(before["provenance"]["ratesPerMinute"],
                         after["provenance"]["ratesPerMinute"])
        self.assertEqual(before["provenance"]["conversionProbabilities"],
                         after["provenance"]["conversionProbabilities"])
        self.assertEqual(before["fitManifest"], after["fitManifest"])


class EvidenceAndFallbackStatusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset_from_fixture()
        cls.result = cached_fit_result()

    def test_evidence_cohort_counts_and_non_authoritative_fail_closed(self):
        fold1 = _fold_entry(self.result, 1)
        evidence = fold1["evidence"]
        self.assertEqual(evidence["provisionalScoringOutcomeCount"], 1)
        self.assertEqual(evidence["diagnosticCohortOutcomeCount"], 0)
        counts = evidence["snapshotCounts"]
        self.assertGreaterEqual(counts.get("provisionalUnverifiedDisciplineExcluded", 0), 1)
        self.assertGreaterEqual(counts.get("nonPlayedExcluded", 0), 1)
        self.assertGreaterEqual(counts.get("nonRegularSeasonExcluded", 0), 1)
        self.assertNotIn("2025-12-10|0022599901|excl_prov",
                         fold1["training"]["outcomeIds"])
        # Non-authoritative labels (blank known_from) block the authoritative
        # fit instead of silently fitting or claiming OOF evidence.
        rows = copy.deepcopy(self.dataset["rows"])
        for row in rows:
            row.pop("known_from", None)
        store = mf._c25_engineering_sqlite_fixture_store(rows)
        blocked = ms.fit_shooting_folds(
            self.dataset["cases"], self.dataset["outcomes"], folds=[1, 2],
            store=store, scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True, attempt_hgb_params=FAST_PARAMS,
            conversion_hgb_params=FAST_PARAMS,
            evidence_kind=ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
            synthetic_only=True, not_real_evidence=True,
            execution_timestamp=STAMP)
        self.assertEqual(blocked["fitFolds"], [])
        self.assertEqual(blocked["blockedFolds"], [1, 2])
        self.assertIn("non_authoritative_training_labels",
                      blocked["blockerSummary"])
        for entry in blocked["folds"]:
            self.assertEqual(entry["status"], "blocked")
            self.assertIsNone(entry["candidate"])
            self.assertFalse(entry["fitManifestAuthoritative"])
            self.assertGreater(entry["evidence"]["diagnosticCohortOutcomeCount"], 0)
            self.assertTrue(entry["blockerDetails"][
                "non_authoritative_training_labels"]["missingInputs"])
        # No artifact is written for blocked folds.
        with tempfile.TemporaryDirectory(prefix="a09b-blocked-") as tmp:
            manifest = ms.export_shooting_oof_artifacts(
                blocked, Path(tmp) / "artifacts")
            self.assertEqual(manifest["fitFolds"], [])
            self.assertEqual(manifest["blockedFolds"], [1, 2])
            self.assertFalse((Path(tmp) / "artifacts" / "fold_1").exists())
            self.assertTrue((Path(tmp) / "artifacts" / "oof_manifest.json").exists())

    def test_zero_discipline_config_makes_provisional_labels_authoritative(self):
        zero_weights = dict(mr.PRIMARY_WEIGHTS)
        zero_weights["tf"] = 0.0
        zero_weights["ff"] = 0.0
        dataset = build_dataset_from_fixture(scoring_weights=zero_weights)
        result = ms.fit_shooting_folds(
            dataset, folds=[1], store=dataset["store"],
            scoring_weights=zero_weights,
            attempt_hgb_params=FAST_PARAMS,
            conversion_hgb_params=FAST_PARAMS,
            evidence_kind=ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
            synthetic_only=True, not_real_evidence=True,
            execution_timestamp=STAMP)
        self.assertEqual(result["fitFolds"], [1])
        entry = _fold_entry(result, 1)
        self.assertEqual(entry["evidence"]["provisionalScoringOutcomeCount"], 0)
        self.assertFalse(entry["evidence"]["disciplineRequired"])
        self.assertEqual(entry["training"]["outcomeCount"], 49)
        self.assertIn("2025-12-10|0022599901|excl_prov",
                      entry["training"]["outcomeIds"])
        self.assertEqual(entry["fitManifest"]["authoritative"], True)
        self.assertNotEqual(
            model.scoring_version(zero_weights),
            mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(entry["candidate"].scoring_weights, zero_weights)

    def test_excluded_official_zero_and_exposure_fallback_outputs(self):
        package = load_exposure_package_json()
        selected_cases = _selected_exposure_cases(self.dataset, package, 2)
        self.assertEqual(len(selected_cases), 2)
        case, case2 = selected_cases
        candidate = _fold_entry(self.result, 2)["candidate"]
        exposure = _exposure_for_case(package, case)
        usable = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure})
        self.assertEqual(mpc.classify_output(usable), mpc.STATUS_USABLE)
        self.assertTrue(usable["provenance"]["exposure"]["physicalBoundsValid"])
        self.assertEqual(
            usable["provenance"]["exposure"]["seamVersion"],
            ms.A09A_EXPOSURE_SEAM_VERSION)
        # The second selected exposure per fold includes a fallback draw.
        exposure2 = _exposure_for_case(package, case2)
        self.assertTrue(any(exposure2["fallbackFlags"]))
        fallback = candidate.predict(
            case2, draw_count=exposure2["drawCount"], seed=case2["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure2})
        self.assertEqual(mpc.classify_output(fallback), mpc.STATUS_FALLBACK)
        self.assertEqual(fallback["coverage"]["reason"], "exposure_fallback")
        self.assertEqual(fallback["fallbackMetadata"]["source"],
                         ms.CANDIDATE_ID)
        self.assertEqual(fallback["fallbackMetadata"]["reason"],
                         "exposure_fallback")
        self.assertEqual(fallback["predictionOutcome"]["status"],
                         mpc.STATUS_FALLBACK)
        mr.validate_candidate_output(
            fallback, case2, draw_count=exposure2["drawCount"],
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=case2["seed"],
            allow_rescore=False)
        # Head fallback propagation (e.g. thin/failed head) is explicit.
        head_fallback_candidate = copy.deepcopy(candidate)
        head_fallback_candidate.attempt_heads["ft"]["model"] = None
        head_fallback_candidate.attempt_heads["ft"]["fallback"] = True
        head_fallback_candidate.attempt_heads["ft"]["reason"] = \
            "thin_eligible_sample_fallback"
        head_fallback_candidate.attempt_heads["ft"]["featureFallbackRate"] = 0.07
        output = head_fallback_candidate.predict(
            case2, draw_count=exposure2["drawCount"], seed=case2["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure2})
        self.assertEqual(mpc.classify_output(output), mpc.STATUS_FALLBACK)
        self.assertEqual(output["coverage"]["reason"], "head_fallback")
        self.assertTrue(any("ft_attempt" in item for item in
                            output["coverage"]["fallbackHeads"]))
        self.assertIsNotNone(output["fallbackMetadata"])
        # Official Doubtful/Out override remains coherent official zero.
        override_case = copy.deepcopy(case)
        override_case["knownStatus"] = {
            "reported": True, "raw": "Out", "category": "out", "override": True,
            "publishedAt": case["origin"], "provenance": "a09b_test_override",
        }
        override_case["coverage"] = {
            **override_case["coverage"], "statusOverride": True}
        override_out = candidate.predict(
            override_case, draw_count=8, seed=override_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(mpc.classify_output(override_out),
                         mpc.STATUS_OFFICIAL_ZERO)
        self.assertEqual(override_out["minutesDraws"], [0.0] * 8)
        self.assertEqual(override_out["scoreDraws"], [0.0] * 8)
        for field in model.COUNTS:
            self.assertEqual(override_out["boxScoreDraws"][field], [0] * 8)
        self.assertTrue(override_out["predictionOutcome"]["officialStatusZero"])

    def test_official_head_fallback_reason_artifacts_roundtrip(self):
        # A fold artifact with fallback heads retains explicit fallback state.
        case = _cases_by_fold_window(self.dataset, 1)[0]
        candidate = _fold_entry(self.result, 1)["candidate"]
        fallback = copy.deepcopy(candidate)
        fallback.attempt_heads["fg2"]["model"] = None
        fallback.attempt_heads["fg2"]["fallback"] = True
        fallback.attempt_heads["fg2"]["reason"] = "thin_eligible_sample_fallback"
        fallback.attempt_heads["fg2"]["featureFallbackRate"] = 0.15
        with tempfile.TemporaryDirectory(prefix="a09b-fallback-art-") as tmp:
            path = Path(tmp) / "fold_1"
            ms.save_shooting_artifact(fallback, path)
            loaded = ms.load_fold_shooting_artifact(path)
            self.assertTrue(loaded.attempt_heads["fg2"]["fallback"])
            self.assertIsNone(loaded.attempt_heads["fg2"]["model"])
            out = loaded.predict(
                case, draw_count=16, seed=case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS,
                metadata={"exposure": _constant_exposure(case, 25.0)})
            self.assertEqual(mpc.classify_output(out), mpc.STATUS_FALLBACK)
            self.assertEqual(out["coverage"]["reason"], "head_fallback")
            self.assertIn("fg2_attempt", " ".join(
                out["coverage"]["fallbackHeads"]))


class WeightedTrainingAndSimulationContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset_from_fixture()
        cls.result = cached_fit_result()

    def test_positive_minutes_exposure_zero_attempts_retained_and_exact_points(self):
        rows = [row for row in self.dataset["rows"]
                if row["status"] == "played" and row["min"] > 0
                and float(row.get("minutes", 0) or 0) >= 0
                and row["date"] < "2026-01-10"][:48]
        # Use runner's fold-1 observation diagnostics (training cases are all
        # positive-minute played outcomes; zero-attempt rows retained).
        fold1 = _fold_entry(self.result, 1)
        obs_diag = fold1["observations"]
        self.assertEqual(obs_diag["eligibleObservations"], 48)
        self.assertEqual(obs_diag["zeroExposure"], 0)
        self.assertEqual(obs_diag["weightedObservations"], 48.0)
        for shot in ms.SHOT_TYPES:
            self.assertGreater(obs_diag["zeroAttemptsByShot"][shot], 0)
            self.assertGreater(obs_diag["weightedZeroAttemptsByShot"][shot], 0.0)
            self.assertGreater(obs_diag["weightedAttemptsByShot"][shot], 0.0)
        self.assertTrue(obs_diag["allOutcomeWeightSumsOne"])
        # Direct observation builder retains zero attempts, skips DNP/zero
        # minutes and flags invalid source box scores explicitly.
        zero_case = {
            "caseId": "zero-attempt", "outcomeId": "oid-zero",
            "targetDate": "2026-01-16", "features": [0.0] * len(mf.FEATURE_COLUMNS),
            "caseWeight": 1.0, "seed": 1, "knownStatus": {},
            "strata": {"roleBucket": "starter"},
        }
        zero_outcome = {
            "outcomeId": "oid-zero", "targetDate": "2026-01-16",
            "playedVerified": True, "minutes": 12.0,
            "boxScore": {
                "pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
                "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
                "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": 0, "ff": 0,
            },
        }
        zero_obs = ms.build_shooting_observations(
            [zero_case], {"oid-zero": zero_outcome},
            feature_columns=mf.FEATURE_COLUMNS)
        self.assertEqual(zero_obs["X"].shape[0], 1)
        self.assertTrue(np.all(zero_obs["attempts"] == 0))
        self.assertTrue(np.all(zero_obs["makes"] == 0))
        self.assertEqual(zero_obs["minutes"].tolist(), [12.0])
        self.assertEqual(zero_obs["diagnostics"]["zeroAttemptsByShot"],
                         {"fg2": 1, "fg3": 1, "ft": 1})
        dnp_case = copy.deepcopy(zero_case)
        dnp_case["caseId"] = "dnp-case"
        dnp_case["outcomeId"] = "oid-dnp"
        dnp_outcome = {
            "outcomeId": "oid-dnp", "targetDate": "2026-01-16",
            "playedVerified": False, "minutes": None, "boxScore": None,
        }
        dnp_obs = ms.build_shooting_observations(
            [dnp_case], {"oid-dnp": dnp_outcome},
            feature_columns=mf.FEATURE_COLUMNS)
        self.assertEqual(dnp_obs["X"].shape[0], 0)
        self.assertEqual(dnp_obs["diagnostics"]["outcomeNotPlayedVerified"], 1)
        zero_minute = copy.deepcopy(zero_outcome)
        zero_minute["minutes"] = 0.0
        zero_minute_case = copy.deepcopy(zero_case)
        zero_minute_case["caseId"] = "zero-min"
        zero_minute_case["outcomeId"] = "oid-zero-min"
        zero_minute_obs = ms.build_shooting_observations(
            [zero_minute_case], {"oid-zero-min": zero_minute},
            feature_columns=mf.FEATURE_COLUMNS)
        self.assertEqual(zero_minute_obs["X"].shape[0], 0)
        self.assertEqual(zero_minute_obs["diagnostics"]["zeroExposure"], 1)
        invalid_case = copy.deepcopy(zero_case)
        invalid_case["caseId"] = "invalid-box"
        invalid_case["outcomeId"] = "oid-invalid"
        invalid_outcome = copy.deepcopy(zero_outcome)
        invalid_outcome["outcomeId"] = "oid-invalid"
        invalid_outcome["boxScore"]["fg3m"] = 2
        invalid_outcome["boxScore"]["fg3a"] = 1
        invalid_obs = ms.build_shooting_observations(
            [invalid_case], {"oid-invalid": invalid_outcome},
            feature_columns=mf.FEATURE_COLUMNS)
        self.assertEqual(invalid_obs["X"].shape[0], 0)
        self.assertEqual(invalid_obs["diagnostics"]["invalidBoxScore"], 1)
        # Simulation retains zero attempts and exact point arithmetic.
        case = _cases_by_fold_window(self.dataset, 1)[0]
        exposure = _constant_exposure(case, 20.0, draw_count=64, seed=11)
        tiny = ms.simulate_shooting_draws(
            np.asarray([1e-8, 1e-8, 1e-8]),
            np.asarray([0.5, 0.5, 0.5]),
            exposure, seed=42)
        self.assertTrue(all(
            np.all(tiny["shotTypes"][shot]["attempts"] >= 0)
            for shot in ms.SHOT_TYPES))
        self.assertGreater(
            int(np.sum(tiny["shotTypes"]["fg2"]["attempts"] == 0)), 0)
        self.assertEqual(
            tiny["fields"]["pts"].tolist(),
            (2 * tiny["shotTypes"]["fg2"]["makes"]
             + 3 * tiny["shotTypes"]["fg3"]["makes"]
             + tiny["shotTypes"]["ft"]["makes"]).tolist())
        self.assertTrue(np.all(tiny["fields"]["fgm"] ==
                               tiny["shotTypes"]["fg2"]["makes"]
                               + tiny["shotTypes"]["fg3"]["makes"]))
        self.assertTrue(np.all(tiny["fields"]["fga"] ==
                               tiny["shotTypes"]["fg2"]["attempts"]
                               + tiny["shotTypes"]["fg3"]["attempts"]))
        # Candidate prediction exact identities over fixture exposure draws.
        candidate = _fold_entry(self.result, 1)["candidate"]
        fixture_exposure = _exposure_for_case(
            load_exposure_package_json(), case)
        out = candidate.predict(
            case, draw_count=fixture_exposure["drawCount"],
            seed=case["seed"], scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": fixture_exposure})
        box = out["boxScoreDraws"]
        for i in range(fixture_exposure["drawCount"]):
            self.assertEqual(
                box["pts"][i],
                2 * (box["fgm"][i] - box["fg3m"][i]) + 3 * box["fg3m"][i]
                + box["ftm"][i])
            self.assertGreaterEqual(box["fgm"][i] - box["fg3m"][i], 0)
            self.assertLessEqual(box["fgm"][i] - box["fg3m"][i],
                                 box["fga"][i] - box["fg3a"][i])
            self.assertLessEqual(box["fg3a"][i], box["fga"][i])
            self.assertLessEqual(box["fgm"][i], box["fga"][i])
            self.assertLessEqual(box["fg3m"][i], box["fg3a"][i])
            self.assertLessEqual(box["ftm"][i], box["fta"][i])
        self.assertEqual(out["minutesDraws"],
                         [float(v) for v in fixture_exposure["gameMinutes"]])

    def test_weighted_poisson_and_logistic_heads(self):
        X = np.zeros((6, 2), dtype=np.float32)
        columns = tuple(mf.FEATURE_COLUMNS[:2])
        params = {"learning_rate": 0.2, "max_iter": 200,
                  "max_leaf_nodes": 3, "min_samples_leaf": 1,
                  "l2_regularization": 0.0, "early_stopping": False,
                  "random_state": 7}
        # Weighted Poisson rate objective: attempts/minutes with sample weight
        # minutes*caseWeight gives 12/(30*6)=0.06667 per minute.
        head = ms.fit_attempt_head(
            X, np.asarray([12.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.asarray([30.0] * 6), np.asarray([1.0] * 6), "fg2",
            feature_columns=columns, params=params)
        self.assertFalse(head["fallback"])
        self.assertEqual(head["reason"], "fitted_poisson_hgb")
        self.assertEqual(head["model"].loss, "poisson")
        self.assertEqual(head["targetFormula"], "attempts / actual_minutes")
        self.assertEqual(head["sampleWeightFormula"],
                         "actual_minutes * caseWeight")
        self.assertEqual(head["weightedAttempts"], 12.0)
        self.assertEqual(head["weightedExposureMinutes"], 180.0)
        prediction = head["model"].predict(X)
        self.assertTrue(np.all(prediction > 0))
        self.assertAlmostEqual(float(prediction[0]), 12.0 / 180.0, delta=0.02)
        # Case weights shift the learned rate toward higher-weighted exposure.
        weighted_head = ms.fit_attempt_head(
            X, np.asarray([12.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.asarray([30.0] * 6), np.asarray([10.0] + [1.0] * 5), "fg2",
            feature_columns=columns, params=params)
        self.assertGreater(
            float(weighted_head["model"].predict(X)[0]),
            float(prediction[0]))
        self.assertEqual(weighted_head["weightedAttempts"], 120.0)
        self.assertEqual(weighted_head["weightedExposureMinutes"], 450.0)
        # Duplicating rows four times vs weight 4 gives the same weighted
        # Poisson objective and matching predictions.
        dup_weighted = ms.fit_attempt_head(
            X, np.asarray([12.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.asarray([30.0] * 6), np.asarray([4.0] + [1.0] * 5), "fg2",
            feature_columns=columns, params=params)
        dup_rows = np.zeros((9, 2), dtype=np.float32)
        dup_head = ms.fit_attempt_head(
            dup_rows,
            np.asarray([12.0] * 4 + [0.0] * 5),
            np.asarray([30.0] * 9), np.asarray([1.0] * 9), "fg2",
            feature_columns=columns, params=params)
        self.assertAlmostEqual(
            float(dup_head["model"].predict(X)[0]),
            float(dup_weighted["model"].predict(X)[0]), delta=1e-5)
        # Weighted logistic conversion: class weights makes/misses * caseWeight.
        conv = ms.fit_conversion_head(
            X, np.asarray([8.0, 0.0, 6.0, 0.0, 5.0, 1.0]),
            np.asarray([10.0] * 6),
            np.asarray([1.0, 1.0, 2.0, 1.0, 1.0, 1.0]), "fg2",
            feature_columns=columns, params=params)
        self.assertFalse(conv["fallback"])
        self.assertEqual(conv["reason"], "fitted_weighted_log_loss_hgb")
        self.assertEqual(conv["model"].loss, "log_loss")
        self.assertEqual(conv["class1Rows"], 4)
        self.assertEqual(conv["class0Rows"], 6)
        self.assertEqual(conv["weightedAttempts"], 70.0)
        self.assertEqual(conv["weightedMakes"], 26.0)
        self.assertIn("class1 weight=makes*caseWeight", conv["rowRule"])
        self.assertIn("class0 weight=(attempts-makes)*caseWeight",
                      conv["rowRule"])
        prob = conv["model"].predict_proba(X)[:, 1]
        self.assertTrue(np.all((prob > 0) & (prob < 1)))
        # Weighted makes/misses change the fitted probability.
        conv_weighted = ms.fit_conversion_head(
            X, np.asarray([8.0, 0.0, 6.0, 0.0, 5.0, 1.0]),
            np.asarray([10.0] * 6),
            np.asarray([10.0, 0.1, 10.0, 0.1, 10.0, 0.1]), "fg2",
            feature_columns=columns, params=params)
        self.assertGreater(
            float(conv_weighted["model"].predict_proba(X)[:, 1][0]),
            float(prob[0]))
        # Zero-attempt rows are skipped; one-class/thin samples fall back.
        skipped = ms.fit_conversion_head(
            X[:2], np.asarray([0.0, 0.0]), np.asarray([0.0, 0.0]),
            np.asarray([1.0, 1.0]), "fg3", feature_columns=columns)
        self.assertTrue(skipped["fallback"])
        self.assertEqual(skipped["excludedZeroAttemptObservations"], 2)
        one_class = ms.fit_conversion_head(
            X, np.asarray([6.0] * 6),
            np.asarray([6.0] * 6), np.asarray([1.0] * 6), "fg3",
            feature_columns=columns)
        self.assertTrue(one_class["fallback"])
        self.assertEqual(one_class["reason"],
                         "all_one_conversion_beta_prior_fallback")
        thin = ms.fit_conversion_head(
            X[:2], np.asarray([1.0, 0.0]), np.asarray([2.0, 2.0]),
            np.asarray([1.0, 1.0]), "ft", feature_columns=columns)
        self.assertTrue(thin["fallback"])
        self.assertEqual(thin["reason"],
                         "thin_eligible_sample_beta_prior_fallback")
        # Fixture fold-1 heads are actual boosted estimators (no fixture
        # placeholder heads), with explicit frozen parameter provenance.
        fold1_candidate = _fold_entry(cached_fit_result(), 1)["candidate"]
        for shot in ms.SHOT_TYPES:
            self.assertIsNotNone(fold1_candidate.attempt_heads[shot]["model"])
            self.assertEqual(
                fold1_candidate.attempt_heads[shot]["model"].loss, "poisson")
            self.assertIsNotNone(
                fold1_candidate.conversion_heads[shot]["model"])
            self.assertEqual(
                fold1_candidate.conversion_heads[shot]["model"].loss,
                "log_loss")
        self.assertEqual(
            fold1_candidate.tuning_metadata["source"],
            "caller_supplied")

    def test_scoring_minute_configs_ties_negative_and_bonuses(self):
        dataset = self.dataset
        case = _cases_by_fold_window(dataset, 2)[0]
        candidate = _fold_entry(self.result, 2)["candidate"]
        exposure = _exposure_for_case(load_exposure_package_json(), case)
        n = exposure["drawCount"]
        minutes = [float(value) for value in exposure["gameMinutes"]]
        configs = {
            "primary": mr.PRIMARY_WEIGHTS,
            "alternate": mr.ALTERNATE_WEIGHTS,
            "minute": mr.MINUTE_WEIGHTS,
        }
        for label, weights in configs.items():
            out = candidate.predict(
                case, draw_count=n, seed=case["seed"],
                scoring_weights=weights, metadata={"exposure": exposure})
            self.assertEqual(out["scoringVersion"],
                             model.scoring_version(weights))
            self.assertEqual(out["minutesDraws"], minutes)
            validate = mr.validate_candidate_output(
                out, case, draw_count=n, scoring_weights=weights,
                expected_seed=case["seed"], allow_rescore=False)
            self.assertTrue(validate["valid"])
            if sl.requires_minutes(weights):
                self.assertTrue(validate["requiresMinutes"])
                self.assertEqual(out["scoringVersion"],
                                 mr.MINUTE_SCORING_VERSION)
            fields = out["boxScoreDraws"]
            expected = sl.score_box_arrays(
                fields, weights, minutes=minutes,
                context=f"test rescore {label}")
            self.assertEqual(out["scoreDraws"],
                             [float(value) for value in expected])
        # Strict tie rule: exact threshold values do not beat.
        draws = [22.0, 22.0, 22.01, 22.0]
        probs = mr.threshold_probabilities(draws, [22.0], strict=True)
        self.assertAlmostEqual(float(probs[22.0]), 0.25, places=12)
        non_strict = mr.threshold_probabilities(draws, [22.0], strict=False)
        self.assertAlmostEqual(float(non_strict[22.0]), 1.0, places=12)
        # Construct a coherent negative/bonus line and verify exact scoring.
        box_line = {
            "pts": 42, "fgm": 16, "fga": 30, "fg3m": 4, "fg3a": 10,
            "ftm": 6, "fta": 6, "oreb": 8, "dreb": 12, "ast": 15,
            "stl": 2, "blk": 1, "tov": 3, "pf": 2, "tf": 1, "ff": 1,
        }
        arrays = {
            field: np.asarray([box_line[field]], dtype=np.int64)
            for field in model.COUNTS}
        score = ms.score_box_fields(
            arrays, mr.PRIMARY_WEIGHTS, minutes=np.asarray([36.5]))[0]
        expected_line = sl.score_scoring_line(
            box_line, mr.PRIMARY_WEIGHTS, minutes=36.5)
        self.assertEqual(score, expected_line)
        # Bonus dependencies (40+ pts, 15+ ast, 20+ reb, DD/TD) are active and
        # contribution is exactly the weighted bonus/dd/td terms.
        no_bonus_weights = dict(mr.PRIMARY_WEIGHTS)
        for key in ("bonus_pt_40p", "bonus_pt_50p", "bonus_ast_15p",
                    "bonus_reb_20p", "dd", "td"):
            no_bonus_weights[key] = 0.0
        no_bonus_score = sl.score_scoring_line(
            box_line, no_bonus_weights, minutes=36.5)
        self.assertAlmostEqual(
            score - no_bonus_score,
            mr.PRIMARY_WEIGHTS["bonus_pt_40p"]
            + mr.PRIMARY_WEIGHTS["bonus_ast_15p"]
            + mr.PRIMARY_WEIGHTS["bonus_reb_20p"]
            + mr.PRIMARY_WEIGHTS["dd"]
            + mr.PRIMARY_WEIGHTS["td"],
            places=9)
        self.assertGreater(score - no_bonus_score, 0.0)
        negative_line = {
            "pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
            "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
            "stl": 0, "blk": 0, "tov": 3, "pf": 0, "tf": 2, "ff": 2,
        }
        negative = ms.score_box_fields(
            {field: np.asarray([negative_line[field]], dtype=np.int64)
             for field in model.COUNTS},
            mr.PRIMARY_WEIGHTS, minutes=np.asarray([10.0]))[0]
        self.assertLess(negative, 0.0)
        self.assertEqual(negative, sl.score_scoring_line(
            negative_line, mr.PRIMARY_WEIGHTS, minutes=10.0))
        # Minute-weighted exact defect example (A16a 32.5-min 10-pt row).
        defect_line = {
            "pts": 10, "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 2,
            "ftm": 1, "fta": 2, "oreb": 1, "dreb": 3, "ast": 2,
            "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
        }
        defect_score = ms.score_box_fields(
            {field: np.asarray([defect_line[field]], dtype=np.int64)
             for field in model.COUNTS},
            {"min": 1.0, "pts": 1.0}, minutes=np.asarray([32.5]))[0]
        self.assertEqual(defect_score, 42.5)
        # Compact distribution uses strict threshold probabilities too.
        out = candidate.predict(
            case, draw_count=n, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        compact = ms.compact_shooting_distribution(out, thresholds=[0.0])
        self.assertEqual(
            compact["thresholds"]["0.0"]["strictBeatProbability"],
            round(float(np.mean(np.asarray(out["scoreDraws"]) > 0.0)), 8))
        self.assertEqual(
            compact["thresholds"]["0.0"]["tieProbability"],
            round(float(np.mean(np.asarray(out["scoreDraws"]) == 0.0)), 8))
        self.assertTrue(compact["identities"]["pointsIdentityExact"])
        self.assertTrue(compact["identities"]["allCountsNonnegativeIntegers"])


class EarlierOofDispersionCalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset_from_fixture()
        cls.result = cached_fit_result()

    def test_gamma_beta_earlier_oof_only_and_defaults_for_fold1(self):
        fold1 = _fold_entry(self.result, 1)["oofCalibration"]
        self.assertTrue(fold1["defaultsApplied"])
        self.assertEqual(fold1["sourceFolds"], [])
        self.assertEqual(fold1["validationObservations"], 0)
        self.assertEqual(fold1["reason"],
                         "no_earlier_out_of_fold_observations_known_at_fit_cutoff")
        self.assertEqual(fold1["gammaShapes"],
                         {shot: "inf" for shot in ms.SHOT_TYPES})
        self.assertEqual(fold1["betaConcentrations"],
                         {shot: "inf" for shot in ms.SHOT_TYPES})
        self.assertTrue(fold1["earlierFoldOnly"])
        self.assertFalse(fold1["currentOrLaterFoldUsed"])
        expected_validation_ids = sorted({
            case["outcomeId"]
            for case in _cases_by_fold_window(self.dataset, 1)})
        expected_obs = len(_cases_by_fold_window(self.dataset, 1))
        expected_source_folds = {
            2: [1],
            3: [1, 2],
            4: [1, 2, 3],
            5: [1, 2, 3, 4],
            6: [1, 2, 3, 4, 5],
        }
        for fold in range(2, 7):
            entry = _fold_entry(self.result, fold)
            calibration = entry["oofCalibration"]
            self.assertFalse(calibration["defaultsApplied"])
            self.assertEqual(calibration["sourceFolds"],
                             expected_source_folds[fold])
            self.assertEqual(
                [item["fold"] for item in calibration["foldContributions"]],
                expected_source_folds[fold])
            self.assertTrue(calibration["earlierFoldOnly"])
            self.assertFalse(calibration["currentOrLaterFoldUsed"])
            self.assertTrue(calibration["allLabelsKnownAtFoldCutoff"])
            self.assertNotIn(fold, calibration["sourceFolds"])
            self.assertGreater(calibration["validationObservations"], 100)
            # Labels used for fold f calibration were known at its cutoff.
            cutoff_allowed = replay.resolve_cutoff(
                entry["staticFitCutoff"])["latestAllowedInputAvailability"]
            if calibration["maxLabelAvailability"]:
                self.assertLessEqual(
                    replay.parse_timestamp(calibration["maxLabelAvailability"]),
                    replay.parse_timestamp(cutoff_allowed))
                self.assertLess(
                    replay.parse_timestamp(calibration["maxLabelAvailability"]),
                    replay.parse_timestamp(entry["earliestValidationOrigin"]))
            # Fold-1 OOF contribution is exactly the fold-1 validation labels
            # known at the fold cutoff; no fold>=f outcomes are present.
            fold1_contrib = next(
                item for item in calibration["foldContributions"]
                if item["fold"] == 1)
            self.assertEqual(
                fold1_contrib["outcomeIdsSha256"],
                mr.canonical_sha256(expected_validation_ids))
            self.assertEqual(fold1_contrib["targetDateMin"], "2026-01-16")
            self.assertEqual(fold1_contrib["targetDateMax"], "2026-01-16")
            self.assertEqual(fold1_contrib["eligibleObservations"],
                             expected_obs)
            if fold == 2:
                self.assertEqual(calibration["validationOutcomes"],
                                 calibration["validationObservations"])
            self.assertTrue(any(
                item["fold"] == 1 for item in
                calibration["foldContributions"]))
        # Fold 2 selects finite earlier-OOF Gamma/Beta dispersion from the
        # overdispersed fold-1 validation predictions (not defaults).
        fold2 = _fold_entry(self.result, 2)
        calibration2 = fold2["oofCalibration"]
        self.assertEqual(calibration2["validationObservations"], 105)
        self.assertEqual(calibration2["validationOutcomes"], 105)
        for shot in ms.SHOT_TYPES:
            self.assertNotEqual(str(fold2["selectedGammaShapes"][shot]),
                                "inf")
        # Earlier-OOF Beta calibration selected finite concentrations for at
        # least one shot (fg2 legitimately retains Binomial on log score).
        self.assertTrue(any(
            str(fold2["selectedBetaConcentrations"][shot]) != "inf"
            for shot in ms.SHOT_TYPES))
        self.assertNotEqual(
            str(fold2["selectedBetaConcentrations"]["fg3"]), "inf")
        self.assertGreater(
            calibration2["gammaDiagnostics"]["diagnostics"]["fg2"]["pooled"][
                "pearsonDispersion"], 1.0)
        self.assertGreater(
            calibration2["betaDiagnostics"]["diagnostics"]["fg2"]["pooled"][
                "pearsonDispersion"], 1.0)
        self.assertIn(
            "earlier_out_of_fold", calibration2["reason"])
        self.assertEqual(
            fold2["tuningMetadata"]["source"], "caller_supplied")
        self.assertFalse(fold2["tuningMetadata"]["selectionUsesOutcomes"])

    def test_calibration_ignores_current_and_later_fold_outcomes(self):
        # Mutate a fold-4 validation outcome and add a future-known correction
        # for it; fold 3's calibration must not change.
        rows = copy.deepcopy(self.dataset["rows"])
        target = next(
            row for row in rows
            if row["date"] == "2026-04-10" and row["player"] == "v4_00")
        target["current"] = False
        target["known_until"] = "2026-05-01T06:00:00+00:00"
        corrected = copy.deepcopy(target)
        corrected["current"] = True
        corrected.pop("known_until", None)
        corrected["known_from"] = "2026-05-01T06:00:00+00:00"
        corrected["pts"] = 51
        corrected["fgm"] = 18
        corrected["fga"] = 30
        corrected["fg3m"] = 7
        corrected["fg3a"] = 13
        corrected["ftm"] = 8
        corrected["fta"] = 8
        rows.append(corrected)
        store = mf._c25_engineering_sqlite_fixture_store(rows)
        dataset = build_dataset_from_fixture()
        dataset["rows"] = rows
        dataset["store"] = store
        result = ms.fit_shooting_folds(
            dataset, folds=[1, 2, 3], store=store,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            attempt_hgb_params=FAST_PARAMS,
            conversion_hgb_params=FAST_PARAMS,
            evidence_kind=ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
            synthetic_only=True, not_real_evidence=True,
            execution_timestamp=STAMP)
        for fold in (2, 3):
            original = _fold_entry(self.result, fold)["oofCalibration"]
            mutated = _fold_entry(result, fold)["oofCalibration"]
            self.assertEqual(original["sourceFolds"], mutated["sourceFolds"])
            self.assertEqual(original["validationObservations"],
                             mutated["validationObservations"])
            self.assertEqual(original["gammaShapes"], mutated["gammaShapes"])
            self.assertEqual(original["betaConcentrations"],
                             mutated["betaConcentrations"])
            self.assertEqual(
                [item["outcomeIdsSha256"]
                 for item in original["foldContributions"]],
                [item["outcomeIdsSha256"]
                 for item in mutated["foldContributions"]])


class ExposureSeamAndDeterminismTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset_from_fixture()
        cls.result = cached_fit_result()
        cls.exposure_package = load_exposure_package_json()

    def test_a09a_exposure_seam_inputs_identity_physical_bounds_and_determinism(self):
        case = _cases_by_fold_window(self.dataset, 2)[0]
        candidate = _fold_entry(self.result, 2)["candidate"]
        exposure = _exposure_for_case(self.exposure_package, case)
        report = ms._physical_exposure_report(exposure)
        self.assertTrue(report["physicalBoundsValid"])
        seed = int(case["seed"])
        outputs = []
        metadata_variants = [
            {"exposure": exposure},
            {"exposure": {"exposure": exposure}},
            {"exposurePackage": self.exposure_package},
            {"a09aExposurePackage": self.exposure_package},
            {"caseExposures": {case["caseId"]: exposure}},
            {"a09aExposures": {case["caseId"]: exposure}},
            {"exposureProvider": lambda _case: exposure},
        ]
        for metadata in metadata_variants:
            out = candidate.predict(
                case, draw_count=exposure["drawCount"], seed=seed,
                scoring_weights=mr.PRIMARY_WEIGHTS, metadata=metadata)
            outputs.append(out)
            self.assertEqual(out["scenarioIds"], exposure["scenarioIds"])
            self.assertEqual(out["minutesDraws"],
                             [float(value) for value in exposure["gameMinutes"]])
            self.assertEqual(
                out["provenance"]["exposure"]["scenarioIdsSha256"],
                mr.canonical_sha256(exposure["scenarioIds"]))
            self.assertEqual(
                out["provenance"]["exposure"]["seamVersion"],
                ms.A09A_EXPOSURE_SEAM_VERSION)
        canonical_hashes = {mr.canonical_sha256(item) for item in outputs}
        self.assertEqual(len(canonical_hashes), 1)
        # Compact A09a draw payload with minutesDraws + explicit physical split
        # produces the identical exposure/output representation.
        draw_payload = {
            "fixtureVersion": "a09a-custom-draws-1",
            "caseId": case["caseId"], "outcomeId": case["outcomeId"],
            "playerId": case["playerId"], "gameId": case["gameId"],
            "origin": case["origin"], "seed": exposure["seed"],
            "drawCount": exposure["drawCount"],
            "minutesDraws": list(exposure["gameMinutes"]),
            "regulationMinutes": list(exposure["regulationMinutes"]),
            "overtimeMinutes": list(exposure["overtimeMinutes"]),
            "scenarioIds": list(exposure["scenarioIds"]),
            "fallbackFlags": list(exposure["fallbackFlags"]),
            "sourceFlags": list(exposure["sourceFlags"]),
            "provenance": {"source": "a09a_draw_payload_test"},
        }
        normalized, seam_report = ms.normalize_a09a_exposure(
            case, draw_payload)
        self.assertEqual(seam_report["sourceKind"], "a09a_exposure_draws")
        self.assertFalse(seam_report["derivedPhysicalSplit"])
        self.assertEqual(normalized["gameMinutes"],
                         [float(v) for v in exposure["gameMinutes"]])
        out_payload = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=seed,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposureDraws": draw_payload})
        self.assertEqual(out_payload["boxScoreDraws"],
                         outputs[0]["boxScoreDraws"])
        self.assertEqual(out_payload["scoreDraws"],
                         outputs[0]["scoreDraws"])
        self.assertEqual(out_payload["minutesDraws"],
                         outputs[0]["minutesDraws"])
        self.assertEqual(out_payload["scenarioIds"],
                         outputs[0]["scenarioIds"])
        self.assertEqual(out_payload["provenance"]["ratesPerMinute"],
                         outputs[0]["provenance"]["ratesPerMinute"])
        # A <=48-minute draw payload without explicit split derives a
        # deterministic regulation-only split; above-48 requires explicit OT.
        within48 = {
            "caseId": case["caseId"], "outcomeId": case["outcomeId"],
            "playerId": case["playerId"], "gameId": case["gameId"],
            "origin": case["origin"], "seed": 123, "drawCount": 4,
            "minutesDraws": [20.0, 30.25, 48.0, 47.999999],
        }
        exp48, report48 = ms.normalize_a09a_exposure(case, within48)
        self.assertTrue(report48["derivedPhysicalSplit"])
        self.assertEqual(exp48["regulationMinutes"],
                         [20.0, 30.25, 48.0, 47.999999])
        self.assertEqual(exp48["overtimeMinutes"], [0.0] * 4)
        self.assertEqual(len(exp48["scenarioIds"]), 4)
        above48 = {
            "caseId": case["caseId"], "outcomeId": case["outcomeId"],
            "playerId": case["playerId"], "gameId": case["gameId"],
            "origin": case["origin"], "seed": 123, "drawCount": 2,
            "minutesDraws": [50.0, 30.0],
        }
        with self.assertRaisesRegex(ValueError, "without explicit"):
            ms.normalize_a09a_exposure(case, above48)
        # Physical A05 invariants: regulation <= 48, OT >= game - 48, exact
        # game = regulation + overtime, positive minutes.
        bad_physical = copy.deepcopy(exposure)
        bad_physical["overtimeMinutes"][3] = 1.0  # game 52.5 requires OT>=4.5
        with self.assertRaises(ValueError):
            ms.normalize_a09a_exposure(case, bad_physical)
        bad_regulation = copy.deepcopy(exposure)
        bad_regulation["regulationMinutes"][0] = 49.0
        bad_regulation["gameMinutes"][0] = 49.0
        with self.assertRaises(ValueError):
            ms.normalize_a09a_exposure(case, bad_regulation)
        mismatched = copy.deepcopy(exposure)
        mismatched["caseId"] = "another-case"
        with self.assertRaises(ValueError):
            ms.normalize_a09a_exposure(case, mismatched)
        with self.assertRaisesRegex(ValueError, "require a shared exposure"):
            candidate.predict(
                case, draw_count=exposure["drawCount"], seed=seed,
                scoring_weights=mr.PRIMARY_WEIGHTS)
        with self.assertRaises(ValueError):
            candidate.predict(
                case, draw_count=exposure["drawCount"] - 1, seed=seed,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                metadata={"exposure": exposure})
        # Determinism: same seed identical; different seed differs; sampled
        # exposure actually drives attempt means without changing rates.
        repeated = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=seed,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure})
        self.assertEqual(mr.canonical_sha256(repeated),
                         mr.canonical_sha256(outputs[0]))
        other_seed = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=seed + 1,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure})
        self.assertNotEqual(mr.canonical_sha256(other_seed),
                            mr.canonical_sha256(outputs[0]))
        exp20 = _constant_exposure(case, 20.0, draw_count=512, seed=44)
        exp40 = _constant_exposure(case, 40.0, draw_count=512, seed=44)
        out20 = candidate.predict(
            case, draw_count=512, seed=seed,
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exp20})
        out40 = candidate.predict(
            case, draw_count=512, seed=seed,
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exp40})
        self.assertEqual(out20["provenance"]["ratesPerMinute"],
                         out40["provenance"]["ratesPerMinute"])
        self.assertEqual(out20["provenance"]["conversionProbabilities"],
                         out40["provenance"]["conversionProbabilities"])
        mean20 = float(np.mean(out20["boxScoreDraws"]["fga"]))
        mean40 = float(np.mean(out40["boxScoreDraws"]["fga"]))
        self.assertGreater(mean40, mean20 * 1.6)
        self.assertLess(mean40, mean20 * 2.4)
        self.assertEqual(
            out20["provenance"]["minutesSource"],
            "shared_exposure_gameMinutes_preserved_without_regeneration")
        self.assertTrue(
            out20["provenance"]["exposure"]["physicalBoundsValid"])

    def test_exposure_package_roundtrip_and_compact_predictions(self):
        package = ms.load_a09a_exposure_package(EXPOSURE_PATH)
        self.assertTrue(package["syntheticOnly"])
        self.assertTrue(package["notRealEvidence"])
        self.assertEqual(package["contractVersion"],
                         mr.EXPOSURE_CONTRACT_VERSION)
        self.assertGreaterEqual(package["exposureCount"], 12)
        sampled = next(iter(package["byCaseId"].values()))
        self.assertIn("gameMinutes", sampled)
        pred_packages = []
        for _ in range(2):
            pred_packages.append(ms.export_fold_predictions_package(
                self.result, self.dataset, exposure_package=package,
                folds=[1, 2], scoring_weights=mr.PRIMARY_WEIGHTS,
                generated_at_utc=STAMP))
        self.assertEqual(
            pred_packages[0]["deterministicPackageSha256"],
            pred_packages[1]["deterministicPackageSha256"])
        package_data = pred_packages[0]
        self.assertEqual(package_data["packageVersion"],
                         ms.FOLD_PREDICTIONS_VERSION)
        self.assertEqual(package_data["coverage"]["caseCount"], 4)
        self.assertEqual(package_data["coverage"]["usableCases"], 2)
        self.assertEqual(package_data["coverage"]["fallbackCases"], 2)
        self.assertTrue(package_data["syntheticOnly"])
        self.assertTrue(package_data["notRealEvidence"])
        self.assertEqual(
            package_data["a09aExposureSeamVersion"],
            ms.A09A_EXPOSURE_SEAM_VERSION)
        for record in package_data["cases"]:
            self.assertEqual(record["distribution"]["drawCount"], 16)
            self.assertTrue(record["distribution"]["identities"][
                "pointsIdentityExact"])
            self.assertEqual(record["distribution"]["status"],
                             record["status"])
            self.assertTrue(record["exposure"]["physicalBoundsValid"])
            self.assertIn(record["status"],
                          (mpc.STATUS_USABLE, mpc.STATUS_FALLBACK))
            if record["status"] == mpc.STATUS_FALLBACK:
                self.assertEqual(record["fallbackMetadata"]["reason"],
                                 "exposure_fallback")
            self.assertEqual(record["distribution"]["minutes"]["count"], 16)
        with tempfile.TemporaryDirectory(prefix="a09b-pred-pkg-") as tmp:
            draws_path = Path(tmp) / "draws.jsonl.gz"
            pkg = ms.export_fold_predictions_package(
                self.result, self.dataset, exposure_package=package,
                folds=[1, 2], scoring_weights=mr.PRIMARY_WEIGHTS,
                generated_at_utc=STAMP, include_draws_path=draws_path)
            self.assertEqual(pkg["deterministicPackageSha256"],
                             package_data["deterministicPackageSha256"])
            self.assertTrue(draws_path.exists())
            lines = [json.loads(line) for line in gzip.open(
                draws_path, "rt", encoding="utf-8") if line.strip()]
            self.assertEqual(len(lines), 4)
            for line in lines:
                self.assertEqual(len(line["minutesDraws"]), 16)
                self.assertEqual(len(line["scoreDraws"]), 16)
                box = line["boxScoreDraws"]
                for index in range(16):
                    self.assertEqual(
                        box["pts"][index],
                        2 * box["fgm"][index] + box["fg3m"][index]
                        + box["ftm"][index])
                    self.assertEqual(line["scoreDraws"][index],
                                     line["scoreDraws"][index])


class ArtifactAndCliIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset_from_fixture()
        cls.result = cached_fit_result()
        cls.exposure_package = load_exposure_package_json()

    def test_fold_artifact_roundtrip_provenance_verify_and_version_rejection(self):
        with tempfile.TemporaryDirectory(prefix="a09b-artifact-") as tmp:
            root = Path(tmp) / "artifacts"
            manifest = ms.export_shooting_oof_artifacts(
                self.result, root, write_sha256sums=True)
            self.assertEqual(manifest["oofManifestVersion"],
                             ms.FOLD_MANIFEST_VERSION)
            self.assertEqual(manifest["fitFolds"], [1, 2, 3, 4, 5, 6])
            self.assertEqual(manifest["blockedFolds"], [])
            self.assertTrue(manifest["syntheticOnly"])
            self.assertTrue(manifest["notRealEvidence"])
            self.assertTrue((root / "SHA256SUMS").exists())
            for fold in range(1, 7):
                fold_dir = root / f"fold_{fold}"
                for name in ("artifact_manifest.json", "payload.json",
                             "models.pkl"):
                    self.assertTrue((fold_dir / name).exists())
                artifact_manifest = json.loads(
                    (fold_dir / "artifact_manifest.json").read_text())
                payload = json.loads(
                    (fold_dir / "payload.json").read_text())
                self.assertEqual(artifact_manifest["artifactContractVersion"],
                                 mr.ARTIFACT_CONTRACT_VERSION)
                self.assertEqual(artifact_manifest["foldArtifactKind"],
                                 ms.FOLD_ARTIFACT_KIND)
                self.assertEqual(artifact_manifest["fold"], fold)
                self.assertEqual(payload["payloadVersion"],
                                 ms.FOLD_ARTIFACT_VERSION)
                self.assertEqual(payload["artifactKind"],
                                 ms.FOLD_ARTIFACT_KIND)
                self.assertEqual(payload["fold"], fold)
                self.assertEqual(payload["foldWindow"],
                                 ms._rolling_fold_spec(fold))
                self.assertEqual(payload["dispersionBasis"],
                                 "earlier_out_of_fold_predictions_known_at_fit_cutoff")
                self.assertEqual(payload["evidenceKind"],
                                 ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND)
                self.assertTrue(payload["syntheticOnly"])
                self.assertTrue(payload["notRealEvidence"])
                self.assertIn("oofCalibration", payload)
                self.assertIn("tuningMetadata", payload)
                self.assertIn("trainingMetadata", payload)
                self.assertIn("deterministicOutputContract", payload)
                self.assertEqual(payload["fitManifestSha256"],
                                 mr.canonical_sha256(payload["fitManifest"]))
                self.assertEqual(payload["modelsSha256"],
                                 artifact_manifest["files"]["models.pkl"])
                self.assertIn("fold", payload["sourceVersions"])
                for name, digest in artifact_manifest["files"].items():
                    self.assertEqual(
                        hashlib.sha256(
                            (fold_dir / name).read_bytes()).hexdigest(),
                        digest)
                unsigned = {key: value for key, value in
                            artifact_manifest.items()
                            if key != "manifestSha256"}
                self.assertEqual(artifact_manifest["manifestSha256"],
                                 mr.canonical_sha256(unsigned))
            # Best-effort SHA256SUMS verify (raw-file-sha256 semantics).
            for line in (root / "SHA256SUMS").read_text().splitlines():
                digest, relative = line.split("  ", 1)
                self.assertEqual(
                    hashlib.sha256((root / relative).read_bytes()).hexdigest(),
                    digest)
            before = {
                path.relative_to(root).as_posix():
                (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in root.rglob("*") if path.is_file()}
            loaded = ms.load_fold_shooting_artifacts(root)
            self.assertEqual(sorted(loaded["heads"]), [1, 2, 3, 4, 5, 6])
            after = {
                path.relative_to(root).as_posix():
                (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in root.rglob("*") if path.is_file()}
            self.assertEqual(before, after)
            fold2 = loaded["heads"][2]
            self.assertEqual(fold2.fold, 2)
            self.assertTrue(fold2.fold_artifact)
            self.assertEqual(fold2.oof_calibration["sourceFolds"], [1])
            self.assertEqual(
                {shot: ms._encode_dispersion_value(
                    fold2.gamma_shapes[shot]) for shot in ms.SHOT_TYPES},
                _fold_entry(self.result, 2)["selectedGammaShapes"])
            case = _cases_by_fold_window(self.dataset, 2)[0]
            exposure = _exposure_for_case(self.exposure_package, case)
            loaded_out = fold2.predict(
                case, draw_count=exposure["drawCount"], seed=case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS,
                metadata={"exposure": exposure})
            original_out = _fold_entry(self.result, 2)["candidate"].predict(
                case, draw_count=exposure["drawCount"], seed=case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS,
                metadata={"exposure": exposure})
            self.assertEqual(mr.canonical_sha256(loaded_out),
                             mr.canonical_sha256(original_out))
            # Origin/target validation on load: fold2 window accepts its own
            # case; fold1 window rejects it; pre-cutoff origin rejects.
            ms.ShootingHeads.load(
                root / "fold_2", origin=case["origin"],
                target_date=case["targetDate"])
            with self.assertRaises(ValueError):
                ms.ShootingHeads.load(
                    root / "fold_1", origin=case["origin"],
                    target_date=case["targetDate"])
            with self.assertRaises(ValueError):
                ms.ShootingHeads.load(
                    root / "fold_2", origin="2026-01-10T12:00:00+00:00",
                    target_date="2026-01-10")
            # Non-fold load helper rejects fold artifacts and vice versa.
            with self.assertRaises(ValueError):
                ms.load_fold_shooting_artifact(
                    root / "fold_2", origin="2026-01-10T12:00:00+00:00")
            # Tampered hashed files/manifests are rejected.
            tampered = Path(tmp) / "tampered_models"
            shutil.copytree(root / "fold_2", tampered)
            with (tampered / "models.pkl").open("ab") as handle:
                handle.write(b"x")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                ms.ShootingHeads.load(tampered)
            tampered_manifest = Path(tmp) / "tampered_manifest"
            shutil.copytree(root / "fold_2", tampered_manifest)
            mpath = tampered_manifest / "artifact_manifest.json"
            mjson = json.loads(mpath.read_text())
            mjson["fold"] = 3
            mpath.write_text(json.dumps(mjson))
            with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                ms.ShootingHeads.load(tampered_manifest)
            # Unsupported payload version, artifact kind and fold mismatch.
            bad_version = Path(tmp) / "bad_version"
            shutil.copytree(root / "fold_2", bad_version)
            def mutate_payload_version(payload):
                payload["payloadVersion"] = "a09b-unsupported-99"
            _rewrite_artifact(bad_version, mutate_payload_version)
            with self.assertRaisesRegex(ValueError, "unsupported shooting artifact payload version"):
                ms.ShootingHeads.load(bad_version)
            bad_kind = Path(tmp) / "bad_kind"
            shutil.copytree(root / "fold_2", bad_kind)
            _rewrite_artifact(
                bad_kind,
                lambda payload: payload.__setitem__("artifactKind", "wrong"))
            with self.assertRaisesRegex(ValueError, "kind/version mismatch"):
                ms.ShootingHeads.load(bad_kind)
            bad_fold = Path(tmp) / "bad_fold"
            shutil.copytree(root / "fold_2", bad_fold)
            _rewrite_artifact(
                bad_fold, lambda payload: payload.__setitem__("fold", 5))
            with self.assertRaisesRegex(ValueError, "fold mismatch"):
                ms.ShootingHeads.load(bad_fold)
            # Legacy v1 and placeholder artifacts are rejected.
            legacy = Path(tmp) / "legacy"
            shutil.copytree(root / "fold_2", legacy)
            lpath = legacy / "artifact_manifest.json"
            ljson = json.loads(lpath.read_text())
            ljson["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            lpath.write_text(json.dumps(ljson))
            with self.assertRaisesRegex(ValueError, "legacy artifact"):
                ms.ShootingHeads.load(legacy)
            placeholder = Path(tmp) / "placeholder"
            mr.save_artifact(
                placeholder, {"mock": True}, candidate_id=ms.CANDIDATE_ID,
                candidate_version=ms.CANDIDATE_VERSION,
                training_cutoff="unspecified",
                feature_version=mf.FEATURE_VERSION)
            with self.assertRaises(mr.ConsumerEvidenceError) as context:
                ms.ShootingHeads.load(placeholder)
            self.assertEqual(context.exception.reason, "placeholder_artifact")

    def test_cli_runner_fixture_integration_and_non_authoritative_blocker(self):
        self.assertTrue((FIXTURE_DIR / "SHA256SUMS").exists())
        for line in (FIXTURE_DIR / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            self.assertEqual(
                hashlib.sha256((FIXTURE_DIR / name).read_bytes()).hexdigest(),
                digest)
        fixture = load_fixture_json()
        self.assertTrue(fixture["syntheticOnly"])
        self.assertTrue(fixture["notRealEvidence"])
        env = dict(os.environ)
        env.update({
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
        })
        with tempfile.TemporaryDirectory(prefix="a09b-cli-") as tmp:
            tmp_path = Path(tmp)
            dataset_dir = tmp_path / "dataset"
            mf.write_feature_dataset(
                dataset_dir, self.dataset["cases"], self.dataset["outcomes"])
            help_result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml", "--help"],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(help_result.returncode, 0, help_result.stderr)
            for command in ("shooting-fold-oof", "shooting-fold-predict"):
                self.assertIn(command, help_result.stdout)
            art_root = tmp_path / "artifacts"
            manifest_out = tmp_path / "oof_manifest_copy.json"
            oof_result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "shooting-fold-oof", "--input", str(dataset_dir),
                 "--folds", "1", "2", "--scoring", "primary",
                 "--artifact-root", str(art_root),
                 "--evidence-kind", ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
                 "--synthetic-only", "--execution-timestamp", STAMP,
                 "--output", str(manifest_out)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(oof_result.returncode, 0, oof_result.stderr)
            summary = json.loads(oof_result.stdout)
            self.assertEqual(summary["fitFolds"], [1, 2])
            self.assertEqual(summary["blockedFolds"], [])
            self.assertTrue(summary["syntheticOnly"])
            self.assertTrue(summary["notRealEvidence"])
            self.assertTrue((art_root / "oof_manifest.json").exists())
            self.assertTrue(manifest_out.exists())
            self.assertEqual(summary["manifestFileSha256"],
                             hashlib.sha256(
                                 (art_root / "oof_manifest.json").read_bytes()
                             ).hexdigest())
            self.assertEqual(summary["manifestFileSha256"],
                             hashlib.sha256(
                                 manifest_out.read_bytes()).hexdigest())
            for fold in (1, 2):
                self.assertTrue((art_root / f"fold_{fold}" /
                                 "artifact_manifest.json").exists())
            loaded = ms.load_fold_shooting_artifacts(art_root)
            self.assertEqual(sorted(loaded["heads"]), [1, 2])
            self.assertEqual(
                loaded["heads"][2].oof_calibration["sourceFolds"], [1])
            # Predictions CLI consuming A09a exposure package artifact file.
            pred_out = tmp_path / "predictions.json"
            draws_out = tmp_path / "draws.jsonl.gz"
            pred_result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "shooting-fold-predict", "--input", str(dataset_dir),
                 "--artifact-root", str(art_root),
                 "--exposure-package", str(EXPOSURE_PATH),
                 "--folds", "1", "2", "--scoring", "primary",
                 "--generated-at-utc", STAMP,
                 "--output", str(pred_out),
                 "--draws-output", str(draws_out)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(pred_result.returncode, 0, pred_result.stderr)
            pred_summary = json.loads(pred_result.stdout)
            self.assertEqual(pred_summary["caseCount"], 4)
            self.assertEqual(pred_summary["statusCounts"],
                             {"usable": 2, "fallback": 2})
            package = json.loads(pred_out.read_text())
            self.assertTrue(package["syntheticOnly"])
            self.assertTrue(package["notRealEvidence"])
            self.assertEqual(len(package["cases"]), 4)
            self.assertTrue(draws_out.exists())
            # Repeated prediction CLI output is byte-identical (fixed stamp).
            pred_out2 = tmp_path / "predictions2.json"
            draws_out2 = tmp_path / "draws2.jsonl.gz"
            pred_result2 = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "shooting-fold-predict", "--input", str(dataset_dir),
                 "--artifact-root", str(art_root),
                 "--exposure-package", str(EXPOSURE_PATH),
                 "--folds", "1", "2", "--scoring", "primary",
                 "--generated-at-utc", STAMP,
                 "--output", str(pred_out2),
                 "--draws-output", str(draws_out2)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(pred_result2.returncode, 0, pred_result2.stderr)
            self.assertEqual(pred_out.read_bytes(), pred_out2.read_bytes())
            self.assertEqual(draws_out.read_bytes(), draws_out2.read_bytes())
            # Non-authoritative outcomes (blank revision known_from, no store)
            # block CLI fitting with recorded blockers and no fold artifact.
            nonauth_outcomes = copy.deepcopy(self.dataset["outcomes"])
            for outcome in nonauth_outcomes.values():
                outcome.pop("revisionKnownFrom", None)
                outcome.pop("revisionProvenance", None)
            nonauth_dir = tmp_path / "nonauth_dataset"
            mf.write_feature_dataset(
                nonauth_dir, self.dataset["cases"], nonauth_outcomes)
            blocked_root = tmp_path / "blocked_artifacts"
            blocked_result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "shooting-fold-oof", "--input", str(nonauth_dir),
                 "--folds", "1", "2", "--scoring", "primary",
                 "--artifact-root", str(blocked_root),
                 "--evidence-kind", "synthetic_fixture_only_not_real_evidence",
                 "--synthetic-only", "--execution-timestamp", STAMP],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(blocked_result.returncode, 0,
                             blocked_result.stderr)
            blocked_summary = json.loads(blocked_result.stdout)
            self.assertEqual(blocked_summary["fitFolds"], [])
            self.assertEqual(blocked_summary["blockedFolds"], [1, 2])
            self.assertIn("non_authoritative_training_labels",
                          blocked_summary["blockerSummary"])
            self.assertFalse((blocked_root / "fold_1").exists())
            self.assertTrue((blocked_root / "oof_manifest.json").exists())
            blocked_manifest = json.loads(
                (blocked_root / "oof_manifest.json").read_text())
            self.assertEqual(blocked_manifest["fitFolds"], [])
            self.assertEqual(blocked_manifest["blockedFolds"], [1, 2])


if __name__ == "__main__":
    unittest.main()
