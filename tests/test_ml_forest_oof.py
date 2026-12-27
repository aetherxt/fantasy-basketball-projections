"""Corrective A08 forest OOF fitting/export/verification tests.

All fixtures here are synthetic contract data explicitly labelled
``synthetic_fixture`` / non-authoritative.  No real candidate, activation or
release-gate claim is produced.
"""
from __future__ import annotations

import copy
import gzip
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_forest as ff
from . import ml_forest_oof as fo
from . import ml_replay as mr
from . import model
from . import replay_origin as replay
from . import scoring_line as sl

ROOT = Path(__file__).resolve().parent.parent
CORE_DATES = (
    "2025-11-05", "2025-11-15", "2025-11-25", "2025-12-05",
    "2025-12-15", "2025-12-22",
)
# NOTE: core dates above intentionally span only pre-fold-4 eligible dates;
# fold validation dates are added below and become training outcomes for later
# expanding folds (never for earlier folds).
FOLD_VALIDATION_DATES = {
    1: ("2026-01-05", "2026-01-12"),
    2: ("2026-02-05", "2026-02-12"),
    3: ("2026-03-05", "2026-03-12"),
    4: ("2026-04-05", "2026-04-12"),
}
DEVELOPMENT_DATES = ("2026-10-05", "2026-11-05", "2026-12-05")
# Training-only Sep 2026 date gives development split an eligible pre-cutoff
# donor pool after folds 1-4 without entering any earlier validation window.
EXTRA_TRAINING_DATES = ("2026-09-15", "2026-09-20")


def _coherent_counts(pts):
    pts = int(pts)
    ftm = min(2, pts)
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
    fga = max(16, fgm + 8)
    fg3a = max(5, fg3m + 3)
    fta = max(2, ftm + 1)
    return fgm, fga, fg3m, fg3a, ftm, fta


def _row(player, day, game, pts, *, team="T1", minutes=28.0, starter=True,
         status="played", known_from=None, discipline_verified=True):
    fgm, fga, fg3m, fg3a, ftm, fta = (
        _coherent_counts(pts) if status == "played" else (0, 0, 0, 0, 0, 0))
    row = {
        "player": player, "game": game, "date": day, "team": team,
        "opponent": "T2", "status": status,
        "min": float(minutes) if status == "played" else 0.0,
        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta, "pts": int(pts) if status == "played" else 0,
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 1,
        "pf": 2, "tf": 0, "ff": 0, "starter": starter,
        "disciplineVerified": bool(discipline_verified), "current": True,
    }
    if known_from is not None:
        row["known_from"] = known_from
    return row



def _write_retained_revision_db(path, rows):
    """Write a temporary retained SQLite revision fixture (D02)."""
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE appearances (game TEXT NOT NULL, "
            "player TEXT NOT NULL, date TEXT NOT NULL, body BLOB NOT NULL, "
            "known_from TEXT)")
        conn.execute(
            "CREATE TABLE appearance_revisions (game TEXT NOT NULL, "
            "player TEXT NOT NULL, date TEXT NOT NULL, known_from TEXT, "
            "known_until TEXT, body BLOB NOT NULL)")
        for row in rows:
            body = {key: value for key, value in row.items()
                    if key not in ("known_from", "known_until", "current",
                                   "knownFrom", "knownUntil")}
            known_from = row.get("known_from", row.get("knownFrom"))
            known_until = row.get("known_until", row.get("knownUntil"))
            current = bool(row.get("current", True))
            if current and known_until in (None, ""):
                conn.execute(
                    "INSERT INTO appearances VALUES (?,?,?,?,?)",
                    (str(row.get("game")), str(row.get("player")),
                     str(row.get("date"))[:10], replay.pack(body),
                     known_from))
            else:
                conn.execute(
                    "INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                    (str(row.get("game")), str(row.get("player")),
                     str(row.get("date"))[:10], known_from, known_until,
                     replay.pack(body)))
        conn.commit()
    finally:
        conn.close()
    return path


def _outcome_from_row(row, *, league="test-league"):
    outcome = mf.build_outcome_record(row, league=league, season="2026")
    outcome["gradingFinal"] = {
        "version": mf.GRADING_FINAL_VERSION,
        "source": "current_appearances_final_rows_grading_only",
        "finalVerified": True,
    }
    outcome["outcomeRevisionVersion"] = mf.OUTCOME_REVISION_VERSION
    outcome["revisionContractVersion"] = mf.REVISION_CONTRACT_VERSION
    return outcome


def _build_fixture():
    """Build a deterministic corrected synthetic dataset with revision store."""
    rows = []
    outcomes = {}
    cases = []
    all_dates = list(CORE_DATES) + list(EXTRA_TRAINING_DATES)
    for dates in FOLD_VALIDATION_DATES.values():
        all_dates.extend(dates)
    all_dates.extend(DEVELOPMENT_DATES)
    all_dates = sorted(set(all_dates))
    date_index = {day: index for index, day in enumerate(all_dates)}
    for day in all_dates:
        is_core = day in CORE_DATES or day in EXTRA_TRAINING_DATES
        outcomes_per_day = 12
        day_date = date.fromisoformat(day)
        known_from = (day_date + timedelta(days=1)).isoformat() + "T12:00:00+00:00"
        for player_index in range(outcomes_per_day):
            player = f"9{date_index[day]:02d}{player_index:03d}"
            game = f"00226{date_index[day]:03d}{player_index:03d}"
            parity = player_index % 2
            points = 12 + parity * 8 + (date_index[day] % 4) * 2
            minutes = 24.0 + parity * 4.0 + (player_index % 3)
            row = _row(
                player, day, game, points, team="T1" if parity == 0 else "T2",
                minutes=minutes, starter=bool(parity), known_from=known_from)
            rows.append(row)
            outcome = _outcome_from_row(row)
            outcomes[outcome["outcomeId"]] = outcome
            offsets = (1, 3, 7) if is_core or player_index == 0 else (1,)
            for offset in offsets:
                origin_day = day_date - timedelta(days=offset)
                origin = origin_day.isoformat() + "T12:00:00+00:00"
                available = (replay.parse_timestamp(origin)
                             - timedelta(hours=1)).isoformat()
                prov = mf.make_case_input_provenance(
                    [
                        {"source": "appearances",
                         "revisionId": f"rev:{game}:{player}:{origin}",
                         "availableAt": available,
                         "evidenceQuality": "recorded_observation"},
                        {"source": "identityRoster",
                         "revisionId": f"identity:{origin}",
                         "availableAt": available,
                         "evidenceQuality": "recorded_observation"},
                        {"source": "schedule",
                         "revisionId": f"sched:{origin}",
                         "availableAt": available,
                         "evidenceQuality": "verified_source_artifact"},
                        {"source": "scoring",
                         "revisionId": f"score:{origin}",
                         "availableAt": available,
                         "evidenceQuality": "recorded_observation",
                         "scoringVersion": mr.PRIMARY_SCORING_VERSION},
                    ],
                    origin=origin, player_id=str(player), game_id=str(game),
                    target_date=day,
                    sources={
                        "roleEvents": {
                            "status": "no_events_known_at_origin",
                            "explicitFallback": True, "eventCount": 0},
                        "teamGames": {
                            "status": "empty_or_unavailable",
                            "explicitFallback": True, "rowCount": 0,
                            "contextCount": 0},
                    })
                # Constant origin-only features keep the tiny synthetic donor
                # leaves fully populated (ESS >= 20) while still exercising
                # honest date-based 80/20 tree/donor splitting.
                vector = np.zeros(len(mf.FEATURE_COLUMNS), dtype=np.float32)
                team = row["team"]
                opponent = "T2" if team == "T1" else "T1"
                universe = mf.make_origin_universe_record()
                case = {
                    "recordType": "preGameCase",
                    "caseId": replay.case_id(origin, day, player, game),
                    "outcomeId": outcome["outcomeId"],
                    "origin": origin,
                    "informationCutoff": origin,
                    "targetDate": day,
                    "gameId": game,
                    "playerId": player,
                    "team": team,
                    "opponent": opponent,
                    "caseUniverse": universe,
                    "league": "test-league",
                    "leagueId": "test-league",
                    "season": "2026",
                    "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                    "featureVersion": mf.FEATURE_VERSION,
                    "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
                    "leadBucket": mf.lead_bucket(float(offset) * 24.0),
                    "originLeadOffsetDays": offset,
                    "inputProvenance": prov,
                    "pointInTime": mf.validate_case_input_provenance(
                        prov, origin=origin, require_authoritative=False,
                        allow_diagnostic=True, raise_on_leakage=False),
                    "revisionAware": True,
                    "datasetContractVersion": mf.CORRECTED_DATASET_VERSION,
                    "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
                    "split": mf.split_for_date(day),
                    "features": vector,
                    "coverage": {
                        "status": "usable", "usableForPlayedModeling": True,
                        "statusOverride": False,
                        **mf.make_origin_universe_coverage(
                            universe, team=team, opponent=opponent),
                    },
                    "strata": {
                        "historyBucket": "history_3_9" if parity else "history_10_plus",
                        "roleBucket": "starter" if parity else "bench",
                    },
                }
                cases.append(case)
    store = mf._c25_engineering_sqlite_fixture_store(rows)
    manifest = mr.build_corrected_split_manifest(
        copy.deepcopy(cases), outcomes, store=store,
        require_authoritative=True, include_membership_entries=True,
        include_outcome_ids=True,
        execution_timestamp="2026-12-21T00:00:00+00:00",
        generated_at_utc="2026-12-21T00:00:00Z",
        validate_each_case=False)
    return {
        "cases": cases, "outcomes": outcomes, "rows": rows,
        "store": store, "manifest": manifest,
    }


def _make_released_fixture_provider(export_dir, cases, draw_count):
    """Build a deterministic A03b fixture-stub provider for exported cases."""
    cases_by_id = {str(case["caseId"]): case for case in cases}
    metadata = []
    with gzip.open(Path(export_dir) / "cases.jsonl.gz", "rt",
                   encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                metadata.append(json.loads(line))

    def line(high):
        if high:
            return {
                "pts": 20, "fgm": 8, "fga": 16, "fg3m": 2, "fg3a": 5,
                "ftm": 2, "fta": 2, "oreb": 2, "dreb": 5, "ast": 4,
                "stl": 1, "blk": 1, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
            }
        return {
            "pts": 10, "fgm": 4, "fga": 9, "fg3m": 1, "fg3a": 3,
            "ftm": 1, "fta": 2, "oreb": 1, "dreb": 3, "ast": 2,
            "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
        }
    fixture_cases = {}
    for index, row in enumerate(metadata):
        case_id = str(row["caseId"])
        case = cases_by_id[case_id]
        seed, _rule = replay.default_case_seed(case)
        lines = [line((index + draw) % 2 == 0) for draw in range(draw_count)]
        minutes = [24.0 + 0.5 * (draw % 3) for draw in range(draw_count)]
        boxes = {field: [int(item[field]) for item in lines]
                 for field in model.COUNTS}
        scores = sl.score_box_arrays(
            {field: np.asarray(boxes[field], dtype=float)
             for field in model.COUNTS},
            mr.PRIMARY_WEIGHTS, minutes=np.asarray(minutes),
            context="a08 test fixture comparator").tolist()
        fixture_cases[case_id] = {
            "caseId": case_id,
            "outcomeId": row["outcomeId"],
            "playerId": row["playerId"],
            "gameId": row["gameId"],
            "origin": row["origin"],
            "targetDate": row["targetDate"],
            "drawCount": int(draw_count),
            "seed": int(seed),
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
            "boxScoreDraws": boxes,
            "minutesDraws": minutes,
            "scoreDraws": scores,
            "forecastBasis": "assumes_playing",
            "coverage": {"status": "usable"},
        }
    fixture = {
        "provider": {
            "providerId": "a08_test_fixture_released",
            "providerVersion": "a08-fixture-stub-1",
            "providerKind": "fixture_stub",
            "source": "a08_synthetic_test_fixture",
        },
        "cases": fixture_cases,
        "status": "fixture",
    }
    return replay.FixtureReleasedComparatorProvider(fixture)


def _refresh_generated_manifest_hash(manifest):
    body = copy.deepcopy(manifest)
    body.setdefault("immutability", {})["generatedManifestSha256"] = None
    manifest.setdefault("immutability", {})["generatedManifestSha256"] = (
        mr.canonical_sha256(body))
    return manifest


def _rehash_export_manifest(export_dir):
    manifest_path = Path(export_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("manifestSha256", None)
    manifest["manifestSha256"] = mr.canonical_sha256(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    return manifest


class CorrectedForestOOFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="a08-oof-tests-")
        cls.tmp = Path(cls._tmp.name)
        cls.fixture = _build_fixture()
        cls.cases = cls.fixture["cases"]
        cls.outcomes = cls.fixture["outcomes"]
        cls.store = cls.fixture["store"]
        cls.manifest = cls.fixture["manifest"]
        cls.artifact_dir = cls.tmp / "artifacts"
        cls.export_dir = cls.tmp / "export"
        cls.run_result = fo.run_corrected_forest_oof(
            cls.cases, cls.outcomes, corrected_manifest=cls.manifest,
            revision_store=cls.store, grid=((1, 1), (2, 1)),
            base_config={
                "nEstimators": 2, "maxFeatures": 1.0, "nJobs": 1,
            },
            tuning_draw_count=4, export_draw_count=8,
            artifact_dir=cls.artifact_dir, export_dir=cls.export_dir,
            evidence_kind="synthetic_fixture", synthetic_only=True,
            require_authoritative=True,
            execution_timestamp="2026-12-21T00:00:00+00:00",
            created_at_utc="2026-12-21T00:00:00Z",
            sample_limit_per_block=0,
        )
        cls.export_verification = ff.verify_development_export(cls.export_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # ------------------------------------------------------------------
    def test_corrected_split_manifest_validation_and_rejection(self):
        check = fo.validate_corrected_forest_manifest(self.manifest)
        self.assertTrue(check["valid"])
        self.assertEqual(check["splitManifestVersion"],
                         mr.CORRECTED_SPLIT_MANIFEST_VERSION)
        self.assertEqual(check["earlierFoldNumbers"], [1, 2, 3, 4])
        # Legacy split version rejected.
        legacy = copy.deepcopy(self.manifest)
        legacy["splitManifestVersion"] = mr.SPLIT_MANIFEST_VERSION
        with self.assertRaisesRegex(ValueError, "legacy/unsupported"):
            fo.validate_corrected_forest_manifest(legacy)
        # Self-hash tamper rejected.
        tampered = copy.deepcopy(self.manifest)
        tampered["predeclaration"]["status"] = "tampered"
        with self.assertRaisesRegex(ValueError, "generatedManifestSha256"):
            fo.validate_corrected_forest_manifest(tampered)
        # Expected canonical hash mismatch rejected.
        with self.assertRaisesRegex(ValueError, "expected sha256"):
            fo.validate_corrected_forest_manifest(
                self.manifest, expected_manifest_sha256="0" * 64)
        # Missing earlier fold rejected.
        missing = copy.deepcopy(self.manifest)
        missing["rollingFolds"] = [
            item for item in missing["rollingFolds"] if item["fold"] != 2]
        _refresh_generated_manifest_hash(missing)
        with self.assertRaisesRegex(ValueError, "missing earlier rolling fold 2"):
            fo.validate_corrected_forest_manifest(missing)
        # Fit cutoff not strictly before earliest validation origin rejected.
        leak = copy.deepcopy(self.manifest)
        leak["rollingFolds"][0]["staticFitCutoff"] = "2026-01-02T12:00:00+00:00"
        _refresh_generated_manifest_hash(leak)
        with self.assertRaisesRegex(ValueError, "not strictly before earliest"):
            fo.validate_corrected_forest_manifest(leak)

    def test_honest_membership_earlier_folds_and_no_later_pool(self):
        blocks = {block["blockId"]: block for block in self.run_result["blocks"]}
        self.assertEqual(set(blocks), {
            "fold_1", "fold_2", "fold_3", "fold_4", "split_development"})
        # Frozen selections only ever reference strictly earlier folds.
        self.assertEqual(
            blocks["fold_1"]["tuningSelection"]["selectionSource"],
            "predeclared_default_no_earlier_evidence")
        self.assertIn("no_earlier_eligible",
                      blocks["fold_1"]["tuningSelection"]["blocker"])
        self.assertEqual(
            blocks["fold_1"]["tuningSelection"]["selectedConfig"],
            fo.PREDECLARED_DEFAULT_CONFIG)
        for fold, expected_earlier in ((2, [1]), (3, [1, 2]), (4, [1, 2, 3])):
            selection = blocks[f"fold_{fold}"]["tuningSelection"]
            self.assertEqual(selection["selectionSource"],
                             "grid_selected_on_earlier_folds")
            self.assertEqual(selection["eligibleEarlierFoldNumbers"],
                             expected_earlier)
            self.assertTrue(set(selection["earlierFoldsUsed"]).issubset(
                set(expected_earlier)))
        dev_selection = blocks["split_development"]["tuningSelection"]
        self.assertEqual(dev_selection["eligibleEarlierFoldNumbers"], [1, 2, 3, 4])
        # Per-block fit cutoffs, fit manifests and training memberships.
        for block_id, block in blocks.items():
            fold_summary = block
            artifact_path = Path(fold_summary["artifactPath"])
            artifact = mr.load_artifact(artifact_path, read_only=True)
            fit_manifest = artifact["manifest"]["fitManifest"]
            self.assertEqual(fit_manifest["fitInformationCutoff"],
                             block["fitCutoff"])
            origin = replay.canonical_origin(
                block["fitCutoff"])
            del origin
            descriptor = fo.describe_target_block(self.manifest, block_id)
            earliest = replay.canonical_origin(
                descriptor["earliestValidationOrigin"])
            self.assertLess(
                replay.parse_timestamp(fit_manifest["maxInputAvailability"]),
                replay.parse_timestamp(earliest))
            validation_outcomes = {
                str(entry["outcomeId"])
                for entry in (descriptor["entries"] or [])}
            training_ids = set(fit_manifest["trainingOutcomeIds"])
            self.assertFalse(training_ids & validation_outcomes)
            candidate = ff.ForestDonorCandidate().load(
                artifact_path, read_only=True)
            pool_ids = set(str(item) for item in candidate._pool_outcome_ids)
            self.assertTrue(pool_ids.issubset(training_ids))
            self.assertFalse(pool_ids & validation_outcomes)
            # Every donor/pool outcome targetDate precedes the validation start.
            for oid in pool_ids:
                target = str(oid.split("|", 1)[0])
                self.assertLess(target, descriptor["validationStart"])
            # Honest chronological 80/20 growth/donor date partition.
            partition = candidate.partition
            self.assertEqual(partition["growthDateCount"],
                             max(1, int(np.floor(
                                 0.8 * partition["eligibleDates"]))))
            self.assertEqual(
                partition["growthDateCount"] + partition["donorDateCount"],
                partition["eligibleDates"])
            self.assertLess(partition["growthDateRange"][1],
                            partition["donorDateRange"][0])
            self.assertEqual(
                partition["featurePreprocessing"]["fitOn"],
                "tree_growth_rows_only")
            # Every training outcome revision was known by fit cutoff.
            allowed_input = replay.resolve_cutoff(
                fit_manifest["fitInformationCutoff"])[
                    "latestAllowedInputAvailability"]
            for oid in training_ids:
                outcome = self.outcomes.get(oid)
                if outcome and outcome.get("revisionKnownFrom"):
                    self.assertLessEqual(
                        replay.parse_timestamp(outcome["revisionKnownFrom"]),
                        replay.parse_timestamp(allowed_input))
        # Distinct per-fold fit ids and no later-fold pool reuse for folds 1-4.
        earlier_fit_ids = {
            fold: blocks[f"fold_{fold}"]["fitId"] for fold in (1, 2, 3, 4)}
        self.assertEqual(len(set(earlier_fit_ids.values())), 4)
        fold_validation_outcomes = {}
        for fold in (1, 2, 3, 4):
            descriptor = fo.describe_target_block(self.manifest, f"fold_{fold}")
            fold_validation_outcomes[fold] = {
                str(entry["outcomeId"]) for entry in descriptor["entries"]}
        for fold in (1, 2, 3, 4):
            candidate = ff.ForestDonorCandidate().load(
                Path(blocks[f"fold_{fold}"]["artifactPath"]), read_only=True)
            pool_ids = set(str(item) for item in candidate._pool_outcome_ids)
            for later_fold in range(fold, 5):
                self.assertFalse(pool_ids & fold_validation_outcomes[later_fold])

    def test_tuning_freeze_ignores_same_and_later_folds(self):
        from types import SimpleNamespace
        import numpy as np
        configs = [
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 1,
             "minSamplesLeaf": 1},
            {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 2,
             "minSamplesLeaf": 1},
        ]
        disposition = fo.forest_evidence_disposition(
            None, {}, evidence_kind="synthetic_fixture", synthetic_only=True)
        # Config A is best on fold 1; config B is better on folds 2-4.
        def fake_row(fold, index, draw_value):
            descriptor = fo.describe_target_block(
                self.manifest, f"fold_{fold}")
            return {
                "caseId": f"fake-case-fold-{fold}-{index}",
                "outcomeId": f"fake-outcome-fold-{fold}-{index}",
                "origin": descriptor["earliestValidationOrigin"],
                "targetDate": descriptor["validationStart"],
                "gameId": f"fake-game-{fold}-{index}",
                "playerId": f"fake-player-{fold}-{index}",
                "caseWeight": 1.0,
                "seed": 7,
                "featureDigest": None,
                "status": "usable",
                "reason": None,
                "overrideApplied": False,
                "support": {},
                "scoreDraws": np.asarray([draw_value], dtype=np.float64),
                "scoreDrawsDigest": fo.ff._array_sha256(
                    np.asarray([draw_value], dtype=np.float64), np.float64),
                "usableForScoring": True,
                "captureStatus": "captured",
            }
        def resolver(row, cutoff, revision_store=None, scoring_weights=None):
            return {
                "labelStatus": "authoritative",
                "labelEligibility": "authoritative",
                "eligibleForTuning": True,
                "labelValue": 20.0,
                "labelRevisionId": f"rev-{row['caseId']}",
                "labelRevisionHash": "a" * 64,
                "labelAvailableAt": "2025-12-14T00:00:00+00:00",
            }
        tuning = {
            "tuningEvidenceVersion": fo.FOREST_TUNING_EVIDENCE_VERSION,
            "cutoffBoundLedger": True,
            "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
            "evidenceDisposition": disposition,
            "_configs": configs,
            "_predictionsByConfigFold": {},
            "_foldContexts": {},
            "_gradeCache": {},
            "_cacheStats": {"gradeCacheHits": 0, "gradeCacheMisses": 0},
        }
        for fold in (1, 2, 3, 4):
            descriptor = fo.describe_target_block(self.manifest, f"fold_{fold}")
            tuning["_foldContexts"][fold] = {
                "descriptor": descriptor,
                "validationCases": [],
                "outcomes": {},
                "revisionStore": None,
                "labelResolver": resolver,
                "completionCheck": None,
                "evidenceDisposition": disposition,
                "requireAuthoritative": False,
                "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
                "validationStart": descriptor["validationStart"],
                "validationEnd": descriptor["validationEnd"],
                "thresholds": [10.0],
            }
            for config in configs:
                cfg_key = fo._config_key(config)
                a_best = cfg_key == (1, 1)
                actual_draw = 20.0 if (
                    (fold == 1 and a_best)
                    or (fold in (2, 3, 4) and not a_best)
                ) else 70.0
                rows = [fake_row(fold, index, actual_draw)
                        for index in range(1 if fold == 1 else 2)]
                candidate = SimpleNamespace(
                    fit_id=f"fake-fit-{cfg_key[0]}-{cfg_key[1]}-fold-{fold}",
                    training_cutoff=descriptor["fitCutoff"],
                    fit_manifest={
                        "authoritative": False,
                        "maxInputAvailability": "2025-12-01T00:00:00+00:00",
                    })
                meta = fo._prediction_artifact_metadata(
                    candidate, rows, config=config, fold=fold,
                    block_id=f"fold_{fold}", draw_count=1,
                    scoring_version=mr.PRIMARY_SCORING_VERSION,
                    scoring_weights=mr.PRIMARY_WEIGHTS)
                tuning["_predictionsByConfigFold"][(cfg_key, fold)] = {
                    "metadata": meta, "rows": rows}
        def select(fold, earlier):
            descriptor = fo.describe_target_block(self.manifest,
                                                  f"fold_{fold}")
            return fo.select_frozen_config_for_block(
                tuning, earlier_fold_numbers=earlier,
                target_block_id=f"fold_{fold}", target_fit_fold=fold,
                target_block_cutoff=descriptor["fitCutoff"],
                target_validation_origin=descriptor[
                    "earliestValidationOrigin"],
                target_evaluated_outcome_ids=[
                    str(entry["outcomeId"])
                    for entry in descriptor["entries"]],
                target_validation_start=descriptor["validationStart"],
                target_validation_end=descriptor["validationEnd"])
        fold2 = select(2, [1])
        self.assertEqual(fold2["selectedConfig"]["maxDepth"], 1)
        self.assertEqual(fold2["earlierFoldsUsed"], [1])
        fold3 = select(3, [1, 2])
        self.assertEqual(fold3["selectedConfig"]["maxDepth"], 2)
        self.assertEqual(fold3["earlierFoldsUsed"], [1, 2])
        fold1 = select(1, [])
        self.assertEqual(fold1["selectionSource"],
                         "predeclared_default_no_earlier_evidence")
        self.assertIn("blocker", fold1)
        self.assertIsNotNone(fold1["blocker"])
        # Aggregate prior metrics without a cutoff-bound ledger are rejected.
        legacy = {
            "_configs": configs,
            "_byConfigFold": {
                ((1, 1), 1): {"fold": 1, "evaluation": {
                    "weightSum": 1.0,
                    "metrics": {"crps": 1.0, "strictBeatBrier": 0.1}}},
            },
        }
        with self.assertRaisesRegex(ValueError, "cutoff-bound"):
            fo.select_frozen_config_for_block(
                legacy, earlier_fold_numbers=[1], target_block_id="fold_2",
                target_fit_fold=2,
                target_block_cutoff="2026-01-28T23:59:59.999999+00:00",
                target_validation_origin="2026-01-29T12:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "non-earlier"):
            select(2, [2])

    def test_export_compact_unique_table_bounds_and_alternate_rescore(self):
        verification = self.export_verification
        self.assertTrue(verification["verified"])
        ext = verification["oofExtensions"]
        self.assertTrue(ext["applicable"])
        self.assertEqual(ext["blockCount"], 5)
        self.assertTrue(ext["allRowCutoffsBeforeOrigins"])
        self.assertTrue(ext["allRowFitManifestsDisjointFromEvaluatedOutcomes"])
        self.assertTrue(ext["noEarlierFoldLaterPoolRows"])
        stored = ext["storedSampleValidation"]
        self.assertEqual(stored["totalChecked"],
                         self.run_result["export"]["caseCount"])
        self.assertTrue(stored["allValid"])
        with np.load(self.export_dir / "development_lines.npz",
                     allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        draw_idx = arrays["drawLineIndex"]
        line_table = arrays["lineTable"]
        line_minutes = arrays["lineMinutes"]
        n_draws = int(self.run_result["export"]["drawCount"])
        self.assertEqual(draw_idx.shape[1], n_draws)
        self.assertGreaterEqual(draw_idx.min(), 0)
        self.assertLess(int(draw_idx.max()), line_table.shape[0])
        # Unique complete line table is deduplicated globally and shared
        # across blocks/cases (not duplicated per case).
        keys = {
            (tuple(int(v) for v in line_table[row]),
             float(line_minutes[row]))
            for row in range(line_table.shape[0])}
        self.assertEqual(len(keys), line_table.shape[0])
        self.assertLess(line_table.shape[0],
                        draw_idx.shape[0] * n_draws)
        # Exact canonical rescoring under primary/alternate/minute configs.
        boxes = {
            field: line_table[:, column]
            for column, field in enumerate(model.COUNTS)}
        for weights, stored_key in (
                (mr.PRIMARY_WEIGHTS, "lineScoresPrimary"),
                (mr.ALTERNATE_WEIGHTS, "lineScoresAlternate"),
                (mr.MINUTE_WEIGHTS, "lineScoresMinute")):
            rescored = sl.score_box_arrays(
                boxes, weights, minutes=line_minutes,
                context="A08 test rescore")
            np.testing.assert_allclose(
                rescored, arrays[stored_key], rtol=0.0, atol=1e-12)
        # Arbitrary alternate league rules: bonuses + negative stats +
        # fractional minutes aligned per draw.
        custom_weights = {
            "pts": 1.5, "fgm": 0.25, "fga": -0.1, "fg3m": 0.75,
            "fg3a": -0.05, "ftm": 0.5, "fta": -0.05, "oreb": 1.2,
            "dreb": 0.8, "ast": 1.1, "stl": 2.2, "blk": 2.2, "tov": -1.3,
            "pf": -0.2, "tf": -0.5, "ff": -1.0, "min": 0.3,
            "bonus_pt_40p": 4.0, "bonus_pt_50p": 8.0, "dd": 1.5,
            "td": 3.0, "bonus_ast_15p": 2.0, "bonus_reb_20p": 2.5,
        }
        row = 0
        draw_ids = np.asarray(draw_idx[row], dtype=np.int64)
        draw_boxes = boxes  # full line table rescored then indexed
        custom_scores = sl.score_box_arrays(
            draw_boxes, custom_weights, minutes=line_minutes,
            context="A08 custom alternate league")
        for draw_index, line_index in enumerate(draw_ids):
            line = {field: int(line_table[line_index, column])
                    for column, field in enumerate(model.COUNTS)}
            line["min"] = float(line_minutes[line_index])
            expected = model.score(line, custom_weights)
            self.assertAlmostEqual(
                float(custom_scores[int(line_index)]), expected, places=9)
        # Strict beat ties do not beat.
        probs = mr.threshold_probabilities([10.0, 10.0], [10.0], strict=True)
        self.assertEqual(probs[10.0], 0.0)
        metrics = mr.case_score_metrics([10.0, 10.0], 10.0, [10.0], strict=True)
        self.assertEqual(metrics["strictBeatBrier"], 0.0)
        # Cohort coverage reports full and common counts and preserves all
        # manifest-eligible rows.
        totals = self.run_result["export"]["cohortCoverage"]["totals"]
        self.assertEqual(totals["commonCohortCaseCount"],
                         self.run_result["export"]["caseCount"])
        self.assertEqual(totals["validationCohortCaseCount"],
                         totals["commonCohortCaseCount"])
        self.assertGreaterEqual(totals["fullCohortCaseCount"],
                                totals["commonCohortCaseCount"])

    def test_export_selection_per_fold_and_tamper_cutoff_rejection(self):
        metadata = []
        with gzip.open(self.export_dir / "cases.jsonl.gz", "rt",
                       encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    metadata.append(json.loads(line))
        manifest = json.loads(
            (self.export_dir / "manifest.json").read_text(encoding="utf-8"))
        blocks = {block["blockId"]: block for block in self.run_result["blocks"]}
        fold1_rows = [row for row in metadata if row["blockId"] == "fold_1"]
        self.assertTrue(fold1_rows)
        for row in fold1_rows:
            self.assertEqual(row["fitId"], blocks["fold_1"]["fitId"])
            self.assertNotEqual(row["fitId"], blocks["fold_2"]["fitId"])
            self.assertEqual(row["fitFold"], 1)
            self.assertTrue(row["isEarlierFitFold"])
        # Fitting rejects training origins at/after cutoff.
        candidate = ff.ForestDonorCandidate(
            n_estimators=1, max_depth=1, min_samples_leaf=1,
            max_features=1.0, n_jobs=1)
        bad_cases = copy.deepcopy(self.cases)
        descriptor = fo.describe_target_block(self.manifest, "fold_1")
        cutoff = descriptor["fitCutoff"]
        target = next(case for case in bad_cases
                      if str(case["targetDate"]) < str(cutoff)[:10])
        target["origin"] = str(cutoff)
        with self.assertRaisesRegex(ValueError, "origin is not strictly before"):
            candidate.fit(
                [target], self.outcomes,
                training_cutoff=cutoff, enforce_origin_before_cutoff=True)
        # Outcome revision available only after artifact cutoff is rejected by
        # strict fit enforcement (runner already excludes via as-of snapshot).
        outcome = copy.deepcopy(next(iter(self.outcomes.values())))
        outcome["revisionKnownFrom"] = "2026-12-30T00:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "revision .* not available"):
            candidate.fit(
                [], {outcome["outcomeId"]: outcome},
                training_cutoff="2025-12-29T11:59:59.999999+00:00",
                enforce_origin_before_cutoff=True)
        # Tampered export manifest with fit cutoff after row origin must fail
        # the corrected-OOF cutoff verifier even after rehashing.
        bad_dir = self.tmp / "bad_export_cutoff"
        if bad_dir.exists():
            shutil.rmtree(bad_dir)
        shutil.copytree(self.export_dir, bad_dir)
        bad_manifest = json.loads(
            (bad_dir / "manifest.json").read_text(encoding="utf-8"))
        first_fold = bad_manifest["folds"][0]
        forged_manifest = copy.deepcopy(first_fold["fitManifest"])
        forged_manifest["fitInformationCutoff"] = "2030-01-01T00:00:00+00:00"
        forged_manifest["fitInformationCutoffBoundary"] = "2030-01-01T00:00:00+00:00"
        forged_manifest["fitInformationCutoffLatestIncludedDate"] = "2030-01-01"
        first_fold["fitManifest"] = forged_manifest
        first_fold["fitManifestSha256"] = mr.canonical_sha256(forged_manifest)
        first_fold["fitCutoff"] = forged_manifest["fitInformationCutoff"]
        # Update metadata row hashes so only the cutoff invariant trips.
        rows = []
        with gzip.open(bad_dir / "cases.jsonl.gz", "rt", encoding="utf-8") as h:
            rows = [json.loads(line) for line in h if line.strip()]
        for row in rows:
            if row["blockId"] == first_fold["blockId"]:
                row["fitManifestSha256"] = first_fold["fitManifestSha256"]
                row["trainingCutoff"] = forged_manifest["fitInformationCutoff"]
        payload = "".join(
            json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
        (bad_dir / "cases.jsonl.gz").write_bytes(
            gzip.compress(payload, mtime=0))
        bad_manifest["files"]["cases.jsonl.gz"] = {
            "bytes": int((bad_dir / "cases.jsonl.gz").stat().st_size),
            "sha256": fo._sha256_file(bad_dir / "cases.jsonl.gz"),
        }
        bad_manifest.pop("manifestSha256", None)
        bad_manifest["manifestSha256"] = mr.canonical_sha256(bad_manifest)
        (bad_dir / "manifest.json").write_text(
            json.dumps(bad_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fit cutoff"):
            ff.verify_development_export(bad_dir)

    def test_reproducible_runs_with_fixed_timestamps(self):
        root_a = self.tmp / "repro_a"
        root_b = self.tmp / "repro_b"
        common = dict(
            corrected_manifest=self.manifest, revision_store=self.store,
            grid=((1, 1),), base_config={
                "nEstimators": 2, "maxFeatures": 1.0, "nJobs": 1},
            tuning_draw_count=4, export_draw_count=8,
            target_blocks=("fold_1", "fold_2"),
            evidence_kind="synthetic_fixture", synthetic_only=True,
            require_authoritative=True,
            execution_timestamp="2026-12-21T00:00:00+00:00",
            created_at_utc="2026-12-21T00:00:00Z",
            sample_limit_per_block=0)
        res_a = fo.run_corrected_forest_oof(
            self.cases, self.outcomes,
            artifact_dir=root_a / "artifacts", export_dir=root_a / "export",
            **common)
        res_b = fo.run_corrected_forest_oof(
            self.cases, self.outcomes,
            artifact_dir=root_b / "artifacts", export_dir=root_b / "export",
            **common)
        self.assertEqual(
            [block["fitId"] for block in res_a["blocks"]],
            [block["fitId"] for block in res_b["blocks"]])
        self.assertEqual(
            res_a["export"]["files"], res_b["export"]["files"])
        self.assertEqual(
            res_a["export"]["manifestSha256"],
            res_b["export"]["manifestSha256"])
        for name in ("development_lines.npz", "cases.jsonl.gz",
                     "cohort.jsonl.gz"):
            self.assertEqual(
                (root_a / "export" / name).read_bytes(),
                (root_b / "export" / name).read_bytes())
        # Fold 1 and fold 2 artifact payload/arrays hashes also match.
        for block_id in ("fold_1", "fold_2"):
            self.assertEqual(
                (root_a / "artifacts" / block_id / "payload.json").read_bytes(),
                (root_b / "artifacts" / block_id / "payload.json").read_bytes())

    def test_thin_override_and_missing_feature_export_provenance(self):
        # Direct corrected-export block over the known manual candidate covers
        # thin-support fallback, zero-donor raw fallback and official override.
        candidate, outcomes, donors = ff.build_synthetic_audit_candidate()
        candidate.fit_manifest = mr.make_consumer_fit_manifest(
            model_version=ff.FOREST_CANDIDATE_VERSION,
            training_cutoff="2026-01-03",
            training_outcome_ids=sorted(outcomes),
            training_outcome_date_range={"from": "2026-01-01", "to": "2026-01-03"},
            feature_version=mf.FEATURE_VERSION,
            preprocessing_version="synthetic-audit-1",
            calibration_version="none",
            execution_timestamp="2026-01-04T00:00:00+00:00")
        candidate.fit_id = ff._compute_fit_id(
            candidate._artifact_components(), candidate._artifact_arrays())
        cols = candidate._selected_columns
        def make_case(player, feature0, feature1, *, override=False):
            case = ff._audit_case(
                player, feature_values={cols[0]: feature0, cols[1]: feature1},
                target_date="2026-02-01", player=player, team="T1",
                game=f"g{player}",
                origin="2026-01-31T12:00:00+00:00", override=override)
            case["coverage"]["usableForPlayedModeling"] = False
            case["caseWeight"] = 1.0
            return case
        thin = make_case("pThin", 10.0, 0.0)
        zero = make_case("pZero", 10.0, 10.0)
        over = make_case("pOver", 0.0, 0.0, override=True)
        missing = make_case("pMissing", 0.0, 0.0)
        missing["features"] = None
        validation_cases = [thin, zero, over, missing]
        # Outcomes for played rows; override outcome is official Out.
        for case in validation_cases:
            if case["caseId"] == over["caseId"]:
                outcome = {
                    "outcomeId": case["outcomeId"],
                    "targetDate": case["targetDate"], "gameId": case["gameId"],
                    "playerId": case["playerId"], "status": "out",
                    "playedVerified": False, "minutes": 0.0,
                    "boxScore": None, "statusOverride": True,
                    "knownStatus": {"category": "out", "label": "Out"},
                    "disciplineVerified": True,
                }
            else:
                outcome = ff._audit_outcome(
                    case["targetDate"], case["gameId"], case["playerId"],
                    "T1", 24.0, ff._audit_line(
                        pts=12, fgm=5, fga=11, fg3m=1, fg3a=3, ftm=1, fta=1,
                        oreb=1, dreb=3, ast=2, stl=1, blk=0, tov=1, pf=1))
            outcomes[outcome["outcomeId"]] = outcome
        disposition = fo.forest_evidence_disposition(
            None, outcomes, evidence_kind="synthetic_fixture",
            synthetic_only=True)
        manual_tuning = {
            "tuningEvidenceVersion": fo.FOREST_TUNING_EVIDENCE_VERSION,
            "cutoffBoundLedger": True,
            "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
            "evidenceDisposition": disposition,
            "_configs": [dict(candidate.config)],
            "_predictionsByConfigFold": {},
            "_foldContexts": {},
            "_gradeCache": {},
            "_cacheStats": {"gradeCacheHits": 0, "gradeCacheMisses": 0},
        }
        selection = fo.select_frozen_config_for_block(
            manual_tuning, earlier_fold_numbers=[],
            target_block_id="split_development", target_fit_fold=0,
            target_block_cutoff="2026-01-03",
            target_validation_origin="2026-01-31T12:00:00+00:00",
            target_evaluated_outcome_ids=sorted({
                str(outcome["outcomeId"]) for outcome in outcomes.values()}),
            target_validation_start="2026-02-01",
            target_validation_end="2026-02-01")
        fo.attach_tuning_selection_to_fit_manifest(
            candidate.fit_manifest, selection)
        descriptor = {
            "blockId": "split_development", "blockKind": "corrected_development_split",
            "fitFold": 0, "isEarlierFitFold": False,
            "validationSplitName": "development",
            "validationStart": "2026-02-01", "validationEnd": "2026-02-01",
            "trainEnd": "2026-01-03", "fitCutoff": "2026-01-03",
            "earliestValidationOrigin": "2026-01-31T12:00:00+00:00",
            "fitManifest": candidate.fit_manifest,
            "fitManifestSha256": mr.canonical_sha256(candidate.fit_manifest),
            "thresholds": [0.0], "frozenThresholds": {},
            "manifestBlock": {}, "entries": [],
        }
        block = {
            "descriptor": descriptor, "candidate": candidate,
            "validationCases": validation_cases, "validationInfo": {},
            "fitManifest": candidate.fit_manifest,
            "fitManifestSha256": mr.canonical_sha256(candidate.fit_manifest),
            "artifactManifestSha256": None,
            "artifactInfo": {"path": "artifacts/manual"},
            "tuningSelection": copy.deepcopy(selection),
        }
        out_dir = self.tmp / "fallback_export"
        summary = fo.export_corrected_forest_oof(
            [block], outcomes, output_dir=out_dir, draw_count=8,
            created_at_utc="2026-01-04T00:00:00Z",
            evidence_kind="synthetic_fixture", synthetic_only=True,
            verify_samples=True, sample_limit_per_block=0)
        metadata = {}
        with gzip.open(out_dir / "cases.jsonl.gz", "rt",
                       encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    metadata[row["caseId"]] = row
        self.assertEqual(metadata[thin["caseId"]]["status"], "fallback")
        self.assertEqual(metadata[thin["caseId"]]["reason"],
                         "thin_support_mixed_raw_simulator")
        self.assertEqual(
            metadata[thin["caseId"]]["fallbackMetadata"]["reason"],
            "thin_support_mixed_raw_simulator")
        self.assertEqual(metadata[zero["caseId"]]["status"], "fallback")
        self.assertEqual(metadata[zero["caseId"]]["reason"],
                         "no_forest_donors_raw_simulator_fallback")
        self.assertIn(metadata[zero["caseId"]]["fallbackMetadata"]["source"],
                      (ff.FOREST_CANDIDATE_ID, ff.RAW_CANDIDATE_ID))
        self.assertEqual(metadata[over["caseId"]]["status"],
                         "official_status_zero")
        self.assertTrue(metadata[over["caseId"]]["overrideApplied"])
        self.assertEqual(metadata[missing["caseId"]]["status"], "fallback")
        verification = ff.verify_development_export(out_dir)
        self.assertTrue(verification["verified"])
        self.assertEqual(summary["storedSampleValidation"]["totalChecked"], 4)
        self.assertTrue(
            summary["storedSampleValidation"]["allValid"])
        # Override draws map to the explicit zero line and score 0.
        with np.load(out_dir / "development_lines.npz",
                     allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        zero_idx = summary["zeroOverrideLineIndex"]
        override_row = int(metadata[over["caseId"]]["rowIndex"])
        self.assertTrue(np.all(
            arrays["drawLineIndex"][override_row] == zero_idx))
        self.assertTrue(np.all(arrays["lineTable"][zero_idx] == 0))
        self.assertEqual(float(arrays["lineMinutes"][zero_idx]), 0.0)

    def test_grading_released_fixture_comparator_and_diagnostics(self):
        provider = _make_released_fixture_provider(
            self.export_dir, self.cases, 8)
        grade = fo.grade_forest_oof_export(
            self.export_dir, cases=self.cases, outcomes=self.outcomes,
            released_provider=provider, bootstrap_replicates=10)
        self.assertEqual(grade["gradingVersion"], fo.OOF_GRADING_VERSION)
        self.assertFalse(grade["productionComparator"])
        self.assertTrue(grade["fixtureStubComparator"])
        self.assertEqual(grade["cohort"]["commonScoredCases"],
                         self.run_result["export"]["caseCount"])
        self.assertGreater(grade["cohort"]["distinctScoredOutcomes"], 0)
        for candidate in ("forest", "released"):
            metrics = grade["metrics"][candidate]["metrics"]
            for key in ("crps", "strictBeatBrier", "coverage80",
                        "coverage50", "width80", "medianMae", "pinballMedian"):
                self.assertIn(key, metrics)
            self.assertTrue(grade["metrics"][candidate]["countDiagnosticsAvailable"])
            stats = grade["statMarginalDiagnostics"][candidate]
            for stat in ("minutes", "pts", "reb", "ast", "stl", "blk",
                         "tov", "fg3m"):
                self.assertIn(stat, stats)
                self.assertIn("drawCrps", stats[stat])
            self.assertIn("pts>=20", stats["pts"]["rare"])
            self.assertIn("blk>=1", stats["blk"]["rare"])
            self.assertIn("minutes>=30", stats["minutes"]["rare"])
        paired = grade["pairedComparisons"]["forest_minus_released"]
        self.assertEqual(paired["commonCases"],
                         self.run_result["export"]["caseCount"])
        self.assertIn("crps", paired["weightedMetricDifferences"])
        self.assertIn("pairedBlockBootstrap", paired)
        self.assertIn("byBlock", grade)
        self.assertEqual(set(grade["byBlock"]), {
            "fold_1", "fold_2", "fold_3", "fold_4", "split_development"})
        # Grading from a prebuilt export produces the same matched cohort.
        released_export = replay.build_comparator_export(
            [next(case for case in self.cases
                  if case["caseId"] == row["caseId"])
             for row in [json.loads(line) for line in gzip.open(
                 self.export_dir / "cases.jsonl.gz", "rt",
                 encoding="utf-8") if line.strip()]],
            provider, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            draw_count=8,
            alternate_scoring_weights=dict(mr.ALTERNATE_WEIGHTS))
        grade2 = fo.grade_forest_oof_export(
            self.export_dir, cases=self.cases, outcomes=self.outcomes,
            released_export=released_export, bootstrap_replicates=5)
        self.assertEqual(grade2["cohort"]["commonScoredCases"],
                         grade["cohort"]["commonScoredCases"])
        self.assertAlmostEqual(
            grade2["metrics"]["forest"]["metrics"]["crps"],
            grade["metrics"]["forest"]["metrics"]["crps"], places=9)

    def test_a10_component_bundle_and_validated_fixture_package(self):
        # Component-only handoff always available with explicit blocker.
        no_release_dir = self.tmp / "a10_component_only"
        component_only = fo.build_forest_a10_package(
            self.export_dir, output_dir=no_release_dir,
            cases=self.cases, outcomes=self.outcomes,
            evidence_kind="synthetic_fixture", synthetic_only=True,
            validate=False)
        self.assertIn("released_comparator_export_not_supplied",
                      component_only["blocker"])
        self.assertTrue(Path(component_only["forestComponentBundle"]).exists())
        bundle = json.loads(Path(
            component_only["forestComponentBundle"]).read_text(encoding="utf-8"))
        self.assertEqual(bundle["componentId"], fo.FOREST_A10_COMPONENT_ID)
        self.assertEqual(bundle["outputKind"], "rescoreable_box")
        self.assertTrue(bundle["outOfFold"])
        self.assertEqual(bundle["componentVersion"],
                         ff.FOREST_CANDIDATE_VERSION)
        # Every case carries per-block fit manifest hashes/cutoffs matching export.
        export_manifest = json.loads(
            (self.export_dir / "manifest.json").read_text(encoding="utf-8"))
        folds = {fold["blockId"]: fold for fold in export_manifest["folds"]}
        for record in bundle["cases"]:
            block = folds[record["blockId"]]
            self.assertEqual(
                record["fitManifestSha256"], block["fitManifestSha256"])
            self.assertEqual(
                record["fitManifest"]["fitInformationCutoff"],
                block["fitCutoff"])
            self.assertTrue(record["fitManifest"]["artifactCutoffs"])
        # Complete fixture package validated by A10a when baseline fixture
        # comparator export is supplied.
        provider = _make_released_fixture_provider(
            self.export_dir, self.cases, 8)
        case_by_id = {str(case["caseId"]): case for case in self.cases}
        rows = []
        with gzip.open(self.export_dir / "cases.jsonl.gz", "rt",
                       encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        released_export = replay.build_comparator_export(
            [case_by_id[str(row["caseId"])] for row in rows], provider,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS), draw_count=8,
            alternate_scoring_weights=dict(mr.ALTERNATE_WEIGHTS))
        full_dir = self.tmp / "a10_full"
        full = fo.build_forest_a10_package(
            self.export_dir, output_dir=full_dir,
            cases=self.cases, outcomes=self.outcomes,
            released_export=released_export,
            evidence_kind="synthetic_fixture", synthetic_only=True,
            validate=True)
        self.assertIsNone(full["blocker"])
        self.assertIsNotNone(full["packageValidation"])
        self.assertTrue(full["packageValidation"]["valid"])
        self.assertTrue(Path(full["a10InputPackage"]).exists())
        package = json.loads(
            Path(full["a10InputPackage"]).read_text(encoding="utf-8"))
        self.assertEqual(package["ensembleKind"], "rescoreable_box")
        self.assertEqual(package["earlierFoldNumbers"], [1, 2, 3, 4])
        self.assertEqual(package["activationStatus"],
                         "experimental_not_activated")
        self.assertEqual(set(package["components"]),
                         {"released_baseline", fo.FOREST_A10_COMPONENT_ID})
        self.assertEqual(
            package["components"][fo.FOREST_A10_COMPONENT_ID]["outputKind"],
            "rescoreable_box")
        # Fit hashes preserved into package validation summary.
        summary = full["packageValidation"]["summary"]
        self.assertIn(fo.FOREST_A10_COMPONENT_ID, summary["components"])
        self.assertTrue(summary["components"][fo.FOREST_A10_COMPONENT_ID][
            "fitManifestHashes"])

    def test_cli_entry_point_bounded_fixture_run(self):
        dataset_dir = self.tmp / "cli_dataset"
        manifest_path = self.tmp / "cli_corrected_manifest.json"
        rows_path = _write_retained_revision_db(
            self.tmp / "cli_revision_rows.sqlite3", self.fixture["rows"])
        manifest_path.write_text(
            json.dumps(self.manifest, sort_keys=True) + "\n",
            encoding="utf-8")
        # Write a compact feature dataset dir (features required by loader).
        # Use current-schema fixture builder contract writer manually.
        dataset_dir.mkdir(parents=True, exist_ok=True)
        features = np.stack([
            np.asarray(case["features"], dtype=np.float32)
            for case in self.cases]).astype(np.float32)
        np.savez_compressed(
            dataset_dir / "features.npz", features=features,
            missingness=np.zeros((len(self.cases), 24), dtype=np.uint8),
            featureColumns=np.asarray(mf.FEATURE_COLUMNS, dtype=str))
        with gzip.open(dataset_dir / "cases.jsonl.gz", "wt",
                       encoding="utf-8") as handle:
            for case in self.cases:
                payload = {key: value for key, value in case.items()
                           if key != "features"}
                payload["featureRow"] = None
                handle.write(json.dumps(payload, allow_nan=False) + "\n")
        with gzip.open(dataset_dir / "outcomes.jsonl.gz", "wt",
                       encoding="utf-8") as handle:
            for oid in sorted(self.outcomes):
                handle.write(json.dumps(
                    self.outcomes[oid], allow_nan=False) + "\n")
        (dataset_dir / "manifest.json").write_text(
            json.dumps(self.manifest, sort_keys=True) + "\n",
            encoding="utf-8")
        out_root = self.tmp / "cli_run"
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(self.tmp / "pycache"),
        }
        command = [
            sys.executable, "-m", "fantasy_projections", "ml", "forest-oof",
            "--input", str(dataset_dir),
            "--corrected-manifest", str(manifest_path),
            "--revision-db", str(rows_path),
            "--artifact-dir", str(out_root / "artifacts"),
            "--output-dir", str(out_root / "export"),
            "--run-manifest", str(out_root / "run-manifest.json"),
            "--folds", "1,2", "--splits", "development",
            "--draw-count", "8", "--tuning-draw-count", "4",
            "--grid", "1:1,2:1",
            "--n-estimators", "2", "--max-features", "1.0", "--n-jobs", "1",
            "--evidence-kind", "synthetic_fixture", "--synthetic-only",
            "--require-authoritative",
            "--execution-timestamp", "2026-12-21T00:00:00+00:00",
            "--created-at-utc", "2026-12-21T00:00:00Z",
            "--sample-limit-per-block", "0",
            "--output", str(out_root / "summary.json"),
        ]
        completed = subprocess.run(
            command, cwd=str(ROOT), env=env, capture_output=True, text=True,
            timeout=240)
        self.assertEqual(completed.returncode, 0,
                         msg=completed.stderr[-4000:])
        summary = json.loads(completed.stdout)
        self.assertEqual(summary["oofRunnerVersion"], fo.OOF_RUNNER_VERSION)
        self.assertEqual(set(block["blockId"] for block in summary["blocks"]),
                         {"fold_1", "fold_2", "split_development"})
        self.assertTrue((out_root / "run-manifest.json").exists())
        self.assertTrue((out_root / "export" / "manifest.json").exists())
        self.assertEqual(
            summary["exportManifestSha256"],
            json.loads((out_root / "export" / "manifest.json").read_text())[
                "manifestSha256"])


if __name__ == "__main__":
    unittest.main()
