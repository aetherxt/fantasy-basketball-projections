"""Offline tests for Part II task 5 boosted shooting heads."""
from __future__ import annotations

import copy
import functools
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
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy.special import logsumexp

from . import ml_features as mf
from . import ml_replay as mr
from . import ml_shooting as ms
from . import model
from . import replay_origin as replay

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "part2_task1"
_FIXTURE_TMP = tempfile.TemporaryDirectory(prefix="p2-t5-fixture-")
FIXTURE_DATASET = Path(_FIXTURE_TMP.name) / "fixture_primary"
mf.write_fixture_dataset_dir(
    FIXTURE_DATASET, mf.load_fixture_package(FIXTURE_DIR / "feature_fixture.json"))
EXPOSURE_FIXTURE_PATH = FIXTURE_DIR / "exposure_fixture.json"

FAST_PARAMS = {
    "learning_rate": 0.1, "max_iter": 40, "max_leaf_nodes": 7,
    "min_samples_leaf": 2, "l2_regularization": 0.0,
    "early_stopping": False, "random_state": 20261220,
}


@functools.lru_cache(maxsize=1)
def fixture_dataset():
    return mf.read_feature_dataset(FIXTURE_DATASET)


@functools.lru_cache(maxsize=1)
def exposure_fixture():
    return json.loads(EXPOSURE_FIXTURE_PATH.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def fitted_candidate():
    dataset = fixture_dataset()
    cutoff = "2027-01-12"
    keep_indices = [
        index for index, case in enumerate(dataset["cases"])
        if str(case.get("targetDate", ""))[:10] <= cutoff]
    keep_ids = {dataset["cases"][index]["outcomeId"] for index in keep_indices}
    outcomes = {
        oid: outcome for oid, outcome in dataset["outcomes"].items()
        if oid in keep_ids}
    training_cases = [dataset["cases"][index] for index in keep_indices]
    # Add synthetic pre-cutoff observations so all shooting head conversion
    # models have both classes and sufficient weighted attempts to fit rather
    # than falling back under the strict point-in-time training filter.
    for index in range(24):
        day = (date(2026, 12, 1) + timedelta(days=index % 10)).isoformat()
        player = f"synth{index}"
        game = f"sg{index}"
        fg3m = index % 3
        line = make_box(fg2m=2 + index % 3, fg2a=8, fg3m=fg3m, fg3a=5,
                        ftm=(1 + index % 2), fta=2, oreb=1, dreb=3, ast=2,
                        stl=1, blk=0, tov=1, pf=1)
        outcome = make_outcome(day, player, game, line=line, minutes=24.0)
        outcomes[outcome["outcomeId"]] = outcome
        training_cases.append(make_case(
            day, player, game, split="training", weight=1.0 / 3.0,
            features=[0.0] * len(mf.FEATURE_COLUMNS),
            seed=3000 + index))
    outcome_map = {
        case["outcomeId"]: outcomes[case["outcomeId"]]
        for case in training_cases if case["outcomeId"] in outcomes}
    return ms.ShootingHeads().fit(
        training_cases, outcome_map,
        feature_columns=mf.FEATURE_COLUMNS,
        training_cutoff=cutoff)


def make_box(line=None, *, fg2m=4, fg2a=8, fg3m=1, fg3a=3,
             ftm=2, fta=3, oreb=1, dreb=3, ast=2, stl=1, blk=0,
             tov=1, pf=1, tf=0, ff=0):
    if line is not None:
        return dict(line)
    return {
        "pts": 2 * fg2m + 3 * fg3m + ftm,
        "fgm": fg2m + fg3m, "fga": fg2a + fg3a,
        "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
        "oreb": oreb, "dreb": dreb, "ast": ast, "stl": stl, "blk": blk,
        "tov": tov, "pf": pf, "tf": tf, "ff": ff,
    }


def make_case(day, pid="p1", game="g1", *, split="fixture_validation",
              weight=1.0, override=False, known_category=None,
              role="starter", seed=12345, features=None, lead_days=1,
              league="fixture-league-primary"):
    origin = (date.fromisoformat(day) - timedelta(days=lead_days)).isoformat() \
        + "T12:00:00+00:00"
    category = known_category
    if override and category is None:
        category = "out"
    known = {
        "reported": bool(category), "raw": ("Out" if category == "out" else category),
        "category": category, "override": bool(override),
        "publishedAt": None if not category else origin,
        "provenance": ("test_status" if category else "unavailable_no_report"),
    }
    if features is None:
        features = [0.0] * len(mf.FEATURE_COLUMNS)
    return {
        "recordType": "preGameCase",
        "caseContractVersion": mf.CONTRACT_VERSION,
        "caseId": replay.case_id(origin, day, pid, game),
        "outcomeId": mf.outcome_id(day, game, pid),
        "league": league, "season": "2027",
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
        "featureVersion": mf.FEATURE_VERSION,
        "origin": origin, "informationCutoff": origin,
        "knownDateBound": origin,
        "caseWeight": float(weight), "outcomeWeight": 1.0,
        "targetDate": day, "targetScheduledTipoff": day + "T19:00:00+00:00",
        "gameId": game, "playerId": pid, "team": "1610612738",
        "opponent": "1610612747", "homeAway": "home",
        "features": list(features),
        "leadBucket": "lead_0_48h",
        "knownStatus": known,
        "coverage": {
            "status": "usable", "reasons": [],
            "statusOverride": bool(override or category in mf.OVERRIDE_STATUSES),
            "historyGames": 6,
        },
        "strata": {"roleBucket": role, "historyBucket": "established_20_plus",
                   "leadBucket": "lead_0_48h"},
        "seed": int(seed),
        "sourceVersions": {"featureVersion": mf.FEATURE_VERSION},
        "split": split,
    }


def make_outcome(day, pid="p1", game="g1", *, line=None, played=True,
                 minutes=24.0):
    oid = mf.outcome_id(day, game, pid)
    if not played:
        return {
            "recordType": "outcome", "outcomeId": oid,
            "targetDate": day, "gameId": game, "playerId": pid,
            "status": "dnp", "playedVerified": False,
            "positiveMinutes": False, "minutes": None, "boxScore": None,
        }
    return {
        "recordType": "outcome", "outcomeId": oid,
        "targetDate": day, "gameId": game, "playerId": pid,
        "status": "played", "playedVerified": True,
        "positiveMinutes": True, "minutes": float(minutes),
        "boxScore": make_box(line),
        "disciplineVerified": True,
    }


def varied_box(index):
    fg2a = 4 + index % 3
    fg2m = 1 + index % 2
    fg3a = 3
    fg3m = index % 2
    fta = 3
    ftm = 1 + index % 2
    return make_box(fg2m=fg2m, fg2a=fg2a, fg3m=fg3m, fg3a=fg3a,
                    ftm=ftm, fta=fta)


def constant_exposure(case, minutes, draw_count, seed=777):
    n = int(draw_count)
    minutes = float(minutes)
    fixture = {
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "fixtureVersion": "test-constant-exposure-1",
        "caseId": case["caseId"], "outcomeId": case["outcomeId"],
        "playerId": case["playerId"], "gameId": case["gameId"],
        "origin": case["origin"], "seed": int(seed), "drawCount": n,
        "gameMinutes": [minutes] * n,
        "regulationMinutes": [minutes] * n,
        "overtimeMinutes": [0.0] * n,
        "scenarioIds": [f"{case['caseId']}::draw::{i:04d}" for i in range(n)],
        "fallbackFlags": [False] * n,
        "sourceFlags": ["test_constant_exposure"] * n,
        "periodProfiles": None,
        "rng": {"algorithm": "numpy.random.Generator(PCG64)",
                "seed": int(seed), "stream": "test", "deterministic": True},
        "provenance": {"source": "test"},
    }
    mr.validate_exposure_fixture(fixture, expected_draw_count=n)
    return fixture


def canonical_column_matrix(rows):
    columns = list(mf.FEATURE_COLUMNS)
    matrix = np.zeros((len(rows), len(columns)), dtype=np.float32)
    for row_index, values in enumerate(rows):
        for name, value in values.items():
            matrix[row_index, mf.FEATURE_INDEX[name]] = value
    return matrix, tuple(columns)


def x_from_feature_dicts(rows):
    matrix, columns = canonical_column_matrix(rows)
    return np.ascontiguousarray(matrix), columns


def head_collection(attempts, makes, minutes, weights, X, columns, shot="fg2"):
    attempt_head = ms.fit_attempt_head(
        X, attempts, minutes, weights, shot, feature_columns=columns,
        params=FAST_PARAMS)
    conversion_head = ms.fit_conversion_head(
        X, makes, attempts, weights, shot, feature_columns=columns,
        params=FAST_PARAMS)
    return attempt_head, conversion_head


class ObservationExtractionAuditTest(unittest.TestCase):
    def test_zero_attempts_retained_zero_exposure_and_invalid_rows_counted(self):
        day = "2027-01-14"
        c_zero = make_case(day, "pzero", "gzero", weight=1 / 3)
        c_normal = make_case(day, "pnormal", "gnormal", weight=1 / 3)
        c_noexp = make_case(day, "pnoexp", "gnoexp", weight=1 / 3)
        c_dnp = make_case(day, "pdnp", "gdnp", weight=1 / 3)
        c_override = make_case(day, "pover", "gover", weight=1 / 3, override=True)
        c_doubt = make_case(day, "pdoubt", "gdoubt", weight=1 / 3,
                            known_category="doubtful")
        c_zerow = make_case(day, "pzerow", "gzerow", weight=0.0)
        c_missing = make_case(day, "pmissing", "gmissing", weight=1 / 3)
        c_bad = make_case(day, "pbad", "gbad", weight=1 / 3)
        c_pts = make_case(day, "ppts", "gpts", weight=1 / 3)
        cases = [c_zero, c_normal, c_noexp, c_dnp, c_override, c_doubt,
                 c_zerow, c_missing, c_bad, c_pts]
        outcomes = {
            c_zero["outcomeId"]: make_outcome(
                day, "pzero", "gzero", minutes=20.0,
                line=make_box(fg2m=0, fg2a=0, fg3m=0, fg3a=0, ftm=0, fta=0)),
            c_normal["outcomeId"]: make_outcome(
                day, "pnormal", "gnormal", minutes=32.0,
                line=make_box(fg2m=3, fg2a=6, fg3m=2, fg3a=4, ftm=5, fta=6)),
            c_noexp["outcomeId"]: make_outcome(
                day, "pnoexp", "gnoexp", minutes=0.0),
            c_dnp["outcomeId"]: make_outcome(day, "pdnp", "gdnp", played=False),
            c_override["outcomeId"]: make_outcome(day, "pover", "gover"),
            c_doubt["outcomeId"]: make_outcome(day, "pdoubt", "gdoubt"),
            c_zerow["outcomeId"]: make_outcome(day, "pzerow", "gzerow"),
            c_bad["outcomeId"]: make_outcome(
                day, "pbad", "gbad",
                line=make_box(fg2m=6, fg2a=5, fg3m=0, fg3a=0, ftm=0, fta=0)),
            c_pts["outcomeId"]: make_outcome(
                day, "ppts", "gpts", line={**make_box(), "pts": 999}),
        }
        obs = ms.build_shooting_observations(
            cases, outcomes, feature_columns=mf.FEATURE_COLUMNS)
        self.assertEqual(obs["X"].shape, (2, len(mf.FEATURE_COLUMNS)))
        diag = obs["diagnostics"]
        self.assertEqual(diag["inputCases"], 10)
        self.assertEqual(diag["eligibleObservations"], 2)
        self.assertEqual(diag["zeroExposure"], 1)
        self.assertEqual(diag["outcomeNotPlayedVerified"], 1)
        self.assertEqual(diag["statusOverrideExcluded"], 2)
        self.assertEqual(diag["zeroCaseWeight"], 1)
        self.assertEqual(diag["missingOutcome"], 1)
        self.assertEqual(diag["invalidBoxScore"], 2)
        self.assertEqual(len(diag["invalidBoxScoreExamples"]), 2)
        for example in diag["invalidBoxScoreExamples"]:
            self.assertIn("invalid_box_score:", example["error"])
        self.assertEqual(diag["zeroAttemptsByShot"],
                         {"fg2": 1, "fg3": 1, "ft": 1})
        # Row order follows the eligible case order: zero attempt row first.
        np.testing.assert_array_equal(obs["attempts"][0], [0, 0, 0])
        np.testing.assert_array_equal(obs["makes"][0], [0, 0, 0])
        # fga2 = fga - fg3a = (6 + 4) - 4 = 6; fg2m = fgm - fg3m = 5 - 2 = 3.
        np.testing.assert_array_equal(obs["attempts"][1], [6, 4, 6])
        np.testing.assert_array_equal(obs["makes"][1], [3, 2, 5])
        np.testing.assert_allclose(obs["minutes"], [20.0, 32.0])
        np.testing.assert_allclose(obs["weights"], [1 / 3, 1 / 3])
        self.assertEqual(diag["weightedZeroAttemptsByShot"]["fg2"], 1 / 3)
        self.assertAlmostEqual(diag["weightedAttemptsByShot"]["fg2"], 2.0)
        self.assertAlmostEqual(diag["weightedMakesByShot"]["fg2"], 1.0)
        self.assertAlmostEqual(diag["weightedExposureMinutes"],
                               (20.0 + 32.0) / 3)

    def test_feature_matrix_row_alignment_and_date_filter(self):
        day = "2027-01-14"
        c0 = make_case(day, "p0", "g0", weight=1.0)
        c1 = make_case("2027-01-15", "p1", "g1", weight=1.0)
        outcomes = {c0["outcomeId"]: make_outcome(day, "p0", "g0", minutes=24),
                    c1["outcomeId"]: make_outcome(
                        "2027-01-15", "p1", "g1", minutes=24)}
        matrix, columns = x_from_feature_dicts([
            {"ew_minutes": 11.0}, {"ew_minutes": 22.0}, {"ew_minutes": 33.0}])
        # Cases correspond to full-matrix rows [2, 0] respectively.
        obs = ms.build_shooting_observations(
            [c0, c1], outcomes, feature_columns=columns,
            feature_matrix=matrix, feature_row_indices=[2, 0])
        ew_index = columns.index("ew_minutes")
        np.testing.assert_allclose(obs["X"][:, ew_index], [33.0, 11.0])
        # Case order is [c0, c1]; row 0 came from matrix row 2 (33), row 1 from row 0 (11).
        filtered = ms.filter_observations_by_dates(obs, start=day, end=day)
        self.assertEqual(filtered["X"].shape[0], 1)
        self.assertAlmostEqual(float(filtered["X"][0, ew_index]), 33.0)
        obs_cases = ms.build_shooting_observations(
            [c0, c1], outcomes, feature_columns=columns)
        # Without a precomputed matrix the fixture vectors are all zero.
        self.assertTrue(np.all(obs_cases["X"] == 0))

    def test_zero_exposure_heads_skip_and_simulation_is_zero_line(self):
        day = "2027-01-14"
        cases = [make_case(day, f"p{i}", f"g{i}", weight=1.0) for i in range(6)]
        outcomes = {case["outcomeId"]: make_outcome(
            day, case["playerId"], case["gameId"], minutes=0.0) for case in cases}
        obs = ms.build_shooting_observations(
            cases, outcomes, feature_columns=mf.FEATURE_COLUMNS)
        self.assertEqual(obs["X"].shape[0], 0)
        self.assertEqual(obs["diagnostics"]["zeroExposure"], 6)
        self.assertEqual(obs["diagnostics"]["weightedAttemptsByShot"]["fg2"], 0.0)
        X = np.zeros((6, len(mf.FEATURE_COLUMNS)), dtype=np.float32)
        head = ms.fit_attempt_head(
            X, np.ones(6), np.zeros(6), np.ones(6), "fg2",
            feature_columns=mf.FEATURE_COLUMNS, params=FAST_PARAMS)
        self.assertTrue(head["fallback"])
        self.assertIsNone(head["model"])
        self.assertEqual(head["excludedZeroExposure"], 6)
        self.assertEqual(head["eligibleObservations"], 0)

        # Shared contract rejects nonpositive gameMinutes.
        exp = copy.deepcopy(exposure_fixture())
        exp["gameMinutes"] = [0.0] * exp["drawCount"]
        exp["regulationMinutes"] = [0.0] * exp["drawCount"]
        exp["overtimeMinutes"] = [0.0] * exp["drawCount"]
        with self.assertRaises(ValueError):
            mr.validate_exposure_fixture(exp)
        # Internal simulator with validation disabled still produces a stable zero line.
        sim = ms.simulate_shooting_draws(
            np.array([0.2, 0.1, 0.08]), np.array([0.5, 0.36, 0.78]),
            exp, seed=5, validate_exposure=False)
        fields = sim["fields"]
        for field in model.COUNTS:
            np.testing.assert_array_equal(fields[field], np.zeros(exp["drawCount"]))
        np.testing.assert_allclose(sim["minutes"], 0.0)

    def test_impossible_source_box_scores_rejected_and_flagged(self):
        base = make_box(fg2m=4, fg2a=8, fg3m=1, fg3a=3, ftm=2, fta=3)
        counts = ms.validate_source_box_score(base)
        self.assertEqual(counts, {"fga2": 8, "fga3": 3, "fta": 3,
                                  "fg2m": 4, "fg3m": 1, "ftm": 2})
        bad_boxes = [
            {**base, "fgm": 9, "fga": 8},             # fg2m > fga2
            {**base, "fg3m": 4, "fg3a": 3},           # 3pt makes > attempts
            {**base, "ftm": 4, "fta": 3},             # FT makes > attempts
            {**base, "fg3a": 9, "fga": 8},            # fg3a > fga
            {**base, "pts": 999},                     # points identity
            {**base, "fta": 2.5},                     # fractional count
            {**base, "fgm": -1},                      # negative
            {**base, "fg3m": True},                   # boolean
        ]
        for box in bad_boxes:
            with self.assertRaisesRegex(ValueError, "invalid_box_score:"):
                ms.validate_source_box_score(box)
        with self.assertRaisesRegex(ValueError, "invalid_box_score:"):
            ms.validate_source_box_score(None)

        day = "2027-01-14"
        case = make_case(day, "pbad", "gbad", weight=1.0)
        obs = ms.build_shooting_observations(
            [case], {case["outcomeId"]: make_outcome(
                day, "pbad", "gbad", line={**base, "fgm": 9, "fga": 8})},
            feature_columns=mf.FEATURE_COLUMNS)
        self.assertEqual(obs["diagnostics"]["invalidBoxScore"], 1)
        self.assertEqual(obs["X"].shape[0], 0)
        self.assertEqual(len(obs["diagnostics"]["invalidBoxScoreExamples"]), 1)
        # Conversion helper rejects impossible counts explicitly too.
        X = np.zeros((6, len(mf.FEATURE_COLUMNS)), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "makes exceed attempts"):
            ms.fit_conversion_head(
                X, np.full(6, 5.0), np.full(6, 4.0), np.ones(6), "fg2",
                feature_columns=mf.FEATURE_COLUMNS, params=FAST_PARAMS)
        with self.assertRaisesRegex(ValueError, "must be counts"):
            ms.fit_conversion_head(
                X, np.full(6, 1.5), np.full(6, 4.0), np.ones(6), "fg2",
                feature_columns=mf.FEATURE_COLUMNS, params=FAST_PARAMS)
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            ms.fit_attempt_head(
                X, np.full(6, -1.0), np.full(6, 10.0), np.ones(6), "fg2",
                feature_columns=mf.FEATURE_COLUMNS, params=FAST_PARAMS)


class HeadFittingAuditTest(unittest.TestCase):
    def test_attempt_head_exposure_offset_and_minute_scaling_diagnostics(self):
        n = 100
        rows = [{"ew_minutes": 30.0, "ew_fga2_total": 6.0,
                 "ew_fga3_total": 3.0, "ew_fta_total": 3.0}] * n
        X, columns = x_from_feature_dicts(rows)
        weights = np.ones(n, dtype=float)
        rates_true = np.zeros((n, 3), dtype=float)
        rates_true[:, 0] = 0.2
        rates_true[:, 1] = 0.1
        rates_true[:, 2] = 0.08
        minutes_a = np.array([10.0] * 50 + [30.0] * 50)
        attempts_a = np.array([5.0] * 50 + [3.0] * 50)
        params = {
            "learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 3,
            "min_samples_leaf": 5, "l2_regularization": 0.0,
            "early_stopping": False, "random_state": 20261220,
        }
        head_a = ms.fit_attempt_head(
            X, attempts_a, minutes_a, weights, "fg2",
            feature_columns=columns, params=params)
        self.assertFalse(head_a["fallback"])
        self.assertEqual(head_a["eligibleZeroAttemptObservations"], 0)
        self.assertEqual(head_a["targetFormula"], "attempts / actual_minutes")
        self.assertEqual(head_a["sampleWeightFormula"],
                         "actual_minutes * caseWeight")
        pred_a = head_a["model"].predict(X[:1])[0]
        # The exposure-offset fit learns the minute-weighted rate 0.2, not the
        # unweighted mean per-minute rate 0.3.
        self.assertAlmostEqual(pred_a, 0.2, delta=0.02)
        self.assertLess(pred_a, 0.25)
        self.assertAlmostEqual(float(np.dot(minutes_a, weights)),
                               head_a["weightedExposureMinutes"])

        # Same per-minute rates with 3x actual minutes must give the same rate.
        head_b = ms.fit_attempt_head(
            X, attempts_a * 3.0, minutes_a * 3.0, weights, "fg2",
            feature_columns=columns, params=params)
        pred_b = head_b["model"].predict(X[:1])[0]
        self.assertAlmostEqual(pred_a, pred_b, places=4)
        self.assertAlmostEqual(
            head_b["weightedExposureMinutes"] / head_a["weightedExposureMinutes"],
            3.0, places=6)

        # Zero attempts are retained with positive exposure in training.
        attempts_zero = attempts_a.copy()
        attempts_zero[:30] = 0.0
        head_zero = ms.fit_attempt_head(
            X, attempts_zero, minutes_a, weights, "fg2",
            feature_columns=columns, params=FAST_PARAMS)
        self.assertFalse(head_zero["fallback"])
        self.assertEqual(head_zero["eligibleZeroAttemptObservations"], 30)

        # Realized exposure changes only conditional diagnostics, never the
        # predicted per-minute rate.
        obs_a = {
            "X": X, "feature_columns": columns, "weights": weights,
            "minutes": minutes_a,
            "attempts": np.column_stack([attempts_a, np.zeros(n), np.zeros(n)]),
            "makes": np.zeros((n, 3)), "roles": np.asarray(["starter"] * n, dtype=object),
            "outcome_ids": [f"o{i}" for i in range(n)],
        }
        obs_b = dict(obs_a)
        obs_b["minutes"] = minutes_a * 3.0
        obs_b["attempts"] = np.column_stack(
            [attempts_a * 3.0, np.zeros(n), np.zeros(n)])
        metrics_a = ms.count_head_metrics(
            obs_a, np.tile([pred_a, 0.1, 0.08], (n, 1)))
        metrics_b = ms.count_head_metrics(
            obs_b, np.tile([pred_a, 0.1, 0.08], (n, 1)))
        self.assertAlmostEqual(
            metrics_b["byShot"]["fg2"]["weightedPredictedAttempts"]
            / metrics_a["byShot"]["fg2"]["weightedPredictedAttempts"],
            3.0, places=6)
        self.assertAlmostEqual(
            metrics_b["byShot"]["fg2"]["weightedObservedAttempts"]
            / metrics_a["byShot"]["fg2"]["weightedObservedAttempts"],
            3.0, places=6)
        self.assertEqual(
            metrics_a["conditionalExposure"],
            "grading uses realized outcome minutes only; candidate prediction never consumes target minutes")

    def test_attempt_head_poisson_model_and_fallbacks(self):
        n = 12
        X = np.zeros((n, len(mf.FEATURE_COLUMNS)), dtype=np.float32)
        columns = tuple(mf.FEATURE_COLUMNS)
        minutes = np.full(n, 25.0)
        weights = np.ones(n)
        head = ms.fit_attempt_head(
            X, np.array([0, 1, 2, 3] * 3, dtype=float), minutes, weights,
            "fg2", feature_columns=columns, params=FAST_PARAMS)
        self.assertFalse(head["fallback"])
        self.assertEqual(head["reason"], "fitted_poisson_hgb")
        self.assertEqual(type(head["model"]).__name__,
                         "HistGradientBoostingRegressor")
        self.assertEqual(head["params"]["loss"] if "loss" in head["params"]
                         else "poisson", "poisson")

        zero_head = ms.fit_attempt_head(
            X, np.zeros(n), minutes, weights, "fg2",
            feature_columns=columns, params=FAST_PARAMS)
        self.assertTrue(zero_head["fallback"])
        self.assertIsNone(zero_head["model"])
        self.assertEqual(
            zero_head["reason"],
            "whole_training_target_zero_existing_rate_fallback")
        self.assertAlmostEqual(zero_head["featureFallbackRate"], 0.15)
        self.assertEqual(zero_head["featureFallbackReason"], "static_positive_prior")

        thin_head = ms.fit_attempt_head(
            X[:3], np.array([0.0, 1.0, 2.0]), minutes[:3], weights[:3], "fg2",
            feature_columns=columns, params=FAST_PARAMS)
        self.assertTrue(thin_head["fallback"])
        self.assertEqual(thin_head["reason"], "thin_eligible_sample_fallback")

        # Existing-rate fallback uses EW attempts/min and its pooled rate.
        rows = [{"ew_minutes": 30.0, "ew_fga2_total": 6.0,
                 "ew_fga3_total": 3.0, "ew_fta_total": 3.0}] * 6
        X_rate, columns_rate = x_from_feature_dicts(rows)
        attempt_heads = {
            shot: ms.fit_attempt_head(
                X_rate, np.zeros(6), np.full(6, 25.0), np.ones(6), shot,
                feature_columns=columns_rate, params=FAST_PARAMS)
            for shot in ms.SHOT_TYPES
        }
        conversion_heads = {
            shot: ms.fit_conversion_head(
                X_rate, np.zeros(6), np.zeros(6), np.ones(6), shot,
                feature_columns=columns_rate, params=FAST_PARAMS)
            for shot in ms.SHOT_TYPES
        }
        prediction = ms.predict_head_rates(
            attempt_heads, conversion_heads, X_rate, columns_rate)
        np.testing.assert_allclose(
            prediction["rates"], np.tile([0.2, 0.1, 0.1], (6, 1)),
            rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(
            prediction["probabilities"],
            np.tile([5.0 / 10.0, 3.5 / 10.0, 7.5 / 10.0], (6, 1)), rtol=1e-6)
        self.assertTrue(prediction["fallbacks"]["fg2"]["attemptFallback"])

    def test_conversion_head_rows_one_class_thin_and_beta_prior_fallback(self):
        n = 12
        X = np.zeros((n, len(mf.FEATURE_COLUMNS)), dtype=np.float32)
        columns = tuple(mf.FEATURE_COLUMNS)
        weights = np.full(n, 1 / 3)
        attempts = np.full(n, 6.0)
        makes = np.array([2.0, 4.0] * 6)
        head = ms.fit_conversion_head(
            X, makes, attempts, weights, "fg2",
            feature_columns=columns, params=FAST_PARAMS)
        self.assertFalse(head["fallback"])
        self.assertEqual(head["reason"], "fitted_weighted_log_loss_hgb")
        self.assertEqual(type(head["model"]).__name__,
                         "HistGradientBoostingClassifier")
        self.assertEqual(head["eligibleObservations"], 12)
        self.assertEqual(head["class1Rows"], 12)
        self.assertEqual(head["class0Rows"], 12)
        self.assertAlmostEqual(head["weightedAttempts"], 24.0)
        self.assertAlmostEqual(
            head["pooledProbability"], (12.0 + 5.0) / (24.0 + 10.0))
        self.assertIn("at most two rows per observation", head["rowRule"])

        # Zero-attempt rows skipped; class rows only for positive weights.
        attempts2 = np.array([0.0, 0.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
        makes2 = np.array([0.0, 0.0, 0.0, 4.0, 1.0, 2.0, 1.0, 2.0])
        head2 = ms.fit_conversion_head(
            X[:8], makes2, attempts2, np.ones(8), "fg3",
            feature_columns=columns, params=FAST_PARAMS)
        self.assertFalse(head2["fallback"])
        self.assertEqual(head2["eligibleObservations"], 6)
        self.assertEqual(head2["excludedZeroAttemptObservations"], 2)
        self.assertEqual(head2["class1Rows"], 5)
        self.assertEqual(head2["class0Rows"], 5)  # one all-make row skipped

        # All-zero and all-one conversions fall back to the pooled Beta prior.
        all_zero = ms.fit_conversion_head(
            X[:6], np.zeros(6), np.full(6, 5.0), np.ones(6), "fg2",
            feature_columns=columns, params=FAST_PARAMS)
        self.assertTrue(all_zero["fallback"])
        self.assertTrue(all_zero["oneClass"])
        self.assertEqual(all_zero["reason"],
                         "all_zero_conversion_beta_prior_fallback")
        self.assertAlmostEqual(all_zero["pooledProbability"],
                               (0.0 + 5.0) / (30.0 + 10.0))
        all_one = ms.fit_conversion_head(
            X[:6], np.full(6, 5.0), np.full(6, 5.0), np.ones(6), "fg2",
            feature_columns=columns, params=FAST_PARAMS)
        self.assertTrue(all_one["fallback"])
        self.assertTrue(all_one["oneClass"])
        self.assertEqual(all_one["reason"],
                         "all_one_conversion_beta_prior_fallback")
        self.assertAlmostEqual(all_one["pooledProbability"],
                               (30.0 + 5.0) / (30.0 + 10.0))
        self.assertTrue(0 < all_one["pooledProbability"] < 1)

        thin = ms.fit_conversion_head(
            X[:4], np.array([1.0, 2.0, 0.0, 2.0]), np.full(4, 5.0),
            np.ones(4), "fg2", feature_columns=columns, params=FAST_PARAMS)
        self.assertTrue(thin["fallback"])
        self.assertEqual(thin["reason"],
                         "thin_eligible_sample_beta_prior_fallback")
        low_attempts = ms.fit_conversion_head(
            X[:6], np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]), np.ones(6),
            np.ones(6), "fg2", feature_columns=columns, params=FAST_PARAMS)
        self.assertTrue(low_attempts["fallback"])
        self.assertEqual(low_attempts["reason"],
                         "thin_weighted_attempts_beta_prior_fallback")
        self.assertEqual(low_attempts["class1Rows"], 0)
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            ms.fit_conversion_head(
                X[:6], np.full(6, -1.0), np.full(6, 5.0), np.ones(6), "fg2",
                feature_columns=columns, params=FAST_PARAMS)

        # Rows with nonzero class weights predict stable probabilities in (0,1).
        attempt_heads = {
            shot: {"model": None, "fallback": True, "reason": "x",
                   "featureFallbackRate": 0.2}
            for shot in ms.SHOT_TYPES
        }
        conversion_heads = {
            shot: {"model": None, "fallback": True, "reason": "x",
                   "pooledProbability": 0.5}
            for shot in ms.SHOT_TYPES
        }
        conversion_heads["fg2"] = head
        prediction = ms.predict_head_rates(
            attempt_heads, conversion_heads, X[:4], columns)
        probs = prediction["probabilities"][:, 0]
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all((probs > 0.0) & (probs < 1.0)))


class DispersionAuditTest(unittest.TestCase):
    def test_gamma_poisson_and_beta_binomial_scores_and_extremes(self):
        # Underdispersed counts prefer Poisson.
        y_under = np.tile([4, 5, 5, 6], 125).astype(float)
        mu = np.full(500, 5.0)
        r = ms.choose_gamma_shape(y_under, mu, np.ones(500))
        self.assertTrue(r["underdispersed"])
        self.assertTrue(math.isinf(r["shape"]))
        self.assertEqual(r["reason"], "underdispersed_prefer_poisson")
        # Overdispersed negative-binomial counts select a finite Gamma shape.
        rng = np.random.default_rng(1)
        y_over = rng.negative_binomial(2, 2 / (2 + 5), size=500).astype(float)
        r_over = ms.choose_gamma_shape(y_over, mu, np.ones(500))
        self.assertFalse(r_over["underdispersed"])
        self.assertTrue(math.isfinite(r_over["shape"]))
        self.assertIn(r_over["shape"], set(ms.GAMMA_SHAPES) - {math.inf})
        key = ms._encode_dispersion_value(r_over["shape"])
        self.assertGreater(r_over["scores"][key], r_over["scores"]["inf"])
        self.assertGreater(r_over["pearsonDispersion"], 1.0)

        # Underdispersed conversion prefers Binomial.
        n = np.full(500, 10.0)
        p = np.full(500, 0.5)
        m_under = np.tile([4, 5, 5, 6], 125).astype(float)
        b_under = ms.choose_beta_concentration(m_under, n, p, np.ones(500))
        self.assertTrue(b_under["underdispersed"])
        self.assertTrue(math.isinf(b_under["concentration"]))
        self.assertEqual(b_under["reason"], "underdispersed_prefer_binomial")
        # Overdispersed beta-binomial conversion selects a finite concentration.
        probs_draw = rng.beta(2, 2, size=500)
        m_over = rng.binomial(10, probs_draw).astype(float)
        b_over = ms.choose_beta_concentration(m_over, n, p, np.ones(500))
        self.assertFalse(b_over["underdispersed"])
        self.assertTrue(math.isfinite(b_over["concentration"]))
        self.assertIn(b_over["concentration"],
                      set(ms.BETA_CONCENTRATIONS) - {math.inf})
        bkey = ms._encode_dispersion_value(b_over["concentration"])
        self.assertGreater(b_over["scores"][bkey], b_over["scores"]["inf"])

        # Ties prefer the dispersion-free comparator.
        value, reason = ms._picked_dispersion_value(
            {"2.0": -1.0, "inf": -1.0}, (2.0, math.inf), "count")
        self.assertTrue(math.isinf(value))
        self.assertEqual(reason, "poisson_tie_or_best")
        bvalue, breason = ms._picked_dispersion_value(
            {"20.0": -1.0, "inf": -1.0}, (20.0, math.inf), "conversion")
        self.assertTrue(math.isinf(bvalue))
        self.assertEqual(breason, "binomial_tie_or_best")

        # Log pmf grids normalize for finite and infinite bounds.
        y = np.arange(0, 80, dtype=float)
        for shape in (2.0, 5.0, 10.0, 25.0, 100.0, math.inf):
            logs = ms.gamma_poisson_logpmf(y, 5.0, shape)
            self.assertTrue(np.all(np.isfinite(logs)))
            self.assertAlmostEqual(float(np.exp(logsumexp(logs))), 1.0,
                                   places=3)
        makes = np.arange(0, 11, dtype=float)
        for conc in (20.0, 50.0, 100.0, math.inf):
            logs = ms.beta_binomial_logpmf(makes, 10.0, 0.37, conc)
            self.assertTrue(np.all(np.isfinite(logs)))
            self.assertAlmostEqual(float(np.exp(logsumexp(logs))), 1.0,
                                   places=5)
        # Very near zero/one probabilities remain finite and bounded.
        extreme = ms.beta_binomial_logpmf(
            np.array([0.0, 0.0, 1.0, 1.0]), np.array([1.0, 5.0, 1.0, 5.0]),
            np.array([1e-9, 1 - 1e-9, 1e-9, 1 - 1e-9]), 20.0)
        self.assertTrue(np.all(np.isfinite(extreme)))
        self.assertTrue(np.all(np.isfinite(ms._clip_prob(
            np.array([-2.0, 0.0, 0.5, 1.0, 2.0, np.nan, np.inf])))))
        with self.assertRaisesRegex(ValueError, "per-row"):
            ms.gamma_poisson_logpmf(np.array([1.0, 1.0]),
                                    np.array([1.0, 1.0]),
                                    np.array([1.0, math.inf]))
        with self.assertRaisesRegex(ValueError, "per-row"):
            ms.beta_binomial_logpmf(np.array([0.0, 1.0]),
                                    np.array([1.0, 2.0]),
                                    np.array([0.5, 0.5]),
                                    np.array([20.0, math.inf]))
        with self.assertRaises(ValueError):
            ms._encode_dispersion_value(0.0)

    def test_tune_gamma_sparse_roles_sparse_stat_and_role_change(self):
        rng = np.random.default_rng(11)
        n_starter, n_bench, n_sparse = 300, 200, 20
        total = n_starter + n_bench + n_sparse
        over = rng.negative_binomial(2, 2 / (2 + 5), size=n_starter + n_sparse)
        bench = np.tile([4, 6], n_bench // 2)
        counts = np.concatenate([over[:n_starter], bench, over[n_starter:]]).astype(float)
        attempts = np.column_stack([counts, counts, counts])
        rates = np.full((total, 3), 0.2)
        minutes = np.full(total, 25.0)
        weights = np.ones(total)
        roles = np.asarray(["starter"] * n_starter + ["bench"] * n_bench
                           + ["sparse_role"] * n_sparse, dtype=object)
        ids = [f"o{i}" for i in range(total)]
        tuned = ms.tune_gamma_dispersion(
            attempts, rates, minutes, weights, roles, outcome_ids=ids)
        self.assertTrue(all(math.isfinite(s) or math.isinf(s)
                            for s in tuned["gammaShapes"].values()))
        self.assertIn(tuned["gammaShapeByRole"]["fg2"]["bench"], ms.GAMMA_SHAPES)
        self.assertTrue(math.isinf(tuned["gammaShapeByRole"]["fg2"]["bench"]))
        self.assertEqual(tuned["gammaShapeByRole"]["fg2"]["sparse_role"],
                         tuned["gammaShapes"]["fg2"])
        self.assertEqual(
            tuned["diagnostics"]["fg2"]["byRole"]["sparse_role"]["reason"],
            "shrunk_to_pooled_sparse_role")
        self.assertLess(
            tuned["diagnostics"]["fg2"]["byRole"]["sparse_role"]["effectiveSampleSize"],
            ms.MIN_GROUP_ESS)
        self.assertIn(tuned["gammaShapeByRole"]["fg2"]["starter"],
                      set(ms.GAMMA_SHAPES))
        self.assertLessEqual(tuned["gammaShapeByRole"]["fg2"]["starter"], 5.0)

        # Sparse stat ESS < 100 shrinks to the cross-stat global pooled shape.
        attempts_sparse = attempts.copy()
        attempts_sparse[20:, 1] = np.nan
        tuned_sparse = ms.tune_gamma_dispersion(
            attempts_sparse, rates, minutes, weights, roles, outcome_ids=ids)
        self.assertTrue(tuned_sparse["diagnostics"]["fg3"]["sparseStat"])
        self.assertEqual(tuned_sparse["gammaShapes"]["fg3"],
                         float(tuned_sparse["globalPooledShape"]))
        self.assertEqual(tuned_sparse["gammaShapeByRole"]["fg3"], {})
        self.assertIn("globalPooled", tuned_sparse["diagnostics"]["fg3"])
        # When every shot stat is sparse the default comparator is explicit.
        all_sparse = attempts.copy()
        all_sparse[10:, :] = np.nan
        tuned_all_sparse = ms.tune_gamma_dispersion(
            all_sparse, rates, minutes, weights, roles, outcome_ids=ids)
        self.assertTrue(all(d["sparseStat"]
                            for d in tuned_all_sparse["diagnostics"].values()))
        self.assertTrue(math.isinf(tuned_all_sparse["globalPooledShape"]))
        self.assertEqual(tuned_all_sparse["globalPooledReason"],
                         "no_non_sparse_stats_default_inf")

    def test_tune_beta_sparse_roles_sparse_stat_and_role_change(self):
        rng = np.random.default_rng(17)
        n_starter, n_bench, n_sparse = 300, 200, 20
        total = n_starter + n_bench + n_sparse
        p_draw = rng.beta(2, 2, size=n_starter + n_sparse)
        over = rng.binomial(10, p_draw)
        bench = np.tile([4, 6], n_bench // 2)
        makes = np.concatenate([over[:n_starter], bench, over[n_starter:]]).astype(float)
        attempts = np.full((total, 3), 10.0)
        probs = np.full((total, 3), 0.5)
        weights = np.ones(total)
        roles = np.asarray(["starter"] * n_starter + ["bench"] * n_bench
                           + ["sparse_role"] * n_sparse, dtype=object)
        ids = [f"o{i}" for i in range(total)]
        m3 = np.column_stack([makes, makes, makes])
        tuned = ms.tune_beta_concentration(
            m3, attempts, probs, weights, roles, outcome_ids=ids)
        self.assertTrue(all(c in ms.BETA_CONCENTRATIONS
                            for c in tuned["betaConcentrations"].values()))
        self.assertTrue(math.isinf(
            tuned["betaConcentrationByRole"]["fg2"]["bench"]))
        self.assertEqual(
            tuned["betaConcentrationByRole"]["fg2"]["sparse_role"],
            tuned["betaConcentrations"]["fg2"])
        self.assertEqual(
            tuned["diagnostics"]["fg2"]["byRole"]["sparse_role"]["reason"],
            "shrunk_to_pooled_sparse_role")
        self.assertIn(tuned["betaConcentrationByRole"]["fg2"]["starter"],
                      (20.0, 50.0, 100.0))
        self.assertTrue(math.isfinite(
            tuned["betaConcentrationByRole"]["fg2"]["starter"]))

        # Sparse stat (zero attempts for most rows) shrinks to global pooled.
        attempts_sparse = attempts.copy()
        attempts_sparse[20:, 1] = 0.0
        makes_sparse = m3.copy()
        makes_sparse[20:, 1] = 0.0
        tuned_sparse = ms.tune_beta_concentration(
            makes_sparse, attempts_sparse, probs, weights, roles,
            outcome_ids=ids)
        self.assertTrue(tuned_sparse["diagnostics"]["fg3"]["sparseStat"])
        self.assertEqual(tuned_sparse["betaConcentrations"]["fg3"],
                         tuned_sparse["globalPooledConcentration"])
        self.assertEqual(tuned_sparse["betaConcentrationByRole"]["fg3"], {})
        self.assertIn("globalPooled", tuned_sparse["diagnostics"]["fg3"])

    def test_tuning_protocol_uses_only_development_folds_and_final_fit(self):
        def tiny_dataset():
            specs = []
            for k in range(8):
                day = (date(2026, 4, 1) + timedelta(days=k % 5)).isoformat()
                specs.append((day, f"tp{k}", f"tg{k}", k, "training"))
            for k in range(6):
                day = (date(2026, 10, 3) + timedelta(days=k % 3)).isoformat()
                specs.append((day, f"vp{k}", f"vg{k}", 100 + k, "development"))
            for k in range(4):
                day = (date(2026, 12, 2) + timedelta(days=k)).isoformat()
                specs.append((day, f"rp{k}", f"rg{k}", 200 + k,
                              "reserved_diagnostic"))
            cases, outcomes = [], {}
            zeros = [0.0] * len(mf.FEATURE_COLUMNS)
            for day, pid, game, index, split in specs:
                case = make_case(day, pid, game, split=split, weight=1.0,
                                 seed=1000 + index, features=zeros)
                cases.append(case)
                outcomes[case["outcomeId"]] = make_outcome(
                    day, pid, game, minutes=20.0 + index % 8,
                    line=varied_box(index))
            features = np.zeros((len(cases), len(mf.FEATURE_COLUMNS)),
                                dtype=np.float32)
            return {
                "cases": cases, "outcomes": outcomes, "features": features,
                "featureColumns": list(mf.FEATURE_COLUMNS),
                "featureColumnsSha256": mr.canonical_sha256(
                    list(mf.FEATURE_COLUMNS)),
            }

        dataset = tiny_dataset()
        grid = [{
            "max_leaf_nodes": 3, "min_samples_leaf": 2, "max_iter": 10,
            "learning_rate": 0.1, "random_state": 20261220,
        }]
        summary = ms.tune_heads_on_folds(
            dataset, folds=(5,), grid=grid,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(summary["folds"], [5])
        self.assertEqual(len(summary["gridResults"]), 1)
        fold_diag = summary["foldDiagnostics"][0]
        self.assertEqual(fold_diag["fold"], 5)
        self.assertEqual(fold_diag["trainInputCases"], 8)
        self.assertEqual(fold_diag["validationInputCases"], 6)
        self.assertEqual(fold_diag["trainDiagnostics"]["eligibleObservations"], 8)
        self.assertEqual(
            fold_diag["validationDiagnostics"]["eligibleObservations"], 6)
        self.assertFalse(summary["reservedDiagnosticUsedForTuning"])
        self.assertIn("folds 5", summary["dispersionTuning"]["basis"])
        self.assertEqual(summary["dispersionTuning"]["folds"], [5])
        self.assertEqual(summary["selectedAttemptCombo"], 0)
        self.assertEqual(summary["selectedConversionCombo"], 0)
        self.assertEqual(summary["selectedAttemptParams"]["max_iter"], 10)
        self.assertIn(summary["dispersionTuning"]["gammaShapes"]["fg2"], ("inf",))
        with self.assertRaises(ValueError):
            ms.tune_heads_on_folds(dataset, folds=(99,), grid=grid)

        candidate = ms.fit_final_candidate(
            dataset, tuning=summary, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(candidate.fitted)
        self.assertEqual(candidate.training_cutoff, "2026-04-05")
        self.assertEqual(candidate.training_diagnostics["eligibleObservations"], 8)
        self.assertEqual(candidate.attempt_hgb_params["max_iter"], 10)
        self.assertEqual(candidate.conversion_hgb_params["max_iter"], 10)
        self.assertTrue(math.isinf(candidate.gamma_shapes["fg2"]))
        self.assertTrue(math.isinf(candidate.beta_concentrations["fg2"]))
        self.assertEqual(
            candidate.source_versions.get("dispersionBasis"),
            "development_folds_5_6")
        self.assertEqual(candidate.dispersion_tuning["tuningVersion"],
                         summary["tuningVersion"])
        # Untuned final fit uses the frozen defaults explicitly.
        default_candidate = ms.fit_final_candidate(
            dataset, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(default_candidate.attempt_hgb_params["max_iter"], 200)
        self.assertEqual(
            default_candidate.source_versions.get("dispersionBasis"),
            "untuned_defaults")


class SimulationAndCandidateTest(unittest.TestCase):
    def test_simulate_draws_thousands_reproducible_identities_and_scaling(self):
        case = fixture_dataset()["cases"][0]
        exposure = exposure_fixture()
        n = 4096
        exp_a = constant_exposure(case, 20.0, n, seed=111)
        exp_b = constant_exposure(case, 40.0, n, seed=111)
        rates = np.array([0.12, 0.08, 0.07])
        probs = np.array([0.52, 0.36, 0.78])
        kwargs = dict(seed=987654321,
                      gamma_shapes={"fg2": 5.0, "fg3": 2.0, "ft": 10.0},
                      beta_concentrations={"fg2": 50.0, "fg3": 20.0, "ft": 100.0})
        sim_a1 = ms.simulate_shooting_draws(rates, probs, exp_a, **kwargs)
        sim_a2 = ms.simulate_shooting_draws(rates, probs, exp_a, **kwargs)
        fields_json = lambda sim: {key: np.asarray(value).tolist()
                                   for key, value in sim["fields"].items()}
        self.assertEqual(mr.canonical_sha256(fields_json(sim_a1)),
                         mr.canonical_sha256(fields_json(sim_a2)))
        sim_b = ms.simulate_shooting_draws(rates, probs, exp_b, **kwargs)
        other_seed = ms.simulate_shooting_draws(
            rates, probs, exp_a, **{**kwargs, "seed": 987654322})
        self.assertNotEqual(mr.canonical_sha256(fields_json(sim_a1)),
                            mr.canonical_sha256(fields_json(other_seed)))
        for sim, expected_minutes in ((sim_a1, 20.0), (sim_b, 40.0)):
            fields = sim["fields"]
            self.assertEqual(sim["drawCount"], n)
            np.testing.assert_allclose(sim["minutes"], expected_minutes)
            for field in model.COUNTS:
                values = np.asarray(fields[field])
                self.assertEqual(len(values), n)
                self.assertTrue(np.issubdtype(values.dtype, np.integer)
                                or np.all(values == np.floor(values)))
                self.assertTrue(np.all(values >= 0))
            fg2a = np.asarray(fields["fga"]) - np.asarray(fields["fg3a"])
            self.assertTrue(np.all(fg2a >= 0))
            self.assertTrue(np.all(np.asarray(fields["fg3m"]) <= np.asarray(fields["fg3a"])))
            self.assertTrue(np.all(np.asarray(fields["ftm"]) <= np.asarray(fields["fta"])))
            self.assertTrue(np.all(np.asarray(fields["fg3m"]) <= np.asarray(fields["fgm"])))
            self.assertTrue(np.all(np.asarray(fields["fgm"]) <= np.asarray(fields["fga"])))
            expected_pts = (2 * (np.asarray(fields["fgm"]) - np.asarray(fields["fg3m"]))
                            + 3 * np.asarray(fields["fg3m"]) + np.asarray(fields["ftm"]))
            np.testing.assert_array_equal(fields["pts"], expected_pts)
            self.assertTrue(np.all(np.asarray(fields["pts"])
                                   == 2 * np.asarray(fields["fgm"])
                                   + np.asarray(fields["fg3m"])
                                   + np.asarray(fields["ftm"])))
            for shot in ms.SHOT_TYPES:
                self.assertIn(shot, sim["shotTypes"])
                self.assertTrue(np.all(sim["shotTypes"][shot]["makes"]
                                       <= sim["shotTypes"][shot]["attempts"]))
        mean_a = float(np.mean(sim_a1["fields"]["fga"]))
        mean_b = float(np.mean(sim_b["fields"]["fga"]))
        self.assertGreater(mean_a, 0.0)
        self.assertAlmostEqual(mean_b / mean_a, 2.0, delta=0.12)
        expected_fga_mean = float((rates[0] + rates[1]) * 20.0)
        self.assertAlmostEqual(mean_a, expected_fga_mean,
                               delta=max(0.15, 0.1 * expected_fga_mean))
        self.assertAlmostEqual(
            float(np.mean(sim_a1["fields"]["fta"])),
            float(rates[2] * 20.0), delta=0.15)

        # Near-zero/one probabilities and finite concentrations remain stable.
        sim_extreme = ms.simulate_shooting_draws(
            np.array([1e-9, 20.0, 1e-9]),
            np.array([1e-9, 1 - 1e-9, 0.5]),
            exposure, seed=42,
            gamma_shapes={"fg2": 2.0, "fg3": 100.0, "ft": math.inf},
            beta_concentrations={"fg2": 20.0, "fg3": 20.0, "ft": math.inf})
        for field in model.COUNTS:
            values = np.asarray(sim_extreme["fields"][field])
            self.assertTrue(np.all(np.isfinite(values)))
            self.assertTrue(np.all(values >= 0))

    def test_candidate_fixture_output_contracts_override_and_rescore(self):
        dataset = fixture_dataset()
        candidate = fitted_candidate()
        exposure = exposure_fixture()
        interface = mr.validate_candidate_interface(candidate)
        self.assertTrue(interface["valid"])
        self.assertEqual(interface["candidateId"], "boosted_shooting_heads")
        self.assertEqual(interface["outputKind"], "rescoreable_box")
        case = next(c for c in dataset["cases"]
                    if c["caseId"] == exposure["caseId"])
        self.assertEqual(int(case["seed"]), int(exposure["seed"]))
        out = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        self.assertEqual(out["scenarioIds"], exposure["scenarioIds"])
        self.assertEqual(out["minutesDraws"],
                         [float(x) for x in exposure["gameMinutes"]])
        minutes = np.asarray(out["minutesDraws"])
        # Known regulation cap 40 and 5-minute overtime draws are preserved.
        self.assertEqual(float(minutes.max()), 45.0)
        regulation = np.asarray(exposure["regulationMinutes"])
        overtime = np.asarray(exposure["overtimeMinutes"])
        np.testing.assert_allclose(minutes, regulation + overtime)
        self.assertGreaterEqual(int((minutes > 40).sum()), 1)
        self.assertEqual(int((minutes > 40).sum()),
                         int((regulation + overtime > 40).sum()))
        self.assertEqual(int((overtime > 0).sum()),
                         int((minutes > regulation).sum()))
        self.assertEqual(out["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(out["coverage"]["status"], "usable")
        self.assertEqual(out["forecastBasis"], "boosted_shooting_heads_distribution")
        self.assertEqual(sorted(out["boxScoreDraws"]), sorted(model.COUNTS))
        self.assertEqual(len(out["scoreDraws"]), exposure["drawCount"])
        primary_lines = [
            {field: int(out["boxScoreDraws"][field][i]) for field in model.COUNTS}
            for i in range(exposure["drawCount"])]
        for i, line in enumerate(primary_lines):
            self.assertAlmostEqual(
                out["scoreDraws"][i], model.score(line, mr.PRIMARY_WEIGHTS),
                places=9)
            if i >= 25:
                break
        for field in ("oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff"):
            self.assertTrue(all(value == 0 for value in out["boxScoreDraws"][field]))
        self.assertIn("nonShootingFieldsNote", out["provenance"])
        self.assertEqual(
            out["provenance"]["exposure"]["scenarioIdsSha256"],
            mr.canonical_sha256(exposure["scenarioIds"]))
        self.assertIn("shared_exposure_gameMinutes",
                      out["provenance"]["minutesSource"])
        self.assertIn("deterministicStreams", out["provenance"])
        component = {
            "contractVersion": mr.COMPONENT_CONTRACT_VERSION,
            "caseId": case["caseId"], "outcomeId": case["outcomeId"],
            "playerId": case["playerId"], "gameId": case["gameId"],
            "origin": case["origin"], "scoringVersion": out["scoringVersion"],
            "scenarioIds": out["scenarioIds"],
            "boxScoreDraws": out["boxScoreDraws"],
            "provenance": out["provenance"], "seed": out["seed"],
        }
        mr.validate_component_output(
            component,
            expected_identity={key: case[key] for key in
                               ("caseId", "outcomeId", "playerId", "gameId", "origin")},
            expected_draw_count=exposure["drawCount"],
            scenario_ids=exposure["scenarioIds"], expected_seed=exposure["seed"])
        validated = mr.validate_candidate_output(
            out, case, draw_count=exposure["drawCount"],
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=exposure["seed"],
            allow_rescore=False)
        self.assertTrue(validated["valid"])
        self.assertFalse(validated["rescored"])
        self.assertTrue(validated["hasMinutesDraws"])
        # Deterministic repeated prediction and provider callable resolution.
        out_repeat = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposureProvider": lambda c: exposure})
        self.assertEqual(mr.canonical_sha256(out), mr.canonical_sha256(out_repeat))
        out_other_seed = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"] + 1,
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        self.assertNotEqual(mr.canonical_sha256(out),
                            mr.canonical_sha256(out_other_seed))
        # Realized outcome/actual minutes in the case mapping are never used.
        noisy_case = copy.deepcopy(case)
        noisy_case["outcome"] = {"minutes": 48.0, "boxScore": make_box()}
        noisy_case["actualMinutes"] = 48.0
        out_noisy = candidate.predict(
            noisy_case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        self.assertEqual(mr.canonical_sha256(out),
                         mr.canonical_sha256(out_noisy))
        # Missing/mismatched exposure is an explicit error, never invented minutes.
        with self.assertRaisesRegex(ValueError, "require a shared exposure"):
            candidate.predict(case, draw_count=exposure["drawCount"],
                              seed=exposure["seed"],
                              scoring_weights=mr.PRIMARY_WEIGHTS)
        with self.assertRaises(ValueError):
            candidate.predict(case, draw_count=exposure["drawCount"] - 1,
                              seed=exposure["seed"],
                              scoring_weights=mr.PRIMARY_WEIGHTS,
                              metadata={"exposure": exposure})
        other_case = copy.deepcopy(case)
        other_case["caseId"] = "other-case"
        with self.assertRaises(ValueError):
            candidate.predict(other_case, draw_count=exposure["drawCount"],
                              seed=exposure["seed"],
                              scoring_weights=mr.PRIMARY_WEIGHTS,
                              metadata={"exposure": exposure})

        # Alternate scoring produces a matching rescoreable output.
        alt_out = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.ALTERNATE_WEIGHTS,
            metadata={"exposure": exposure})
        self.assertEqual(alt_out["scoringVersion"], mr.ALTERNATE_SCORING_VERSION)
        alt_validated = mr.validate_candidate_output(
            alt_out, case, draw_count=exposure["drawCount"],
            scoring_weights=mr.ALTERNATE_WEIGHTS,
            expected_seed=exposure["seed"], allow_rescore=False)
        self.assertFalse(alt_validated["rescored"])
        rescored = mr.validate_candidate_output(
            out, case, draw_count=exposure["drawCount"],
            scoring_weights=mr.ALTERNATE_WEIGHTS,
            expected_seed=exposure["seed"], allow_rescore=True)
        self.assertTrue(rescored["rescored"])
        alt_lines = [
            {field: int(out["boxScoreDraws"][field][i]) for field in model.COUNTS}
            for i in range(exposure["drawCount"])]
        for i, line in enumerate(alt_lines):
            self.assertAlmostEqual(
                rescored["scoreDraws"][i],
                model.score(line, mr.ALTERNATE_WEIGHTS), places=9)
            if i >= 25:
                break

        # Official Doubtful/Out override returns zero lines even unfitted.
        override_case = next(
            c for c in dataset["cases"]
            if (c.get("knownStatus") or {}).get("category") == "out")
        unfitted = ms.ShootingHeads()
        for override_draws in (8, exposure["drawCount"]):
            zero_out = unfitted.predict(
                override_case, draw_count=override_draws,
                seed=override_case["seed"], scoring_weights=mr.PRIMARY_WEIGHTS)
            self.assertEqual(zero_out["forecastBasis"], "official_status_zero")
            self.assertTrue(zero_out["coverage"]["overrideApplied"])
            self.assertEqual(zero_out["minutesDraws"], [0.0] * override_draws)
            for field in model.COUNTS:
                self.assertEqual(zero_out["boxScoreDraws"][field],
                                 [0] * override_draws)
            self.assertEqual(zero_out["scoreDraws"], [0.0] * override_draws)
            mr.validate_candidate_output(
                zero_out, override_case, draw_count=override_draws,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(override_case["seed"]), allow_rescore=False)
        doubtful = copy.deepcopy(case)
        doubtful["knownStatus"] = {
            "reported": True, "raw": "Doubtful", "category": "doubtful",
            "override": False, "publishedAt": case["origin"],
            "provenance": "test",
        }
        doubtful["coverage"] = {**case["coverage"], "statusOverride": False}
        doubtful_out = candidate.predict(
            doubtful, draw_count=8, seed=doubtful["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(doubtful_out["forecastBasis"], "official_status_zero")
        self.assertEqual(doubtful_out["minutesDraws"], [0.0] * 8)

    def test_candidate_prediction_scales_with_sampled_exposure(self):
        dataset = fixture_dataset()
        candidate = fitted_candidate()
        exposure = exposure_fixture()
        case = next(c for c in dataset["cases"]
                    if c["caseId"] == exposure["caseId"])
        exp20 = constant_exposure(case, 20.0, 3000, seed=222)
        exp40 = constant_exposure(case, 40.0, 3000, seed=222)
        out20 = candidate.predict(
            case, draw_count=3000, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exp20})
        out40 = candidate.predict(
            case, draw_count=3000, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exp40})
        self.assertEqual(set(out20["minutesDraws"]), {20.0})
        self.assertEqual(set(out40["minutesDraws"]), {40.0})
        self.assertEqual(out20["provenance"]["ratesPerMinute"],
                         out40["provenance"]["ratesPerMinute"])
        self.assertEqual(out20["provenance"]["conversionProbabilities"],
                         out40["provenance"]["conversionProbabilities"])
        mean20 = float(np.mean(out20["boxScoreDraws"]["fga"]))
        mean40 = float(np.mean(out40["boxScoreDraws"]["fga"]))
        self.assertGreater(mean20, 0.0)
        self.assertAlmostEqual(mean40 / mean20, 2.0, delta=0.15)
        makes20 = float(np.mean(out20["boxScoreDraws"]["fgm"]))
        makes40 = float(np.mean(out40["boxScoreDraws"]["fgm"]))
        self.assertGreater(makes20, 0.0)
        self.assertAlmostEqual(makes40 / makes20, 2.0, delta=0.15)
        pts20 = float(np.mean(out20["boxScoreDraws"]["pts"]))
        pts40 = float(np.mean(out40["boxScoreDraws"]["pts"]))
        self.assertGreater(pts20, 0.0)
        self.assertAlmostEqual(pts40 / pts20, 2.0, delta=0.15)
        # No extra pace adjustment beyond sampled exposure: expected attempts =
        # rate * sampled minutes for each shot type.
        rates = out20["provenance"]["ratesPerMinute"]
        for shot in ("fg3", "ft"):
            field = "fg3a" if shot == "fg3" else "fta"
            expected20 = rates[shot] * 20.0
            observed20 = float(np.mean(out20["boxScoreDraws"][field]))
            self.assertAlmostEqual(observed20, expected20,
                                   delta=max(0.12, 0.12 * expected20))

    def test_scoring_fractional_and_bonus_thresholds(self):
        lines = [
            make_box(fg2m=19, fg2a=19, fg3m=0, fg3a=0, ftm=0, fta=0,
                     oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0),
            make_box(fg2m=20, fg2a=20, fg3m=0, fg3a=0, ftm=0, fta=0,
                     oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0),
            make_box(fg2m=25, fg2a=25, fg3m=0, fg3a=0, ftm=0, fta=0,
                     oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0),
            make_box(fg2m=0, fg2a=1, fg3m=1, fg3a=1, ftm=0, fta=0,
                     oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0),
        ]
        fields = {field: [int(line[field]) for line in lines]
                  for field in model.COUNTS}
        scores = ms.score_box_fields(fields, mr.PRIMARY_WEIGHTS)
        expected_primary = [model.score(line, mr.PRIMARY_WEIGHTS) for line in lines]
        self.assertEqual(scores, expected_primary)
        self.assertAlmostEqual(scores[0], 21.85, places=6)
        self.assertAlmostEqual(scores[1], 25.50, places=6)
        self.assertAlmostEqual(scores[2], 36.25, places=6)
        self.assertGreater(scores[1] - scores[0], 2.5)
        self.assertGreater(scores[2] - scores[1], 5.0)
        # 3 pts * 0.5 + 1 tpm * 0.4 + 2 fga * 0.15 + 1 fgmi * -0.2 = 2.0.
        self.assertAlmostEqual(scores[3], 2.0, places=6)
        # Bonus threshold events are strict >= thresholds in the shared scorer.
        events_39 = model.events(lines[0])
        events_40 = model.events(lines[1])
        events_50 = model.events(lines[2])
        self.assertEqual(events_39["bonus_pt_40p"], 0)
        self.assertEqual(events_40["bonus_pt_40p"], 1)
        self.assertEqual(events_40["bonus_pt_50p"], 0)
        self.assertEqual(events_50["bonus_pt_50p"], 1)
        alt_scores = ms.score_box_fields(fields, mr.ALTERNATE_WEIGHTS)
        self.assertEqual(alt_scores, [model.score(line, mr.ALTERNATE_WEIGHTS)
                                      for line in lines])

    def test_baseline_matrices_and_evaluation_bootstrap_structure(self):
        rows = [
            {"ew_minutes": 30.0, "ew_fga2_total": 6.0, "ew_fga3_total": 0.0,
             "ew_fta_total": 0.0, "quarter_q4_fga_per_min": 0.4,
             "quarter_games_available": 4.0, "ew_fg2_pct": 0.5,
             "ew_fga2_total": 6.0, "hist_fg2_pct_l8": 0.4,
             "hist_attempts_fga2_l8": 10.0},
            {"ew_minutes": 10.0, "ew_fga2_total": 2.0, "ew_fga3_total": 0.0,
             "ew_fta_total": 0.0, "quarter_q4_fga_per_min": 0.2,
             "quarter_games_available": 0.0, "ew_fg2_pct": 0.5,
             "hist_fg2_pct_l8": 0.4, "hist_attempts_fga2_l8": 10.0},
            {"ew_minutes": 30.0, "ew_fga2_total": 0.0, "ew_fga3_total": 0.0,
             "ew_fta_total": 0.0, "quarter_q4_fga_per_min": 0.0,
             "quarter_games_available": 0.0, "ew_fg2_pct": 0.5,
             "hist_fg2_pct_l8": 0.4, "hist_attempts_fga2_l8": 10.0},
        ]
        X, columns = x_from_feature_dicts(rows)
        pooled_rates = {"fg2": 0.15, "fg3": 0.08, "ft": 0.07}
        pooled_conv = {"fg2": 0.5, "fg3": 0.36, "ft": 0.78}
        pooled = ms.baseline_rate_matrix(X, columns, pooled_rates, "pooled_prior")
        np.testing.assert_allclose(pooled[:, 0], [0.15, 0.15, 0.15])
        ew = ms.baseline_rate_matrix(X, columns, pooled_rates, "full_game_ew")
        self.assertAlmostEqual(ew[0, 0], (0.2 * 30 + 0.15 * 30) / 60.0)
        self.assertAlmostEqual(ew[1, 0], (0.2 * 10 + 0.15 * 30) / 40.0)
        self.assertAlmostEqual(ew[2, 0], (0.0 * 30 + 0.15 * 30) / 60.0)
        recent = ms.baseline_rate_matrix(
            X, columns, pooled_rates, "full_game_recent_l8")
        self.assertTrue(np.all(np.isfinite(recent)))
        quarter = ms.baseline_rate_matrix(
            X, columns, pooled_rates, "quarter_q4_usage")
        self.assertGreater(quarter[0, 0], ew[0, 0])
        self.assertAlmostEqual(quarter[0, 0], ew[0, 0] * 1.5, places=6)
        self.assertAlmostEqual(quarter[0, 1], ew[0, 1] * 1.5, places=6)
        self.assertAlmostEqual(quarter[1, 0], ew[1, 0], places=6)
        self.assertAlmostEqual(quarter[2, 0], ew[2, 0], places=6)
        conv_ew = ms.baseline_conversion_matrix(
            X, columns, pooled_conv, "full_game_ew")
        conv_recent = ms.baseline_conversion_matrix(
            X, columns, pooled_conv, "full_game_recent_l8")
        self.assertLess(conv_recent[0, 0], conv_ew[0, 0])
        np.testing.assert_allclose(
            ms.baseline_conversion_matrix(X, columns, pooled_conv, "pooled_prior"),
            np.tile([0.5, 0.36, 0.78], (3, 1)))

        evaluation = ms.evaluate_shooting_candidate(
            fitted_candidate(), fixture_dataset(),
            splits=("fixture_validation",), bootstrap_replicates=10)
        split = evaluation["splits"]["fixture_validation"]
        self.assertEqual(split["eligibleObservations"], 11)
        # Four fixture outcomes have eligible played appearances; outcome 900004
        # has three unplayed DNP rows and no played row in the fixture dataset.
        self.assertEqual(split["distinctOutcomes"], 4)
        result = split["evaluation"]
        self.assertIn("candidate", result)
        self.assertEqual(sorted(result["baselines"]), sorted(ms.BASELINE_KINDS))
        self.assertEqual(sorted(result["baselineComparison"]),
                         sorted(ms.BASELINE_KINDS))
        self.assertIsNotNone(result["candidate"]["count"]["pooled"]["poissonLogScore"])
        self.assertIsNotNone(
            result["candidate"]["conversion"]["pooled"]["binomialLogScore"])
        for kind in ms.BASELINE_KINDS:
            comparison = result["baselineComparison"][kind]
            boot = comparison["pairedBlockBootstrap"]
            self.assertIn("weekBlockBootstrap", boot)
            self.assertIn("dateBootstrap", boot)
            self.assertIn("fg2_count_poissonLogScore",
                          boot["weekBlockBootstrap"]["metrics"])
            self.assertIn("fg2_conversion_binomialLogScore",
                          boot["weekBlockBootstrap"]["metrics"])
            self.assertEqual(boot["weekBlockBootstrap"]["replicates"], 10)
            point = comparison["pointDifferencesCandidateMinusBaseline"]
            for shot in ms.SHOT_TYPES:
                cand = result["candidate"]["count"]["byShot"][shot]["poissonLogScore"]
                base = result["baselines"][kind]["count"]["byShot"][shot]["poissonLogScore"]
                if cand is not None and base is not None:
                    self.assertAlmostEqual(
                        point[shot]["countPoissonLogScoreDiff"], cand - base,
                        places=10)
            # Bootstrap observed weighted differences equal the point
            # differences for counts and positive-attempt conversions.
            for block_key in ("weekBlockBootstrap", "dateBootstrap"):
                metrics = boot[block_key]["metrics"]
                for shot in ms.SHOT_TYPES:
                    pairs = [
                        (f"{shot}_count_poissonLogScore",
                         point[shot]["countPoissonLogScoreDiff"]),
                        (f"{shot}_count_gammaPoissonLogScore",
                         point[shot]["countGammaPoissonLogScoreDiff"]),
                        (f"{shot}_conversion_binomialLogScore",
                         point[shot]["conversionBinomialLogScoreDiff"]),
                        (f"{shot}_conversion_betaBinomialLogScore",
                         point[shot]["conversionBetaBinomialLogScoreDiff"]),
                    ]
                    for metric_key, point_diff in pairs:
                        if point_diff is not None and metric_key in metrics:
                            self.assertAlmostEqual(
                                metrics[metric_key]["observed"], point_diff,
                                places=9)
                for metric_key, diff_key in (
                        ("pooled_count_poissonLogScore",
                         "countPoissonLogScoreDiff"),
                        ("pooled_count_gammaPoissonLogScore",
                         "countGammaPoissonLogScoreDiff"),
                        ("pooled_conversion_binomialLogScore",
                         "conversionBinomialLogScoreDiff"),
                        ("pooled_conversion_betaBinomialLogScore",
                         "conversionBetaBinomialLogScoreDiff")):
                    point_diff = point["pooled"][diff_key]
                    if point_diff is not None and metric_key in metrics:
                        self.assertAlmostEqual(
                            metrics[metric_key]["observed"], point_diff,
                            places=9)

    def test_a01c_origin_guard_artifact_placeholder_legacy_and_correction(self):
        dataset = fixture_dataset()
        exposure = exposure_fixture()
        candidate = fitted_candidate()
        case = next(c for c in dataset["cases"]
                    if c["caseId"] == exposure["caseId"])
        usable = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        self.assertNotEqual(usable["coverage"]["status"], "excluded")
        stale = copy.deepcopy(case)
        stale["origin"] = "2027-01-12T12:00:00+00:00"
        stale["informationCutoff"] = stale["origin"]
        stale["caseId"] = replay.case_id(
            stale["origin"], stale["targetDate"], stale["playerId"],
            stale["gameId"])
        stale_exposure = copy.deepcopy(exposure)
        stale_exposure["origin"] = stale["origin"]
        stale_exposure["caseId"] = stale["caseId"]
        stale_exposure["scenarioIds"] = [
            item.replace(case["caseId"], stale["caseId"])
            for item in stale_exposure["scenarioIds"]]
        excluded = candidate.predict(
            stale, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": stale_exposure})
        self.assertTrue(excluded["excluded"])
        self.assertEqual(excluded["coverage"]["status"], "excluded")
        self.assertEqual(excluded["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertNotIn("scoreDraws", excluded)
        self.assertNotIn("boxScoreDraws", excluded)
        self.assertNotIn("minutesDraws", excluded)
        validation = mr.validate_candidate_output(
            excluded, stale, draw_count=exposure["drawCount"],
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=exposure["seed"],
            allow_rescore=False)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["excluded"])
        self.assertEqual(validation["excludedReason"],
                         "fit_cutoff_not_before_origin")
        with tempfile.TemporaryDirectory(prefix="p2-t5-a01c-") as tmp:
            path = Path(tmp) / "shooting"
            candidate.save(path)
            loaded = ms.ShootingHeads.load(
                path, origin=case["origin"], target_date=case["targetDate"])
            self.assertEqual(loaded.fit_manifest["fitInformationCutoff"],
                             "2027-01-12")
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                ms.ShootingHeads.load(
                    path, origin=stale["origin"],
                    target_date=stale["targetDate"])
            placeholder = Path(tmp) / "placeholder"
            mr.save_artifact(
                placeholder, {"mock": True}, candidate_id=ms.CANDIDATE_ID,
                candidate_version=ms.CANDIDATE_VERSION,
                training_cutoff="unspecified",
                feature_version=mf.FEATURE_VERSION)
            with self.assertRaises(mr.ConsumerEvidenceError) as context:
                ms.ShootingHeads.load(placeholder)
            self.assertEqual(context.exception.reason, "placeholder_artifact")
            legacy = Path(tmp) / "legacy"
            shutil.copytree(path, legacy)
            manifest_path = legacy / "artifact_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "legacy artifact"):
                ms.ShootingHeads.load(legacy)
        # Later outcome corrections leave earlier fit labels/predictions intact.
        before = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        mutated = {oid: copy.deepcopy(outcome)
                   for oid, outcome in dataset["outcomes"].items()}
        for outcome in mutated.values():
            if isinstance(outcome.get("boxScore"), dict):
                outcome["boxScore"]["pts"] = 88
                outcome["minutes"] = 44.0
        after = candidate.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        self.assertEqual(before["scoreDraws"], after["scoreDraws"])
        self.assertEqual(before["boxScoreDraws"], after["boxScoreDraws"])
        self.assertEqual(before["fitManifest"], after["fitManifest"])
        self.assertEqual(candidate.fit_manifest["trainingOutcomeIds"],
                         sorted(candidate.fit_manifest["trainingOutcomeIds"]))
        self.assertNotIn(case["outcomeId"],
                         candidate.fit_manifest["trainingOutcomeIds"])

    def test_artifact_roundtrip_fallback_artifact_and_tamper_detection(self):
        dataset = fixture_dataset()
        exposure = exposure_fixture()
        candidate = fitted_candidate()
        case = next(c for c in dataset["cases"]
                    if c["caseId"] == exposure["caseId"])
        expected_hash = mr.canonical_sha256(candidate.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure}))
        with tempfile.TemporaryDirectory(prefix="p2-t5-artifact-") as tmp:
            path = Path(tmp) / "artifact"
            manifest = candidate.save(path)
            self.assertEqual(sorted(manifest["files"]),
                             ["models.pkl", "payload.json"])
            for name, digest in manifest["files"].items():
                self.assertEqual(
                    hashlib.sha256((path / name).read_bytes()).hexdigest(),
                    digest)
            unsigned = {k: v for k, v in manifest.items()
                        if k != "manifestSha256"}
            self.assertEqual(manifest["manifestSha256"],
                             mr.canonical_sha256(unsigned))
            payload = json.loads((path / "payload.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["modelsFile"], "models.pkl")
            self.assertEqual(payload["modelsSha256"],
                             manifest["files"]["models.pkl"])
            self.assertEqual(payload["dispersionBasis"],
                             "development_predictions_only")
            self.assertEqual(payload["attemptHeads"]["fg2"]["modelKey"],
                             "attempt_fg2")
            self.assertEqual(payload["conversionHeads"]["fg3"]["modelKey"],
                             "conversion_fg3")
            self.assertEqual(payload["candidateId"], "boosted_shooting_heads")
            self.assertEqual(payload["featureColumns"],
                             list(mf.FEATURE_COLUMNS))
            before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns,
                               hashlib.sha256(p.read_bytes()).hexdigest())
                      for p in path.iterdir()}
            loaded_manifest = mr.load_artifact(path, read_only=True)
            self.assertEqual(loaded_manifest["manifest"], manifest)
            loaded = ms.ShootingHeads.load(path)
            self.assertTrue(loaded.fitted)
            self.assertEqual(loaded.training_cutoff, candidate.training_cutoff)
            out = loaded.predict(
                case, draw_count=exposure["drawCount"], seed=exposure["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS,
                metadata={"exposure": exposure})
            self.assertEqual(mr.canonical_sha256(out), expected_hash)
            after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns,
                              hashlib.sha256(p.read_bytes()).hexdigest())
                     for p in path.iterdir()}
            self.assertEqual(before, after)

            # Tampering any hashed file is rejected.
            tampered = Path(tmp) / "tampered_models"
            shutil.copytree(path, tampered)
            with (tampered / "models.pkl").open("ab") as handle:
                handle.write(b"x")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                ms.ShootingHeads.load(tampered)
            tampered_payload = Path(tmp) / "tampered_payload"
            shutil.copytree(path, tampered_payload)
            payload_file = tampered_payload / "payload.json"
            payload_file.write_text(payload_file.read_text(encoding="utf-8") + " ",
                                    encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                mr.load_artifact(tampered_payload)
            tampered_manifest = Path(tmp) / "tampered_manifest"
            shutil.copytree(path, tampered_manifest)
            manifest_file = tampered_manifest / "artifact_manifest.json"
            manifest_json = json.loads(manifest_file.read_text(encoding="utf-8"))
            manifest_json["files"]["models.pkl"] = "0" * 64
            manifest_file.write_text(json.dumps(manifest_json), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                mr.load_artifact(tampered_manifest)

        # Empty training uses explicit fallback heads and roundtrips.
        fallback_candidate = ms.ShootingHeads().fit(
            [], {}, training_cutoff="2027-01-12")
        self.assertTrue(all(fallback_candidate.attempt_heads[s]["fallback"]
                            for s in ms.SHOT_TYPES))
        self.assertTrue(all(fallback_candidate.conversion_heads[s]["fallback"]
                            for s in ms.SHOT_TYPES))
        with tempfile.TemporaryDirectory(prefix="p2-t5-fallback-artifact-") as tmp:
            path = Path(tmp) / "artifact"
            fallback_candidate.save(path)
            loaded = ms.ShootingHeads.load(path)
            self.assertTrue(all(loaded.attempt_heads[s]["model"] is None
                                for s in ms.SHOT_TYPES))
            fallback_case = copy.deepcopy(case)
            fallback_case["features"] = [0.0] * len(mf.FEATURE_COLUMNS)
            exp = mr.build_deterministic_exposure_fixture(
                fallback_case, draw_count=8)
            out = loaded.predict(
                fallback_case, draw_count=8, seed=int(fallback_case["seed"]),
                scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exp})
            self.assertEqual(out["coverage"]["status"], "fallback")
            self.assertEqual(out["forecastBasis"],
                             "boosted_shooting_heads_fallback")
            # All-zero feature rows have zero rate36, which is smoothed 50/50
            # with the static positive prior (30 prior minutes vs 30 fallback
            # weight minutes), so the fallback rate is half the static prior.
            for shot in ms.SHOT_TYPES:
                expected_rate = (
                    ms.STATIC_ATTEMPT_FALLBACK_RATE[shot]
                    * ms.EXISTING_RATE_PRIOR_MINUTES
                    / (ms.EXISTING_RATE_PRIOR_MINUTES + 30.0))
                self.assertAlmostEqual(
                    out["provenance"]["ratesPerMinute"][shot], expected_rate,
                    places=8)
            mr.validate_candidate_output(
                out, fallback_case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(fallback_case["seed"]), allow_rescore=False)

    def test_fixture_generation_determinism_and_cli_lazy_integration(self):
        dataset = fixture_dataset()
        candidate = fitted_candidate()
        exposure = exposure_fixture()
        out1 = ms.generate_fixture_output(
            candidate, dataset, exposure["caseId"], exposure,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        out2 = ms.generate_fixture_output(
            candidate, dataset, exposure["caseId"], exposure,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(mr.canonical_sha256(out1),
                         mr.canonical_sha256(out2))
        self.assertEqual(out1["scenarioIds"], exposure["scenarioIds"])
        self.assertEqual(out1["minutesDraws"],
                         [float(x) for x in exposure["gameMinutes"]])
        case = next(c for c in dataset["cases"]
                    if c["caseId"] == exposure["caseId"])
        mr.validate_candidate_output(
            out1, case, draw_count=exposure["drawCount"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(exposure["seed"]), allow_rescore=False)

        # Lazy top-level imports remain unchanged for default paths.
        package_dir = Path(__file__).resolve().parent
        main_source = (package_dir / "__main__.py").read_text()
        self.assertNotIn("\nfrom . import ml_replay", main_source)
        self.assertNotIn("\nfrom . import ml_shooting", main_source)
        self.assertGreaterEqual(main_source.count("from . import ml_replay"), 1)
        replay_source = (package_dir / "ml_replay.py").read_text()
        self.assertIn("from . import ml_shooting", replay_source)
        self.assertNotIn("\nfrom . import ml_shooting", replay_source)
        lazy = subprocess.run(
            [sys.executable, "-c",
             "import sys; from fantasy_projections import model, form, replay_origin; "
             "assert 'fantasy_projections.ml_replay' not in sys.modules; "
             "assert 'fantasy_projections.ml_shooting' not in sys.modules; "
             "print('lazy')"],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True, text=True, timeout=120)
        self.assertEqual(lazy.returncode, 0, lazy.stderr)
        self.assertEqual(lazy.stdout.strip(), "lazy")

        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        help_result = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml", "--help"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("shooting-tune", "shooting-fit", "shooting-evaluate",
                        "shooting-fixture"):
            self.assertIn(command, help_result.stdout)
        with tempfile.TemporaryDirectory(prefix="p2-t5-cli-") as tmp:
            artifact = Path(tmp) / "artifact"
            candidate.save(artifact)
            out_path = Path(tmp) / "fixture_output.json"
            summary_path = Path(tmp) / "fixture_summary.json"
            result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "shooting-fixture", "--input", str(FIXTURE_DATASET),
                 "--artifact", str(artifact), "--case-id", exposure["caseId"],
                 "--exposure", str(EXPOSURE_FIXTURE_PATH),
                 "--scoring", "primary", "--output", str(out_path),
                 "--summary-output", str(summary_path)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=240)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            self.assertEqual(summary["scenarioCount"], 320)
            self.assertTrue(summary["minutesEqualsExposureGameMinutes"])
            self.assertEqual(summary["outputCanonicalSha256"],
                             mr.canonical_sha256(out1))
            self.assertEqual(json.loads(summary_path.read_text())["caseId"],
                             exposure["caseId"])
            cli_output = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(mr.canonical_sha256(cli_output),
                             mr.canonical_sha256(out1))

            eval_out = Path(tmp) / "evaluation.json"
            eval_result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "shooting-evaluate", "--input", str(FIXTURE_DATASET),
                 "--artifact", str(artifact), "--splits", "fixture_validation",
                 "--bootstrap-replicates", "5", "--scoring", "primary",
                 "--output", str(eval_out)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=240)
            self.assertEqual(eval_result.returncode, 0, eval_result.stderr)
            eval_summary = json.loads(eval_result.stdout)
            self.assertIn("fixture_validation", eval_summary["splits"])
            payload_eval = json.loads(eval_out.read_text(encoding="utf-8"))
            self.assertEqual(
                payload_eval["splits"]["fixture_validation"]["eligibleObservations"],
                11)

    def test_cli_dispatch_branches_and_fit_cli_on_tiny_dataset(self):
        # Exercise shooting-fit CLI end-to-end on a tiny compressed dataset.
        specs = []
        for k in range(8):
            day = (date(2026, 4, 1) + timedelta(days=k % 4)).isoformat()
            specs.append((day, f"tp{k}", f"tg{k}", k, "training"))
        for k in range(6):
            day = (date(2026, 10, 3) + timedelta(days=k % 3)).isoformat()
            specs.append((day, f"ep{k}", f"eg{k}", 50 + k, "development"))
        cases, outcomes = [], {}
        zeros = [0.0] * len(mf.FEATURE_COLUMNS)
        for day, pid, game, index, split in specs:
            case = make_case(day, pid, game, split=split, weight=1.0,
                             seed=5000 + index, features=zeros)
            cases.append(case)
            outcomes[case["outcomeId"]] = make_outcome(
                day, pid, game, minutes=22.0 + index % 5,
                line=varied_box(index))
        with tempfile.TemporaryDirectory(prefix="p2-t5-fit-cli-") as tmp:
            tmp_path = Path(tmp)
            dataset_dir = tmp_path / "dataset"
            mf.write_feature_dataset(dataset_dir, cases, outcomes)
            artifact = tmp_path / "artifact"
            fit_output = tmp_path / "fit.json"
            result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "shooting-fit", "--input", str(dataset_dir),
                 "--artifact", str(artifact), "--output", str(fit_output),
                 "--scoring", "primary"],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT),
                     "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"},
                capture_output=True, text=True, timeout=240)
            self.assertEqual(result.returncode, 0, result.stderr)
            fit_summary = json.loads(result.stdout)
            self.assertEqual(fit_summary["candidateId"],
                             "boosted_shooting_heads")
            self.assertEqual(fit_summary["trainingCutoff"], "2026-04-04")
            self.assertIn("models.pkl", fit_summary["files"])
            loaded = ms.ShootingHeads.load(artifact)
            self.assertTrue(loaded.fitted)
            self.assertEqual(fit_summary["trainingDiagnostics"]["eligibleObservations"], 8)
            # Evaluation CLI on this tiny dataset also works.
            eval_out = tmp_path / "eval.json"
            eval_result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "shooting-evaluate", "--input", str(dataset_dir),
                 "--artifact", str(artifact), "--splits", "development",
                 "--bootstrap-replicates", "5", "--output", str(eval_out)],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT),
                     "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"},
                capture_output=True, text=True, timeout=240)
            self.assertEqual(eval_result.returncode, 0, eval_result.stderr)
            self.assertEqual(
                json.loads(eval_out.read_text())["splits"]["development"]["eligibleObservations"],
                6)

        # Mock the expensive tuning call to test the CLI tuning output branch.
        with tempfile.TemporaryDirectory(prefix="p2-t5-tune-cli-") as tmp:
            tmp_path = Path(tmp)
            dataset_dir = tmp_path / "dataset"
            mf.write_feature_dataset(dataset_dir, cases, outcomes)
            fake_summary = {
                "tuningVersion": "test-tuning",
                "folds": [5],
                "selectedAttemptCombo": 0,
                "selectedAttemptParams": dict(FAST_PARAMS),
                "selectedAttemptPooledPoissonLogScore": -1.0,
                "selectedConversionCombo": 0,
                "selectedConversionParams": dict(FAST_PARAMS),
                "selectedConversionPooledBinomialLogScore": -0.5,
                "reservedDiagnosticUsedForTuning": False,
                "dispersionTuning": {
                    "gammaShapes": {"fg2": "inf", "fg3": "inf", "ft": "inf"},
                    "gammaShapeByRole": {"fg2": {}, "fg3": {}, "ft": {}},
                    "betaConcentrations": {"fg2": "inf", "fg3": "inf", "ft": "inf"},
                    "betaConcentrationByRole": {"fg2": {}, "fg3": {}, "ft": {}},
                },
            }
            output_path = tmp_path / "tuning.json"
            options = SimpleNamespace(
                ml_action="shooting-tune", input=dataset_dir, folds=[5],
                scoring="primary", output=output_path)
            with mock.patch.object(ms, "tune_heads_on_folds",
                                   return_value=fake_summary) as patched:
                result = ms.cli_command(options)
            self.assertTrue(patched.called)
            self.assertEqual(result["mlAction"], "shooting-tune")
            self.assertEqual(result["tuningVersion"], "test-tuning")
            self.assertEqual(result["folds"], [5])
            self.assertTrue(output_path.exists())
            with self.assertRaises(ValueError):
                ms.cli_command(SimpleNamespace(ml_action="unknown",
                                               scoring="primary"))

    def test_run_replay_integration_with_shared_adapter(self):
        train_specs = [
            ((date(2026, 4, 1) + timedelta(days=k % 4)).isoformat(),
             f"tp{k}", f"tg{k}", k)
            for k in range(8)]
        eval_specs = [
            ("2026-10-05", "evalp", "evalg", 40, False),
            ("2026-10-06", "overp", "overg", 41, True),
        ]
        cases, outcomes = [], {}
        zeros = [0.0] * len(mf.FEATURE_COLUMNS)
        for day, pid, game, index in train_specs:
            case = make_case(day, pid, game, split="training", weight=1.0,
                             seed=8000 + index, features=zeros)
            cases.append(case)
            outcomes[case["outcomeId"]] = make_outcome(
                day, pid, game, minutes=20.0 + index % 6,
                line=varied_box(index))
        exposure_map = {}
        for day, pid, game, index, override in eval_specs:
            case = make_case(day, pid, game, split="fixture_validation",
                             weight=1.0, override=override,
                             seed=9000 + index, features=zeros)
            cases.append(case)
            outcomes[case["outcomeId"]] = make_outcome(
                day, pid, game, minutes=26.0, line=varied_box(index))
            if not override:
                exposure_map[case["caseId"]] = mr.build_deterministic_exposure_fixture(
                    case, draw_count=48)
        candidate = ms.ShootingHeads(hgb_params=FAST_PARAMS)
        replay_result = mr.run_replay(
            candidate, cases=cases, outcomes=outcomes,
            evaluation_split="fixture_validation", training_split="training",
            draw_count=48, scoring_weights=mr.PRIMARY_WEIGHTS, fit=True,
            metadata={"caseExposures": exposure_map},
            bootstrap_replicates=10)
        self.assertEqual(replay_result["candidateId"], "boosted_shooting_heads")
        self.assertEqual(replay_result["evaluationMode"], "declared_split")
        counts = replay_result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 2)
        self.assertEqual(counts["statusOverrideCases"], 1)
        self.assertEqual(counts["usablePredictionCases"], 2)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        self.assertEqual(counts["scoredPlayedCases"], 2)
        self.assertEqual(replay_result["excludedReasons"], {})
        self.assertEqual(replay_result["rawStorage"]["mode"], "none_summary_only")
        self.assertIn("pooledScored", replay_result["metrics"])


if __name__ == "__main__":
    unittest.main()
