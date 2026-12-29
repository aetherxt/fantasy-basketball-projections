"""Regression tests for ml counts."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from . import ml_components_a09d as a09d
from . import ml_counts as mc
from . import ml_counts_oof as mo
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import opportunity_denominator as od
from . import replay_origin as replay


# Ml counts

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "part2_task1"
_FIXTURE_TMP = tempfile.TemporaryDirectory(prefix="p2-t6-fixture-")
FIXTURE_DATASET = Path(_FIXTURE_TMP.name) / "fixture_primary"
mf.write_fixture_dataset_dir(
    FIXTURE_DATASET, mf.load_fixture_package(FIXTURE_DIR / "feature_fixture.json"))
EXPOSURE_FIXTURE_PATH = FIXTURE_DIR / "exposure_fixture.json"

_FIXTURE_CACHE = {}


def fixture_dataset():
    if "data" not in _FIXTURE_CACHE:
        _FIXTURE_CACHE["data"] = mf.read_feature_dataset(FIXTURE_DATASET)
    return _FIXTURE_CACHE["data"]


def shared_exposure_payload():
    return json.loads(EXPOSURE_FIXTURE_PATH.read_text(encoding="utf-8"))


def feature_vector(overrides=None):
    values = [None] * len(mf.FEATURE_COLUMNS)
    base = {
        "hmm_predictive_p50": 26.0,
        "hmm_predictive_p10": 20.0,
        "hmm_predictive_p90": 34.0,
        "ew_minutes_mean": 25.0,
        "hist_minutes_mean_l8": 25.0,
        "hist_minutes_mean_l20": 24.0,
        "quarter_ot_game_rate": 0.06,
    }
    if overrides:
        base.update(overrides)
    for name, value in base.items():
        if value is not None:
            values[mf.FEATURE_INDEX[name]] = float(value)
    return values


def make_case(day="2026-01-10", *, player="P1", game="G1", split="training",
              features=None, coverage=None, strata=None, seed=1234,
              case_weight=1.0, league="fixture-league-primary",
              target_date=None, origin=None, case_id=None, outcome_id=None):
    target_date = target_date or day
    origin = origin or (
        (date.fromisoformat(target_date) - timedelta(days=1)).isoformat()
        + "T12:00:00+00:00")
    case_id = case_id or f"{origin}|{target_date}|{player}|{game}"
    outcome_id = outcome_id or f"{target_date}|{game}|{player}"
    cov = {
        "status": "usable",
        "reasons": [],
        "usableForPlayedModeling": True,
        "statusOverride": False,
        "forecastBasisOnOverride": None,
    }
    if coverage:
        cov.update(coverage)
    st = {
        "roleBucket": "starter",
        "historyBucket": "established_20_plus",
        "leadBucket": "lead_0_48h",
    }
    if strata:
        st.update(strata)
    return {
        "recordType": "preGameCase",
        "caseContractVersion": mf.CONTRACT_VERSION,
        "caseId": case_id,
        "outcomeId": outcome_id,
        "league": league,
        "season": "2026",
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "featureColumnsVersion": mf.FEATURE_VERSION,
        "origin": origin,
        "informationCutoff": origin,
        "knownDateBound": origin[:10],
        "targetDate": target_date,
        "forecastLeadHours": 24.0,
        "leadBucket": st["leadBucket"],
        "gameId": game,
        "playerId": player,
        "team": "1610612738",
        "opponent": "1610612747",
        "homeAway": "home",
        "caseWeight": float(case_weight),
        "outcomeWeight": 1.0,
        "seed": int(seed),
        "split": split,
        "features": feature_vector() if features is None else features,
        "featureVectorLength": len(mf.FEATURE_COLUMNS),
        "coverage": cov,
        "knownStatus": {
            "reported": False, "raw": None, "category": None,
            "override": False, "publishedAt": None,
            "provenance": "unavailable_no_report",
        },
        "strata": st,
        "targetScheduledTipoff": f"{target_date}T19:00:00Z",
        "sourceVersions": {
            "featureVersion": mf.FEATURE_VERSION,
            "caseContractVersion": mf.CONTRACT_VERSION,
        },
    }


def make_outcome(day="2026-01-10", *, player="P1", game="G1", minutes=26.0,
                 counts=None, played=True, opportunity=None,
                 opportunity_verified=None, outcome_id=None):
    base = {
        "pts": 12, "fgm": 5, "fga": 10, "fg3m": 1, "fg3a": 3,
        "ftm": 1, "fta": 2, "oreb": 1, "dreb": 4, "ast": 3,
        "stl": 1, "blk": 1, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
    }
    if counts:
        base.update(counts)
    outcome = {
        "recordType": "outcome",
        "outcomeId": outcome_id or f"{day}|{game}|{player}",
        "gameId": game,
        "playerId": player,
        "targetDate": day,
        "league": "fixture-league-primary",
        "status": "played" if played else "dnp",
        "playedVerified": bool(played),
        "positiveMinutes": bool(played),
        "minutes": float(minutes) if played else None,
        "boxScore": base if played else None,
        "disciplineVerified": True,
    }
    if opportunity is not None:
        outcome["opportunityExposure"] = dict(opportunity)
    if opportunity_verified is not None:
        outcome["opportunityVerified"] = opportunity_verified
    return outcome


def future_case(case, *, day="2026-01-10", player=None, game=None):
    new = copy.deepcopy(case)
    target_day = str(day)[:10]
    origin = ((date.fromisoformat(target_day) - timedelta(days=1)).isoformat()
              + "T12:00:00+00:00")
    player = player or (str(case.get("playerId")) + "F")
    game = game or (str(case.get("gameId")) + "F")
    new.update({
        "targetDate": target_day,
        "origin": origin,
        "informationCutoff": origin,
        "knownDateBound": origin[:10],
        "caseId": f"{origin}|{target_day}|{player}|{game}",
        "outcomeId": f"{target_day}|{game}|{player}",
        "gameId": game,
        "playerId": player,
        "split": "development",
    })
    return new


def synthetic_training_set(count=10, *, all_zero_stat=None, opportunity=False,
                           large_counts=False):
    cases = []
    outcomes = {}
    roles = ("starter", "bench")
    histories = ("established_20_plus", "developing_5_19")
    for index in range(count):
        day = (date(2025, 11, 1) + timedelta(days=index * 2)).isoformat()
        player = f"P{index + 1}"
        game = f"G{index + 1}"
        role = roles[index % 2]
        history = histories[index % 2]
        case = make_case(
            day, player=player, game=game, split="training",
            seed=1000 + index,
            features=feature_vector({
                "hmm_predictive_p50": 30.0 if role == "starter" else 16.0,
                "hmm_predictive_p10": 24.0 if role == "starter" else 10.0,
                "hmm_predictive_p90": 36.0 if role == "starter" else 24.0,
                "ew_minutes_mean": 30.0 if role == "starter" else 16.0,
                "opp_live_ball_turnovers_committed_per100": 14.0 + index % 4,
                "opp_near_rim_fga_per100": 22.0 + index % 5,
            }),
            strata={"roleBucket": role, "historyBucket": history,
                    "leadBucket": "lead_0_48h" if index % 2 else "lead_48_120h"},
        )
        minutes = 30.0 + index % 5 if role == "starter" else 15.0 + index % 4
        count_values = {
            "oreb": (1 + index % 3) if role == "starter" else (index % 2),
            "dreb": (4 + index % 4) if role == "starter" else (2 + index % 3),
            "ast": (4 + index % 5) if role == "starter" else (1 + index % 3),
            "stl": 1 if index % 3 else 0,
            "blk": 1 if index % 2 else 0,
            "tov": 1 + index % 4,
        }
        if large_counts:
            count_values = {
                "oreb": 10 + index, "dreb": 80 + 5 * index,
                "ast": 150 + 7 * index, "stl": 25 + index,
                "blk": 30 + index, "tov": 55 + index,
            }
        if all_zero_stat:
            count_values[all_zero_stat] = 0
        outcome = make_outcome(
            day, player=player, game=game, minutes=minutes,
            counts=count_values)
        outcome["team"] = "1610612738"
        outcome["opponent"] = "1610612747"
        if opportunity:
            opp = {
                "reboundChances": float(
                    count_values["oreb"] + count_values["dreb"] + 2 +
                    index % 4),
                "potentialAssists": float(
                    count_values["ast"] + 3 + index % 5),
                "opponentLiveBallTurnovers": float(
                    count_values["stl"] + 2 + index % 3),
                "opponentNearRimFga": float(
                    count_values["blk"] + 4 + index % 4),
            }
            observed = ((date.fromisoformat(day) + timedelta(days=1)).isoformat()
                        + "T06:00:00+00:00")
            outcome["opportunityEvidence"] = od.build_opportunity_record(
                opp,
                source_id="synthetic_fixture_only_not_real_task6",
                source_revision_id=f"synthetic-opp:{game}:{player}:rev1",
                observed_at=observed, game_id=game, player_id=player,
                target_date=day, team_id=outcome["team"],
                opponent_team_id=outcome["opponent"], units="game_count",
                evidence_kind="synthetic_fixture", synthetic_only=True,
                not_real_evidence=True, fixture_only=True,
                diagnostic_only=True)
            outcome["opportunityVerified"] = True
            outcome["opportunityAvailableFrom"] = observed
        outcomes[case["outcomeId"]] = outcome
        cases.append(case)
    return cases, outcomes


def fit_small(cases=None, outcomes=None, **kwargs):
    if cases is None:
        cases, outcomes = synthetic_training_set()
    model = mc.fit_count_model(
        cases, outcomes,
        hgb_params=kwargs.pop("hgb_params", {"max_iter": 4,
                                             "min_samples_leaf": 2}),
        training_cutoff=kwargs.pop("training_cutoff", "2025-12-31"),
        **kwargs)
    return model


def exposure_fixture(case, minutes, *, regulation=None, overtime=None,
                     seed=None, source="test_explicit_exposure"):
    game = np.asarray(minutes, dtype=float)
    n = len(game)
    seed = int(case.get("seed", 0)) if seed is None else int(seed)
    if regulation is None or overtime is None:
        reg = game.copy()
        ot = np.zeros(n, dtype=float)
    else:
        reg = np.asarray(regulation, dtype=float)
        ot = np.asarray(overtime, dtype=float)
    return {
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "fixtureVersion": "test-exposure-1",
        "caseId": case["caseId"], "outcomeId": case["outcomeId"],
        "playerId": case["playerId"], "gameId": case["gameId"],
        "origin": case["origin"], "seed": seed, "drawCount": n,
        "gameMinutes": [float(x) for x in game],
        "regulationMinutes": [float(x) for x in reg],
        "overtimeMinutes": [float(x) for x in ot],
        "scenarioIds": [f"{case['caseId']}::draw::{i:04d}" for i in range(n)],
        "fallbackFlags": [False] * n,
        "sourceFlags": [source] * n,
        "periodProfiles": None,
        "rng": {
            "algorithm": "numpy.random.Generator(PCG64)",
            "seed": seed, "stream": "test-exposure", "deterministic": True,
        },
        "provenance": {"source": source, "note": "test exposure"},
    }


def strict_loads(text):
    def reject(token):
        raise ValueError(f"non-finite JSON token: {token}")
    return json.loads(text, parse_constant=reject)


def run_cli(args):
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
        "PYTHONPATH": str(ROOT),
    })
    return subprocess.run(
        [sys.executable, "-m", "fantasy_projections", *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)


class CountDistributionTests(unittest.TestCase):
    def test_nb2_and_poisson_utilities(self):
        for mean in (0.0, 0.2, 3.5, 1e6):
            for shape in (2.0, 25.0, math.inf):
                log_values = [mc.nb2_logpmf(y, mean, shape) for y in range(40)]
                probs = np.exp(np.asarray(log_values))
                self.assertTrue(np.all(np.isfinite(probs)))
                if mean <= 100:
                    self.assertGreater(probs[0], 0.0)
                    self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
                p0, p1 = mc.nb2_zero_one_probs(np.asarray([mean]), shape)
                self.assertAlmostEqual(float(p0[0]), float(probs[0]), places=10)
                self.assertAlmostEqual(float(p1[0]), float(probs[1]), places=10)
        # Poisson limit matches direct log pmf.
        mean = 2.3
        for y in (0, 1, 4, 9):
            expected = y * math.log(mean) - mean - math.lgamma(y + 1)
            self.assertAlmostEqual(mc.nb2_logpmf(y, mean, math.inf), expected,
                                   places=12)
        with self.assertRaises(ValueError):
            mc.nb2_logpmf(1, 1.0, 0.0)
        with self.assertRaises(ValueError):
            mc.nb2_logpmf(1, 1.0, math.nan)
        # Vectorized log score matches scalar log pmf.
        actuals = np.asarray([0.0, 2.0, 5.0])
        means = np.asarray([0.3, 2.5, 5.0])
        for shape in (2.0, math.inf):
            vector = mc.count_logscore_array(actuals, means, shape)
            scalar = np.asarray([
                mc.nb2_logpmf(int(y), float(mu), shape)
                for y, mu in zip(actuals, means)])
            np.testing.assert_allclose(vector, scalar, atol=1e-12)

    def test_mixture_logscore_and_probabilities(self):
        means = np.asarray([[0.5, 2.0, 1.2], [0.05, 0.1, 0.0]])
        actuals = np.asarray([1.0, 0.0])
        for shape in (2.0, 25.0, math.inf):
            logs = mc.mixture_logscore_array(actuals, means, shape)
            for i, y in enumerate(actuals):
                terms = np.asarray([mc.nb2_logpmf(int(y), mu, shape)
                                    for mu in means[i]])
                maximum = float(terms.max())
                manual = maximum + math.log(
                    float(np.mean(np.exp(terms - maximum))))
                self.assertAlmostEqual(float(logs[i]), manual, places=12)
            summary = mc.mixture_prediction_summary(means[0], shape, 1)
            self.assertAlmostEqual(summary["logScore"], float(logs[0]),
                                   places=12)
            p1_arr, p2_arr = mc._mixture_zero_one_probs(means, shape)
            self.assertEqual(p1_arr.shape, (2,))
            self.assertTrue(np.all((p1_arr >= 0) & (p1_arr <= 1)))
            self.assertTrue(np.all((p2_arr >= 0) & (p2_arr <= 1)))
            self.assertTrue(np.all(p2_arr <= p1_arr + 1e-12))
        mixed = mc.mixture_logscore_array(
            actuals, means, np.asarray([2.0, math.inf]))
        separate = np.asarray([
            mc.mixture_logscore_array(actuals[0:1], means[0:1], 2.0)[0],
            mc.mixture_logscore_array(actuals[1:2], means[1:2], math.inf)[0],
        ])
        np.testing.assert_allclose(mixed, separate, atol=1e-12)
        with self.assertRaises(ValueError):
            mc.mixture_logscore_array(actuals, means, np.asarray([2.0]))

    def test_gamma_poisson_draws_bounds_and_determinism(self):
        rng_a = np.random.default_rng(7)
        rng_b = np.random.default_rng(7)
        means = np.asarray([0.0, 1e-12, 1.5, 100.0, 1e15])
        for shape in (2.0, math.inf):
            draws_a = mc.gamma_poisson_draws(means, shape, rng_a)
            draws_b = mc.gamma_poisson_draws(means, shape, rng_b)
            self.assertEqual(draws_a.dtype, np.int64)
            self.assertTrue(np.all(draws_a >= 0))
            np.testing.assert_array_equal(draws_a, draws_b)
        draws_negative = mc.gamma_poisson_draws(
            np.asarray([-1.0, math.nan, math.inf]), 5.0,
            np.random.default_rng(1))
        np.testing.assert_array_equal(draws_negative, np.zeros(3, dtype=int))
        with self.assertRaises(ValueError):
            mc.gamma_poisson_draws(np.asarray([1.0]), 0.0,
                                   np.random.default_rng(1))

    def test_role_pooled_gamma_poisson_sparse_and_deterministic(self):
        roles = ["starter"] * 20 + ["bench"] * 3 + ["rookie"] * 2
        minutes = np.asarray([30.0] * 20 + [15.0] * 3 + [8.0] * 2)
        weights = np.ones(len(roles)) / 3.0
        counts = np.zeros((len(roles), len(mc.COUNT_STATS)))
        for index in range(len(roles)):
            for stat_index, stat in enumerate(mc.COUNT_STATS):
                if stat == "stl":
                    counts[index, stat_index] = 1 if index % 5 == 0 else 0
                elif stat == "blk":
                    counts[index, stat_index] = 0
                else:
                    counts[index, stat_index] = (index + stat_index) % 4
        prior = mc.RolePooledGammaPoisson.from_arrays(
            roles, minutes, weights, counts, cutoff="2025-12-31")
        for stat in mc.COUNT_STATS:
            entry = prior.params[stat]
            self.assertGreater(entry["pooled"]["shape"], 0)
            self.assertGreater(entry["roleRatePerMinute"]
                               if "roleRatePerMinute" in entry
                               else entry["pooled"]["meanRatePerMinute"], 0)
            for role, params in entry["roles"].items():
                self.assertGreater(params["meanRatePerMinute"], 0)
                self.assertGreater(params["shape"], 0)
        # Sparse rookies still receive positive shrunk prior rates.
        rookie_case = make_case(strata={"roleBucket": "rookie"})
        rate, role, params = prior.mean_rate("blk", rookie_case)
        self.assertGreater(rate, 0)
        self.assertEqual(role, "rookie")
        self.assertGreater(params["shape"], 0)
        case = make_case()
        exposure = marginal_exposure(case, 12)
        draws_a, role_a = prior.predict_draws("stl", case, exposure, 99)
        draws_b, role_b = prior.predict_draws("stl", case, exposure, 99)
        np.testing.assert_array_equal(draws_a, draws_b)
        self.assertEqual(role_a, role_b)
        self.assertTrue(np.all(draws_a >= 0))
        # Missing role falls back to pooled prior.
        unseen = make_case(strata={"roleBucket": "new_role"})
        _, role_unseen, _ = prior.mean_rate("ast", unseen)
        self.assertEqual(role_unseen, "__pooled__")
        meta = prior.metadata()
        self.assertEqual(meta["source"],
                         "role_pooled_gamma_poisson_prior")
        strict_loads(json.dumps(meta))

    def test_historical_baseline_dedupes_and_smooths(self):
        cases = []
        outcomes = {}
        for origin_index in range(3):
            for player in ("P1", "P2"):
                day = "2025-11-05" if player == "P1" else "2025-11-06"
                origin = (date.fromisoformat(day) - timedelta(
                    days=1 + origin_index)).isoformat() + "T12:00:00+00:00"
                case = make_case(
                    day, player=player, game=f"G{player}", split="training",
                    origin=origin, seed=origin_index,
                    strata={"roleBucket": "starter" if player == "P1"
                            else "bench"})
                cases.append(case)
        outcomes["2025-11-05|GP1|P1"] = make_outcome(
            "2025-11-05", player="P1", game="GP1", minutes=30.0,
            counts={"oreb": 2, "dreb": 5, "ast": 4, "stl": 1, "blk": 0,
                    "tov": 2})
        outcomes["2025-11-06|GP2|P2"] = make_outcome(
            "2025-11-06", player="P2", game="GP2", minutes=12.0,
            counts={"oreb": 0, "dreb": 1, "ast": 0, "stl": 0, "blk": 0,
                    "tov": 0})
        baseline = mc.HistoricalCountBaseline.fit(
            cases, outcomes, cutoff="2025-12-31")
        self.assertEqual(baseline.donor_outcomes, 2)
        self.assertEqual(baseline.donor_counts["oreb"], 2)
        case = cases[0]
        exposure = marginal_exposure(case, 8)
        pmf = baseline.mixture_pmf_for_exposure("oreb", case, exposure)
        self.assertAlmostEqual(float(pmf.sum()), 1.0, places=12)
        self.assertTrue(np.all(pmf > 0))
        summary = baseline.summary_for_case("oreb", case, exposure, 2)
        self.assertTrue(0 < summary["p1Plus"] <= 1)
        self.assertLessEqual(summary["p2Plus"], summary["p1Plus"])
        self.assertTrue(math.isfinite(summary["crps"]))
        # Tail CRPS carries the observed-count tail beyond stored support.
        tail_summary = baseline.summary_for_case("oreb", case, exposure, 50)
        self.assertGreater(tail_summary["crps"], summary["crps"])
        draws_a, role_a = baseline.predict_draws("oreb", case, exposure, 13)
        draws_b, role_b = baseline.predict_draws("oreb", case, exposure, 13)
        np.testing.assert_array_equal(draws_a, draws_b)
        self.assertEqual(role_a, role_b)
        strict_loads(json.dumps(baseline.metadata()))

    def test_dispersion_grid_mixture_and_shrinkage(self):
        means = np.asarray([[0.5, 2.0], [0.1, 0.3], [1.0, 1.0]])
        actuals = np.asarray([1.0, 0.0, 2.0])
        weights = np.asarray([1.0, 2.0, 0.5])
        groups = ["dense", "dense", "sparse"]
        selection = mc.select_dispersion_grid(
            "stl", means, actuals, weights, groups,
            grid=(2.0, 5.0, math.inf), shrink_weight=10.0,
            min_group_weight=1.0)
        self.assertIn("inf", selection["lossByShape"])
        for shape in (2.0, 5.0, math.inf):
            logs = mc.mixture_logscore_array(actuals, means, shape)
            expected = float(-np.sum(weights * logs) / weights.sum())
            self.assertAlmostEqual(
                selection["lossByShape"][mc.shape_label(shape)],
                expected, places=10)
        # Very high min_group_weight forces every group to the pooled shape.
        shrunk = mc.select_dispersion_grid(
            "stl", means, actuals, weights, groups,
            grid=(2.0, math.inf), shrink_weight=1e6,
            min_group_weight=1.0)
        for group in ("dense", "sparse"):
            self.assertEqual(shrunk["groupShapes"][group],
                             shrunk["pooledShape"])
        empty = mc.select_dispersion_grid(
            "stl", np.zeros((0, 2)), np.zeros(0), np.zeros(0), [])
        self.assertEqual(empty["pooledShape"], "inf")
        one_d = mc.select_dispersion_grid(
            "stl", means[:, 0], actuals, weights, groups,
            grid=(2.0, math.inf))
        self.assertIn(one_d["pooledShape"], (2.0, "inf"))


def marginal_exposure(case, draw_count, minutes=30.0):
    return exposure_fixture(
        case, np.full(draw_count, float(minutes)),
        seed=case.get("seed", 0))


class ContractAndArtifactTests(unittest.TestCase):
    def test_fixture_fit_contract_alias_and_artifact_roundtrip(self):
        data = fixture_dataset()
        cases = data["cases"]
        outcomes = data["outcomes"]
        train_cases, train_outcomes = synthetic_training_set(count=12)
        model = fit_small(train_cases, train_outcomes,
                          training_cutoff="2025-12-31")
        self.assertTrue(model.fitted)
        interface = mr.validate_candidate_interface(model)
        self.assertTrue(interface["valid"])
        self.assertEqual(interface["outputKind"], "rescoreable_box")
        # Shared fit entry point accepts the candidate and deep-copies inputs.
        candidate = mc.CountHeadModel(
            hgb_params={"max_iter": 3, "min_samples_leaf": 2})
        training_outcomes = {key: train_outcomes[key]
                             for key in {case["outcomeId"] for case in train_cases}}
        mr.fit_candidate_shared(
            candidate, train_cases, training_outcomes,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            feature_columns=mf.feature_columns("full"),
            training_cutoff="2025-12-31")
        self.assertTrue(candidate.fitted)
        self.assertEqual(candidate.trained_rows, 12)
        shared_path = EXPOSURE_FIXTURE_PATH
        exposure = json.loads(shared_path.read_text(encoding="utf-8"))
        case = next(case for case in cases
                    if case["caseId"] == exposure["caseId"])
        seed = mc.case_seed_for(case, mr.PRIMARY_WEIGHTS)
        with_count = model.predict_counts(
            case, exposure, seed=seed, scoring_weights=mr.PRIMARY_WEIGHTS)
        with_predict = model.predict(
            case, draw_count=exposure["drawCount"], seed=seed,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure})
        validated = mr.validate_candidate_output(
            with_predict, case, draw_count=exposure["drawCount"],
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=seed,
            allow_rescore=True)
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["hasBoxScoreDraws"])
        self.assertEqual(with_predict["exposureResolution"],
                         "metadata_shared_exposure")
        for stat in mc.COUNT_STATS:
            draws = with_count["counts"][stat]
            self.assertEqual(draws.shape, (exposure["drawCount"],))
            self.assertEqual(draws.dtype, np.int64)
            self.assertTrue(np.all(draws >= 0))
            np.testing.assert_array_equal(draws, with_predict["boxScoreDraws"][stat])
        # Rebounds computed as oreb + dreb; scenario IDs and identities align.
        oreb = np.asarray(with_predict["boxScoreDraws"]["oreb"])
        dreb = np.asarray(with_predict["boxScoreDraws"]["dreb"])
        reb = np.asarray(with_predict["boxScoreDraws"]["reb"])
        np.testing.assert_array_equal(reb, oreb + dreb)
        self.assertEqual(with_predict["scenarioIds"], exposure["scenarioIds"])
        component = with_count["componentOutput"]
        mr.validate_component_output(
            component, expected_draw_count=exposure["drawCount"],
            scenario_ids=exposure["scenarioIds"], expected_seed=seed)
        self.assertEqual(component["seed"], seed)
        self.assertIn("booleans", json.dumps(component["provenance"]).lower()
                      + "booleans")  # provenance is a nonempty dict
        self.assertTrue(component["provenance"])
        # Metadata covers denominator, dispersion, coverage and fallback.
        meta = with_count["metadata"]
        for key in ("denominator", "dispersion", "coverage", "fallback",
                    "opportunity", "exposure", "forecasts", "perStat"):
            self.assertIn(key, meta)
        self.assertEqual(meta["reboundsComputedAs"], "oreb+dreb")
        self.assertFalse(meta["targetGameOpportunitiesUsedAsPredictors"])
        self.assertFalse(meta["realizedTargetMinutesUsedAsPredictor"])
        self.assertEqual(set(meta["denominator"]), set(mc.COUNT_STATS))
        self.assertEqual(set(meta["dispersion"]), set(mc.COUNT_STATS))
        # Aliases resolved once and owned count fields cannot be injected.
        base = {
            "pts": np.zeros(exposure["drawCount"], dtype=int),
            "fgm": np.zeros(exposure["drawCount"], dtype=int),
            "fga": np.zeros(exposure["drawCount"], dtype=int),
            "tpm": np.zeros(exposure["drawCount"], dtype=int),
            "fg3a": np.zeros(exposure["drawCount"], dtype=int),
            "ftm": np.zeros(exposure["drawCount"], dtype=int),
            "fta": np.zeros(exposure["drawCount"], dtype=int),
            "pf": np.zeros(exposure["drawCount"], dtype=int),
            "tf": np.zeros(exposure["drawCount"], dtype=int),
            "ff": np.zeros(exposure["drawCount"], dtype=int),
        }
        fields = mc.assemble_box_fields(with_count["counts"],
                                        exposure["drawCount"], base_fields=base)
        self.assertIn("fg3m", fields)
        self.assertNotIn("tpm", fields)
        np.testing.assert_array_equal(fields["reb"],
                                      fields["oreb"] + fields["dreb"])
        for forbidden in ("oreb", "dreb", "reb", "trb", "to", "stl"):
            bad_base = {forbidden: np.zeros(exposure["drawCount"], dtype=int)}
            with self.assertRaises(ValueError):
                mc.assemble_box_fields(with_count["counts"],
                                       exposure["drawCount"],
                                       base_fields=bad_base)
        with self.assertRaises(ValueError):
            mc.assemble_box_fields(
                {"oreb": np.zeros(exposure["drawCount"], dtype=float)},
                exposure["drawCount"])
        # Artifact export/load roundtrip and tamper detection.
        with tempfile.TemporaryDirectory() as tmp:
            artifact_dir = Path(tmp) / "model"
            manifest = model.save_artifact(artifact_dir)
            self.assertEqual(manifest["candidateId"], mc.CANDIDATE_ID)
            for name in ("artifact_manifest.json", "payload.json", "arrays.npz"):
                self.assertTrue((artifact_dir / name).exists())
            payload_text = (artifact_dir / "payload.json").read_text(
                encoding="utf-8")
            strict_loads(payload_text)
            loaded, loaded_manifest = mc.CountHeadModel.load_artifact(
                artifact_dir, read_only=True)
            self.assertEqual(loaded_manifest["manifestSha256"],
                             manifest["manifestSha256"])
            self.assertEqual(loaded.modes, model.modes)
            loaded_out = loaded.predict_counts(
                case, exposure, seed=seed, scoring_weights=mr.PRIMARY_WEIGHTS)
            for stat in mc.COUNT_STATS:
                np.testing.assert_array_equal(loaded_out["counts"][stat],
                                              with_count["counts"][stat])
            (artifact_dir / "payload.json").write_text(
                payload_text + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                mc.CountHeadModel.load_artifact(artifact_dir, read_only=True)

    def test_a01c_origin_guard_artifact_placeholder_legacy_and_correction(self):
        cases, outcomes = synthetic_training_set()
        model = fit_small(cases, outcomes)
        forecast_case = future_case(cases[0], day="2026-01-10")
        forecast_exposure = exposure_fixture(
            forecast_case, np.full(8, 24.0), seed=forecast_case["seed"])
        usable = model.predict_counts(
            forecast_case, forecast_exposure, seed=forecast_case["seed"])
        self.assertFalse(usable.get("excluded"))
        output = model.predict(
            forecast_case, draw_count=8, seed=forecast_case["seed"],
            metadata={"exposure": forecast_exposure})
        self.assertEqual(output["coverage"]["status"], "usable")
        self.assertTrue(mr.validate_candidate_output(
            output, forecast_case, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(forecast_case["seed"]),
            allow_rescore=True)["valid"])
        # Stale origin before the date-only fit-cutoff boundary fails closed.
        stale = copy.deepcopy(forecast_case)
        stale["origin"] = "2025-12-31T12:00:00+00:00"
        stale["informationCutoff"] = stale["origin"]
        stale["caseId"] = f"{stale['origin']}|{stale['targetDate']}|" \
            f"{stale['playerId']}|{stale['gameId']}"
        stale_exposure = exposure_fixture(
            stale, np.full(8, 24.0), seed=stale["seed"])
        stale_result = model.predict_counts(
            stale, stale_exposure, seed=stale["seed"])
        self.assertTrue(stale_result.get("excluded"))
        self.assertIsNone(stale_result["counts"]["oreb"])
        stale_component = stale_result["componentOutput"]
        self.assertEqual(stale_component["coverage"]["status"], "excluded")
        self.assertEqual(stale_component["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertNotIn("boxScoreDraws", stale_component)
        self.assertNotIn("scoreDraws", stale_component)
        validation = mr.validate_candidate_output(
            stale_component, stale, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=stale["seed"],
            allow_rescore=True)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["excluded"])
        self.assertEqual(validation["excludedReason"],
                         "fit_cutoff_not_before_origin")
        stale_predict = model.predict(
            stale, draw_count=8, seed=stale["seed"])
        self.assertEqual(stale_predict["coverage"]["status"], "excluded")
        self.assertEqual(stale_predict["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertNotIn("boxScoreDraws", stale_predict)
        # Evaluation excludes stale rows with structured coverage evidence.
        valid_case = forecast_case
        outcomes[valid_case["outcomeId"]] = make_outcome(
            valid_case["targetDate"], player=valid_case["playerId"],
            game=valid_case["gameId"])
        outcomes[stale["outcomeId"]] = make_outcome(
            stale["targetDate"], player=stale["playerId"],
            game=stale["gameId"])
        fitted = mc.fit_comparison_baselines(
            cases, outcomes, cutoff="2025-12-31")
        evaluation = mc.evaluate_count_heads(
            model, [valid_case, stale], outcomes,
            split_name="development",
            role_baseline=fitted["rolePooledGammaPoisson"],
            historical_baseline=fitted["historicalCountBaseline"],
            baseline_cutoff="2025-12-31", draw_count=8,
            bootstrap_replicates=5)
        self.assertEqual(evaluation["coverage"]["playedCasesEvaluated"], 1)
        self.assertEqual(evaluation["coverage"]["fitEvidenceExcludedCases"], 1)
        self.assertEqual(
            evaluation["coverage"]["fitEvidenceExcludedReasons"],
            {"fit_cutoff_not_before_origin": 1})
        with tempfile.TemporaryDirectory(prefix="p2-t6-a01c-") as tmp:
            path = Path(tmp) / "counts"
            model.save_artifact(path)
            loaded, _ = mc.CountHeadModel.load_artifact(
                path, origin=forecast_case["origin"],
                target_date=forecast_case["targetDate"])
            self.assertEqual(loaded.fit_manifest["fitInformationCutoff"],
                             "2025-12-31")
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mc.CountHeadModel.load_artifact(
                    path, origin=stale["origin"],
                    target_date=stale["targetDate"])
            placeholder = Path(tmp) / "placeholder"
            mr.save_artifact(
                placeholder, {"mock": True},
                candidate_id=mc.CANDIDATE_ID,
                candidate_version=mc.CANDIDATE_VERSION,
                training_cutoff="unspecified",
                feature_version=mf.FEATURE_VERSION)
            with self.assertRaises(mr.ConsumerEvidenceError) as context:
                mc.CountHeadModel.load_artifact(placeholder)
            self.assertEqual(context.exception.reason, "placeholder_artifact")
            legacy = Path(tmp) / "legacy"
            shutil.copytree(path, legacy)
            manifest_path = legacy / "artifact_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "legacy artifact"):
                mc.CountHeadModel.load_artifact(legacy)
        # Later outcome corrections leave earlier fitted labels/predictions
        # invariant; valid fallback remains scored.
        before = model.predict(
            forecast_case, draw_count=8, seed=forecast_case["seed"],
            metadata={"exposure": forecast_exposure})
        mutated = copy.deepcopy(outcomes)
        for outcome in mutated.values():
            if isinstance(outcome.get("boxScore"), dict):
                outcome["boxScore"]["ast"] = 99
                outcome["minutes"] = 44.0
        after = model.predict(
            forecast_case, draw_count=8, seed=forecast_case["seed"],
            metadata={"exposure": forecast_exposure})
        self.assertEqual(before["boxScoreDraws"], after["boxScoreDraws"])
        self.assertEqual(before["fitManifest"], after["fitManifest"])
        self.assertEqual(model.fit_manifest["trainingOutcomeIds"],
                         sorted(model.fit_manifest["trainingOutcomeIds"]))
        missing_case = future_case(cases[0], day="2026-01-12",
                                   player="PMISS", game="GMISS")
        missing_case["features"] = None
        fallback = model.predict(
            missing_case, draw_count=16, seed=missing_case["seed"])
        self.assertEqual(fallback["coverage"]["status"], "fallback")
        self.assertTrue(mr.validate_candidate_output(
            fallback, missing_case, draw_count=16,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(missing_case["seed"]),
            allow_rescore=True)["valid"])

    def test_mismatched_exposure_and_missing_features_fallback(self):
        cases, outcomes = synthetic_training_set()
        model = fit_small(cases, outcomes)
        case_a = future_case(cases[0])
        case_b = future_case(cases[1])
        exposure_a = marginal_exposure(case_a, 6)
        with self.assertRaises(ValueError):
            model.predict_counts(case_b, exposure_a)
        metadata = {
            "status": "usable", "reasons": [],
            "usableForPlayedModeling": True, "statusOverride": False,
        }
        missing_features_case = make_case(
            "2026-01-15", player="PX", game="GX",
            features=None, seed=555)
        missing_features_case["features"] = None
        out = model.predict(missing_features_case, draw_count=16, seed=555)
        self.assertEqual(out["coverage"]["status"], "fallback")
        self.assertEqual(out["forecastBasis"],
                         "role_pooled_prior_fallback")
        self.assertTrue(out["coverage"]["allStatsFallback"])
        self.assertEqual(set(out["coverage"]["fallbackStats"]),
                         set(mc.COUNT_STATS))
        self.assertIn("fallback", out["provenance"]["forecastBasis"])
        mr.validate_candidate_output(
            out, missing_features_case, draw_count=16,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=555,
            allow_rescore=True)
        # Mismatched metadata exposure identity raises, never substitutes.
        with self.assertRaises(ValueError):
            model.predict(case_b, draw_count=6,
                          metadata={"exposure": exposure_a})


class DeterminismAndStreamTests(unittest.TestCase):
    def test_stat_streams_are_independent_and_deterministic(self):
        cases, outcomes = synthetic_training_set()
        model = fit_small(cases, outcomes)
        # Owned heads are the six counts only; rebounds are never fitted or
        # reconstructed by subtracting/recombining an independent head.
        self.assertEqual(set(model.models), set(mc.COUNT_STATS))
        self.assertEqual(set(model.modes), set(mc.COUNT_STATS))
        self.assertNotIn("reb", model.modes)
        self.assertNotIn("trb", model.modes)
        case = future_case(cases[0])
        exposure = marginal_exposure(case, 120)
        seed = case["seed"]
        first = model.predict_counts(case, exposure, seed=seed)
        second = model.predict_counts(case, exposure, seed=seed)
        for stat in mc.COUNT_STATS:
            np.testing.assert_array_equal(first["counts"][stat],
                                          second["counts"][stat])
        # Removing one head must not change any unrelated head's draws.
        mutated = copy.deepcopy(model)
        mutated.modes["ast"] = "role_pooled_prior"
        mutated.models.pop("ast", None)
        after = mutated.predict_counts(case, exposure, seed=seed)
        for stat in mc.COUNT_STATS:
            if stat == "ast":
                self.assertFalse(np.array_equal(first["counts"][stat],
                                                after["counts"][stat]))
            else:
                np.testing.assert_array_equal(first["counts"][stat],
                                              after["counts"][stat])
        # Different seeds change draws but remain valid.
        other_seed = model.predict_counts(case, exposure, seed=seed + 1)
        self.assertFalse(np.array_equal(first["counts"]["stl"],
                                        other_seed["counts"]["stl"]))
        # Identical case/rebalance seeds on an independently built snapshot
        # reproduce every stat stream for identical sampled exposure minutes.
        snapshot = copy.deepcopy(case)
        repeated = model.predict_counts(snapshot, copy.deepcopy(exposure),
                                        seed=seed)
        for stat in mc.COUNT_STATS:
            np.testing.assert_array_equal(first["counts"][stat],
                                          repeated["counts"][stat])
        # Explicit distinct stat stream tags for all heads/baselines.
        self.assertEqual(len(set(mc.STAT_STREAM_TAGS.values())),
                         len(mc.COUNT_STATS))
        self.assertEqual(set(mc.STAT_STREAM_TAGS), set(mc.COUNT_STATS))
        for mapping in (mc.BASELINE_ROLE_STREAM_TAGS,
                        mc.BASELINE_HIST_STREAM_TAGS,
                        mc.OPPORTUNITY_DENOM_STREAM_TAGS):
            self.assertEqual(set(mapping), set(mc.COUNT_STATS))
            self.assertEqual(len(set(mapping.values())), len(mc.COUNT_STATS))

    def test_shared_minutes_and_order_independence(self):
        cases, outcomes = synthetic_training_set()
        model = fit_small(cases, outcomes)
        case = future_case(cases[0])
        exposure = marginal_exposure(case, 20, minutes=31.5)
        result = model.predict_counts(case, exposure, seed=777)
        np.testing.assert_allclose(result["minutesDraws"],
                                   exposure["gameMinutes"])
        self.assertEqual(result["metadata"]["exposure"]["scenarioCount"], 20)
        self.assertAlmostEqual(result["metadata"]["exposure"]["meanGameMinutes"],
                               31.5)
        for stat in mc.COUNT_STATS:
            self.assertEqual(len(result["boxScoreDraws"][stat]), 20)
            self.assertEqual(result["boxScoreDraws"][stat][0],
                             int(result["counts"][stat][0]))
        # Batch evaluator uses the exact production draws/means for all heads.
        minutes = np.asarray([exposure["gameMinutes"]])
        features, available = mc._case_feature_matrix_with_mask(
            [case], model.feature_columns)
        for stat in mc.COUNT_STATS:
            batch = mc._batch_predict_stat(
                model, stat, [case], minutes, [777], features, available)
            np.testing.assert_array_equal(batch["draws"][0],
                                          result["counts"][stat])
            self.assertEqual(batch["shapeLabels"][0],
                             result["metadata"]["dispersion"][stat]["shape"])
        # Predicting cases in another order does not perturb any case.
        case_b = future_case(cases[1])
        out_b_first = model.predict_counts(case_b, exposure_for_identity(case_b), seed=11)
        _ = model.predict_counts(case, exposure, seed=777)
        out_b_again = model.predict_counts(case_b, exposure_for_identity(case_b), seed=11)
        for stat in mc.COUNT_STATS:
            np.testing.assert_array_equal(out_b_first["counts"][stat],
                                          out_b_again["counts"][stat])
        # Changing realized target minutes in an outcome-like field does not
        # change the forecast because predictions use generated minutes.
        public_case = copy.deepcopy(case)
        baseline_out = model.predict(public_case, draw_count=12, seed=case["seed"])
        public_case["outcome"] = make_outcome(minutes=99.0)
        public_case["actualMinutes"] = 99.0
        altered_out = model.predict(public_case, draw_count=12, seed=case["seed"])
        for stat in mc.COUNT_STATS:
            np.testing.assert_array_equal(
                baseline_out["boxScoreDraws"][stat],
                altered_out["boxScoreDraws"][stat])


def exposure_for_identity(case, draw_count=12):
    return exposure_fixture(case, np.full(draw_count, 24.0),
                            seed=case.get("seed", 0) + 1)


class AuditCaseTests(unittest.TestCase):
    def test_zero_target_and_all_zero_history_and_thin_cohort(self):
        cases, outcomes = synthetic_training_set(all_zero_stat="blk")
        model = fit_small(cases, outcomes)
        self.assertEqual(model.modes["blk"], "role_pooled_prior")
        self.assertTrue(model.stat_metadata["blk"]["zeroTarget"])
        case = future_case(cases[0])
        exposure = marginal_exposure(case, 32)
        result = model.predict_counts(case, exposure, seed=case["seed"])
        self.assertEqual(result["metadata"]["perStat"]["blk"]["denominator"],
                         "per_minute_role_pooled_prior")
        self.assertTrue(result["metadata"]["perStat"]["blk"]["fallback"])
        self.assertEqual(result["metadata"]["fallback"]["reasons"]["blk"],
                         "zero_training_target_role_pooled_prior")
        self.assertTrue(np.all(result["counts"]["blk"] >= 0))
        self.assertTrue(np.all(result["counts"]["blk"] <= 5))
        # All-zero history/thin rookie cohort with unseen role falls to prior.
        thin = make_case(
            "2026-02-01", player="ROOKIE", game="GR", seed=404,
            features=feature_vector({
                "hmm_predictive_p50": 0.0, "hmm_predictive_p10": 0.0,
                "hmm_predictive_p90": 0.0, "ew_minutes_mean": None,
                "hist_minutes_mean_l8": None, "hist_minutes_mean_l20": None,
                "history_zero": 1.0, "quarter_ot_game_rate": 0.02,
            }),
            strata={"roleBucket": "unknown_zero_history",
                    "historyBucket": "zero"})
        thin_out = model.predict(thin, draw_count=16, seed=404)
        self.assertTrue(thin_out["coverage"]["status"] in ("usable", "fallback"))
        thin_generated = mc.generated_exposure_fixture(
            thin, draw_count=16, seed=404)
        self.assertAlmostEqual(
            thin_out["countMetadata"]["exposure"]["meanGameMinutes"],
            float(np.mean(thin_generated["gameMinutes"])), places=10)
        self.assertGreaterEqual(
            thin_out["countMetadata"]["exposure"]["meanGameMinutes"], 12.0)
        mr.validate_candidate_output(
            thin_out, thin, draw_count=16,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=404,
            allow_rescore=True)
        # Fully missing feature row forces explicit role-prior fallback.
        thin["features"] = None
        fallback = model.predict(thin, draw_count=16, seed=404)
        self.assertEqual(fallback["coverage"]["status"], "fallback")
        self.assertTrue(fallback["coverage"]["allStatsFallback"])

    def test_exposure_near_zero_cap_and_overtime(self):
        cases, outcomes = synthetic_training_set()
        model = fit_small(cases, outcomes)
        case = future_case(cases[0])
        tiny = exposure_fixture(
            case, np.full(8, 1e-6), regulation=np.full(8, 1e-6),
            overtime=np.zeros(8))
        mr.validate_exposure_fixture(tiny, expected_draw_count=8)
        tiny_out = model.predict_counts(case, tiny, seed=case["seed"])
        for stat in mc.COUNT_STATS:
            self.assertTrue(np.any(tiny_out["counts"][stat] == 0))
            self.assertTrue(np.all(tiny_out["counts"][stat] >= 0))
        # Cap and overtime fixture: 47.5 regulation + 5 overtime = 52.5.
        ot = exposure_fixture(
            case, np.full(8, 52.5), regulation=np.full(8, 47.5),
            overtime=np.full(8, 5.0))
        validated = mr.validate_exposure_fixture(ot, expected_draw_count=8)
        self.assertAlmostEqual(validated["maxGameMinutes"], 52.5)
        ot_out = model.predict_counts(case, ot, seed=case["seed"])
        self.assertAlmostEqual(
            ot_out["metadata"]["exposure"]["maxGameMinutes"], 52.5)
        np.testing.assert_allclose(ot_out["minutesDraws"], 52.5)
        # Generated stand-in clamps regulation to 48 and adds bounded OT.
        high_min_case = copy.deepcopy(case)
        high_min_case["features"] = feature_vector({
            "hmm_predictive_p50": 46.0, "hmm_predictive_p10": 42.0,
            "hmm_predictive_p90": 50.0, "quarter_ot_game_rate": 0.9,
        })
        generated = mc._generated_exposure_arrays(
            high_min_case, draw_count=500, seed=9)
        game = np.asarray(generated["gameMinutes"])
        regulation = np.asarray(generated["regulationMinutes"])
        overtime = np.asarray(generated["overtimeMinutes"])
        self.assertTrue(np.all(regulation <= 48.0))
        self.assertTrue(np.all(regulation >= 1.0))
        self.assertTrue(np.all(overtime >= 0.0))
        self.assertTrue(np.all(overtime <= 10.0))
        np.testing.assert_allclose(game, regulation + overtime)
        self.assertTrue(np.any(overtime > 0))
        fixture = mc.generated_exposure_fixture(high_min_case, draw_count=50,
                                                seed=9)
        self.assertTrue(all(fixture["fallbackFlags"]))
        self.assertIn("generated_pregame_exposure_fallback_not_task4",
                      set(fixture["sourceFlags"]))
        self.assertTrue(fixture["provenance"]["notTask4"])
        strict_loads(json.dumps(fixture))

    def test_very_large_counts(self):
        cases, outcomes = synthetic_training_set(large_counts=True)
        model = fit_small(cases, outcomes)
        case = future_case(cases[0])
        exposure = exposure_fixture(case, np.full(16, 40.0),
                                    seed=case["seed"])
        out = model.predict_counts(case, exposure, seed=case["seed"])
        for stat in mc.COUNT_STATS:
            values = out["counts"][stat]
            self.assertTrue(np.all(values >= 0))
            self.assertTrue(np.all(values <= mc.MAX_MEAN_COUNT))
            self.assertTrue(np.all(np.isfinite(values.astype(float))))
            self.assertLess(float(values.mean()), 1e6)
        # Extreme conditional mean is bounded and still nonnegative int64.
        draws = mc.gamma_poisson_draws(
            np.full(4, 1e18), 2.0, np.random.default_rng(3))
        self.assertEqual(draws.dtype, np.int64)
        self.assertTrue(np.all(draws >= 0))

    def test_target_game_opportunity_changes_never_affect_predictions(self):
        cases, outcomes = synthetic_training_set(opportunity=True)
        model = fit_small(cases, outcomes)
        case = future_case(cases[0])
        exposure = marginal_exposure(case, 24)
        seed = case["seed"]
        baseline = model.predict_counts(case, exposure, seed=seed)
        # Adding or changing target-game opportunity fields on the public case
        # record cannot affect predictions (features come from pregame vector).
        altered_case = copy.deepcopy(case)
        altered_case["opportunityExposure"] = {
            "potentialAssists": 99.0, "reboundChances": 99.0,
            "opponentLiveBallTurnovers": 99.0, "opponentNearRimFga": 99.0,
        }
        altered_case["opportunityVerified"] = True
        altered_case["boxScore"] = make_outcome(counts={"ast": 99})["boxScore"]
        altered = model.predict_counts(altered_case, exposure, seed=seed)
        for stat in mc.COUNT_STATS:
            np.testing.assert_array_equal(baseline["counts"][stat],
                                          altered["counts"][stat])
        # Changing evaluation outcome opportunity values after fitting does not
        # change predictions either (they are targets/denominators only).
        altered_outcomes = copy.deepcopy(outcomes)
        first_outcome = next(iter(altered_outcomes.values()))
        first_outcome["opportunityExposure"] = {
            "potentialAssists": 5.0, "reboundChances": 2.0,
            "opponentLiveBallTurnovers": 1.0, "opponentNearRimFga": 2.0,
        }
        outcome_changed = model.predict_counts(case, exposure, seed=seed)
        for stat in mc.COUNT_STATS:
            np.testing.assert_array_equal(baseline["counts"][stat],
                                          outcome_changed["counts"][stat])

    def test_alternative_exposures_are_not_mixed(self):
        cases, outcomes = synthetic_training_set()
        model = fit_small(cases, outcomes)
        future_0 = future_case(cases[0])
        future_1 = future_case(cases[1])
        exposure_a = marginal_exposure(future_0, 6)
        # Predictions reject a fixture bound to another case identity.
        with self.assertRaises(ValueError):
            mc.validate_exposure_for_case(future_1, exposure_a)
        with self.assertRaises(ValueError):
            model.predict_counts(future_1, exposure_a)
        # Mapping normalization rejects mismatched caseId keys and duplicates.
        with self.assertRaises(ValueError):
            mc.normalize_exposure_source({
                "exposureByCaseId": {future_1["caseId"]: exposure_a}})
        with self.assertRaises(ValueError):
            mc.normalize_exposure_source([exposure_a, exposure_a])
        normalized = mc.normalize_exposure_source({
            "exposureByCaseId": {future_0["caseId"]: exposure_a}})
        self.assertEqual(normalized["kind"], "byCaseId")
        # Evaluation refuses to mix a single explicit fixture with fallback.
        with self.assertRaises(ValueError):
            mc._evaluation_exposure_minutes(
                future_1, mc.normalize_exposure_source(exposure_a),
                draw_count=6, seed=1, allow_generated_fallback=False)
        minutes, source = mc._evaluation_exposure_minutes(
            future_0, mc.normalize_exposure_source(exposure_a),
            draw_count=6, seed=1, allow_generated_fallback=False)
        self.assertEqual(source, "explicit_shared_exposure_fixture")
        np.testing.assert_allclose(minutes, exposure_a["gameMinutes"])
        # Every generated forecast uses generated minutes, not actual minutes.
        generated = model.predict(future_0, draw_count=10,
                                  seed=future_0["seed"])
        self.assertEqual(generated["exposureResolution"],
                         "generated_pregame_exposure_fallback")
        fixture = mc.generated_exposure_fixture(
            future_0, draw_count=10, seed=future_0["seed"])
        np.testing.assert_allclose(generated["minutesDraws"],
                                   fixture["gameMinutes"])
        self.assertIn("generated_pregame_exposure_fallback_not_task4",
                      generated["countMetadata"]["exposure"]["sourceFlags"])
        self.assertTrue(generated["countMetadata"]["exposure"][
            "fallbackFlagsAny"])


class OpportunityHeadTests(unittest.TestCase):
    def test_opportunity_heads_and_denominator_distribution(self):
        cases, outcomes = synthetic_training_set(count=12, opportunity=True)
        model = fit_small(cases, outcomes)
        summary = model.opportunity_summary()
        self.assertTrue(summary["ast"]["available"])
        self.assertTrue(summary["ast"]["denominatorModelFitted"])
        self.assertEqual(summary["ast"]["denominator"], "potentialAssists")
        self.assertTrue(summary["stl"]["available"])
        self.assertTrue(summary["blk"]["available"])
        self.assertFalse(summary["tov"]["available"])
        self.assertEqual(summary["tov"]["denominator"], "per_minute")
        self.assertFalse(summary["ast"]["targetGameOpportunitiesUsedAsPredictors"])
        case = future_case(cases[0])
        exposure = marginal_exposure(case, 40)
        seed = case["seed"]
        out = model.predict_counts(case, exposure, seed=seed)
        self.assertTrue(out["metadata"]["opportunity"]["ast"]["used"])
        self.assertTrue(out["metadata"]["opportunity"]["ast"][
            "denominatorModelUsed"])
        self.assertEqual(out["metadata"]["denominator"]["ast"],
                         "potentialAssists")
        self.assertFalse(out["metadata"]["opportunity"]["tov"]["used"])
        self.assertEqual(out["metadata"]["denominator"]["tov"], "per_minute")
        # Batch path uses the same denominator stream and count draws.
        minutes = np.asarray([exposure["gameMinutes"]])
        features, available = mc._case_feature_matrix_with_mask(
            [case], model.feature_columns)
        for stat in mc.COUNT_STATS:
            batch = mc._batch_predict_stat(
                model, stat, [case], minutes, [seed], features, available)
            np.testing.assert_array_equal(batch["draws"][0],
                                          out["counts"][stat])
        # Removing opportunity heads changes the affected stat distribution
        # but not unrelated stat streams (each stat has its own stream).
        plain = copy.deepcopy(model)
        plain.opportunity_heads = {}
        plain_out = plain.predict_counts(case, exposure, seed=seed)
        self.assertFalse(np.array_equal(out["counts"]["ast"],
                                        plain_out["counts"]["ast"]))
        np.testing.assert_array_equal(out["counts"]["tov"],
                                      plain_out["counts"]["tov"])
        # C20: per-100 opponent features are predictors only.  When the
        # fitted denominator model is unavailable the per-minute head is
        # retained rather than converting a per-100 rate into a game-count
        # denominator without verified possession exposure.
        feature_model = copy.deepcopy(model)
        feature_model.opportunity_heads["stl"]["denominatorEstimator"] = None
        feature_case = copy.deepcopy(case)
        feature_case["features"] = feature_vector({
            "hmm_predictive_p50": 28.0,
            "opp_live_ball_turnovers_committed_per100": 20.0,
        })
        feature_out = feature_model.predict_counts(feature_case, exposure,
                                                   seed=seed)
        stl_meta = feature_out["metadata"]["perStat"]["stl"]
        self.assertFalse(stl_meta["opportunityUsed"])
        self.assertEqual(stl_meta["denominator"], "per_minute")
        self.assertEqual(
            stl_meta["opportunityFallbackReason"],
            "opportunity_per100_feature_retained_as_predictor_only_"
            "no_verified_possession_conversion")
        self.assertFalse(
            stl_meta["per100PredictorFeature"]["usedAsDenominator"])
        self.assertFalse(
            stl_meta["per100PredictorFeature"]["conversionPerformed"])
        missing_case = copy.deepcopy(feature_case)
        missing_case["features"] = feature_vector({"hmm_predictive_p50": 28.0})
        fallback_out = feature_model.predict_counts(missing_case, exposure,
                                                    seed=seed)
        fallback_meta = fallback_out["metadata"]["perStat"]["stl"]
        self.assertFalse(fallback_meta["opportunityUsed"])
        self.assertEqual(fallback_meta["denominator"], "per_minute")
        self.assertEqual(fallback_meta["opportunityFallbackReason"],
                         "no_forecastable_pregame_opportunity_exposure")
        # Zero/too-sparse opportunity rows keep per-minute fallback.
        sparse_outcomes = {key: copy.deepcopy(value)
                           for key, value in list(outcomes.items())[:2]}
        sparse_cases = [case for case in cases
                        if case["outcomeId"] in sparse_outcomes]
        sparse_model = fit_small(sparse_cases, sparse_outcomes)
        self.assertFalse(
            sparse_model.opportunity_summary()["ast"]["available"])
        self.assertIn("too_sparse",
                      sparse_model.opportunity_summary()["ast"]["reason"])


class TuningAndEvaluationTests(unittest.TestCase):
    def _fold_synthetic_dataset(self):
        from . import ml_features as features
        del features  # keep namespace explicit for readers
        base_cases, base_outcomes = synthetic_training_set(count=8)
        template_case = base_cases[0]
        template_outcome = next(iter(base_outcomes.values()))
        cases = []
        outcomes = {}
        # Fold 1: training through 2025-12-31, validation 2026-01-01..28.
        # Fold 5: training through 2026-09-30, validation 2026-10-01..28.
        specs = [
            ("2025-11-05", 2.0), ("2025-11-15", 3.0),
            ("2025-12-01", 2.5), ("2025-12-15", 3.5),
            ("2026-01-05", 4.0), ("2026-01-12", 2.0),
            ("2026-01-18", 5.0), ("2026-01-25", 3.0),
            ("2026-10-05", 4.5), ("2026-10-11", 3.5),
            ("2026-10-17", 5.5), ("2026-10-22", 2.5),
        ]
        for index, (day, multiplier) in enumerate(specs):
            case = copy.deepcopy(template_case)
            outcome_id = f"{day}|S{index:03d}|P{index:03d}"
            case.update({
                "caseId": f"{day}T12:00:00+00:00|{day}|P{index:03d}|S{index:03d}",
                "outcomeId": outcome_id,
                "playerId": f"P{index:03d}", "gameId": f"S{index:03d}",
                "origin": f"{day}T12:00:00+00:00", "targetDate": day,
                "seed": 7000 + index, "split": "training",
                "strata": {"roleBucket": "starter" if index % 2 else "bench",
                           "historyBucket": "established_20_plus",
                           "leadBucket": "lead_0_48h"},
            })
            case["features"] = feature_vector({
                "hmm_predictive_p50": 30.0 if index % 2 else 16.0,
                "hmm_predictive_p10": 24.0 if index % 2 else 10.0,
                "hmm_predictive_p90": 36.0 if index % 2 else 24.0,
                "quarter_ot_game_rate": 0.05,
            })
            outcome = copy.deepcopy(template_outcome)
            box = dict(outcome["boxScore"])
            box.update({
                "oreb": int(multiplier), "dreb": int(2 * multiplier),
                "ast": int(1.5 * multiplier), "stl": int(multiplier) % 3,
                "blk": int(multiplier) % 2, "tov": int(multiplier) % 4,
            })
            outcome.update({
                "outcomeId": outcome_id, "targetDate": day,
                "gameId": f"S{index:03d}", "playerId": f"P{index:03d}",
                "minutes": 20.0 + multiplier, "boxScore": box,
            })
            cases.append(case)
            outcomes[outcome_id] = outcome
        return cases, outcomes

    def test_tune_uses_prior_folds_and_dev_mixture_selection(self):
        cases, outcomes = self._fold_synthetic_dataset()
        tuning = mc.tune_count_heads(
            cases, outcomes, tuning_folds=(1,), dev_folds=(5,),
            hgb_grid=({"max_leaf_nodes": 3, "min_samples_leaf": 2},),
            shape_grid=(2.0, 10.0, math.inf), seed=11,
            dev_exposure_samples=4,
            hgb_base_params={"max_iter": 2})
        strict_loads(json.dumps(tuning))
        protocol = tuning["protocol"]
        self.assertFalse(protocol["reservedDiagnosticUsed"])
        self.assertEqual(protocol["tuningFolds"], [1])
        self.assertEqual(protocol["developmentFolds"], [5])
        self.assertEqual(tuning["selectedHgbParams"]["max_iter"], 2)
        self.assertEqual(tuning["selectedHgbParams"]["max_leaf_nodes"], 3)
        self.assertEqual(tuning["dispersionConfig"]["grid"],
                         [2.0, 10.0, "inf"])
        for stat in mc.COUNT_STATS:
            entry = tuning["dispersionConfig"]["stats"][stat]
            self.assertIn(entry["pooledShape"], (2.0, 10.0, "inf"))
            self.assertEqual(
                entry["dispersionEvaluationExposureSamplesPerCase"], 4)
        self.assertEqual(set(tuning["fallbackByStat"]), set(mc.COUNT_STATS))
        for stat, comparison in tuning["fallbackComparison"].items():
            self.assertIn(comparison["selectedMode"],
                          ("boosted_poisson", "role_pooled_prior"))
            if comparison["boostedLogScore"] is not None:
                self.assertTrue(math.isfinite(comparison["boostedLogScore"]))
                self.assertTrue(math.isfinite(
                    comparison["rolePooledLogScore"]
                    if comparison["rolePooledLogScore"] is not None
                    else comparison["boostedLogScore"]))

    def _fixture_eval(self):
        data = fixture_dataset()
        train_cases, train_outcomes = synthetic_training_set(count=12)
        model = fit_small(train_cases, train_outcomes,
                          training_cutoff="2027-01-02")
        fitted = mc.fit_comparison_baselines(
            train_cases, train_outcomes, cutoff="2027-01-02")
        evaluation = mc.evaluate_counts_from_dataset(
            data, model, split="fixture_validation",
            training_split="fixture_validation",
            role_baseline=fitted["rolePooledGammaPoisson"],
            historical_baseline=fitted["historicalCountBaseline"],
            draw_count=32, bootstrap_replicates=20)
        return data, model, evaluation

    def test_evaluation_metrics_calibration_bootstrap_and_coverage(self):
        data, model, evaluation = self._fixture_eval()
        strict_loads(json.dumps(evaluation))
        self.assertEqual(evaluation["split"], "fixture_validation")
        self.assertEqual(evaluation["coverage"]["playedCasesEvaluated"], 11)
        self.assertEqual(evaluation["coverage"]["statusOverrideCasesExcluded"], 1)
        self.assertEqual(evaluation["coverage"]["nonPlayedCasesExcluded"], 3)
        self.assertEqual(
            set(evaluation["coverage"]["exposureSourceCounts"]),
            {"generated_pregame_exposure_fallback"})
        for stat in mc.COUNT_STATS:
            entry = evaluation["stats"][stat]
            self.assertEqual(entry["cases"], 11)
            for label in ("boostedCountHeadsCandidate",
                          "rolePooledGammaPoissonBaseline",
                          "historicalCountBaseline"):
                summary = entry["models"][label]
                for field in ("cases", "observedMean", "predictedMean",
                              "bias", "relativeBias", "meanAbsoluteError",
                              "crps", "logScore", "p1Plus", "p2Plus",
                              "calibration", "conditionalExpectedCount",
                              "p1PlusReliabilityBins",
                              "p2PlusReliabilityBins"):
                    self.assertIn(field, summary)
                self.assertTrue(math.isfinite(summary["crps"]))
                self.assertTrue(math.isfinite(summary["logScore"]))
                self.assertIn("slope", summary["calibration"])
                self.assertIn("intercept", summary["calibration"])
                bins = summary["conditionalExpectedCount"]
                self.assertIn("quantileBins", bins)
                self.assertIn("fixedMeanBins", bins)
                self.assertGreater(sum(item["cases"] for item in
                                       bins["quantileBins"]), 0)
                self.assertGreater(len(summary["p1PlusReliabilityBins"]), 0)
                self.assertGreater(len(summary["p2PlusReliabilityBins"]), 0)
            for threshold_key in ("p1Plus", "p2Plus"):
                for field in ("predictedMean", "observedRate", "bias", "brier"):
                    self.assertIn(field,
                                  entry["models"][
                                      "boostedCountHeadsCandidate"][
                                          threshold_key])
            boot = entry["pairedBootstrap"]
            for block_field in ("weekBlockBootstrap", "dateBootstrap"):
                self.assertIn(block_field, boot)
                metrics = boot[block_field]["metrics"]
                for key in ("crpsCandidateMinusRolePooled",
                            "logScoreCandidateMinusRolePooled",
                            "crpsCandidateMinusHistorical",
                            "logScoreCandidateMinusHistorical"):
                    self.assertIn(key, metrics)
                    self.assertIn("ciLower95", metrics[key])
                    self.assertIn("ciUpper95", metrics[key])
            subgroups = entry["subgroups"]
            for dimension in ("role", "history", "lead", "coverageStatus",
                              "usableForPlayedModeling"):
                self.assertIn(dimension, subgroups)
                self.assertGreater(len(subgroups[dimension]), 0)
        aggregate = evaluation["aggregateAcrossStats"]
        self.assertEqual(aggregate["statCount"], 6)
        self.assertIn("candidateMinusRolePooledGammaPoissonBaseline",
                      aggregate)
        self.assertIn("candidateMinusHistoricalCountBaseline", aggregate)
        # Steals and blocks carry separate calibrated P(1+)/P(2+) output.
        for stat in ("stl", "blk"):
            summary = evaluation["stats"][stat]["models"][
                "boostedCountHeadsCandidate"]
            self.assertGreater(summary["p1Plus"]["observedRate"], 0)
            self.assertGreaterEqual(summary["p2Plus"]["observedRate"], 0)
            for probability in ("p1Plus", "p2Plus"):
                for field in ("predictedMean", "observedRate", "bias", "brier"):
                    self.assertTrue(math.isfinite(summary[probability][field]))
        # Fixture steals include a 2+ game, so P(2+) calibration is exercised.
        self.assertGreater(
            evaluation["stats"]["stl"]["models"][
                "boostedCountHeadsCandidate"]["p2Plus"]["observedRate"], 0)
        # Reserved diagnostic is labeled diagnostic-only, never a claim.
        train_cases, train_outcomes = synthetic_training_set(count=12)
        synthetic_baselines = mc.fit_comparison_baselines(
            train_cases, train_outcomes, cutoff="2027-01-02")
        diagnostic = mc.evaluate_counts_from_dataset(
            data, model, split="fixture_validation",
            training_split="fixture_validation",
            role_baseline=synthetic_baselines["rolePooledGammaPoisson"],
            historical_baseline=synthetic_baselines["historicalCountBaseline"],
            draw_count=8, bootstrap_replicates=5)
        diagnostic_eval = mc.evaluate_count_heads(
            model, data["cases"], data["outcomes"],
            split_name="reserved_diagnostic",
            role_baseline=synthetic_baselines["rolePooledGammaPoisson"],
            historical_baseline=synthetic_baselines["historicalCountBaseline"],
            baseline_cutoff="2027-01-02", draw_count=8,
            bootstrap_replicates=5)
        self.assertIn("diagnostic_only",
                      diagnostic_eval["claimStatus"])

    def test_evaluation_uses_explicit_shared_exposure_when_covered(self):
        data = fixture_dataset()
        exposure = shared_exposure_payload()
        case = next(case for case in data["cases"]
                    if case["caseId"] == exposure["caseId"])
        train_cases, train_outcomes = synthetic_training_set(count=12)
        model = fit_small(train_cases, train_outcomes,
                          training_cutoff="2027-01-02")
        fitted = mc.fit_comparison_baselines(
            train_cases, train_outcomes, cutoff="2027-01-02")
        source = mc.normalize_exposure_source(exposure)
        single = mc.evaluate_count_heads(
            model, [case], data["outcomes"],
            split_name="development",
            role_baseline=fitted["rolePooledGammaPoisson"],
            historical_baseline=fitted["historicalCountBaseline"],
            baseline_cutoff="2027-01-02", draw_count=320,
            bootstrap_replicates=5, exposure_source=source)
        self.assertEqual(
            single["coverage"]["exposureSourceCounts"],
            {"explicit_shared_exposure_fixture": 1})
        prediction = model.predict_counts(case, exposure,
                                          seed=mc.case_seed_for(case))
        expected_mean = {
            stat: float(prediction["metadata"]["perStat"][stat][
                "predictedMean"])
            for stat in mc.COUNT_STATS
        }
        for stat in mc.COUNT_STATS:
            self.assertAlmostEqual(
                single["stats"][stat]["models"][
                    "boostedCountHeadsCandidate"]["predictedMean"],
                expected_mean[stat], places=10)
        # A single fixture cannot silently cover other evaluation cases.
        with self.assertRaises(ValueError):
            mc.evaluate_count_heads(
                model, data["cases"][:2], data["outcomes"],
                split_name="development",
                role_baseline=fitted["rolePooledGammaPoisson"],
                historical_baseline=fitted["historicalCountBaseline"],
                baseline_cutoff="2027-01-02", draw_count=8,
                bootstrap_replicates=5, exposure_source=source)
        # A mapping covering both cases evaluates normally.
        other = data["cases"][1]
        other_exposure = exposure_fixture(
            other, np.full(8, 24.0), seed=other["seed"] + 9)
        mapping = mc.normalize_exposure_source([
            exposure_fixture(case, np.full(8, 30.0), seed=case["seed"]),
            other_exposure])
        for entry in mapping["exposures"].values():
            self.assertEqual(entry["drawCount"], 8)
        covered = mc.evaluate_count_heads(
            model, [case, other], data["outcomes"],
            split_name="development",
            role_baseline=fitted["rolePooledGammaPoisson"],
            historical_baseline=fitted["historicalCountBaseline"],
            baseline_cutoff="2027-01-02", draw_count=8,
            bootstrap_replicates=5, exposure_source=mapping)
        self.assertEqual(
            covered["coverage"]["exposureSourceCounts"],
            {"explicit_shared_exposure_fixture": 2})


class MetricHelperTests(unittest.TestCase):
    def test_empirical_crps_and_metric_summaries(self):
        rng = np.random.default_rng(4)
        draws = rng.poisson(2.0, size=(5, 40))
        actuals = np.asarray([0.0, 1.0, 2.0, 4.0, 9.0])
        matrix = mc._empirical_crps_matrix(draws, actuals)
        for index in range(5):
            self.assertAlmostEqual(
                float(matrix[index]),
                mr.empirical_crps(draws[index], actuals[index]), places=12)
        self.assertEqual(mc._week_block("2026-01-01"), "2026-W01")
        weights = np.ones(5)
        predicted = np.asarray([0.5, 1.5, 2.0, 3.0, 5.0])
        p1 = np.asarray([0.4, 0.7, 0.9, 0.9, 0.99])
        p2 = np.asarray([0.1, 0.3, 0.5, 0.8, 0.9])
        logs = np.asarray([-1.0, -0.5, -0.7, -1.2, -2.0])
        crps = matrix
        summary = mc._summarize_stat_metrics(
            actuals, weights, predicted, p1, p2, logs, crps)
        self.assertAlmostEqual(summary["observedMean"], float(actuals.mean()))
        self.assertAlmostEqual(summary["predictedMean"], float(predicted.mean()))
        self.assertAlmostEqual(summary["bias"],
                               float(predicted.mean() - actuals.mean()))
        self.assertAlmostEqual(summary["crps"], float(crps.mean()))
        self.assertAlmostEqual(summary["logScore"], float(logs.mean()))
        self.assertAlmostEqual(summary["p1Plus"]["observedRate"],
                               float((actuals >= 1).mean()))
        self.assertIn("slope", summary["calibration"])
        self.assertTrue(len(summary["p1PlusReliabilityBins"]) >= 1)
        empty = mc._summarize_stat_metrics(
            np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
            np.zeros(0), np.zeros(0), np.zeros(0))
        self.assertEqual(empty["cases"], 0)
        self.assertIsNone(empty["bias"])

    def test_paired_bootstrap_wrapper_matches_shared(self):
        weights = np.asarray([1.0, 2.0, 1.0])
        dates = ["2026-01-01", "2026-01-02", "2026-01-09"]
        diffs = {
            "crps": np.asarray([-0.1, 0.2, -0.05]),
            "log": np.asarray([0.3, -0.1, 0.05]),
        }
        result = mc._paired_bootstrap(
            diffs, weights, dates, replicates=25, seed=123)
        self.assertIn("weekBlockBootstrap", result)
        self.assertIn("dateBootstrap", result)
        items = [{
            "date": dates[i], "weekBlock": mc._week_block(dates[i]),
            "weight": float(weights[i]),
            "diffs": {key: float(values[i])
                      for key, values in diffs.items()},
        } for i in range(3)]
        expected = mr.paired_block_bootstrap(items, replicates=25, seed=123)
        self.assertEqual(result, expected)
        strict_loads(json.dumps(result))


class CliTests(unittest.TestCase):
    def test_cli_fit_predict_fixture_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            train_cases, train_outcomes = synthetic_training_set(count=10)
            train_dir = tmp / "train_dataset"
            mf.write_feature_dataset(train_dir, train_cases, train_outcomes)
            artifact_dir = tmp / "model"
            fit_out = tmp / "fit_summary.json"
            proc = run_cli([
                "ml", "fit-counts",
                "--input", str(train_dir),
                "--artifact-dir", str(artifact_dir),
                "--output", str(fit_out),
                "--training-split", "training",
                "--max-iter", "4", "--min-samples-leaf", "2",
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            fit_stdout = strict_loads(proc.stdout)
            self.assertEqual(fit_stdout["candidateId"], mc.CANDIDATE_ID)
            self.assertEqual(fit_stdout["training"]["trainingCases"], 10)
            self.assertTrue(fit_out.exists())
            strict_loads(fit_out.read_text(encoding="utf-8"))
            self.assertTrue((artifact_dir / "artifact_manifest.json").exists())
            prediction_path = tmp / "fixture_predictions.json"
            summary_path = tmp / "fixture_summary.json"
            args = [
                "ml", "predict-counts-fixture",
                "--input", str(FIXTURE_DATASET),
                "--model-artifact", str(artifact_dir),
                "--exposure", str(EXPOSURE_FIXTURE_PATH),
                "--output", str(prediction_path),
                "--summary-output", str(summary_path),
            ]
            first = run_cli(args)
            self.assertEqual(first.returncode, 0, first.stderr)
            summary_stdout = strict_loads(first.stdout)
            self.assertTrue(summary_stdout["componentValidation"]["allValid"])
            self.assertEqual(summary_stdout["caseCount"], 15)
            self.assertEqual(len(
                summary_stdout["casesUsingSharedExposureFixture"]), 1)
            first_payload = strict_loads(prediction_path.read_text(
                encoding="utf-8"))
            first_summary = strict_loads(summary_path.read_text(
                encoding="utf-8"))
            second = run_cli(args)
            self.assertEqual(second.returncode, 0, second.stderr)
            second_payload = strict_loads(prediction_path.read_text(
                encoding="utf-8"))
            self.assertEqual(first_payload, second_payload)
            self.assertEqual(first_payload["summary"]["casesPayloadSha256"],
                             second_payload["summary"]["casesPayloadSha256"])
            self.assertEqual(first_summary["casesPayloadSha256"],
                             second_payload["summary"]["casesPayloadSha256"])
            self.assertEqual(strict_loads(second.stdout), summary_stdout)
            self.assertNotIn("NaN", prediction_path.read_text(encoding="utf-8"))
            self.assertNotIn("Infinity", prediction_path.read_text(
                encoding="utf-8"))

    def test_cli_evaluate_counts_on_disjoint_synthetic_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            artifact_dir = tmp / "model"
            training_cases, training_outcomes = synthetic_training_set(
                count=8)
            train_dir = tmp / "train_dataset"
            mf.write_feature_dataset(
                train_dir, training_cases, training_outcomes)
            proc = run_cli([
                "ml", "fit-counts",
                "--input", str(train_dir),
                "--artifact-dir", str(artifact_dir),
                "--training-split", "training",
                "--max-iter", "3", "--min-samples-leaf", "2",
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            # Build a tiny disjoint two-split dataset.
            eval_cases, eval_outcomes = synthetic_training_set(
                count=4, all_zero_stat=None)
            for index, case in enumerate(eval_cases):
                day = (date(2026, 3, 1) + timedelta(days=index)).isoformat()
                old_outcome_id = case["outcomeId"]
                new_outcome_id = f"{day}|EG{index}|EP{index}"
                case.update({
                    "caseId": f"{day}T12:00:00+00:00|{day}|EP{index}|EG{index}",
                    "outcomeId": new_outcome_id,
                    "playerId": f"EP{index}", "gameId": f"EG{index}",
                    "origin": f"{day}T12:00:00+00:00", "targetDate": day,
                    "split": "development", "seed": 9000 + index,
                })
                outcome = copy.deepcopy(eval_outcomes[old_outcome_id])
                outcome.update({
                    "outcomeId": new_outcome_id, "targetDate": day,
                    "playerId": f"EP{index}", "gameId": f"EG{index}",
                })
                eval_outcomes[new_outcome_id] = outcome
            eval_outcomes = {key: eval_outcomes[key]
                             for key in {case["outcomeId"]
                                         for case in eval_cases}}
            dataset_dir = tmp / "dataset"
            mf.write_feature_dataset(
                dataset_dir, training_cases + eval_cases,
                {**training_outcomes, **eval_outcomes})
            eval_out = tmp / "evaluation.json"
            proc = run_cli([
                "ml", "evaluate-counts",
                "--input", str(dataset_dir),
                "--model-artifact", str(artifact_dir),
                "--split", "development",
                "--training-split", "training",
                "--draw-count", "8", "--bootstrap-replicates", "5",
                "--output", str(eval_out),
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = strict_loads(proc.stdout)
            self.assertEqual(result["split"], "development")
            self.assertEqual(result["coverage"]["playedCasesEvaluated"], 4)
            self.assertTrue(eval_out.exists())
            strict_loads(eval_out.read_text(encoding="utf-8"))
            self.assertEqual(result["protocol"]["drawCount"], 8)
            self.assertIn("candidateMinusRolePooledGammaPoissonBaseline",
                          result["aggregateAcrossStats"])

    def test_existing_ml_commands_remain_available(self):
        proc = run_cli(["ml", "validate-exposure", "--file",
                        str(EXPOSURE_FIXTURE_PATH)])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = strict_loads(proc.stdout)
        self.assertTrue(payload["valid"])
        help_proc = run_cli(["ml", "--help"])
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        for command in ("tune-counts", "fit-counts", "evaluate-counts",
                        "predict-counts-fixture", "replay-baseline",
                        "validate-exposure"):
            self.assertIn(command, help_proc.stdout)


# Ml counts case eligibility

FIXED_TIMESTAMP = "2026-12-22T00:00:00+00:00"
CUTOFF = "2025-12-20"
TINY_HGB_PARAMS = {"max_iter": 2, "min_samples_leaf": 2}
TINY_HGB_GRID = ({"max_leaf_nodes": 3, "min_samples_leaf": 2},)
TINY_SHAPE_GRID = (2.0, 10.0, math.inf)


def _run_count_eligibility_cli(args, *, timeout=240):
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
        ok_proc = _run_count_eligibility_cli([
            "ml", "verify-counts-oof", "--bundle", str(bundle_dir)])
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
        bad_proc = _run_count_eligibility_cli([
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
            proc = _run_count_eligibility_cli([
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
            real_proc = _run_count_eligibility_cli([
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
