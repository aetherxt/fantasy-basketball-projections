"""Regression tests for the Task 2 online-role evaluation module."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import model
from . import online_role_eval as oe


def _quarter_for(minutes):
    cells = []
    remaining = float(minutes)
    for index in range(4):
        value = max(0.0, min(remaining, 12.0))
        cells.append({"seconds": round(value * 60.0, 3),
                      "attempts": [0, 0, 0], "makes": [0, 0, 0]})
        remaining -= value
    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    return cells


def _played_row(day, *, player="p1", team="T1", minutes=28.0, fga=12,
                fg3a=4, fgm=6, fg3m=2, fta=4, ftm=3, ast=4, oreb=1,
                dreb=5, stl=1, blk=0, tov=2, game=None):
    game = game or f"g{day.isoformat()}"
    return {
        "player": player, "team": team, "game": game, "date": day.isoformat(),
        "status": "played", "min": float(minutes), "fga": fga, "fg3a": fg3a,
        "fgm": fgm, "fg3m": fg3m, "fta": fta, "ftm": ftm,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
        "ast": ast, "oreb": oreb, "dreb": dreb, "stl": stl, "blk": blk,
        "tov": tov, "pf": 2, "tf": 0, "ff": 0,
        "quarter": _quarter_for(minutes), "disciplineVerified": True,
    }


def _prior_pool(rows):
    league_rates = {
        "fga2": 0.16, "fga3": 0.06, "fta": 0.06, "ast": 0.07, "oreb": 0.05,
        "dreb": 0.11, "stl": 0.03, "blk": 0.02, "tov": 0.04,
        "pf": 0.09, "tf": 0.0, "ff": 0.0,
    }
    return {
        "priors": {
            "version": "role-cohorts-1", "cohorts": [],
            "league": {"rates": league_rates,
                       "conversion": {"fg2": 0.5, "fg3": 0.35, "ft": 0.78}},
            "through": "2026-01-09",
        },
        "pools": {
            None: {
                "rows": list(rows),
                "weights": np.ones(len(rows), dtype=float) / len(rows),
                "minutesMean": 24.0, "minutesStd": 8.0,
                "trainingPlayers": 5,
            }
        },
        "rookiePool": None,
        "rookiePoolStatus": "fallback_league_pool",
    }


PARAMS = {
    "minutesHalfLifeDays": 14, "minutesPriorGames": 4,
    "rateHalfLifeDays": 28, "ratePriorMinutes": 120,
    "conversionHalfLifeDays": 300, "conversionPriorAttempts": 50,
    "sigmaS0": 3, "sigmaS1": 15,
    "returnHalfLifeMultiplier": 3.0, "returnExtraSigma": 2.5,
    "returnSigmaDecay": 0.6,
}


def _played_rows(start=date(2025, 12, 1), count=12, minutes=28.0):
    rows = []
    for index in range(count):
        day = start + timedelta(days=index)
        value = minutes + (index % 3) - 1
        rows.append(_played_row(day, minutes=value, game=f"g{index}"))
    return rows


def _draw_digest(result):
    payload = {
        "scores": [round(float(v), 6) for v in result["_draws"]],
        "minutes": [round(float(v), 6) for v in result["_minutesDraws"]],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class OnlineRoleEvalTests(unittest.TestCase):
    def test_fast_scorer_matches_model_score(self):
        lines = [
            _played_row(date(2026, 1, 1), minutes=30),
            {**_played_row(date(2026, 1, 2), minutes=38, fga=24, fgm=15,
                           fg3a=9, fg3m=5, fta=8, ftm=6, ast=15, oreb=4,
                           dreb=9, stl=2, blk=1, tov=2)},
        ]
        fast = oe.fast_score_lines(lines, oe.PRIMARY_WEIGHTS)
        slow = np.asarray([model.score(line, oe.PRIMARY_WEIGHTS)
                           for line in lines])
        np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-9)

    def test_profile_forecast_is_coherent_and_online_moves_after_anchor(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        fixed_rows = rows[:10]
        anchor = rows[9]["date"]
        fixed_profile = oe.build_pooled_profile(
            fixed_rows, "2026-01-16", "T1", pool, PARAMS,
            as_of_date=anchor, arm_label="pooled_fixed")
        updated = rows + [
            _played_row(date(2026, 1, 13), minutes=38, game="late1"),
            _played_row(date(2026, 1, 15), minutes=41, game="late2"),
        ]
        online_profile = oe.build_pooled_profile(
            updated, "2026-01-16", "T1", pool, PARAMS,
            as_of_date="2026-01-16", arm_label="online_update")
        self.assertIsNotNone(fixed_profile)
        self.assertIsNotNone(online_profile)
        self.assertGreater(
            online_profile["onlineRoleMetadata"]["mHat"],
            fixed_profile["onlineRoleMetadata"]["mHat"])
        result = oe.simulate_profile(
            online_profile, player_id="p1", team="T1",
            game={"gameId": "target", "targetDate": "2026-01-16"},
            weights=oe.PRIMARY_WEIGHTS, seed=17)
        self.assertEqual(result["forecastBasis"], "assumes_playing")
        self.assertEqual(len(result["_draws"]), oe.DRAW_COUNT)
        self.assertEqual(len(result["_minutesDraws"]), oe.DRAW_COUNT)
        lines = result["_research"]["lines"]
        self.assertEqual(len(lines), oe.DRAW_COUNT)
        for line in lines[:20]:
            self.assertLessEqual(line["fgm"], line["fga"])
            self.assertLessEqual(line["fg3m"], line["fg3a"])
            self.assertLessEqual(line["ftm"], line["fta"])
            self.assertEqual(
                line["pts"],
                2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"]
                + line["ftm"])
        summary = oe.opportunity_summary(lines)
        self.assertIn("fgaMean", summary)
        self.assertGreaterEqual(summary["fgaMean"], 0.0)

    def test_recent_profile_forecasts(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        params = {
            "minutesHalfLifeDays": 14, "minutesPriorGames": 4,
            "rateHalfLifeDays": 14, "ratePriorMinutes": 60,
            "conversionHalfLifeDays": 300, "conversionPriorAttempts": 25,
            "sigmaS0": 3, "sigmaS1": 15,
            "longRunHalfLifeDays": 365.0,
            "longRunMinutesPriorGames": 4.0,
            "longRunRatePriorMinutes": 120.0,
            "longRunConversionPriorAttempts": 50.0,
        }
        profile = oe.build_recent_profile(
            rows, "2026-01-16", "T1", pool, params)
        self.assertIsNotNone(profile)
        result = oe.simulate_profile(
            profile, player_id="p1", team="T1",
            game={"gameId": "target", "targetDate": "2026-01-16"},
            weights=oe.PRIMARY_WEIGHTS, seed=19)
        self.assertEqual(result["forecastBasis"], "assumes_playing")
        self.assertEqual(len(result["_draws"]), oe.DRAW_COUNT)

    # -- Fix 5: empty-history prior exposure enters exactly once -----------

    def test_zero_history_prior_contributes_exposure_once(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        prior_rates = pool["priors"]["league"]["rates"]
        prior_conv = pool["priors"]["league"]["conversion"]
        e0 = float(PARAMS["ratePriorMinutes"])
        a0 = float(PARAMS["conversionPriorAttempts"])
        profile = oe.build_pooled_profile(
            [], "2026-01-16", "T1", pool, PARAMS,
            as_of_date="2026-01-16", arm_label="online_update")
        self.assertIsNotNone(profile)
        metadata = profile["onlineRoleMetadata"]
        self.assertEqual(metadata["rowsUsed"], 0)
        self.assertEqual(metadata["exposureWeight"], 0.0)
        self.assertEqual(metadata["rateExposureMinutes"], 0.0)
        self.assertEqual(metadata["version"], oe.EVAL_VERSION)
        self.assertEqual(metadata["version"], "online-role-eval-2")
        self.assertEqual(metadata["priorUpdateRule"], oe.PRIOR_UPDATE_RULE)
        self.assertEqual(oe.PRIOR_UPDATE_RULE, "v2_single_empty")
        # Zero personal rows: minutes mean is the prior mean and sigma uses
        # only the prior-games shrinkage denominator (unchanged by Fix 5).
        self.assertAlmostEqual(metadata["mHat"], 24.0, places=8)
        expected_sigma = math.sqrt(3.0 ** 2 + 15.0 ** 2 / 4.0)
        self.assertAlmostEqual(metadata["sigma"], expected_sigma, places=4)
        # Rates equal the prior per-minute rates exactly (prior enters once:
        # (0 + e0*prior) / (0 + e0) = prior), not 2x.
        expected_rates = np.asarray(
            [prior_rates["fga2"], prior_rates["fga3"], prior_rates["fta"]])
        np.testing.assert_allclose(np.asarray(profile["rates"])[0],
                                   expected_rates, atol=1e-12)
        np.testing.assert_allclose(
            np.asarray(profile["rates"]),
            np.tile(expected_rates, (5, 1)), atol=1e-12)
        # Conversion likewise enters its prior exposure once.
        expected_conv = np.asarray(
            [prior_conv["fg2"], prior_conv["fg3"], prior_conv["ft"]])
        np.testing.assert_allclose(np.asarray(profile["conversion"])[0],
                                   expected_conv, atol=1e-12)
        # Count parameters: shape = e0 * prior_rate (once), beta = e0, so the
        # expected count mean shape/beta is exactly the prior rate.
        for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
            shape, beta = profile["countParameters"][stat]
            self.assertAlmostEqual(shape, e0 * prior_rates[stat], places=10,
                                   msg=stat)
            self.assertAlmostEqual(beta, e0, places=10, msg=stat)
            self.assertAlmostEqual(shape / beta, prior_rates[stat], places=12,
                                   msg=stat)
        self.assertAlmostEqual(a0, 50.0)

    def test_legacy_rule_reproduces_archived_double_count(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        prior_rates = pool["priors"]["league"]["rates"]
        prior_conv = pool["priors"]["league"]["conversion"]
        e0 = float(PARAMS["ratePriorMinutes"])
        legacy = oe.build_pooled_profile(
            [], "2026-01-16", "T1", pool, PARAMS,
            as_of_date="2026-01-16", arm_label="online_update",
            prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE)
        metadata = legacy["onlineRoleMetadata"]
        self.assertEqual(metadata["version"], oe.LEGACY_EVAL_VERSION)
        self.assertEqual(metadata["version"], "online-role-eval-1")
        self.assertEqual(metadata["priorUpdateRule"],
                         oe.LEGACY_PRIOR_UPDATE_RULE)
        self.assertEqual(oe.LEGACY_PRIOR_UPDATE_RULE, "v1_double_empty")
        # The archived empty-history rule adds the prior pseudo-counts twice:
        # rates = (e0*prior + e0*prior) / e0 = 2*prior, count shapes 2*e0*prior.
        np.testing.assert_allclose(
            np.asarray(legacy["rates"])[0],
            2.0 * np.asarray([prior_rates["fga2"], prior_rates["fga3"],
                              prior_rates["fta"]]), atol=1e-12)
        for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
            shape, beta = legacy["countParameters"][stat]
            self.assertAlmostEqual(shape, 2.0 * e0 * prior_rates[stat],
                                   places=10, msg=stat)
            self.assertAlmostEqual(beta, e0, places=10, msg=stat)
            self.assertAlmostEqual(shape / beta, 2.0 * prior_rates[stat],
                                   places=12, msg=stat)
        # Conversion was never double-counted in v1 and is unchanged.
        np.testing.assert_allclose(
            np.asarray(legacy["conversion"])[0],
            np.asarray([prior_conv["fg2"], prior_conv["fg3"], prior_conv["ft"]]),
            atol=1e-12)
        self.assertAlmostEqual(metadata["mHat"], 24.0, places=8)
        # Legacy empty-history draws reproduce the pre-Fix-5 baseline digest
        # byte-for-byte; corrected v2 draws differ (lower prior rate level).
        game = {"gameId": "target", "targetDate": "2026-01-16"}
        legacy_draws = oe.simulate_profile(
            legacy, player_id="p1", team="T1", game=game,
            weights=oe.PRIMARY_WEIGHTS, seed=20261230)
        corrected = oe.build_pooled_profile(
            [], "2026-01-16", "T1", pool, PARAMS,
            as_of_date="2026-01-16", arm_label="online_update")
        corrected_draws = oe.simulate_profile(
            corrected, player_id="p1", team="T1", game=game,
            weights=oe.PRIMARY_WEIGHTS, seed=20261230)
        self.assertEqual(_draw_digest(legacy_draws),
                         "a5398673891cf2fcb263b58c95bf7b12ce680f97882d5906f8640622792e9d2d")
        self.assertEqual(_draw_digest(corrected_draws),
                         "7c6a274f4f78da58dbfef3890d61b9f9b2c94a8fbf001c312f2b38c82e32f7ae")
        # Minutes dispersion is untouched by the prior-rule change.
        np.testing.assert_array_equal(legacy_draws["_minutesDraws"],
                                      corrected_draws["_minutesDraws"])

    def test_populated_history_parity_with_pre_fix_baseline(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        game = {"gameId": "target", "targetDate": "2026-01-16"}
        # Golden numbers captured from the pre-Fix-5 implementation
        # (commit c6a4104) for common populated-history profiles.  The
        # shrinkage formula for populated rows must be mathematically
        # unchanged: prior contributes its e0 exposure once in numerator and
        # denominator.
        golden = {
            "populated_full": {
                "rows": rows, "kwargs": {},
                "meta": {"mHat": 25.1724, "sigma": 6.9927,
                         "exposureWeight": 1.6393,
                         "rateExposureMinutes": 123.8116},
                "rates": [0.223754356864, 0.102033512744, 0.102033512744],
                "conversion": [0.5, 0.419968877422, 0.766006224516],
                "counts": {
                    "ast": [26.076955227354, 243.811612069957],
                    "blk": [2.4, 243.811612069957],
                    "dreb": [35.296194034193, 243.811612069957],
                    "oreb": [10.419238806839, 243.811612069957],
                    "stl": [8.019238806839, 243.811612069957],
                    "tov": [13.638477613677, 243.811612069957]},
                "drawDigest":
                    "cc76dff7d46cbe59ecbcc1ed4337739f461e3c15c3bfec1fdc851fada2e766ae",
            },
            "thin_two_rows": {
                "rows": rows[:2], "kwargs": {},
                "meta": {"mHat": 24.1754, "sigma": 7.9019,
                         "exposureWeight": 0.2103,
                         "rateExposureMinutes": 17.8369},
                "rates": [0.176931950295, 0.071054094864, 0.071054094864],
                "conversion": [0.5, 0.368884978965, 0.776223004207],
                "counts": {
                    "ast": [10.993877795025, 137.836922892734],
                    "blk": [2.4, 137.836922892734],
                    "dreb": [16.442347243781, 137.836922892734],
                    "oreb": [6.648469448756, 137.836922892734],
                    "stl": [4.248469448756, 137.836922892734],
                    "tov": [6.096938897513, 137.836922892734]},
                "drawDigest":
                    "33d3551cfbfc9b9ca0f4d91bad73197807ecd91c6b2addca5808a827ade15b70",
            },
            "return_ten_rows": {
                "rows": rows[:10], "kwargs": {"return_case": True},
                "meta": {"mHat": 26.1769, "sigma": 6.334,
                         "exposureWeight": 5.0471,
                         "rateExposureMinutes": 198.1624},
                "rates": [0.238929446033, 0.111921406436, 0.111921406436],
                "conversion": [0.5, 0.415485185714, 0.766902962857],
                "counts": {
                    "ast": [36.809187628462, 318.162438825168],
                    "blk": [2.4, 318.162438825168],
                    "dreb": [48.711484535578, 318.162438825168],
                    "oreb": [13.102296907116, 318.162438825168],
                    "stl": [10.702296907116, 318.162438825168],
                    "tov": [19.004593814231, 318.162438825168]},
                "drawDigest":
                    "2551ff99e9e9956b9c3b7d416ab326f9db766cdb8183d502478d41191ddfe70b",
            },
        }
        for name, spec in golden.items():
            corrected = oe.build_pooled_profile(
                spec["rows"], "2026-01-16", "T1", pool, PARAMS,
                as_of_date="2026-01-16", arm_label="online_update",
                **spec["kwargs"])
            legacy = oe.build_pooled_profile(
                spec["rows"], "2026-01-16", "T1", pool, PARAMS,
                as_of_date="2026-01-16", arm_label="online_update",
                prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE,
                **spec["kwargs"])
            for label, profile in (("v2", corrected), ("legacy", legacy)):
                metadata = profile["onlineRoleMetadata"]
                for key, expected in spec["meta"].items():
                    self.assertAlmostEqual(metadata[key], expected, places=4,
                                           msg=f"{name}:{label}:{key}")
                np.testing.assert_allclose(
                    np.asarray(profile["rates"])[0],
                    np.asarray(spec["rates"]), atol=1e-12,
                    err_msg=f"{name}:{label}:rates")
                np.testing.assert_allclose(
                    np.asarray(profile["conversion"])[0],
                    np.asarray(spec["conversion"]), atol=1e-12,
                    err_msg=f"{name}:{label}:conversion")
                for stat, expected in spec["counts"].items():
                    shape, beta = profile["countParameters"][stat]
                    self.assertAlmostEqual(shape, expected[0], places=9,
                                           msg=f"{name}:{label}:{stat}:shape")
                    self.assertAlmostEqual(beta, expected[1], places=9,
                                           msg=f"{name}:{label}:{stat}:beta")
                result = oe.simulate_profile(
                    profile, player_id="p1", team="T1", game=game,
                    weights=oe.PRIMARY_WEIGHTS, seed=20261230)
                self.assertEqual(_draw_digest(result), spec["drawDigest"],
                                 f"{name}:{label}:draws")
            # Both rules are identical for populated history on every numeric
            # profile field (only the metadata version/rule labels differ).
            for key in ("rates", "conversion", "countParameters"):
                left = np.asarray(corrected[key]) if key != "countParameters" \
                    else sorted((k, float(v[0]), float(v[1]))
                                for k, v in corrected[key].items())
                right = np.asarray(legacy[key]) if key != "countParameters" \
                    else sorted((k, float(v[0]), float(v[1]))
                                for k, v in legacy[key].items())
                if key == "countParameters":
                    self.assertEqual(left, right, f"{name}:{key}")
                else:
                    np.testing.assert_array_equal(left, right,
                                                  err_msg=f"{name}:{key}")
            self.assertEqual(corrected["onlineRoleMetadata"]["version"],
                             oe.EVAL_VERSION)
            self.assertEqual(legacy["onlineRoleMetadata"]["version"],
                             oe.LEGACY_EVAL_VERSION)

    def test_prior_update_rule_validation_and_recent_version_label(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        with self.assertRaises(ValueError):
            oe.build_pooled_profile(
                [], "2026-01-16", "T1", pool, PARAMS,
                prior_update_rule="unknown-rule")
        self.assertEqual(oe.resolve_prior_update_rule(), oe.PRIOR_UPDATE_RULE)
        self.assertEqual(oe.resolve_prior_update_rule(None),
                         oe.PRIOR_UPDATE_RULE)
        self.assertEqual(
            oe.resolve_prior_update_rule(oe.LEGACY_PRIOR_UPDATE_RULE),
            oe.LEGACY_PRIOR_UPDATE_RULE)
        with self.assertRaises(ValueError):
            oe.resolve_prior_update_rule("v9")
        # recent_workload has no empty-history double count: its numbers are
        # identical under both rule labels; only the metadata version differs.
        recent_params = {
            "minutesHalfLifeDays": 14, "minutesPriorGames": 4,
            "rateHalfLifeDays": 14, "ratePriorMinutes": 60,
            "conversionHalfLifeDays": 300, "conversionPriorAttempts": 25,
            "sigmaS0": 3, "sigmaS1": 15,
            "longRunHalfLifeDays": 365.0,
            "longRunMinutesPriorGames": 4.0,
            "longRunRatePriorMinutes": 120.0,
            "longRunConversionPriorAttempts": 50.0,
        }
        current = oe.build_recent_profile([], "2026-01-16", "T1", pool,
                                          recent_params)
        legacy = oe.build_recent_profile(
            [], "2026-01-16", "T1", pool, recent_params,
            prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE)
        self.assertEqual(current["onlineRoleMetadata"]["version"],
                         oe.EVAL_VERSION)
        self.assertEqual(legacy["onlineRoleMetadata"]["version"],
                         oe.LEGACY_EVAL_VERSION)
        prior_rates = pool["priors"]["league"]["rates"]
        np.testing.assert_allclose(
            np.asarray(current["rates"])[0],
            np.asarray([prior_rates["fga2"], prior_rates["fga3"],
                        prior_rates["fta"]]), atol=1e-12)
        np.testing.assert_allclose(current["rates"], legacy["rates"],
                                   atol=0)
        np.testing.assert_allclose(current["conversion"],
                                   legacy["conversion"], atol=0)
        for stat in current["countParameters"]:
            self.assertEqual(current["countParameters"][stat],
                             legacy["countParameters"][stat])

    def test_dispersion_transform_is_paired_at_one_and_widens(self):
        rows = _played_rows()
        pool = _prior_pool(rows)
        profile = oe.build_pooled_profile(
            rows, "2026-01-16", "T1", pool, PARAMS,
            as_of_date="2026-01-16", arm_label="online_update")
        result = oe.simulate_profile(
            profile, player_id="p1", team="T1",
            game={"gameId": "target", "targetDate": "2026-01-16"},
            weights=oe.PRIMARY_WEIGHTS, seed=23)
        base_lines = result["_research"]["lines"]
        base_minutes = np.asarray(result["_minutesDraws"], dtype=float)
        same_lines, same_minutes, same_scores = oe.dispersion_lines(
            base_lines, base_minutes, profile, 1.0, seed=23)
        np.testing.assert_allclose(same_minutes, base_minutes)
        np.testing.assert_allclose(same_scores, result["_draws"])
        lines, minutes, scores = oe.dispersion_lines(
            base_lines, base_minutes, profile, 1.4, seed=23)
        self.assertGreater(float(np.std(minutes)), float(np.std(base_minutes)))
        self.assertAlmostEqual(float(np.median(minutes)),
                               float(np.median(base_minutes)), delta=1.5)
        self.assertEqual(len(scores), oe.DRAW_COUNT)
        self.assertTrue(np.all(np.isfinite(scores)))
        for line in lines[:20]:
            self.assertEqual(
                line["pts"],
                2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"]
                + line["ftm"])

    def test_bios_from_year_fallback_and_season_year(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bios.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "playerId": "a", "firstSeasonYear": 2025,
                    "fromYear": 2025}) + "\n")
                handle.write(json.dumps({
                    "playerId": "b", "firstSeasonYear": None,
                    "fromYear": 2026}) + "\n")
                handle.write(json.dumps({
                    "playerId": "c", "error": "missing"}) + "\n")
            bios = oe.load_bios(path)
            self.assertEqual(bios, {"a": 2025, "b": 2026})
        self.assertEqual(oe.season_year("2025-10-21"), 2025)
        self.assertEqual(oe.season_year("2026-04-15"), 2025)
        self.assertEqual(oe.season_year("2026-10-21"), 2026)

    def test_rookie_pool_selection_uses_first_career_games_only(self):
        bios = {}
        final_rows = {}
        for index in range(12):
            pid = f"r{index}"
            bios[pid] = 2025
            first = date(2025, 10, 21 + index % 5)
            rows = []
            for game in range(12):
                day = first + timedelta(days=game * 2)
                rows.append(_played_row(day, player=pid,
                                        minutes=22.0 + game, game=f"{pid}-{game}"))
            final_rows[pid] = rows
        pool = oe.fit_rookie_pool(
            final_rows, bios, date(2026, 1, 9),
            league_rates={"fga2": 0.16, "fga3": 0.06, "fta": 0.06,
                          "ast": 0.07, "oreb": 0.05, "dreb": 0.11,
                          "stl": 0.03, "blk": 0.02, "tov": 0.04},
            league_conversion={"fg2": 0.5, "fg3": 0.35, "ft": 0.78},
            max_games=10, minimum_rows=50)
        self.assertIsNotNone(pool)
        self.assertEqual(pool["trainingPlayers"], 12)
        self.assertLessEqual(pool["rowCount"], 120)


if __name__ == "__main__":
    unittest.main()
