"""Regression tests for opportunity and matchup rates."""
from __future__ import annotations

from datetime import date
from datetime import timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import http.client
import importlib
import json
import math
import tempfile
import threading
import unittest
import warnings

import numpy as np

from . import history_aggregates
from . import ml_counts as mc
from . import ml_counts_oof as mo
from . import ml_replay as mr
from . import model
from . import opportunity_denominator as od
from . import player_outputs
from . import replay_origin
from . import service
from .context import TeamHistory
from .context import teammate_roles
from .service import _save_appearances
from .service import _save_team_games
from .service import connect
from .service import pack
from .test_ml_counts_oof import FIXED_TIMESTAMP
from .test_ml_counts_oof import fit_fold_for_tests
from .test_replay_origin import STANDARD_WEIGHTS
from .test_replay_origin import make_row


# Matchup reference rates

# Exact positive-denominator control output captured from the unmodified
# baseline for these rows (five prior games per team; DEN vs LAL).
CONTROL = {
    "estimatedPace": 101.0,
    "opponentDefensiveRating": 109.5,
    "opponentTurnoversPer100": 15.5,
    "opponentMissedFGPer100": 42.8,
    "sampleGames": [5, 5],
    "through": "2026-12-05",
    "attempts": 1.0010502861777921,
    "freeThrows": 1.0102646596431586,
    "rebounds": 0.9944359066526895,
    "assists": 1.0014707094523516,
    "steals": 1.0105971624488983,
    "turnovers": 1.0,
}


def team_rows(*, opp_fta=(20.0, 24.0), opp_tov=(14.0, 16.0),
               opp_misses=(45.0, 42.0), pace=(100.0, 102.0),
               def_rating=(108.0, 110.0), off_rating=(114.0, 115.0),
               count=5, start_day=1, mutate=None):
    rows = []
    for side, (team, opponent) in enumerate((("DEN", "LAL"), ("LAL", "DEN"))):
        for offset in range(count):
            day = date(2026, 12, start_day) + timedelta(days=offset)
            row = {
                "game": f"{team}-{offset}",
                "date": day.isoformat(),
                "team": team,
                "opponent": opponent,
                "pace": pace[side],
                "off_rating": off_rating[side],
                "def_rating": def_rating[side],
                "opp_tov_per100": opp_tov[side],
                "opp_misses_per100": opp_misses[side],
                "opp_fta_per100": opp_fta[side],
            }
            if mutate is not None:
                row.update(mutate(side, row) or {})
            rows.append(row)
    return rows


def assert_finite_tree(test, value, path="context"):
    if isinstance(value, dict):
        for key, item in value.items():
            assert_finite_tree(test, item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_finite_tree(test, item, f"{path}[{index}]")
    elif isinstance(value, bool) or value is None or isinstance(value, str):
        return
    elif isinstance(value, (int, float)):
        test.assertFalse(isinstance(value, complex), path)
        test.assertTrue(math.isfinite(float(value)), f"{path}={value!r}")
    else:
        test.fail(f"{path}: unexpected type {type(value).__name__}")


class D33bMatchupReferenceRateTest(unittest.TestCase):
    def assert_neutral(self, context, factor, reason):
        self.assertEqual(context[factor], 1.0)
        self.assertIn(factor, context["missingAdjustments"])
        self.assertEqual(context["adjustmentReasons"][factor], reason)
        assert_finite_tree(self, context)

    def test_normal_positive_control_unchanged_adjustments(self):
        context = TeamHistory(team_rows()).context("DEN", "LAL", "2026-12-07")
        self.assertEqual(context, CONTROL)
        self.assertNotIn("missingAdjustments", context)
        self.assertNotIn("adjustmentReasons", context)
        json.dumps(context, allow_nan=False)

    def test_zero_free_throw_reference_is_neutral_with_reason(self):
        context = TeamHistory(team_rows(opp_fta=(0.0, 0.0))).context(
            "DEN", "LAL", "2026-12-07")
        self.assert_neutral(context, "freeThrows", "league_reference_zero")
        self.assertEqual(context["missingAdjustments"], ["freeThrows"])
        for key in ("estimatedPace", "opponentDefensiveRating",
                    "opponentTurnoversPer100", "opponentMissedFGPer100",
                    "sampleGames", "through", "attempts", "rebounds",
                    "assists", "steals", "turnovers"):
            self.assertEqual(context[key], CONTROL[key], key)
        json.dumps(context, allow_nan=False)

    def test_zero_turnover_reference_is_neutral_with_reason(self):
        context = TeamHistory(team_rows(opp_tov=(0.0, 0.0))).context(
            "DEN", "LAL", "2026-12-07")
        self.assert_neutral(context, "steals", "league_reference_zero")
        self.assertEqual(context["missingAdjustments"], ["steals"])
        self.assertEqual(context["opponentTurnoversPer100"], 0.0)
        for key in ("estimatedPace", "opponentDefensiveRating",
                    "opponentMissedFGPer100", "attempts", "freeThrows",
                    "rebounds", "assists", "turnovers"):
            self.assertEqual(context[key], CONTROL[key], key)
        json.dumps(context, allow_nan=False)

    def test_zero_missed_field_goal_reference_is_neutral_with_reason(self):
        context = TeamHistory(team_rows(opp_misses=(0.0, 0.0))).context(
            "DEN", "LAL", "2026-12-07")
        self.assert_neutral(context, "rebounds", "league_reference_zero")
        self.assertEqual(context["missingAdjustments"], ["rebounds"])
        self.assertEqual(context["opponentMissedFGPer100"], 0.0)
        for key in ("estimatedPace", "opponentDefensiveRating",
                    "opponentTurnoversPer100", "attempts", "freeThrows",
                    "assists", "steals", "turnovers"):
            self.assertEqual(context[key], CONTROL[key], key)
        json.dumps(context, allow_nan=False)

    def test_zero_and_negative_pace_or_def_rating_references_never_divide(self):
        zero_pace = TeamHistory(team_rows(pace=(0.0, 0.0))).context(
            "DEN", "LAL", "2026-12-07")
        self.assertIsNotNone(zero_pace)
        self.assertIsNone(zero_pace["estimatedPace"])
        self.assertEqual(
            zero_pace["missingAdjustments"],
            ["assists", "attempts", "freeThrows", "rebounds", "steals", "turnovers"])
        for factor in zero_pace["missingAdjustments"]:
            self.assertEqual(zero_pace[factor], 1.0)
            self.assertEqual(zero_pace["adjustmentReasons"][factor],
                             "league_reference_zero")
        assert_finite_tree(self, zero_pace)

        negative_pace = TeamHistory(team_rows(pace=(-100.0, -102.0))).context(
            "DEN", "LAL", "2026-12-07")
        self.assertIsNotNone(negative_pace)
        self.assertIsNone(negative_pace["estimatedPace"])
        for factor in negative_pace["missingAdjustments"]:
            self.assertEqual(negative_pace[factor], 1.0)
            self.assertEqual(negative_pace["adjustmentReasons"][factor],
                             "league_reference_negative")
        assert_finite_tree(self, negative_pace)

        zero_def = TeamHistory(team_rows(def_rating=(0.0, 0.0))).context(
            "DEN", "LAL", "2026-12-07")
        self.assertIsNotNone(zero_def)
        self.assertIsNone(zero_def["opponentDefensiveRating"])
        self.assertEqual(zero_def["attempts"], 1.0)
        self.assertEqual(zero_def["assists"], 1.0)
        self.assertEqual(zero_def["adjustmentReasons"]["attempts"],
                         "league_reference_zero")
        self.assertEqual(zero_def["adjustmentReasons"]["assists"],
                         "league_reference_zero")
        self.assertEqual(zero_def["freeThrows"], CONTROL["freeThrows"])
        self.assertEqual(zero_def["rebounds"], CONTROL["rebounds"])
        self.assertEqual(zero_def["steals"], CONTROL["steals"])
        assert_finite_tree(self, zero_def)

    def test_nonfinite_values_cannot_emit_nan_or_inf(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            context = TeamHistory(team_rows(opp_fta=(bad, bad))).context(
                "DEN", "LAL", "2026-12-07")
            self.assert_neutral(context, "freeThrows", "league_reference_nonfinite")
            self.assertEqual(context["attempts"], CONTROL["attempts"])
            json.dumps(context, allow_nan=False)

            context = TeamHistory(team_rows(pace=(bad, bad))).context(
                "DEN", "LAL", "2026-12-07")
            self.assertIsNone(context["estimatedPace"])
            for factor in ("assists", "attempts", "freeThrows", "rebounds",
                           "steals", "turnovers"):
                self.assertEqual(context[factor], 1.0)
                self.assertEqual(context["adjustmentReasons"][factor],
                                 "league_reference_nonfinite")
            json.dumps(context, allow_nan=False)

        # A single corrupt row is ignored field-by-field; remaining valid rows
        # still produce finite, usable adjustments.
        mixed = TeamHistory(team_rows(mutate=lambda side, row: (
            {"opp_fta_per100": float("nan")}
            if side == 1 and row["game"] == "LAL-4" else None))).context(
            "DEN", "LAL", "2026-12-07")
        assert_finite_tree(self, mixed)
        self.assertNotIn("freeThrows", mixed.get("missingAdjustments", []))
        json.dumps(mixed, allow_nan=False)

    def test_negative_opponent_rates_never_form_negative_fractional_power(self):
        # Previously produced (-ratio) ** 0.25 complex values / ComplexWarning.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            context = TeamHistory(team_rows(opp_fta=(22.0, -10.0))).context(
                "DEN", "LAL", "2026-12-07")
        self.assert_neutral(context, "freeThrows", "opponent_rate_negative")
        self.assertEqual(context["attempts"], CONTROL["attempts"])
        self.assertEqual(context["rebounds"], CONTROL["rebounds"])
        self.assertEqual(context["steals"], CONTROL["steals"])
        json.dumps(context, allow_nan=False)

        negative_def = TeamHistory(team_rows(def_rating=(108.0, -5.0))).context(
            "DEN", "LAL", "2026-12-07")
        self.assertEqual(negative_def["attempts"], 1.0)
        self.assertEqual(negative_def["assists"], 1.0)
        self.assertEqual(negative_def["adjustmentReasons"]["attempts"],
                         "opponent_rating_negative")
        self.assertEqual(negative_def["adjustmentReasons"]["assists"],
                         "opponent_rating_negative")
        assert_finite_tree(self, negative_def)

        all_negative_rates = TeamHistory(team_rows(
            opp_fta=(-20.0, -24.0), opp_tov=(-14.0, -16.0),
            opp_misses=(-45.0, -42.0))).context("DEN", "LAL", "2026-12-07")
        for factor in ("freeThrows", "rebounds", "steals"):
            self.assertEqual(all_negative_rates[factor], 1.0)
            self.assertEqual(all_negative_rates["adjustmentReasons"][factor],
                             "league_reference_negative")
        assert_finite_tree(self, all_negative_rates)

    def test_missing_malformed_and_retained_legacy_rows(self):
        legacy = team_rows()
        for row in legacy:
            row.pop("opp_fta_per100")
            row.pop("off_rating")  # legacy rows without unused/optional fields
        context = TeamHistory(legacy).context("DEN", "LAL", "2026-12-07")
        self.assert_neutral(context, "freeThrows", "league_reference_missing")
        for key in ("estimatedPace", "opponentDefensiveRating",
                    "opponentTurnoversPer100", "opponentMissedFGPer100",
                    "attempts", "rebounds", "assists", "steals", "turnovers"):
            self.assertEqual(context[key], CONTROL[key], key)
        json.dumps(context, allow_nan=False)

        for bad in (None, "22.0", True, {"value": 22}):
            malformed = team_rows(mutate=lambda side, row, value=bad: {
                "opp_fta_per100": value})
            context = TeamHistory(malformed).context("DEN", "LAL", "2026-12-07")
            self.assertEqual(context["freeThrows"], 1.0)
            self.assertEqual(context["missingAdjustments"], ["freeThrows"])
            self.assertTrue(context["adjustmentReasons"]["freeThrows"].startswith(
                "league_reference_"))
            assert_finite_tree(self, context)

        # Malformed identity/date rows are skipped; invalid history returns
        # None instead of aborting normal forecast generation.
        broken = team_rows(count=4) + [
            {"team": None, "date": "2026-12-01"},
            {"team": "DEN", "date": None},
            "not-a-row",
        ]
        self.assertIsNone(TeamHistory(broken).context("DEN", "LAL", "2026-12-07"))
        self.assertIsNone(TeamHistory(team_rows()).context("", "LAL", "2026-12-07"))
        self.assertIsNone(TeamHistory(team_rows()).context("DEN", "LAL", None))
        self.assertIsNone(TeamHistory(team_rows(count=4)).context(
            "DEN", "LAL", "2026-12-07"))

    def test_underflow_and_subnormal_rates_stay_finite(self):
        for tiny in (5e-324, 1e-300, 1e-12):
            context = TeamHistory(team_rows(opp_fta=(tiny, tiny))).context(
                "DEN", "LAL", "2026-12-07")
            self.assertIn(context["freeThrows"], (1.0, 0.9))
            self.assertTrue(0.90 <= context["freeThrows"] <= 1.10)
            assert_finite_tree(self, context)
            json.dumps(context, allow_nan=False)
        tiny_pace = TeamHistory(team_rows(pace=(1e-300, 1e-300))).context(
            "DEN", "LAL", "2026-12-07")
        assert_finite_tree(self, tiny_pace)
        for factor in ("attempts", "freeThrows", "rebounds", "assists",
                       "steals", "turnovers"):
            self.assertTrue(0.90 <= tiny_pace[factor] <= 1.10)
        json.dumps(tiny_pace, allow_nan=False)

    def test_context_feeds_forecast_simulation_with_finite_draws(self):
        rows = [make_row((date(2026, 12, 1) + timedelta(days=i * 2)).isoformat(),
                         game=f"g{i}", player="p1") for i in range(10)]
        profile = model.make_profile(
            rows[:8], "DEN", date(2026, 12, 17))
        self.assertIsNotNone(profile)
        context = TeamHistory(team_rows(opp_fta=(0.0, 0.0))).context(
            "DEN", "LAL", "2026-12-17")
        self.assertEqual(context["freeThrows"], 1.0)
        lines = model.samples(profile, 17, 64, mode="quarter", matchup=context,
                              count_stats=("ast",))
        self.assertEqual(len(lines), 64)
        for line in lines:
            for key in ("pts", "oreb", "dreb", "ast", "stl", "tov", "fta", "min"):
                self.assertIn(key, line)
                self.assertTrue(math.isfinite(float(line[key])), key)

    def test_persisted_invalid_team_rows_through_production_forecast(self):
        with TemporaryDirectory(prefix="d33b-int-") as tmp:
            db = connect(Path(tmp) / "d33b.sqlite3")
            try:
                rows = []
                for i in range(10):
                    day = (date(2026, 12, 1) + timedelta(days=i * 2)).isoformat()
                    rows.append(make_row(day, game=f"g{i}", player="p1"))
                _save_appearances(db, rows, "2026-12-25T00:00:00+00:00")
                persisted = []
                for i in range(10):
                    day = (date(2026, 12, 1) + timedelta(days=i * 2)).isoformat()
                    for team, opponent in (("DEN", "LAL"), ("LAL", "DEN")):
                        persisted.append({
                            "game": f"g{i}", "date": day, "team": team,
                            "opponent": opponent, "pace": 100.0,
                            "off_rating": 114.0, "def_rating": 108.0,
                            # Finite negative legacy rows previously accepted
                            # by the archive writer (synthetic reproduction).
                            "opp_tov_per100": -14.0,
                            "opp_misses_per100": -45.0,
                            "opp_fta_per100": -20.0,
                        })
                _save_team_games(db, persisted, "2026-12-25T00:00:00+00:00")
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    "2026-12-25T12:00:00+00:00", target_date="2026-12-26",
                    policy="strict",
                    scoring_weights={k: float(v) for k, v in STANDARD_WEIGHTS.items()},
                    scoring_provenance="synthetic_contract_only",
                    model_version=model.VERSION, calibration_mode="none",
                    include_team=True, include_role_events=True,
                    include_injuries=True, include_schedule=False,
                    league="L", season="2026")
                context = evidence["teamHistory"].context("DEN", "LAL", "2026-12-26")
                self.assertIsNotNone(context)
                for factor in ("freeThrows", "rebounds", "steals"):
                    self.assertEqual(context[factor], 1.0)
                    self.assertEqual(context["adjustmentReasons"][factor],
                                     "league_reference_negative")
                assert_finite_tree(self, context)
                replay_origin.attach_production_models(
                    index, evidence, fit_models=False)
                game = {
                    "id": "target1", "gameId": "target1", "week": 1,
                    "date": "2026-12-26", "home": "DEN", "away": "LAL",
                    "tipoff": "2026-12-26T00:00:00+00:00",
                }
                trace = {}
                result = replay_origin.production_forecast(
                    evidence, player_id="p1", game=game, team="DEN",
                    opponent="LAL", target_date="2026-12-26", n=16, seed=7,
                    trace=trace, include_calibration=False)
                self.assertEqual(trace.get("context"), "applied")
                self.assertEqual(result["forecastBasis"], "assumes_playing")
                self.assertEqual(result["matchup"]["appliedToProjection"], False)
                self.assertTrue(math.isfinite(result["matchup"]["estimatedPace"]))
                self.assertTrue(math.isfinite(result["matchup"]["opponentDefensiveRating"]))
                self.assertTrue(all(math.isfinite(float(x)) for x in result["_draws"]))
                json.dumps(result["matchup"], allow_nan=False)

                # Re-persist verified zero event counts: the same public path
                # returns a neutral free-throw adjustment with an explicit reason.
                zero_rows = [dict(row, opp_fta_per100=0.0) for row in persisted]
                _save_team_games(db, zero_rows, "2026-12-25T13:00:00+00:00")
                db.commit()
                index2 = replay_origin.EvidenceIndex(db)
                evidence2 = index2.evidence(
                    "2026-12-25T13:00:00+00:00", target_date="2026-12-26",
                    policy="strict",
                    scoring_weights={k: float(v) for k, v in STANDARD_WEIGHTS.items()},
                    scoring_provenance="synthetic_contract_only",
                    model_version=model.VERSION, calibration_mode="none",
                    include_team=True, include_role_events=True,
                    include_injuries=True, include_schedule=False,
                    league="L", season="2026")
                zero_context = evidence2["teamHistory"].context(
                    "DEN", "LAL", "2026-12-26")
                self.assertEqual(zero_context["freeThrows"], 1.0)
                self.assertEqual(zero_context["adjustmentReasons"]["freeThrows"],
                                 "league_reference_zero")
                assert_finite_tree(self, zero_context)
            finally:
                db.close()

    def test_teammate_role_context_preserves_known_appearance_and_dnp(self):
        # Regression captured by D48: participation classification is distinct
        # from the matchup reference-rate hardening in this module.
        played = [
            {"game": f"g{i}", "team": "DEN" if i != 7 else "LAL",
             "min": 32.0, "fga": 12}
            for i in range(1, 8)
        ]
        teammate = (
            [{"game": f"g{i}", "team": "DEN", "min": 26.0, "fga": 10}
             for i in range(1, 5)]
            + [{"game": "g5", "team": "DEN", "min": 0.0, "fga": 0},
               {"game": "g6", "team": "DEN", "min": None, "fga": 0},
               {"game": "g7", "team": "DEN", "min": 26.0, "fga": 10}])
        result = teammate_roles(
            played, "DEN", [("other", "Known teammate")],
            {"other": teammate})
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["gamesWith"], 4)
        self.assertEqual(result[0]["gamesWithout"], 1)
        self.assertEqual(result[0]["minutesWith"], 32.0)
        self.assertEqual(result[0]["minutesWithout"], 32.0)


# Per stat denominator

WEIGHTS = {"pts": 1.0, "tf": -0.5, "ff": -1.0}
AS_OF = "2026-12-19T12:00:00+00:00"
PER_STAT_CUTOFF = "2026-12-19"
STAT_VALUES = {
    "pts": 20, "fgm": 7, "fga": 16, "fg3m": 2, "fg3a": 5,
    "ftm": 4, "fta": 4, "oreb": 1, "dreb": 4, "ast": 6,
    "stl": 1, "blk": 1, "tov": 2,
}


def played_row(day, game, *, minutes=30.0, player="p1", team="DEN",
               opponent="LAL", discipline=True, **overrides):
    row = {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": opponent, "min": minutes, "starter": True,
        "status": "played", "disciplineVerified": bool(discipline),
        "pf": 1, "tf": 0, "ff": 0,
    }
    row.update(STAT_VALUES)
    row.update(overrides)
    return row


def omit(row, *fields):
    for field in fields:
        row.pop(field, None)
    return row


def role_for(rows):
    return player_outputs.role_comparison(
        rows, WEIGHTS, as_of=AS_OF, cutoff_date=PER_STAT_CUTOFF)


def assert_json_finite(test, value):
    encoded = json.dumps(value, allow_nan=False)
    test.assertIsInstance(encoded, str)


class PerStatDenominatorTest(unittest.TestCase):
    def test_reported_reproduction_missing_ast_uses_observed_games(self):
        first = played_row("2026-12-01", "g1", minutes=30.0, ast=6)
        second = omit(played_row("2026-12-02", "g2", minutes=30.0), "ast")
        role = role_for([first, second])
        recent = role["recent"]
        self.assertEqual(recent["playedGames"], 2)
        self.assertEqual(recent["perStat"]["ast"], {
            "sampleSize": 1,
            "missingGames": 1,
            "sampleMinutes": 30.0,
            "total": 6.0,
            "perGame": 6.0,
            "per36": 7.2,
        })
        # The missing row is not excluded from other valid stat fields.
        self.assertEqual(recent["perStat"]["pts"]["sampleSize"], 2)
        self.assertEqual(recent["perStat"]["pts"]["missingGames"], 0)
        self.assertEqual(recent["perStat"]["pts"]["sampleMinutes"], 60.0)
        self.assertEqual(recent["perStat"]["pts"]["total"], 40.0)
        self.assertEqual(recent["perStat"]["pts"]["perGame"], 20.0)

        resolved = history_aggregates.resolve_aggregate_entries(
            [first, second], WEIGHTS, cutoff_date=PER_STAT_CUTOFF, as_of=AS_OF)
        stats = history_aggregates.per_stat_samples(resolved["playedEntries"])
        self.assertEqual(stats["perStat"]["ast"], recent["perStat"]["ast"])
        assert_json_finite(self, role)

    def test_all_fields_present_control_stays_unchanged(self):
        rows = [
            played_row("2026-12-01", "g1", minutes=30.0),
            played_row("2026-12-02", "g2", minutes=30.0),
            played_row("2026-12-03", "g3", minutes=30.0),
        ]
        recent = role_for(rows)["recent"]
        self.assertEqual(recent["playedGames"], 3)
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            stat = recent["perStat"][field]
            expected_total = float(STAT_VALUES[field] * 3)
            self.assertEqual(stat["sampleSize"], 3, field)
            self.assertEqual(stat["missingGames"], 0, field)
            self.assertEqual(stat["sampleMinutes"], 90.0, field)
            self.assertEqual(stat["total"], expected_total, field)
            self.assertEqual(stat["perGame"], float(STAT_VALUES[field]), field)
            self.assertEqual(stat["perGame"] * stat["sampleSize"],
                             stat["total"], field)
            self.assertEqual(stat["per36"],
                             round(36.0 * expected_total / 90.0, 2), field)
        # Separate score-cohort denominators remain unchanged.
        self.assertEqual(recent["authoritativeGames"], 3)
        self.assertEqual(recent["provisionalGames"], 0)
        self.assertEqual(recent["unavailableScoreGames"], 0)
        self.assertEqual(recent["fptsTotal"], 60.0)
        self.assertEqual(recent["fptsPerGame"], 20.0)
        self.assertEqual(recent["authoritativeFptsPer36"],
                         round(36.0 * 60.0 / 90.0, 2))

    def test_field_absent_from_every_row_is_null_not_zero(self):
        rows = [
            omit(played_row("2026-12-01", "g1"), "ast"),
            omit(played_row("2026-12-02", "g2"), "ast"),
        ]
        recent = role_for(rows)["recent"]
        self.assertEqual(recent["playedGames"], 2)
        self.assertEqual(recent["perStat"]["ast"], {
            "sampleSize": 0,
            "missingGames": 2,
            "sampleMinutes": 0.0,
            "total": 0.0,
            "perGame": None,
            "per36": None,
        })
        self.assertEqual(recent["perStat"]["pts"]["sampleSize"], 2)
        self.assertEqual(recent["perStat"]["pts"]["perGame"], 20.0)

        empty = history_aggregates.per_stat_samples([])["perStat"]
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            self.assertEqual(empty[field], {
                "sampleSize": 0,
                "missingGames": 0,
                "sampleMinutes": 0.0,
                "total": 0.0,
                "perGame": None,
                "per36": None,
            }, field)

    def test_multiple_missing_fields_in_different_games(self):
        rows = [
            omit(played_row("2026-12-01", "g1"), "ast"),
            omit(played_row("2026-12-02", "g2"), "ast", "stl", "blk"),
            omit(played_row("2026-12-03", "g3", ast=8), "blk"),
        ]
        rows[1]["ast"] = 4
        rows[0]["stl"] = 1
        rows[2]["stl"] = 3
        recent = role_for(rows)["recent"]
        self.assertEqual(recent["playedGames"], 3)
        expected = {
            "ast": (2, 1, 12.0, 6.0),
            "stl": (2, 1, 4.0, 2.0),
            "blk": (1, 2, 1.0, 1.0),
        }
        for field, (size, missing, total, per_game) in expected.items():
            stat = recent["perStat"][field]
            self.assertEqual(stat["sampleSize"], size, field)
            self.assertEqual(stat["missingGames"], missing, field)
            self.assertEqual(stat["total"], total, field)
            self.assertEqual(stat["perGame"], per_game, field)
            self.assertEqual(stat["perGame"] * stat["sampleSize"],
                             stat["total"], field)
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            stat = recent["perStat"][field]
            self.assertEqual(stat["missingGames"],
                             recent["playedGames"] - stat["sampleSize"], field)
            if stat["sampleSize"]:
                self.assertEqual(stat["perGame"] * stat["sampleSize"],
                                 stat["total"], field)
            else:
                self.assertIsNone(stat["perGame"], field)
        # Neighbor valid counts from partially missing rows remain usable.
        self.assertEqual(recent["perStat"]["pts"]["sampleSize"], 3)
        self.assertEqual(recent["perStat"]["tov"]["sampleSize"], 3)
        self.assertEqual(recent["observedAttempts"], 60.0)
        assert_json_finite(self, recent)

    def test_invalid_nonfinite_and_negative_counts_follow_invalid_field_rules(self):
        rows = [
            played_row("2026-12-01", "g1", minutes=30.0, ast=6),
            played_row("2026-12-02", "g2", minutes=30.0, ast=-2),
            played_row("2026-12-03", "g3", minutes=30.0, ast=float("nan")),
            played_row("2026-12-04", "g4", minutes=30.0, ast="bad"),
        ]
        role = role_for(rows)
        recent = role["recent"]
        self.assertEqual(recent["playedGames"], 4)
        self.assertEqual(recent["perStat"]["ast"], {
            "sampleSize": 1,
            "missingGames": 3,
            "sampleMinutes": 30.0,
            "total": 6.0,
            "perGame": 6.0,
            "per36": 7.2,
        })
        self.assertEqual(recent["perStat"]["pts"]["sampleSize"], 4)
        self.assertEqual(recent["authoritativeGames"], 1)
        self.assertEqual(recent["unavailableScoreGames"], 3)
        entries = [
            history_aggregates.classify_aggregate_row(row, WEIGHTS)
            for row in rows
        ]
        self.assertEqual(entries[0]["participation"], "verified_played")
        self.assertEqual(entries[0]["stats"].get("ast"), 6)
        self.assertEqual(entries[0]["scoreStatus"], "authoritative")
        for entry in entries[1:]:
            self.assertEqual(entry["participation"], "verified_played")
            self.assertNotIn("ast", entry["stats"])
            self.assertEqual(entry["invalidStats"], ["ast"])
            self.assertEqual(entry["scoreStatus"], "unavailable")
            self.assertIn("INVALID_COUNT_EVIDENCE", entry["reasons"])
        assert_json_finite(self, role)

    def test_mixed_score_cohorts_count_each_valid_observation_once(self):
        rows = [
            played_row("2026-12-01", "g1", minutes=24.0, ast=6),
            played_row("2026-12-02", "g2", minutes=32.0, ast=4,
                       discipline=False),
            omit(played_row("2026-12-03", "g3", minutes=34.0, ast=8), "fgm"),
        ]
        role = role_for(rows)
        recent = role["recent"]
        self.assertEqual(recent["playedGames"], 3)
        self.assertEqual(recent["authoritativeGames"], 1)
        self.assertEqual(recent["provisionalGames"], 1)
        self.assertEqual(recent["unavailableScoreGames"], 1)
        ast = recent["perStat"]["ast"]
        self.assertEqual(ast["sampleSize"], 3)
        self.assertEqual(ast["missingGames"], 0)
        self.assertEqual(ast["sampleMinutes"], 90.0)
        self.assertEqual(ast["total"], 18.0)
        self.assertEqual(ast["perGame"], 6.0)
        self.assertEqual(ast["perGame"] * ast["sampleSize"], ast["total"])
        self.assertEqual(ast["per36"], 7.2)
        # Score-cohort minutes/totals/per-36 values are untouched.
        self.assertEqual(recent["authoritativeMinutes"], 24.0)
        self.assertEqual(recent["provisionalMinutes"], 32.0)
        self.assertEqual(recent["unavailableScoreMinutes"], 34.0)
        self.assertEqual(recent["fptsTotal"], 20.0)
        self.assertEqual(recent["provisionalFptsTotal"], 20.0)
        self.assertEqual(recent["authoritativeFptsPer36"],
                         round(36.0 * 20.0 / 24.0, 2))
        self.assertEqual(recent["provisionalFptsPer36"],
                         round(36.0 * 20.0 / 32.0, 2))
        self.assertEqual(role["scoreEvidence"]["authoritativeGames"], 1)
        self.assertEqual(role["scoreEvidence"]["provisionalGames"], 1)
        self.assertEqual(role["scoreEvidence"]["unavailableScoreGames"], 1)
        assert_json_finite(self, role)

    def test_per36_uses_valid_sample_minutes_not_full_window_minutes(self):
        rows = [
            played_row("2026-12-01", "g1", minutes=20.0, ast=2),
            played_row("2026-12-02", "g2", minutes=30.0, ast=3),
            played_row("2026-12-03", "g3", minutes=10.0, ast=1),
            omit(played_row("2026-12-04", "g4", minutes=40.0), "ast"),
        ]
        recent = role_for(rows)["recent"]
        self.assertEqual(recent["totalMinutes"], 100.0)
        ast = recent["perStat"]["ast"]
        self.assertEqual(ast["sampleSize"], 3)
        self.assertEqual(ast["missingGames"], 1)
        self.assertEqual(ast["sampleMinutes"], 60.0)
        self.assertEqual(ast["total"], 6.0)
        self.assertEqual(ast["perGame"], 2.0)
        self.assertEqual(ast["per36"], 3.6)
        self.assertNotEqual(ast["per36"], round(36.0 * 6.0 / 100.0, 2))
        pts = recent["perStat"]["pts"]
        self.assertEqual(pts["sampleSize"], 4)
        self.assertEqual(pts["sampleMinutes"], 100.0)
        self.assertEqual(pts["perGame"], 20.0)
        self.assertEqual(pts["per36"], 28.8)

    def test_every_stat_field_and_role_window_uses_valid_denominator(self):
        missing = {
            0: ("ftm",), 1: ("ftm",),
            7: ("fgm", "ast"), 8: ("pts", "fg3a"), 10: ("pts", "dreb"),
            12: ("pts", "dreb"), 15: ("fgm", "tov", "blk"),
            18: ("fga",), 20: ("ast",), 22: ("fg3a",), 24: ("tov",),
            25: ("oreb",),
            27: ("pts", "ast"), 28: ("fg3a", "stl"), 29: ("fg3m", "tov"),
            30: ("pts", "fg3a"), 31: ("fg3m",), 32: ("tov",),
            34: ("fta",),
        }
        rows = []
        for index in range(35):
            day = (date(2026, 1, 1) + timedelta(days=index)).isoformat()
            row = played_row(day, f"r{index:02d}", minutes=24.0 + index % 5)
            omit(row, *missing.get(index, ()))
            rows.append(row)
        role = player_outputs.role_comparison(
            rows, WEIGHTS, as_of="2026-03-01T12:00:00+00:00",
            cutoff_date="2026-03-01")
        self.assertEqual(role["totalPlayedGames"], 35)

        def expected(indices, field):
            present = [rows[i] for i in indices if field in rows[i]]
            sample_minutes = sum(float(rows[i]["min"]) for i in indices
                                 if field in rows[i])
            total = sum(float(rows[i][field]) for i in indices
                        if field in rows[i])
            size = len(present)
            return {
                "sampleSize": size,
                "missingGames": len(indices) - size,
                "sampleMinutes": round(sample_minutes, 2),
                "total": round(total, 2),
                "perGame": round(total / size, 2) if size else None,
                "per36": (round(36.0 * total / sample_minutes, 2)
                          if sample_minutes > 0 else None),
            }

        windows = {
            "recent": list(range(27, 35)),
            "prior": list(range(7, 27)),
        }
        for label, indices in windows.items():
            view = role[label]
            self.assertEqual(view["playedGames"], len(indices), label)
            for field in history_aggregates.COUNTING_STAT_FIELDS:
                stat = view["perStat"][field]
                self.assertEqual(stat, expected(indices, field),
                                 f"{label}.{field}")
                if stat["sampleSize"]:
                    self.assertEqual(stat["perGame"] * stat["sampleSize"],
                                     stat["total"], f"{label}.{field}")
                else:
                    self.assertIsNone(stat["perGame"], f"{label}.{field}")
                self.assertEqual(stat["missingGames"],
                                 view["playedGames"] - stat["sampleSize"],
                                 f"{label}.{field}")

        resolved = history_aggregates.resolve_aggregate_entries(
            rows, WEIGHTS, cutoff_date="2026-03-01",
            as_of="2026-03-01T12:00:00+00:00")
        all_stats = history_aggregates.per_stat_samples(
            resolved["playedEntries"])["perStat"]
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            stat = all_stats[field]
            self.assertEqual(stat, expected(list(range(35)), field), field)
            self.assertEqual(stat["missingGames"],
                             35 - stat["sampleSize"], field)
            if stat["sampleSize"]:
                self.assertEqual(stat["perGame"] * stat["sampleSize"],
                                 stat["total"], field)
            else:
                self.assertIsNone(stat["perGame"], field)

        pooled = role["pooledPrior"]
        self.assertEqual(pooled["allObserved"]["observedGames"], 35)
        for label, indices in windows.items():
            evidence = pooled["windows"][label]
            self.assertEqual(evidence["observedGames"], len(indices), label)
            self.assertEqual(
                evidence["scoreEvidence"]["validStatSamples"],
                {field: expected(indices, field)["sampleSize"]
                 for field in ("fga", "fta")},
                label)
        self.assertEqual(
            pooled["allObserved"]["scoreEvidence"]["validStatSamples"],
            {field: expected(list(range(35)), field)["sampleSize"]
             for field in ("fga", "fta")})
        self.assertEqual(role["observedVersusPooled"]["recent"],
                         pooled["windows"]["recent"])
        self.assertEqual(role["observedVersusPooled"]["prior"],
                         pooled["windows"]["prior"])
        self.assertEqual(role["observedVersusPooled"]["all"],
                         pooled["allObserved"])
        assert_json_finite(self, role)

    def test_empty_rows_and_nonpositive_minutes_not_valid_denominator(self):
        empty_role = role_for([])
        recent = empty_role["recent"]
        self.assertEqual(recent["playedGames"], 0)
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            self.assertEqual(recent["perStat"][field], {
                "sampleSize": 0,
                "missingGames": 0,
                "sampleMinutes": 0.0,
                "total": 0.0,
                "perGame": None,
                "per36": None,
            }, field)
        stats = history_aggregates.per_stat_samples([
            {"minutes": 30.0, "stats": {"ast": 6}},
            {"minutes": 0.0, "stats": {}},
            {"minutes": -5.0, "stats": {"ast": 2}},
        ])["perStat"]["ast"]
        self.assertEqual(stats, {
            "sampleSize": 1,
            "missingGames": 0,
            "sampleMinutes": 30.0,
            "total": 6.0,
            "perGame": 6.0,
            "per36": 7.2,
        })

    def test_service_player_history_and_api_history_response(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "d37_history.sqlite3"
            db = connect(path)
            pid = "1627750"
            try:
                rows = [
                    played_row("2026-12-01", "h1", minutes=30.0, player=pid),
                    omit(played_row("2026-12-02", "h2", minutes=30.0,
                                    player=pid), "ast"),
                ]
                service._save_appearances(
                    db, rows, "2026-12-19T00:00:00+00:00")
                snapshot = {
                    "schemaVersion": 1,
                    "modelVersion": "quarter-role-closing-6",
                    "scoringVersion": "s1",
                    "issuedAt": "2026-12-19T10:27:02+00:00",
                    "dataThrough": "2026-12-02",
                    "leagueId": "1",
                    "leagueName": "L",
                    "rosterId": "7",
                    "username": "u",
                    "currentWeek": 10,
                    "sources": {},
                    "state": "complete",
                    "validation": None,
                    "scoringWeights": dict(WEIGHTS),
                    "scheduleWeeksByDate": {
                        "2026-12-01": 10, "2026-12-02": 10,
                    },
                    "people": {
                        pid: {
                            "id": pid, "name": "Test Player", "team": "DEN",
                            "nbaTeamId": "1610612743",
                        },
                    },
                    "forecasts": {pid: []},
                    "results": {},
                    "forms": {},
                    "roster": [{
                        "playerId": pid, "sleeperId": "1",
                        "name": "Test Player",
                    }],
                }
                db.execute(
                    "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                    ("1", "7", snapshot["issuedAt"], pack(snapshot)))
                db.commit()
                result = service.player_history(
                    db, snapshot, pid, 10, "appearances")
                recent = result["roleComparison"]["recent"]
                self.assertEqual(recent["playedGames"], 2)
                self.assertEqual(recent["perStat"]["ast"], {
                    "sampleSize": 1,
                    "missingGames": 1,
                    "sampleMinutes": 30.0,
                    "total": 6.0,
                    "perGame": 6.0,
                    "per36": 7.2,
                })
                self.assertEqual(recent["perStat"]["pts"]["perGame"], 20.0)
                assert_json_finite(self, result)

                cli_main = importlib.import_module("fantasy_projections.__main__")
                server = ThreadingHTTPServer(
                    ("127.0.0.1", 0), cli_main.handler(str(path)))
                thread = threading.Thread(
                    target=server.serve_forever, daemon=True)
                thread.start()
                connection = None
                try:
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", server.server_port)
                    connection.request(
                        "GET",
                        f"/api/v1/leagues/1/players/{pid}/history?lastN=10")
                    response = connection.getresponse()
                    body = json.loads(response.read())
                    self.assertEqual(response.status, 200, body)
                    api_recent = body["roleComparison"]["recent"]
                    self.assertEqual(api_recent["perStat"]["ast"],
                                     recent["perStat"]["ast"])
                    self.assertEqual(
                        api_recent["perStat"]["ast"]["perGame"], 6.0)
                finally:
                    if connection is not None:
                        connection.close()
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=5)
            finally:
                db.close()


# Opportunity denominator c20

CUTOFF = "2026-10-02T00:00:00+00:00"
OBSERVED = "2026-10-01T12:00:00+00:00"


def _record(stat, value, *, observed_at=OBSERVED, game="G1", player="P1",
            target_date="2026-10-01", team="T1", opponent="T2",
            source_id="verified_provider_fixture", source_revision_id="rev1",
            units="game_count", evidence_kind="synthetic_fixture",
            synthetic_only=True, not_real_evidence=True, fixture_only=True,
            diagnostic_only=True, **kwargs):
    contract = od.DENOMINATOR_CONTRACTS[stat]
    values = {contract["canonicalDenominatorKey"]: value}
    return od.build_opportunity_record(
        values, source_id=source_id, source_revision_id=source_revision_id,
        observed_at=observed_at, game_id=game, player_id=player,
        target_date=target_date, team_id=team, opponent_team_id=opponent,
        units=units, evidence_kind=evidence_kind,
        synthetic_only=synthetic_only, not_real_evidence=not_real_evidence,
        fixture_only=fixture_only, diagnostic_only=diagnostic_only, **kwargs)


def _outcome(stat, event, *, record=None, box=True, **identity):
    outcome = {
        "outcomeId": f"{identity.get('target_date', '2026-10-01')}|"
                     f"{identity.get('game', 'G1')}|"
                     f"{identity.get('player', 'P1')}",
        "gameId": identity.get("game", "G1"),
        "playerId": identity.get("player", "P1"),
        "targetDate": identity.get("target_date", "2026-10-01"),
        "team": identity.get("team", "T1"),
        "opponent": identity.get("opponent", "T2"),
        "revisionKnownFrom": "2026-10-01T13:00:00+00:00",
    }
    if box:
        outcome["boxScore"] = {stat: int(event)}
    else:
        outcome[stat] = int(event)
    if record is not None:
        outcome["opportunityEvidence"] = record
    outcome["opportunityVerified"] = True
    outcome["opportunityAvailableAt"] = OBSERVED
    return outcome


def _real_shaped_exposures_copy(exposure_fixtures):
    exposures = copy.deepcopy(exposure_fixtures)
    for exposure in exposures.values():
        n = int(exposure.get("drawCount", len(exposure.get("gameMinutes", []))))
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


def _real_shaped_outcome_copy(outcomes, *, keep_opportunity=True):
    """Return outcomes without synthetic fixture provenance markers.

    C02/C19b require real-mode fit evidence to be free of fixture markers;
    C20 tests exercise the separate opportunity source-verification seam, so
    grading/source metadata is normalized while opportunity records keep their
    own explicit markers or are removed for supplied-seam tests.
    """
    cleaned = copy.deepcopy(outcomes)
    for outcome in cleaned.values():
        if not isinstance(outcome, dict):
            continue
        grading = outcome.get("gradingFinal")
        if isinstance(grading, dict):
            grading["source"] = "verified_stats_repository"
        if not keep_opportunity:
            outcome.pop("opportunityEvidence", None)
            outcome.pop("opportunityVerified", None)
            outcome.pop("opportunityAvailableFrom", None)
    return cleaned


class OpportunityDenominatorContractTests(unittest.TestCase):
    def test_audit_regression_bare_target_stat_is_never_denominator(self):
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            row = {stat: 4, "opportunityVerified": True,
                   "opportunityAvailableAt": "2026-10-01T12:00:00Z"}
            value, reason = mo.extract_verified_opportunity_exposure(
                row, stat, cutoff="2026-10-02")
            self.assertIsNone(value, stat)
            self.assertEqual(
                reason, "opportunity_denominator_source_record_missing",
                stat)
            self.assertIsNone(mo._opportunity_value_from_outcome(row, stat))
            self.assertIsNone(mc.outcome_opportunity_exposure(row, stat))
            self.assertFalse(mo.outcome_has_opportunity_evidence(row) is False)

    def test_source_native_contracts_units_scope_and_shared_rebounds(self):
        summary = od.denominator_contracts_summary()
        self.assertEqual(
            summary["ast"]["canonicalDenominatorKey"], "potentialAssists")
        self.assertEqual(summary["ast"]["scope"], "player_game")
        self.assertEqual(summary["ast"]["unit"], "game_count")
        self.assertEqual(
            summary["oreb"]["canonicalDenominatorKey"], "reboundChances")
        self.assertEqual(summary["dreb"]["canonicalDenominatorKey"],
                         "reboundChances")
        self.assertEqual(summary["oreb"]["sharedDenominatorWith"], ["dreb"])
        self.assertTrue(summary["oreb"]["sharedDefinition"])
        for stat, key in (
                ("stl", "opponentLiveBallTurnovers"),
                ("blk", "opponentNearRimFga")):
            self.assertEqual(summary[stat]["canonicalDenominatorKey"], key)
            self.assertEqual(summary[stat]["scope"], "opponent_team_game")
            self.assertEqual(summary[stat]["unit"], "game_count")
            self.assertIn("Per100", summary[stat]["separatePredictorFields"][1])
        self.assertFalse(summary["tov"]["supported"])
        self.assertIsNone(mc.OPPORTUNITY_SPECS["tov"]["key"])
        value, reason = mo.extract_verified_opportunity_exposure(
            {"opportunityEvidence": _record("tov", 3)},
            "tov", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "no_verified_opportunity_denominator_defined")

    def test_valid_counts_canonical_root_and_typed_shorthand(self):
        for stat, event, denom in (
                ("ast", 4, 7), ("oreb", 2, 6), ("dreb", 5, 8),
                ("stl", 1, 5), ("blk", 2, 6)):
            record = _record(stat, denom)
            outcome = _outcome(stat, event, record=record)
            value, reason = mo.extract_verified_opportunity_exposure(
                outcome, stat, cutoff=CUTOFF)
            self.assertEqual(value, float(denom), (stat, reason))
            self.assertIsNone(reason)
            # Canonical root key paired with source record metadata is valid.
            root_outcome = _outcome(stat, event)
            root_outcome[od.DENOMINATOR_CONTRACTS[stat][
                "canonicalDenominatorKey"]] = denom
            record_no_values = copy.deepcopy(record)
            record_no_values.pop("values")
            record_no_values["contentSha256"] = od.compute_content_sha256(
                record_no_values,
                canonical_values={od.DENOMINATOR_CONTRACTS[stat][
                    "canonicalDenominatorKey"]: denom},
                observed_at_iso=OBSERVED)
            root_outcome["opportunityEvidence"] = record_no_values
            value2, reason2 = mo.extract_verified_opportunity_exposure(
                root_outcome, stat, cutoff=CUTOFF)
            self.assertEqual(value2, float(denom), (stat, reason2))
        # Per-stat shorthand inside clearly typed container with unit/source.
        typed = od.build_opportunity_record(
            {"ast": 9}, source_id="verified_provider_fixture",
            source_revision_id="rev-short", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            key_semantics="per_stat_canonical_denominator",
            stat_definitions={"ast": "potentialAssists"},
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True, diagnostic_only=True)
        typed_outcome = _outcome("ast", 4, record=typed)
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                typed_outcome, "ast", cutoff=CUTOFF), (9.0, None))
        # A clearly typed opportunityExposure container may carry canonical
        # keys directly (not nested under values) with source proof/unit.
        direct_rec = _record("ast", 7)
        direct_rec.pop("values")
        direct_rec["potentialAssists"] = 7
        direct_rec["contentSha256"] = od.compute_content_sha256(
            direct_rec, canonical_values={"potentialAssists": 7},
            observed_at_iso=OBSERVED)
        direct_outcome = _outcome("ast", 4)
        direct_outcome.pop("opportunityEvidence", None)
        direct_outcome["opportunityExposure"] = direct_rec
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                direct_outcome, "ast", cutoff=CUTOFF), (7.0, None))

    def test_informative_zero_and_invalid_counts(self):
        zero_record = _record("ast", 0)
        zero_outcome = _outcome("ast", 0, record=zero_record)
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                zero_outcome, "ast", cutoff=CUTOFF), (0.0, None))
        # Zero opportunities with positive realized events is impossible.
        value, reason = mo.extract_verified_opportunity_exposure(
            _outcome("ast", 1, record=zero_record), "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason, "opportunity_denominator_zero_with_positive_events")
        # Zero events unknown cannot be called an informative zero.
        unknown = _outcome("ast", 0, record=zero_record, box=False)
        unknown.pop("ast", None)
        value, reason = mo.extract_verified_opportunity_exposure(
            unknown, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason,
            "opportunity_zero_exposure_requires_verified_zero_events")
        for raw, expected_reason in (
                (-1, "opportunity_denominator_negative"),
                (5.5, "opportunity_denominator_noninteger_count")):
            record = _record("ast", raw)
            outcome = _outcome("ast", 0, record=record)
            value, reason = mo.extract_verified_opportunity_exposure(
                outcome, "ast", cutoff=CUTOFF)
            self.assertIsNone(value, raw)
            self.assertEqual(reason, expected_reason, raw)
        for raw, expected_reason in (
                (float("nan"), "opportunity_denominator_nonfinite"),
                (float("inf"), "opportunity_denominator_nonfinite"),
                (True, "opportunity_denominator_invalid_type"),
                ("4", "opportunity_denominator_invalid_type")):
            tampered = _record("ast", 4)
            tampered["values"]["potentialAssists"] = raw
            tampered["contentSha256"] = "0" * 64
            value, reason = mo.extract_verified_opportunity_exposure(
                _outcome("ast", 0, record=tampered), "ast", cutoff=CUTOFF)
            self.assertIsNone(value, raw)
            self.assertEqual(reason, expected_reason, raw)
        # Denominator smaller than verified realized events rejected.
        value, reason = mo.extract_verified_opportunity_exposure(
            _outcome("ast", 5, record=_record("ast", 4)), "ast",
            cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason, "opportunity_denominator_smaller_than_realized_events")

    def test_ambiguous_aliases_conflicts_units_identity_source_and_late(self):
        base = _outcome("ast", 4, record=_record("ast", 7))
        # Ambiguous untyped nested stat alias / legacy container.
        ambiguous = _outcome("ast", 4)
        ambiguous["opportunityExposure"] = {"ast": 7}
        value, reason = mo.extract_verified_opportunity_exposure(
            ambiguous, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason, "opportunity_ambiguous_stat_shorthand_alias")
        legacy = _outcome("ast", 4)
        legacy["opportunities"] = {"potentialAssists": 7}
        value, reason = mo.extract_verified_opportunity_exposure(
            legacy, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_legacy_container_rejected")
        # Plain shorthand inside a record without keySemantics/statDefinitions.
        plain_short = copy.deepcopy(base)
        plain_short["opportunityEvidence"]["values"] = {"ast": 7}
        plain_short["opportunityEvidence"]["contentSha256"] = \
            od.compute_content_sha256(
                plain_short["opportunityEvidence"],
                canonical_values={"potentialAssists": 7},
                observed_at_iso=OBSERVED)
        value, reason = mo.extract_verified_opportunity_exposure(
            plain_short, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_ambiguous_stat_shorthand_alias")
        # Per-stat shorthand in typed record but missing canonical definition.
        typed_ok = od.build_opportunity_record(
            {"ast": 7}, source_id="verified_provider_fixture",
            source_revision_id="rev-short2", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            key_semantics="per_stat_canonical_denominator",
            stat_definitions={"ast": "potentialAssists"},
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True, diagnostic_only=True)
        # Conflicting root canonical vs record value.
        conflict = _outcome("ast", 4, record=typed_ok)
        conflict["potentialAssists"] = 5
        value, reason = mo.extract_verified_opportunity_exposure(
            conflict, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason, "opportunity_conflicting_denominator_fields")
        # Noncanonical alias and per-100 rate fields.
        alias = _outcome("ast", 4, record=typed_ok)
        alias["opportunityEvidence"]["values"] = {"potential_assists": 7}
        alias["opportunityEvidence"]["contentSha256"] = "0" * 64
        value, reason = mo.extract_verified_opportunity_exposure(
            alias, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_noncanonical_denominator_alias")
        for stat in ("stl", "blk"):
            contract = od.DENOMINATOR_CONTRACTS[stat]
            per100_key = contract["separatePredictorFields"][1]
            rec = od.build_opportunity_record(
                {per100_key: 14.0}, source_id="verified_provider_fixture",
                source_revision_id="rev-rate", observed_at=OBSERVED,
                game_id="G1", player_id="P1", target_date="2026-10-01",
                team_id="T1", opponent_team_id="T2",
                units="per_100_possessions",
                evidence_kind="synthetic_fixture", synthetic_only=True,
                not_real_evidence=True, fixture_only=True,
                diagnostic_only=True)
            out = _outcome(stat, 1, record=rec)
            value, reason = mo.extract_verified_opportunity_exposure(
                out, stat, cutoff=CUTOFF)
            self.assertIsNone(value)
            self.assertEqual(
                reason, "opportunity_denominator_per100_rate_not_game_count")
            rec_with_poss = od.build_opportunity_record(
                {contract["canonicalDenominatorKey"]: 14.0},
                source_id="verified_provider_fixture",
                source_revision_id="rev-rate-poss", observed_at=OBSERVED,
                game_id="G1", player_id="P1", target_date="2026-10-01",
                team_id="T1", opponent_team_id="T2",
                units="per_100_possessions",
                verified_possession_context={"verified": True,
                                             "possessions": 101.0},
                evidence_kind="synthetic_fixture", synthetic_only=True,
                not_real_evidence=True, fixture_only=True,
                diagnostic_only=True)
            out2 = _outcome(stat, 1, record=rec_with_poss)
            value, reason = mo.extract_verified_opportunity_exposure(
                out2, stat, cutoff=CUTOFF)
            self.assertIsNone(value)
            self.assertEqual(
                reason,
                "opportunity_denominator_per100_verified_possessions_"
                "conversion_unsupported")
        # Incorrect player/game/team identity.
        for mutated in (
                _record("ast", 7, player="P2"),
                _record("ast", 7, game="G2"),
                _record("ast", 7, target_date="2026-10-02"),
                _record("ast", 7, team="T9")):
            out = _outcome("ast", 4, record=mutated)
            value, reason = mo.extract_verified_opportunity_exposure(
                out, "ast", cutoff=CUTOFF)
            self.assertIsNone(value)
            self.assertEqual(reason, "opportunity_identity_mismatch")
        opponent_bad = _outcome("stl", 1, record=_record("stl", 5,
                                                         opponent="T9"))
        value, reason = mo.extract_verified_opportunity_exposure(
            opponent_bad, "stl", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_identity_mismatch")
        # Fake verified flag/timestamp without source fields.
        fake = _outcome("ast", 4)
        fake["opportunityEvidence"] = {
            "contractVersion": od.RECORD_CONTRACT_VERSION,
            "verified": True, "observedAt": OBSERVED,
            "gameId": "G1", "playerId": "P1",
            "targetDate": "2026-10-01", "teamId": "T1",
            "units": "game_count", "values": {"potentialAssists": 7},
        }
        value, reason = mo.extract_verified_opportunity_exposure(
            fake, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_missing_source_id")
        # Missing source revision/hash and digest mismatch.
        no_rev = copy.deepcopy(base)
        no_rev["opportunityEvidence"].pop("sourceRevisionId")
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                no_rev, "ast", cutoff=CUTOFF)[1],
            "opportunity_missing_source_revision_id")
        no_hash = copy.deepcopy(base)
        no_hash["opportunityEvidence"].pop("sourceRecordSha256")
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                no_hash, "ast", cutoff=CUTOFF)[1],
            "opportunity_missing_source_record_sha256")
        tampered = copy.deepcopy(base)
        tampered["opportunityEvidence"]["values"]["potentialAssists"] = 8
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                tampered, "ast", cutoff=CUTOFF)[1],
            "opportunity_denominator_content_digest_mismatch")
        # Late observed correction.
        late_rec = _record("ast", 7, observed_at="2026-10-03T12:00:00+00:00")
        late_out = _outcome("ast", 4, record=late_rec)
        late_out["opportunityAvailableAt"] = "2026-10-03T12:00:00+00:00"
        value, reason = mo.extract_verified_opportunity_exposure(
            late_out, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "verified_opportunity_after_fit_cutoff")
        # Conflicting outer availability before observedAt.
        early = copy.deepcopy(base)
        early["opportunityAvailableAt"] = "2026-10-01T00:00:00+00:00"
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                early, "ast", cutoff=CUTOFF)[1],
            "opportunity_availability_conflict")
        # Fixture record claiming real evidence conflict.
        conflict_marker = od.build_opportunity_record(
            {"potentialAssists": 7}, source_id="verified_provider_fixture",
            source_revision_id="rev-real-conflict", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count", evidence_kind="real",
            synthetic_only=True)
        value, reason = mo.extract_verified_opportunity_exposure(
            _outcome("ast", 4, record=conflict_marker), "ast",
            cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_fixture_real_claim_conflict")

    def test_source_verifier_fail_closed_override_and_snapshot_conflict(self):
        real_rec = od.build_opportunity_record(
            {"potentialAssists": 7}, source_id="nba_stats_tracking",
            source_revision_id="rev-real-1", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count", evidence_kind="real")
        real_out = _outcome("ast", 4, record=real_rec)
        value, reason = mo.extract_verified_opportunity_exposure(
            real_out, "ast", cutoff=CUTOFF,
            require_independent_source=True)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_source_unverified")
        verifier = lambda binding: {
            "verified": True, "sourceId": binding["sourceId"],
            "sourceRevisionId": binding["sourceRevisionId"],
            "sourceRecordSha256": binding["sourceRecordSha256"],
            "contentSha256": binding["contentSha256"],
            "verificationId": "test-only-seam",
        }
        evidence = od.resolve_opportunity_stat_evidence(
            real_out, "ast", cutoff=CUTOFF, source_verifier=verifier,
            require_independent_source=True)
        self.assertTrue(evidence["eligible"])
        self.assertTrue(evidence["authoritativeSourceVerified"])
        self.assertEqual(evidence["exposure"], 7.0)
        mismatch = lambda binding: {
            "verified": True, "sourceId": "different_source",
            "sourceRevisionId": binding["sourceRevisionId"]}
        result = od.resolve_opportunity_stat_evidence(
            real_out, "ast", cutoff=CUTOFF, source_verifier=mismatch,
            require_independent_source=True)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["reason"],
                         "opportunity_source_verifier_binding_mismatch")
        # Fixture markers override verifier and are rejected for authoritative.
        fixture_out = _outcome("ast", 4, record=_record("ast", 7))
        result = od.resolve_opportunity_stat_evidence(
            fixture_out, "ast", cutoff=CUTOFF, source_verifier=verifier,
            allow_fixture=False, require_independent_source=True)
        self.assertFalse(result["eligible"])
        self.assertEqual(
            result["reason"],
            "opportunity_fixture_marker_in_authoritative_fit")
        result_diag = od.resolve_opportunity_stat_evidence(
            fixture_out, "ast", cutoff=CUTOFF, source_verifier=verifier,
            allow_fixture=True, require_independent_source=True)
        self.assertTrue(result_diag["eligible"])
        self.assertFalse(result_diag["authoritativeSourceVerified"])
        # Conflicting available snapshot/external revisions rejected.
        rec_rev2 = od.build_opportunity_record(
            {"potentialAssists": 8}, source_id="verified_provider_fixture",
            source_revision_id="rev2", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True, diagnostic_only=True)
        external = _outcome("ast", 4, record=rec_rev2)
        conflict = od.resolve_opportunity_stat_evidence(
            fixture_out, "ast",
            claims=[("external", external)], cutoff=CUTOFF,
            allow_fixture=True)
        self.assertFalse(conflict["eligible"])
        self.assertEqual(conflict["reason"],
                         "opportunity_source_revision_conflict")
        # Late snapshot correction ignored when earlier matching revision
        # available externally; late-only rejected.
        late_rec = od.build_opportunity_record(
            {"potentialAssists": 8}, source_id="verified_provider_fixture",
            source_revision_id="rev-late", observed_at="2026-10-03T12:00:00+00:00",
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True, diagnostic_only=True)
        late_snapshot_out = _outcome("ast", 4, record=late_rec)
        late_snapshot_out["opportunityAvailableAt"] = \
            "2026-10-03T12:00:00+00:00"
        earlier_available = _outcome("ast", 4, record=_record("ast", 7))
        resolved = od.resolve_opportunity_stat_evidence(
            late_snapshot_out, "ast",
            claims=[("external", earlier_available)], cutoff=CUTOFF,
            allow_fixture=True)
        self.assertTrue(resolved["eligible"])
        self.assertEqual(resolved["exposure"], 7.0)
        self.assertEqual(resolved["lateClaimsIgnored"], 1)
        late_only = od.resolve_opportunity_stat_evidence(
            late_snapshot_out, "ast", cutoff=CUTOFF, allow_fixture=True)
        self.assertFalse(late_only["eligible"])
        self.assertEqual(late_only["reason"],
                         "verified_opportunity_after_fit_cutoff")

    def test_ledger_fit_metadata_roundtrip_and_no_fixture_authority(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        model, _fold = fit_fold_for_tests(
            fixture, 1, opportunity_min_rows=4)
        # Labelled diagnostic/synthetic fixture only; never authoritative.
        self.assertFalse(model.artifact_authoritative)
        self.assertTrue(model.synthetic_only)
        self.assertFalse(model.opportunity_authority)
        self.assertEqual(model.opportunity_evidence_kind,
                         "synthetic_fixture")
        ledger = model.fit_manifest.get("opportunityConsumedLedger")
        self.assertIsInstance(ledger, dict)
        self.assertEqual(
            ledger.get("ledgerSha256"), model.opportunity_ledger["ledgerSha256"])
        self.assertEqual(
            model.fit_manifest.get("opportunityConsumedLedgerSha256"),
            ledger["ledgerSha256"])
        self.assertTrue(ledger["entryCount"] > 0)
        self.assertFalse(
            ledger["authoritativeOpportunitySourceAvailableInRepository"])
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            entry = model.opportunity_metadata[stat]
            self.assertTrue(entry["available"], stat)
            self.assertEqual(entry["unit"], "game_count")
            self.assertEqual(entry["consumedLedgerSha256"],
                             ledger["ledgerSha256"])
            self.assertFalse(entry["opportunityAuthority"])
            self.assertTrue(entry["fixtureMarked"])
            stat_entries = [row for row in ledger["entries"]
                            if row["stat"] == stat]
            self.assertTrue(stat_entries)
            for row in stat_entries:
                self.assertEqual(row["unit"], "game_count")
                self.assertEqual(row["denominator"], od.DENOMINATOR_CONTRACTS[
                    stat]["canonicalDenominatorKey"])
                self.assertIn("sourceId", row)
                self.assertIn("sourceRevisionId", row)
                self.assertTrue(row["sourceRecordSha256"])
                self.assertTrue(row["contentSha256"])
                self.assertTrue(row["labelRevisionKnownFrom"])
                self.assertEqual(
                    row["labelRevisionKnownFrom"],
                    fixture["outcomes"][row["outcomeId"]]["revisionKnownFrom"])
                self.assertEqual(row["fitCutoff"],
                                 "2025-12-25T11:59:59.999999+00:00")
                self.assertEqual(row["observedAt"],
                                 row["effectiveAvailability"])
                self.assertEqual(row["entrySha256"],
                                 od.canonical_sha256({
                                     k: v for k, v in row.items()
                                     if k != "entrySha256"}))
        self.assertFalse(model.opportunity_metadata["tov"]["available"])
        self.assertEqual(model.opportunity_metadata["tov"]["denominator"],
                         "per_minute")
        case = next(c for c in fixture["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        exposure = fixture["exposureFixtures"][case["caseId"]]
        out = model.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        metadata = out["metadata"]
        self.assertTrue(metadata["predictedOpportunitiesGeneratedBeforeTargetOutcomes"])
        self.assertFalse(metadata["targetGameOpportunitiesUsedAsPredictors"])
        self.assertFalse(metadata["opportunityAuthority"])
        self.assertEqual(metadata["opportunityEvidenceKind"],
                         "synthetic_fixture")
        self.assertEqual(metadata["opportunityLedger"]["ledgerSha256"],
                         ledger["ledgerSha256"])
        self.assertTrue(metadata["opportunityForecastInputs"][
            "originKnownCaseFeatures"])
        self.assertFalse(metadata["opportunityForecastInputs"][
            "actualTargetStatsUsed"])
        self.assertFalse(metadata["opportunityForecastInputs"][
            "laterOpportunitiesUsed"])
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            stat_meta = metadata["perStat"][stat]
            if stat_meta["opportunity_used"]:
                self.assertEqual(stat_meta["unit"], "game_count")
                self.assertEqual(
                    stat_meta["denominatorContract"]["canonicalDenominatorKey"],
                    od.DENOMINATOR_CONTRACTS[stat]["canonicalDenominatorKey"])
                self.assertTrue(
                    stat_meta["predictedOpportunitiesOriginKnownOnly"])
                self.assertFalse(
                    stat_meta["targetGameOpportunitiesUsedAsPredictors"])
                self.assertEqual(stat_meta["opportunityLedgerSha256"],
                                 ledger["ledgerSha256"])
                self.assertTrue(stat_meta["denominatorModelUsed"])
                self.assertIn("gamma_25_",
                              stat_meta["denominatorDistribution"])
        # Target-game opportunity fields never affect predictions.
        altered = copy.deepcopy(case)
        altered["opportunityEvidence"] = _record("ast", 999)
        altered["opportunityVerified"] = True
        altered["opportunityAvailableAt"] = OBSERVED
        altered_out = model.predict_counts(
            altered, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            np.testing.assert_array_equal(out["counts"][stat],
                                          altered_out["counts"][stat])
        # Artifact round-trip preserves ledger; tampering ledger rejected.
        with tempfile.TemporaryDirectory(prefix="c20-opportunity-art-") as tmp:
            artifact_dir = Path(tmp) / "fold_1"
            model.save_artifact(artifact_dir)
            loaded, manifest = mo.load_fold_artifact(artifact_dir)
            self.assertEqual(
                loaded.fit_manifest["opportunityConsumedLedger"]["ledgerSha256"],
                ledger["ledgerSha256"])
            self.assertEqual(loaded.opportunity_ledger_binding["ledgerSha256"],
                             ledger["ledgerSha256"])
            self.assertFalse(loaded.opportunity_authority)
            payload_path = artifact_dir / "payload.json"
            manifest_path = artifact_dir / "artifact_manifest.json"
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            art_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["fitManifest"]["opportunityConsumedLedger"][
                "entries"][0]["value"] = 12345
            payload_text = json.dumps(payload, ensure_ascii=False,
                                      sort_keys=True, separators=(",", ":"))
            payload_path.write_text(payload_text, encoding="utf-8")
            import hashlib
            art_manifest["files"]["payload.json"] = hashlib.sha256(
                payload_path.read_bytes()).hexdigest()
            unsigned = {k: v for k, v in art_manifest.items()
                        if k != "manifestSha256"}
            art_manifest["manifestSha256"] = mo.canonical_sha256(unsigned)
            manifest_path.write_text(
                json.dumps(art_manifest, ensure_ascii=False, sort_keys=True,
                           indent=2) + "\n", encoding="utf-8")
            with self.assertRaises((ValueError, mr.ConsumerEvidenceError)):
                mo.load_fold_artifact(artifact_dir)

    def test_independent_verifier_real_claim_fit_membership(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        modified_outcomes = copy.deepcopy(fixture["outcomes"])
        for outcome in modified_outcomes.values():
            record = outcome.get("opportunityEvidence")
            if not isinstance(record, dict):
                continue
            record.update({
                "evidenceKind": "real", "syntheticOnly": False,
                "notRealEvidence": False, "fixtureOnly": False,
                "diagnosticOnly": False, "contractFixtureOnly": False,
                "sourceId": "nba_stats_tracking",
                "sourceRevisionId": "tracking:"
                + record["sourceRevisionId"].split(":")[-1],
            })
            canonical_values = {}
            for stat in ("ast", "oreb", "dreb", "stl", "blk"):
                key = od.DENOMINATOR_CONTRACTS[stat][
                    "canonicalDenominatorKey"]
                if key in record["values"]:
                    canonical_values[key] = record["values"][key]
            record["sourceRecordSha256"] = od.canonical_sha256({
                "sourceId": record["sourceId"],
                "sourceRevisionId": record["sourceRevisionId"],
                "gameId": record["gameId"],
                "playerId": record["playerId"],
                "targetDate": record["targetDate"],
                "teamId": record.get("teamId"),
                "opponentTeamId": record.get("opponentTeamId"),
                "values": {key: od._canonical_number(value)
                           for key, value in canonical_values.items()},
            })
            record["contentSha256"] = od.compute_content_sha256(
                record, canonical_values=canonical_values,
                observed_at_iso=record["observedAt"])

        def verifier(binding):
            return {
                "verified": True,
                "sourceId": binding["sourceId"],
                "sourceRevisionId": binding["sourceRevisionId"],
                "sourceRecordSha256": binding["sourceRecordSha256"],
                "contentSha256": binding["contentSha256"],
                "verificationId": "c20-test-only-verifier-seam",
            }
        modified_fixture = dict(fixture)
        modified_fixture["outcomes"] = _real_shaped_outcome_copy(
            modified_outcomes, keep_opportunity=True)
        modified_fixture["exposureFixtures"] = _real_shaped_exposures_copy(
            fixture["exposureFixtures"])
        # C19b authoritative prediction requires the frozen feature-row digest
        # on cases; the shared synthetic builder omits it for diagnostic use.
        modified_fixture["cases"] = [
            dict(case, featureRowDigest=mo._c19b_case_feature_row_digest(case))
            for case in fixture["cases"]
        ]
        model, _fold = fit_fold_for_tests(
            modified_fixture, 1, opportunity_min_rows=4,
            extra_kwargs={"opportunity_source_verifier": verifier,
                          "synthetic_only": False,
                          "source_verifier": lambda binding, context=None: {
                              "verified": True,
                              "sourceId": "nba_stats_tracking"}})
        self.assertTrue(model.opportunity_authority)
        self.assertEqual(model.opportunity_evidence_kind, "verified_real")
        ledger = model.fit_manifest["opportunityConsumedLedger"]
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            entry = model.opportunity_metadata[stat]
            self.assertTrue(entry["available"], stat)
            self.assertTrue(entry["opportunityAuthority"], stat)
            self.assertTrue(entry["authoritativeSourceVerified"], stat)
            self.assertFalse(entry["fixtureMarked"], stat)
            by_stat = ledger["byStat"][stat]
            self.assertGreater(by_stat["authoritativeRows"], 0, stat)
            self.assertEqual(by_stat["fixtureRows"], 0, stat)
            self.assertIn("nba_stats_tracking", by_stat["sourceIds"])
        case = next(c for c in modified_fixture["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        exposure = modified_fixture["exposureFixtures"][case["caseId"]]
        out = model.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(out["metadata"]["opportunityAuthority"])
        self.assertEqual(out["metadata"]["opportunityLedger"]["ledgerSha256"],
                         ledger["ledgerSha256"])
        # Test-only verifier seam; this is not real evidence or activation.

    def test_strict_authoritative_fit_rejects_fixture_opportunity_evidence(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        from .test_ml_counts_oof import fold_spec
        plan = mo.build_fold_plan(
            fixture["cases"], fixture["outcomes"],
            revision_store=fixture["revisionStore"],
            folds=[fold_spec(1)], scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True,
            execution_timestamp=FIXED_TIMESTAMP)
        cutoff = plan["folds"][0]["staticFitCutoff"]
        snapshot = mo.resolve_training_label_snapshot(
            fixture["outcomes"], cutoff=cutoff,
            revision_store=fixture["revisionStore"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        rows, _cases, summary = mo._select_training_rows(
            fixture["cases"],
            _real_shaped_outcome_copy(
                fixture["outcomes"], keep_opportunity=False),
            snapshot,
            cutoff=cutoff,
            feature_columns=mc.resolve_feature_columns(None),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True,
            synthetic_only=False,
            opportunity_evidence=fixture["outcomes"])
        opportunity = summary["opportunity"]
        self.assertTrue(opportunity["tableAvailable"])
        self.assertFalse(opportunity["verifiedAvailable"])
        self.assertEqual(opportunity["reason"],
                         "opportunity_fixture_evidence_not_authoritative")
        self.assertEqual(opportunity["evidenceKind"], "unspecified")
        self.assertFalse(opportunity["opportunityAuthority"])
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            self.assertEqual(opportunity["eligibleRowsByStat"][stat], 0)
            self.assertTrue(opportunity["rejectedReasonsByStat"][stat].get(
                "opportunity_fixture_marker_in_authoritative_fit"))
            self.assertNotIn(stat, rows[0]["opportunity"])
        self.assertFalse(opportunity["perMinuteFallbackRetained"] is False)
        # A real-claim record without an independent source verifier is
        # rejected fail-closed too (current main has no authoritative source).
        modified_outcomes = copy.deepcopy(fixture["outcomes"])
        for outcome in modified_outcomes.values():
            record = outcome.get("opportunityEvidence")
            if isinstance(record, dict):
                record["evidenceKind"] = "real"
                record["syntheticOnly"] = False
                record["notRealEvidence"] = False
                record["fixtureOnly"] = False
                record["diagnosticOnly"] = False
                record["sourceId"] = "nba_stats_tracking"
                record["sourceRevisionId"] = (
                    "tracking-rev:" + record["sourceRevisionId"].split(":")[-1])
                # Recompute source hash/content under the changed identity.
                record["sourceRecordSha256"] = od.canonical_sha256({
                    "sourceId": record["sourceId"],
                    "sourceRevisionId": record["sourceRevisionId"],
                    "gameId": record["gameId"],
                    "playerId": record["playerId"],
                    "targetDate": record["targetDate"],
                    "teamId": record.get("teamId"),
                    "opponentTeamId": record.get("opponentTeamId"),
                    "values": {k: od._canonical_number(v)
                               for k, v in record["values"].items()},
                })
                canonical_values = {
                    od.DENOMINATOR_CONTRACTS[
                        stat]["canonicalDenominatorKey"]: record["values"][
                            od.DENOMINATOR_CONTRACTS[
                                stat]["canonicalDenominatorKey"]]
                    for stat in ("ast", "oreb", "dreb", "stl", "blk")
                    if od.DENOMINATOR_CONTRACTS[
                        stat]["canonicalDenominatorKey"] in record["values"]
                }
                record["contentSha256"] = od.compute_content_sha256(
                    record, canonical_values=canonical_values,
                    observed_at_iso=record["observedAt"])
        modified_outcomes = _real_shaped_outcome_copy(
            modified_outcomes, keep_opportunity=True)
        snapshot_real = mo.resolve_training_label_snapshot(
            modified_outcomes, cutoff=cutoff,
            revision_store=fixture["revisionStore"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        _rows, _cases, summary_real = mo._select_training_rows(
            fixture["cases"], modified_outcomes, snapshot_real,
            cutoff=cutoff,
            feature_columns=mc.resolve_feature_columns(None),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True,
            synthetic_only=False)
        opportunity_real = summary_real["opportunity"]
        self.assertFalse(opportunity_real["verifiedAvailable"])
        self.assertEqual(
            opportunity_real["reason"],
            "opportunity_source_unverified_no_authoritative_source")
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            self.assertTrue(opportunity_real["rejectedReasonsByStat"][stat].get(
                "opportunity_source_unverified"))

    def test_ml_counts_consumed_ledger_metadata_and_legacy_denominator(self):
        # ml_counts legacy path requires the same structured record/ledger.
        bare = _outcome("ast", 4)
        bare.pop("opportunityEvidence", None)
        self.assertIsNone(mc.outcome_opportunity_exposure(bare, "ast"))
        outcome = _outcome("ast", 4, record=_record("ast", 7))
        self.assertEqual(mc.outcome_opportunity_exposure(
            outcome, "ast", cutoff=CUTOFF), 7.0)
        real_rec = od.build_opportunity_record(
            {"potentialAssists": 7}, source_id="nba_stats_tracking",
            source_revision_id="rev-real-no-verifier",
            observed_at=OBSERVED, game_id="G1", player_id="P1",
            target_date="2026-10-01", team_id="T1",
            units="game_count", evidence_kind="real")
        self.assertIsNone(mc.outcome_opportunity_exposure(
            _outcome("ast", 4, record=real_rec), "ast", cutoff=CUTOFF,
            require_independent_source=True))
        # Direct ml_counts fit retains ledger and never claims real authority
        # for synthetic diagnostic records.
        from .test_ml_counts import fit_small, future_case, marginal_exposure, \
            synthetic_training_set
        cases, outcomes = synthetic_training_set(count=12, opportunity=True)
        model = fit_small(cases, outcomes)
        summary = model.opportunity_summary()
        self.assertTrue(summary["ast"]["available"])
        self.assertFalse(summary["ast"]["opportunityAuthority"])
        self.assertTrue(summary["ast"]["fixtureMarked"])
        self.assertEqual(summary["ast"]["unit"], "game_count")
        self.assertEqual(summary["ast"]["denominatorContract"][
            "canonicalDenominatorKey"], "potentialAssists")
        ledger = model.fit_manifest.get("opportunityConsumedLedger")
        self.assertIsInstance(ledger, dict)
        self.assertEqual(ledger["ledgerSha256"],
                         summary["ast"]["consumedLedgerSha256"])
        self.assertEqual(model.opportunity_ledger_binding["ledgerSha256"],
                         ledger["ledgerSha256"])
        case = future_case(cases[0])
        exposure = marginal_exposure(case, 40)
        out = model.predict_counts(case, exposure, seed=case["seed"])
        self.assertTrue(out["metadata"]["predictedOpportunitiesGeneratedBeforeTargetOutcomes"])
        self.assertFalse(out["metadata"]["opportunityAuthority"])
        self.assertEqual(out["metadata"]["opportunityLedger"]["ledgerSha256"],
                         ledger["ledgerSha256"])
        self.assertEqual(out["componentOutput"]["provenance"][
            "opportunityLedgerSha256"], ledger["ledgerSha256"])
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            meta = out["metadata"]["perStat"][stat]
            if meta.get("opportunityUsed"):
                self.assertEqual(meta["unit"], "game_count")
                self.assertIn("gamma_25_", meta["denominatorDistribution"])


if __name__ == "__main__":
    unittest.main()
