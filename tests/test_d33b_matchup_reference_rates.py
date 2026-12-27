"""D33b — guard matchup adjustments against zero or invalid reference rates.

All fixtures are synthetic contract-only in-memory rows or temporary SQLite
databases in the system temporary directory; no real data or network access is involved.
"""
import json
import math
import unittest
import warnings
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from . import model, replay_origin
from .context import TeamHistory, teammate_roles
from .service import _save_appearances, _save_team_games, connect
from .test_replay_origin import STANDARD_WEIGHTS, make_row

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
