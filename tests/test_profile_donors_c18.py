"""C18 regression tests for validated released forecast donor profiles.

All fixtures are compact in-memory/temp-database synthetic rows; no raw
play-by-play is stored.  Tests exercise the ordinary released ``make_profile``/
``forecast`` path, the opt-in research export, origin-aware replay
(``production_forecast``), the released calibration case producer and the
normal refresh snapshot path.
"""
from __future__ import annotations

import copy
import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import calibration, closing, model, periods, profile_donors
from . import replay_origin, scoring_line, service
from .context import TeamHistory
from .model import forecast, make_profile, scoring_version
from .test_replay_origin import (
    STANDARD_WEIGHTS, _refresh_scope, build_refresh_fixture,
    deployable_calibration_payload, make_row, run_refresh)
from .service import connect, pack, unpack


PLAYER = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
GAME = {"id": "target", "gameId": "target", "week": 10,
        "date": "2026-11-20", "home": "DEN", "away": "LAL",
        "tipoff": "2026-11-20T00:00:00Z"}
WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
           "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8}


def add_period_counts(row, *, period=3):
    row["periodCounts"] = {
        stat: [0, 0, 0, 0, 0] for stat in model.PERIOD_COUNTS}
    for stat in model.PERIOD_COUNTS:
        row["periodCounts"][stat][period] = int(row[stat])
    return row


def valid_row(index, *, player="p1", team="DEN", **overrides):
    day = (date(2026, 11, 1) + timedelta(days=index)).isoformat()
    make_keys = (
        "starter", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb",
        "dreb", "ast", "stl", "blk", "tov", "pf", "quarter")
    kwargs = {key: overrides[key] for key in make_keys if key in overrides}
    row = make_row(
        day, game=f"g-{player}-{index}", player=player, team=team,
        opponent="LAL", minutes=overrides.pop("minutes", 30.0), **kwargs)
    if "pts" in overrides:
        row["pts"] = overrides["pts"]
    if "status" in overrides:
        row["status"] = overrides["status"]
    return add_period_counts(row)


def rows_for(count=10, **kwargs):
    return [valid_row(index, **kwargs) for index in range(count)]


def assert_draws_canonical(test, result, *, n=32):
    research = result["_research"]
    test.assertTrue(research["lineValidation"]["valid"])
    test.assertTrue(research["lineValidation"]["wholeLineRescoreExact"])
    test.assertTrue(research["flags"]["lineEvidenceComplete"])
    test.assertEqual(research["scoreDraws"], result["_draws"])
    test.assertEqual(len(research["lines"]), n)
    for counted, minutes in zip(research["lines"], research["minutes"]):
        counts = {field: counted[field] for field in model.COUNTS}
        scoring_line.validate_scoring_line(counts, require_complete=True)
        scoring_line.validate_minutes_value(minutes, allow_zero=True)


class ReconciledDonorReproductionTest(unittest.TestCase):
    def test_twelve_mutated_q4_rows_fall_back_without_artificial_quarter_output(self):
        rows = [make_row((date(2026, 11, 1) + timedelta(days=i)).isoformat(),
                         game=f"g{i}", player="p1", team="DEN",
                         opponent="LAL") for i in range(12)]
        for row in rows:
            row["quarter"][3]["attempts"][0] += 10
        for row in rows:
            self.assertEqual(periods.validate_quarter(row),
                             (False, "quarter_shot_totals_mismatch"))
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertIsNotNone(profile)
        self.assertEqual(profile["quarterGames"], 0)
        self.assertEqual(profile["quarterMinutes"], 0)
        self.assertNotIn("rates", profile)
        self.assertNotIn("quarterRows", profile)
        self.assertNotIn("countParameters", profile)
        self.assertEqual(len(profile["rows"]), 12)
        coverage = profile["donorCoverage"]
        self.assertEqual(coverage["rawRows"], 12)
        self.assertEqual(coverage["eligibleRows"], 12)
        self.assertEqual(coverage["excludedRows"], 0)
        self.assertEqual(coverage["excludedReasons"], {})
        self.assertEqual(coverage["quarter"]["eligibleGames"], 0)
        self.assertEqual(coverage["quarter"]["reconciledQuarterGames"], 0)
        self.assertEqual(coverage["quarter"]["reconciledQuarterMinutes"], 0)
        self.assertEqual(coverage["quarter"]["rejectedRows"], 12)
        self.assertEqual(coverage["quarter"]["rejectedReasons"],
                         {"quarter:quarter_shot_totals_mismatch": 12})
        self.assertFalse(coverage["closing"]["available"])
        self.assertTrue(coverage["hasInvalidDonors"])
        self.assertTrue(profile["profileIdentity"]["bindsRevisionsAndAvailability"])
        identity = profile["profileIdentity"]["sourceDigest"]

        normal = forecast(PLAYER, GAME, rows, WEIGHTS, None, n=64, seed=7)
        self.assertEqual(normal["forecastBasis"], "assumes_playing")
        self.assertEqual(normal["sample"]["games"], 12)
        self.assertEqual(normal["sample"]["quarterGames"], 0)
        self.assertEqual(normal["sample"]["fourthQuarterMinutes"], 0)
        self.assertIn("GAME_TOTALS_FALLBACK", normal["reasonCodes"])
        self.assertNotIn("QUARTER_FEATURES", normal["reasonCodes"])
        self.assertIn("donorCoverage", normal)
        self.assertEqual(normal["donorCoverage"]["quarter"]["rejectedRows"], 12)
        self.assertEqual(normal["verifiedQuarterCountGames"], {})
        self.assertIsNotNone(normal["projectedFpts"]["p50"])

        # Removing the unreconciled quarter entirely produces the same
        # deterministic full-game distribution (no artificial quarter draws).
        stripped = [{key: value for key, value in row.items()
                     if key != "quarter"} for row in rows]
        stripped_profile = make_profile(stripped, "DEN", date(2026, 11, 20))
        self.assertEqual(stripped_profile["quarterGames"], 0)
        self.assertEqual(stripped_profile["donorCoverage"]["quarter"]["rejectedRows"], 0)
        self.assertEqual(len(stripped_profile["rows"]), 12)
        stripped_result = forecast(
            PLAYER, GAME, stripped, WEIGHTS, None, n=64, seed=7)
        self.assertEqual(normal["_draws"], stripped_result["_draws"])
        self.assertEqual(normal["projectedFpts"], stripped_result["projectedFpts"])
        self.assertNotIn("donorCoverage", stripped_result)

        researched = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=64, seed=7,
            research_export=True)
        self.assertEqual(researched["_draws"], normal["_draws"])
        assert_draws_canonical(self, researched, n=64)
        self.assertEqual(profile["profileIdentity"]["sourceDigest"], identity)

    def test_valid_quarter_rows_unaffected_by_invalid_quarter_neighbors(self):
        valid = rows_for(12)
        dirty = []
        for index in range(2):
            row = valid_row(12 + index, minutes=27.0)
            row["quarter"][3]["attempts"][0] += 10
            dirty.append(row)
        clean_profile = make_profile(valid, "DEN", date(2026, 11, 20))
        mixed_profile = make_profile(valid + dirty, "DEN", date(2026, 11, 20))
        self.assertIsNotNone(clean_profile)
        self.assertIsNotNone(mixed_profile)
        self.assertEqual(mixed_profile["quarterGames"], 12)
        self.assertEqual(mixed_profile["quarterRows"], clean_profile["quarterRows"])
        np.testing.assert_allclose(
            mixed_profile["rates"], clean_profile["rates"])
        np.testing.assert_allclose(
            mixed_profile["conversion"], clean_profile["conversion"])
        np.testing.assert_allclose(
            mixed_profile["quarterWeights"], clean_profile["quarterWeights"])
        self.assertEqual(mixed_profile["quarterMinutes"],
                         clean_profile["quarterMinutes"])
        coverage = mixed_profile["donorCoverage"]
        self.assertEqual(coverage["eligibleRows"], 14)
        self.assertEqual(coverage["excludedRows"], 0)
        self.assertEqual(coverage["quarter"]["eligibleGames"], 12)
        self.assertEqual(coverage["quarter"]["rejectedRows"], 2)
        self.assertEqual(coverage["quarter"]["rejectedReasons"],
                         {"quarter:quarter_shot_totals_mismatch": 2})
        # No period-count rows are present in this fixture, so the default
        # quarter score distribution is unchanged for the same seed.
        clean = forecast(PLAYER, GAME, valid, WEIGHTS, None, n=64, seed=11)
        mixed = forecast(PLAYER, GAME, valid + dirty, WEIGHTS, None,
                         n=64, seed=11)
        self.assertEqual(clean["_draws"], mixed["_draws"])
        self.assertEqual(clean["projectedFpts"], mixed["projectedFpts"])
        self.assertEqual(clean["sample"]["quarterGames"], 12)
        self.assertEqual(mixed["sample"]["quarterGames"], 12)
        self.assertNotIn("donorCoverage", clean)
        self.assertIn("donorCoverage", mixed)

    def test_period_stat_failure_is_independent_and_supported_in_forecast(self):
        rows = rows_for(10)
        rows[0]["periodCounts"]["ast"] = [0, 0, rows[0]["ast"] + 1, 0, 0]
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        coverage = profile["donorCoverage"]
        self.assertEqual(coverage["periodCounts"]["statSupport"]["ast"], 9)
        self.assertEqual(coverage["periodCounts"]["statSupport"]["dreb"], 10)
        self.assertEqual(coverage["periodCounts"]["statSupport"]["oreb"], 10)
        self.assertEqual(
            coverage["periodCounts"]["statRejectedReasons"]["ast"],
            {"period_count_total_mismatch": 1})
        self.assertEqual(coverage["periodCounts"]["rejectedStatRows"], 1)
        self.assertEqual(profile["countGames"]["ast"], 9)
        self.assertEqual(profile["countGames"]["dreb"], 10)
        self.assertEqual(profile["countGames"]["oreb"], 10)
        calibration_value = {"boxScoreCountStats": ["ast", "dreb"]}
        first = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=64, seed=19,
            calibration=calibration_value, research_export=True)
        second = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=64, seed=19,
            calibration=calibration_value)
        self.assertEqual(first["_draws"], second["_draws"])
        self.assertEqual(first["verifiedQuarterCountGames"]["ast"], 9)
        self.assertEqual(first["verifiedQuarterCountGames"]["dreb"], 10)
        self.assertEqual(first["quarterModeledStats"], ["ast", "dreb"])
        assert_draws_canonical(self, first, n=64)


class DonorValidationEdgeCaseTest(unittest.TestCase):
    def test_exposure_and_shape_rejections(self):
        # Wrong minutes/exposure sum.
        rows = rows_for(10)
        rows[0]["quarter"][0]["seconds"] += 60
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertEqual(profile["quarterGames"], 9)
        self.assertEqual(
            profile["donorCoverage"]["quarter"]["rejectedReasons"],
            {"quarter:quarter_exposure_mismatch": 1})
        self.assertEqual(
            profile["donorCoverage"]["periodCounts"]["statSupport"]["ast"], 9)
        self.assertEqual(
            profile["donorCoverage"]["periodCounts"]["statRejectedReasons"]["ast"],
            {"invalid_quarter_exposure:quarter_exposure_mismatch": 1})

        # Individual regulation quarter > 12 minutes while aggregate matches.
        rows = rows_for(10)
        rows[0]["quarter"][0]["seconds"] += 300
        rows[0]["quarter"][1]["seconds"] -= 300
        self.assertEqual(periods.validate_quarter(rows[0]), (True, None))
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertEqual(profile["quarterGames"], 9)
        self.assertEqual(
            profile["donorCoverage"]["quarter"]["rejectedReasons"],
            {"quarter:period_exceeds_cap": 1})

        # Malformed quarter shape and malformed count vector are independent.
        rows = rows_for(10)
        rows[0]["quarter"] = rows[0]["quarter"][:4]
        rows[1]["periodCounts"]["ast"] = [0, 0, 1]
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        coverage = profile["donorCoverage"]
        self.assertEqual(coverage["quarter"]["eligibleGames"], 9)
        self.assertIn("quarter:invalid_quarter_shape",
                      coverage["quarter"]["rejectedReasons"])
        self.assertEqual(coverage["periodCounts"]["statSupport"]["ast"], 8)
        self.assertEqual(coverage["periodCounts"]["statSupport"]["dreb"], 9)
        self.assertEqual(
            coverage["periodCounts"]["statRejectedReasons"]["ast"].get(
                "invalid_period_count_shape"), 1)

        # Overtime-only appearance (zero regulation exposure) remains a valid
        # reconciled quarter donor, as do sub-2-second box/exposure rounding
        # differences within the existing periods tolerance.
        overtime_only = valid_row(0, minutes=1.0)
        overtime_only["quarter"] = [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(4)] + [
            {"seconds": 60.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        overtime_only["quarter"][4]["attempts"] = [
            overtime_only["fga"] - overtime_only["fg3a"],
            overtime_only["fg3a"], overtime_only["fta"]]
        overtime_only["quarter"][4]["makes"] = [
            overtime_only["fgm"] - overtime_only["fg3m"],
            overtime_only["fg3m"], overtime_only["ftm"]]
        add_period_counts(overtime_only, period=4)
        rounded = valid_row(1, minutes=30.0166667)
        rounded["quarter"] = [
            {"seconds": 450.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(4)] + [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        rounded["quarter"][3]["attempts"] = [
            rounded["fga"] - rounded["fg3a"], rounded["fg3a"], rounded["fta"]]
        rounded["quarter"][3]["makes"] = [
            rounded["fgm"] - rounded["fg3m"], rounded["fg3m"], rounded["ftm"]]
        add_period_counts(rounded)
        special_rows = [overtime_only, rounded] + [
            valid_row(index) for index in range(2, 10)]
        special_profile = make_profile(special_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(special_profile["quarterGames"], 10)
        self.assertEqual(
            special_profile["donorCoverage"]["quarter"]["overtimeGames"], 1)
        self.assertEqual(
            special_profile["donorCoverage"]["quarter"]["rejectedRows"], 0)
        self.assertEqual(
            special_profile["donorCoverage"]["periodCounts"]["statSupport"]["ast"], 10)
        special_result = forecast(
            PLAYER, GAME, special_rows, WEIGHTS, None, n=32, seed=31,
            research_export=True)
        assert_draws_canonical(self, special_result, n=32)

    def test_positive_count_without_exposure_and_other_invalid_vectors(self):
        rows = []
        for index in range(10):
            row = valid_row(index, minutes=24.0)
            row.update(fga=8, fgm=3, fg3a=2, fg3m=1, fta=2, ftm=1,
                       pts=2 * (3 - 1) + 3 * 1 + 1)
            row["quarter"] = [
                {"seconds": 720.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                for _ in range(4)] + [
                {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
            row["quarter"][0]["seconds"] = 0.0
            row["quarter"][3]["seconds"] = 0.0
            row["quarter"][1]["attempts"] = [row["fga"] - row["fg3a"],
                                             row["fg3a"], row["fta"]]
            row["quarter"][1]["makes"] = [row["fgm"] - row["fg3m"],
                                          row["fg3m"], row["ftm"]]
            row["periodCounts"] = {
                stat: [0, int(row[stat]), 0, 0, 0]
                for stat in model.PERIOD_COUNTS}
            row["periodCounts"]["stl"] = [1, 0, 0, 0, 0]
            rows.append(row)
        for row in rows:
            self.assertEqual(periods.validate_quarter(row), (True, None))
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        coverage = profile["donorCoverage"]
        self.assertEqual(coverage["periodCounts"]["statSupport"]["stl"], 0)
        self.assertEqual(
            coverage["periodCounts"]["statRejectedReasons"]["stl"],
            {"period_count_without_exposure": 10})
        for stat in ("oreb", "dreb", "ast", "blk", "tov"):
            self.assertEqual(coverage["periodCounts"]["statSupport"][stat], 10)
        self.assertNotIn("stl", profile.get("countParameters", {}))
        self.assertNotIn("stl", profile.get("countGames", {}))
        result = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=32, seed=5,
            calibration={"boxScoreCountStats": ["stl"]}, research_export=True)
        self.assertEqual(result["quarterModeledStats"], [])
        assert_draws_canonical(self, result, n=32)

        # Non-mapping periodCounts marks only count support unavailable, not
        # the valid full-game box or quarter donor.
        rows2 = rows_for(10)
        rows2[0]["periodCounts"] = ["bad"]
        profile2 = make_profile(rows2, "DEN", date(2026, 11, 20))
        self.assertEqual(profile2["quarterGames"], 10)
        self.assertEqual(profile2["donorCoverage"]["periodCounts"]["statSupport"]["ast"], 9)
        self.assertEqual(
            profile2["donorCoverage"]["periodCounts"]["statRejectedReasons"]["ast"],
            {"invalid_period_counts_shape": 1})
        self.assertEqual(profile2["rows"][0]["periodCounts"], ["bad"])

    def test_malformed_box_rows_are_excluded_with_explicit_coverage(self):
        cases = [
            ("makes_exceed_attempts",
             lambda row: row.update(
                 fgm=20, pts=2 * (20 - row["fg3m"]) + 3 * row["fg3m"] + row["ftm"]),
             "invalid_box_score:makes_exceed_attempts"),
            ("points_identity_failed",
             lambda row: row.update(pts=row["pts"] + 5),
             "invalid_box_score:points_identity_failed"),
            ("missing_score_fields",
             lambda row: row.pop("tov", None),
             "missing_score_fields"),
            ("negative_count",
             lambda row: row.update(ast=-1),
             "invalid_box_score:invalid_count:ast"),
        ]
        for name, mutate, reason in cases:
            with self.subTest(case=name):
                rows = rows_for(10)
                mutate(rows[0])
                profile = make_profile(rows, "DEN", date(2026, 11, 20))
                self.assertEqual(profile["donorCoverage"]["eligibleRows"], 9)
                self.assertEqual(profile["donorCoverage"]["excludedRows"], 1)
                self.assertEqual(
                    profile["donorCoverage"]["excludedReasons"], {reason: 1})
                self.assertEqual(profile["quarterGames"], 9)
                result = forecast(PLAYER, GAME, rows, WEIGHTS, None, n=32, seed=3)
                self.assertEqual(result["forecastBasis"], "assumes_playing")
                self.assertIn("donorCoverage", result)

                all_bad = rows_for(10)
                for row in all_bad:
                    mutate(row)
                self.assertIsNone(make_profile(all_bad, "DEN", date(2026, 11, 20)))
                unavailable = forecast(
                    PLAYER, GAME, all_bad, WEIGHTS, None, n=16, seed=3,
                    research_export=True)
                self.assertEqual(unavailable["forecastBasis"], "unavailable")
                self.assertIsNone(unavailable["projectedFpts"])
                if name == "missing_score_fields":
                    self.assertIn("MISSING_REQUIRED_COUNT_EVIDENCE",
                                  unavailable["reasonCodes"])
                    self.assertEqual(
                        unavailable["donorCoverage"]["missingScoreFields"], ["tov"])
                self.assertIn("donorCoverage", unavailable)
                self.assertEqual(unavailable["_research"]["forecastBasis"], "unavailable")

    def test_valid_rare_zero_low_minute_zero_counts_overtime_and_dnp(self):
        # Valid rare zero counts remain supported and modelable.
        rows = []
        for index in range(10):
            row = valid_row(index, blk=0, stl=0)
            rows.append(row)
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertEqual(profile["donorCoverage"]["periodCounts"]["statSupport"]["blk"], 10)
        self.assertEqual(profile["donorCoverage"]["periodCounts"]["statSupport"]["stl"], 10)
        self.assertEqual(profile["countGames"]["blk"], 10)
        self.assertEqual(profile["countGames"]["stl"], 10)
        result = forecast(
            PLAYER, GAME, rows, {"blk": 1.0, "stl": 1.0}, None, n=64, seed=13,
            calibration={"boxScoreCountStats": ["blk", "stl"]},
            research_export=True)
        self.assertEqual(result["quarterModeledStats"], ["blk", "stl"])
        assert_draws_canonical(self, result, n=64)
        for line in result["_research"]["lines"]:
            self.assertGreaterEqual(line["blk"], 0)
            self.assertGreaterEqual(line["stl"], 0)

        # Valid low-minute game with valid zero counts stays a donor.
        low = valid_row(0, minutes=0.5, fga=0, fgm=0, fg3a=0, fg3m=0,
                        fta=0, ftm=0, oreb=0, dreb=0, ast=0, stl=0, blk=0,
                        tov=0, pts=0)
        low["quarter"] = [
            {"seconds": 7.5, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(4)] + [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        low["periodCounts"] = {
            stat: [0, 0, 0, 0, 0] for stat in model.PERIOD_COUNTS}
        low_rows = [low] + rows_for(9)
        low_profile = make_profile(low_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(low_profile["quarterGames"], 10)
        self.assertEqual(low_profile["donorCoverage"]["excludedRows"], 0)
        self.assertEqual(low_profile["donorCoverage"]["periodCounts"]["statSupport"]["blk"], 10)
        low_result = forecast(
            PLAYER, GAME, low_rows, WEIGHTS, None, n=32, seed=17,
            research_export=True)
        assert_draws_canonical(self, low_result, n=32)

        # Valid zero-count game remains eligible instead of being dropped.
        zero_rows = rows_for(10)
        zero = zero_rows[0]
        zero.update(fga=0, fgm=0, fg3a=0, fg3m=0, fta=0, ftm=0, oreb=0,
                    dreb=0, ast=0, stl=0, blk=0, tov=0, pts=0, min=10.0)
        zero["quarter"] = [
            {"seconds": 150.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(4)] + [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        add_period_counts(zero)
        zero_profile = make_profile(zero_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(zero_profile["quarterGames"], 10)
        self.assertEqual(zero_profile["donorCoverage"]["eligibleRows"], 10)
        self.assertEqual(zero_profile["donorCoverage"]["quarter"]["totalMinutes"], 280.0)

        # Multi-OT aggregate overtime exposure compatible with total minutes.
        overtime_rows = []
        for index in range(10):
            row = valid_row(index, minutes=58.0)
            row["quarter"] = [
                {"seconds": 720.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                for _ in range(4)] + [
                {"seconds": 600.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
            row["quarter"][3]["attempts"] = [
                row["fga"] - row["fg3a"], row["fg3a"], row["fta"]]
            row["quarter"][3]["makes"] = [
                row["fgm"] - row["fg3m"], row["fg3m"], row["ftm"]]
            add_period_counts(row)
            overtime_rows.append(row)
        ot_profile = make_profile(overtime_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(ot_profile["quarterGames"], 10)
        self.assertEqual(
            ot_profile["donorCoverage"]["quarter"]["overtimeGames"], 10)
        self.assertEqual(
            ot_profile["donorCoverage"]["quarter"]["reconciledQuarterMinutes"], 580.0)
        self.assertEqual(ot_profile["donorCoverage"]["quarter"]["overtimeMinutes"], 100.0)
        ot_result = forecast(
            PLAYER, GAME, overtime_rows, WEIGHTS, None, n=32, seed=23,
            research_export=True)
        assert_draws_canonical(self, ot_result, n=32)
        self.assertLessEqual(max(ot_result["_research"]["minutes"]), 60.0)

        # Positive-minute contradictory DNP is excluded from every donor group.
        dnp_rows = rows_for(10)
        dnp_rows[0]["status"] = "DNP - Coach's Decision"
        profile = make_profile(dnp_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(profile["donorCoverage"]["eligibleRows"], 9)
        self.assertEqual(profile["donorCoverage"]["excludedRows"], 1)
        self.assertEqual(
            profile["donorCoverage"]["excludedReasons"],
            {"contradictory_nonappearance": 1})
        self.assertEqual(profile["quarterGames"], 9)
        self.assertNotIn(dnp_rows[0], profile["rows"])
        single = valid_row(0)
        single["status"] = "DNP"
        self.assertIsNone(make_profile([single], "DEN", date(2026, 11, 20)))
        unavailable = forecast(PLAYER, GAME, [single], WEIGHTS, None, n=8)
        self.assertEqual(unavailable["forecastBasis"], "unavailable")
        self.assertIn("contradictory_nonappearance",
                      unavailable["donorCoverage"]["excludedReasons"])

    def test_closing_availability_and_rejection_coverage(self):
        rows = rows_for(10)
        for index, row in enumerate(rows):
            close = index % 2 == 0
            row["closing"] = {
                "version": closing.CLOSING_VERSION,
                "featureVersion": closing.CLOSING_FEATURE_VERSION,
                "reconciled": True, "close": close, "overtime": False,
                "minutes": 4.0 if close else 1.0,
                "fga": 2 if close else 0, "fta": 1 if close else 0,
                "pts": 4 if close else 0,
                "branch": "close" if close else "lopsided",
            }
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        coverage = profile["donorCoverage"]["closing"]
        self.assertTrue(coverage["available"])
        self.assertEqual(coverage["usableGames"], 10)
        self.assertEqual(coverage["rejectedRows"], 0)
        self.assertEqual(coverage["closeGames"], 5)
        self.assertEqual(coverage["lopsidedGames"], 5)
        self.assertTrue(profile["closingModel"]["available"])
        rows[0]["closing"]["minutes"] = 99.0
        invalid = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertEqual(invalid["quarterGames"], 10)
        self.assertEqual(invalid["donorCoverage"]["closing"]["usableGames"], 9)
        self.assertEqual(invalid["donorCoverage"]["closing"]["rejectedRows"], 1)
        self.assertEqual(
            invalid["donorCoverage"]["closing"]["rejectedReasons"],
            {"closing:closing_minutes_exceed_q4": 1})
        self.assertEqual(invalid["donorCoverage"]["quarter"]["rejectedRows"], 0)
        result = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=32, seed=29,
            closing_probability=0.5, research_export=True)
        assert_draws_canonical(self, result, n=32)
        for row in rows:
            row["closing"]["minutes"] = 99.0
        none_profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertNotIn("closingModel", none_profile)
        self.assertFalse(none_profile["donorCoverage"]["closing"]["available"])
        self.assertEqual(none_profile["donorCoverage"]["closing"]["rejectedRows"], 10)


class OriginReplayAndCalibrationTest(unittest.TestCase):
    def test_historical_revisions_recovered_quarter_and_profile_cache_identity(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "origin-profile.db")
            try:
                rows = []
                for index in range(12):
                    day = (date(2026, 11, 1) + timedelta(days=index * 2)).isoformat()
                    rows.append(make_row(day, game=f"g{index}", player="p1",
                                         team="DEN", opponent="LAL"))
                old = [{key: value for key, value in row.items()
                        if key not in {"quarter", "periodCounts"}}
                       for row in rows]
                service._save_appearances(
                    db, old, "2026-11-10T12:00:00+00:00")
                service._save_appearances(
                    db, rows, "2026-11-25T12:00:00+00:00")
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                target = date(2026, 12, 5)
                game = {"id": "target", "gameId": "target", "week": 10,
                        "date": target.isoformat(), "home": "DEN",
                        "away": "LAL", "tipoff": target.isoformat() + "T00:00:00Z"}
                common = dict(
                    player_id="p1", game=game, team="DEN", opponent="LAL",
                    player=PLAYER, target_date=target, n=64, seed=7,
                    include_role=False, include_closing=False,
                    include_context=False, include_calibration=False)
                cache = {}
                early_evidence = index.evidence(
                    "2026-11-20T12:00:00+00:00", target_date=target.isoformat(),
                    scoring_weights=WEIGHTS, include_team=False,
                    include_role_events=False, include_injuries=False,
                    calibration_mode="none")
                early_internal = {}
                early = replay_origin.production_forecast(
                    early_evidence, profile_cache=cache,
                    internal=early_internal, **common)
                self.assertEqual(early["forecastBasis"], "assumes_playing")
                self.assertEqual(early["sample"]["quarterGames"], 0)
                self.assertIn("GAME_TOTALS_FALLBACK", early["reasonCodes"])
                early_profile = early_internal["profile"]
                self.assertEqual(
                    early_profile["donorCoverage"]["quarter"]["eligibleGames"], 0)
                self.assertTrue(
                    early_profile["donorCoverage"]["quarter"]["missingRows"])
                self.assertEqual(len(cache), 1)

                late_evidence = index.evidence(
                    "2026-12-01T12:00:00+00:00", target_date=target.isoformat(),
                    scoring_weights=WEIGHTS, include_team=False,
                    include_role_events=False, include_injuries=False,
                    calibration_mode="none")
                late_internal = {}
                late = replay_origin.production_forecast(
                    late_evidence, profile_cache=cache,
                    internal=late_internal, **common)
                self.assertEqual(late["forecastBasis"], "assumes_playing")
                self.assertEqual(late["sample"]["quarterGames"], 12)
                self.assertIn("QUARTER_FEATURES", late["reasonCodes"])
                late_profile = late_internal["profile"]
                self.assertEqual(
                    late_profile["donorCoverage"]["quarter"]["eligibleGames"], 12)
                self.assertNotEqual(
                    early_profile["profileIdentity"]["sourceDigest"],
                    late_profile["profileIdentity"]["sourceDigest"])
                self.assertNotEqual(early["_draws"], late["_draws"])
                # The same cache cannot alias the two validated source vintages.
                self.assertEqual(len(cache), 2)
                repeated_internal = {}
                repeated = replay_origin.production_forecast(
                    late_evidence, profile_cache=cache,
                    internal=repeated_internal, **common)
                self.assertEqual(repeated["_draws"], late["_draws"])
                self.assertEqual(len(cache), 2)
                self.assertIs(repeated_internal["profile"],
                              late_profile)
            finally:
                db.close()

        # Availability fields alone bind a different profile identity even
        # with identical source bodies.
        body = rows_for(8)
        first = make_profile(body, "DEN", date(2026, 11, 20))
        second_rows = copy.deepcopy(body)
        second_rows[0]["_known_from"] = "2026-11-02T12:00:00+00:00"
        second = make_profile(second_rows, "DEN", date(2026, 11, 20))
        self.assertNotEqual(
            first["profileIdentity"]["sourceDigest"],
            second["profileIdentity"]["sourceDigest"])
        self.assertTrue(first["profileIdentity"]["bindsRevisionsAndAvailability"])

    def test_released_calibration_replay_uses_same_validated_donor_filter(self):
        rows = []
        for index in range(18):
            day = (date(2026, 10, 1) + timedelta(days=index * 2)).isoformat()
            row = make_row(day, game=f"g{index}", player="p0",
                           team="DEN", opponent="LAL")
            add_period_counts(row)
            row["quarter"][3]["attempts"][0] += 10
            rows.append(row)
        stripped = [{key: value for key, value in row.items()
                     if key not in {"quarter", "periodCounts"}}
                    for row in rows]
        team_rows = []
        for row in rows:
            for team, opponent in (("DEN", "LAL"), ("LAL", "DEN")):
                team_rows.append({
                    "game": row["game"], "date": row["date"], "team": team,
                    "opponent": opponent, "pace": 100.0,
                    "off_rating": 114.0, "def_rating": 108.0,
                    "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
                    "opp_fta_per100": 20.0,
                })
        team_history = TeamHistory(team_rows)
        kwargs = dict(
            max_cases=4, origin="2026-11-20T12:00:00+00:00",
            production=False, point_in_time=True)
        mutated_cases = calibration.replay_cases(
            {"p0": rows}, team_history, WEIGHTS, "2026-11-18", **kwargs)
        stripped_cases = calibration.replay_cases(
            {"p0": stripped}, team_history, WEIGHTS, "2026-11-18", **kwargs)
        self.assertTrue(mutated_cases)
        self.assertEqual([case.day for case in mutated_cases],
                         [case.day for case in stripped_cases])
        for left, right in zip(mutated_cases, stripped_cases):
            np.testing.assert_allclose(left.base, right.base)
            np.testing.assert_allclose(left.empirical, right.empirical)
            self.assertEqual(left.count_trials, right.count_trials)
        # A malformed target outcome row is also excluded by the same filter.
        malformed = dict(rows[17])
        malformed.pop("tov")
        malformed["game"] = "bad-target"
        malformed["date"] = "2026-11-06"
        with_target = calibration.replay_cases(
            {"p0": rows + [malformed]}, team_history, WEIGHTS,
            "2026-11-18", **kwargs)
        self.assertEqual([case.day for case in with_target],
                         [case.day for case in stripped_cases])
        self.assertFalse(any(case.game == "bad-target" for case in with_target))


class RefreshIntegrationTest(unittest.TestCase):
    def test_normal_refresh_snapshot_rejects_mutated_quarters_with_fallback(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "refresh-profile.db")
            try:
                fixture = build_refresh_fixture(db)
                for game, player, body in list(db.execute(
                        "SELECT game,player,body FROM appearances")):
                    row = unpack(body)
                    row["quarter"][3]["attempts"][0] += 10
                    db.execute(
                        "UPDATE appearances SET body=? WHERE game=? AND player=?",
                        (pack(row), game, player))
                for game, player, known_from, known_until, body in list(db.execute(
                        "SELECT game,player,known_from,known_until,body "
                        "FROM appearance_revisions")):
                    row = unpack(body)
                    row["quarter"][3]["attempts"][0] += 10
                    db.execute(
                        "UPDATE appearance_revisions SET body=? "
                        "WHERE game=? AND player=? AND known_from=?",
                        (pack(row), game, player, known_from))
                db.commit()
                # D01b: a refresh fit is installed in serving/cache keys only
                # when its D01a release disposition is deployable for the
                # current model/scoring/scope.  Use the shared approved
                # contract payload so this test still exercises the normal
                # refresh-fit path while mutated quarters fall back.
                fitted = deployable_calibration_payload(
                    fixture["coverage"], scope=_refresh_scope(),
                    fit_information_cutoff=fixture["issued"])
                fit_mock = mock.Mock(return_value=fitted)
                run_refresh(db, fixture, fit_mock)
                self.assertEqual(fit_mock.call_count, 1)
                snapshot_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (fixture["issued"],)).fetchone()
                self.assertIsNotNone(snapshot_row)
                snapshot = unpack(snapshot_row[0])
                forecasts = snapshot["forecasts"]["12345"]
                self.assertTrue(forecasts)
                future = [item for item in forecasts
                          if item.get("gameId") == "0022600902"]
                self.assertTrue(future)
                card = future[0]
                self.assertEqual(card["forecastBasis"], "assumes_playing")
                self.assertIn("GAME_TOTALS_FALLBACK", card["reasonCodes"])
                self.assertEqual(card["sample"]["quarterGames"], 0)
                self.assertIn("donorCoverage", card)
                self.assertEqual(card["donorCoverage"]["eligibleRows"], 16)
                self.assertEqual(card["donorCoverage"]["quarter"]["eligibleGames"], 0)
                self.assertEqual(card["donorCoverage"]["quarter"]["rejectedRows"], 16)
                self.assertEqual(
                    card["donorCoverage"]["quarter"]["rejectedReasons"],
                    {"quarter:quarter_shot_totals_mismatch": 16})
                self.assertEqual(snapshot["validation"]["source"],
                                 "refresh_fit_at_origin")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
