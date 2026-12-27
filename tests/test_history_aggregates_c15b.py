"""C15b acceptance tests: evidence-aware wider weekly and role summaries.

Synthetic temporary-SQLite/in-memory fixtures only.  No production or baseline
database is written; every scored row is scored through the shared
result/scoring evidence contract and the canonical league scorer.
"""
from __future__ import annotations

import copy
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from unittest import mock

from . import (form, grading_evidence, history_aggregates, history_window,
               model, player_outputs, result_evidence, service)
from .service import connect, pack
from .test_grading_consumers import row_for

WEIGHTS = {"pts": 1, "tf": -0.5, "ff": -1}
WEEK_BY_DATE = {
    "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10,
    "2026-12-07": 11, "2026-12-09": 11,
}


def fixture_row(day, game, pts, *, discipline=True, player="p1", **overrides):
    row = row_for(day, game, player=player, discipline=discipline,
                  tf=0, ff=0, pts=pts)
    row.update(overrides)
    return row


def assert_json_finite(test, value):
    encoded = json.dumps(value, allow_nan=False)
    test.assertIsInstance(encoded, str)

    def walk(item):
        if isinstance(item, dict):
            for key, nested in item.items():
                walk(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                walk(nested)
        elif isinstance(item, float):
            test.assertTrue(math.isfinite(item), item)

    walk(value)


class WeeklyHighEvidenceTest(unittest.TestCase):
    def test_provisional_discipline_week_cannot_claim_verified_maximum(self):
        rows = [
            fixture_row("2026-11-30", "g1", 24),
            fixture_row("2026-12-02", "g2", 40, discipline=False),
            fixture_row("2026-12-04", "g3", 24),
        ]
        result = model.history(
            rows, WEIGHTS, 10, "appearances", date(2026, 12, 10),
            WEEK_BY_DATE, current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-09T12:00:00+00:00")
        highs = result["weeklyHighs"]
        # Authoritative median is unavailable; diagnostic high is separate.
        self.assertIsNone(highs["median"])
        self.assertIsNone(highs["medianTwoPlus"])
        self.assertEqual(highs["weeks"], 0)
        self.assertFalse(highs["authoritativeAvailable"])
        self.assertEqual(highs["authoritativeUnavailableReason"],
                         "NO_VERIFIED_COMPLETE_WEEK")
        self.assertEqual(highs["diagnosticMedian"], 40.0)
        self.assertEqual(highs["diagnosticWeeks"], 1)
        self.assertEqual(highs["diagnosticByQualifyingGames"]["threePlus"],
                         {"median": 40.0, "weeks": 1})
        self.assertEqual(highs["floorSensitivity"]["default"]["median"], None)
        self.assertEqual(highs["floorSensitivity"]["default"]["diagnosticMedian"], 40.0)
        record = highs["highs"][0]
        self.assertEqual(record["week"], "10")
        self.assertIsNone(record["high"])
        self.assertFalse(record["weeklyHighComplete"])
        self.assertEqual(record["weeklyHighReason"], "PROVISIONAL_SCORE_EVIDENCE")
        self.assertIn("PROVISIONAL_SCORE_EVIDENCE", record["weeklyHighReasons"])
        self.assertEqual(record["diagnosticHigh"], 40.0)
        self.assertEqual(record["provisionalHigh"], 40.0)
        self.assertEqual(record["authoritativeObservedLowerBound"], 24.0)
        self.assertEqual(record["qualifyingGames"], 3)
        self.assertEqual(record["authoritativeQualifyingGames"], 2)
        self.assertEqual(record["provisionalQualifyingGames"], 1)
        self.assertEqual(record["provisionalGameIds"], ["g2"])
        self.assertEqual(record["missingOrProvisionalCount"], 1)
        self.assertEqual(record["missingOrProvisionalGameIds"], ["g2"])
        self.assertEqual(record["playedGames"], 3)
        self.assertEqual(highs["incompleteEvidenceWeeks"][0]["gameIds"], ["g2"])
        # Role FPTS cohorts use matched minutes denominators, never mixed.
        role = result["roleComparison"]
        recent = role["recent"]
        self.assertEqual(recent["playedGames"], 3)
        self.assertEqual(recent["totalMinutes"], 97.5)
        self.assertEqual(recent["authoritativeGames"], 2)
        self.assertEqual(recent["authoritativeMinutes"], 65.0)
        self.assertEqual(recent["authoritativeFptsTotal"], 48.0)
        self.assertEqual(recent["authoritativeFptsPer36"],
                         round(36 * 48 / 65, 2))
        self.assertEqual(recent["fptsTotal"], 48.0)
        self.assertEqual(recent["fptsPer36"], round(36 * 48 / 65, 2))
        self.assertEqual(recent["provisionalGames"], 1)
        self.assertEqual(recent["provisionalMinutes"], 32.5)
        self.assertEqual(recent["provisionalFptsTotal"], 40.0)
        self.assertEqual(recent["provisionalFptsPer36"],
                         round(36 * 40 / 32.5, 2))
        self.assertEqual(recent["scoreCohorts"]["authoritative"]["minutes"], 65.0)
        self.assertEqual(recent["scoreCohorts"]["provisional"]["minutes"], 32.5)
        self.assertTrue(role["scoreEvidence"]["matchedExposureDenominators"])
        assert_json_finite(self, result)

    def test_all_verified_single_tentative_and_c18_donor_seam(self):
        rows = [
            fixture_row("2026-11-30", "g1", 24),
            fixture_row("2026-12-02", "g2", 30),
            fixture_row("2026-12-07", "g3", 20),
        ]
        # Unreconciled quarter features are a forecast-donor concern, not
        # history absence (C18 handoff): the played row remains in history.
        rows[0]["quarter"] = [
            {"seconds": 480, "attempts": [9, 0, 0], "makes": [3, 0, 0]}
            for _ in range(4)
        ]
        result = model.history(
            rows, WEIGHTS, 2, "appearances", date(2026, 12, 10),
            {"2026-11-30": 10, "2026-12-02": 10, "2026-12-07": 11},
            current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-09T12:00:00+00:00")
        highs = result["weeklyHighs"]
        self.assertEqual(highs["median"], 25.0)
        self.assertEqual(highs["weeks"], 2)
        self.assertEqual(highs["tentativeWeeks"], 1)
        self.assertEqual(highs["twoPlusWeeks"], 1)
        self.assertTrue(highs["authoritativeAvailable"])
        self.assertEqual(highs["byQualifyingGames"]["two"],
                         {"median": 30.0, "weeks": 1})
        self.assertEqual(highs["byQualifyingGames"]["one"],
                         {"median": 20.0, "weeks": 1})
        by_week = {row["week"]: row for row in highs["highs"]}
        self.assertTrue(by_week["10"]["weeklyHighComplete"])
        self.assertEqual(by_week["10"]["high"], 30.0)
        self.assertTrue(by_week["11"]["tentative"])
        self.assertTrue(by_week["11"]["weeklyHighComplete"])
        self.assertEqual(by_week["11"]["high"], 20.0)
        # n=2 narrowed the requested window, not the wider weekly scope.
        self.assertEqual(result["summary"]["appearances"], 2)
        self.assertEqual(result["roleComparison"]["totalPlayedGames"], 3)

    def test_true_one_game_week_vs_injury_short_week(self):
        one_game_rows = [fixture_row("2026-12-02", "w91", 20)]
        one_game = model.history(
            one_game_rows, WEIGHTS, 10, "appearances", date(2026, 12, 10),
            {"2026-12-02": 9}, current_week=10, cutoff_date="2026-12-09",
            as_of="2026-12-01T12:00:00+00:00",
            resolver_schedule={"9": {
                "scheduledGames": 1, "verified": True, "source": "fixture",
                "teamScheduledOneGame": True, "scheduledGameIds": ["w91"],
                "completedGameIds": ["w91"],
                "missingCompletedOutcomeGameIds": [],
                "scheduledFutureGameIds": []}},
            resolver_coverage={"available": True, "source": "fixture"})
        one_record = one_game["weeklyHighs"]["highs"][0]
        self.assertTrue(one_record["weeklyHighComplete"])
        self.assertTrue(one_record["tentative"])
        self.assertEqual(one_record["scheduledGames"], 1)
        self.assertTrue(one_record["teamScheduledOneGame"])
        self.assertEqual(one_record["playedGames"], 1)
        self.assertEqual(one_record["verifiedDnpGames"], 0)

        short_rows = [
            fixture_row("2026-12-02", "w91", 20),
            {"game": "w92", "date": "2026-12-04", "player": "p1",
             "team": "DEN", "min": 0, "status": "dnp",
             "reason": "injury"},
        ]
        short = model.history(
            short_rows, WEIGHTS, 10, "appearances", date(2026, 12, 10),
            {"2026-12-02": 9, "2026-12-04": 9}, current_week=10,
            cutoff_date="2026-12-09", as_of="2026-12-01T12:00:00+00:00",
            resolver_schedule={"9": {
                "scheduledGames": 2, "verified": True, "source": "fixture",
                "teamScheduledOneGame": False,
                "scheduledGameIds": ["w91", "w92"],
                "completedGameIds": ["w91", "w92"],
                "missingCompletedOutcomeGameIds": [],
                "scheduledFutureGameIds": []}},
            resolver_coverage={"available": True, "source": "fixture"})
        short_record = short["weeklyHighs"]["highs"][0]
        self.assertTrue(short_record["weeklyHighComplete"])
        self.assertTrue(short_record["tentative"])
        self.assertEqual(short_record["scheduledGames"], 2)
        self.assertFalse(short_record["teamScheduledOneGame"])
        self.assertEqual(short_record["playedGames"], 1)
        self.assertEqual(short_record["verifiedPlayedGames"], 1)
        self.assertEqual(short_record["verifiedDnpGames"], 1)
        self.assertEqual(short_record["verifiedDnpGameIds"], ["w92"])
        self.assertEqual(short_record["qualifyingGames"], 1)

    def test_missing_final_and_incomplete_week_are_not_authoritative(self):
        rows = [fixture_row("2026-12-02", "g1", 24)]
        excluded = model.history(
            rows, WEIGHTS, 10, "appearances", date(2026, 12, 10),
            {"2026-12-02": 10}, current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-09T12:00:00+00:00",
            week_info={"10": {
                "weekComplete": False, "finalHighMayChange": True,
                "incompleteReasons": ["MISSING_COMPLETED_PLAYER_OUTCOMES"]}})
        self.assertEqual(excluded["weeklyHighs"]["highs"], [])
        self.assertIsNone(excluded["weeklyHighs"]["median"])
        self.assertIsNone(excluded["weeklyHighs"]["diagnosticMedian"])
        self.assertIn("MISSING_COMPLETED_PLAYER_OUTCOMES",
                      excluded["weeklyHighs"]["excludedIncompleteWeeks"][0]["reasons"])

        incomplete = model.history(
            rows, WEIGHTS, 10, "appearances", date(2026, 12, 10),
            {"2026-12-02": 10}, current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-09T12:00:00+00:00",
            week_info={"10": {
                "weekComplete": False,
                "incompleteReasons": ["MISSING_COMPLETED_PLAYER_OUTCOMES"]}})
        record = incomplete["weeklyHighs"]["highs"][0]
        self.assertFalse(record["weeklyHighComplete"])
        self.assertIsNone(record["high"])
        self.assertIn("MISSING_COMPLETED_PLAYER_OUTCOMES",
                      record["weeklyHighReasons"])
        self.assertEqual(record["diagnosticHigh"], 24.0)

        pending_final = model.history(
            rows + [fixture_row("2026-12-04", "g2", 40)],
            WEIGHTS, 10, "appearances", date(2026, 12, 10),
            {"2026-12-02": 10, "2026-12-04": 10}, current_week=12,
            cutoff_date="2026-12-09", as_of="2026-12-09T12:00:00+00:00",
            final_coverage={"g2": {
                "knownAtCutoff": True, "completionPending": True,
                "completionReason": "verified_completion_not_yet_observed",
                "verifiedFinal": True, "coverageStatus": "incomplete"}})
        record = pending_final["weeklyHighs"]["highs"][0]
        self.assertFalse(record["weeklyHighComplete"])
        self.assertIsNone(record["high"])
        self.assertIn("PENDING_FINAL_EVIDENCE", record["weeklyHighReasons"])
        self.assertEqual(record["pendingScoreGameIds"], ["g2"])
        self.assertEqual(record["qualifyingGames"], 1)
        self.assertEqual(record["diagnosticHigh"], 24.0)
        self.assertIsNone(pending_final["weeklyHighs"]["median"])

    def test_missing_fgm_negative_stat_zero_score_and_invalid_minutes(self):
        missing = fixture_row("2026-12-02", "g_missing", 40)
        del missing["fgm"]
        authoritative = fixture_row("2026-11-30", "g_auth", 24)
        zero = fixture_row("2026-12-04", "g_zero", 0)
        for field in ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                      "oreb", "dreb", "ast", "stl", "blk", "tov"):
            zero[field] = 0
        negative = fixture_row("2026-12-02", "g_neg", 30)
        negative["ast"] = -2
        invalid_minutes = fixture_row("2026-12-04", "g_badmin", 50)
        invalid_minutes["min"] = float("nan")
        result = model.history(
            [authoritative, missing, zero], WEIGHTS, 10, "appearances",
            date(2026, 12, 10),
            {"2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10},
            current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-09T12:00:00+00:00")
        highs = result["weeklyHighs"]
        record = highs["highs"][0]
        self.assertFalse(record["weeklyHighComplete"])
        self.assertIsNone(record["high"])
        self.assertEqual(record["unavailableScoreGameIds"], ["g_missing"])
        self.assertEqual(record["authoritativeObservedLowerBound"], 24.0)
        self.assertEqual(record["diagnosticHigh"], 24.0)
        self.assertEqual(record["qualifyingGames"], 3)
        role = result["roleComparison"]
        recent = role["recent"]
        self.assertEqual(recent["playedGames"], 3)
        self.assertEqual(recent["totalMinutes"], 97.5)
        self.assertEqual(recent["authoritativeGames"], 2)  # 24 and verified zero
        self.assertEqual(recent["authoritativeMinutes"], 65.0)
        self.assertEqual(recent["authoritativeFptsTotal"], 24.0)
        self.assertEqual(recent["authoritativeFptsPer36"],
                         round(36 * 24 / 65, 2))
        self.assertEqual(recent["unavailableScoreGames"], 1)
        self.assertEqual(recent["unavailableScoreMinutes"], 32.5)
        self.assertEqual(recent["unavailableScoreGameIds"], ["g_missing"])
        self.assertEqual(recent["scoreCohorts"]["authoritative"]["zeroFptsGames"], 1)
        self.assertEqual(recent["perStat"]["fgm"]["sampleSize"], 2)
        self.assertEqual(recent["perStat"]["fgm"]["missingGames"], 1)
        self.assertEqual(recent["conversion"]["fg2"]["sampleGames"], 2)
        # Negative stat retains participation but makes score unavailable.
        neg_result = model.history(
            [authoritative, negative], WEIGHTS, 10, "appearances",
            date(2026, 12, 10),
            {"2026-11-30": 10, "2026-12-02": 10}, current_week=12,
            cutoff_date="2026-12-09", as_of="2026-12-09T12:00:00+00:00")
        self.assertEqual(
            neg_result["roleComparison"]["recent"]["playedGames"], 2)
        self.assertEqual(
            neg_result["roleComparison"]["recent"]["unavailableScoreGameIds"],
            ["g_neg"])
        self.assertIn("INVALID_COUNT_EVIDENCE",
                      neg_result["weeklyHighs"]["highs"][0]["weeklyHighReasons"])
        # Invalid minutes cannot certify participation or crash.
        bad = model.history(
            [authoritative, invalid_minutes], WEIGHTS, 10, "appearances",
            date(2026, 12, 10),
            {"2026-11-30": 10, "2026-12-04": 10}, current_week=12,
            cutoff_date="2026-12-09", as_of="2026-12-09T12:00:00+00:00")
        self.assertEqual(
            bad["roleComparison"]["recent"]["playedGames"], 1)
        self.assertEqual(
            bad["roleComparison"]["scoreEvidence"]["unknownParticipationRows"], 1)
        assert_json_finite(self, result)

        zero_only = model.history(
            [zero], WEIGHTS, 10, "appearances", date(2026, 12, 10),
            {"2026-12-04": 10}, current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-09T12:00:00+00:00")
        self.assertEqual(zero_only["weeklyHighs"]["median"], 0.0)
        self.assertTrue(zero_only["weeklyHighs"]["authoritativeAvailable"])
        self.assertEqual(zero_only["weeklyHighs"]["highs"][0]["high"], 0.0)
        self.assertEqual(zero_only["roleComparison"]["recent"]["fptsTotal"], 0.0)
        self.assertEqual(zero_only["roleComparison"]["recent"]["fptsPer36"], 0.0)

    def test_minutes_restriction_corrected_after_earlier_as_of(self):
        rows = [
            fixture_row("2026-11-30", "g1", 20),
            fixture_row("2026-12-02", "g2", 40),
            fixture_row("2026-12-04", "g3", 30),
        ]
        early = {
            "player": "p1", "type": "minutes_cap",
            "effectiveDate": "2026-12-02", "endDate": "2026-12-02",
            "knownFrom": "2026-12-01T12:00:00+00:00",
            "claimedKnownFrom": "2026-12-01T12:00:00+00:00",
            "availableFrom": "2026-12-01T12:00:00+00:00",
            "availableUntil": "2026-12-03T12:00:00+00:00",
            "revisionId": "rev1", "provenanceStatus": "recorded_observation",
            "verified": False, "note": "one-day cap",
        }
        correction = {
            **early, "endDate": "2026-12-04",
            "availableFrom": "2026-12-03T12:00:00+00:00",
            "availableUntil": None, "revisionId": "rev2", "note": "extended",
        }
        before = model.history(
            rows, WEIGHTS, 10, "appearances", date(2026, 12, 10),
            WEEK_BY_DATE, current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-02T12:00:00+00:00", restrictions=[early, correction])
        after = model.history(
            rows, WEIGHTS, 10, "appearances", date(2026, 12, 10),
            WEEK_BY_DATE, current_week=12, cutoff_date="2026-12-09",
            as_of="2026-12-04T12:00:00+00:00", restrictions=[early, correction])
        self.assertEqual(before["weeklyHighs"]["median"], 30.0)
        self.assertEqual(before["weeklyHighs"]["restrictionExclusions"], 1)
        self.assertEqual(before["weeklyHighs"]["highs"][0]["restrictedGameIds"],
                         ["g2"])
        self.assertEqual(after["weeklyHighs"]["median"], 20.0)
        self.assertEqual(after["weeklyHighs"]["restrictionExclusions"], 2)
        self.assertEqual(after["weeklyHighs"]["highs"][0]["restrictedGameIds"],
                         ["g2", "g3"])
        # Role windows retain restriction sensitivity at each cutoff.
        self.assertEqual(before["roleComparison"]["recent"]["restrictedGames"], 1)
        self.assertEqual(after["roleComparison"]["recent"]["restrictedGames"], 2)
        # Unknown-time legacy restriction is not authoritative.
        unknown = dict(early, provenanceStatus="legacy_unknown_time",
                       knownFrom=None, availableFrom=None)
        selected = history_aggregates.select_restrictions_at(
            [unknown], "2026-12-04T12:00:00+00:00")
        self.assertEqual(selected, [])


class RoleAndFormEvidenceTest(unittest.TestCase):
    def test_role_recent_prior_mixed_score_availability_and_exact_rates(self):
        rows = []
        for index in range(35):
            day = (date(2026, 1, 1) + __import__("datetime").timedelta(days=index)).isoformat()
            row = fixture_row(day, f"r{index:02d}", 10 + index)
            row["min"] = 24 + index % 5
            rows.append(row)
        # Recent window: last 8 rows.  Make three of them provisional-only
        # and one score-unavailable (missing required fgm) while retaining
        # valid minutes/attempts.  Prior window remains authoritative.
        recent_rows = rows[-8:]
        recent_rows[1]["disciplineVerified"] = False
        recent_rows[3]["disciplineVerified"] = False
        recent_rows[6]["disciplineVerified"] = False
        del recent_rows[4]["fgm"]
        observations = [o for o in form.prepare_observations(rows[:-8])
                        if o["played"]]
        features = form._profile_features(observations)
        priors = {
            "version": "role-cohorts-1", "through": "2026-02-05",
            "featureMean": features, "featureScale": [1.0] * 5,
            "cohorts": [{
                "centroid": [0.0] * 5,
                "rates": {"fga2": 0.11, "fga3": 0.09, "fta": 0.07,
                          "ast": 0.08, "oreb": 0.04, "dreb": 0.12,
                          "stl": 0.02, "blk": 0.015, "tov": 0.03,
                          "pf": 0.05, "tf": 0.0, "ff": 0.0},
                "conversion": {"fg2": 0.51, "fg3": 0.36, "ft": 0.81},
            }],
            "league": {
                "rates": {"fga2": 0.20, "fga3": 0.20, "fta": 0.20,
                          "ast": 0.20, "oreb": 0.20, "dreb": 0.20,
                          "stl": 0.20, "blk": 0.20, "tov": 0.20,
                          "pf": 0.20, "tf": 0.20, "ff": 0.20},
                "conversion": {"fg2": 0.50, "fg3": 0.35, "ft": 0.78},
            },
        }
        result = model.history(
            rows, WEIGHTS, 10, "appearances", date(2026, 3, 1), {},
            current_week="2026-03-01", cutoff_date="2026-02-10",
            as_of="2026-02-10T00:00:00+00:00", role_priors=priors)
        role = result["roleComparison"]
        recent = role["recent"]
        prior = role["prior"]
        self.assertEqual(recent["playedGames"], 8)
        self.assertEqual(prior["playedGames"], 20)
        self.assertEqual(role["totalPlayedGames"], 35)
        self.assertEqual(recent["authoritativeGames"], 4)
        self.assertEqual(recent["provisionalGames"], 3)
        self.assertEqual(recent["unavailableScoreGames"], 1)
        self.assertEqual(prior["authoritativeGames"], 20)
        self.assertEqual(prior["provisionalGames"], 0)
        self.assertEqual(prior["unavailableScoreGames"], 0)
        auth_minutes = sum(
            float(row["min"]) for row in recent_rows
            if row["game"] != recent_rows[4]["game"]
            and row.get("disciplineVerified") is not False)
        self.assertEqual(recent["authoritativeMinutes"], auth_minutes)
        self.assertEqual(recent["totalMinutes"],
                         round(sum(float(row["min"]) for row in recent_rows), 2))
        self.assertEqual(recent["authoritativeFptsPer36"],
                         round(36 * recent["authoritativeFptsTotal"] / auth_minutes, 2))
        self.assertNotEqual(recent["fptsPer36"],
                            36 * (recent["authoritativeFptsTotal"]
                                  + recent["provisionalFptsTotal"])
                            / recent["totalMinutes"])
        prov_minutes = sum(
            float(row["min"]) for row in recent_rows
            if row.get("disciplineVerified") is False)
        self.assertEqual(recent["provisionalMinutes"], prov_minutes)
        self.assertEqual(recent["provisionalFptsPer36"],
                         round(36 * recent["provisionalFptsTotal"] / prov_minutes, 2))
        # Genuine observed stat samples remain usable without full score data.
        self.assertEqual(recent["perStat"]["fgm"]["sampleSize"], 7)
        self.assertEqual(recent["perStat"]["fgm"]["missingGames"], 1)
        self.assertEqual(recent["conversion"]["fg2"]["sampleGames"], 7)
        self.assertEqual(recent["observedAttempts"],
                         recent["perStat"]["fga"]["total"] + recent["perStat"]["fta"]["total"])
        self.assertTrue(role["pooledPrior"]["available"])
        self.assertIsNotNone(recent["coverageStatus"])
        assert_json_finite(self, result)

    def test_form_latest_game_fpts_uses_shared_score_evidence(self):
        histories = __import__("fantasy_projections.test_form", fromlist=[
            "synthetic_histories"]).synthetic_histories()
        rows = copy.deepcopy(histories["p0"])
        for row in rows:
            row["disciplineVerified"] = True
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        priors = form.fit_role_priors(histories, date(2026, 3, 1))
        player = {"id": "p0", "name": "Player Zero", "team": "DEN"}
        weights = {"pts": 1, "reb": 1.2, "ast": 1.5, "blk": 2, "stl": 2,
                   "to": -1, "fg3m": 0.5, "tf": -0.5, "ff": -1}
        kwargs = dict(hmm_params=hmm, role_priors=priors,
                      as_of="2026-03-01T12:00:00+00:00",
                      data_through="2026-03-01",
                      cutoff_date=date(2026, 3, 1),
                      scenario_draws=64, interval_draws=64)

        verified = form.build_form(rows, player, weights, [], **kwargs)
        fpts = verified["latestGame"]["fpts"]
        self.assertTrue(fpts["authoritativeAvailable"])
        self.assertEqual(fpts["fptsSource"], "authoritative")
        self.assertIsNotNone(fpts["actual"])
        self.assertEqual(fpts["scoringEvidenceStatus"], "verified_complete")
        self.assertEqual(fpts["scoreEvidence"]["resultState"], "verified_played")

        provisional_rows = copy.deepcopy(rows)
        provisional_rows[-1]["disciplineVerified"] = False
        provisional = form.build_form(
            provisional_rows, player, dict(weights), [], **kwargs)
        fpts = provisional["latestGame"]["fpts"]
        self.assertFalse(fpts["authoritativeAvailable"])
        self.assertTrue(fpts["provisionalAvailable"])
        self.assertTrue(fpts["diagnosticOnly"])
        self.assertIsNone(fpts["actual"])
        self.assertEqual(fpts["fptsSource"], "provisional")
        self.assertIsNotNone(fpts["provisionalActual"])
        self.assertIsNone(fpts["upperTailProbability"])
        self.assertIsNotNone(fpts["provisionalUpperTailProbability"])
        self.assertEqual(fpts["scoreEvidence"]["scoringEvidenceStatus"],
                         "provisional_unverified_discipline")
        self.assertIn("LATEST_GAME_SCORE_PROVISIONAL",
                      provisional["latestGame"]["coverage"]["reasons"])
        self.assertEqual(fpts["expectedMedian"],
                         verified["latestGame"]["fpts"]["expectedMedian"])
        assert_json_finite(self, provisional)

        missing_rows = copy.deepcopy(rows)
        del missing_rows[-1]["fgm"]
        missing = form.build_form(missing_rows, player, dict(weights), [], **kwargs)
        fpts = missing["latestGame"]["fpts"]
        self.assertIsNone(fpts["actual"])
        self.assertIsNone(fpts["provisionalActual"])
        self.assertFalse(fpts["authoritativeAvailable"])
        self.assertFalse(fpts["provisionalAvailable"])
        self.assertIn("fgm", fpts["missingInputs"])
        self.assertIn("LATEST_GAME_SCORE_EVIDENCE_UNAVAILABLE",
                      missing["latestGame"]["coverage"]["reasons"])
        assert_json_finite(self, missing)

        legacy_saved = {
            "formVersion": form.FORM_VERSION,
            "periods": {"baseline": {"playedGames": 10}},
            "scenarios": [],
            "latestGame": {"gameId": "g-last",
                           "fpts": {"actual": 40.0, "expectedMedian": 20.0}},
        }
        snapshot = {
            "people": {"p0": player}, "forecasts": {"p0": []},
            "results": {"p0": []}, "forms": {"p0": legacy_saved},
        }
        view = service.player_view(snapshot, "p0", include_form=True)
        saved_fpts = view["form"]["latestGame"]["fpts"]
        self.assertEqual(saved_fpts["scoringEvidenceStatus"],
                         "unavailable_legacy_saved_summary")
        self.assertTrue(saved_fpts["legacySavedSummary"])
        self.assertTrue(saved_fpts["evidenceUnavailable"])
        self.assertFalse(saved_fpts["authoritativeAvailable"])
        self.assertFalse(saved_fpts["provisionalAvailable"])
        self.assertEqual(saved_fpts["actual"], 40.0)
        # Snapshot form was not mutated by the read-side annotation.
        self.assertNotIn("scoringEvidenceStatus",
                         snapshot["forms"]["p0"]["latestGame"]["fpts"])


class ServiceHistoryEvidenceIntegrationTest(unittest.TestCase):
    def _database(self):
        tmp = tempfile.TemporaryDirectory(prefix="c15b-")
        self.addCleanup(tmp.cleanup)
        db = connect(Path(tmp.name) / "history.db")
        self.addCleanup(db.close)
        return db

    def _snapshot(self, weights=WEIGHTS, **extra):
        value = {
            "schemaVersion": 1, "modelVersion": model.VERSION,
            "scoringVersion": model.scoring_version(weights),
            "leagueId": "1", "rosterId": "7",
            "issuedAt": "2026-12-09T12:00:00+00:00",
            "dataThrough": "2026-12-09", "currentWeek": 12,
            "scoringWeights": dict(weights),
            "scheduleWeeksByDate": {
                "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10},
            "people": {"p1": {"id": "p1", "name": "Test Player",
                              "team": "DEN", "nbaTeamId": "DEN"}},
            "forecasts": {"p1": []}, "results": {"p1": []},
            "roster": [{"playerId": "p1"}], "forms": {},
        }
        value.update(extra)
        return value

    def test_service_history_matches_shared_evidence_cli_json_and_legacy_form(self):
        db = self._database()
        rows = [
            fixture_row("2026-11-30", "g1", 24, player="p1"),
            fixture_row("2026-12-02", "g2", 40, discipline=False, player="p1"),
            fixture_row("2026-12-04", "g3", 24, player="p1"),
        ]
        for row in rows:
            row["team"] = "DEN"
        service._save_appearances(db, rows, "2026-12-05T12:00:00+00:00")
        legacy_form = {
            "formVersion": form.FORM_VERSION,
            "latestGame": {"gameId": "g2",
                           "fpts": {"actual": 40.0, "expectedMedian": 25.0}},
            "scenarios": [],
        }
        snapshot = self._snapshot(forms={"p1": legacy_form})
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                   ("1", "7", snapshot["issuedAt"], pack(snapshot)))
        db.commit()
        result = service.player_history(db, snapshot, "p1", 10, "appearances")
        highs = result["weeklyHighs"]
        self.assertIsNone(highs["median"])
        self.assertEqual(highs["diagnosticMedian"], 40.0)
        self.assertEqual(highs["highs"][0]["authoritativeObservedLowerBound"], 24.0)
        self.assertEqual(highs["highs"][0]["provisionalGameIds"], ["g2"])
        role = result["roleComparison"]
        self.assertEqual(role["recent"]["authoritativeGames"], 2)
        self.assertEqual(role["recent"]["provisionalGames"], 1)
        self.assertEqual(role["recent"]["authoritativeFptsPer36"],
                         round(36 * 48 / 65, 2))
        self.assertEqual(role["recent"]["provisionalFptsPer36"],
                         round(36 * 40 / 32.5, 2))
        # Per-game output uses the same shared classifier labels.
        by_game = {row["gameId"]: row for row in result["games"]}
        self.assertEqual(by_game["g2"]["fptsSource"], "provisional")
        self.assertTrue(by_game["g2"]["provisionalScore"])
        self.assertEqual(by_game["g1"]["gradeAvailability"], "authoritative")
        self.assertTrue(by_game["g2"]["gradeAvailability"],
                        "provisional_summary_only")
        lookup = service.player_view(snapshot, "p1", db=db, include_form=True)
        fpts = lookup["form"]["latestGame"]["fpts"]
        self.assertEqual(fpts["scoringEvidenceStatus"],
                         "unavailable_legacy_saved_summary")
        self.assertTrue(fpts["legacySavedSummary"])
        assert_json_finite(self, result)
        assert_json_finite(self, lookup)
        # Normal CLI JSON output remains finite and uses the same resolver.
        cli_main = __import__("fantasy_projections.__main__", fromlist=["cli"])
        buffer = io.StringIO()
        with mock.patch.object(sys, "argv", [
                "fantasy_projections", "--db", str(db.execute(
                    "PRAGMA database_list").fetchone()[2]),
                "player-history", "--league", "1", "--roster", "7",
                "--player", "p1", "--last-n", "10",
                "--as-of", "2026-12-09T12:00:00+00:00", "--json"]):
            with redirect_stdout(buffer):
                cli_main.cli()
        cli_result = json.loads(buffer.getvalue())
        self.assertEqual(cli_result["weeklyHighs"]["diagnosticMedian"], 40.0)
        self.assertIsNone(cli_result["weeklyHighs"]["median"])
        assert_json_finite(self, cli_result)


if __name__ == "__main__":
    unittest.main()
