"""Offline tests for the Part II task-4 boosted minutes distribution head."""
from __future__ import annotations

import copy
import gzip
import json
import math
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
from . import ml_minutes as mm
from . import ml_replay as mr
from . import service

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "part2_task1" / "feature_fixture.json"


def make_target(day, game, pid, regulation, overtime=0.0, *, starter=True):
    whole = float(regulation) + float(overtime)
    q = float(regulation) / 4.0
    quarters = [q, q, q, float(regulation) - 3.0 * q]
    seconds = [x * 60.0 for x in quarters] + [float(overtime) * 60.0]
    return {
        "targetSchemaVersion": mm.TARGET_CONTRACT_VERSION,
        "targetType": "verified_regulation_minutes",
        "verificationStatus": "verified_regulation",
        "fallbackReason": None,
        "regulationMinutes": float(regulation),
        "overtimeMinutes": float(overtime),
        "gameMinutes": whole,
        "wholeGameMinutes": whole,
        "quarterMinutes": quarters + [float(overtime)],
        "quarterSeconds": seconds,
        "reconciliationDiff": 0.0,
        "starter": bool(starter),
        "reason": None,
        "knownFrom": day,
        "playedVerified": True,
        "outcomeId": mf.outcome_id(day, game, pid),
        "gameId": game,
        "playerId": pid,
        "targetDate": day,
        "status": "played",
    }


def make_outcome(day, game, pid, regulation=24.0, overtime=0.0, *,
                 starter=True, status="played", minutes=None):
    oid = mf.outcome_id(day, game, pid)
    if status != "played":
        return {
            "recordType": "outcome", "outcomeVersion": mf.OUTCOME_VERSION,
            "outcomeId": oid, "gameId": game, "playerId": pid,
            "targetDate": day, "league": "fixture-league-primary",
            "season": "2027", "status": status, "playedVerified": False,
            "positiveMinutes": False, "minutes": None, "boxScore": None,
        }
    whole = float(minutes if minutes is not None else regulation + overtime)
    return {
        "recordType": "outcome", "outcomeVersion": mf.OUTCOME_VERSION,
        "outcomeId": oid, "gameId": game, "playerId": pid,
        "targetDate": day, "league": "fixture-league-primary",
        "season": "2027", "status": "played", "playedVerified": True,
        "positiveMinutes": True, "minutes": whole, "starter": bool(starter),
        "disciplineVerified": True,
        "boxScore": None,
        "minutesTarget": make_target(day, game, pid, regulation, overtime,
                                     starter=starter),
    }


def build_case(template, day, game, pid, *, split=None, seed=101,
               origin_offset=1, case_weight=1.0):
    case = copy.deepcopy(template)
    origin = (date.fromisoformat(day) - timedelta(days=origin_offset)).isoformat() \
        + "T12:00:00+00:00"
    case["origin"] = origin
    case["informationCutoff"] = origin
    case["knownDateBound"] = origin
    case["targetDate"] = day
    case["gameId"] = game
    case["playerId"] = pid
    case["outcomeId"] = mf.outcome_id(day, game, pid)
    case["caseId"] = f"{origin}|{day}|{pid}|{game}"
    case["caseWeight"] = float(case_weight)
    case["seed"] = int(seed)
    case["split"] = split or mf.split_for_date(day)
    case["caseKey"] = {"gameId": game, "playerId": pid, "origin": origin,
                       "targetDate": day,
                       "scoringVersion": case.get("scoringVersion")}
    return case


def create_mini_db(path):
    """Small appearances DB covering verified and fallback target cases."""
    from . import replay_origin

    path = Path(path)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE appearances (game TEXT, player TEXT, date TEXT, "
        "body BLOB, known_from TEXT)")
    rows = [
        # verified 30 regulation + 3 OT = 33 whole minutes
        ("g_ok", "p_ok", "2026-01-10", "played", 33.0, True,
         [600, 600, 300, 300, 180], None),
        # verified early exit under 12 minutes with no reason
        ("g_early", "p_early", "2026-01-11", "played", 8.0, False,
         [180, 180, 120, 0, 0], None),
        # verified full 48 minutes
        ("g_48", "p_48", "2026-01-12", "played", 48.0, True,
         [720, 720, 720, 720, 0], None),
        # verified multi-OT (10 overtime minutes)
        ("g_ot", "p_ot", "2026-01-13", "played", 40.0, True,
         [600, 600, 300, 300, 600], None),
        # missing quarter -> whole-game fallback
        ("g_missing", "p_missing", "2026-01-14", "played", 20.0, True,
         None, None),
        # partial quarter -> whole-game fallback
        ("g_partial", "p_partial", "2026-01-15", "played", 18.0, False,
         [300, 300, 300, 180], None),
        # zero regulation minutes with OT seconds -> fallback, not OT target
        ("g_zero", "p_zero", "2026-01-16", "played", 5.0, False,
         [0, 0, 0, 0, 300], None),
        # reconciliation mismatch -> fallback
        ("g_mismatch", "p_mismatch", "2026-01-17", "played", 20.0, True,
         [600, 600, 300, 300, 0], None),
        # quarter over 720 seconds -> fallback
        ("g_over", "p_over", "2026-01-18", "played", 30.0, True,
         [800, 300, 300, 300, 0], None),
        # non-played row
        ("g_dnp", "p_dnp", "2026-01-19", "dnp", None, None, None, "not_in_rotation"),
    ]
    for game, player, day, status, minutes, starter, seconds, reason in rows:
        body = {
            "date": day, "game": game, "player": player, "status": status,
            "min": minutes, "starter": starter, "reason": reason,
            "team": "1610612738",
            "quarter": ([{"seconds": s} for s in seconds]
                        if seconds is not None else None),
        }
        conn.execute("INSERT INTO appearances VALUES (?, ?, ?, ?, ?)",
                     (game, player, day, service.pack(body), day))
    conn.commit()
    conn.close()
    return path


class _FixtureBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.fixture_dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.base_cases = [case for case in cls.fixture_dataset["cases"]
                          if not mm.is_status_override_case(case)]
        by_player = {}
        for case in cls.base_cases:
            by_player.setdefault(str(case["playerId"]), case)
        cls.templates = [by_player[pid] for pid in ("900001", "900002", "900003", "900005")]
        cls.high_template = by_player["900002"]
        cls.training_cases = []
        cls.training_outcomes = {}
        player_regs = {
            "900001": (14.0, 24.0, 34.0, 2.0),
            "900002": (26.0, 34.0, 30.0, 3.0),
            "900003": (12.0, 16.0, 20.0, 0.0),
            "900005": (30.0, 36.0, 32.0, 4.0),
        }
        dates = ("2025-11-01", "2025-11-05", "2025-11-09")
        for date_index, day in enumerate(dates):
            for template in cls.templates:
                pid = str(template["playerId"])
                regs = player_regs[pid]
                regulation = regs[date_index]
                overtime = regs[3] if date_index == 1 else (2.0 if date_index == 2 else 0.0)
                game = f"002250{date_index:03d}{pid[-1]}"
                case = build_case(template, day, game, pid,
                                  seed=1000 + date_index * 10 + int(pid[-1]))
                outcome = make_outcome(day, game, pid, regulation, overtime,
                                       starter=(pid in ("900002", "900003")))
                cls.training_cases.append(case)
                cls.training_outcomes[outcome["outcomeId"]] = outcome
        cls.dev_case = build_case(
            cls.high_template, "2026-01-15", "0022600999", "900002",
            split="development", seed=777, origin_offset=1)
        cls.dev_outcome = make_outcome(
            "2026-01-15", "0022600999", "900002", 28.0, 3.0, starter=True)
        cls.fitted = mm.MinutesBoostedCandidate(
            quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1,
            hgb_settings={"max_iter": 20, "max_leaf_nodes": 7,
                          "min_samples_leaf": 3})
        cls.fitted.fit(cls.training_cases, cls.training_outcomes,
                       training_cutoff="2025-11-09")


class TargetExtractionTest(unittest.TestCase):
    def test_extract_and_summarize_regulation_targets(self):
        with tempfile.TemporaryDirectory(prefix="p2-t4-targets-") as tmp:
            db_path = create_mini_db(Path(tmp) / "mini.sqlite3")
            before = db_path.read_bytes()
            targets = mm.extract_regulation_targets(db_path)
            after = db_path.read_bytes()
        self.assertEqual(before, after)
        self.assertEqual(len(targets), 10)
        verified = {k: t for k, t in targets.items()
                    if t["verificationStatus"] == "verified_regulation"}
        self.assertEqual(len(verified), 4)
        ok = targets[mf.outcome_id("2026-01-10", "g_ok", "p_ok")]
        self.assertAlmostEqual(ok["regulationMinutes"], 30.0)
        self.assertAlmostEqual(ok["overtimeMinutes"], 3.0)
        self.assertAlmostEqual(ok["gameMinutes"], 33.0)
        self.assertAlmostEqual(ok["reconciliationDiff"], 0.0)
        self.assertEqual(len(ok["quarterSeconds"]), 5)
        early = targets[mf.outcome_id("2026-01-11", "g_early", "p_early")]
        self.assertTrue(early["earlyExitUnconfirmed"])
        full48 = targets[mf.outcome_id("2026-01-12", "g_48", "p_48")]
        self.assertAlmostEqual(full48["regulationMinutes"], 48.0)
        multi = targets[mf.outcome_id("2026-01-13", "g_ot", "p_ot")]
        self.assertAlmostEqual(multi["regulationMinutes"], 30.0)
        self.assertAlmostEqual(multi["overtimeMinutes"], 10.0)
        missing = targets[mf.outcome_id("2026-01-14", "g_missing", "p_missing")]
        self.assertEqual(missing["fallbackReason"], "missing_quarter")
        self.assertEqual(missing["verificationStatus"], "fallback_whole_game")
        self.assertIsNone(missing["regulationMinutes"])
        self.assertAlmostEqual(missing["wholeGameMinutes"], 20.0)
        partial = targets[mf.outcome_id("2026-01-15", "g_partial", "p_partial")]
        self.assertEqual(partial["fallbackReason"], "partial_quarter_coverage")
        zero = targets[mf.outcome_id("2026-01-16", "g_zero", "p_zero")]
        self.assertEqual(zero["fallbackReason"], "nonpositive_regulation_minutes")
        self.assertIsNone(zero["regulationMinutes"])
        mismatch = targets[mf.outcome_id("2026-01-17", "g_mismatch", "p_mismatch")]
        self.assertEqual(mismatch["fallbackReason"], "reconciliation_failed")
        over = targets[mf.outcome_id("2026-01-18", "g_over", "p_over")]
        self.assertEqual(over["fallbackReason"], "regulation_period_exceeds_720s")
        dnp = targets[mf.outcome_id("2026-01-19", "g_dnp", "p_dnp")]
        self.assertEqual(dnp["verificationStatus"], "non_played")
        summary = mm.summarize_regulation_targets(targets, coverage_threshold=0.40, minimum_rows=1)
        self.assertEqual(summary["playedAppearances"], 9)
        self.assertEqual(summary["verifiedRegulationRows"], 4)
        self.assertEqual(summary["fallbackRows"], 5)
        self.assertEqual(summary["targetMode"], "verified_regulation_minutes")
        self.assertAlmostEqual(summary["verifiedRegulationCoverage"], 4 / 9)
        self.assertEqual(summary["fallbackReasons"]["missing_quarter"], 1)
        self.assertEqual(summary["fallbackReasons"]["partial_quarter_coverage"], 1)
        self.assertEqual(summary["fallbackReasons"]["nonpositive_regulation_minutes"], 1)
        self.assertEqual(summary["hardCases"]["regulationExactly48Rows"], 1)
        self.assertEqual(summary["hardCases"]["multiOvertimeRowsGt5Min"], 1)
        self.assertEqual(summary["hardCases"]["earlyExitUnconfirmedRows"], 1)

    def test_dataset_whole_game_fallback_and_attach(self):
        with tempfile.TemporaryDirectory(prefix="p2-t4-targets-") as tmp:
            targets = mm.extract_regulation_targets(create_mini_db(Path(tmp) / "m.sqlite3"))
        summary = mm.summarize_regulation_targets(targets, coverage_threshold=0.99)
        self.assertEqual(summary["targetMode"], "whole_game_minutes_fallback")
        self.assertTrue(summary["datasetFallbackReason"])
        tiny = mm.summarize_regulation_targets(targets, minimum_rows=1000)
        self.assertEqual(tiny["targetMode"], "whole_game_minutes_fallback")
        outcomes = {
            "o1": {"outcomeId": "o1", "playedVerified": True, "status": "played",
                   "minutes": 24.0},
            "o2": {"outcomeId": "o2", "playedVerified": False, "status": "dnp",
                   "minutes": None},
        }
        attached = mm.attach_targets_to_outcomes(
            outcomes,
            {"o1": {"targetType": "verified_regulation_minutes",
                    "regulationMinutes": 20.0, "rawQuarter": [1, 2]},
             "o2": {"targetType": "verified_regulation_minutes"}})
        self.assertNotIn("minutesTarget", outcomes["o1"])
        self.assertIn("minutesTarget", attached["o1"])
        self.assertNotIn("rawQuarter", attached["o1"]["minutesTarget"])
        self.assertNotIn("minutesTarget", attached["o2"])


class CapsAndTargetsTest(unittest.TestCase):
    def _case(self, origin="2026-01-14T12:00:00+00:00",
              target="2026-01-15", game="g1", player="p1"):
        return {"origin": origin, "targetDate": target, "gameId": game,
                "playerId": player}

    def _event(self, **overrides):
        event = {
            "gameId": "g1", "playerId": "p1", "capMinutes": 18.0,
            "knownFromRaw": "2026-01-14T08:00:00+00:00",
            "effectiveDate": "2026-01-15", "endDate": None,
            "eventType": "minutes_cap",
        }
        event.update(overrides)
        return event

    def test_find_applicable_cap_origin_rules(self):
        case = self._case()
        valid = mm.find_applicable_cap([self._event()], case)
        self.assertTrue(valid["applied"])
        self.assertEqual(valid["capMinutes"], 18.0)
        # Explicit caller-supplied cap events without retained verified
        # provenance remain diagnostic and never claim verified context.
        self.assertFalse(valid["originKnownFromVerifiedContext"])
        self.assertFalse(valid["authoritative"])
        self.assertEqual(valid["authorityStatus"],
                         mm.CAP_AUTHORITY_DIAGNOSTIC)
        # Exactly at origin is allowed.
        exact = mm.find_applicable_cap(
            [self._event(knownFromRaw="2026-01-14T12:00:00+00:00")], case)
        self.assertTrue(exact["applied"])
        # Future knowledge is ignored.
        future = mm.find_applicable_cap(
            [self._event(knownFromRaw="2026-01-14T13:00:00+00:00")], case)
        self.assertFalse(future["applied"])
        self.assertEqual(future["ignoredEvents"]["known_after_origin"], 1)
        # Date-only known_from on the same date is end-of-day, hence after noon.
        date_only = mm.find_applicable_cap(
            [self._event(knownFromRaw="2026-01-14")], case)
        self.assertFalse(date_only["applied"])
        self.assertEqual(date_only["ignoredEvents"]["known_after_origin"], 1)
        # Date-only origin is start-of-day, hence earlier than noon knowledge.
        date_origin = mm.find_applicable_cap(
            [self._event(knownFromRaw="2026-01-14T08:00:00+00:00")],
            self._case(origin="2026-01-14"))
        self.assertFalse(date_origin["applied"])
        self.assertEqual(date_origin["ignoredEvents"]["known_after_origin"], 1)
        # Effective/end date and invalid caps.
        after = mm.find_applicable_cap([self._event(effectiveDate="2026-01-16")], case)
        self.assertEqual(after["ignoredEvents"]["effective_after_target"], 1)
        expired = mm.find_applicable_cap([self._event(endDate="2026-01-14")], case)
        self.assertEqual(expired["ignoredEvents"]["cap_expired_before_target"], 1)
        invalid = mm.find_applicable_cap([self._event(capMinutes=0.0)], case)
        self.assertEqual(invalid["ignoredEvents"]["invalid_or_nonpositive_cap"], 1)
        wrong_game = mm.find_applicable_cap([self._event(gameId="g2")], case)
        self.assertFalse(wrong_game["applied"])
        # Earlier valid event wins deterministically when multiple are valid.
        earlier = self._event(capMinutes=22.0, knownFromRaw="2026-01-13T00:00:00+00:00")
        chosen = mm.find_applicable_cap([self._event(), earlier], case)
        self.assertEqual(chosen["capMinutes"], 22.0)

    def test_resolve_caller_supplied_caps_and_invalid(self):
        case = self._case()
        resolved = mm.resolve_cap_for_case(
            case, known_caps={"g1:p1": {"capMinutes": 15.0}})
        self.assertTrue(resolved["applied"])
        self.assertEqual(resolved["capMinutes"], 15.0)
        self.assertEqual(resolved["source"], "caller_supplied_documented_cap")
        self.assertIn("assumption", resolved)
        invalid = mm.resolve_cap_for_case(case, known_caps={"g1:p1": -4.0})
        self.assertFalse(invalid["applied"])
        self.assertEqual(invalid["ignoredEvents"]["caller_cap_invalid_or_nonpositive"], 1)
        tuple_key = mm.resolve_cap_for_case(case, known_caps={("g1", "p1"): 12.0})
        self.assertTrue(tuple_key["applied"])
        self.assertEqual(tuple_key["capMinutes"], 12.0)


class MathAndMetricsTest(unittest.TestCase):
    def test_crossing_monotone_clamp_and_interpolation(self):
        raw = np.asarray([[30.0, 5.0, 20.0, 10.0, 25.0, 15.0, 40.0],
                          [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])
        crossings = mm.quantile_crossing_count(raw)
        self.assertEqual(int(crossings[0]), 3)
        self.assertEqual(int(crossings[1]), 0)
        monotone = mm.monotone_rearrange(raw)
        self.assertTrue(np.all(np.diff(monotone, axis=1) >= 0))
        clamped = mm.clamp_quantiles([-5.0, 0.0, 48.0, 80.0], upper=48.0)
        self.assertAlmostEqual(float(clamped[0]), mm.MIN_POSITIVE_MINUTES)
        self.assertAlmostEqual(float(clamped[1]), mm.MIN_POSITIVE_MINUTES)
        self.assertAlmostEqual(float(clamped[2]), 48.0)
        self.assertAlmostEqual(float(clamped[3]), 48.0)
        sorted_q = np.asarray([2.0, 10.0, 20.0, 30.0, 40.0, 46.0, 48.0])
        probs = np.asarray(mm.DEFAULT_QUANTILES)
        sampled = mm.interpolate_inverse_cdf(
            sorted_q, probs, np.asarray([0.0, 0.5, 1.0, 0.075]))
        # Flat tails hold the boundary quantiles; midpoint at median.
        self.assertEqual(float(sampled[0]), 2.0)
        self.assertEqual(float(sampled[1]), 30.0)
        self.assertEqual(float(sampled[2]), 48.0)
        self.assertAlmostEqual(float(sampled[3]), 6.0)

    def test_regulation_quarter_rescaling_bounds_and_sum(self):
        reg = np.asarray([48.0, 0.001, 24.0, 5.0, 0.0, 13.0])
        shape = [0.1, 0.2, 0.3, 0.4]
        q = mm.rescale_regulation_quarters_batch(reg, shape)
        self.assertEqual(q.shape, (len(reg), 4))
        self.assertTrue(np.all(q >= -1e-12))
        self.assertTrue(np.all(q <= 12.0 + 1e-9))
        self.assertTrue(np.all(np.abs(q.sum(axis=1) - reg) <= 1e-6))
        fallback_shape = mm.rescale_regulation_quarters_batch([24.0], [0, 0, 0, 0])
        self.assertTrue(np.allclose(fallback_shape.sum(axis=1), [24.0]))
        with self.assertRaises(ValueError):
            mm.rescale_regulation_quarters_batch([-1.0], shape)

    def test_compute_minutes_metrics_and_thresholds(self):
        draws = np.asarray([18.0, 22.0, 26.0, 31.0, 36.0])
        metrics = mm.compute_minutes_metrics(draws, 28.0)
        for key in ("crps", "medianMae", "meanMae", "pinball50", "coverage50",
                    "coverage80", "coverage90", "lowerTailMiss05",
                    "upperTailMiss95", "probGe25", "probGe30", "brierGe30"):
            self.assertIn(key, metrics)
        self.assertAlmostEqual(metrics["medianMae"], abs(26.0 - 28.0))
        self.assertTrue(0.0 <= metrics["coverage80"] <= 1.0)
        self.assertGreaterEqual(metrics["probGe30"], 0.0)
        self.assertLessEqual(metrics["probGe30"], 1.0)
        exact = mm.compute_minutes_metrics(
            np.asarray([20.0, 30.0, 30.0]), 30.0)
        self.assertAlmostEqual(exact["probGe30"], 2 / 3)
        self.assertAlmostEqual(exact["probGt30"], 0.0)
        self.assertAlmostEqual(exact["brierGe30"], (1 / 3) ** 2)


class CandidateExposureTest(_FixtureBase):
    def test_exposure_contract_bounds_profiles_and_determinism(self):
        exposure = self.fitted.predict_exposure(
            self.dev_case, draw_count=400, seed=777,
            include_period_profiles=True)
        validation = mr.validate_exposure_fixture(exposure, expected_draw_count=400)
        self.assertTrue(validation["valid"])
        self.assertEqual(exposure["contractVersion"], mr.EXPOSURE_CONTRACT_VERSION)
        self.assertEqual(len(exposure["scenarioIds"]), 400)
        self.assertEqual(len(set(exposure["scenarioIds"])), 400)
        for g, r, o in zip(exposure["gameMinutes"],
                           exposure["regulationMinutes"],
                           exposure["overtimeMinutes"]):
            self.assertGreaterEqual(r, mm.MIN_POSITIVE_MINUTES - 1e-12)
            self.assertLessEqual(r, mm.REGULATION_MAX_MINUTES + 1e-9)
            self.assertGreaterEqual(o, 0.0)
            self.assertGreater(g, 0.0)
            self.assertAlmostEqual(g, r + o, places=9)
        profiles = exposure["periodProfiles"]
        self.assertEqual(len(profiles), 400)
        for profile, g, o in zip(profiles, exposure["gameMinutes"],
                                 exposure["overtimeMinutes"]):
            self.assertEqual(len(profile), 5)
            self.assertTrue(all(value >= 0.0 for value in profile))
            self.assertTrue(all(value <= mm.PERIOD_MAX_MINUTES + 1e-9
                                for value in profile[:4]))
            self.assertAlmostEqual(sum(profile), g, places=6)
            self.assertAlmostEqual(profile[4], o, places=9)
        self.assertGreater(max(exposure["overtimeMinutes"]), 0.0)
        prov = exposure["provenance"]
        self.assertTrue(prov["playConditionedPositiveAppearance"])
        self.assertEqual(prov["forecastBasis"], "verified_regulation")
        self.assertFalse(prov["fallbackUsed"])
        self.assertFalse(prov["otDonor"]["originFallback"])
        self.assertEqual(prov["periodShape"]["periodOrder"],
                         ["q1Minutes", "q2Minutes", "q3Minutes",
                          "q4Minutes", "overtimeMinutes"])
        # Deterministic per seed; a different seed changes the draws.
        again = self.fitted.predict_exposure(
            self.dev_case, draw_count=400, seed=777,
            include_period_profiles=True)
        other = self.fitted.predict_exposure(
            self.dev_case, draw_count=400, seed=778,
            include_period_profiles=True)
        self.assertEqual(mm._exposure_digest(exposure), mm._exposure_digest(again))
        self.assertNotEqual(mm._exposure_digest(exposure), mm._exposure_digest(other))
        # Common output contract with shared minute draws/exposure.
        output = self.fitted.predict(self.dev_case, draw_count=64, seed=777)
        validated = mm.validate_minutes_output(output, self.dev_case,
                                               expected_draw_count=64)
        self.assertTrue(validated["valid"])
        self.assertEqual(output["minutesDraws"], output["minute_draws"])
        self.assertEqual(output["forecastBasis"],
                         "play_conditioned_boosted_minutes_regulation")
        self.assertNotIn("scoreDraws", output)
        self.assertNotIn("boxScoreDraws", output)

    def test_caps_non_leakage_and_target_mutation(self):
        origin = self.dev_case["origin"]
        event = {
            "gameId": self.dev_case["gameId"],
            "playerId": self.dev_case["playerId"],
            "capMinutes": 18.0,
            "knownFromRaw": origin,
            "effectiveDate": self.dev_case["targetDate"],
            "endDate": None,
            "eventType": "minutes_cap",
        }
        capped = self.fitted.predict_exposure(
            self.dev_case, draw_count=256, seed=777,
            cap_events=[event], include_period_profiles=False)
        mr.validate_exposure_fixture(capped, expected_draw_count=256)
        self.assertLessEqual(max(capped["gameMinutes"]), 18.0 + 1e-9)
        cap_prov = capped["provenance"]["documentedCap"]
        self.assertTrue(cap_prov["applied"])
        self.assertEqual(cap_prov["capMinutes"], 18.0)
        self.assertGreater(cap_prov["capAppliedToDraws"], 0)
        self.assertTrue(cap_prov["capAssumption"])
        capped_flags = sum(1 for flag in capped["sourceFlags"]
                           if flag.endswith("|documented_cap_applied"))
        self.assertEqual(capped_flags, cap_prov["capAppliedToDraws"])
        # Future/invalid caps do not constrain the draws.
        future_event = dict(event, knownFromRaw="2999-01-01T00:00:00+00:00")
        base = self.fitted.predict_exposure(
            self.dev_case, draw_count=256, seed=777,
            include_period_profiles=False)
        future = self.fitted.predict_exposure(
            self.dev_case, draw_count=256, seed=777,
            cap_events=[future_event], include_period_profiles=False)
        self.assertFalse(future["provenance"]["documentedCap"]["applied"])
        self.assertEqual(mm._exposure_digest(base), mm._exposure_digest(future))
        self.assertGreater(max(future["gameMinutes"]), 18.0)
        # Caller-supplied cap provenance.
        caller = self.fitted.predict_exposure(
            self.dev_case, draw_count=64, seed=777,
            known_caps={"g": 12.0}, include_period_profiles=False)
        self.assertFalse(caller["provenance"]["documentedCap"]["applied"])
        caller = self.fitted.predict_exposure(
            self.dev_case, draw_count=64, seed=777,
            known_caps={f"{self.dev_case['gameId']}:{self.dev_case['playerId']}": 12.0},
            include_period_profiles=False)
        self.assertTrue(caller["provenance"]["documentedCap"]["applied"])
        self.assertLessEqual(max(caller["gameMinutes"]), 12.0 + 1e-9)
        # Mutating target actual minutes/starter/box score/future injury in the
        # case object cannot change origin predictions (non-leakage).
        mutated = copy.deepcopy(self.dev_case)
        mutated.update({
            "outcome": {"minutes": 44.0, "starter": True, "boxScore": {"pts": 40}},
            "actualMinutes": 44.0, "targetStarter": True,
            "futureInjury": {"status": "out"},
        })
        mutated_exp = self.fitted.predict_exposure(
            mutated, draw_count=256, seed=777,
            include_period_profiles=False)
        self.assertEqual(mm._exposure_digest(base),
                         mm._exposure_digest(mutated_exp))
        # Changing actual fit targets changes the fit target, never the origin
        # prediction of an already fitted artifact.
        shifted_outcomes = copy.deepcopy(self.training_outcomes)
        for outcome in shifted_outcomes.values():
            outcome["minutes"] = outcome["minutes"] + 10.0
            outcome["minutesTarget"]["regulationMinutes"] += 10.0
            outcome["minutesTarget"]["gameMinutes"] += 10.0
            outcome["minutesTarget"]["wholeGameMinutes"] += 10.0
        shifted = mm.MinutesBoostedCandidate(
            quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1,
            hgb_settings={"max_iter": 20, "max_leaf_nodes": 7,
                          "min_samples_leaf": 3})
        shifted.fit(self.training_cases, shifted_outcomes,
                    training_cutoff="2025-11-09")
        base_raw = self.fitted._predict_quantiles(self.dev_case)["rawQuantiles"]
        shifted_raw = shifted._predict_quantiles(self.dev_case)["rawQuantiles"]
        self.assertFalse(np.allclose(base_raw, shifted_raw))
        self.assertEqual(
            mm._exposure_digest(self.fitted.predict_exposure(
                self.dev_case, draw_count=64, seed=777,
                include_period_profiles=False)),
            mm._exposure_digest(self.fitted.predict_exposure(
                self.dev_case, draw_count=64, seed=777,
                include_period_profiles=False)))

    def test_fallback_modes_and_override_rejection(self):
        # All-missing features use pooled training quantile fallback.
        missing = copy.deepcopy(self.dev_case)
        missing["features"] = [None] * len(missing["features"])
        missing["missingness"] = [1] * len(missing["features"])
        missing_exp = self.fitted.predict_exposure(
            missing, draw_count=128, seed=5, include_period_profiles=False)
        mr.validate_exposure_fixture(missing_exp, expected_draw_count=128)
        self.assertTrue(all(missing_exp["fallbackFlags"]))
        self.assertEqual(missing_exp["provenance"]["fallbackReason"],
                         "all_missing_features_pooled_fallback")
        self.assertIn("all_missing_features_pooled_fallback",
                      missing_exp["sourceFlags"][0])
        self.assertTrue(np.allclose(
            missing_exp["provenance"]["quantileDiagnostics"]["monotoneClampedQuantiles"],
            self.fitted.pooled_quantile_values))
        # Unfitted candidate fails closed: exposure prediction raises a
        # structured evidence error and common output is excluded with no draws.
        unfitted = mm.MinutesBoostedCandidate()
        with self.assertRaises(mr.ConsumerEvidenceError) as unfitted_error:
            unfitted.predict_exposure(
                self.dev_case, draw_count=64, seed=5,
                include_period_profiles=False)
        self.assertEqual(unfitted_error.exception.reason, "missing_fit_evidence")
        out = unfitted.predict(self.dev_case, draw_count=32, seed=5)
        self.assertTrue(out["excluded"])
        self.assertEqual(out["coverage"]["status"], "excluded")
        self.assertEqual(out["coverage"]["reasonCode"], "missing_fit_evidence")
        self.assertIsNone(out["minutesDraws"])
        validation = mm.validate_minutes_output(
            out, self.dev_case, expected_draw_count=32)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["excluded"])
        # Insufficient verified coverage switches the whole dataset to
        # whole-game fallback and marks both target mode and exposures.
        fallback_candidate = mm.MinutesBoostedCandidate(
            quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1000,
            hgb_settings={"max_iter": 10, "max_leaf_nodes": 7,
                          "min_samples_leaf": 3})
        fallback_candidate.fit(self.training_cases, self.training_outcomes,
                               training_cutoff="2025-11-09")
        self.assertEqual(fallback_candidate.target_mode,
                         "whole_game_minutes_fallback")
        self.assertTrue(fallback_candidate.dataset_fallback)
        fb_exp = fallback_candidate.predict_exposure(
            self.dev_case, draw_count=256, seed=5,
            include_period_profiles=True)
        mr.validate_exposure_fixture(fb_exp, expected_draw_count=256)
        self.assertTrue(all(fb_exp["sourceFlags"] and
                            "whole_game_minutes_fallback" in flag
                            for flag in fb_exp["sourceFlags"]))
        self.assertTrue(all(fb_exp["fallbackFlags"]))
        self.assertEqual(fb_exp["provenance"]["forecastBasis"],
                         "whole_game_limit")
        self.assertLessEqual(max(fb_exp["gameMinutes"]), 60.0)
        fb_out = fallback_candidate.predict(self.dev_case, draw_count=32, seed=5)
        self.assertEqual(fb_out["forecastBasis"],
                         "fallback_whole_game_minutes")
        self.assertEqual(fb_out["coverage"]["status"], "fallback")
        # Doubtful/Out status override keeps official zero outside exposure.
        override = copy.deepcopy(self.dev_case)
        override["coverage"] = {**dict(override.get("coverage") or {}),
                                "statusOverride": True}
        override["knownStatus"] = {"reported": True, "category": "out",
                                   "override": True, "raw": "Out"}
        with self.assertRaises(mm.StatusOverrideError):
            self.fitted.predict_exposure(override, draw_count=16, seed=1)
        with self.assertRaises(mm.StatusOverrideError):
            self.fitted.predict(override, draw_count=16, seed=1)

    def test_role_history_short_game_and_strata_labels(self):
        case = copy.deepcopy(self.dev_case)
        features = list(case["features"])
        features[mf.FEATURE_INDEX["team_changed_recent"]] = 1.0
        features[mf.FEATURE_INDEX["trend_minutes_l3_minus_l8"]] = -5.5
        case["features"] = features
        case["strata"] = {**dict(case.get("strata") or {}),
                          "historyBucket": "zero"}
        case["coverage"] = {**dict(case.get("coverage") or {}),
                            "historyGames": 0, "usableForPlayedModeling": False,
                            "status": "fallback"}
        case["missingnessFlags"] = {**dict(case.get("missingnessFlags") or {}),
                                    "zero_history": True}
        outcome = copy.deepcopy(self.dev_outcome)
        outcome["starter"] = False
        result = mm.run_minutes_replay(
            self.fitted, [case], {outcome["outcomeId"]: outcome},
            evaluation_split="development", draw_count=32,
            appearance_context={outcome["outcomeId"]: {
                "shortGame": True, "roleChangedVsPriorAppearance": True,
                "multiOvertime": True}},
            return_case_records=True)
        record = result["caseRecords"][0]
        groups = record["groups"]
        self.assertEqual(groups["roleChange"], "role_change_proxy")
        self.assertEqual(groups["shortGameProxy"], "short_game_proxy")
        self.assertEqual(groups["zeroHistory"], "zero_history")
        self.assertEqual(groups["earlyHistory"], "early_history")
        self.assertEqual(groups["usableForPlayedModeling"], "not_usable")
        self.assertEqual(groups["caseCoverageStatus"], "fallback")
        self.assertEqual(groups["shortGameAudit"], "short_game_audit")
        self.assertEqual(groups["roleChangedAudit"], "role_changed_audit")
        self.assertEqual(groups["actualStarter"], "bench")
        self.assertEqual(groups["targetMode"], "verified_regulation")
        self.assertIn("shortGameProxy", result["metrics"]["strata"])
        self.assertEqual(
            result["metrics"]["strata"]["shortGameProxy"]["short_game_proxy"]
            ["game"]["cases"], 1)
        self.assertNotIn("caseRecords", mm.run_minutes_replay(
            self.fitted, [case], {outcome["outcomeId"]: outcome},
            evaluation_split="development", draw_count=16))

    def test_artifact_roundtrip_serialized_head_and_read_only(self):
        with tempfile.TemporaryDirectory(prefix="p2-t4-artifact-") as tmp:
            path = Path(tmp) / "minutes_artifact"
            saved = mm.save_minutes_artifact(
                path, self.fitted, scoring_version=mr.PRIMARY_SCORING_VERSION)
            self.assertEqual(saved["manifest"]["candidateId"], mm.CANDIDATE_ID)
            for name in ("artifact_manifest.json", "payload.json", "arrays.npz"):
                self.assertTrue((path / name).exists(), name)
            self.assertEqual(
                sorted(p.name for p in path.iterdir()),
                ["arrays.npz", "artifact_manifest.json", "payload.json"])
            payload = json.loads((path / "payload.json").read_text())
            self.assertIn("quantileHead", payload)
            self.assertIn("featureColumns", payload)
            self.assertEqual(payload["quantiles"], list(mm.DEFAULT_QUANTILES))
            self.assertNotIn("pickle", json.dumps(payload).lower())
            loaded = mm.load_minutes_artifact(path)
            self.assertEqual(loaded.candidateId, mm.CANDIDATE_ID)
            self.assertEqual(loaded.artifact_manifest["manifestSha256"],
                             saved["manifest"]["manifestSha256"])
            original = self.fitted.predict_exposure(
                self.dev_case, draw_count=96, seed=777,
                include_period_profiles=True)
            restored = loaded.predict_exposure(
                self.dev_case, draw_count=96, seed=777,
                include_period_profiles=True)
            self.assertEqual(mm._exposure_digest(original),
                             mm._exposure_digest(restored))
            self.assertEqual(loaded.training_cutoff, self.fitted.training_cutoff)
            self.assertEqual(loaded.target_mode, "verified_regulation_minutes")
            # Serialized flattened-tree traversal matches in-memory sklearn.
            row = mm._case_feature_row(self.dev_case, self.fitted.feature_columns)
            X = np.asarray([row], dtype=float)
            self.assertTrue(np.allclose(
                self.fitted.head.predict_raw(X),
                loaded.head.predict_raw(X), atol=1e-9))
            self.assertTrue(mm.load_minutes_artifact(path).fitted)
            # Loading is read-only; file contents are unchanged.
            digest_before = mm._sha256_file(path / "payload.json")
            mm.load_minutes_artifact(path, read_only=True)
            self.assertEqual(digest_before,
                             mm._sha256_file(path / "payload.json"))

    def test_a01c_origin_guard_artifact_placeholder_legacy_and_correction(self):
        stale = copy.deepcopy(self.dev_case)
        stale["origin"] = "2025-11-09T12:00:00+00:00"
        stale["informationCutoff"] = stale["origin"]
        stale["caseId"] = f"{stale['origin']}|{stale['targetDate']}|" \
            f"{stale['playerId']}|{stale['gameId']}"
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            self.fitted.predict_exposure(
                stale, draw_count=16, seed=777,
                include_period_profiles=False)
        self.assertEqual(context.exception.reason,
                         "fit_cutoff_not_before_origin")
        excluded = self.fitted.predict(
            stale, draw_count=16, seed=777,
            metadata={"include_period_profiles": False})
        self.assertTrue(excluded["excluded"])
        self.assertEqual(excluded["coverage"]["status"], "excluded")
        self.assertEqual(excluded["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertIsNone(excluded["minutesDraws"])
        self.assertIsNone(excluded["exposure"])
        validation = mm.validate_minutes_output(
            excluded, stale, expected_draw_count=16)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["excluded"])
        self.assertEqual(validation["excludedReason"],
                         "fit_cutoff_not_before_origin")
        # Load-time origin validation; placeholder and legacy artifacts rejected.
        with tempfile.TemporaryDirectory(prefix="p2-t4-a01c-") as tmp:
            path = Path(tmp) / "minutes"
            mm.save_minutes_artifact(
                path, self.fitted, scoring_version=mr.PRIMARY_SCORING_VERSION)
            loaded = mm.load_minutes_artifact(
                path, origin="2026-01-14T12:00:00+00:00",
                target_date="2026-01-15")
            self.assertEqual(loaded.training_cutoff, "2025-11-09")
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mm.load_minutes_artifact(
                    path, origin="2025-11-09T12:00:00+00:00",
                    target_date="2026-01-15")
            placeholder = Path(tmp) / "placeholder"
            raw_loaded = mr.load_artifact(path, read_only=True)
            mr.save_artifact(
                placeholder, raw_loaded["payload"],
                candidate_id=mm.CANDIDATE_ID,
                candidate_version=self.fitted.candidateVersion,
                training_cutoff="unspecified",
                feature_version=mf.FEATURE_VERSION,
                arrays=raw_loaded["arrays"])
            with self.assertRaises(mr.ConsumerEvidenceError) as context:
                mm.load_minutes_artifact(placeholder)
            self.assertEqual(context.exception.reason, "placeholder_artifact")
            legacy = Path(tmp) / "legacy"
            shutil.copytree(path, legacy)
            legacy_manifest_path = legacy / "artifact_manifest.json"
            legacy_manifest = json.loads(legacy_manifest_path.read_text())
            legacy_manifest["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            legacy_manifest_path.write_text(json.dumps(legacy_manifest))
            with self.assertRaisesRegex(ValueError, "legacy artifact"):
                mm.load_minutes_artifact(legacy)
        # Later outcome corrections leave earlier fit labels/predictions intact.
        before = self.fitted.predict(
            self.dev_case, draw_count=64, seed=777,
            metadata={"include_period_profiles": False})
        mutated = copy.deepcopy(self.training_outcomes)
        for outcome in mutated.values():
            outcome["minutes"] = outcome["minutes"] + 12.0
            outcome["minutesTarget"]["regulationMinutes"] += 12.0
            outcome["minutesTarget"]["gameMinutes"] += 12.0
            outcome["minutesTarget"]["wholeGameMinutes"] += 12.0
        after = self.fitted.predict(
            self.dev_case, draw_count=64, seed=777,
            metadata={"include_period_profiles": False})
        self.assertEqual(before["minutesDraws"], after["minutesDraws"])
        self.assertEqual(before["coverage"], after["coverage"])
        self.assertEqual(
            self.fitted.fit_manifest["trainingOutcomeIds"],
            sorted(self.training_outcomes))
        # A later fit with the mutated labels at the same simulated cutoff sees
        # different training labels (earlier fitted artifact unchanged above).
        shifted = mm.MinutesBoostedCandidate(
            quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1,
            hgb_settings={"max_iter": 20, "max_leaf_nodes": 7,
                          "min_samples_leaf": 3})
        shifted.fit(self.training_cases, mutated, training_cutoff="2025-11-09")
        self.assertNotEqual(
            before["minutesDraws"],
            shifted.predict(self.dev_case, draw_count=64, seed=777,
                            metadata={"include_period_profiles": False})[
                "minutesDraws"])

    def test_comparators_shared_interface_and_fit_candidate(self):
        interface = mr.validate_candidate_interface(self.fitted)
        self.assertTrue(interface["valid"])
        fitted_models = mm.fit_minutes_models(
            self.training_cases, self.training_outcomes,
            training_cutoff="2025-11-09",
            feature_columns=mm.DEFAULT_FEATURE_COLUMNS,
            quantiles=mm.DEFAULT_QUANTILES,
            hgb_settings={"max_iter": 5, "max_leaf_nodes": 5,
                          "min_samples_leaf": 3},
            include_comparators=True)
        self.assertIn(mm.CANDIDATE_ID, fitted_models)
        self.assertEqual(set(fitted_models), {mm.CANDIDATE_ID,
                                               "role_average_regression",
                                               "current_minutes_donor",
                                               "baseline_role_state"})
        for name, comparator in fitted_models.items():
            if name == mm.CANDIDATE_ID:
                continue
            self.assertTrue(comparator.fitted, name)
            exposure = comparator.predict_exposure(
                self.dev_case, draw_count=48, seed=777,
                include_period_profiles=True)
            mr.validate_exposure_fixture(exposure, expected_draw_count=48)
            self.assertEqual(exposure["provenance"]["candidateId"],
                             comparator.candidateId)
            self.assertTrue(all(math.isfinite(x) for x in exposure["gameMinutes"]))
        shared = mm.MinutesBoostedCandidate(
            quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1,
            hgb_settings={"max_iter": 5, "max_leaf_nodes": 5,
                          "min_samples_leaf": 3})
        fit_result = mr.fit_candidate_shared(
            shared, self.training_cases, self.training_outcomes,
            scoring_weights=mr.PRIMARY_WEIGHTS, feature_columns=mf.FEATURE_COLUMNS,
            training_cutoff="2025-11-09")
        self.assertTrue(shared.fitted)
        self.assertEqual(len(shared.feature_columns), len(mm.DEFAULT_FEATURE_COLUMNS))
        self.assertEqual(getattr(fit_result, "candidateId", None), mm.CANDIDATE_ID)
        exposure = shared.predict_exposure(
            self.dev_case, draw_count=32, seed=5, include_period_profiles=False)
        mr.validate_exposure_fixture(exposure, expected_draw_count=32)

    def test_tuning_protocol_small_rolling_folds(self):
        folds = [
            {"fold": 1, "trainEnd": "2025-11-01",
             "validationStart": "2025-11-05", "validationEnd": "2025-11-05"},
            {"fold": 2, "trainEnd": "2025-11-05",
             "validationStart": "2025-11-09", "validationEnd": "2025-11-09"},
        ]
        result = mm.tune_minutes_head(
            self.training_cases, self.training_outcomes,
            feature_columns=mm.DEFAULT_FEATURE_COLUMNS,
            configs=((3, 2), (5, 2)), tuning_quantiles=(0.25, 0.5, 0.75),
            folds=folds, minimum_rows=1)
        self.assertEqual(result["candidateId"], mm.CANDIDATE_ID)
        self.assertEqual(result["tuningTargetMode"], "verified_regulation_minutes")
        self.assertEqual(len(result["configs"]), 2)
        self.assertEqual(len(result["folds"]), 2)
        self.assertEqual(result["baseSettings"]["max_iter"], 200)
        self.assertEqual(result["baseSettings"]["learning_rate"], 0.05)
        self.assertFalse(result["baseSettings"]["early_stopping"])
        values = [item["meanPinballLossByFold"] for item in result["configs"]]
        self.assertAlmostEqual(result["selected"]["selectionMetricValue"], min(values))
        self.assertIn(result["selected"]["maxLeafNodes"], (3, 5))
        self.assertIn(result["selected"]["minSamplesLeaf"], (2, 2))
        for config in result["configs"]:
            for fold in config["folds"]:
                self.assertIn("pinballWeightedByQuantile", fold)
                self.assertEqual(fold["valOutcomes"], 4)
                self.assertGreaterEqual(fold["rawQuantileCrossingsTotal"], 0)
        with self.assertRaises(ValueError):
            mm.tune_minutes_head(
                self.training_cases, self.training_outcomes,
                feature_columns=mm.DEFAULT_FEATURE_COLUMNS,
                configs=((3, 2),), tuning_quantiles=(0.5,),
                folds=[{"fold": 5, "trainEnd": "2026-09-30",
                        "validationStart": "2026-10-01",
                        "validationEnd": "2026-10-28"}],
                minimum_rows=1)

    def test_fixture_package_audit_and_compressed_export(self):
        package = mm.build_minutes_fixture_package(
            self.fitted, [self.dev_case], draw_count=48,
            labels=["fixture_case_1"], include_synthetic=True)
        labels = package["exposureLabels"]
        for label in ("fixture_case_1", "unfitted_static_fallback",
                      "whole_game_minutes_fallback",
                      "all_missing_features_pooled_fallback",
                      "documented_cap_18", "multi_overtime",
                      "regulation_48_minutes"):
            self.assertIn(label, labels)
        self.assertEqual(package["scenarioCount"], len(package["exposures"]))
        for exposure in package["exposures"]:
            mr.validate_exposure_fixture(exposure, expected_draw_count=48)
        caps = package["exposures"][labels.index("documented_cap_18")]
        self.assertLessEqual(max(caps["gameMinutes"]), 18.0 + 1e-9)
        self.assertTrue(caps["provenance"]["documentedCap"]["capAppliedToDraws"] > 0)
        multi = package["exposures"][labels.index("multi_overtime")]
        self.assertGreater(max(multi["overtimeMinutes"]), 5.0)
        full48 = package["exposures"][labels.index("regulation_48_minutes")]
        self.assertAlmostEqual(max(full48["regulationMinutes"]), 48.0)
        summary = mm.summarize_minutes_fixture_package(package)
        self.assertTrue(summary["allValid"])
        self.assertFalse(summary["rawArraysRetainedInSummary"])
        self.assertNotIn("gameMinutes", summary)
        # Compressed fixture export is JSON-loadable and strict.
        with tempfile.TemporaryDirectory(prefix="p2-t4-fixture-") as tmp:
            path = Path(tmp) / "fixtures.json.gz"
            payload = {
                "fixtureVersion": package["fixtureVersion"],
                "scenarios": package["scenarios"],
            }
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, allow_nan=False))
            reloaded = mm._read_json_input(path)
            self.assertEqual(len(reloaded["scenarios"]), len(package["scenarios"]))
        # Target summary for audit scenarios.
        target_summary = mm.summarize_regulation_targets({
            oid: outcome["minutesTarget"]
            for oid, outcome in self.training_outcomes.items()
        })
        audit = mm.run_audit_cases(
            self.fitted, self.dev_case, target_summary=target_summary,
            cap_events=[], appearance_context={self.dev_outcome["outcomeId"]: {
                "shortGame": True, "roleChangedVsPriorAppearance": True,
                "multiOvertime": True}})
        self.assertTrue(audit["allPassed"],
                        [s["name"] for s in audit["scenarios"] if not s["passed"]])
        names = {s["name"] for s in audit["scenarios"]}
        for name in ("no_or_partial_quarter_coverage",
                     "early_exit_without_confirmed_reason",
                     "regulation_48_and_multi_overtime_observed",
                     "quantile_crossing_monotone_rearrangement",
                     "regulation_bounds_positive_and_profile_sum",
                     "regulation_48_clamp_and_period_limits",
                     "documented_cap_origin_validated",
                     "date_only_vs_verified_context",
                     "target_minutes_starter_later_injury_non_leakage",
                     "zero_history_missing_features_explicit_fallback",
                     "doubtful_out_override_rejects_exposure_and_keeps_official_zero",
                     "multi_overtime_exposure_component",
                     "posthoc_appearance_audit_cohorts"):
            self.assertIn(name, names)

    def test_replay_metrics_strata_and_paired_bootstrap(self):
        # Development cases: one verified and one whole-game fallback outcome.
        case_verified = copy.deepcopy(self.dev_case)
        case_fallback = build_case(
            self.templates[0], "2026-01-16", "0022601000", "900001",
            split="development", seed=888, origin_offset=1)
        outcome_fallback = make_outcome(
            "2026-01-16", "0022601000", "900001", 21.0, 0.0, starter=False)
        outcome_fallback["minutesTarget"] = None
        override_case = copy.deepcopy(self.dev_case)
        override_case["caseId"] = "override_case"
        override_case["coverage"] = {**dict(override_case.get("coverage") or {}),
                                     "statusOverride": True}
        override_case["knownStatus"] = {"reported": True, "category": "out",
                                        "override": True}
        dnp_case = build_case(
            self.templates[0], "2026-01-17", "0022601001", "900001",
            split="development", seed=889, origin_offset=1)
        dnp_outcome = make_outcome(
            "2026-01-17", "0022601001", "900001", status="dnp")
        outcomes = {
            self.dev_outcome["outcomeId"]: self.dev_outcome,
            outcome_fallback["outcomeId"]: outcome_fallback,
            dnp_outcome["outcomeId"]: dnp_outcome,
        }
        comparator = mm.BaselineRoleStateCandidate(
            quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1)
        comparator.fit(self.training_cases, self.training_outcomes,
                       training_cutoff="2025-11-09")
        result = mm.run_minutes_replay(
            self.fitted,
            [case_verified, case_fallback, override_case, dnp_case],
            outcomes, evaluation_split="development", draw_count=64,
            paired_candidates={"baseline_role_state": comparator},
            bootstrap_replicates=20, return_case_records=False)
        counts = result["counts"]
        self.assertEqual(counts["selectedCases"], 4)
        self.assertEqual(counts["playedEvaluatedCases"], 2)
        self.assertEqual(counts["excludedStatusOverrideCases"], 1)
        self.assertEqual(counts["excludedNonPlayedCases"], 1)
        self.assertEqual(counts["regulationTargetCases"], 1)
        self.assertEqual(counts["wholeGameOnlyCases"], 1)
        self.assertEqual(counts["fallbackExposureCases"], 0)
        self.assertEqual(counts["usableExposureCases"], 2)
        self.assertNotIn("caseRecords", result)
        overall = result["metrics"]["overall"]["game"]
        self.assertEqual(overall["cases"], 2)
        self.assertGreater(overall["weightSum"], 0.0)
        for key in ("crps", "medianMae", "pinball50", "coverage80",
                    "probGe25", "probGe30", "brierGe30"):
            self.assertIn(key, overall["metrics"])
        strata = result["metrics"]["strata"]
        for field in ("roleBucket", "historyBucket", "earlyHistory",
                      "roleChange", "shortGameProxy", "usableForPlayedModeling",
                      "zeroHistory", "targetMode", "fallbackExposure",
                      "caseCoverageStatus", "actualStarter"):
            self.assertIn(field, strata)
        self.assertIn("verified_regulation",
                      strata["targetMode"])
        self.assertIn("whole_game_fallback",
                      strata["targetMode"])
        paired = result["pairedComparators"]["baseline_role_state"]
        self.assertEqual(paired["candidateId"], "minutes_baseline_role_state")
        self.assertIn("game", paired["metrics"]["overall"])
        self.assertIn("weekBlockBootstrap", paired["pairedBootstrap"])
        self.assertEqual(paired["pairedBootstrap"]["replicates"], 20)


class _ControlledWholeGameCandidate(mm.MinutesDistributionCandidate):
    """Test double exposing controlled whole-minute base draws and OT context."""

    candidateId = "controlled_whole_game_test_candidate"

    def __init__(self, bases, *, target_mode="whole_game_minutes_fallback",
                 ot_info=None, period_shapes=None):
        super().__init__(target_mode=target_mode)
        self._bases = np.asarray(bases, dtype=float)
        self.fitted = True
        self.dataset_fallback = target_mode != "verified_regulation_minutes"
        self.fallback_reason = (
            "whole_game_minutes_fallback" if self.dataset_fallback else None)
        self.pooled_quantile_values = np.asarray(
            mm._static_quantiles_for(self.quantiles), dtype=float)
        self.ot_donor_available = False
        self.period_shapes = period_shapes
        self._test_ot_info = ot_info
        # Integration with A01c consumer-time guards: the controlled test
        # double carries explicit point-in-time fit evidence strictly before
        # the synthetic case origins used by these exposure tests.
        self.training_cutoff = "2025-11-09"
        self._fit_execution_timestamp = "2025-11-09T12:00:00+00:00"
        self._artifact_available_at = None
        self.fit_manifest = mr.make_consumer_fit_manifest(
            model_version=self.candidateVersion,
            training_cutoff=self.training_cutoff,
            training_outcome_ids=[],
            training_outcome_date_range=None,
            feature_version=mf.FEATURE_VERSION,
            preprocessing_version="controlled_whole_game_test_double",
            calibration_version="none",
            execution_timestamp=self._fit_execution_timestamp,
            context="a05 controlled whole-game test double")

    def _draw_base_minutes(self, case, rng, n, metadata=None):
        if len(self._bases) != int(n):
            raise AssertionError("controlled base draw length must equal n")
        return {
            "basis": ("whole_game_limit"
                      if self.target_mode != "verified_regulation_minutes"
                      else "verified_regulation"),
            "base": self._bases.copy(),
            "fallbackUsed": bool(self.dataset_fallback),
            "fallbackReason": self.fallback_reason,
            "sourceLabel": ("whole_game_minutes_fallback"
                            if self.dataset_fallback
                            else "controlled_verified_regulation"),
            "quantileDiagnostics": {"controlledTestDouble": True},
        }

    def _resolve_ot_donor(self, case, basis):
        if self._test_ot_info is not None:
            return self._test_ot_info
        return super()._resolve_ot_donor(case, basis)


class RegulationOvertimeExposureTest(_FixtureBase):
    def _case(self):
        return {
            "caseId": "a05-case-1", "outcomeId": "a05-outcome-1",
            "playerId": "p_a05", "gameId": "g_a05",
            "origin": "2026-01-01T12:00:00+00:00",
            "targetDate": "2026-01-02",
        }

    @staticmethod
    def _prior_ot_info(rate=0.0, pool=(5.0,)):
        return {
            "rate": float(rate), "pool": tuple(float(x) for x in pool),
            "sourceFlag": "ot_donor_prior_fallback",
            "observedSupport": False, "credibleSupport": False,
            "supportPool": (), "pooledSupportPool": (),
            "provenance": {
                "status": "whole_game_fallback_prior",
                "reason": "whole-game target fallback has no verified OT component",
                "originFallback": True,
                "poolSource": "static_prior_fallback_pool",
                "observedSupport": False,
                "credibleSupport": False,
                "supportPoolSource": "static_prior_fallback_pool",
            },
        }

    @staticmethod
    def _observed_ot_info(support=(5.0, 10.0), rate=0.05):
        support = tuple(float(x) for x in support)
        return {
            "rate": float(rate), "pool": support,
            "sourceFlag": "ot_donor_earlier",
            "observedSupport": True, "credibleSupport": True,
            "supportPool": support, "pooledSupportPool": support,
            "provenance": {
                "status": "stratum_pregame_earlier",
                "originFallback": False,
                "poolSource": "stratum_earlier_positive_ot_minutes",
                "observedSupport": True,
                "credibleSupport": True,
                "supportPoolSource": "stratum_earlier_positive_ot_minutes",
                "pooledEarlierGames": 40,
                "pooledEarlierGamesWithOt": 8,
            },
        }

    def _assert_physical_exposure(self, exposure):
        count = int(exposure["drawCount"])
        report = mm.validate_minutes_exposure(
            exposure, expected_draw_count=count)
        self.assertTrue(report["valid"])
        self.assertTrue(report["physicalBoundsValid"])
        game = np.asarray(exposure["gameMinutes"], dtype=float)
        regulation = np.asarray(exposure["regulationMinutes"], dtype=float)
        overtime = np.asarray(exposure["overtimeMinutes"], dtype=float)
        self.assertEqual(game.shape, (count,))
        self.assertTrue(np.all(np.isfinite(game)))
        self.assertTrue(np.all(np.isfinite(regulation)))
        self.assertTrue(np.all(np.isfinite(overtime)))
        self.assertTrue(np.all(regulation > 0.0))
        self.assertTrue(np.all(regulation <= mm.REGULATION_MAX_MINUTES + 1e-6))
        self.assertTrue(np.all(overtime >= 0.0))
        self.assertTrue(np.all(game > 0.0))
        self.assertTrue(np.all(np.abs(game - regulation - overtime) <= 1e-6))
        self.assertTrue(np.all(
            overtime + 1e-6 >= np.maximum(game - mm.REGULATION_MAX_MINUTES, 0.0)))
        self.assertEqual(len(exposure["scenarioIds"]), count)
        self.assertEqual(len(set(exposure["scenarioIds"])), count)
        self.assertEqual(exposure["scenarioIds"][0],
                         f"{exposure['caseId']}::draw::0000")
        self.assertEqual(len(exposure["fallbackFlags"]), count)
        self.assertEqual(len(exposure["sourceFlags"]), count)
        profiles = exposure.get("periodProfiles")
        if profiles is not None:
            self.assertEqual(len(profiles), count)
            for index, profile in enumerate(profiles):
                values = np.asarray(profile, dtype=float)
                self.assertEqual(values.shape, (5,))
                self.assertTrue(np.all(np.isfinite(values)))
                self.assertTrue(np.all(values >= 0.0))
                self.assertTrue(np.all(values[:4] <= mm.PERIOD_MAX_MINUTES + 1e-6))
                self.assertAlmostEqual(float(values[:4].sum()),
                                       float(regulation[index]), places=6)
                self.assertAlmostEqual(float(values[4]),
                                       float(overtime[index]), places=6)
                self.assertAlmostEqual(float(values.sum()),
                                       float(game[index]), places=6)
        return report

    def test_direct_49_zero_ot_rejected_and_whole_game_49_normalized(self):
        # Impossible direct inputs fail loudly instead of producing an
        # impossible quarter profile or silently miscounting minutes.
        with self.assertRaises(ValueError):
            mm.MinutesDistributionCandidate._quarter_profiles(
                [49.0], [0.0], [0.25, 0.25, 0.25, 0.25])
        with self.assertRaises(ValueError):
            mm.rescale_regulation_quarters_batch([49.0],
                                                 [0.25, 0.25, 0.25, 0.25])
        # A 49-minute whole-game draw with absent observed OT support is
        # truncated to a labeled 48-minute regulation-limited fallback.
        candidate = _ControlledWholeGameCandidate(
            [49.0], ot_info=self._prior_ot_info(rate=0.0))
        exposure = candidate.predict_exposure(
            self._case(), draw_count=1, seed=17,
            include_period_profiles=True)
        self._assert_physical_exposure(exposure)
        self.assertEqual(exposure["gameMinutes"], [48.0])
        self.assertEqual(exposure["regulationMinutes"], [48.0])
        self.assertEqual(exposure["overtimeMinutes"], [0.0])
        self.assertTrue(exposure["fallbackFlags"][0])
        self.assertIn("whole_game_truncated_to_48_regulation_fallback",
                      exposure["sourceFlags"][0])
        info = exposure["provenance"]["wholeGameFallback"]
        self.assertEqual(info["rawDrawsAbove48"], 1)
        self.assertEqual(info["truncatedDraws"], 1)
        self.assertEqual(info["truncatedFromMinutes"], [49.0])
        self.assertTrue(info["regulationLimitedFallbackApplied"])
        self.assertFalse(info["observedSupport"])
        # With observed compatible support, a 49-minute draw with a zero
        # sampled OT indicator is assigned a compatible observed OT value
        # (>= 49 - 48 = 1) rather than regulation=49.
        supported = _ControlledWholeGameCandidate(
            [49.0], ot_info=self._observed_ot_info((5.0, 10.0), rate=0.0))
        supported_exp = supported.predict_exposure(
            self._case(), draw_count=1, seed=17,
            include_period_profiles=True)
        self._assert_physical_exposure(supported_exp)
        self.assertAlmostEqual(supported_exp["gameMinutes"][0], 49.0)
        self.assertIn(supported_exp["overtimeMinutes"][0], (5.0, 10.0))
        self.assertGreaterEqual(supported_exp["overtimeMinutes"][0], 1.0)
        self.assertAlmostEqual(
            supported_exp["regulationMinutes"][0],
            49.0 - supported_exp["overtimeMinutes"][0])
        self.assertIn("whole_game_compatible_overtime_above48",
                      supported_exp["sourceFlags"][0])
        self.assertEqual(
            supported_exp["provenance"]["wholeGameFallback"]["truncatedDraws"], 0)

    def test_exact_48_near_48_precision_and_very_short_appearance(self):
        no_ot = _ControlledWholeGameCandidate(
            [48.0, 47.999999999999, 48.00000000000001, 0.001],
            ot_info=self._prior_ot_info(rate=0.0))
        exposure = no_ot.predict_exposure(
            self._case(), draw_count=4, seed=7,
            include_period_profiles=True)
        self._assert_physical_exposure(exposure)
        self.assertEqual(exposure["gameMinutes"][0], 48.0)
        self.assertEqual(exposure["regulationMinutes"][0], 48.0)
        self.assertEqual(exposure["overtimeMinutes"][0], 0.0)
        self.assertAlmostEqual(exposure["periodProfiles"][0][0], 12.0)
        self.assertAlmostEqual(exposure["periodProfiles"][0][3], 12.0)
        self.assertAlmostEqual(exposure["gameMinutes"][1], 47.999999999999)
        self.assertAlmostEqual(exposure["regulationMinutes"][1],
                               47.999999999999)
        self.assertAlmostEqual(exposure["gameMinutes"][2], 48.0)
        self.assertIn("whole_game_truncated_to_48_regulation_fallback",
                      exposure["sourceFlags"][2])
        self.assertAlmostEqual(exposure["gameMinutes"][3], 0.001)
        self.assertEqual(exposure["regulationMinutes"][3], 0.001)
        self.assertEqual(exposure["overtimeMinutes"][3], 0.0)
        self.assertEqual(
            exposure["provenance"]["wholeGameFallback"]["truncatedDraws"], 1)
        # A very short appearance with positive sampled OT is clipped so
        # regulation remains strictly positive and totals stay exact.
        short = _ControlledWholeGameCandidate(
            [0.001, 0.5, 1.0],
            ot_info=self._prior_ot_info(rate=1.0, pool=(5.0,)))
        short_exp = short.predict_exposure(
            self._case(), draw_count=3, seed=11,
            include_period_profiles=True)
        self._assert_physical_exposure(short_exp)
        self.assertAlmostEqual(short_exp["gameMinutes"][0], 0.001)
        self.assertEqual(short_exp["overtimeMinutes"][0], 0.0)
        self.assertAlmostEqual(short_exp["regulationMinutes"][0], 0.001)
        for index in (1, 2):
            self.assertGreater(short_exp["regulationMinutes"][index], 0.0)
            self.assertLessEqual(short_exp["regulationMinutes"][index],
                                 mm.REGULATION_MAX_MINUTES)
            self.assertAlmostEqual(
                short_exp["gameMinutes"][index],
                short_exp["regulationMinutes"][index]
                + short_exp["overtimeMinutes"][index])

    def test_55_compatible_multiple_ot_and_unsupported_truncation(self):
        candidate = _ControlledWholeGameCandidate(
            [55.0, 49.0, 58.0, 59.0, 30.0],
            ot_info=self._observed_ot_info((5.0, 10.0), rate=0.0))
        exposure = candidate.predict_exposure(
            self._case(), draw_count=5, seed=23,
            include_period_profiles=True)
        self._assert_physical_exposure(exposure)
        # 55 requires OT >= 7, so only observed 10-minute OT is compatible.
        self.assertEqual(exposure["gameMinutes"][0], 55.0)
        self.assertEqual(exposure["overtimeMinutes"][0], 10.0)
        self.assertEqual(exposure["regulationMinutes"][0], 45.0)
        self.assertAlmostEqual(exposure["periodProfiles"][0][4], 10.0)
        self.assertEqual(exposure["gameMinutes"][2], 58.0)
        self.assertEqual(exposure["overtimeMinutes"][2], 10.0)
        self.assertEqual(exposure["regulationMinutes"][2], 48.0)
        # 59 requires OT >= 11, unavailable in the compatible support.
        self.assertEqual(exposure["gameMinutes"][3], 48.0)
        self.assertEqual(exposure["regulationMinutes"][3], 48.0)
        self.assertEqual(exposure["overtimeMinutes"][3], 0.0)
        self.assertIn("whole_game_truncated_to_48_regulation_fallback",
                      exposure["sourceFlags"][3])
        info = exposure["provenance"]["wholeGameFallback"]
        self.assertEqual(info["rawDrawsAbove48"], 4)
        self.assertEqual(info["compatibleOvertimeSupportDraws"], 3)
        self.assertEqual(info["truncatedDraws"], 1)
        self.assertEqual(info["truncatedFromMinutes"], [59.0])
        self.assertEqual(info["supportPoolMin"], 5.0)
        self.assertEqual(info["supportPoolMax"], 10.0)
        # Same 55-minute draw without observed OT support truncates.
        unsupported = _ControlledWholeGameCandidate(
            [55.0], ot_info=self._prior_ot_info(rate=0.0))
        unsupported_exp = unsupported.predict_exposure(
            self._case(), draw_count=1, seed=23,
            include_period_profiles=True)
        self._assert_physical_exposure(unsupported_exp)
        self.assertEqual(unsupported_exp["gameMinutes"], [48.0])
        self.assertEqual(unsupported_exp["overtimeMinutes"], [0.0])

    def test_minimal_injected_donor_support_inference(self):
        case = self._case()
        # A minimal pre-existing donor dict (no explicit support flags) with
        # an observed donor source flag supports compatible multi-OT.
        minimal_observed = _ControlledWholeGameCandidate(
            [55.0],
            ot_info={"rate": 0.0, "pool": (10.0,),
                     "sourceFlag": "ot_donor_earlier"})
        observed_exp = minimal_observed.predict_exposure(
            case, draw_count=1, seed=29, include_period_profiles=True)
        self._assert_physical_exposure(observed_exp)
        self.assertEqual(observed_exp["gameMinutes"], [55.0])
        self.assertEqual(observed_exp["overtimeMinutes"], [10.0])
        self.assertEqual(observed_exp["regulationMinutes"], [45.0])
        # A static/prior pool never qualifies even if a legacy source flag
        # looks donor-like.
        static_prior = _ControlledWholeGameCandidate(
            [55.0],
            ot_info={
                "rate": 0.0, "pool": (10.0,),
                "sourceFlag": "ot_donor_earlier",
                "provenance": {
                    "originFallback": False,
                    "poolSource": "static_prior_fallback_pool_no_earlier_positive_ot",
                },
            })
        prior_exp = static_prior.predict_exposure(
            case, draw_count=1, seed=29, include_period_profiles=True)
        self._assert_physical_exposure(prior_exp)
        self.assertEqual(prior_exp["gameMinutes"], [48.0])
        self.assertEqual(prior_exp["overtimeMinutes"], [0.0])
        self.assertTrue(prior_exp["sourceFlags"][0].endswith(
            "whole_game_truncated_to_48_regulation_fallback"))

    def test_quarter_shapes_partial_invalid_zero_weights_and_omitted_profiles(self):
        case = self._case()
        invalid_shapes = [
            ({"pooledRows": 0}, "shape_absent_or_no_verified_shape_rows"),
            ({"pooled": [0.0, 0.0, 0.0, 0.0], "pooledRows": 1},
             "zero_sum_weights"),
            ({"pooled": [0.1, -0.2, 0.5, 0.6], "pooledRows": 1},
             "nonfinite_or_negative_weight"),
            ({"pooled": [1.0, 2.0], "pooledRows": 1},
             "expected_four_weights_got_2"),
            ({"pooled": [float("nan"), 0.25, 0.25, 0.25],
              "pooledRows": 1}, "nonfinite_or_negative_weight"),
            ({"pooled": {"q1Minutes": 0.5, "q2Minutes": 0.5},
              "pooledRows": 1}, "shape_mapping_missing_quarter_keys"),
        ]
        for period_shapes, expected_reason in invalid_shapes:
            with self.subTest(period_shapes=period_shapes):
                candidate = _ControlledWholeGameCandidate(
                    [48.0, 24.0, 10.0, 0.001],
                    ot_info=self._prior_ot_info(rate=0.0),
                    period_shapes=period_shapes)
                exposure = candidate.predict_exposure(
                    case, draw_count=4, seed=3,
                    include_period_profiles=True)
                self._assert_physical_exposure(exposure)
                shape = exposure["provenance"]["periodShape"]
                self.assertTrue(shape["fallbackApplied"])
                self.assertEqual(shape["fallbackReason"], expected_reason)
                self.assertIn("equal_quarter_shape_default",
                              shape["source"])
                self.assertEqual(shape["shape"], [0.25, 0.25, 0.25, 0.25])
        # Multiple zero weights remain explicit while capped water-fill keeps
        # every quarter bounded and sums exactly to regulation.
        for shape_values, zero_positions in (
                ([0.6, 0.0, 0.4, 0.0], [1, 3]),
                ([0.0, 0.0, 0.5, 0.5], [0, 1])):
            with self.subTest(zero_shape=shape_values):
                candidate = _ControlledWholeGameCandidate(
                    [48.0, 24.0, 10.0, 0.001],
                    ot_info=self._prior_ot_info(rate=0.0),
                    period_shapes={"pooled": shape_values, "pooledRows": 1})
                exposure = candidate.predict_exposure(
                    case, draw_count=4, seed=3,
                    include_period_profiles=True)
                self._assert_physical_exposure(exposure)
                shape = exposure["provenance"]["periodShape"]
                self.assertFalse(shape["fallbackApplied"])
                self.assertEqual(shape["zeroWeightPeriods"], zero_positions)
        # Optional profiles can also be omitted; total invariants still hold.
        omitted = _ControlledWholeGameCandidate(
            [48.0, 24.0, 10.0, 0.001],
            ot_info=self._prior_ot_info(rate=0.0))
        omitted_exp = omitted.predict_exposure(
            case, draw_count=4, seed=3, include_period_profiles=False)
        self.assertIsNone(omitted_exp["periodProfiles"])
        self.assertIsNone(omitted_exp["provenance"]["periodShape"])
        self._assert_physical_exposure(omitted_exp)

    def test_strict_cap_no_earlier_donors_and_earlier_observed_support(self):
        case = self._case()
        capped = _ControlledWholeGameCandidate(
            [49.0, 55.0, 58.0, 30.0, 0.5],
            ot_info=self._observed_ot_info((5.0, 10.0), rate=0.02))
        cap_exp = capped.predict_exposure(
            case, draw_count=5, seed=31, include_period_profiles=True,
            known_caps={f"{case['gameId']}:{case['playerId']}": 18.0})
        self._assert_physical_exposure(cap_exp)
        self.assertLessEqual(max(cap_exp["gameMinutes"]), 18.0 + 1e-9)
        self.assertLessEqual(max(cap_exp["regulationMinutes"]), 18.0 + 1e-9)
        cap_prov = cap_exp["provenance"]["documentedCap"]
        self.assertTrue(cap_prov["applied"])
        self.assertGreater(cap_prov["capAppliedToDraws"], 0)
        self.assertEqual(
            sum(1 for flag in cap_exp["sourceFlags"]
                if flag.endswith("|documented_cap_applied")),
            cap_prov["capAppliedToDraws"])
        # Strict cap smaller than the positive-minute floor still respects
        # positivity and the cap across total exposure.
        tiny_cap = capped.predict_exposure(
            case, draw_count=5, seed=31, include_period_profiles=True,
            known_caps={f"{case['gameId']}:{case['playerId']}": 0.5})
        self._assert_physical_exposure(tiny_cap)
        self.assertLessEqual(max(tiny_cap["gameMinutes"]), 0.5 + 1e-9)
        self.assertGreater(min(tiny_cap["gameMinutes"]), 0.0)
        # No earlier OT donor evidence: donor resolution falls back to prior,
        # is not treated as observed support, and >48 draws truncate.
        donor_candidate = _ControlledWholeGameCandidate([49.0, 55.0, 30.0])
        origin_ordinal = int(mm._case_origin_date_ordinal(case))
        donor_candidate.ot_donor_available = True
        donor_candidate.ot_donor = {
            "dateOrdinal": np.asarray([origin_ordinal], dtype=np.int32),
            "stratumCode": np.asarray([0], dtype=np.int16),
            "games": np.asarray([10], dtype=np.int32),
            "gamesWithOt": np.asarray([2], dtype=np.int32),
            "positiveOffsets": np.asarray([0, 1], dtype=np.int32),
            "positiveValues": np.asarray([10.0], dtype=np.float64),
            "aggregateRows": 1, "gamesTotal": 10,
            "gamesWithOtTotal": 2, "positiveOtValues": 1,
        }
        resolved = donor_candidate._resolve_ot_donor(case, "whole_game_limit")
        self.assertTrue(resolved["provenance"]["originFallback"])
        self.assertEqual(resolved["provenance"]["status"],
                         "no_earlier_ot_games_prior")
        self.assertFalse(resolved["observedSupport"])
        self.assertFalse(resolved["credibleSupport"])
        no_earlier_exp = donor_candidate.predict_exposure(
            case, draw_count=3, seed=31, include_period_profiles=True)
        self._assert_physical_exposure(no_earlier_exp)
        self.assertEqual(no_earlier_exp["gameMinutes"][:2], [48.0, 48.0])
        self.assertEqual(
            no_earlier_exp["provenance"]["wholeGameFallback"]["truncatedDraws"],
            2)
        # Strictly earlier donor aggregate is used and its observed 10-minute
        # multi-OT supports a 55-minute whole-game draw.
        donor_candidate.ot_donor["dateOrdinal"] = np.asarray(
            [origin_ordinal - 5], dtype=np.int32)
        donor_candidate._ot_cache = {}
        resolved_earlier = donor_candidate._resolve_ot_donor(
            case, "whole_game_limit")
        self.assertTrue(resolved_earlier["observedSupport"])
        self.assertTrue(resolved_earlier["credibleSupport"])
        self.assertIn(10.0, resolved_earlier["supportPool"])
        earlier_exp = donor_candidate.predict_exposure(
            case, draw_count=3, seed=31, include_period_profiles=True)
        self._assert_physical_exposure(earlier_exp)
        self.assertEqual(earlier_exp["gameMinutes"][1], 55.0)
        self.assertEqual(earlier_exp["overtimeMinutes"][1], 10.0)
        self.assertEqual(earlier_exp["regulationMinutes"][1], 45.0)

    def test_thousands_of_draws_invariants_bounds_and_paired_determinism(self):
        rng = np.random.default_rng(20261221)
        count = 2500
        bases = np.clip(rng.uniform(0.05, 60.0, size=count),
                        mm.MIN_POSITIVE_MINUTES,
                        mm.MAX_WHOLE_GAME_FALLBACK_MINUTES)
        special = np.asarray([49.0, 48.0, 55.0, 58.0, 59.0, 0.001,
                              47.999999999999, 48.00000000000001])
        bases[:len(special)] = special
        candidate = _ControlledWholeGameCandidate(
            bases, ot_info=self._observed_ot_info((5.0, 10.0), rate=0.08))
        case = self._case()
        exposure = candidate.predict_exposure(
            case, draw_count=count, seed=4242,
            include_period_profiles=True)
        report = self._assert_physical_exposure(exposure)
        info = exposure["provenance"]["wholeGameFallback"]
        self.assertGreater(info["rawDrawsAbove48"], 0)
        self.assertGreater(info["compatibleOvertimeSupportDraws"], 0)
        self.assertGreater(info["truncatedDraws"], 0)
        self.assertEqual(
            info["truncatedDraws"],
            sum(1 for flag in exposure["sourceFlags"]
                if "whole_game_truncated_to_48_regulation_fallback" in flag))
        self.assertEqual(len(info["truncatedDrawIndices"]),
                         info["truncatedDraws"])
        self.assertGreaterEqual(report["regulationMaxMinutesObserved"], 48.0)
        repeated = candidate.predict_exposure(
            case, draw_count=count, seed=4242,
            include_period_profiles=True)
        self.assertEqual(mm._exposure_digest(exposure),
                         mm._exposure_digest(repeated))
        different = candidate.predict_exposure(
            case, draw_count=count, seed=4243,
            include_period_profiles=True)
        self._assert_physical_exposure(different)
        self.assertNotEqual(mm._exposure_digest(exposure),
                            mm._exposure_digest(different))

    def test_learned_head_and_historical_donor_provider_whole_game_contract(self):
        outcomes = copy.deepcopy(self.training_outcomes)
        for outcome in outcomes.values():
            if outcome.get("playedVerified"):
                outcome.pop("minutesTarget", None)
                outcome["minutes"] = 54.0
        for label, candidate in (
                ("learned", mm.MinutesBoostedCandidate(
                    quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1000,
                    hgb_settings={"max_iter": 5, "max_leaf_nodes": 5,
                                  "min_samples_leaf": 3})),
                ("historical_donor", mm.CurrentMinutesDonorCandidate(
                    quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1000))):
            with self.subTest(provider=label):
                candidate.fit(self.training_cases, outcomes,
                               training_cutoff="2025-11-09")
                self.assertEqual(candidate.target_mode,
                                 "whole_game_minutes_fallback")
                self.assertTrue(candidate.dataset_fallback)
                exposure = candidate.predict_exposure(
                    self.dev_case, draw_count=64, seed=5,
                    include_period_profiles=True)
                self._assert_physical_exposure(exposure)
                self.assertLessEqual(max(exposure["gameMinutes"]), 48.0 + 1e-9)
                self.assertTrue(all(
                    "whole_game_minutes_fallback" in flag
                    for flag in exposure["sourceFlags"]))
                info = exposure["provenance"]["wholeGameFallback"]
                self.assertEqual(info["truncatedDraws"], 64)
                self.assertEqual(info["truncatedFromMinutes"],
                                 [54.0] * 64)

    def test_validator_rejects_impossible_exposure_fields(self):
        candidate = _ControlledWholeGameCandidate(
            [48.0, 24.0], ot_info=self._prior_ot_info(rate=0.0))
        exposure = candidate.predict_exposure(
            self._case(), draw_count=2, seed=9,
            include_period_profiles=True)
        bad_regulation = copy.deepcopy(exposure)
        bad_regulation["regulationMinutes"] = [49.0, 24.0]
        bad_regulation["gameMinutes"] = [49.0, 24.0]
        with self.assertRaises(ValueError):
            mm.validate_minutes_exposure(bad_regulation)
        bad_identity = copy.deepcopy(exposure)
        bad_identity["gameMinutes"] = [50.0, 24.0]
        bad_identity["regulationMinutes"] = [48.0, 24.0]
        bad_identity["overtimeMinutes"] = [1.0, 0.0]
        with self.assertRaises(ValueError):
            mm.validate_minutes_exposure(bad_identity)
        bad_negative_ot = copy.deepcopy(exposure)
        bad_negative_ot["gameMinutes"] = [24.0, 24.0]
        bad_negative_ot["regulationMinutes"] = [25.0, 24.0]
        bad_negative_ot["overtimeMinutes"] = [-1.0, 0.0]
        with self.assertRaises(ValueError):
            mm.validate_minutes_exposure(bad_negative_ot)
        bad_profile = copy.deepcopy(exposure)
        bad_profile["periodProfiles"][0] = [12.5, 11.5, 12.0, 12.0, 0.0]
        with self.assertRaises(ValueError):
            mm.validate_minutes_exposure(bad_profile)
        bad_profile_ot = copy.deepcopy(exposure)
        bad_profile_ot["periodProfiles"][0] = [12.0, 12.0, 12.0, 12.0, 1.0]
        with self.assertRaises(ValueError):
            mm.validate_minutes_exposure(bad_profile_ot)


class CliIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.fixture_dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.template = next(c for c in cls.fixture_dataset["cases"]
                            if str(c["playerId"]) == "900002")

    def run_cli(self, *args, timeout=180):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        return subprocess.run(
            [sys.executable, "-m", "fantasy_projections", *args],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)

    def _build_dataset(self, base):
        base = Path(base)
        dates = ["2025-11-01", "2026-01-10", "2026-02-10", "2026-03-10",
                 "2026-04-10", "2026-10-15"]
        cases = []
        outcomes = {}
        targets = {}
        for index, day in enumerate(dates):
            game = f"002260{index:04d}"
            pid = "900002"
            case = build_case(self.template, day, game, pid, seed=2000 + index)
            outcome = make_outcome(day, game, pid, 26.0, 2.0, starter=True)
            cases.append(case)
            outcomes[outcome["outcomeId"]] = outcome
            targets[outcome["outcomeId"]] = outcome["minutesTarget"]
        dataset_dir = base / "dataset"
        mf.write_feature_dataset(dataset_dir, cases, outcomes,
                                 manifest={"fixture": "tiny-p2-t4-cli"})
        targets_path = base / "targets.json"
        targets_path.write_text(json.dumps({"targets": targets}), encoding="utf-8")
        return dataset_dir, targets_path

    def test_cli_help_and_end_to_end_minutes_commands(self):
        help_result = self.run_cli("ml", "--help")
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("validate-exposure", "replay-baseline",
                        "minutes-extract-targets", "minutes-tune",
                        "minutes-fit", "minutes-replay",
                        "minutes-export-fixtures", "minutes-audit-cases"):
            self.assertIn(command, help_result.stdout)
        with tempfile.TemporaryDirectory(prefix="p2-t4-cli-") as tmp:
            tmp = Path(tmp)
            mini_db = create_mini_db(tmp / "mini.sqlite3")
            targets_out = tmp / "extracted_targets.json"
            extract_result = self.run_cli(
                "ml", "minutes-extract-targets", "--db", str(mini_db),
                "--targets-output", str(targets_out),
                "--output", str(tmp / "extract_summary.json"))
            self.assertEqual(extract_result.returncode, 0, extract_result.stderr)
            extract = json.loads(extract_result.stdout)
            self.assertEqual(extract["command"], "minutes-extract-targets")
            self.assertEqual(extract["targetSummary"]["verifiedRegulationRows"], 4)
            self.assertTrue(targets_out.exists())
            dataset_dir, targets_path = self._build_dataset(tmp)
            tuning_result = self.run_cli(
                "ml", "minutes-tune", "--input", str(dataset_dir),
                "--targets", str(targets_path),
                "--output", str(tmp / "tuning.json"))
            self.assertEqual(tuning_result.returncode, 0, tuning_result.stderr)
            tuning = json.loads(tuning_result.stdout)
            self.assertEqual(tuning["candidateId"], mm.CANDIDATE_ID)
            self.assertEqual(len(tuning["configSummary"]), 4)
            self.assertTrue((tmp / "tuning.json").exists())
            artifact = tmp / "artifact"
            fit_result = self.run_cli(
                "ml", "minutes-fit", "--input", str(dataset_dir),
                "--targets", str(targets_path),
                "--tuning", str(tmp / "tuning.json"),
                "--artifact", str(artifact),
                "--summary-output", str(tmp / "fit_summary.json"))
            self.assertEqual(fit_result.returncode, 0, fit_result.stderr)
            fit = json.loads(fit_result.stdout)
            self.assertTrue(fit["roundtripExposureMatches"])
            self.assertEqual(fit["artifactManifestContract"],
                             mr.ARTIFACT_CONTRACT_VERSION)
            for name in ("arrays.npz", "payload.json", "artifact_manifest.json"):
                self.assertIn(name, fit["artifactFiles"])
            self.assertTrue((artifact / "artifact_manifest.json").exists())
            replay_result = self.run_cli(
                "ml", "minutes-replay", "--input", str(dataset_dir),
                "--artifact", str(artifact), "--targets", str(targets_path),
                "--split", "development", "--draw-count", "16",
                "--bootstrap-replicates", "5", "--skip-comparators",
                "--skip-appearance-audit", "--output", str(tmp / "replay.json"))
            self.assertEqual(replay_result.returncode, 0, replay_result.stderr)
            replay = json.loads(replay_result.stdout)
            self.assertEqual(replay["counts"]["playedEvaluatedCases"], 1)
            self.assertTrue((tmp / "replay.json").exists())
            fixture_result = self.run_cli(
                "ml", "minutes-export-fixtures", "--artifact", str(artifact),
                "--draw-count", "16", "--output", str(tmp / "fixtures.json"),
                "--summary-output", str(tmp / "fixtures_summary.json"),
                "--manifest-output", str(tmp / "fixtures_manifest.json"))
            self.assertEqual(fixture_result.returncode, 0, fixture_result.stderr)
            fixtures = json.loads(fixture_result.stdout)
            self.assertTrue(fixtures["allValid"])
            self.assertGreaterEqual(fixtures["scenarioCount"], 7)
            self.assertTrue((tmp / "fixtures.json").exists())
            export_payload = json.loads((tmp / "fixtures.json").read_text())
            self.assertEqual(len(export_payload["exposures"]),
                             export_payload["scenarioCount"])
            first_exposure_path = tmp / "first_exposure.json"
            first_exposure_path.write_text(
                json.dumps(export_payload["exposures"][0]), encoding="utf-8")
            validate_result = self.run_cli(
                "ml", "validate-exposure", "--file", str(first_exposure_path),
                "--draw-count", "16")
            self.assertEqual(validate_result.returncode, 0, validate_result.stderr)
            self.assertTrue(json.loads(validate_result.stdout)["valid"])
            audit_result = self.run_cli(
                "ml", "minutes-audit-cases", "--artifact", str(artifact),
                "--targets", str(targets_path), "--input", str(dataset_dir),
                "--db", str(mini_db), "--output", str(tmp / "audit.json"))
            self.assertEqual(audit_result.returncode, 0, audit_result.stderr)
            audit = json.loads(audit_result.stdout)
            self.assertTrue(audit["allPassed"],
                            [s["name"] for s in audit["scenarios"]
                             if not s["passed"]])
            self.assertTrue((tmp / "audit.json").exists())
            # Existing shared CLI commands remain available and unchanged.
            summary_result = self.run_cli(
                "ml", "summarize-dataset", "--input", str(dataset_dir))
            self.assertEqual(summary_result.returncode, 0, summary_result.stderr)
            summary = json.loads(summary_result.stdout)
            self.assertEqual(summary["caseCount"], 6)
            # Reserved diagnostic split is explicitly refused for task-4 replay.
            refused = self.run_cli(
                "ml", "minutes-replay", "--input", str(dataset_dir),
                "--artifact", str(artifact), "--targets", str(targets_path),
                "--split", "reserved_diagnostic", "--skip-comparators",
                "--skip-appearance-audit", "--output", str(tmp / "bad.json"))
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("reserved_diagnostic", refused.stderr)


if __name__ == "__main__":
    unittest.main()
