"""Tests for Part I task 1 production-equivalent form replay and audit hooks.

All databases are temporary; nothing here writes to the track database or the
default refresh/Lock-In paths.  Tests labelled audit exercise the predeclared
implementation behaviors in temporary databases and are never prospective
real evidence.
"""
import copy
import hashlib
import json
import math
import sqlite3
import unittest
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import (calibration, closing as closing_model, form, form_replay as fr,
               game_sets, lock_in, model, result_evidence,
               schedule as schedule_model, service, weekly)
from .context import TeamHistory
from .service import _save_appearances, connect, pack, unpack
from .test_form import make_row
from .test_projections import (game_row, lock_game, lock_save_snapshot,
                               lock_snapshot)


LEAGUE = "1"
ROSTER = "7"
TEAM_NUMERIC = "10"
OPP_NUMERIC = "20"
WEIGHTS = {
    "pts": 0.5, "reb": 1.0, "ast": 1.5, "blk": 1.5, "stl": 1.5, "to": -0.5,
    "tpm": 0.4, "dd": 1.25, "td": 2.5, "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0,
}
AUDIT_WEIGHTS = {"pts": 0.5, "ast": 0.01}


def _rows_for(player, *, team=TEAM_NUMERIC, opponent=OPP_NUMERIC, count=12,
              start=date(2026, 9, 1), game_prefix="train", minutes=30.0):
    rows = []
    for index in range(count):
        day = (start + timedelta(days=index)).isoformat()
        row = make_row(
            index, day=day, minutes=minutes, team=team, opponent=opponent,
            player=player, game=f"{game_prefix}-{player}-{index}", fga=16, fgm=7,
            fg3a=5, fg3m=2, fta=4, ftm=3, oreb=1, dreb=5, ast=4, stl=1, blk=0,
            tov=2, pf=2)
        rows.append(row)
    return rows


def _team_rows(teams=(TEAM_NUMERIC, OPP_NUMERIC), count=14,
               start=date(2026, 9, 1)):
    rows = []
    for index in range(count):
        day = (start + timedelta(days=index)).isoformat()
        for team in teams:
            rows.append({
                "game": f"team-{index}", "date": day, "team": str(team),
                "pace": 100.0 if index % 2 == 0 else 102.0,
                "off_rating": 114.0 + (index % 3), "def_rating": 108.0 + (index % 2),
                "opp_tov_per100": 14.0, "opp_misses_per100": 32.0,
                "opp_fta_per100": 22.0,
            })
    return rows


_ARTIFACT_CACHE = {}


def _artifacts():
    if not _ARTIFACT_CACHE:
        histories = defaultdict(list)
        for player in ("p1", "p2", "p3"):
            histories[player].extend(_rows_for(player))
        hmm = form.fit_hmm(histories, date(2026, 12, 8), {})
        priors = form.fit_role_priors(histories, date(2026, 12, 8), {})
        _ARTIFACT_CACHE.update({
            "histories": {pid: list(rows) for pid, rows in histories.items()},
            "hmm": hmm, "priors": priors,
        })
    return _ARTIFACT_CACHE


def _origin(*, histories=None, team_rows=None, hmm="default", priors="default",
            closing_fit=None, calibration_artifact=None, injuries=None,
            target_date="2026-12-08", source="test_origin", events=None):
    base = _artifacts()
    histories = histories if histories is not None else base["histories"]
    team_rows = team_rows if team_rows is not None else _team_rows()
    if hmm == "default":
        hmm = base["hmm"]
    if priors == "default":
        priors = base["priors"]
    team_history = TeamHistory(team_rows)
    return {
        "source": source,
        "originSource": "test_origin_builder",
        "targetDate": target_date,
        "issueTime": target_date + "T00:00:00+00:00",
        "cutoffDate": target_date,
        "histories": {str(pid): list(rows) for pid, rows in histories.items()},
        "teamRows": list(team_rows),
        "teamHistory": team_history,
        "paceByGame": {(row["game"], str(row["team"])): row.get("pace")
                       for row in team_rows},
        "eventsByPlayer": events or {},
        "injuries": dict(injuries or {}),
        "hmm": hmm,
        "rolePriors": priors,
        "closingFit": closing_fit,
        "calibration": calibration_artifact,
        "calibrationThrough": None,
        "artifactReasons": [],
        "artifactsFitted": True,
        "provenance": {
            "source": source, "originBuilder": "test_origin_builder",
            "targetDate": target_date,
            "issueTime": target_date + "T00:00:00+00:00",
        },
    }


def _scheduled_game(game_id="g1", *, day="2026-12-08", week=8,
                    home=None, away=None,
                    home_abbr="DEN", away_abbr="LAL",
                    tipoff="2026-12-08T23:00:00+00:00", teams=None):
    teams = teams or {TEAM_NUMERIC: home_abbr, OPP_NUMERIC: away_abbr}
    game = {
        "id": game_id, "gameId": game_id, "date": day, "week": week,
        "tipoff": tipoff, "scheduledTipoff": tipoff, "verifiedTipoff": None,
        "home": home or home_abbr, "away": away or away_abbr,
        "weekAssignmentSource": "provisional_saved_schedule_week",
        "weekAssignmentVerified": False,
        "postponed": False, "rescheduled": False,
        "effectiveTipoff": tipoff, "timingVerified": False,
        "rescheduleUnresolved": False,
    }
    return game, teams


def _schedule(games, teams=None, week_starts=None, *, available=True,
              known_from="2026-09-01T00:00:00+00:00"):
    teams = teams or {TEAM_NUMERIC: "DEN", OPP_NUMERIC: "LAL"}
    week_starts = week_starts or {8: date(2026, 12, 7)}
    return {
        "available": available,
        "games": list(games),
        "byId": {str(game["id"]): dict(game) for game in games},
        "teams": dict(teams),
        "weekStarts": dict(week_starts),
        "knownFrom": known_from,
        "resolution": {"grouping": "provisional_saved_schedule_week"},
        "grouping": "provisional_saved_schedule_week",
    }


def _shooting_totals_for_points(pts):
    """Return coherent shooting/free-throw totals for ``pts`` points.

    The returned counts satisfy the active D33 box identity
    ``pts == 2*fgm + fg3m + ftm`` and every makes/attempts containment rule.
    Synthetic positive fixtures must use this instead of overriding only
    ``pts`` while leaving the stale ``make_row`` shooting totals in place.
    """
    pts = int(pts)
    if pts < 0:
        raise ValueError("synthetic points must be non-negative")
    fg3m = 2 if pts >= 6 else 0
    ftm = min(4, pts - fg3m)
    while ftm >= 0 and (pts - fg3m - ftm) % 2:
        ftm -= 1
    if ftm < 0:
        ftm = 0
    fgm = (pts - fg3m - ftm) // 2
    if fg3m > fgm:
        # Three-point makes cannot exceed total makes; fall back to twos.
        fg3m = 0
        ftm = min(4, pts)
        while ftm >= 0 and (pts - ftm) % 2:
            ftm -= 1
        if ftm < 0:
            ftm = 0
        fgm = (pts - ftm) // 2
    return {
        "fgm": fgm, "fga": fgm + 9,
        "fg3m": fg3m, "fg3a": fg3m + 3,
        "ftm": ftm, "fta": max(4, ftm + 1),
    }


def _played_row(game_id, day, *, player="p1", team=TEAM_NUMERIC,
                opponent=OPP_NUMERIC, pts=44, ast=0, minutes=30.0):
    row = dict(make_row(0, day=day, team=team, opponent=opponent,
                        player=player, game=game_id, minutes=minutes,
                        ast=ast, **_shooting_totals_for_points(pts)))
    row.update(pts=pts, ast=ast, status="played")
    return row


def _appearance_row(game_id, day, *, player="p1", team=TEAM_NUMERIC,
                    status="played", minutes=30.0, pts=44, ast=0):
    if status == "played":
        return _played_row(game_id, day, player=player, team=team,
                           pts=pts, ast=ast, minutes=minutes)
    return {
        "game": game_id, "player": player, "date": day, "team": team,
        "status": status, "min": 0,
    }


def _save_final(db, game_id, day, *, player="p1", team=TEAM_NUMERIC,
                status="played", minutes=30.0, pts=44, ast=0,
                known="2026-12-13T00:00:00+00:00"):
    row = _appearance_row(game_id, day, player=player, team=team,
                          status=status, minutes=minutes, pts=pts, ast=ast)
    _save_appearances(db, [row], known)
    return row


def _record_decision(db, games, *, stamp="2026-12-10T10:00:00+00:00",
                     decision_at="2026-12-10T12:00:00+00:00",
                     player="p1", week=8, score=22.0, weights=None,
                     eligibility="sleeper_verified", scoring="s1",
                     model_version="m1", forecast_issued_at=None):
    weights = weights or AUDIT_WEIGHTS
    decision_at = decision_at or "2026-12-10T12:00:00+00:00"
    forecasts = {player: []}
    for spec in games:
        game = lock_game(
            spec["gameId"], week=spec.get("week", week), day=spec["date"],
            tipoff=spec["tipoff"], draws=spec.get("draws", (10, 30)),
            basis=spec.get("basis", "assumes_playing"),
            forecast_id=spec.get("forecastId"), issued_at=stamp)
        forecasts[player].append(game)
    snapshot = lock_snapshot(
        stamp, forecasts, league=LEAGUE, roster=ROSTER, model=model_version,
        scoring=scoring, weights=weights)
    existing = db.execute(
        "SELECT 1 FROM snapshots WHERE league=? AND roster=? AND issued=?",
        (LEAGUE, ROSTER, stamp)).fetchone()
    if existing is None:
        lock_save_snapshot(db, stamp, snapshot, league=LEAGUE, roster=ROSTER)
    return lock_in.record(
        db, league=LEAGUE, roster=ROSTER, player=player, week=week,
        decision_at=decision_at, score_to_beat=score,
        game_ids=",".join(spec["gameId"] for spec in games),
        forecast_issued_at=forecast_issued_at or stamp,
        eligibility_source=eligibility, now=decision_at)


def _exact_resolver(actual_by_game=None, *, verified=True):
    """Resolver returning saved schedule facts (optionally overridden)."""
    actual_by_game = actual_by_game or {}

    def resolver(_db, _decision, game_input, _now):
        game_id = game_input["gameId"]
        override = actual_by_game.get(game_id, {})
        tipoff = override.get("tipoff", game_input["tipoff"])
        return {
            "status": override.get("status", "played"),
            "played": override.get("played", override.get("status", "played") != "dnp"),
            "realizedFpts": override.get("realizedFpts"),
            "realizedRawFpts": override.get("realizedRawFpts"),
            "beat": override.get("beat"),
            "appearanceStatus": override.get("appearanceStatus",
                                             override.get("status", "played")),
            "appearanceDate": override.get("appearanceDate", game_input["date"]),
            "verifiedTipoff": override.get("verifiedTipoff", tipoff if verified else None),
            "actualWeek": override.get("actualWeek", game_input["week"]),
            "timingVerified": override.get("timingVerified", True),
            "weekAssignmentVerified": override.get("weekAssignmentVerified", True),
            "weekAssignmentSource": override.get("weekAssignmentSource",
                                                  "sleeper_matchup_boundaries"),
            "date": override.get("date", game_input["date"]),
            "week": override.get("week", game_input["week"]),
            "tipoff": override.get("effectiveTipoff", tipoff),
            "scheduledTipoff": override.get("scheduledTipoff", tipoff),
            "rescheduleUnresolved": override.get("rescheduleUnresolved", False),
            "reschedulePendingVerification": override.get(
                "reschedulePendingVerification", False),
            "authoritativeDecisionEligibility": override.get(
                "authoritativeDecisionEligibility", False),
            "source": "test_schedule_resolver",
        }
    return resolver


class SharedPlayedRowFixtureTest(unittest.TestCase):
    """D42: positive played fixtures stay coherent under D33 box validation."""

    def test_shared_positive_helper_satisfies_box_points_identity(self):
        for pts in (0, 1, 2, 6, 24, 44):
            with self.subTest(pts=pts):
                row = _played_row("g1", "2026-12-08", pts=pts, ast=1)
                self.assertEqual(row["status"], "played")
                self.assertEqual(row["pts"], pts)
                self.assertEqual(row["ast"], 1)
                self.assertEqual(row["pts"],
                                 2 * row["fgm"] + row["fg3m"] + row["ftm"])
                self.assertLessEqual(row["fgm"], row["fga"])
                self.assertLessEqual(row["fg3m"], row["fg3a"])
                self.assertLessEqual(row["ftm"], row["fta"])
                self.assertLessEqual(row["fg3m"], row["fgm"])
                self.assertLessEqual(row["fg3a"], row["fga"])
                self.assertLessEqual(row["fgm"] - row["fg3m"],
                                     row["fga"] - row["fg3a"])
                result = result_evidence.classify_result(
                    row, scoring_weights=AUDIT_WEIGHTS)
                self.assertEqual(result["resultState"], "verified_played")
                self.assertEqual(result["reasons"], [])
                self.assertTrue(result["boxConsistency"]["valid"])
                self.assertFalse(result["boxConsistency"]["partial"])

    def test_explicit_inconsistent_played_row_remains_corrupt_and_ambiguous(self):
        # Deliberately stale positive box: pts=44 while the shooting and
        # free-throw fields total 19.  D33 must keep rejecting an explicitly
        # inconsistent row even though the shared helper is now coherent.
        corrupt = make_row(
            0, day="2026-12-08", team=TEAM_NUMERIC, opponent=OPP_NUMERIC,
            player="p1", game="g1", minutes=30.0, fga=16, fgm=7, fg3a=5,
            fg3m=2, fta=4, ftm=3, ast=1)
        corrupt.update(pts=44, status="played")
        result = result_evidence.classify_result(
            corrupt, scoring_weights=AUDIT_WEIGHTS)
        self.assertEqual(result["resultState"], "corrupt_contradictory")
        self.assertIn("BOX_CONSISTENCY_FAILED", result["reasons"])
        self.assertIn("BOX_POINTS_IDENTITY_FAILED", result["reasons"])
        self.assertEqual(result["boxConsistency"]["reasons"],
                         ["points_identity_failed"])
        self.assertFalse(result["boxConsistency"]["valid"])
        self.assertIsNone(result["scoring"]["authoritativeFpts"])

        week = 8
        week_start = date(2026, 12, 7)
        game, teams = _scheduled_game("g1", day="2026-12-08", week=week)
        schedule = _schedule([game], teams=teams,
                             week_starts={week: week_start})
        classification = game_sets.classify_weekly_games(
            ["g1"], schedule=schedule,
            final_rows={("g1", "p1"): corrupt},
            player_id="p1", week=week, team_numeric=TEAM_NUMERIC,
            team_abbr="DEN",
            issue_time=week_start.isoformat() + "T00:00:00+00:00",
            weights=AUDIT_WEIGHTS, source="explicit")
        self.assertEqual(classification["exclusionReason"],
                         "ambiguous_eligibility")
        self.assertFalse(classification["coverage"]["weeklyEventUsable"])


class HelperAndSeedTest(unittest.TestCase):
    def test_predeclared_seed_case_identity_and_block_helpers(self):
        seed = fr.case_seed("L", "10", "g1", "2026-12-08T00:00:00+00:00", "sv")
        expected = int(hashlib.sha256(
            b"part1-task1-seed:L:10:g1:2026-12-08T00:00:00+00:00:sv"
        ).hexdigest()[:16], 16)
        self.assertEqual(seed, expected)
        week = fr.week_seed("L", "10", 8, "sv")
        expected_week = int(hashlib.sha256(
            b"part1-task1-week:L:10:8:sv").hexdigest()[:16], 16)
        self.assertEqual(week, expected_week)
        self.assertEqual(
            fr.case_selection_digest("10", "g1", "2026-12-08T00:00:00+00:00"),
            hashlib.sha256(
                b"part1-task1-case:10:g1:2026-12-08T00:00:00+00:00").hexdigest())
        self.assertEqual(
            fr.player_game_case_id("10", "g1", "2026-12-08",
                                   "2026-12-08T00:00:00+00:00", "sv"),
            "pg:10:g1:2026-12-08:2026-12-08T00:00:00+00:00:sv")
        self.assertEqual(
            fr.weekly_case_id("10", 8, "2026-12-07T00:00:00+00:00", "sv"),
            "wk:10:8:2026-12-07T00:00:00+00:00:sv")
        self.assertEqual(fr.evidence_block_for_date("2026-09-30"),
                         "burn_in_training")
        self.assertEqual(fr.evidence_block_for_date("2026-10-01"), "development")
        self.assertEqual(fr.evidence_block_for_date("2026-11-30"), "development")
        self.assertEqual(fr.evidence_block_for_date("2026-12-01"),
                         "retrospective_not_untouched")
        self.assertEqual(fr.evidence_block_for_date("2026-12-15"),
                         "retrospective_not_untouched")
        self.assertEqual(fr.evidence_block_for_date("2026-12-16"),
                         "primary_untouched_holdout")
        self.assertEqual(
            fr.evidence_block_for_range(["2026-11-30", "2026-12-01"]),
            "mixed_blocks")
        self.assertEqual(
            fr.evidence_block_for_range(["2026-12-08", "2026-12-09"]),
            "retrospective_not_untouched")

    def test_seed_hooks_preserve_defaults_and_reject_bool(self):
        player = {"id": "p1", "team": "DEN", "nbaTeamId": TEAM_NUMERIC}
        game = {
            "id": "g-seed", "gameId": "g-seed", "date": "2026-12-08", "week": 8,
            "home": "DEN", "away": "LAL",
            "tipoff": "2026-12-08T23:00:00+00:00",
        }
        rows = []
        for index in range(12):
            rows.append(make_row(
                index, day=(date(2026, 9, 1) + timedelta(days=index)).isoformat(),
                minutes=22 + (index % 5) * 3, team=TEAM_NUMERIC,
                opponent=OPP_NUMERIC, game=f"seed-var-{index}", player="p1",
                fga=10 + (index % 6), fgm=4 + (index % 4),
                fg3a=3 + (index % 3), fg3m=1 + (index % 2),
                fta=2 + (index % 3), ftm=1 + (index % 3),
                ast=2 + (index % 4), oreb=1, dreb=3 + (index % 3),
                stl=index % 2, blk=(index + 1) % 2, tov=1 + (index % 3), pf=2))
        hmm_params = form.fit_hmm({"p1": rows}, date(2026, 12, 8), {})
        role_priors = form.fit_role_priors({"p1": rows}, date(2026, 12, 8), {})
        self.assertIsNotNone(hmm_params)
        self.assertIsNotNone(role_priors)
        default_seed = int(hashlib.sha256(
            b"p1:quarter-conditional-3").hexdigest()[:16], 16)
        default_forecast = model.forecast(
            player, game, rows, WEIGHTS, None, n=200,
            profile=model.make_profile(rows, TEAM_NUMERIC, date(2026, 12, 8)),
            seed=None)
        explicit_default = model.forecast(
            player, game, rows, WEIGHTS, None, n=200,
            profile=model.make_profile(rows, TEAM_NUMERIC, date(2026, 12, 8)),
            seed=default_seed)
        np.testing.assert_allclose(default_forecast["_draws"],
                                   explicit_default["_draws"])
        explicit_case = model.forecast(
            player, game, rows, WEIGHTS, None, n=200,
            profile=model.make_profile(rows, TEAM_NUMERIC, date(2026, 12, 8)),
            seed=fr.case_seed(LEAGUE, "p1", "g-seed",
                              "2026-12-08T00:00:00+00:00", "sv"))
        self.assertNotEqual(default_forecast["_draws"], explicit_case["_draws"])
        repeated = model.forecast(
            player, game, rows, WEIGHTS, None, n=200,
            profile=model.make_profile(rows, TEAM_NUMERIC, date(2026, 12, 8)),
            seed=fr.case_seed(LEAGUE, "p1", "g-seed",
                              "2026-12-08T00:00:00+00:00", "sv"))
        self.assertEqual(explicit_case["_draws"], repeated["_draws"])
        with self.assertRaises(ValueError):
            model.forecast(player, game, rows, WEIGHTS, None, n=20, seed=True)

        upcoming = [{
            "gameId": "g-seed", "date": "2026-12-08", "week": 8,
            "opponent": "LAL", "tipoff": "2026-12-08T23:00:00+00:00",
            "forecastBasis": "assumes_playing", "availability": None,
            "forecastId": None, "paceFactor": 1.0,
        }]
        as_of = "2026-12-08T00:00:00+00:00"
        form_default, capture_default = form.build_form(
            rows, player, WEIGHTS, upcoming, hmm_params=hmm_params,
            role_priors=role_priors, pace_by_game={}, as_of=as_of,
            cutoff_date="2026-12-08", events=[], scenario_draws=200,
            interval_draws=250, capture_draws=True)
        default_form_seed = form._seed(
            "scenario", "p1", "g-seed", "2026-12-08")
        form_explicit, capture_explicit = form.build_form(
            rows, player, WEIGHTS, upcoming, hmm_params=hmm_params,
            role_priors=role_priors, pace_by_game={}, as_of=as_of,
            cutoff_date="2026-12-08", events=[], scenario_draws=200,
            interval_draws=250, capture_draws=True,
            scenario_seed=default_form_seed)
        for scenario in ("priorRoleBaselineConversion",
                         "currentRoleBaselineConversion"):
            np.testing.assert_allclose(
                capture_default["g-seed"][scenario],
                capture_explicit["g-seed"][scenario])
        case_form_seed = fr.case_seed(
            LEAGUE, "p1", "g-seed", "2026-12-08T00:00:00+00:00", "sv")
        form_case, capture_case = form.build_form(
            rows, player, WEIGHTS, upcoming, hmm_params=hmm_params,
            role_priors=role_priors, pace_by_game={}, as_of=as_of,
            cutoff_date="2026-12-08", events=[], scenario_draws=200,
            interval_draws=250, capture_draws=True,
            scenario_seed=case_form_seed)
        self.assertNotEqual(
            list(capture_default["g-seed"]["priorRoleBaselineConversion"]),
            list(capture_case["g-seed"]["priorRoleBaselineConversion"]))
        self.assertEqual(form_default["stateVersion"], form_case["stateVersion"])
        with self.assertRaises(ValueError):
            form.build_form(rows, player, WEIGHTS, upcoming,
                            hmm_params=hmm_params,
                            role_priors=role_priors, as_of=as_of,
                            cutoff_date="2026-12-08", scenario_seed=True)


class OriginPointInTimeTest(unittest.TestCase):
    def _make_db(self, path):
        db = connect(path)
        # Establish revision history for a played game before origin D.
        initial = make_row(
            0, day="2026-11-01", game="rev-game", player="p1", team=TEAM_NUMERIC,
            opponent=OPP_NUMERIC)
        initial.update(pts=10, ast=1, status="played")
        _save_appearances(db, [initial], "2026-11-01T06:00:00+00:00")
        corrected = copy.deepcopy(initial)
        corrected.update(pts=50, ast=9)
        _save_appearances(db, [corrected], "2026-12-05T06:00:00+00:00")
        # A target-date row and a future row are present in storage.
        target = make_row(1, day="2026-12-01", game="target-game", player="p1",
                          team=TEAM_NUMERIC, opponent=OPP_NUMERIC)
        _save_appearances(db, [target], "2026-12-01T06:00:00+00:00")
        future = make_row(2, day="2026-12-02", game="future-game", player="p1",
                          team=TEAM_NUMERIC, opponent=OPP_NUMERIC)
        _save_appearances(db, [future], "2026-12-02T06:00:00+00:00")
        # Team rows include the target date and a later date in storage; only
        # strictly earlier dates may enter the origin.
        for row in _team_rows(count=6, start=date(2026, 11, 27)):
            db.execute("INSERT OR REPLACE INTO team_games VALUES (?,?,?)",
                       (row["game"], row["team"], pack(row)))
        # Role events, one known before issue and one published after issue.
        for event in (
            {"player": "p1", "type": "bench", "effectiveDate": "2026-11-30",
             "knownFrom": "2026-11-30T12:00:00+00:00", "endDate": None,
             "team": TEAM_NUMERIC, "note": "known"},
            {"player": "p1", "type": "starter", "effectiveDate": "2026-12-01",
             "knownFrom": "2026-12-02T12:00:00+00:00", "endDate": None,
             "team": TEAM_NUMERIC, "note": "future"},
        ):
            db.execute(
                "INSERT OR REPLACE INTO role_events VALUES (?,?,?,?,?)",
                (event["player"], event["effectiveDate"], event["type"],
                 event["knownFrom"], pack(event)))
        db.commit()
        return db

    def test_local_origin_uses_only_evidence_known_strictly_before_target(self):
        with TemporaryDirectory() as tmp:
            db = self._make_db(Path(tmp) / "origin.db")
            try:
                builder = fr.LocalRollingOriginBuilder(
                    db, league=LEAGUE, weights=AUDIT_WEIGHTS, fit_artifacts=False)
                evidence = builder.build_evidence(
                    "2026-12-01", "2026-12-01T00:00:00+00:00")
                p1_rows = evidence["histories"]["p1"]
                self.assertEqual([row["game"] for row in p1_rows], ["rev-game"])
                self.assertEqual(p1_rows[0]["pts"], 10)
                self.assertEqual(p1_rows[0]["ast"], 1)
                self.assertEqual(p1_rows[0]["_known_from"],
                                 "2026-11-01T06:00:00.000000+00:00")
                self.assertEqual(p1_rows[0]["_known_until"],
                                 "2026-12-05T06:00:00.000000+00:00")
                self.assertNotIn("target-game", {r["game"] for r in p1_rows})
                self.assertNotIn("future-game", {r["game"] for r in p1_rows})
                self.assertTrue(all(row["date"] < "2026-12-01"
                                    for row in evidence["teamRows"]))
                self.assertEqual(len(evidence["teamRows"]), 8)
                self.assertNotIn("2026-12-01",
                                 {row["date"] for row in evidence["teamRows"]})
                self.assertNotIn("team-4",
                                 {r["game"] for r in evidence["teamRows"]})
                events = evidence["eventsByPlayer"].get("p1", [])
                self.assertEqual([event["note"] for event in events], ["known"])
                self.assertEqual(evidence["provenance"]["cutoffs"][
                    "calibrationFitThrough"], "2026-11-30")
                self.assertEqual(evidence["provenance"]["cutoffs"][
                    "appearanceRevisionsActiveAt"], "2026-12-01T00:00:00+00:00")
                built = builder.build("2026-12-01",
                                      "2026-12-01T00:00:00+00:00")
                self.assertTrue(built["artifactsFitted"])
                self.assertIn("ARTIFACT_FITTING_DISABLED", built["artifactReasons"])
                self.assertIsNone(built["hmm"])
                self.assertIsNone(built["calibration"])
            finally:
                db.close()

    def test_origin_artifact_fits_use_strict_pre_origin_cutoffs(self):
        origin = _origin(hmm=None, priors=None, target_date="2026-12-08")
        origin["artifactsFitted"] = False
        origin.pop("hmm", None)
        origin.pop("rolePriors", None)
        origin.pop("closingFit", None)
        origin.pop("calibration", None)
        calls = {}

        def as_date(value):
            return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])

        def fake_hmm(histories, day, pace):
            calls["hmm"] = as_date(day)
            return {"version": "h", "through": as_date(day).isoformat()}

        def fake_priors(histories, day, pace):
            calls["priors"] = as_date(day)
            return {"version": "p", "through": as_date(day).isoformat()}

        def fake_closing(histories, team_history, day):
            calls["closing"] = as_date(day)
            return None

        def fake_calibration(histories, team_history, weights, through, **kwargs):
            calls["calibration"] = through
            calls["calibration_fit_information_cutoff"] = kwargs.get(
                "fit_information_cutoff")
            return {"modelVersion": "cal", "through": through, "method": "test"}

        with mock.patch.object(form, "fit_hmm", side_effect=fake_hmm), \
                mock.patch.object(form, "fit_role_priors", side_effect=fake_priors), \
                mock.patch.object(closing_model, "fit_close_model",
                                  side_effect=fake_closing), \
                mock.patch.object(calibration, "fit_release",
                                  side_effect=fake_calibration):
            fr.fit_origin_artifacts(origin, AUDIT_WEIGHTS)
        self.assertEqual(calls["hmm"], date(2026, 12, 8))
        self.assertEqual(calls["priors"], date(2026, 12, 8))
        self.assertEqual(calls["closing"], date(2026, 12, 8))
        self.assertEqual(calls["calibration"], "2026-12-07")
        self.assertEqual(calls["calibration_fit_information_cutoff"],
                         "2026-12-08T00:00:00+00:00")
        self.assertEqual(origin["calibrationThrough"], "2026-12-07")
        self.assertIn("CLOSING_HISTORY_INSUFFICIENT_OR_UNAVAILABLE",
                      origin["artifactReasons"])
        self.assertEqual(origin["provenance"]["hmmThrough"], "2026-12-08")

        # A failing HMM fit is recorded rather than substituted.
        origin2 = _origin(hmm=None, priors=None, target_date="2026-12-08")
        origin2["artifactsFitted"] = False
        for key in ("hmm", "rolePriors", "closingFit", "calibration"):
            origin2.pop(key, None)
        with mock.patch.object(form, "fit_hmm", side_effect=ValueError("thin")), \
                mock.patch.object(form, "fit_role_priors",
                                  side_effect=ValueError("thin")), \
                mock.patch.object(closing_model, "fit_close_model",
                                  return_value=None), \
                mock.patch.object(calibration, "fit_release", return_value=None):
            fr.fit_origin_artifacts(origin2, AUDIT_WEIGHTS)
        self.assertIsNone(origin2["hmm"])
        self.assertIn("ROLE_HMM_UNAVAILABLE:ValueError", origin2["artifactReasons"])
        self.assertIn("ROLE_PRIORS_UNAVAILABLE:ValueError", origin2["artifactReasons"])


class ProductionAndFormArmsTest(unittest.TestCase):
    def test_game_case_matches_production_path_with_bonus_scoring_and_form_arms(self):
        artifacts = _artifacts()
        origin = _origin()
        target_date = "2026-12-08"
        game_id = "0022600801"
        scheduled, teams = _scheduled_game(game_id, day=target_date)
        schedule = _schedule([scheduled], teams=teams)
        target_row = make_row(
            0, day=target_date, team=TEAM_NUMERIC, opponent=OPP_NUMERIC,
            player="p1", game=game_id, minutes=34, fga=22, fgm=11, fg3a=8,
            fg3m=5, fta=8, ftm=7, oreb=2, dreb=8, ast=10, stl=1, blk=1, tov=2)
        actual = model.score(target_row, WEIGHTS)
        # Bonus scoring applies: 50+ points, double-double and triple-double.
        base_score = model.score(target_row, {"pts": 0.5})
        self.assertGreater(actual, base_score)
        self.assertIn("bonus_pt_50p", WEIGHTS)
        case, reason = fr.build_game_case(
            target_row=target_row, actual=actual, origin=origin,
            schedule=schedule, weights=WEIGHTS, league=LEAGUE,
            scoring_version="sv")
        self.assertIsNone(reason)
        self.assertEqual(case["caseId"],
                         fr.player_game_case_id("p1", game_id, target_date,
                                                target_date + "T00:00:00+00:00",
                                                "sv"))
        self.assertEqual(case["actualFpts"], actual)
        self.assertEqual(case["evidenceBlock"], "retrospective_not_untouched")
        production = case["arms"]["deployedProduction"]
        self.assertTrue(production["available"])
        self.assertEqual(len(production["draws"]), 200)
        self.assertEqual(production["forecastBasis"], "assumes_playing")
        self.assertEqual(production["drawsRequested"], 200)
        self.assertEqual(case["seed"], fr.case_seed(
            LEAGUE, "p1", game_id, target_date + "T00:00:00+00:00", "sv"))
        self.assertFalse(production["historicalStatusConditioning"])
        self.assertFalse(production["teammateContextAvailable"])
        self.assertFalse(case["provenance"]["statusConditioning"] == "injected")

        # Rebuild the normal refresh forecast path directly and compare draws.
        rows = fr._filtered_rows(origin, "p1", target_date)
        player = {"id": "p1", "team": "DEN", "nbaTeamId": TEAM_NUMERIC,
                  "playerId": "p1"}
        game = {
            "id": game_id, "gameId": game_id, "week": 8, "date": target_date,
            "home": "DEN", "away": "LAL",
            "tipoff": scheduled["tipoff"], "home_numeric": TEAM_NUMERIC,
            "away_numeric": OPP_NUMERIC,
            "weekAssignmentSource": scheduled["weekAssignmentSource"],
            "weekAssignmentVerified": False,
        }
        role_context = form.role_forecast_context(
            rows, player, as_of=target_date + "T00:00:00+00:00",
            hmm_params=artifacts["hmm"], cutoff_date=target_date,
            target_date=target_date, pace_by_game=origin["paceByGame"], events=[])
        profile = model.make_profile(
            rows, player["nbaTeamId"], date.fromisoformat(target_date),
            role_context=role_context)
        matchup = origin["teamHistory"].context(
            player["nbaTeamId"], OPP_NUMERIC, target_date)
        direct = model.forecast(
            player, game, rows, WEIGHTS, None, n=200, profile=profile,
            matchup=matchup, calibration=None, role_context=role_context,
            closing_probability=None, seed=case["seed"])
        np.testing.assert_allclose(production["draws"], direct["_draws"])
        self.assertEqual(production["closingReason"], "CLOSING_HISTORY_UNAVAILABLE")
        self.assertIsNone(production["closingProbability"])

        # The three form arms are present on the same case/seed; gated
        # updated efficiency is unavailable rather than fabricated.
        prior = case["arms"]["formPriorRole"]
        current = case["arms"]["formCurrentRole"]
        updated = case["arms"]["formUpdatedEfficiency"]
        self.assertTrue(prior["available"])
        self.assertTrue(current["available"])
        self.assertEqual(len(prior["draws"]), 200)
        self.assertEqual(len(current["draws"]), 200)
        self.assertEqual(prior["seed"], case["seed"])
        self.assertEqual(current["seed"], case["seed"])
        self.assertFalse(updated["available"])
        self.assertEqual(updated["reason"], "UPDATED_EFFICIENCY_GATE_WITHHELD")
        self.assertNotIn("draws", updated)
        self.assertFalse(case["updatedEfficiencyGate"]["included"])

        # Same origin/inputs/seed -> byte-identical draws; target outcome does
        # not enter any forecast input.
        repeated, _ = fr.build_game_case(
            target_row=target_row, actual=actual + 10.0, origin=origin,
            schedule=schedule, weights=WEIGHTS, league=LEAGUE,
            scoring_version="sv")
        for arm in ("deployedProduction", "formPriorRole", "formCurrentRole"):
            np.testing.assert_allclose(
                case["arms"][arm]["draws"], repeated["arms"][arm]["draws"])

    def test_doubtful_and_out_use_zero_rule_across_arms(self):
        _artifacts()
        origin = _origin()
        target_date = "2026-12-08"
        game_id = "0022600802"
        scheduled, teams = _scheduled_game(game_id, day=target_date)
        schedule = _schedule([scheduled], teams=teams)
        target_row = make_row(0, day=target_date, team=TEAM_NUMERIC,
                              opponent=OPP_NUMERIC, player="p1", game=game_id)
        actual = model.score(target_row, WEIGHTS)
        for status in ("Doubtful", "Out"):
            case, reason = fr.build_game_case(
                target_row=target_row, actual=actual, origin=origin,
                schedule=schedule, weights=WEIGHTS, league=LEAGUE,
                scoring_version="sv", injury={"status": status})
            self.assertIsNone(reason)
            production = case["arms"]["deployedProduction"]
            self.assertTrue(production["available"])
            self.assertEqual(production["forecastBasis"], "official_status_zero")
            self.assertTrue(np.all(production["draws"] == 0))
            self.assertTrue(production["availability"]["status"] == status)
            for arm in ("formPriorRole", "formCurrentRole"):
                entry = case["arms"][arm]
                self.assertTrue(entry["available"])
                self.assertTrue(np.all(entry["draws"] == 0))
            self.assertFalse(case["arms"]["formUpdatedEfficiency"]["available"])
            metrics = fr.arm_draw_metrics(
                production["draws"], actual, [22.0, 10.0])
            self.assertEqual(metrics["predictedBeatByThreshold"]["22.0"], 0.0)
            self.assertEqual(metrics["referenceBrier"],
                             (0.0 - (1.0 if actual > 22.0 else 0.0)) ** 2)
            self.assertFalse(case["origin"]["historicalStatusConditioningAvailable"])
            self.assertEqual(case["provenance"]["statusConditioning"], "injected")

    def test_missing_role_artifacts_report_form_unavailable_without_pairing(self):
        origin = _origin(hmm=None, priors=None)
        target_date = "2026-12-08"
        game_id = "0022600803"
        scheduled, teams = _scheduled_game(game_id, day=target_date)
        schedule = _schedule([scheduled], teams=teams)
        target_row = make_row(0, day=target_date, team=TEAM_NUMERIC,
                              opponent=OPP_NUMERIC, player="p1", game=game_id)
        actual = model.score(target_row, WEIGHTS)
        case, reason = fr.build_game_case(
            target_row=target_row, actual=actual, origin=origin,
            schedule=schedule, weights=WEIGHTS, league=LEAGUE,
            scoring_version="sv")
        self.assertIsNone(reason)
        self.assertTrue(case["arms"]["deployedProduction"]["available"])
        for arm in fr.FORM_ARMS:
            self.assertFalse(case["arms"][arm]["available"])
            self.assertEqual(case["arms"][arm]["reason"], "ROLE_HMM_UNAVAILABLE")
        summary = fr.aggregate_case_set([case], [22.0])
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["arms"]["deployedProduction"]["n"], 1)
        self.assertEqual(summary["arms"]["formPriorRole"]["n"], 0)
        self.assertEqual(summary["arms"]["formPriorRole"]["unavailable"], 1)
        comparison = summary["comparisons"]["deployedProduction->formPriorRole"]
        self.assertEqual(comparison["n"], 0)
        self.assertEqual(comparison["unmatched"]["eligibleCases"], 1)
        self.assertEqual(comparison["unmatched"]["baselineUnavailable"], 0)
        self.assertEqual(comparison["unmatched"]["candidateUnavailable"], 1)
        self.assertEqual(comparison["unmatched"]["candidateReasons"],
                         {"ROLE_HMM_UNAVAILABLE": 1})

    def test_game_case_excludes_missing_schedule_and_post_tip_issue(self):
        origin = _origin()
        target_date = "2026-12-08"
        game_id = "0022600804"
        target_row = make_row(0, day=target_date, team=TEAM_NUMERIC,
                              opponent=OPP_NUMERIC, player="p1", game=game_id)
        actual = model.score(target_row, WEIGHTS)
        unavailable_schedule = _schedule([], teams={}, available=False)
        case, reason = fr.build_game_case(
            target_row=target_row, actual=actual, origin=origin,
            schedule=unavailable_schedule, weights=WEIGHTS, league=LEAGUE,
            scoring_version="sv")
        self.assertIsNone(case)
        self.assertEqual(reason, "SCHEDULE_METADATA_UNAVAILABLE")
        late, teams = _scheduled_game(
            game_id, day=target_date, tipoff="2026-12-08T00:00:00+00:00")
        late_schedule = _schedule([late], teams=teams)
        case, reason = fr.build_game_case(
            target_row=target_row, actual=actual, origin=origin,
            schedule=late_schedule, weights=WEIGHTS, league=LEAGUE,
            scoring_version="sv")
        self.assertIsNone(case)
        self.assertEqual(reason, "forecast_issue_at_or_after_tipoff")
        wrong_team, teams = _scheduled_game(game_id, day=target_date)
        wrong_team = {**wrong_team, "home": "OTHER", "away": "OTHER2"}
        case, reason = fr.build_game_case(
            target_row=target_row, actual=actual, origin=origin,
            schedule=_schedule([wrong_team], teams=teams,
                               known_from="2026-09-01T00:00:00+00:00"),
            weights=WEIGHTS, league=LEAGUE, scoring_version="sv")
        self.assertIsNone(case)
        self.assertEqual(reason, "SCHEDULE_TEAM_MISMATCH")

    def test_production_arm_uses_closing_scenarios_when_closing_history_exists(self):
        histories = defaultdict(list)
        team_rows = []
        for index in range(60):
            day = (date(2026, 1, 1) + timedelta(days=index)).isoformat()
            close = index % 2 == 0
            row = make_row(
                index, day=day, game=f"closing-{index}", player="p1",
                team=TEAM_NUMERIC, opponent=OPP_NUMERIC)
            row["closing"] = {
                "version": closing_model.CLOSING_VERSION,
                "featureVersion": closing_model.CLOSING_FEATURE_VERSION,
                "reconciled": True,
                "close": close, "overtime": index % 9 == 0,
                "minutes": 4.0 if close else 1.0, "fga": 3 if close else 0,
                "fta": 1 if close else 0, "pts": 5 if close else 0,
                "branch": "close" if close else "lopsided",
            }
            histories["p1"].append(row)
            strength = 0.0 if close else 8.0
            team_rows.extend([
                {"game": f"closing-{index}", "date": day, "team": TEAM_NUMERIC,
                 "off_rating": 114 + strength, "def_rating": 108 + strength,
                 "pace": 100, "opp_tov_per100": 14, "opp_misses_per100": 32,
                 "opp_fta_per100": 22},
                {"game": f"closing-{index}", "date": day, "team": OPP_NUMERIC,
                 "off_rating": 114, "def_rating": 108, "pace": 100,
                 "opp_tov_per100": 14, "opp_misses_per100": 32,
                 "opp_fta_per100": 22},
            ])
        cutoff = date(2026, 3, 10)
        team_history = TeamHistory(team_rows)
        closing_fit = closing_model.fit_close_model(histories, team_history, cutoff)
        self.assertIsNotNone(closing_fit)
        origin = {
            "source": "test_origin", "originSource": "test_origin_builder",
            "targetDate": cutoff.isoformat(), "cutoffDate": cutoff.isoformat(),
            "issueTime": cutoff.isoformat() + "T00:00:00+00:00",
            "histories": histories, "teamRows": team_rows,
            "teamHistory": team_history, "paceByGame": {},
            "eventsByPlayer": {}, "injuries": {}, "hmm": None,
            "rolePriors": None, "closingFit": closing_fit, "calibration": None,
            "calibrationThrough": None, "artifactReasons": [],
            "artifactsFitted": True,
            "provenance": {"source": "test_origin"},
        }
        game_id = "0022600999"
        player = {"id": "p1", "team": "DEN", "nbaTeamId": TEAM_NUMERIC}
        game = {
            "id": game_id, "gameId": game_id, "date": cutoff.isoformat(),
            "week": 8, "home": "DEN", "away": "LAL",
            "tipoff": cutoff.isoformat() + "T23:00:00+00:00",
            "home_numeric": TEAM_NUMERIC, "away_numeric": OPP_NUMERIC,
        }
        entry = fr._run_production_arm(
            origin=origin, player=player, game=game, rows=histories["p1"],
            weights=WEIGHTS, injury=None,
            issue_time=cutoff.isoformat() + "T00:00:00+00:00",
            target_date=cutoff.isoformat(), scoring_version="sv",
            league=LEAGUE, seed=42, home_numeric=TEAM_NUMERIC,
            away_numeric=OPP_NUMERIC)
        self.assertTrue(entry["available"])
        self.assertIsNotNone(entry["closingProbability"])
        self.assertTrue(entry["closingScenarios"]["available"])
        self.assertTrue(entry["closingScenarios"]["appliedToProjection"])
        self.assertNotIn("closingReason", entry)


class WeeklyEventTest(unittest.TestCase):
    def _fake_weekly_arms(self, draws_by_index):
        def fake_arms(*, origin, player, games, rows, weights, issue_time,
                      week_start_text, week, league, scoring_version):
            result = {}
            for index, game in enumerate(games):
                base = draws_by_index(index, game["gameId"])
                result[game["gameId"]] = {
                    arm: {
                        "available": True, "source": "fake_per_game",
                        "draws": np.asarray(base, dtype=float),
                    }
                    for arm in fr.ARMS
                }
            return result
        return fake_arms

    def test_weekly_build_strict_event_paths_dnp_pending_and_ambiguity(self):
        week = 8
        week_start = date(2026, 12, 7)
        g1, g2 = "0022600801", "0022600802"
        game1, teams = _scheduled_game(g1, day="2026-12-08", week=week)
        game2, _ = _scheduled_game(g2, day="2026-12-09", week=week)
        schedule = _schedule([game1, game2], teams=teams,
                             week_starts={week: week_start})
        origin = _origin(histories={"p1": []}, target_date=week_start.isoformat())
        final_rows = {}
        # 22.0 versus 22.01 strict outcome on a single-game weekly event.
        tie_row = _appearance_row(g1, "2026-12-08", pts=44, ast=0)
        win_row = _appearance_row(g2, "2026-12-09", pts=44, ast=1)
        final_rows[(g1, "p1")] = tie_row
        final_rows[(g2, "p1")] = win_row
        draws = np.concatenate([np.full(100, 21.0), np.full(100, 23.0)])
        with mock.patch.object(fr, "_weekly_case_arms",
                               side_effect=self._fake_weekly_arms(
                                   lambda _i, _g: draws)):
            case, reason = fr.build_weekly_case(
                origin=origin, schedule=schedule, final_rows=final_rows,
                weights=AUDIT_WEIGHTS, player_id="p1",
                team_numeric=TEAM_NUMERIC, week=week, week_start=week_start,
                selected_game_ids=[g1, g2], league=LEAGUE,
                scoring_version="sv")
        self.assertIsNone(reason)
        self.assertEqual(case["caseType"], "weekly_event")
        self.assertEqual(case["selectedGames"], 2)
        self.assertEqual(case["actualMaxFpts"], 22.01)
        self.assertEqual(case["actualFpts"], 22.01)
        self.assertEqual(case["weekSeed"], fr.week_seed(LEAGUE, "p1", week, "sv"))
        self.assertEqual(case["evidenceBlock"], "retrospective_not_untouched")
        self.assertIn("weekly.simulate_weekly_paths", case["arms"][
            "deployedProduction"]["source"])
        arm = case["arms"]["deployedProduction"]
        self.assertIsNone(arm["draws"])
        self.assertIn("maxDistribution", arm)
        self.assertEqual(arm["pathDraws"], 0)
        self.assertEqual(arm["pathModelVersion"], weekly.INDEPENDENT_PATH_VERSION)
        self.assertFalse(arm["singleGame"])
        self.assertEqual(case["provenance"]["pathDraws"], 0)
        self.assertEqual(case["provenance"]["pathModel"], "independent")
        self.assertEqual(case["provenance"]["pathModelVersion"],
                         weekly.INDEPENDENT_PATH_VERSION)
        metrics = fr.arm_draw_metrics(
            arm["maxDistribution"], case["actualMaxFpts"], [22.0])
        self.assertEqual(metrics["realizedBeatByThreshold"]["22.0"], 1.0)
        self.assertAlmostEqual(metrics["predictedBeatByThreshold"]["22.0"], 0.75)
        self.assertEqual(metrics["probabilityMethod"], "exact_empirical_cdf")
        # Single-game selected event inherits the 200 conditional draws.
        single_rows = {(g1, "p1"): tie_row}
        with mock.patch.object(fr, "_weekly_case_arms",
                               side_effect=self._fake_weekly_arms(
                                   lambda _i, _g: draws)):
            single_case, reason = fr.build_weekly_case(
                origin=origin, schedule=schedule, final_rows=single_rows,
                weights=AUDIT_WEIGHTS, player_id="p1",
                team_numeric=TEAM_NUMERIC, week=week, week_start=week_start,
                selected_game_ids=[g1], league=LEAGUE, scoring_version="sv")
        self.assertIsNone(reason)
        self.assertEqual(single_case["selectedGames"], 1)
        self.assertEqual(single_case["actualMaxFpts"], 22.0)
        self.assertEqual(len(single_case["arms"]["deployedProduction"]["draws"]), 200)
        self.assertTrue(single_case["arms"]["deployedProduction"]["singleGame"])
        tie_metrics = fr.arm_draw_metrics(
            single_case["arms"]["deployedProduction"]["draws"], 22.0, [22.0])
        self.assertEqual(tie_metrics["realizedBeatByThreshold"]["22.0"], 0.0)
        self.assertEqual(tie_metrics["predictedBeatByThreshold"]["22.0"], 0.5)

        # Missing final -> pending_final; ambiguous -> ambiguous_eligibility;
        # selected DNP -> selected_dnp_unverifiable.  Fixed pregame forecast
        # arms are built before outcome attachment on every scheduled set.
        with mock.patch.object(
                fr, "_weekly_case_arms",
                side_effect=self._fake_weekly_arms(
                    lambda _i, _g: draws)):
            case, reason = fr.build_weekly_case(
                origin=origin, schedule=schedule, final_rows={(g1, "p1"): tie_row},
                weights=AUDIT_WEIGHTS, player_id="p1",
                team_numeric=TEAM_NUMERIC, week=week, week_start=week_start,
                selected_game_ids=[g1, g2], league=LEAGUE, scoring_version="sv")
            self.assertIsNone(case)
            self.assertEqual(reason, "pending_final")
            ambiguous = _appearance_row(g2, "2026-12-09", status="unknown")
            case, reason = fr.build_weekly_case(
                origin=origin, schedule=schedule,
                final_rows={(g1, "p1"): tie_row, (g2, "p1"): ambiguous},
                weights=AUDIT_WEIGHTS, player_id="p1",
                team_numeric=TEAM_NUMERIC, week=week, week_start=week_start,
                selected_game_ids=[g1, g2], league=LEAGUE, scoring_version="sv")
            self.assertIsNone(case)
            self.assertEqual(reason, "ambiguous_eligibility")
            dnp = _appearance_row(g2, "2026-12-09", status="dnp")
            case, reason = fr.build_weekly_case(
                origin=origin, schedule=schedule,
                final_rows={(g1, "p1"): tie_row, (g2, "p1"): dnp},
                weights=AUDIT_WEIGHTS, player_id="p1",
                team_numeric=TEAM_NUMERIC, week=week, week_start=week_start,
                selected_game_ids=[g1, g2], league=LEAGUE, scoring_version="sv")
            self.assertIsNone(case)
            self.assertEqual(reason, "selected_dnp_unverifiable")
            moved = _appearance_row(g2, "2026-12-15", pts=44, ast=1)
            case, reason = fr.build_weekly_case(
                origin=origin, schedule=schedule,
                final_rows={(g1, "p1"): tie_row, (g2, "p1"): moved},
                weights=AUDIT_WEIGHTS, player_id="p1",
                team_numeric=TEAM_NUMERIC, week=week, week_start=week_start,
                selected_game_ids=[g1, g2], league=LEAGUE, scoring_version="sv")
            self.assertIsNone(case)
            self.assertEqual(reason, "reschedule_pending_verification")
            changed_team = _appearance_row(
                g2, "2026-12-09", team="OTHER", pts=44, ast=1)
            case, reason = fr.build_weekly_case(
                origin=origin, schedule=schedule,
                final_rows={(g1, "p1"): tie_row, (g2, "p1"): changed_team},
                weights=AUDIT_WEIGHTS, player_id="p1",
                team_numeric=TEAM_NUMERIC, week=week, week_start=week_start,
                selected_game_ids=[g1, g2], league=LEAGUE, scoring_version="sv")
            self.assertIsNone(case)
            self.assertEqual(reason, "team_changed_or_roster_unavailable")

    def test_weekly_arm_path_validation_single_vs_multi_and_determinism(self):
        draws_a = np.linspace(5.0, 35.0, 200)
        draws_b = np.linspace(8.0, 38.0, 200)
        per_game = {
            "g1": {arm: {"available": True, "source": "fake", "draws": draws_a}
                   for arm in fr.ARMS},
            "g2": {arm: {"available": True, "source": "fake", "draws": draws_b}
                   for arm in fr.ARMS},
        }
        seed = fr.week_seed(LEAGUE, "p1", 8, "sv")
        single = fr._build_weekly_arm_paths(
            arm="deployedProduction", per_game_arms=per_game,
            selected_game_ids=["g1"], week=8, week_seed_value=seed)
        self.assertTrue(single["available"])
        self.assertTrue(single["singleGame"])
        self.assertEqual(len(single["draws"]), 200)
        np.testing.assert_allclose(single["draws"], draws_a)
        multi = fr._build_weekly_arm_paths(
            arm="deployedProduction", per_game_arms=per_game,
            selected_game_ids=["g1", "g2"], week=8, week_seed_value=seed)
        multi_again = fr._build_weekly_arm_paths(
            arm="deployedProduction", per_game_arms=per_game,
            selected_game_ids=["g1", "g2"], week=8, week_seed_value=seed)
        other_seed = fr._build_weekly_arm_paths(
            arm="deployedProduction", per_game_arms=per_game,
            selected_game_ids=["g1", "g2"], week=8, week_seed_value=seed + 1)
        self.assertTrue(multi["available"])
        self.assertEqual(multi["pathDraws"], 0)
        self.assertIsNone(multi["draws"])
        distribution = multi["maxDistribution"]
        support = np.asarray(distribution["support"], dtype=float)
        self.assertTrue(np.all(support >= draws_a.min()))
        self.assertTrue(np.all(support <= max(draws_a.max(), draws_b.max())))
        self.assertEqual(multi["pathModelVersion"], weekly.INDEPENDENT_PATH_VERSION)
        self.assertEqual(multi["probabilityMethod"], "exact_empirical_cdf")
        self.assertEqual(multi["weeklyBestQuantileConvention"],
                         weekly.INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION)
        np.testing.assert_allclose(distribution["cdf"],
                                   multi_again["maxDistribution"]["cdf"])
        np.testing.assert_allclose(distribution["support"],
                                   other_seed["maxDistribution"]["support"])
        self.assertAlmostEqual(multi["pBeats"], other_seed["pBeats"])
        self.assertEqual(multi["perGameDraws"], {"g1": 200, "g2": 200})
        broken = copy.deepcopy(per_game)
        broken["g2"]["deployedProduction"] = {
            "available": False, "reason": "CLOSING_HISTORY_UNAVAILABLE"}
        failed = fr._build_weekly_arm_paths(
            arm="deployedProduction", per_game_arms=broken,
            selected_game_ids=["g1", "g2"], week=8, week_seed_value=seed)
        self.assertFalse(failed["available"])
        self.assertEqual(failed["failedGameId"], "g2")
        self.assertEqual(failed["perGameReason"], "CLOSING_HISTORY_UNAVAILABLE")
        self.assertIn("deployedProduction:g2:CLOSING_HISTORY_UNAVAILABLE",
                      failed["reason"])


class MetricsBootstrapGateTest(unittest.TestCase):
    def test_crps_metrics_strict_tie_and_interval_semantics(self):
        values = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(fr.crps(values, 2.0), 2.0 / 9.0, places=12)
        self.assertIsNone(fr.crps([], 2.0))
        draws = np.array([10.0, 22.0, 22.0, 30.0])
        metrics = fr.arm_draw_metrics(
            draws, 22.0, [10.0, 22.0, 25.0])
        self.assertEqual(metrics["predictedBeatByThreshold"]["10.0"], 0.75)
        self.assertEqual(metrics["predictedBeatByThreshold"]["22.0"], 0.25)
        self.assertEqual(metrics["realizedBeatByThreshold"]["10.0"], 1.0)
        self.assertEqual(metrics["realizedBeatByThreshold"]["22.0"], 0.0)
        self.assertEqual(metrics["referenceBrier"], (0.25 - 0.0) ** 2)
        win_metrics = fr.arm_draw_metrics(
            draws, 22.01, [22.0])
        self.assertEqual(win_metrics["realizedBeatByThreshold"]["22.0"], 1.0)
        self.assertEqual(win_metrics["referenceRealizedBeatRate"], 1.0)
        # Interval bounds are inclusive; width and coverage are reported together.
        bounded = fr.arm_draw_metrics(np.arange(0.0, 100.0), 25.0, [22.0])
        self.assertEqual(bounded["coverage50"], 1.0)
        self.assertEqual(bounded["coverage80"], 1.0)
        self.assertGreater(bounded["width50"], 0.0)
        self.assertGreater(bounded["width80"], bounded["width50"])
        self.assertIsNone(fr.arm_draw_metrics([1.0, float("nan")], 1.0, [22.0]))

    def test_pair_bootstrap_and_aggregate_unmatched_accounting(self):
        bootstrap = fr.pair_bootstrap(
            [1.0, 2.0, 3.0, 4.0], ["week:7", "week:7", "week:8", "week:8"],
            resamples=500, seed=20261219)
        repeat = fr.pair_bootstrap(
            [1.0, 2.0, 3.0, 4.0], ["week:7", "week:7", "week:8", "week:8"],
            resamples=500, seed=20261219)
        self.assertTrue(bootstrap["available"])
        self.assertEqual(bootstrap, repeat)
        self.assertEqual(bootstrap["availableBlocks"], ["week:7", "week:8"])
        self.assertLessEqual(bootstrap["lower"], bootstrap["blockMeanPoint"])
        self.assertGreaterEqual(bootstrap["upper"], bootstrap["blockMeanPoint"])
        one_block = fr.pair_bootstrap([1.0, 2.0], ["week:7", "week:7"])
        self.assertFalse(one_block["available"])
        self.assertEqual(one_block["reason"], "FEWER_THAN_TWO_NONEMPTY_BLOCKS")
        empty = fr.pair_bootstrap([], [])
        self.assertEqual(empty["reason"], "NO_NONEMPTY_BLOCKS")

        def case(case_id, *, week="week:7", player="p1", arm_draws,
                 selected_games=None):
            entry = {
                "caseId": case_id, "playerId": player, "gameId": "g-" + case_id,
                "week": week, "date": "2026-12-08", "actualFpts": 22.0,
                "selectedGames": 2 if selected_games is None else selected_games,
                "arms": {},
            }
            for arm in fr.ARMS:
                draws = arm_draws.get(arm)
                if draws is None:
                    entry["arms"][arm] = {
                        "available": False, "reason": f"{arm}_WITHHELD"}
                else:
                    entry["arms"][arm] = {
                        "available": True, "draws": np.asarray(draws, dtype=float)}
            return entry

        good = np.array([21.0, 23.0])
        bad = np.array([10.0, 30.0])
        cases = [
            case("c1", week="week:7", player="p1",
                 arm_draws={"deployedProduction": bad, "formPriorRole": good,
                            "formCurrentRole": good, "formUpdatedEfficiency": good}),
            case("c2", week="week:8", player="p2",
                 arm_draws={"deployedProduction": bad, "formPriorRole": good,
                            "formCurrentRole": good, "formUpdatedEfficiency": good}),
            case("c2", week="week:8", player="p2",
                 arm_draws={"deployedProduction": bad, "formPriorRole": good,
                            "formCurrentRole": good, "formUpdatedEfficiency": good}),
            case("c3", week="week:8", player="p3",
                 arm_draws={"deployedProduction": good, "formPriorRole": None,
                            "formCurrentRole": good, "formUpdatedEfficiency": None}),
            case("c4", week="week:8", player="p4",
                 arm_draws={"deployedProduction": good,
                            "formPriorRole": [21.0, 23.0, 24.0],
                            "formCurrentRole": good,
                            "formUpdatedEfficiency": good}),
            case("c5", week="week:8", player="p5", selected_games=1,
                 arm_draws={"deployedProduction": bad, "formPriorRole": good,
                            "formCurrentRole": good, "formUpdatedEfficiency": good}),
            case("c6", week="week:8", player="p6", selected_games=2,
                 arm_draws={"deployedProduction": bad, "formPriorRole": good,
                            "formCurrentRole": good, "formUpdatedEfficiency": good}),
        ]
        summary = fr.aggregate_case_set(cases, [22.0])
        self.assertEqual(summary["n"], 6)
        self.assertEqual(summary["duplicateCasesIgnored"], 1)
        self.assertEqual(summary["arms"]["deployedProduction"]["n"], 6)
        self.assertEqual(summary["arms"]["formPriorRole"]["n"], 5)
        self.assertEqual(summary["arms"]["formPriorRole"]["unavailable"], 1)
        self.assertEqual(summary["arms"]["formPriorRole"]["unavailableReasons"],
                         {"formPriorRole_WITHHELD": 1})
        comparison = summary["comparisons"]["deployedProduction->formPriorRole"]
        # c4 draw-count mismatch; c3 withheld; c1/c2/c5/c6 matched.
        self.assertEqual(comparison["n"], 4)
        self.assertEqual(comparison["unmatched"]["drawCountMismatches"], 1)
        self.assertEqual(comparison["unmatched"]["eligibleCases"], 6)
        self.assertEqual(comparison["unmatched"]["candidateUnavailable"], 1)
        self.assertEqual(comparison["paired"]["distinctPlayers"], 4)
        self.assertLess(comparison["paired"]["candidateMinusBaselineCrps"], 0.0)
        self.assertEqual(comparison["paired"]["blocks"], 2)
        self.assertEqual(comparison["paired"]["blocksWithAtLeast40Cases"], 0)
        self.assertEqual(comparison["matchedCaseIds"], ["c1", "c2", "c5", "c6"])
        self.assertEqual(summary["singleGameCases"], 1)
        self.assertAlmostEqual(summary["meanSelectedGames"], 11.0 / 6.0)
        self.assertEqual(
            summary["singleGameMatchedByArmPair"]["deployedProduction->formPriorRole"],
            1)
        self.assertEqual(
            summary["comparisons"]["formCurrentRole->formUpdatedEfficiency"]["n"], 5)
        self.assertTrue(comparison["bootstrap"]["crpsBaselineMinusCandidate"][
            "available"])
        self.assertEqual(
            comparison["bootstrap"]["crpsBaselineMinusCandidate"]["availableBlocks"],
            ["week:7", "week:8"])

    def _gate_fixture(self, *, updated_mode="equal", single_cases=25,
                      updated_available_cases=None, role_mode="good"):
        actual_value = 22.5
        n = 200
        good = np.concatenate([np.full(100, actual_value - 0.1),
                               np.full(100, actual_value + 0.1)])
        bad = np.linspace(10.0, 35.0, n)
        medium = np.linspace(21.3, 23.7, n)
        worse = np.full(n, 5.0)
        role_draws = worse if role_mode == "fail" else good
        first_count = single_cases // 2
        second_count = single_cases - first_count
        single_indices = set()
        if first_count:
            single_indices.update(int(j * 50 / first_count)
                                  for j in range(first_count))
        if second_count:
            single_indices.update(50 + int(j * 50 / second_count)
                                  for j in range(second_count))
        game_cases = []
        for index in range(200):
            week = "week:7" if index < 100 else "week:8"
            player = f"p{index % 30}"
            arm_draws = {
                "deployedProduction": bad,
                "formPriorRole": role_draws,
                "formCurrentRole": role_draws,
                "formUpdatedEfficiency": worse if role_mode == "fail" else good,
            }
            if updated_mode == "incremental_fail":
                arm_draws["formUpdatedEfficiency"] = medium
            if updated_available_cases is not None and index >= updated_available_cases:
                arm_draws["formUpdatedEfficiency"] = None
            arms = {}
            for arm, draws in arm_draws.items():
                if draws is None:
                    arms[arm] = {"available": False,
                                 "reason": "UPDATED_EFFICIENCY_GATE_WITHHELD"}
                else:
                    arms[arm] = {"available": True, "draws": draws}
            game_cases.append({
                "caseId": f"gcase-{index}", "playerId": player,
                "gameId": f"g-{index}", "week": week, "date": "2026-12-08",
                "actualFpts": actual_value, "arms": arms,
            })
        weekly_cases = []
        for index in range(100):
            week = "week:7" if index < 50 else "week:8"
            player = f"p{index % 30}"
            draws_by_arm = {
                "deployedProduction": bad,
                "formPriorRole": role_draws,
                "formCurrentRole": role_draws,
                "formUpdatedEfficiency": worse if role_mode == "fail" else good,
            }
            if updated_mode == "incremental_fail":
                draws_by_arm["formUpdatedEfficiency"] = medium
            if updated_available_cases is not None and index >= updated_available_cases:
                draws_by_arm["formUpdatedEfficiency"] = None
            arms = {}
            for arm, draws in draws_by_arm.items():
                if draws is None:
                    arms[arm] = {"available": False,
                                 "reason": "UPDATED_EFFICIENCY_GATE_WITHHELD"}
                else:
                    arms[arm] = {"available": True, "draws": draws}
            selected = 1 if index in single_indices else 2
            weekly_cases.append({
                "caseId": f"wcase-{index}", "playerId": player,
                "week": week, "date": "2026-12-08", "actualFpts": actual_value,
                "selectedGames": selected, "arms": arms,
            })
        return game_cases, weekly_cases

    def test_gate_requires_holdout_and_reports_exact_holdout_blocker(self):
        game_cases, weekly_cases = self._gate_fixture()
        blocker = ("PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:"
                   "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW")
        gate = fr.evaluate_gate(
            game_cases=game_cases, weekly_cases=weekly_cases,
            thresholds=[22.0], holdout_available=False,
            holdout_blocker=blocker,
            prospective={"sample": {"sufficient": True}})
        self.assertEqual(gate["outcome"], fr.OUTCOME_INSUFFICIENT)
        self.assertFalse(gate["holdoutAvailable"])
        self.assertIn(blocker, gate["blockers"])
        self.assertEqual(gate["passedCandidates"], [])
        for result in gate["candidateResults"].values():
            self.assertEqual(result["status"], fr.OUTCOME_INSUFFICIENT)
            self.assertFalse(result["historicalChecksEvaluated"])
            self.assertFalse(result["sampleSufficient"])
            self.assertIn(blocker, result["blockers"])

    def test_gate_pass_requires_all_checks_and_prospective_evidence(self):
        game_cases, weekly_cases = self._gate_fixture()
        gate = fr.evaluate_gate(
            game_cases=game_cases, weekly_cases=weekly_cases,
            thresholds=[22.0], holdout_available=True,
            prospective={"sample": {"sufficient": True}})
        self.assertEqual(gate["outcome"], fr.OUTCOME_PASSED)
        self.assertEqual(set(gate["passedCandidates"]), set(fr.CANDIDATE_ARMS))
        for candidate, result in gate["candidateResults"].items():
            self.assertEqual(result["status"], fr.OUTCOME_PASSED, candidate)
            self.assertTrue(result["historicalChecksEvaluated"])
            self.assertTrue(result["historicalChecksPassed"])
            self.assertTrue(result["sampleSufficient"])
            self.assertTrue(all(check["passed"]
                                for check in result["gameChecks"].values()))
            self.assertTrue(all(check["passed"]
                                for check in result["weeklyChecks"].values()))
            self.assertTrue(all(check["passed"]
                                for check in result["singleGameChecks"].values()))
            self.assertEqual(result["gameSample"]["n"], 200)
            self.assertEqual(result["gameSample"]["distinctPlayers"], 30)
            self.assertEqual(result["gameSample"]["blocksWithAtLeast40Cases"], 2)
            self.assertEqual(result["weeklySample"]["n"], 100)
            self.assertEqual(result["weeklySample"]["singleGameMatched"], 25)

        # Mocked/synthetic decisions are never prospective evidence.
        no_prospective = fr.evaluate_gate(
            game_cases=game_cases, weekly_cases=weekly_cases,
            thresholds=[22.0], holdout_available=True,
            prospective={"sample": {"sufficient": False}})
        self.assertEqual(no_prospective["outcome"], fr.OUTCOME_INSUFFICIENT)
        self.assertIn(fr.INSUFFICIENT_PROSPECTIVE, no_prospective["blockers"])
        for result in no_prospective["candidateResults"].values():
            self.assertEqual(result["status"], fr.OUTCOME_INSUFFICIENT)
            self.assertTrue(result["historicalChecksEvaluated"])
            self.assertTrue(result["historicalChecksPassed"])
            self.assertFalse(result["sampleSufficient"])

    def test_gate_fails_on_updated_incremental_worsening(self):
        game_cases, weekly_cases = self._gate_fixture(
            updated_mode="incremental_fail")
        gate = fr.evaluate_gate(
            game_cases=game_cases, weekly_cases=weekly_cases,
            thresholds=[22.0], holdout_available=True,
            prospective={"sample": {"sufficient": True}})
        updated = gate["candidateResults"]["formUpdatedEfficiency"]
        self.assertEqual(updated["status"], fr.OUTCOME_FAILED)
        self.assertTrue(updated["historicalChecksEvaluated"])
        self.assertFalse(updated["historicalChecksPassed"])
        self.assertFalse(updated["gameChecks"]["updatedIncremental"]["passed"])
        self.assertTrue(updated["gameChecks"]["crps"]["passed"])
        self.assertIn("CHECK_FAILED:game.updatedIncremental",
                      updated["blockers"])
        self.assertEqual(gate["candidateResults"]["formPriorRole"]["status"],
                         fr.OUTCOME_PASSED)
        self.assertEqual(gate["candidateResults"]["formCurrentRole"]["status"],
                         fr.OUTCOME_PASSED)
        self.assertEqual(gate["passedCandidates"],
                         ["formPriorRole", "formCurrentRole"])
        self.assertNotIn("formUpdatedEfficiency", gate["passedCandidates"])

    def test_gate_fails_when_all_candidates_fail_checks(self):
        game_cases, weekly_cases = self._gate_fixture(role_mode="fail")
        gate = fr.evaluate_gate(
            game_cases=game_cases, weekly_cases=weekly_cases,
            thresholds=[22.0], holdout_available=True,
            prospective={"sample": {"sufficient": True}})
        self.assertEqual(gate["outcome"], fr.OUTCOME_FAILED)
        self.assertEqual(gate["passedCandidates"], [])
        for candidate in fr.CANDIDATE_ARMS:
            result = gate["candidateResults"][candidate]
            self.assertEqual(result["status"], fr.OUTCOME_FAILED)
            self.assertTrue(result["historicalChecksEvaluated"])
            self.assertFalse(result["historicalChecksPassed"])
            self.assertTrue(any(blocker.startswith("CHECK_FAILED:")
                                for blocker in result["blockers"]))

    def test_gate_reports_insufficient_updated_and_single_game_samples(self):
        game_cases, weekly_cases = self._gate_fixture(
            updated_available_cases=40)
        gate = fr.evaluate_gate(
            game_cases=game_cases, weekly_cases=weekly_cases,
            thresholds=[22.0], holdout_available=True,
            prospective={"sample": {"sufficient": True}})
        updated = gate["candidateResults"]["formUpdatedEfficiency"]
        self.assertEqual(updated["status"], fr.INSUFFICIENT_UPDATED)
        self.assertIn(fr.INSUFFICIENT_UPDATED, updated["blockers"])
        self.assertEqual(updated["gameSample"]["n"], 40)
        self.assertFalse(updated["historicalChecksEvaluated"])
        self.assertNotIn("formUpdatedEfficiency", gate["passedCandidates"])
        self.assertEqual(gate["candidateResults"]["formPriorRole"]["status"],
                         fr.OUTCOME_PASSED)

        game_cases, weekly_cases = self._gate_fixture(single_cases=24)
        gate = fr.evaluate_gate(
            game_cases=game_cases, weekly_cases=weekly_cases,
            thresholds=[22.0], holdout_available=True,
            prospective={"sample": {"sufficient": True}})
        self.assertEqual(gate["outcome"], fr.OUTCOME_INSUFFICIENT)
        for candidate in fr.CANDIDATE_ARMS:
            result = gate["candidateResults"][candidate]
            self.assertEqual(result["status"], fr.INSUFFICIENT_WEEKLY)
            self.assertEqual(result["weeklySample"]["singleGameMatched"], 24)
            self.assertIn("INSUFFICIENT_SAMPLE_SINGLE_GAME", result["blockers"])
            self.assertFalse(result["historicalChecksEvaluated"])


class DecisionAuditTest(unittest.TestCase):
    """Synthetic audit cases exercising replay hooks only; never real evidence."""

    def _record_single(self, db, gid="0022600801",
                       *, decision_at="2026-12-10T12:00:00+00:00"):
        spec = [{"gameId": gid, "date": "2026-12-12",
                 "tipoff": "2026-12-12T00:00:00+00:00"}]
        decision = _record_decision(db, spec, decision_at=decision_at)
        return decision, gid

    def _record_two_game(self, db, *, score=22.0, eligibility="sleeper_verified"):
        g1, g2 = "0022600801", "0022600802"
        specs = [
            {"gameId": g1, "date": "2026-12-12",
             "tipoff": "2026-12-12T00:00:00+00:00", "draws": (10, 30)},
            {"gameId": g2, "date": "2026-12-13",
             "tipoff": "2026-12-13T00:00:00+00:00", "draws": (10, 30)},
        ]
        decision = _record_decision(db, specs, score=score, eligibility=eligibility)
        return decision, g1, g2

    def test_audit_strict_tie_loss_22_versus_22_01_win(self):
        for ast, expected_fpts, expected_beat in ((0, 22.0, False),
                                                  (1, 22.01, True)):
            with TemporaryDirectory() as tmp:
                db = connect(Path(tmp) / f"tie-{ast}.db")
                try:
                    decision, gid = self._record_single(db)
                    _save_final(db, gid, "2026-12-12", pts=44, ast=ast)
                    payload = fr.grade_decision(
                        db, decision, now="2026-12-14T00:00:00+00:00")
                    self.assertEqual(payload["gradeStatus"], "graded")
                    self.assertEqual(payload["reason"], "graded")
                    self.assertEqual(payload["games"][0]["realizedFpts"],
                                     expected_fpts)
                    self.assertEqual(payload["weekly"]["realizedBestFpts"],
                                     expected_fpts)
                    self.assertIs(payload["weekly"]["beat"], expected_beat)
                    self.assertIs(payload["beat"], expected_beat)
                    self.assertIs(payload["singleGame"][0]["beat"], expected_beat)
                    self.assertTrue(payload["singleGame"][0]["graded"])
                    self.assertEqual(payload["scoreToBeat"], 22.0)
                finally:
                    db.close()

    def test_audit_two_game_one_dnp_missing_and_ambiguous_pending_semantics(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "dnp.db")
            try:
                decision, g1, g2 = self._record_two_game(db)
                _save_final(db, g1, "2026-12-12", pts=44, ast=1)
                _save_final(db, g2, "2026-12-13", status="dnp", minutes=0.0)
                payload = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(payload["gradeStatus"], "excluded")
                self.assertEqual(payload["reason"], "selected_dnp_unverifiable")
                self.assertFalse(payload["weekly"]["graded"])
                self.assertIsNone(payload["weekly"]["beat"])
                self.assertIsNone(payload["beat"])
                self.assertTrue(payload["flags"]["nonAppearance"])
                self.assertIn("selected_dnp_unverifiable", payload["reasonCodes"])
                singles = {entry["gameId"]: entry for entry in payload["singleGame"]}
                self.assertEqual(singles[g1]["gradeStatus"], "graded")
                self.assertTrue(singles[g1]["beat"])
                self.assertEqual(singles[g2]["gradeStatus"], "excluded")
                self.assertEqual(singles[g2]["reason"],
                                 "selected_dnp_unverifiable")
                self.assertFalse(singles[g2]["graded"])
                self.assertIsNone(singles[g2]["beat"])
            finally:
                db.close()

            db = connect(Path(tmp) / "missing.db")
            try:
                decision, g1, g2 = self._record_two_game(db)
                _save_final(db, g1, "2026-12-12", pts=44, ast=1)
                payload = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(payload["gradeStatus"], "pending")
                self.assertEqual(payload["reason"], "pending_final")
                self.assertEqual(payload["missingGameIds"], [g2])
                self.assertIsNone(payload["weekly"]["beat"])
                self.assertTrue(payload["flags"]["incompleteResults"])
                singles = {entry["gameId"]: entry for entry in payload["singleGame"]}
                self.assertEqual(singles[g1]["gradeStatus"], "graded")
                self.assertEqual(singles[g2]["gradeStatus"], "pending")
                self.assertEqual(singles[g2]["reason"], "pending_final")
            finally:
                db.close()

            db = connect(Path(tmp) / "ambiguous.db")
            try:
                decision, g1, g2 = self._record_two_game(db)
                _save_final(db, g1, "2026-12-12", pts=44, ast=0)
                _save_final(db, g2, "2026-12-13", status="unknown", minutes=0.0)
                payload = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                # A17a corrected outcome semantics: an unknown/blank status is
                # pending incomplete evidence, never an excluded nonappearance.
                self.assertEqual(payload["gradeStatus"], "pending")
                self.assertEqual(payload["reason"], "pending_final")
                self.assertTrue(payload["flags"]["ambiguousEligibility"])
                self.assertIsNone(payload["weekly"]["beat"])
                singles = {entry["gameId"]: entry for entry in payload["singleGame"]}
                self.assertEqual(singles[g1]["gradeStatus"], "graded")
                self.assertFalse(singles[g1]["beat"])
                self.assertEqual(singles[g2]["gradeStatus"], "pending")
                self.assertEqual(singles[g2]["reason"], "pending_final")
            finally:
                db.close()

    def test_audit_cross_week_verified_move_and_pending_unverified_move(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "cross.db")
            try:
                decision, g1, g2 = self._record_two_game(db)
                _save_final(db, g1, "2026-12-12", pts=44, ast=0)
                _save_final(db, g2, "2026-12-15", pts=44, ast=1)
                moved = {
                    g2: {
                        "date": "2026-12-15", "week": 9,
                        "tipoff": "2026-12-15T23:00:00+00:00",
                        "verifiedTipoff": "2026-12-15T23:00:00+00:00",
                        "scheduledTipoff": "2026-12-13T00:00:00+00:00",
                        "timingVerified": True, "weekAssignmentVerified": True,
                        "weekAssignmentSource": "sleeper_matchup_boundaries",
                    }
                }
                payload = fr.grade_decision(
                    db, decision, now="2026-12-16T00:00:00+00:00",
                    schedule_resolver=_exact_resolver(moved))
                self.assertEqual(payload["gradeStatus"], "excluded")
                self.assertEqual(payload["reason"], "cross_week_move_excluded")
                self.assertEqual(payload["weekly"]["crossWeekVerifiedMoveIds"], [g2])
                self.assertTrue(payload["weekly"]["crossWeekVerifiedMoveExcluded"])
                self.assertIsNone(payload["weekly"]["beat"])
                singles = {entry["gameId"]: entry for entry in payload["singleGame"]}
                self.assertEqual(singles[g1]["gradeStatus"], "graded")
                self.assertFalse(singles[g1]["beat"])
                self.assertEqual(singles[g2]["gradeStatus"], "excluded")
                self.assertEqual(singles[g2]["reason"], "cross_week_move_excluded")
                self.assertTrue(singles[g2]["crossWeekVerifiedMove"])
                self.assertTrue(singles[g2]["crossWeekMoveExcluded"])

                allowed = fr.grade_decision(
                    db, decision, now="2026-12-16T00:00:00+00:00",
                    schedule_resolver=_exact_resolver(moved),
                    authoritative_cross_week_eligibility=True)
                self.assertEqual(allowed["gradeStatus"], "graded")
                self.assertTrue(allowed["weekly"]["beat"])
                self.assertEqual(allowed["weekly"]["realizedBestFpts"], 22.01)
                self.assertEqual(
                    {entry["gameId"]: entry["gradeStatus"]
                     for entry in allowed["singleGame"]},
                    {g1: "graded", g2: "graded"})

                allowed_resolver = fr.grade_decision(
                    db, decision, now="2026-12-16T00:00:00+00:00",
                    schedule_resolver=_exact_resolver({
                        g2: {**moved[g2],
                             "authoritativeDecisionEligibility": True}}))
                self.assertEqual(allowed_resolver["gradeStatus"], "graded")
                self.assertTrue(allowed_resolver["weekly"]["beat"])

                unverified = {
                    g2: {
                        "date": "2026-12-15", "week": 9,
                        "tipoff": "2026-12-15T23:00:00+00:00",
                        "timingVerified": False, "weekAssignmentVerified": False,
                        "weekAssignmentSource": "saved_snapshot_week",
                    }
                }
                pending = fr.grade_decision(
                    db, decision, now="2026-12-16T00:00:00+00:00",
                    schedule_resolver=_exact_resolver(unverified))
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "reschedule_pending_verification")
                self.assertIsNone(pending["weekly"]["beat"])
                self.assertTrue(pending["flags"]["reschedulePendingVerification"])
            finally:
                db.close()

    def test_audit_missing_newer_post_tip_and_changed_scoring_snapshots(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "snap.db")
            try:
                decision, gid = self._record_single(db)
                _save_final(db, gid, "2026-12-12", pts=44, ast=1)
                # A newer (post-tip) unrelated snapshot is left untouched.
                newer_stamp = "2026-12-13T02:00:00+00:00"
                newer = lock_snapshot(
                    newer_stamp,
                    {"p1": [lock_game(
                        gid, week=8, day="2026-12-12",
                        tipoff="2026-12-12T00:00:00+00:00", draws=(1, 2),
                        forecast_id="f-other", issued_at=newer_stamp)]},
                    league=LEAGUE, roster=ROSTER, model="m1", scoring="s1",
                    weights=AUDIT_WEIGHTS)
                lock_save_snapshot(db, newer_stamp, newer,
                                   league=LEAGUE, roster=ROSTER)
                graded = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertTrue(graded["weekly"]["beat"])
                self.assertEqual(graded["forecastIssuedAt"],
                                 "2026-12-10T10:00:00+00:00")
                self.assertFalse(graded["games"][0]["forecastAfterTipoff"])
                self.assertEqual(graded["games"][0]["finalRevision"][
                    "supersededRevisionCount"], 0)

                original_issued = "2026-12-10T10:00:00+00:00"
                row = db.execute(
                    "SELECT body FROM snapshots WHERE league=? AND roster=? AND issued=?",
                    (LEAGUE, ROSTER, original_issued)).fetchone()
                snapshot = unpack(row[0])
                snapshot["scoringVersion"] = "changed"
                db.execute(
                    "UPDATE snapshots SET body=? WHERE league=? AND roster=? AND issued=?",
                    (pack(snapshot), LEAGUE, ROSTER, original_issued))
                db.commit()
                changed = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(changed["gradeStatus"], "excluded")
                self.assertEqual(changed["reason"],
                                 "scoring_configuration_mismatch")
                self.assertTrue(changed["flags"]["scoringConfigurationMismatch"])
                self.assertIn("scoringVersion",
                              changed["snapshotError"]["detail"])

                snapshot["scoringVersion"] = "s1"
                snapshot["scoringWeights"] = {"pts": 0.5, "ast": 0.02}
                db.execute(
                    "UPDATE snapshots SET body=? WHERE league=? AND roster=? AND issued=?",
                    (pack(snapshot), LEAGUE, ROSTER, original_issued))
                db.commit()
                weights_changed = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(weights_changed["reason"],
                                 "scoring_configuration_mismatch")

                snapshot["scoringWeights"] = dict(AUDIT_WEIGHTS)
                snapshot["modelVersion"] = "other-model"
                db.execute(
                    "UPDATE snapshots SET body=? WHERE league=? AND roster=? AND issued=?",
                    (pack(snapshot), LEAGUE, ROSTER, original_issued))
                db.commit()
                model_changed = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(model_changed["gradeStatus"], "excluded")
                self.assertEqual(model_changed["reason"],
                                 "saved_snapshot_mismatch")
                self.assertTrue(model_changed["flags"]["snapshotMismatch"])

                db.execute("DELETE FROM snapshots WHERE league=? AND roster=?",
                           (LEAGUE, ROSTER))
                db.commit()
                missing = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(missing["gradeStatus"], "excluded")
                self.assertEqual(missing["reason"], "forecast_revision_expired")
                self.assertTrue(missing["flags"]["snapshotUnavailable"])
                self.assertEqual(missing["snapshotError"]["code"],
                                 "FORECAST_REVISION_EXPIRED")
            finally:
                db.close()

    def test_audit_post_tip_forecast_and_decision_are_excluded(self):
        gid = "0022600801"
        decision = {
            "decisionId": "d-post", "leagueId": LEAGUE, "rosterId": ROSTER,
            "playerId": "p1", "week": 8, "scoreToBeat": 22.0,
            "gameIds": [gid],
            "gameInputs": [{
                "gameId": gid, "week": 8, "date": "2026-12-12",
                "tipoff": "2026-12-12T00:00:00+00:00",
            }],
            "odds": {
                "selectedGameIds": [gid],
                "games": [{
                    "gameId": gid, "forecastId": "f-x",
                    "forecastBasis": "assumes_playing",
                    "selectedForOdds": True, "pBeatsScoreIfPlays": 0.5,
                }],
            },
            "forecastIssuedAt": "2026-12-12T02:00:00+00:00",
            "decisionAt": "2026-12-12T03:00:00+00:00",
            "scoringVersion": "s1", "scoringWeights": AUDIT_WEIGHTS,
            "eligibilitySource": "sleeper_verified",
        }
        earlier_tipoff = _exact_resolver({
            gid: {
                "tipoff": "2026-12-12T00:30:00+00:00",
                "verifiedTipoff": "2026-12-12T00:30:00+00:00",
                "date": "2026-12-12", "week": 8,
                "timingVerified": True, "weekAssignmentVerified": True,
            }
        })
        resolved = fr.replay_resolve_game_final(
            None, decision, decision["gameInputs"][0],
            "2026-12-14T00:00:00+00:00",
            schedule_resolver=earlier_tipoff,
            appearance_loader=lambda *_args: _appearance_row(
                gid, "2026-12-12", pts=44, ast=1))
        self.assertTrue(resolved["forecastAfterTipoff"])
        self.assertTrue(resolved["decisionAfterTipoff"])
        self.assertTrue(resolved["sameWeekVerifiedMove"])
        final = fr.decision_finalize_payload(
            decision, decision["odds"], [{**resolved, "gameId": gid}])
        self.assertEqual(final["gradeStatus"], "excluded")
        self.assertEqual(final["reason"], "forecast_after_tipoff")
        self.assertTrue(final["flags"]["forecastAfterTipoff"])
        self.assertTrue(final["flags"]["decisionAfterTipoff"])
        self.assertFalse(final["singleGame"][0]["graded"])

        decision2 = {**decision,
                     "forecastIssuedAt": "2026-12-11T20:00:00+00:00",
                     "decisionAt": "2026-12-12T01:00:00+00:00"}
        resolved2 = fr.replay_resolve_game_final(
            None, decision2, decision2["gameInputs"][0],
            "2026-12-14T00:00:00+00:00",
            schedule_resolver=earlier_tipoff,
            appearance_loader=lambda *_args: _appearance_row(
                gid, "2026-12-12", pts=44, ast=1))
        self.assertFalse(resolved2["forecastAfterTipoff"])
        self.assertTrue(resolved2["decisionAfterTipoff"])
        final2 = fr.decision_finalize_payload(
            decision2, decision2["odds"], [{**resolved2, "gameId": gid}])
        self.assertEqual(final2["gradeStatus"], "excluded")
        self.assertEqual(final2["reason"], "decision_after_tipoff")
        self.assertFalse(final2["singleGame"][0]["graded"])

    def test_audit_correction_after_issue_uses_latest_final_and_surfaces_revisions(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "correction.db")
            try:
                decision, gid = self._record_single(db)
                _save_appearances(
                    db, [_appearance_row(gid, "2026-12-12", pts=44, ast=0)],
                    "2026-12-12T06:00:00+00:00")
                before = fr.grade_decision(
                    db, decision, now="2026-12-12T12:00:00+00:00")
                self.assertEqual(before["gradeStatus"], "graded")
                self.assertFalse(before["weekly"]["beat"])
                first_revision = before["singleGame"][0]["finalRevision"]
                self.assertFalse(first_revision["correctionAfterIssue"])
                self.assertEqual(first_revision["supersededRevisionCount"], 0)

                _save_appearances(
                    db, [_appearance_row(gid, "2026-12-12", pts=44, ast=1)],
                    "2026-12-13T06:00:00+00:00")
                corrected = fr.grade_decision(
                    db, decision, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(corrected["gradeStatus"], "graded")
                self.assertTrue(corrected["weekly"]["beat"])
                self.assertEqual(corrected["weekly"]["realizedBestFpts"], 22.01)
                self.assertEqual(corrected["games"][0]["realizedFpts"], 22.01)
                revision = corrected["singleGame"][0]["finalRevision"]
                self.assertEqual(revision["supersededRevisionCount"], 1)
                self.assertEqual(revision["revisionsAfterIssueCount"], 1)
                self.assertTrue(revision["correctionAfterIssue"])
                self.assertEqual(revision["currentKnownFrom"],
                                 "2026-12-13T06:00:00+00:00")
            finally:
                db.close()

    def test_prospective_report_keeps_duplicate_player_weeks_separate(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "prospective.db")
            try:
                spec = [{"gameId": "0022600801", "date": "2026-12-12",
                         "tipoff": "2026-12-12T00:00:00+00:00"}]
                _record_decision(db, spec, decision_at="2026-12-10T12:00:00+00:00")
                _record_decision(db, spec, decision_at="2026-12-10T13:00:00+00:00")
                _save_final(db, "0022600801", "2026-12-12", pts=44, ast=1)
                report = fr.prospective_report(
                    db, now="2026-12-14T00:00:00+00:00")
                self.assertTrue(report["available"])
                self.assertEqual(report["source"], "real_lock_in_decision_log")
                self.assertEqual(report["decisionCount"], 2)
                self.assertEqual(report["independentDecisionCount"], 1)
                self.assertEqual(report["duplicatePlayerWeekCount"], 1)
                self.assertEqual(report["gradedWeeklyCount"], 1)
                self.assertEqual(report["singleGameGradedCount"], 1)
                self.assertFalse(report["sample"]["sufficient"])
                self.assertEqual(report["sample"]["blocker"],
                                 fr.INSUFFICIENT_PROSPECTIVE)
                self.assertEqual(
                    sorted((row["primaryForPlayerWeek"], row["duplicatePlayerWeek"])
                           for row in report["results"]),
                    [(False, True), (True, False)])
                self.assertEqual(report["gradeStatusCounts"], {"graded": 1})
            finally:
                db.close()


class ReplayRunnerTest(unittest.TestCase):
    def test_run_replay_short_circuits_unavailable_holdout_without_fitting(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "empty.db")
            try:
                stamp = "2026-12-16T10:00:00+00:00"
                snapshot = lock_snapshot(
                    stamp, {"p1": []}, league=LEAGUE, roster=ROSTER,
                    model="m1", scoring="s1", weights=AUDIT_WEIGHTS)
                lock_save_snapshot(db, stamp, snapshot,
                                   league=LEAGUE, roster=ROSTER)
                calls = []

                def builder(*_args):
                    calls.append(True)
                    raise AssertionError(
                        "origin builder must not run for unavailable holdout")

                report = fr.run_replay(
                    db, blocks=("primary_untouched_holdout",),
                    origin_builder=builder)
                self.assertEqual(calls, [])
                self.assertFalse(report["holdoutEvidence"]["available"])
                self.assertEqual(
                    report["holdoutEvidence"]["reason"],
                    "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW")
                block = report["blocks"]["primary_untouched_holdout"]
                self.assertFalse(block["available"])
                self.assertEqual(block["game"]["n"], 0)
                self.assertEqual(block["weekly"]["n"], 0)
                self.assertEqual(report["gate"]["outcome"],
                                 fr.OUTCOME_INSUFFICIENT)
                self.assertIn(
                    "PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:"
                    "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW",
                    report["gate"]["blockers"])
                self.assertFalse(report["rawDrawsIncluded"])
                self.assertFalse(report["rawCaseDetailsIncluded"])
                self.assertTrue(report["predeclaration"]["sha256Matches"])
                self.assertEqual(report["predeclaration"]["timestamp"],
                                 fr.PREDECLARATION_TIMESTAMP)
                self.assertEqual(report["configuration"]["forecastDraws"], 200)
                self.assertEqual(report["configuration"]["scenarioDraws"], 200)
                self.assertEqual(report["configuration"]["intervalDraws"], 250)
                self.assertEqual(report["configuration"]["weeklyPathDraws"], 0)
                self.assertEqual(report["configuration"]["weeklyPathModelVersion"],
                                 weekly.INDEPENDENT_PATH_VERSION)
                self.assertEqual(report["configuration"]["weeklyProbabilityMethod"],
                                 "exact_empirical_cdf")
                self.assertEqual(report["configuration"]["bootstrapResamples"], 2000)
                self.assertEqual(report["configuration"]["bootstrapSeed"], 20261219)
                self.assertFalse(report["prospective"]["sample"]["sufficient"])
            finally:
                db.close()

    def test_run_replay_retrospective_block_alias_and_injected_origins(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "retro.db")
            try:
                stamp = "2026-12-16T10:00:00+00:00"
                snapshot = lock_snapshot(
                    stamp, {"p1": []}, league=LEAGUE, roster=ROSTER,
                    model="m1", scoring="s1", weights=WEIGHTS)
                lock_save_snapshot(db, stamp, snapshot,
                                   league=LEAGUE, roster=ROSTER)
                _save_final(db, "g1", "2026-12-08", pts=44, ast=0)
                scheduled, teams = _scheduled_game(
                    "g1", day="2026-12-08", week=8,
                    tipoff="2026-12-08T23:00:00+00:00")
                schedule = _schedule(
                    [scheduled], teams=teams,
                    week_starts={8: date(2026, 12, 7)})
                calls = []

                def builder(target_date, issue_time):
                    calls.append((str(target_date), str(issue_time)))
                    return _origin(
                        histories=_artifacts()["histories"],
                        target_date=str(target_date))

                report = fr.run_replay(
                    db, blocks=("retrospective_audit",),
                    schedule=schedule, origin_builder=builder,
                    thresholds=[22.0])
                block = report["blocks"]["retrospective_not_untouched"]
                self.assertEqual(block["game"]["n"], 1)
                self.assertEqual(block["weekly"]["n"], 1)
                self.assertEqual(block["game"]["summary"]["arms"][
                    "deployedProduction"]["n"], 1)
                self.assertEqual(block["game"]["byEvidenceBlock"][
                    "retrospective_not_untouched"]["n"], 1)
                self.assertIn(
                    ("2026-12-08", "2026-12-08T00:00:00+00:00"), calls)
                self.assertIn(
                    ("2026-12-07", "2026-12-07T00:00:00+00:00"), calls)
                self.assertEqual(report["gate"]["outcome"],
                                 fr.OUTCOME_INSUFFICIENT)
                self.assertIn(
                    "PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:"
                    "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW",
                    report["gate"]["blockers"])
                self.assertEqual(
                    report["provenance"]["sources"]["scheduleGrouping"],
                    "provisional_saved_schedule_week")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()

               
