import copy
import hashlib
import importlib
import io
import itertools
import json
import math
import os
import random
import sqlite3
import subprocess
import sys
import time
import tracemalloc
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import (form, joint, lock_in, lock_in_migrations, opportunities,
               player_outputs, player_schedule, retention, schedule,
               scorecard_migrations, service, weekly, weekly_validation)
from .calibration import Case, fit_map, pit, quality, score_thresholds, weighted_draws
from .context import TeamHistory, teammate_roles
from .evaluation import evaluate
from .lock_in import ForecastRevisionExpired
from .model import comparisons, forecast, history, make_profile, samples, score, structured_lines
from .opportunity_validation import evaluate_rare_events
from .scorecard import (
    _build_distribution_evidence, _crps, _grid_for, _histogram_crps,
    _histogram_probabilities, _issued_key, _match_rows_by_model_detailed,
    _origin_key, _row_canonical_sort_key, _row_issued,
    prune_appearance_revisions, scorecard, update_scorecard,
)
from .service import (_save_appearances, connect, pack, player_view, public_meta,
                      unpack, utc, week_counts)
from .sources import final_box_records, parse_report, period_count_credit, split_stint

TASK5_FIXTURES = Path(__file__).with_name("fixtures") / "task5"
TASK11A_FIXTURES = Path(__file__).with_name("fixtures") / "task11a"


def load_task5_fixture(name):
    with (TASK5_FIXTURES / name).open() as stream:
        return json.load(stream)


def load_task11a_fixture(name):
    with (TASK11A_FIXTURES / name).open() as stream:
        return json.load(stream)


def task11a_tempdir():
    """Temporary test area in the system temporary directory."""
    return TemporaryDirectory(prefix="a11a-")


def consistent_shooting_counts(pts, *, fgm=7, fg3m=2, ftm=4,
                               fga=16, fg3a=5, fta=4):
    """Return internally consistent NBA shooting counts for ``pts``.

    Keeps the default fixture values when ``pts`` already reconciles
    ``2*fgm + fg3m + ftm`` with valid attempt bounds; otherwise chooses the
    same 3pt/FT shape adjusted so points reconcile with makes without exceeding
    attempts (including two-point containment).
    """
    pts = int(pts)
    if (2 * fgm + fg3m + ftm == pts and fgm <= fga and fg3m <= fg3a
            and fg3m <= fgm and fg3a <= fga
            and fgm - fg3m <= fga - fg3a and ftm <= fta):
        return fgm, fga, fg3m, fg3a, ftm, fta
    points = max(0, pts)
    triples = min(fg3m, points // 3)
    chosen = None
    while True:
        remaining = points - triples
        for free_throws in range(min(fta, remaining), -1, -1):
            if (remaining - free_throws) % 2:
                continue
            makes = (remaining - free_throws) // 2
            if triples <= makes:
                chosen = (makes, free_throws)
                break
        if chosen is not None or triples == 0:
            break
        triples -= 1
    if chosen is None:
        makes, free_throws, triples = points // 2, points % 2, 0
    else:
        makes, free_throws = chosen
    out_fg3a = max(fg3a, triples)
    out_fga = max(fga, makes, out_fg3a + max(0, makes - triples))
    out_fta = max(fta, free_throws)
    return makes, out_fga, triples, out_fg3a, free_throws, out_fta


def game_row(day, pts=20, status="played", discipline_verified=True):
    played = status == "played"
    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
        pts, fgm=7, fg3m=2, ftm=4, fga=16, fg3a=5, fta=4)
    return dict(game="g" + day, date=day, team="DEN", min=32, status=status,
                disciplineVerified=discipline_verified,
                pts=pts if played else 0,
                fgm=fgm if played else 0, fga=fga if played else 0,
                fg3m=fg3m if played else 0, fg3a=fg3a if played else 0,
                ftm=ftm if played else 0, fta=fta if played else 0,
                oreb=1 if played else 0, dreb=4 if played else 0,
                ast=6 if played else 0, stl=1 if played else 0, blk=0,
                tov=2 if played else 0, pf=1 if played else 0,
                tf=0, ff=0)


def with_pts(row, pts, **overrides):
    """Copy a complete box-score row with reconciled shooting counts for pts."""
    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
        pts, fgm=int(row.get("fgm") or 0), fg3m=int(row.get("fg3m") or 0),
        ftm=int(row.get("ftm") or 0), fga=int(row.get("fga") or 0),
        fg3a=int(row.get("fg3a") or 0), fta=int(row.get("fta") or 0))
    updated = dict(row, pts=pts, fgm=fgm, fga=fga, fg3m=fg3m,
                   fg3a=fg3a, ftm=ftm, fta=fta)
    updated.update(overrides)
    return updated


def zero_counts(row, **overrides):
    updated = dict(row)
    for field in ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                  "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff"):
        updated[field] = 0
    updated.update(overrides)
    return updated


def add_retention_snapshot(db, league, roster, stamp, entries, *, model="m1",
                           scoring="s1", weights=None):
    """Insert a compact snapshot fixture for retention/scorecard tests."""
    forecasts = {}
    players = set()
    for entry in entries:
        player = str(entry["player"])
        players.add(player)
        game = {
            "gameId": entry["game"], "date": entry["date"], "week": entry.get("week", 8),
            "issuedAt": entry.get("issued", stamp), "tipoff": entry["tipoff"],
            "forecastBasis": entry.get("basis", "assumes_playing"),
        }
        if entry.get("forecast_id") is not None:
            game["forecastId"] = entry["forecast_id"]
        projected = entry.get("projected")
        if projected is not None:
            game["projectedFpts"] = projected
        if entry.get("draws") is not None:
            game["_draws"] = entry["draws"]
        forecasts.setdefault(player, []).append(game)
    snapshot = {
        "leagueId": league, "rosterId": roster, "issuedAt": stamp,
        "modelVersion": model, "scoringVersion": scoring,
        "scoringWeights": weights if weights is not None else {"pts": 1},
        "roster": [{"playerId": player} for player in sorted(players)],
        "forecasts": forecasts,
    }
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (str(league), str(roster), stamp, pack(snapshot)))


def schedule_test_game(game_id, *, date, tipoff=None, week=8, home="MIA",
                       away="CHI", home_team="1610612748",
                       away_team="1610612741", verified=None, **extra):
    game = {
        "gameId": game_id, "date": date, "week": week,
        "tipoff": tipoff, "scheduledTipoff": tipoff,
        "verifiedTipoff": verified,
        "home": home, "away": away,
        "homeTeamId": home_team, "awayTeamId": away_team,
    }
    game.update(extra)
    return game

def store_schedule_test_revision(db, games, known_from, *,
                                 source="sleeper_matchup_calendar",
                                 season="2026", **extra):
    payload = {"season": season, "source": source, "games": games, **extra}
    return schedule.store_schedule_revision(
        db, payload, source=source, known_from=known_from, season=season)

def store_test_boundaries(db, *, known_from="2026-12-01T00:00:00Z",
                          league="1", season="2026", rows=None,
                          source="sleeper_matchup_calendar", verified=True):
    rows = rows or [
        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
         "endAt": "2026-12-14T00:00:00Z", "verified": verified},
        {"week": 9, "startAt": "2026-12-14T00:00:00Z",
         "endAt": "2026-12-21T00:00:00Z", "verified": verified},
    ]
    return schedule.import_boundaries(
        db, league=league, season=season, boundaries=rows,
        known_from=known_from, source=source, verified=verified)

def save_retention_final(db, player, game, day, *, pts=25, minutes=32,
                         known="2026-12-02T00:00:00+00:00", status="played"):
    row = dict(game_row(day, pts=pts, status=status), player=str(player),
               game=str(game), min=minutes)
    _save_appearances(db, [row], known)
    return row


def forecast_projection(p50):
    return {"p10": p50 - 5, "p25": p50 - 2, "p50": p50,
            "p75": p50 + 2, "p90": p50 + 5}


def lock_game(game_id, *, week=8, day="2026-12-10", tipoff="2026-12-11T00:00:00Z",
              draws=(10, 30), basis="assumes_playing", forecast_id=None, issued_at=None):
    game = {
        "gameId": game_id, "date": day, "week": week, "tipoff": tipoff,
        "forecastBasis": basis, "forecastId": forecast_id or f"f-{game_id}",
        "issuedAt": issued_at,
    }
    if draws is not None:
        game["_draws"] = list(draws)
    return game


def lock_snapshot(stamp, forecasts, *, league="1", roster="7", model="m1", scoring="s1",
                  weights=None, schedule_version="sched-1"):
    snapshot = {
        "leagueId": league, "rosterId": roster, "issuedAt": stamp,
        "modelVersion": model, "scoringVersion": scoring,
        "scoringWeights": weights if weights is not None else {"pts": 1.0},
        "roster": [{"playerId": pid} for pid in forecasts],
        "forecasts": forecasts,
    }
    if schedule_version is not None:
        snapshot["scheduleVersion"] = schedule_version
    return snapshot


def lock_save_snapshot(db, stamp, snapshot, *, league="1", roster="7"):
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)", (league, roster, stamp, pack(snapshot)))
    db.commit()


def lock_appearance(game, day, player="p1", *, pts=25, status="played", minutes=30.0):
    if status == "played":
        return dict(game_row(day, pts=pts), game=game, player=player,
                    status="played", min=minutes)
    return {
        "game": game, "player": player, "date": day, "team": "DEN",
        "status": status, "min": 0, "reason": "coach",
    }


class ProjectionTest(unittest.TestCase):
    def test_league_scoring_and_stacked_bonus(self):
        r = game_row("2026-12-01", 51)
        r.update(oreb=4, dreb=8, ast=10)
        self.assertEqual(score(r, dict(pts=.5, reb=1, dd=1.25, td=2.5,
                                       bonus_pt_40p=2.5, bonus_pt_50p=5)), 48.75)
        self.assertGreater(score(r, {"reb": 2}), score(r, {"reb": 1}))


    def test_doubtful_excluded_even_against_negative_score(self):
        game = dict(id="g1", week=9, date="2026-12-17", home="DEN", away="LAL", tipoff="2026-12-18T02:00:00Z")
        player = dict(id="1627750", team="DEN")
        result = forecast(player, game, [], {"pts": 1}, {"status": "Doubtful"})
        self.assertEqual(result["projectedFpts"]["p50"], 0)
        odds = comparisons([result], -2, 9)[0]
        self.assertEqual(odds["games"][0]["pBeatsScoreIfPlays"], 0)
        self.assertIsNone(odds["pBeatsScoreIfPlaysSelectedGames"])


    def test_quarter_ensemble_uses_reconciled_volume(self):
        q = [
            {"seconds": 450, "attempts": [2, 1, 0], "makes": [1, 0, 0]},
            {"seconds": 480, "attempts": [2, 1, 0], "makes": [1, 0, 0]},
            {"seconds": 450, "attempts": [2, 1, 1], "makes": [1, 0, 1]},
            {"seconds": 540, "attempts": [5, 2, 3], "makes": [2, 2, 3]},
            {"seconds": 0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
        ]
        rows = [dict(game_row(f"2026-12-{i:02}"), quarter=q) for i in range(1, 10)]
        profile = make_profile(rows, "DEN", date(2026, 12, 11))
        self.assertGreater(profile["rates"][3, 0], profile["rates"][0, 0])
        self.assertEqual(profile["quarterMinutes"], 81.0)
        self.assertNotEqual(samples(profile, 14, 20, "quarter"),
                            samples(profile, 14, 20, "game_totals"))
        for r in samples(profile, 14, 20, "quarter"):
            self.assertEqual(r["pts"], 2 * r["fgm"] + r["fg3m"] + r["ftm"])
            self.assertLessEqual(r["fg3m"], r["fg3a"])


    def test_stint_crosses_period_boundary_and_overtime(self):
        self.assertEqual(list(split_stint(700, 770, 4)), [20, 50, 0, 0])
        self.assertEqual(list(split_stint(2875, 2910, 5)), [0, 0, 0, 5, 30])


    def test_period_credits_use_the_credited_player_and_reject_ambiguous_names(self):
        events = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        player = ("game", "shooter")
        names = {"murray": ["passer"], "porter": ["a", "b"]}
        for action, description in [
            ("made shot", "Shooter Layup (2 PTS) (Murray 1 AST)"),
            ("made shot", "Shooter Layup (4 PTS) (Porter 1 AST)"),
            ("", "Shooter STEAL (1 STL)"),
            ("", "Shooter BLOCK (1 BLK)"),
            ("rebound", "Shooter REBOUND (Off:0 Def:1)"),
            ("rebound", "Shooter REBOUND (Off:1 Def:1)"),
            ("rebound", "Shooter REBOUND (Off:3 Def:1)"),
        ]:
            period_count_credit(events, player, 4, action, description, names)
        self.assertEqual(events["game", "passer"][4]["ast"], 1)
        self.assertNotIn(("game", "a"), events)
        self.assertEqual(dict(events[player][4]), dict(stl=1, blk=1, dreb=1, oreb=1, invalidRebounds=1))


    def test_sparse_block_history_allows_zero_and_multiple_blocks(self):
        quarters = [{"seconds": 480, "attempts": [0, 0, 0], "makes": [0, 0, 0]} for _ in range(4)]
        quarters[3]["attempts"] = [11, 5, 4]
        quarters[3]["makes"] = [5, 2, 4]
        quarters.append({"seconds": 0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
        rows = [dict(game_row(f"2026-12-{i:02}"), quarter=quarters,
                     blk=int(i < 4), periodCounts={"blk": [0, 0, 0, int(i < 4), 0]}) for i in range(1, 11)]
        profile = make_profile(rows, "DEN", date(2026, 12, 11))
        ordinary = samples(profile, 42, 320, "quarter")
        sparse = samples(profile, 42, 320, "quarter", count_stats=("blk",))
        self.assertEqual([r["pts"] for r in sparse], [r["pts"] for r in ordinary])
        self.assertIn(0, [r["blk"] for r in sparse])
        self.assertGreaterEqual(max(r["blk"] for r in sparse), 2)
        game = dict(id="g1", week=9, date="2026-12-11", home="DEN", away="LAL", tipoff="2026-12-11T02:00:00Z")
        player = dict(id="test", team="DEN")
        before = forecast(player, game, rows, {"blk": 1}, None)
        separate = forecast(player, game, rows, {"blk": 1}, None, calibration={"boxScoreCountStats": ["blk"]})
        self.assertEqual(separate["projectedFpts"], before["projectedFpts"])
        self.assertEqual(separate["quarterModeledStats"], ["blk"])
        self.assertEqual(separate["fantasyScoreQuarterModeledStats"], [])
        odds = separate["rareEventOddsIfPlays"]["blk"]
        self.assertGreater(odds["pAtLeastOne"], odds["pAtLeastTwo"])
        self.assertGreater(odds["pAtLeastTwo"], 0)


    def test_historical_high_excludes_short_game_and_current_week(self):
        short = dict(game_row("2026-12-09", 40), min=6)
        rows = [game_row("2026-12-07", 22), short, game_row("2026-12-14", 50)]
        h = history(rows, {"pts": 1}, 10, "appearances", date(2026, 12, 16),
                    {"2026-12-07": 8, "2026-12-09": 8, "2026-12-14": 9}, current_week=9)
        self.assertEqual(h["weeklyHighs"]["median"], 22)
        self.assertEqual(h["weeklyHighs"]["tentativeWeeks"], 1)


    def test_injury_pdf_continuation_different_width(self):
        layout = """Injury Report: 12/16/26 05:30 AM
12/16/2026   07:00 (ET)   PHX@DET   Phoenix Suns   Test, Name   Doubtful     Rest
\f
DAL@BKN   Dallas Mavericks  Other, Name    Out
"""
        games = [{"date": "2026-12-16", "away": "PHX", "home": "DET", "id": "a"},
                 {"date": "2026-12-16", "away": "DAL", "home": "BKN", "id": "b"}]
        _, reports = parse_report(layout, {"1": "Name Test", "2": "Name Other"}, games)
        self.assertEqual(reports["a", "1"]["status"], "Doubtful")
        self.assertEqual(reports["b", "2"]["status"], "Out")


    def test_team_matchup_has_strict_pregame_cutoff(self):
        def row(team, day, pace):
            return {"game": team + day, "team": team, "date": day, "pace": pace,
                    "off_rating": 114, "def_rating": 114, "opp_tov_per100": 14,
                    "opp_misses_per100": 42, "opp_fta_per100": 21}
        lines = [row(t, f"2026-12-0{d}", 100 if t == "DEN" else 102) for t in ("DEN", "LAL") for d in range(1, 8)]
        before = TeamHistory(lines).context("DEN", "LAL", "2026-12-07")
        after = TeamHistory(lines + [row("DEN", "2026-12-07", 300)]).context("DEN", "LAL", "2026-12-07")
        self.assertEqual(before, after)
        self.assertEqual(after["through"], "2026-12-06")


    def test_calibration_reweights_whole_draw_indices(self):
        draws = [12, 10, 10, 40, 22]
        self.assertEqual(pit(np.sort(draws), 10, .5), .25)
        cdf = fit_map([.05] * 30 + [.95] * 30, prior=10)
        self.assertEqual(cdf[0], 0)
        self.assertEqual(cdf[-1], 1)
        selected = weighted_draws(draws, cdf)
        self.assertEqual(len(selected), len(draws))
        self.assertTrue(all(0 <= i < len(draws) for i in selected))


    def test_teammate_split_uses_only_known_appearance_and_dnp(self):
        games = [game_row(f"2026-12-{i:02}") for i in range(1, 8)]
        teammate = [dict(g, min=26) for g in games[:4]] + [dict(games[4], min=0)]
        r = teammate_roles(games, "DEN", [("other", "Known teammate")], {"other": teammate})[0]
        self.assertEqual(r["gamesWith"], 4)
        self.assertEqual(r["gamesWithout"], 1)

    def test_teammate_split_treats_known_nonpositive_minutes_as_dnp(self):
        games = [game_row(f"2026-12-{i:02}") for i in range(1, 8)]
        teammate = (
            [dict(g, min=26) for g in games[:4]]
            + [dict(games[4], min=0), dict(games[5], min=-1)])
        r = teammate_roles(games, "DEN", [("other", "Known teammate")],
                           {"other": teammate})[0]
        self.assertEqual(r["gamesWith"], 4)
        self.assertEqual(r["gamesWithout"], 2)

    def test_teammate_split_excludes_unknown_minutes_and_other_teams(self):
        games = [game_row(f"2026-12-{i:02}") for i in range(1, 11)]
        missing_minutes = dict(games[6])
        del missing_minutes["min"]
        teammate = (
            [dict(g, min=26) for g in games[:4]]
            + [dict(games[4], min=0),
               dict(games[5], min=None),
               missing_minutes,
               dict(games[7], min="bad"),
               dict(games[8], min=float("nan")),
               dict(games[9], min=26, team="LAL")])
        played = games[:9] + [dict(games[9], team="LAL")]
        r = teammate_roles(played, "DEN", [("other", "Known teammate")],
                           {"other": teammate})[0]
        self.assertEqual(r["gamesWith"], 4)
        self.assertEqual(r["gamesWithout"], 1)

    def test_teammate_split_requires_known_primary_appearance(self):
        games = [game_row(f"2026-12-{i:02}") for i in range(1, 9)]
        teammate = (
            [dict(g, min=26) for g in games[:4]]
            + [dict(games[4], min=0), dict(games[5], min=26),
               dict(games[6], min=26), dict(games[7], min=26)])
        played = (
            [dict(g) for g in games[:4]]
            + [dict(games[4]), dict(games[5], min=0),
               dict(games[6], min=None), dict(games[7], team="LAL")])
        r = teammate_roles(played, "DEN", [("other", "Known teammate")],
                           {"other": teammate})[0]
        self.assertEqual(r["gamesWith"], 4)
        self.assertEqual(r["gamesWithout"], 1)


    def test_correction_retains_the_previous_known_game(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "forecasts.db")
            try:
                row = dict(game_row("2026-12-03"), player="1627750")
                _save_appearances(db, [row], "2026-12-04T00:00:00+00:00")
                _save_appearances(db, [with_pts(row, 24)], "2026-12-05T00:00:00+00:00")
                _save_appearances(db, [with_pts(row, 24)], "2026-12-06T00:00:00+00:00")
                saved, until = db.execute("SELECT body,known_until FROM appearance_revisions").fetchone()
                self.assertEqual(unpack(saved)["pts"], 20)
                self.assertEqual(until, "2026-12-05T00:00:00+00:00")
                self.assertEqual(db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0], 1)
            finally:
                db.close()


    def test_evaluation_uses_one_pre_tip_revision_with_requested_lead(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "grades.db")
            try:
                row = dict(game_row("2026-12-03"), player="1627750", game="0022600001")
                _save_appearances(db, [row], "2026-12-04T03:00:00+00:00")
                for stamp, prediction in (("2026-12-03T09:00:00+00:00", 15),
                                          ("2026-12-03T23:00:00+00:00", 21),
                                          ("2026-12-04T01:00:00+00:00", 70)):
                    snapshot = {"leagueId": "1", "rosterId": "7", "modelVersion": "model", "scoringVersion": "points",
                                "scoringWeights": {"pts": 1}, "roster": [{"playerId": "1627750"}],
                                "forecasts": {"1627750": [{"gameId": row["game"], "issuedAt": stamp,
                                    "tipoff": "2026-12-04T00:00:00+00:00", "forecastBasis": "assumes_playing",
                                    "_draws": [prediction, prediction],
                                    "projectedFpts": {"p25": prediction, "p50": prediction, "p75": prediction}}]}}
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)", ("1", "7", stamp, pack(snapshot)))
                self.assertEqual(evaluate(db, "1")["models"][0]["playedGames"], 1)
                self.assertEqual(evaluate(db, "1")["models"][0]["medianMae"], 1)
                self.assertEqual(evaluate(db, "1", min_lead_hours=3)["models"][0]["medianMae"], 5)
            finally:
                db.close()


    def test_calibration_beat_brier_is_strict_and_uses_earlier_grid(self):
        case = Case("2026-12-01", "p", "g", 22.0, np.array([22.0, 23.0]),
                    None, None, 0.5, {})
        result = quality([case], threshold=22, thresholds=(22, 25))
        self.assertEqual(result["thresholdBrier"], 0.25)
        self.assertEqual(result["beatOdds"][0]["brier"], 0.25)
        self.assertEqual(result["beatOdds"][1]["brier"], 0)
        self.assertEqual(score_thresholds([10, 20, 30, 40]), [25, 32.5, 35.5, 37])


    def test_evaluation_reports_strict_brier_intervals_and_lead_buckets(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "strict.db")
            try:
                row = dict(game_row("2026-12-03", pts=22), player="1627750", game="g-strict")
                _save_appearances(db, [row], "2026-12-04T03:00:00+00:00")
                stamp = "2026-12-03T00:00:00+00:00"
                snapshot = {
                    "leagueId": "1", "rosterId": "7", "modelVersion": "model", "scoringVersion": "points",
                    "scoringWeights": {"pts": 1}, "roster": [{"playerId": "1627750"}],
                    "forecasts": {"1627750": [{
                        "gameId": "g-strict", "date": "2026-12-03", "week": 8, "issuedAt": stamp,
                        "tipoff": "2026-12-04T00:00:00+00:00", "forecastBasis": "assumes_playing",
                        "_draws": [22, 23],
                        "projectedFpts": {"p10": 18, "p25": 21.5, "p50": 22.5, "p75": 23, "p90": 25},
                    }]},
                }
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)", ("1", "7", stamp, pack(snapshot)))
                result = evaluate(db, "1", threshold=22)
                model = result["models"][0]
                self.assertEqual(model["thresholdBrier"], 0.25)
                self.assertEqual(model["beatOdds"][-1]["scoreToBeat"], 22)
                self.assertEqual(model["intervals"]["50"]["observedCoverage"], 1)
                self.assertEqual(model["intervals"]["80"]["observedCoverage"], 1)
                self.assertEqual(model["leadTimes"][0]["key"], "nearTip")
                self.assertEqual(model["leadTimes"][0]["playedGames"], 1)
            finally:
                db.close()


    def test_prospective_scorecard_survives_snapshot_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "scorecard.db")
            try:
                history = []
                for index, pts in enumerate((10, 20, 30, 40)):
                    history.append(dict(game_row("2026-12-01", pts=pts), player=f"h{index}",
                                        game=f"history-{index}"))
                _save_appearances(db, history, "2026-12-02T00:00:00+00:00")
                target = dict(game_row("2026-12-03", pts=25), player="p1", game="g-target")
                _save_appearances(db, [target], "2026-12-04T03:00:00+00:00")
                for stamp, draws in (("2026-12-02T00:00:00+00:00", [30, 30]),
                                     ("2026-12-02T12:00:00+00:00", [25, 26])):
                    snapshot = {
                        "leagueId": "1", "rosterId": "7", "modelVersion": "m1", "scoringVersion": "s1",
                        "scoringWeights": {"pts": 1}, "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [{
                            "gameId": "g-target", "date": "2026-12-03", "week": 8, "issuedAt": stamp,
                            "tipoff": "2026-12-03T12:00:00+00:00", "forecastBasis": "assumes_playing",
                            "_draws": draws,
                            "projectedFpts": {"p10": 15, "p25": 20, "p50": 25, "p75": 30, "p90": 35},
                        }]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)", ("1", "7", stamp, pack(snapshot)))
                update_scorecard(db, "1", now=utc())
                db.execute("DELETE FROM snapshots")
                result = scorecard(db, "1")
                self.assertEqual(result["rule"], "FPTS > scoreToBeat")
                self.assertEqual(result["recordCount"], 1)
                self.assertEqual(result["thresholds"][0]["basedThrough"], "2026-12-01")
                self.assertEqual(result["thresholds"][0]["scores"][0], 25)
                model = result["models"][0]
                self.assertEqual(model["playedGames"], 1)
                beat = next(item for item in model["beatOdds"] if item["scoreToBeat"] == 25)
                self.assertEqual(beat["brier"], 0.25)
                self.assertEqual(model["intervals"]["50"]["observedCoverage"], 1)
                self.assertEqual(model["intervals"]["50"]["meanWidth"], 10)
                self.assertEqual(model["intervals"]["80"]["meanWidth"], 20)
                self.assertEqual(model["leadTimes"][0]["playedGames"], 1)
                self.assertFalse(model["uncertainty"]["adequateBlocks"])
            finally:
                db.close()


    def test_scorecard_persists_pending_revisions_and_late_finals_after_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "pending.db")
            try:
                target = dict(game_row("2026-12-01", pts=25), player="p1", game="g1")
                tipoff = "2026-12-01T12:00:00+00:00"
                revisions = (
                    ("2026-11-26T12:00:00+00:00", [20, 24],
                     {"p10": 15, "p25": 20, "p50": 22, "p75": 24, "p90": 27}),
                    ("2026-12-01T10:00:00+00:00", [30, 32],
                     {"p10": 29, "p25": 30, "p50": 31, "p75": 32, "p90": 34}),
                )
                for stamp, draws, projected in revisions:
                    snapshot = {
                        "leagueId": "1", "rosterId": "7", "modelVersion": "m1",
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [{
                            "gameId": "g1", "date": "2026-12-01", "week": 8,
                            "issuedAt": stamp, "tipoff": tipoff,
                            "forecastBasis": "assumes_playing", "_draws": draws,
                            "projectedFpts": projected,
                        }]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               ("1", "7", stamp, pack(snapshot)))
                # Pending inputs are stored before the final exists and survive
                # snapshot expiry and repeated refreshes.
                pending = update_scorecard(db, "1", now=utc())
                self.assertEqual(pending["written"], 0)
                self.assertEqual(pending["pendingInputs"], 2)
                db.execute("DELETE FROM snapshots")
                retained = update_scorecard(db, "1", now=utc())
                self.assertEqual(retained["written"], 0)
                self.assertEqual(retained["pendingInputs"], 2)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM scorecard_inputs").fetchone()[0], 2)
                # A final imported after snapshot expiry still grades both revisions.
                _save_appearances(db, [target], "2026-12-03T00:00:00+00:00")
                graded = update_scorecard(db, "1", now=utc())
                self.assertEqual(graded["written"], 2)
                default = scorecard(db, "1")
                self.assertEqual(default["recordCount"], 1)
                self.assertAlmostEqual(default["models"][0]["medianMae"], 6.0)
                self.assertEqual(default["thresholds"][0]["cutoff"],
                                 "2026-11-26T12:00:00+00:00")
                # A 36-hour minimum selects the 120-hour revision after both
                # source snapshots have expired.
                early = scorecard(db, "1", min_lead_hours=36)
                self.assertEqual(early["recordCount"], 1)
                self.assertAlmostEqual(early["models"][0]["medianMae"], 3.0)
                evaluated = evaluate(db, "1", min_lead_hours=36)
                self.assertEqual(evaluated["models"][0]["playedGames"], 1)
                self.assertAlmostEqual(evaluated["models"][0]["medianMae"], 3.0)
            finally:
                db.close()


    def test_scorecard_freezes_grid_at_cutoff_before_later_results(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "cutoff.db")
            try:
                history = [
                    dict(game_row("2026-11-29", pts=pts), player=f"h{i}",
                         game=f"h{i}")
                    for i, pts in enumerate((10, 20, 30, 40))
                ]
                _save_appearances(db, history, "2026-11-30T00:00:00+00:00")
                # Known only after the forecast cutoff: must not pick the grid.
                late_known = dict(game_row("2026-11-28", pts=99), player="hlate",
                                  game="hlate")
                _save_appearances(db, [late_known], "2026-12-02T00:00:00+00:00")
                target = dict(game_row("2026-12-01", pts=25), player="p1", game="g1")
                _save_appearances(db, [target], "2026-12-02T00:00:00+00:00")
                snapshot = {
                    "leagueId": "1", "rosterId": "7", "modelVersion": "m1",
                    "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                    "roster": [{"playerId": "p1"}],
                    "forecasts": {"p1": [{
                        "gameId": "g1", "date": "2026-12-01", "week": 8,
                        "issuedAt": "2026-11-30T12:00:00+00:00",
                        "tipoff": "2026-12-01T12:00:00+00:00",
                        "forecastBasis": "assumes_playing", "_draws": [25, 26],
                        "projectedFpts": {"p10": 15, "p25": 20, "p50": 25,
                                          "p75": 30, "p90": 35},
                    }]},
                }
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "7", "2026-11-30T12:00:00+00:00", pack(snapshot)))
                update_scorecard(db, "1", now=utc())
                first = scorecard(db, "1")["thresholds"][0]
                self.assertEqual(first["cutoff"], "2026-11-30T12:00:00+00:00")
                self.assertEqual(first["basedThrough"], "2026-11-29")
                self.assertEqual(first["scores"][0], 25)
                # Adding December 5 results cannot move the cutoff or grid for
                # the December 1 forecast.
                _save_appearances(
                    db, [dict(game_row("2026-12-05", pts=120), player="later",
                              game="later")],
                    "2026-12-06T00:00:00+00:00")
                update_scorecard(db, "1", now=utc())
                second = scorecard(db, "1")["thresholds"][0]
                self.assertEqual(second, first)
                # A fresh league computing the grid after Dec 5 exists still
                # excludes results on/after the cutoff and late-known history.
                snapshot.update({"leagueId": "2", "rosterId": "8"})
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("2", "8", "2026-11-30T12:00:00+00:00", pack(snapshot)))
                update_scorecard(db, "2", now=utc())
                fresh = scorecard(db, "2")["thresholds"][0]
                self.assertEqual(fresh["scores"], first["scores"])
                self.assertEqual(fresh["basedThrough"], "2026-11-29")
                self.assertEqual(fresh["cutoff"], "2026-11-30T12:00:00+00:00")
            finally:
                db.close()


    def test_unresolved_and_partial_rosters_filter_scorecard_grading(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "rosters.db")
            try:
                target = dict(game_row("2026-12-01", pts=25), player="off",
                              game="g-off")
                _save_appearances(db, [target], "2026-12-02T00:00:00+00:00")
                def snapshot(league, roster_id, roster, players):
                    return {
                        "leagueId": league, "rosterId": roster_id,
                        "modelVersion": "m1", "scoringVersion": "s1",
                        "scoringWeights": {"pts": 1}, "roster": roster,
                        "forecasts": {
                            player: [{
                                "gameId": f"g-{player}", "date": "2026-12-01",
                                "week": 8, "issuedAt": "2026-11-30T12:00:00+00:00",
                                "tipoff": "2026-12-01T12:00:00+00:00",
                                "forecastBasis": "assumes_playing",
                                "_draws": [25, 26],
                                "projectedFpts": {"p10": 15, "p25": 20, "p50": 25,
                                                  "p75": 30, "p90": 35},
                            }] for player in players},
                    }
                unresolved = snapshot(
                    "u", "7", [{"playerId": None, "sleeperId": "s1"}], ["off"])
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("u", "7", "2026-11-30T12:00:00+00:00", pack(unresolved)))
                result = update_scorecard(db, "u", now=utc())
                self.assertEqual(result["written"], 0)
                self.assertEqual(result["pendingInputs"], 0)
                self.assertEqual(scorecard(db, "u")["recordCount"], 0)
                self.assertEqual(evaluate(db, "u")["models"], [])

                resolved = dict(game_row("2026-12-01", pts=25), player="p1",
                                game="g-p1")
                _save_appearances(db, [resolved], "2026-12-02T00:00:00+00:00")
                partial = snapshot(
                    "p", "9", [{"playerId": "p1", "sleeperId": "s1"},
                               {"playerId": None, "sleeperId": "s2"}], ["p1", "off"])
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("p", "9", "2026-11-30T12:00:00+00:00", pack(partial)))
                result = update_scorecard(db, "p", now=utc())
                self.assertEqual(result["written"], 1)
                self.assertEqual(result["pendingInputs"], 0)
                players = [row[0] for row in db.execute(
                    "SELECT player FROM scorecard_records WHERE league='p'")]
                self.assertEqual(players, ["p1"])
                graded = scorecard(db, "p")
                self.assertEqual(graded["recordCount"], 1)
                self.assertEqual(evaluate(db, "p")["models"][0]["playedGames"], 1)
            finally:
                db.close()


    def test_matched_comparisons_require_comparable_lead_times(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "matched.db")
            try:
                target = dict(game_row("2026-12-01", pts=25), player="p1",
                              game="g1")
                _save_appearances(db, [target], "2026-12-02T00:00:00+00:00")
                tipoff = "2026-12-01T12:00:00+00:00"
                def add_snapshot(league, model, stamp):
                    snapshot = {
                        "leagueId": league, "rosterId": "7", "modelVersion": model,
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [{
                            "gameId": "g1", "date": "2026-12-01", "week": 8,
                            "issuedAt": stamp, "tipoff": tipoff,
                            "forecastBasis": "assumes_playing",
                            "_draws": [25, 26],
                            "projectedFpts": {"p10": 15, "p25": 20, "p50": 25,
                                              "p75": 30, "p90": 35},
                        }]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               (league, "7", stamp, pack(snapshot)))
                # Near-tip (2h) vs five-day-out (120h) are not comparable.
                add_snapshot("mismatch", "nearTip", "2026-12-01T10:00:00+00:00")
                add_snapshot("mismatch", "early", "2026-11-26T12:00:00+00:00")
                update_scorecard(db, "mismatch", now=utc())
                scored = scorecard(db, "mismatch")
                evaluated = evaluate(db, "mismatch")
                self.assertEqual(scored["matchedComparisons"], [])
                self.assertEqual(evaluated["matchedComparisons"], [])
                self.assertEqual(scored["matchedComparisonLeadWindowHours"], 24.0)
                self.assertEqual(evaluated["matchedComparisonLeadWindowHours"], 24.0)
                self.assertIn("24 hours", scored["matchedComparisonRule"])
                self.assertIn("24 hours", evaluated["matchedComparisonRule"])
                self.assertEqual(len(scored["models"]), 2)
                self.assertEqual(len(evaluated["models"]), 2)
                # Twelve hours apart is inside the 24-hour matching window.
                add_snapshot("close", "nearTip", "2026-12-01T00:00:00+00:00")
                add_snapshot("close", "early", "2026-11-30T12:00:00+00:00")
                update_scorecard(db, "close", now=utc())
                for output in (scorecard(db, "close"), evaluate(db, "close")):
                    self.assertEqual(len(output["matchedComparisons"]), 1)
                    comparison = output["matchedComparisons"][0]
                    self.assertEqual(comparison["matchedRecords"], 1)
                    self.assertEqual(comparison["leadTimeWindowHours"], 24.0)
                    self.assertEqual(comparison["maxMatchedLeadDifferenceHours"], 12.0)
                    self.assertEqual({item["modelVersion"]
                                      for item in comparison["models"]},
                                     {"nearTip", "early"})
            finally:
                db.close()


    def test_recent_box_final_has_counts_without_unverified_stints(self):
        d = {"minutes": "PT31M18.00S", "points": 17, "fieldGoalsMade": 6, "fieldGoalsAttempted": 11,
             "threePointersMade": 1, "threePointersAttempted": 3, "freeThrowsMade": 4, "freeThrowsAttempted": 4,
             "reboundsOffensive": 1, "reboundsDefensive": 2, "assists": 5, "steals": 2, "blocks": 0,
             "turnovers": 1, "foulsPersonal": 2}
        game = {"game": {"gameId": "g", "gameStatus": 3, "homeTeam": {"teamId": "1", "players": [
            {"personId": "2", "played": "1", "starter": "1", "statistics": d}
        ]}, "awayTeam": {"teamId": "3", "players": [{"personId": "4", "played": "0"}]}}}
        played, dnp = final_box_records(game, {"id": "g", "date": "2026-12-03"})
        self.assertAlmostEqual(played["min"], 31.3)
        self.assertEqual(played["fta"], 4)
        self.assertNotIn("quarter", played)
        self.assertEqual(dnp["min"], 0)


    def test_official_status_revision_excludes_older_forecast_before_and_after_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "status-revisions.db")
            try:
                target = dict(game_row("2026-12-01", pts=25), player="p1", game="g1")
                _save_appearances(db, [target], "2026-12-02T00:00:00+00:00")
                tipoff = "2026-12-01T12:00:00+00:00"
                early = "2026-11-26T12:00:00+00:00"   # 120 hours before tipoff
                late = "2026-12-01T10:00:00+00:00"    # 2 hours before tipoff

                def add_snapshot(stamp, basis, draws):
                    game = {
                        "gameId": "g1", "date": "2026-12-01", "week": 8,
                        "issuedAt": stamp, "tipoff": tipoff, "forecastBasis": basis,
                        "projectedFpts": {"p10": 15, "p25": 20, "p50": 22,
                                          "p75": 24, "p90": 27},
                    }
                    if draws is not None:
                        game["_draws"] = draws
                    snapshot = {
                        "leagueId": "1", "rosterId": "7", "modelVersion": "m1",
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [game]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               ("1", "7", stamp, pack(snapshot)))

                add_snapshot(early, "assumes_playing", [20, 24])
                add_snapshot(late, "official_status_zero", None)
                update_scorecard(db, "1", now=utc())
                persisted = dict(db.execute(
                    "SELECT issued_at, forecast_basis FROM scorecard_inputs").fetchall())
                self.assertEqual(persisted[early], "assumes_playing")
                self.assertEqual(persisted[late], "official_status_zero")

                def assert_excluded(label):
                    scored = scorecard(db, "1")
                    self.assertEqual(scored["recordCount"], 0, label)
                    self.assertEqual(scored["models"], [], label)
                    evaluated = evaluate(db, "1")
                    self.assertEqual(evaluated["models"], [], label)
                    self.assertEqual(evaluated["statusZeroExcluded"], 1, label)

                assert_excluded("before expiry")
                db.execute("DELETE FROM snapshots")
                assert_excluded("after expiry")

                scored_early = scorecard(db, "1", min_lead_hours=36)
                evaluated_early = evaluate(db, "1", min_lead_hours=36)
                self.assertEqual(scored_early["recordCount"], 1)
                self.assertAlmostEqual(scored_early["models"][0]["medianMae"], 3.0)
                self.assertEqual(evaluated_early["models"][0]["playedGames"], 1)
                self.assertAlmostEqual(evaluated_early["models"][0]["medianMae"], 3.0)
                self.assertEqual(evaluated_early["statusZeroExcluded"], 0)
            finally:
                db.close()


    def test_threshold_grid_uses_box_score_version_known_at_cutoff(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "box-revisions.db")
            try:
                history = [
                    dict(game_row("2026-11-29", pts=pts), player=f"h{index}", game=f"h{index}")
                    for index, pts in enumerate((10, 20, 30, 40))
                ]
                _save_appearances(db, history, "2026-11-29T12:00:00+00:00")

                def add_league(league):
                    snapshot = {
                        "leagueId": league, "rosterId": "7", "modelVersion": "m1",
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [{
                            "gameId": "g1", "date": "2026-12-01", "week": 8,
                            "issuedAt": "2026-11-30T12:00:00+00:00",
                            "tipoff": "2026-12-01T12:00:00+00:00",
                            "forecastBasis": "assumes_playing", "_draws": [25, 26],
                            "projectedFpts": {"p10": 15, "p25": 20, "p50": 25,
                                              "p75": 30, "p90": 35},
                        }]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               (league, "7", "2026-11-30T12:00:00+00:00", pack(snapshot)))
                    update_scorecard(db, league, now=utc())
                    return scorecard(db, league)["thresholds"][0]

                first = add_league("1")
                self.assertEqual(first["scores"], score_thresholds([10, 20, 30, 40]))
                self.assertEqual(first["basis"], "historical_quantiles")
                self.assertEqual(first["basedThrough"], "2026-11-29")
                self.assertEqual(first["cutoff"], "2026-11-30T12:00:00+00:00")
                # A correction published after the cutoff leaves the grid for a
                # newly reconstructed league unchanged by using the retained
                # pre-cutoff version.
                _save_appearances(db, [with_pts(history[0], 100)], "2026-12-01T12:00:00+00:00")
                self.assertEqual(scorecard(db, "1")["thresholds"][0], first)
                fresh = add_league("2")
                self.assertEqual(fresh, first)
                # A correction published before the cutoff supplies the revised
                # score, while an appearance first published after the cutoff
                # is excluded.
                _save_appearances(db, [with_pts(history[3], 200)], "2026-11-30T11:00:00+00:00")
                late_row = dict(game_row("2026-11-28", pts=500), player="late", game="late")
                _save_appearances(db, [late_row], "2026-12-01T15:00:00+00:00")
                revised = add_league("3")
                self.assertEqual(revised["scores"], score_thresholds([10, 20, 30, 200]))
                self.assertEqual(revised["basedThrough"], "2026-11-29")
            finally:
                db.close()


    def test_matched_comparisons_search_retained_revisions_for_comparable_leads(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "matched-revisions.db")
            try:
                target = dict(game_row("2026-12-01", pts=25), player="p1", game="g1")
                _save_appearances(db, [target], "2026-12-02T00:00:00+00:00")
                tipoff = "2026-12-01T12:00:00+00:00"

                def add_snapshot(model, stamp, p50):
                    snapshot = {
                        "leagueId": "revisions", "rosterId": "7", "modelVersion": model,
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [{
                            "gameId": "g1", "date": "2026-12-01", "week": 8,
                            "issuedAt": stamp, "tipoff": tipoff,
                            "forecastBasis": "assumes_playing",
                            "_draws": [p50 - 1, p50 + 1],
                            "projectedFpts": {"p10": p50 - 5, "p25": p50 - 2, "p50": p50,
                                              "p75": p50 + 2, "p90": p50 + 5},
                        }]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               ("revisions", "7", stamp, pack(snapshot)))

                add_snapshot("modelA", "2026-11-26T12:00:00+00:00", 20)   # 120h lead
                add_snapshot("modelA", "2026-12-01T10:00:00+00:00", 35)   # 2h lead
                add_snapshot("modelB", "2026-11-26T13:00:00+00:00", 24)   # 119h lead
                update_scorecard(db, "revisions", now=utc())

                for output in (scorecard(db, "revisions"), evaluate(db, "revisions")):
                    overall = {item["modelVersion"]: item for item in output["models"]}
                    # Individual summaries keep each model's latest revision.
                    self.assertEqual(overall["modelA"]["medianMae"], 10.0)
                    self.assertEqual(overall["modelB"]["medianMae"], 1.0)
                    self.assertEqual(len(output["matchedComparisons"]), 1)
                    comparison = output["matchedComparisons"][0]
                    self.assertEqual(comparison["matchedRecords"], 1)
                    self.assertEqual(comparison["matchedPlayerGames"], 1)
                    self.assertEqual(comparison["matchedModelRecords"], 2)
                    self.assertEqual(comparison["excludedForLeadMismatch"], 0)
                    self.assertAlmostEqual(comparison["maxMatchedLeadDifferenceHours"], 1.0)
                    matched = {item["modelVersion"]: item for item in comparison["models"]}
                    # Matching finds modelA's retained 120h revision one hour
                    # from modelB's 119h revision despite modelA's newer 2h one.
                    self.assertAlmostEqual(matched["modelA"]["medianMae"], 5.0)
                    self.assertAlmostEqual(matched["modelB"]["medianMae"], 1.0)

                for output in (scorecard(db, "revisions", min_lead_hours=36),
                               evaluate(db, "revisions", min_lead_hours=36)):
                    overall = {item["modelVersion"]: item for item in output["models"]}
                    self.assertEqual(overall["modelA"]["medianMae"], 5.0)
                    self.assertEqual(overall["modelB"]["medianMae"], 1.0)
                    self.assertEqual(len(output["matchedComparisons"]), 1)
                    self.assertAlmostEqual(
                        output["matchedComparisons"][0]["maxMatchedLeadDifferenceHours"], 1.0)
            finally:
                db.close()


    def test_scorecard_date_filters_apply_after_cross_date_revision_resolution(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "rescheduled.db")
            try:
                history = dict(game_row("2026-11-29", pts=12), player="h1", game="h1")
                _save_appearances(db, [history], "2026-11-29T12:00:00+00:00")
                # The final is dated December 8, after the game moved, while the
                # earlier played forecast was issued and saved for December 5.
                target = dict(game_row("2026-12-08", pts=25), player="p1", game="g1")
                _save_appearances(db, [target], "2026-12-09T00:00:00+00:00")
                early = "2026-12-03T12:00:00+00:00"    # 48h before Dec 5 tipoff
                late = "2026-12-08T10:00:00+00:00"     # 2h before Dec 8 tipoff
                for stamp, date_text, tipoff, basis, draws in (
                        (early, "2026-12-05", "2026-12-05T12:00:00+00:00",
                         "assumes_playing", [25, 26]),
                        (late, "2026-12-08", "2026-12-08T12:00:00+00:00",
                         "official_status_zero", None)):
                    game = {
                        "gameId": "g1", "date": date_text, "week": 8,
                        "issuedAt": stamp, "tipoff": tipoff, "forecastBasis": basis,
                        "projectedFpts": {"p10": 15, "p25": 20, "p50": 25,
                                          "p75": 30, "p90": 35},
                    }
                    if draws is not None:
                        game["_draws"] = draws
                    snapshot = {
                        "leagueId": "1", "rosterId": "7", "modelVersion": "m1",
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [game]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               ("1", "7", stamp, pack(snapshot)))
                self.assertEqual(update_scorecard(db, "1", now=utc())["written"], 1)
                self.assertEqual(
                    db.execute("SELECT date FROM scorecard_records").fetchall(),
                    [("2026-12-05",)])

                def assert_default_excluded(label):
                    self.assertEqual(scorecard(db, "1")["recordCount"], 0, label)
                    self.assertEqual(
                        scorecard(db, "1", start="2026-12-05",
                                  end="2026-12-05")["recordCount"], 0, label)
                    self.assertEqual(
                        scorecard(db, "1", start="2026-12-08",
                                  end="2026-12-08")["recordCount"], 0, label)
                    evaluated = evaluate(db, "1")
                    self.assertEqual(evaluated["models"], [], label)
                    self.assertEqual(evaluated["statusZeroExcluded"], 1, label)

                def assert_earlier_selected(label):
                    self.assertEqual(scorecard(db, "1", min_lead_hours=36)
                                     ["recordCount"], 1, label)
                    # The resolved earlier forecast keeps its December 5 record
                    # date, so date filters follow the resolved record.
                    self.assertEqual(
                        scorecard(db, "1", min_lead_hours=36, start="2026-12-05",
                                  end="2026-12-05")["recordCount"], 1, label)
                    self.assertEqual(
                        scorecard(db, "1", min_lead_hours=36, start="2026-12-08",
                                  end="2026-12-08")["recordCount"], 0, label)
                    evaluated = evaluate(db, "1", min_lead_hours=36)
                    self.assertEqual(evaluated["models"][0]["playedGames"], 1, label)
                    self.assertEqual(evaluated["statusZeroExcluded"], 0, label)

                assert_default_excluded("before expiry")
                assert_earlier_selected("before expiry")
                db.execute("DELETE FROM snapshots")
                assert_default_excluded("after expiry")
                assert_earlier_selected("after expiry")

                # Task 5 resolver seam: canonical game date/week is applied to
                # the resolved result. Passing it on refresh persists it on the
                # saved grade, after which read-side filters see the game on its
                # resolved December 8 date.
                calls = []
                def resolver(database, game_id, saved):
                    calls.append((database, game_id, dict(saved)))
                    return {"date": "2026-12-08", "week": 9}

                resolved = scorecard(db, "1", min_lead_hours=36,
                                     start="2026-12-08", end="2026-12-08",
                                     game_resolver=resolver)
                self.assertEqual(resolved["recordCount"], 1)
                self.assertEqual(
                    scorecard(db, "1", min_lead_hours=36, start="2026-12-05",
                              end="2026-12-05", game_resolver=resolver)["recordCount"], 0)
                self.assertTrue(any(game_id == "g1" and saved["date"] == "2026-12-05"
                                    and saved["week"] == 8 for _, game_id, saved in calls))
                self.assertEqual(evaluate(db, "1", min_lead_hours=36,
                                          game_resolver=resolver)["models"][0]["playedGames"], 1)

                update_scorecard(db, "1", now=utc(), game_resolver=resolver)
                self.assertEqual(
                    db.execute("SELECT date, week FROM scorecard_records").fetchall(),
                    [("2026-12-08", 9)])
                self.assertEqual(
                    scorecard(db, "1", min_lead_hours=36, start="2026-12-08",
                              end="2026-12-08")["recordCount"], 1)
                assert_default_excluded("resolved")
            finally:
                db.close()


    def test_scorecard_dnp_correction_clears_grade_and_played_correction_restores_it(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "dnp.db")
            try:
                history = dict(game_row("2026-11-29", pts=12), player="h1", game="h1")
                _save_appearances(db, [history], "2026-11-29T12:00:00+00:00")
                target = dict(game_row("2026-12-01", pts=25), player="p1", game="g1")
                _save_appearances(db, [target], "2026-12-02T03:00:00+00:00")
                stamp = "2026-11-30T12:00:00+00:00"
                snapshot = {
                    "leagueId": "1", "rosterId": "7", "modelVersion": "m1",
                    "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                    "roster": [{"playerId": "p1"}],
                    "forecasts": {"p1": [{
                        "gameId": "g1", "date": "2026-12-01", "week": 8,
                        "issuedAt": stamp, "tipoff": "2026-12-01T12:00:00+00:00",
                        "forecastBasis": "assumes_playing", "_draws": [25, 26],
                        "projectedFpts": {"p10": 15, "p25": 20, "p50": 25,
                                          "p75": 30, "p90": 35},
                    }]},
                }
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "7", stamp, pack(snapshot)))
                self.assertEqual(update_scorecard(db, "1", now=utc())["written"], 1)
                self.assertEqual(scorecard(db, "1")["recordCount"], 1)
                self.assertEqual(evaluate(db, "1")["models"][0]["playedGames"], 1)

                dnp = zero_counts(target, min=0, status="dnp")
                _save_appearances(db, [dnp], "2026-12-03T00:00:00+00:00")
                # Read-time exclusion is defensive even before a refresh.
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(evaluate(db, "1")["models"], [])
                refreshed = update_scorecard(db, "1", now=utc())
                self.assertEqual(refreshed["written"], 0)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM scorecard_inputs").fetchone()[0], 1)
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["models"], [])
                self.assertEqual(evaluated["nonAppearancesExcluded"], 1)

                # Excluding the DNP persists after snapshot expiry and repeated
                # refreshes while the forecast inputs remain available.
                db.execute("DELETE FROM snapshots")
                update_scorecard(db, "1", now=utc())
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM scorecard_inputs").fetchone()[0], 1)
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["models"], [])
                self.assertEqual(evaluated["nonAppearancesExcluded"], 1)

                # A verified correction back to played restores one grade.
                _save_appearances(db, [target], "2026-12-04T00:00:00+00:00")
                restored = update_scorecard(db, "1", now=utc())
                self.assertEqual(restored["written"], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM scorecard_inputs").fetchone()[0], 1)
                self.assertEqual(scorecard(db, "1")["recordCount"], 1)
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["models"][0]["playedGames"], 1)
                self.assertEqual(evaluated["nonAppearancesExcluded"], 0)
            finally:
                db.close()


    def test_unfrozen_grid_evidence_is_preserved_before_pruning(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "grid-evidence.db")
            try:
                from .scorecard import (_grid_for, _persist_snapshot_inputs,
                                        prune_appearance_revisions)
                history = dict(game_row("2026-11-30", pts=12), player="h1", game="h1")
                _save_appearances(db, [history], "2026-11-30T15:00:00+00:00")
                target = dict(game_row("2026-12-02", pts=25), player="p1", game="g1")
                _save_appearances(db, [target], "2026-12-03T00:00:00+00:00")
                early_cutoff = "2026-11-30T12:00:00+00:00"
                later_cutoff = "2026-12-01T10:00:00+00:00"
                tipoff = "2026-12-02T12:00:00+00:00"

                def add_snapshot(league, stamp):
                    snapshot = {
                        "leagueId": league, "rosterId": "7", "modelVersion": "m1",
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [{
                            "gameId": "g1", "date": "2026-12-02", "week": 8,
                            "issuedAt": stamp, "tipoff": tipoff,
                            "forecastBasis": "assumes_playing", "_draws": [25, 26],
                            "projectedFpts": {"p10": 15, "p25": 20, "p50": 25,
                                              "p75": 30, "p90": 35},
                        }]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               (league, "7", stamp, pack(snapshot)))

                # A frozen grid for one league stays intact, while the unfrozen
                # league has two forecast origins; only the later cutoff sees
                # the November 30 history.
                add_snapshot("frozen", later_cutoff)
                update_scorecard(db, "frozen", now=utc())
                frozen_first = scorecard(db, "frozen")["thresholds"][0]
                self.assertEqual(frozen_first["scores"], [12.0])
                add_snapshot("unfrozen", early_cutoff)
                add_snapshot("unfrozen", later_cutoff)
                self.assertEqual(_persist_snapshot_inputs(db, "unfrozen"), 2)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM scorecard_thresholds WHERE league='unfrozen'")
                    .fetchone()[0], 0)
                self.assertEqual(
                    db.execute("""SELECT COUNT(*) FROM scorecard_grid_evidence
                                  WHERE league='unfrozen'""").fetchone()[0], 0)

                # Late correction after both cutoffs, then snapshot expiry. The
                # retained box-score version covers both unfrozen grid cutoffs.
                _save_appearances(db, [with_pts(history, 99)],
                                  "2026-12-02T00:00:00+00:00")
                db.execute("DELETE FROM snapshots")
                newer = "2026-12-03T00:00:00+00:00"
                add_snapshot("newer", newer)
                self.assertEqual(prune_appearance_revisions(db), 1)
                evidence = db.execute(
                    "SELECT cutoff FROM scorecard_grid_evidence WHERE league='unfrozen'"
                ).fetchall()
                self.assertIn((later_cutoff,), evidence)
                self.assertIn((early_cutoff,), evidence)
                # Simulated opt-in maintenance hook: cutoff evidence alone is
                # sufficient if all box-score revisions are later removed.
                db.execute("DELETE FROM appearance_revisions")
                later = _grid_for(db, "unfrozen", "s1", {"pts": 1}, later_cutoff,
                                  persist=False, now=utc())
                self.assertEqual(later["scores"], [12.0])
                self.assertEqual(later["basis"], "historical_quantiles")
                self.assertEqual(later["basedThrough"], "2026-11-30")
                self.assertFalse(later["incompleteHistory"])
                early = _grid_for(db, "unfrozen", "s1", {"pts": 1}, early_cutoff,
                                  persist=False, now=utc())
                self.assertEqual(early["basis"], "fallback_no_earlier_scores")
                self.assertFalse(early["incompleteHistory"])
                # The previously frozen league grid is unchanged after pruning.
                self.assertEqual(scorecard(db, "frozen")["thresholds"][0], frozen_first)
            finally:
                db.close()


    def test_expired_grid_evidence_reports_incomplete_history_explicitly(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "grid-missing.db")
            try:
                from .scorecard import FALLBACK_THRESHOLDS, _grid_for, prune_appearance_revisions
                history = dict(game_row("2026-11-29", pts=12), player="h1", game="h1")
                _save_appearances(db, [history], "2026-11-29T12:00:00+00:00")
                _save_appearances(db, [with_pts(history, 99)],
                                  "2026-12-01T12:00:00+00:00")
                snapshot = {
                    "leagueId": "newer", "rosterId": "7", "modelVersion": "m1",
                    "scoringVersion": "s1", "scoringWeights": {"pts": 1},
                    "roster": [{"playerId": "p1"}],
                    "forecasts": {"p1": [{
                        "gameId": "g2", "date": "2026-12-04", "week": 9,
                        "issuedAt": "2026-12-03T00:00:00+00:00",
                        "tipoff": "2026-12-04T12:00:00+00:00",
                        "forecastBasis": "assumes_playing", "_draws": [25, 26],
                        "projectedFpts": {"p10": 15, "p25": 20, "p50": 25,
                                          "p75": 30, "p90": 35},
                    }]},
                }
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("newer", "7", "2026-12-03T00:00:00+00:00", pack(snapshot)))
                self.assertEqual(prune_appearance_revisions(db), 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0], 0)
                cutoff = "2026-11-30T12:00:00+00:00"
                grid = _grid_for(db, "missing", "s1", {"pts": 1}, cutoff,
                                 persist=True, now=utc())
                missing = [{"game": "h1", "player": "h1", "date": "2026-11-29"}]
                self.assertEqual(grid["scores"], [float(value)
                                                  for value in FALLBACK_THRESHOLDS])
                self.assertEqual(grid["basis"], "incomplete_history")
                self.assertTrue(grid["incompleteHistory"])
                self.assertEqual(grid["missingEvidence"], missing)
                self.assertEqual(grid["missingEvidenceCount"], 1)
                reported = scorecard(db, "missing")["thresholds"][0]
                self.assertEqual(reported["scores"], grid["scores"])
                self.assertEqual(reported["basis"], "incomplete_history")
                self.assertTrue(reported["incompleteHistory"])
                self.assertEqual(reported["missingEvidence"], missing)
                self.assertEqual(reported["missingEvidenceCount"], 1)
            finally:
                db.close()


class ScheduleAndGradingTest(unittest.TestCase):
    def test_schema_migration_is_idempotent_and_boundaries_validate(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "schedule.db")
            try:
                schedule.migrate(db)
                schedule.migrate(db)
                revision_columns = {row[1] for row in db.execute(
                    "PRAGMA table_info(schedule_revisions)")}
                boundary_columns = {row[1] for row in db.execute(
                    "PRAGMA table_info(matchup_week_boundaries)")}
                self.assertTrue({"revision_id", "source", "known_from", "season",
                                 "payload_hash"}.issubset(revision_columns))
                self.assertTrue({"league", "season", "week", "start_at", "end_at",
                                 "source", "verified", "revision_id"}.issubset(boundary_columns))
                rows = schedule.normalize_boundaries([
                    {"week": 1, "startAt": "2026-12-07T01:00:00+01:00",
                     "endAt": "2026-12-14T01:00:00+01:00", "source": "synthetic_local_fixture"},
                    {"week": 2, "startAt": "2026-12-14T00:00:00Z",
                     "endAt": "2026-12-21T00:00:00Z", "source": "synthetic_local_fixture"},
                ], league="1", season="2026")
                self.assertEqual(rows[0]["startAt"], "2026-12-07T00:00:00+00:00")
                self.assertEqual(rows[0]["endAt"], "2026-12-14T00:00:00+00:00")
                self.assertEqual(
                    schedule.week_for_timestamp(rows, "2026-12-07T00:00:00Z")["week"], 1)
                self.assertEqual(
                    schedule.week_for_timestamp(rows, "2026-12-14T00:00:00Z")["week"], 2)
                self.assertIsNone(schedule.week_for_timestamp(rows, "2026-12-21T00:00:00Z"))
                bad = [
                    [{"week": 0, "startAt": "2026-12-07T00:00:00Z",
                      "endAt": "2026-12-14T00:00:00Z", "source": "synthetic_local_fixture"}],
                    [{"week": 1, "startAt": "2026-12-07T00:00:00",
                      "endAt": "2026-12-14T00:00:00Z", "source": "synthetic_local_fixture"}],
                    [{"week": 1, "startAt": "2026-12-14T00:00:00Z",
                      "endAt": "2026-12-07T00:00:00Z", "source": "synthetic_local_fixture"}],
                    [{"week": 1, "startAt": "2026-12-07T00:00:00Z",
                      "endAt": "2026-12-14T00:00:00Z", "source": "synthetic_local_fixture"},
                     {"week": 2, "startAt": "2026-12-13T00:00:00Z",
                      "endAt": "2026-12-21T00:00:00Z", "source": "synthetic_local_fixture"}],
                    [{"week": 1, "startAt": "2026-12-07T00:00:00Z",
                      "endAt": "2026-12-14T00:00:00Z", "source": "synthetic_local_fixture"},
                     {"week": 2, "startAt": "2026-12-15T00:00:00Z",
                      "endAt": "2026-12-21T00:00:00Z", "source": "synthetic_local_fixture"}],
                    [{"week": 1, "startAt": "2026-12-07T00:00:00Z",
                      "endAt": "2026-12-14T00:00:00Z", "source": "synthetic_local_fixture"},
                     {"week": 1, "startAt": "2026-12-14T00:00:00Z",
                      "endAt": "2026-12-21T00:00:00Z", "source": "synthetic_local_fixture"}],
                    [{"week": 1, "startAt": "2026-12-07T00:00:00Z",
                      "endAt": "2026-12-14T00:00:00Z", "source": "synthetic_local_fixture",
                      "verified": True}],
                ]
                for payload in bad:
                    with self.assertRaises(ValueError):
                        schedule.normalize_boundaries(payload)
                fixture = load_task5_fixture("boundaries_week8_week9.json")
                fixture_league = fixture["leagueId"]
                revision = schedule.import_boundaries(
                    db, league=fixture_league, season="2026", boundaries=fixture["boundaries"],
                    known_from="2026-12-01T00:00:00Z")
                self.assertFalse(any(row["verified"] for row in revision["boundaries"]))
                schedule.import_boundaries(
                    db, league=fixture_league, season="2026", boundaries=fixture["boundaries"],
                    known_from="2026-12-01T00:00:00Z")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM matchup_week_boundaries").fetchone()[0], 2)
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league="1", season="2026", boundaries=fixture["boundaries"],
                        known_from="2026-12-01T00:00:00Z")
                verified_rows = [
                    {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                     "endAt": "2026-12-14T00:00:00Z", "verified": True},
                    {"week": 9, "startAt": "2026-12-14T00:00:00Z",
                     "endAt": "2026-12-21T00:00:00Z", "verified": True},
                ]
                verified = schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=verified_rows,
                    known_from="2026-12-10T00:00:00Z", source="sleeper_matchup_calendar",
                    verified=True)
                self.assertTrue(all(row["verified"] for row in verified["boundaries"]))
                old = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff="2026-12-05T00:00:00Z")
                self.assertIsNone(old)
                old_fixture = schedule.boundary_revision_for_cutoff(
                    db, league=fixture_league, season="2026", cutoff="2026-12-05T00:00:00Z")
                self.assertFalse(old_fixture["verified"])
                new = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff="2026-12-11T00:00:00Z")
                self.assertTrue(new["verified"])
            finally:
                db.close()


    def test_nba_parser_preserves_ids_statuses_and_postponements(self):
        raw = load_task5_fixture("nba_schedule_raw.json")
        parsed = schedule.parse_nba_schedule(raw)
        games = {game["gameId"]: game for game in parsed["games"]}
        self.assertEqual(parsed["season"], "2026")
        self.assertIn("0022600805", games)
        self.assertEqual(str(games["0022600801"]["gameId"]), "0022600801")
        postponed = games["0022600805"]
        self.assertTrue(postponed["postponed"])
        self.assertEqual(postponed["postponedStatus"], "P")
        self.assertIsNone(postponed["tipoff"])
        self.assertIsNone(postponed["verifiedTipoff"])
        self.assertEqual(postponed["status"], 1)
        modified = copy.deepcopy(raw)
        target = modified["leagueSchedule"]["gameDates"][0]["games"][0]
        target["gameStatus"] = 3
        target["verifiedTipoff"] = "2026-12-08T00:35:00Z"
        with self.assertRaises(ValueError):
            schedule.parse_nba_schedule(modified, source="synthetic_local_fixture")
        official = schedule.parse_nba_schedule(modified, source="nba_official_record")
        official_game = next(game for game in official["games"]
                             if game["gameId"] == "0022600801")
        self.assertEqual(official_game["status"], 3)
        self.assertEqual(official_game["verifiedTipoff"], "2026-12-08T00:35:00+00:00")
        rollover = schedule.parse_nba_schedule(
            load_task5_fixture("nba_schedule_raw_2027.json"))
        self.assertEqual(rollover["season"], "2027")
        self.assertEqual(rollover["games"][0]["gameId"], "0022700001")


    def test_point_in_time_revisions_resolve_cross_week_changes_and_rollover(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "revisions.db")
            try:
                raw1 = load_task5_fixture("nba_schedule_raw.json")
                raw2 = load_task5_fixture("nba_schedule_raw_rev2.json")
                first = schedule.store_schedule_revision(
                    db, raw1, known_from="2026-12-01T00:00:00Z")
                second = schedule.store_schedule_revision(
                    db, raw2, known_from="2026-12-14T12:00:00Z")
                repeated = schedule.store_schedule_revision(
                    db, raw1, known_from="2026-12-01T00:00:00Z")
                self.assertEqual(first["revisionId"], repeated["revisionId"])
                self.assertNotEqual(first["revisionId"], second["revisionId"])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0], 2)
                boundaries = [
                    {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                     "endAt": "2026-12-14T00:00:00Z", "verified": True},
                    {"week": 9, "startAt": "2026-12-14T00:00:00Z",
                     "endAt": "2026-12-21T00:00:00Z", "verified": True},
                ]
                schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=boundaries,
                    known_from="2026-12-01T00:00:00Z", source="sleeper_matchup_calendar",
                    verified=True)
                saved = {"date": "2026-12-12", "week": 8,
                         "tipoff": "2026-12-12T22:00:00+00:00"}
                at_forecast = schedule.resolve_game(
                    db, "1", "0022600805", cutoff="2026-12-05T00:00:00Z", saved=saved)
                self.assertEqual(at_forecast["revisionId"], first["revisionId"])
                self.assertEqual(at_forecast["week"], 8)
                self.assertTrue(at_forecast["postponed"])
                self.assertFalse(at_forecast["timingVerified"])
                self.assertTrue(at_forecast["rescheduleUnresolved"])
                self.assertFalse(at_forecast["gradingEligible"])
                actual = schedule.resolve_game(
                    db, "1", "0022600805", saved=saved, actual=True)
                self.assertEqual(actual["revisionId"], second["revisionId"])
                self.assertEqual(actual["date"], "2026-12-15")
                self.assertEqual(actual["week"], 9)
                self.assertEqual(actual["weekAssignmentSource"], "sleeper_matchup_boundaries")
                self.assertTrue(actual["weekAssignmentVerified"])
                self.assertEqual(actual["tipoff"], "2026-12-15T22:00:00+00:00")
                self.assertEqual(actual["tipoffSource"], "scheduled_time_fallback")
                self.assertTrue(actual["scheduledTimeFallback"])
                self.assertFalse(actual["timingVerified"])
                self.assertTrue(actual["rescheduled"])
                self.assertFalse(actual["rescheduleUnresolved"])
                self.assertTrue(actual["gradingEligible"])
                self.assertEqual(actual["savedWeek"], 8)
                self.assertEqual(actual["savedDate"], "2026-12-12")
                changed_saved = {"date": "2026-12-11", "week": 8,
                                 "tipoff": "2026-12-11T23:00:00+00:00"}
                changed = schedule.resolve_game(
                    db, "1", "0022600806", saved=changed_saved, actual=True)
                self.assertEqual(changed["tipoff"], "2026-12-12T00:30:00+00:00")
                self.assertTrue(changed["rescheduled"])
                self.assertFalse(changed["timingVerified"])
                unresolved = schedule.resolve_game(
                    db, "1", "0022600902", saved={"date": "2026-12-16", "week": 9,
                                                  "tipoff": "2026-12-16T23:00:00+00:00"},
                    actual=True)
                self.assertIsNone(unresolved["verifiedTipoff"])
                self.assertFalse(unresolved["timingVerified"])
                self.assertTrue(unresolved["rescheduleUnresolved"])
                self.assertFalse(unresolved["gradingEligible"])
                official = copy.deepcopy(raw2)
                for group in official["leagueSchedule"]["gameDates"]:
                    for game in group["games"]:
                        if game["gameId"] == "0022600805":
                            game["verifiedTipoff"] = "2026-12-15T22:05:00Z"
                schedule.store_schedule_revision(
                    db, official, source="nba_official_record",
                    known_from="2026-12-16T12:00:00Z")
                verified = schedule.resolve_game(
                    db, "1", "0022600805", saved=saved, actual=True)
                self.assertEqual(verified["tipoff"], "2026-12-15T22:05:00+00:00")
                self.assertEqual(verified["tipoffSource"], "verified_actual_start")
                self.assertTrue(verified["timingVerified"])
                self.assertFalse(verified["scheduledTimeFallback"])

                schedule.store_schedule_revision(
                    db, load_task5_fixture("nba_schedule_raw_2027.json"),
                    known_from="2027-06-01T00:00:00Z")
                fixture_2027 = load_task5_fixture("boundaries_2027.json")
                verified_2027 = [
                    {key: value for key, value in row.items()
                     if key not in ("source", "verified", "leagueId")}
                    for row in fixture_2027["boundaries"]
                ]
                schedule.import_boundaries(
                    db, league=fixture_2027["leagueId"], season="2027",
                    boundaries=verified_2027,
                    known_from="2027-06-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                rollover = schedule.resolve_game(
                    db, fixture_2027["leagueId"], "0022700001",
                    cutoff="2027-06-02T00:00:00Z",
                    saved={"date": "2027-10-19", "week": 1,
                           "tipoff": "2027-10-19T23:00:00Z"})
                self.assertEqual(rollover["season"], "2027")
                self.assertEqual(rollover["week"], 1)
                self.assertTrue(rollover["weekAssignmentVerified"])
                before_import = schedule.resolve_game(
                    db, fixture_2027["leagueId"], "0022700001",
                    cutoff="2026-12-05T00:00:00Z",
                    saved={"date": "2027-10-19", "week": 1,
                           "tipoff": "2027-10-19T23:00:00Z"})
                self.assertIsNone(before_import["revisionId"])
                self.assertEqual(before_import["weekAssignmentSource"], "saved_snapshot_week")

                shortened = schedule.normalize_boundaries(
                    load_task5_fixture("boundaries_shortened_extended.json")["boundaries"])
                game = {"gameId": "test", "tipoff": "2026-12-13T12:00:00Z", "week": 8,
                        "weekAssignmentSource": "nba_schedule_week"}
                assigned = schedule.assign_game_week(game, shortened)
                self.assertEqual(assigned["week"], 9)
                self.assertEqual(assigned["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries_provisional")
                self.assertFalse(assigned["weekAssignmentVerified"])
            finally:
                db.close()


    def test_contract_fixture_import_and_legacy_fallback(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "contract.db")
            try:
                loaded = schedule.load_fixture(
                    db, TASK5_FIXTURES / "schedule_contract.json", league="1411448359499075584")
                self.assertEqual(loaded["scheduleVersion"], "task5-contract-2026-synthetic-r1")
                self.assertEqual(loaded["knownFrom"], "2026-12-06T12:00:00+00:00")
                self.assertEqual(loaded["games"], 3)
                self.assertEqual(loaded["boundaries"], 2)
                again = schedule.load_fixture(
                    db, TASK5_FIXTURES / "schedule_contract.json", league="1411448359499075584")
                self.assertEqual(again["scheduleVersion"], loaded["scheduleVersion"])
                state = schedule.schedule_state(
                    db, league="1411448359499075584", season="2026",
                    cutoff="2026-12-06T13:00:00Z")
                self.assertEqual(state["scheduleVersion"], loaded["scheduleVersion"])
                self.assertFalse(any(row["verified"] for row in state["boundaries"]))
                game = next(row for row in state["games"] if row["gameId"] == "0022600805")
                self.assertIsNone(game["tipoff"])
                self.assertFalse(game["weekAssignmentVerified"])
                boundary_only = schedule.load_fixture(
                    db, TASK5_FIXTURES / "boundaries_week8_week9.json",
                    league="1411448359499075584", known_from="2026-12-04T00:00:00Z")
                self.assertEqual(len(boundary_only["boundaries"]), 2)
                self.assertFalse(any(row["verified"] for row in boundary_only["boundaries"]))
                legacy = schedule.resolve_game(
                    db, "999", "g-legacy", actual=True,
                    saved={"date": "2026-12-01", "week": 8,
                           "tipoff": "2026-12-01T12:00:00+00:00"})
                self.assertEqual(legacy["date"], "2026-12-01")
                self.assertEqual(legacy["week"], 8)
                self.assertEqual(legacy["tipoffSource"], "saved_snapshot_fallback")
                self.assertFalse(legacy["timingVerified"])
                self.assertTrue(legacy["gradingEligible"])
            finally:
                db.close()


    def _schedule_db(self, tmp, name):
        db = connect(Path(tmp) / name)
        schedule.store_schedule_revision(
            db, load_task5_fixture("nba_schedule_raw.json"),
            known_from="2026-12-01T00:00:00Z")
        schedule.store_schedule_revision(
            db, load_task5_fixture("nba_schedule_raw_rev2.json"),
            known_from="2026-12-14T12:00:00Z")
        schedule.import_boundaries(
            db, league="1", season="2026",
            boundaries=[
                {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                 "endAt": "2026-12-14T00:00:00Z", "verified": True},
                {"week": 9, "startAt": "2026-12-14T00:00:00Z",
                 "endAt": "2026-12-21T00:00:00Z", "verified": True}],
            known_from="2026-12-01T00:00:00Z", source="sleeper_matchup_calendar",
            verified=True)
        return db


    def _add_snapshot(self, db, issued, players, *, game_id, date, week, tipoff,
                      basis="assumes_playing", draws=(25, 26)):
        forecasts = {}
        for player in players:
            game = {
                "gameId": game_id, "date": date, "week": week, "issuedAt": issued,
                "tipoff": tipoff, "forecastBasis": basis,
                "projectedFpts": {"p10": 15, "p25": 20, "p50": 25, "p75": 30, "p90": 35},
            }
            if draws is not None and basis == "assumes_playing":
                game["_draws"] = list(draws)
            forecasts[player] = [game]
        snapshot = {
            "leagueId": "1", "rosterId": "7", "modelVersion": "m1",
            "scoringVersion": "s1", "scoringWeights": {"pts": 1},
            "roster": [{"playerId": player} for player in players],
            "forecasts": forecasts,
        }
        db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                   ("1", "7", issued, pack(snapshot)))


    def test_grading_recalculates_lead_and_excludes_at_or_after_actual_tipoff(self):
        with TemporaryDirectory() as tmp:
            db = self._schedule_db(tmp, "grading.db")
            try:
                finals = [dict(game_row("2026-12-15", pts=25), player=player,
                               game="0022600805") for player in ("p1", "p2", "p3")]
                _save_appearances(db, finals, "2026-12-16T00:00:00+00:00")
                old_tipoff = "2026-12-12T22:00:00+00:00"
                self._add_snapshot(
                    db, "2026-12-10T12:00:00+00:00", ["p1", "p2", "p3"],
                    game_id="0022600805", date="2026-12-12", week=8, tipoff=old_tipoff)
                # A forecast issued on the actual game day after the old
                # scheduled tipoff but before the resolved actual tipoff must
                # still be graded with its recalculated lead time.
                db.execute("DELETE FROM snapshots")
                self._add_snapshot(
                    db, "2026-12-13T00:00:00+00:00", ["p1", "p3"],
                    game_id="0022600805", date="2026-12-12", week=8, tipoff=old_tipoff)
                # Issued exactly at the resolved actual tipoff: excluded.
                self._add_snapshot(
                    db, "2026-12-15T22:00:00+00:00", ["p2"],
                    game_id="0022600805", date="2026-12-12", week=8, tipoff=old_tipoff)
                # Task 2: a moved game with only a scheduled-time fallback is
                # provisional and cannot be graded until the actual start is
                # verified from an official record.
                result = update_scorecard(db, "1", now=utc())
                self.assertEqual(result["written"], 0)
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(
                    scorecard(db, "1")["exclusionReasons"].get(
                        "scheduled_time_fallback_move"), 3)
                official = copy.deepcopy(load_task5_fixture("nba_schedule_raw_rev2.json"))
                for group in official["leagueSchedule"]["gameDates"]:
                    for game in group["games"]:
                        if game["gameId"] == "0022600805":
                            game["verifiedTipoff"] = "2026-12-15T22:00:00Z"
                schedule.store_schedule_revision(
                    db, official, source="nba_official_record",
                    known_from="2026-12-16T00:00:00Z")
                result = update_scorecard(db, "1", now=utc())
                self.assertEqual(result["written"], 2)
                rows = {row[0]: row for row in db.execute(
                    "SELECT player,date,week,tipoff,lead_hours FROM scorecard_records "
                    "WHERE league='1'")}
                self.assertIn("p1", rows)
                self.assertIn("p3", rows)
                self.assertNotIn("p2", rows)
                for player in ("p1", "p3"):
                    _, day, week, tipoff, lead = rows[player]
                    self.assertEqual(day, "2026-12-15")
                    self.assertEqual(week, 9)
                    self.assertEqual(tipoff, "2026-12-15T22:00:00+00:00")
                self.assertAlmostEqual(rows["p1"][4], 70.0)
                self.assertAlmostEqual(rows["p3"][4], 70.0)
                self.assertEqual(scorecard(db, "1")["recordCount"], 2)
                self.assertEqual(scorecard(db, "1", start="2026-12-12",
                                           end="2026-12-12")["recordCount"], 0)
                self.assertEqual(scorecard(db, "1", start="2026-12-15",
                                           end="2026-12-15")["recordCount"], 2)
                self.assertEqual(
                    scorecard(db, "1")["exclusionReasons"].get(
                        "forecast_at_tipoff"), 1)
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["models"][0]["playedGames"], 2)
                self.assertEqual(
                    evaluated["exclusionReasons"].get("forecast_at_tipoff"), 1)
            finally:
                db.close()

    def test_unresolved_reschedule_is_unverified_and_changed_tipoff_falls_back(self):
        with TemporaryDirectory() as tmp:
            db = self._schedule_db(tmp, "unverified.db")
            try:
                finals = [
                    dict(game_row("2026-12-12", pts=25), player="p1",
                         game="0022600806"),
                    dict(game_row("2026-12-16", pts=25), player="p2",
                         game="0022600902"),
                ]
                _save_appearances(db, finals, "2026-12-17T00:00:00+00:00")
                self._add_snapshot(
                    db, "2026-12-10T00:00:00+00:00", ["p1"],
                    game_id="0022600806", date="2026-12-11", week=8,
                    tipoff="2026-12-11T23:00:00+00:00")
                self._add_snapshot(
                    db, "2026-12-15T00:00:00+00:00", ["p2"],
                    game_id="0022600902", date="2026-12-16", week=9,
                    tipoff="2026-12-16T23:00:00+00:00")
                written = update_scorecard(db, "1", now=utc())
                self.assertEqual(written["written"], 0)
                rows = {row[0]: row for row in db.execute(
                    "SELECT player,tipoff,lead_hours FROM scorecard_records "
                    "WHERE league='1'")}
                self.assertEqual(rows, {})
                resolved = schedule.resolve_game(
                    db, "1", "0022600806", actual=True,
                    saved={"date": "2026-12-11", "week": 8,
                           "tipoff": "2026-12-11T23:00:00+00:00"})
                self.assertFalse(resolved["timingVerified"])
                self.assertTrue(resolved["scheduledTimeFallback"])
                excluded = evaluate(db, "1")
                self.assertEqual(excluded["models"], [])
                self.assertEqual(excluded["unverifiedTimingExcluded"], 2)
                self.assertEqual(excluded["exclusionReasons"], {
                    "postponed_unresolved": 1,
                    "scheduled_time_fallback_move": 1,
                })
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(
                    scorecard(db, "1")["exclusionReasons"],
                    {"postponed_unresolved": 1,
                     "scheduled_time_fallback_move": 1})
                # An official actual start verifies the earlier changed tipoff
                # and makes the disputed move gradeable.
                official = copy.deepcopy(load_task5_fixture("nba_schedule_raw_rev2.json"))
                for group in official["leagueSchedule"]["gameDates"]:
                    for game in group["games"]:
                        if game["gameId"] == "0022600806":
                            game["verifiedTipoff"] = "2026-12-12T00:30:00Z"
                schedule.store_schedule_revision(
                    db, official, source="nba_official_record",
                    known_from="2026-12-17T00:00:00Z")
                graded = update_scorecard(db, "1", now=utc())
                self.assertEqual(graded["written"], 1)
                rows = {row[0]: row for row in db.execute(
                    "SELECT player,tipoff,lead_hours FROM scorecard_records "
                    "WHERE league='1'")}
                self.assertIn("p1", rows)
                self.assertNotIn("p2", rows)
                self.assertEqual(rows["p1"][1], "2026-12-12T00:30:00+00:00")
                self.assertAlmostEqual(rows["p1"][2], 48.5)
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["models"][0]["playedGames"], 1)
                self.assertEqual(evaluated["unverifiedTimingExcluded"], 1)
                self.assertEqual(evaluated["exclusionReasons"], {
                    "postponed_unresolved": 1})
                self.assertEqual(scorecard(db, "1")["recordCount"], 1)
                self.assertEqual(scorecard(db, "1")["exclusionReasons"], {
                    "postponed_unresolved": 1})
            finally:
                db.close()

    def test_scorecard_date_filter_resolves_status_exclusion_across_dates(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "date-filter.db")
            try:
                target = dict(game_row("2026-12-08", pts=25), player="p1", game="g1")
                _save_appearances(db, [target], "2026-12-09T00:00:00+00:00")
                self._add_snapshot(
                    db, "2026-12-03T00:00:00+00:00", ["p1"],
                    game_id="g1", date="2026-12-05", week=8,
                    tipoff="2026-12-05T12:00:00+00:00")
                self._add_snapshot(
                    db, "2026-12-07T12:00:00+00:00", ["p1"],
                    game_id="g1", date="2026-12-08", week=9,
                    tipoff="2026-12-08T12:00:00+00:00",
                    basis="official_status_zero", draws=None)
                update_scorecard(db, "1", now=utc())
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(scorecard(db, "1", start="2026-12-05",
                                           end="2026-12-05")["recordCount"], 0)
                self.assertEqual(scorecard(db, "1", start="2026-12-08",
                                           end="2026-12-08")["recordCount"], 0)
                # After snapshot expiry the persisted exclusion still resolves
                # across dates before the old-date filter is applied.
                db.execute("DELETE FROM snapshots")
                update_scorecard(db, "1", now=utc())
                self.assertEqual(scorecard(db, "1", start="2026-12-05",
                                           end="2026-12-05")["recordCount"], 0)
                # A lead cutoff that intentionally selects the earlier
                # played forecast still follows the documented date rule.
                old_only = scorecard(db, "1", start="2026-12-05", end="2026-12-05",
                                     min_lead_hours=48)
                self.assertEqual(old_only["recordCount"], 1)
                self.assertEqual(old_only["recordedFrom"], "2026-12-05")
            finally:
                db.close()


    def test_week_counts_separate_one_game_missed_cap_and_remaining(self):
        snapshot = {
            "leagueId": "1", "rosterId": "7", "scheduleVersion": "sched-test",
            "currentWeek": 8,
            "people": {player: {"id": player, "name": player}
                       for player in ("p1", "p2", "p3", "p4")},
            "roster": [{"playerId": player} for player in ("p1", "p2", "p3", "p4")],
            "forecasts": {
                "p1": [{
                    "gameId": "0022600801", "week": 8, "date": "2026-12-08",
                    "opponent": "NYK", "tipoff": "2026-12-08T00:30:00Z",
                    "forecastBasis": "assumes_playing", "_draws": [20, 25, 30, 35],
                    "weekAssignmentSource": "sleeper_matchup_boundaries",
                    "weekAssignmentVerified": True,
                }],
                "p2": [],
                "p3": [{
                    "gameId": "0022600901", "week": 9, "date": "2026-12-15",
                    "opponent": "PHI", "tipoff": "2026-12-16T00:00:00Z",
                    "forecastBasis": "assumes_playing", "_draws": [20, 25, 30, 35],
                    "weekAssignmentSource": "sleeper_matchup_boundaries_provisional",
                    "weekAssignmentVerified": False,
                }],
                "p4": [{
                    "gameId": "a", "week": 9, "date": "2026-12-15",
                    "opponent": "PHI", "tipoff": "2026-12-16T00:00:00Z",
                    "forecastBasis": "assumes_playing", "_draws": [20, 25, 30, 35],
                    "weekAssignmentSource": "sleeper_matchup_boundaries",
                    "weekAssignmentVerified": True,
                }, {
                    "gameId": "b", "week": 9, "date": "2026-12-17",
                    "opponent": "NYK", "tipoff": "2026-12-18T00:00:00Z",
                    "forecastBasis": "official_status_zero", "_draws": [],
                    "weekAssignmentSource": "sleeper_matchup_boundaries",
                    "weekAssignmentVerified": True,
                }],
            },
            "results": {
                "p1": [],
                "p2": [
                    {"gameId": "r1", "date": "2026-12-08", "week": 8,
                     "minutes": 25, "fpts": 20, "status": "played"},
                    {"gameId": "r2", "date": "2026-12-10", "week": 8,
                     "minutes": 5, "fpts": 4, "status": "played"},
                ],
                "p3": [
                    {"gameId": "r3", "date": "2026-12-15", "week": 9,
                     "minutes": 0, "fpts": None, "status": "dnp"},
                ],
                "p4": [],
            },
        }
        p1 = player_view(snapshot, "p1")
        # Old snapshots without a persisted schedule or stored schedule
        # revision keep their represented forecasts but expose explicit gaps
        # instead of fabricating a verified one-game team week.
        self.assertIsNone(p1["weekCounts"][0]["scheduled"])
        self.assertIsNone(p1["weekCounts"][0]["teamScheduledOneGame"])
        self.assertIsNone(p1["weekCounts"][0]["scheduleVerified"])
        self.assertEqual(p1["weekCounts"][0]["eligibleForecasts"], 1)
        self.assertTrue(p1["weekCounts"][0]["oneEligibleGameRemaining"])
        self.assertIn("SCHEDULE_WEEK_COUNTS_NOT_SAVED",
                      p1["weekCounts"][0]["coverageGaps"])
        self.assertFalse(p1["weekScheduleCoverage"]["available"])
        self.assertEqual(p1["games"][0]["weekAssignmentSource"],
                         "sleeper_matchup_boundaries")
        self.assertEqual(p1["games"][0]["tipoff"], "2026-12-08T00:30:00Z")
        self.assertEqual(public_meta(snapshot)["scheduleVersion"], "sched-test")
        p2_counts = player_view(snapshot, "p2")["weekCounts"][0]
        self.assertIsNone(p2_counts["scheduled"])
        self.assertEqual(p2_counts["played"], 2)
        self.assertEqual(p2_counts["qualifying"], 1)
        self.assertEqual(p2_counts["minutesFloor"], 10.0)
        self.assertTrue(p2_counts["singleQualifyingAppearance"])
        self.assertTrue(p2_counts["tentative"])
        self.assertIsNone(p2_counts["teamScheduledOneGame"])
        p3_counts = player_view(snapshot, "p3")["weekCounts"][0]
        self.assertIsNone(p3_counts["scheduled"])
        self.assertEqual(p3_counts["played"], 0)
        self.assertEqual(p3_counts["missed"], 1)
        self.assertEqual(p3_counts["verifiedDnp"], 1)
        self.assertEqual(p3_counts["qualifying"], 0)
        self.assertTrue(p3_counts["oneEligibleGameRemaining"])
        self.assertIsNone(p3_counts["teamScheduledOneGame"])
        p4_counts = player_view(snapshot, "p4")["weekCounts"][0]
        self.assertIsNone(p4_counts["scheduled"])
        self.assertEqual(p4_counts["eligibleForecasts"], 1)
        self.assertTrue(p4_counts["oneEligibleGameRemaining"])
        self.assertIsNone(p4_counts["teamScheduledOneGame"])
        # Historical snapshots retain their old week assignment and gain
        # optional read defaults when the new fields are absent.
        old_snapshot = {
            "leagueId": "1", "rosterId": "7",
            "people": {"p1": {"id": "p1", "name": "Old"}},
            "roster": [{"playerId": "p1"}],
            "forecasts": {"p1": [{
                "gameId": "0022600805", "week": 8, "date": "2026-12-12",
                "opponent": "CHI", "tipoff": "2026-12-12T22:00:00Z",
                "forecastBasis": "assumes_playing", "_draws": [20, 25],
            }]},
            "results": {"p1": []},
        }
        self.assertIsNone(public_meta(old_snapshot)["scheduleVersion"])
        old_view = player_view(old_snapshot, "p1")
        self.assertEqual(old_view["games"][0]["week"], 8)
        self.assertEqual(old_view["games"][0]["date"], "2026-12-12")
        self.assertEqual(old_view["games"][0]["weekAssignmentSource"],
                         "saved_snapshot_week")
        self.assertFalse(old_view["games"][0]["weekAssignmentVerified"])
        old_counts = week_counts(old_snapshot, "p1")[0]
        self.assertIsNone(old_counts["scheduled"])
        self.assertIsNone(old_counts["teamScheduledOneGame"])
        self.assertIn("SCHEDULE_WEEK_COUNTS_NOT_SAVED",
                      old_counts["coverageGaps"])
        # The 60%-of-median minutes floor is computed from prior games before
        # the week starts (never from the week itself) and stays bounded 10-20.
        capped = {
            "forecasts": {"pc": []},
            "results": {"pc": [
                {"gameId": "r1", "date": "2026-12-07", "week": 8, "minutes": 45},
                {"gameId": "r2", "date": "2026-12-09", "week": 8, "minutes": 39},
                {"gameId": "r3", "date": "2026-12-11", "week": 8, "minutes": 19},
            ]},
        }
        capped_counts = week_counts(capped, "pc")[0]
        self.assertEqual(capped_counts["minutesFloor"], 10.0)
        self.assertEqual(capped_counts["minutesFloorPriorAppearances"], 0)
        self.assertEqual(capped_counts["played"], 3)
        self.assertEqual(capped_counts["qualifying"], 3)
        with_prior = {
            "forecasts": {"pc": []},
            "results": {"pc": [
                {"gameId": "p1", "date": "2026-12-01", "week": 7, "minutes": 35},
                {"gameId": "p2", "date": "2026-12-03", "week": 7, "minutes": 35},
                {"gameId": "p3", "date": "2026-12-05", "week": 7, "minutes": 35},
                {"gameId": "r1", "date": "2026-12-07", "week": 8, "minutes": 25},
                {"gameId": "r2", "date": "2026-12-09", "week": 8, "minutes": 20},
                {"gameId": "r3", "date": "2026-12-11", "week": 8, "minutes": 19},
            ]},
        }
        prior_counts = next(row for row in week_counts(with_prior, "pc") if row["week"] == 8)
        self.assertEqual(prior_counts["minutesFloor"], 20.0)
        self.assertEqual(prior_counts["minutesFloorPriorAppearances"], 3)
        self.assertEqual(prior_counts["played"], 3)
        self.assertEqual(prior_counts["qualifying"], 2)

    def test_one_eligible_game_inherits_single_game_probability(self):
        single = {"gameId": "g1", "week": 8, "forecastBasis": "assumes_playing",
                  "_draws": [20, 25, 30, 35]}
        unavailable = {"gameId": "g2", "week": 8, "forecastBasis": "unavailable",
                       "_draws": None}
        result = comparisons([single, unavailable], 22, 8)[0]
        self.assertEqual(result["games"][0]["pBeatsScoreIfPlays"], 0.75)
        self.assertEqual(result["pBeatsScoreIfPlaysSelectedGames"], 0.75)
        self.assertEqual(result["selectedGameIds"], ["g1"])
        self.assertEqual(result["missingGameIds"], ["g2"])
        second = {"gameId": "g3", "week": 8, "forecastBasis": "assumes_playing",
                  "_draws": [30, 31, 32, 33]}
        combined = comparisons([single, second], 22, 8)[0]
        self.assertEqual(combined["games"][0]["pBeatsScoreIfPlays"], 0.75)
        self.assertEqual(combined["pBeatsScoreIfPlaysSelectedGames"], 1.0)
        other = dict(second, week=9)
        other_week = comparisons([single, other], 22, 9)[0]
        self.assertEqual(other_week["games"][0]["pBeatsScoreIfPlays"], 1.0)
        self.assertEqual(other_week["pBeatsScoreIfPlaysSelectedGames"], 1.0)
        self.assertEqual(
            [item["week"] for item in comparisons([single, other], 22, None)], [8, 9])
        player = {"id": "p1", "team": "BOS"}
        game = {"id": "g1", "week": 8, "date": "2026-12-08", "home": "BOS",
                "away": "NYK", "tipoff": "2026-12-08T00:30:00+00:00",
                "verifiedTipoff": "2026-12-08T00:35:00+00:00",
                "weekAssignmentSource": "sleeper_matchup_boundaries",
                "weekAssignmentVerified": True}
        row = forecast(player, game, [], {"pts": 1}, {"status": "Doubtful"})
        # Forecasts keep the scheduled time known when issued; the verified
        # actual start is separate for grading resolution.
        self.assertEqual(row["tipoff"], "2026-12-08T00:30:00+00:00")
        self.assertEqual(row["weekAssignmentSource"], "sleeper_matchup_boundaries")
        self.assertTrue(row["weekAssignmentVerified"])


    def test_grading_recalculates_lead_from_official_start_and_clears_stale_grade(self):
        with TemporaryDirectory() as tmp:
            db = self._schedule_db(tmp, "actual-start.db")
            try:
                final = dict(game_row("2026-12-11", pts=25), player="p1",
                             game="0022600806")
                _save_appearances(db, [final], "2026-12-12T00:00:00+00:00")
                self._add_snapshot(
                    db, "2026-12-11T12:00:00+00:00", ["p1"],
                    game_id="0022600806", date="2026-12-11", week=8,
                    tipoff="2026-12-11T23:00:00+00:00")
                initial = update_scorecard(db, "1", now=utc())
                self.assertEqual(initial["written"], 0)
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(
                    scorecard(db, "1")["exclusionReasons"].get(
                        "scheduled_time_fallback_move"), 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records WHERE player='p1'").fetchone()[0],
                    0)

                def official(verified, known_from):
                    raw = copy.deepcopy(load_task5_fixture("nba_schedule_raw_rev2.json"))
                    for group in raw["leagueSchedule"]["gameDates"]:
                        for game in group["games"]:
                            if game["gameId"] == "0022600806":
                                game["verifiedTipoff"] = verified
                    schedule.store_schedule_revision(
                        db, raw, source="nba_official_record", known_from=known_from)

                # A later official record moves the actual start before the
                # saved issuedAt: keep the input, remove the stale grade.
                official("2026-12-11T10:00:00Z", "2026-12-16T00:00:00Z")
                update_scorecard(db, "1", now=utc())
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(
                    scorecard(db, "1")["exclusionReasons"].get(
                        "forecast_after_tipoff"), 1)
                # Correcting the official start restores the grade with lead
                # recalculated from the same saved issuedAt.
                official("2026-12-12T00:30:00Z", "2026-12-17T00:00:00Z")
                update_scorecard(db, "1", now=utc())
                restored = db.execute(
                    "SELECT tipoff,lead_hours FROM scorecard_records WHERE player='p1'").fetchone()
                self.assertEqual(restored[0], "2026-12-12T00:30:00+00:00")
                self.assertAlmostEqual(restored[1], 12.5)
                self.assertEqual(scorecard(db, "1")["recordCount"], 1)
                self.assertEqual(scorecard(db, "1")["exclusionReasons"], {})
            finally:
                db.close()

    def test_schedule_resolver_canonical_fields_provenance_and_statuses(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "canonical.db")
            try:
                store_test_boundaries(db)
                first = store_schedule_test_revision(db, [
                    schedule_test_game("0022600805", date="2026-12-11",
                                       tipoff="2026-12-11T23:00:00Z", week=8),
                    schedule_test_game("0022600806", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="MIL", away="CLE",
                                       home_team="12", away_team="13"),
                ], "2026-12-01T00:00:00Z", source="sleeper_matchup_calendar")
                second = store_schedule_test_revision(db, [
                    schedule_test_game("0022600805", date="2026-12-12",
                                       tipoff="2026-12-12T23:00:00Z",
                                       verified="2026-12-12T18:00:00Z", week=8),
                    schedule_test_game("0022600806", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z",
                                       verified="2026-12-12T22:00:00Z", week=8,
                                       home="MIL", away="CLE",
                                       home_team="12", away_team="13"),
                ], "2026-12-11T00:00:00Z", source="nba_official_record")
                before_move = schedule.resolve_game(
                    db, "1", "0022600805", cutoff="2026-12-05T00:00:00Z",
                    saved={"date": "2026-12-11", "week": 8,
                           "tipoff": "2026-12-11T23:00:00Z"})
                self.assertEqual(before_move["revisionId"], first["revisionId"])
                self.assertEqual(before_move["resolvedDate"], "2026-12-11")
                self.assertEqual(before_move["resolvedWeek"], 8)
                self.assertEqual(before_move["resolvedTipoff"],
                                 "2026-12-11T23:00:00+00:00")
                self.assertEqual(before_move["tipoffSource"],
                                 "scheduled_time_fallback")
                self.assertFalse(before_move["timingVerified"])
                self.assertEqual(before_move["resolutionStatus"],
                                 "scheduled_time_fallback")
                self.assertTrue(before_move["gradingEligible"])

                moved = schedule.resolve_game(
                    db, "1", "0022600805", actual=True,
                    saved={"date": "2026-12-11", "week": 8,
                           "tipoff": "2026-12-11T23:00:00Z"})
                self.assertEqual(moved["savedDate"], "2026-12-11")
                self.assertEqual(moved["savedWeek"], 8)
                self.assertEqual(moved["savedTipoff"], "2026-12-11T23:00:00+00:00")
                self.assertEqual(moved["resolvedDate"], "2026-12-12")
                self.assertEqual(moved["resolvedWeek"], 8)
                self.assertEqual(moved["resolvedTipoff"],
                                 "2026-12-12T18:00:00+00:00")
                self.assertEqual(moved["revisionId"], second["revisionId"])
                self.assertEqual(moved["tipoffSource"], "verified_actual_start")
                self.assertTrue(moved["timingVerified"])
                self.assertFalse(moved["scheduledTimeFallback"])
                self.assertEqual(moved["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries")
                self.assertTrue(moved["weekAssignmentVerified"])
                self.assertFalse(moved["weekAssignmentChanged"])
                self.assertFalse(moved["changedBoundaryAssignment"])
                self.assertTrue(moved["disputedMove"])
                self.assertTrue(moved["rescheduled"])
                self.assertEqual(moved["resolutionStatus"], "verified")
                self.assertTrue(moved["gradingEligible"])
                provenance = moved["provenance"]
                self.assertEqual(provenance["saved"], {
                    "date": "2026-12-11", "week": 8,
                    "tipoff": "2026-12-11T23:00:00+00:00",
                    "source": "saved_decision_input"})
                self.assertEqual(provenance["resolved"], {
                    "date": "2026-12-12", "week": 8,
                    "tipoff": "2026-12-12T18:00:00+00:00",
                    "source": "verified_actual_start"})
                self.assertEqual(provenance["revision"]["id"], second["revisionId"])
                self.assertEqual(provenance["revision"]["source"], "nba_official_record")
                self.assertEqual(provenance["revision"]["knownFrom"],
                                 "2026-12-11T00:00:00+00:00")
                self.assertTrue(provenance["boundary"]["verified"])
                self.assertEqual(provenance["boundary"]["week"], 8)
                self.assertEqual(provenance["weekAssignment"], {
                    "source": "sleeper_matchup_boundaries", "verified": True})
                self.assertEqual(provenance["timing"], {
                    "source": "verified_actual_start", "verified": True})
                self.assertEqual(provenance["identity"]["requestedGameId"], "0022600805")
                self.assertEqual(provenance["identity"]["resolvedGameId"], "0022600805")
                self.assertTrue(provenance["identity"]["identityVerified"])
                self.assertFalse(provenance["identity"]["changedGameId"])
                self.assertEqual(provenance["identity"]["identityStatus"], "unchanged")
                self.assertFalse(provenance["cancellation"]["cancelled"])
                self.assertFalse(provenance["postponed"])

                # UTC offsets for the same instant must not look like a move.
                same_instant = schedule.resolve_game(
                    db, "1", "0022600806", actual=True,
                    saved={"date": "2026-12-12", "week": 8,
                           "tipoff": "2026-12-12T17:00:00-05:00"})
                self.assertEqual(same_instant["savedTipoff"],
                                 "2026-12-12T22:00:00+00:00")
                self.assertEqual(same_instant["resolvedTipoff"],
                                 "2026-12-12T22:00:00+00:00")
                self.assertFalse(same_instant["disputedMove"])
                self.assertFalse(same_instant["rescheduled"])
                self.assertTrue(same_instant["timingVerified"])
                self.assertEqual(same_instant["resolutionStatus"], "verified")
            finally:
                db.close()

    def test_schedule_changed_game_id_requires_verified_identity(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "identity.db")
            try:
                store_test_boundaries(db)
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600805", date="2026-12-11",
                                       tipoff="2026-12-11T22:00:00Z", week=8),
                ], "2026-12-01T00:00:00Z", source="nba_official_schedule")
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600899", date="2026-12-11",
                                       tipoff="2026-12-11T22:00:00Z",
                                       verified="2026-12-11T22:00:00Z", week=8),
                ], "2026-12-10T12:00:00Z", source="nba_official_record")
                saved = {"date": "2026-12-11", "week": 8,
                         "tipoff": "2026-12-11T22:00:00Z"}
                unverified = schedule.resolve_game(
                    db, "1", "0022600805", saved=saved, actual=True)
                self.assertEqual(unverified["resolvedGameId"], "0022600899")
                self.assertTrue(unverified["changedGameId"])
                self.assertFalse(unverified["identityVerified"])
                self.assertEqual(unverified["identitySource"], "nba_official_record")
                self.assertEqual(unverified["identityStatus"], "unverified_alias")
                self.assertEqual(unverified["identityEvidence"]["matchBasis"],
                                 "team_and_date_only")
                self.assertEqual(unverified["resolutionStatus"],
                                 "identity_unverified")
                self.assertFalse(unverified["gradingEligible"])
                self.assertEqual(
                    unverified["provenance"]["identity"]["identityStatus"],
                    "unverified_alias")

                # Explicit replacement evidence verifies the changed game ID.
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600899", date="2026-12-11",
                                       tipoff="2026-12-11T22:00:00Z",
                                       verified="2026-12-11T22:00:00Z", week=8,
                                       replacesGameId="0022600805"),
                ], "2026-12-11T12:00:00Z", source="nba_official_record")
                verified = schedule.resolve_game(
                    db, "1", "0022600805", saved=saved, actual=True)
                self.assertEqual(verified["resolvedGameId"], "0022600899")
                self.assertTrue(verified["changedGameId"])
                self.assertTrue(verified["identityVerified"])
                self.assertEqual(verified["identitySource"], "nba_official_record")
                self.assertEqual(verified["identityStatus"], "verified_alias")
                self.assertEqual(verified["resolutionStatus"], "verified")
                self.assertTrue(verified["gradingEligible"])
            finally:
                db.close()
            for label, identity_source, expected in (
                    ("verified", "sleeper_verified", True),
                    ("unverified", "user_entered", False)):
                alias_db = connect(Path(tmp) / f"alias-{label}.db")
                try:
                    store_test_boundaries(alias_db)
                    store_schedule_test_revision(alias_db, [
                        schedule_test_game("0022600799", date="2026-12-11",
                                           tipoff="2026-12-11T22:00:00Z",
                                           verified="2026-12-11T22:00:00Z", week=8),
                    ], "2026-12-10T12:00:00Z", source="nba_official_record",
                        gameIdAliases={"0022600700": {
                            "toGameId": "0022600799",
                            "identitySource": identity_source}})
                    alias = schedule.resolve_game(
                        alias_db, "1", "0022600700", saved={
                            "date": "2026-12-11", "week": 8,
                            "tipoff": "2026-12-11T22:00:00Z"}, actual=True)
                    self.assertEqual(alias["resolvedGameId"], "0022600799")
                    self.assertTrue(alias["changedGameId"])
                    self.assertEqual(alias["identityVerified"], expected)
                    self.assertEqual(alias["identitySource"], identity_source)
                    self.assertEqual(alias["identityStatus"],
                                     "verified_alias" if expected
                                     else "unverified_alias")
                    self.assertEqual(alias["resolutionStatus"],
                                     "verified" if expected
                                     else "identity_unverified")
                    self.assertEqual(alias["gradingEligible"], expected)
                finally:
                    alias_db.close()

    def test_schedule_boundary_week_change_and_weekly_eligibility_evidence(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "eligibility.db")
            try:
                store_test_boundaries(db)
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600805", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8),
                    schedule_test_game("0022600806", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="MIL", away="CLE", home_team="12",
                                       away_team="13",
                                       weeklyEligibilityVerified=True,
                                       weeklyEligibilitySource="sleeper_verified",
                                       weeklyEligibilityEvidence={
                                           "source": "sleeper_verified"}),
                    schedule_test_game("0022600807", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="BOS", away="NYK", home_team="14",
                                       away_team="15",
                                       weeklyEligibilityVerified=True,
                                       weeklyEligibilitySource="user_entered"),
                    schedule_test_game("0022600808", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="DEN", away="LAL", home_team="16",
                                       away_team="17",
                                       authoritativeWeeklyEligibility=True),
                    schedule_test_game("0022600809", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="GSW", away="PHX", home_team="18",
                                       away_team="19",
                                       weeklyEligibilityVerified=True,
                                       weeklyEligibilitySource="nba_official_schedule"),
                ], "2026-12-01T00:00:00Z", source="synthetic_local_fixture")
                saved = {"date": "2026-12-12", "week": 8,
                         "tipoff": "2026-12-12T22:00:00Z"}
                verified = schedule.resolve_game(
                    db, "1", "0022600806", saved=saved, actual=True)
                self.assertTrue(verified["weeklyEligibilityVerified"])
                self.assertEqual(verified["weeklyEligibilitySource"], "sleeper_verified")
                self.assertEqual(verified["weeklyEligibilityEvidence"],
                                 {"source": "sleeper_verified"})
                for game_id, expected_source in (
                        ("0022600807", "user_entered"),
                        ("0022600808", "synthetic_local_fixture")):
                    rejected = schedule.resolve_game(
                        db, "1", game_id, saved=saved, actual=True)
                    self.assertFalse(rejected["weeklyEligibilityVerified"])
                    self.assertEqual(rejected["weeklyEligibilitySource"], expected_source)
                official_source = schedule.resolve_game(
                    db, "1", "0022600809", saved=saved, actual=True)
                self.assertTrue(official_source["weeklyEligibilityVerified"])
                self.assertEqual(official_source["weeklyEligibilitySource"],
                                 "nba_official_schedule")

                # A newer verified boundary revision moves the same date into
                # week 9 without relying on a date change.
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600805", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z",
                                       verified="2026-12-12T22:00:00Z", week=8),
                ], "2026-12-11T12:00:00Z", source="nba_official_record")
                store_test_boundaries(db, known_from="2026-12-11T00:00:00Z", rows=[
                    {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                     "endAt": "2026-12-12T00:00:00Z", "verified": True},
                    {"week": 9, "startAt": "2026-12-12T00:00:00Z",
                     "endAt": "2026-12-21T00:00:00Z", "verified": True},
                ])
                moved = schedule.resolve_game(
                    db, "1", "0022600805", saved=saved, actual=True)
                self.assertEqual(moved["savedDate"], "2026-12-12")
                self.assertEqual(moved["resolvedDate"], "2026-12-12")
                self.assertEqual(moved["savedWeek"], 8)
                self.assertEqual(moved["resolvedWeek"], 9)
                self.assertEqual(moved["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries")
                self.assertTrue(moved["weekAssignmentVerified"])
                self.assertTrue(moved["weekAssignmentChanged"])
                self.assertFalse(moved["changedBoundaryAssignment"])
                self.assertEqual(moved["resolutionStatus"], "verified")
                self.assertTrue(moved["timingVerified"])
            finally:
                db.close()

    def test_schedule_resolver_missing_timing_and_cancellation_statuses(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "statuses.db")
            try:
                store_test_boundaries(db)
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600810", date="2026-12-12",
                                       tipoff=None, week=8, home="BOS",
                                       away="NYK", home_team="12", away_team="13",
                                       postponed=True, postponedStatus="P"),
                    schedule_test_game("0022600812", date="2026-12-11",
                                       tipoff=None, week=8, home="GSW",
                                       away="PHX", home_team="16", away_team="17"),
                    schedule_test_game("0022600811", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="DEN", away="LAL", home_team="14",
                                       away_team="15", postponedStatus="C"),
                    schedule_test_game("0022600813", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="SAC", away="LAC", home_team="20",
                                       away_team="21", statusText="Canceled"),
                ], "2026-12-10T00:00:00Z", source="nba_official_schedule")
                postponed = schedule.resolve_game(
                    db, "1", "0022600810", actual=True,
                    saved={"date": "2026-12-12", "week": 8,
                           "tipoff": "2026-12-12T22:00:00Z"})
                self.assertEqual(postponed["savedTipoff"],
                                 "2026-12-12T22:00:00+00:00")
                self.assertIsNone(postponed["resolvedTipoff"])
                self.assertIsNone(postponed["scheduledTipoff"])
                self.assertIsNone(postponed["verifiedTipoff"])
                self.assertEqual(postponed["tipoffSource"], "missing")
                self.assertFalse(postponed["timingVerified"])
                self.assertTrue(postponed["postponed"])
                self.assertTrue(postponed["rescheduleUnresolved"])
                self.assertEqual(postponed["resolutionStatus"],
                                 "postponed_unresolved")
                self.assertFalse(postponed["gradingEligible"])
                self.assertEqual(postponed["provenance"]["timing"], {
                    "source": "missing", "verified": False})

                missing = schedule.resolve_game(
                    db, "1", "0022600812", actual=True,
                    saved={"date": "2026-12-11", "week": 8,
                           "tipoff": "2026-12-11T22:00:00Z"})
                self.assertIsNone(missing["resolvedTipoff"])
                self.assertEqual(missing["tipoffSource"], "missing")
                self.assertTrue(missing["rescheduleUnresolved"])
                self.assertEqual(missing["resolutionStatus"], "missing_tipoff")
                self.assertFalse(missing["gradingEligible"])

                cancelled = schedule.resolve_game(
                    db, "1", "0022600811", actual=True,
                    saved={"date": "2026-12-12", "week": 8,
                           "tipoff": "2026-12-12T22:00:00Z"})
                self.assertTrue(cancelled["cancelled"])
                self.assertEqual(cancelled["resolutionStatus"], "cancelled")
                self.assertFalse(cancelled["gradingEligible"])
                self.assertEqual(
                    cancelled["provenance"]["cancellation"],
                    {"cancelled": True, "status": "C"})
                status_label_cancelled = schedule.resolve_game(
                    db, "1", "0022600813", actual=True,
                    saved={"date": "2026-12-12", "week": 8,
                           "tipoff": "2026-12-12T22:00:00Z"})
                self.assertTrue(status_label_cancelled["cancelled"])
                self.assertEqual(status_label_cancelled["resolutionStatus"],
                                 "cancelled")
                self.assertEqual(
                    status_label_cancelled["provenance"]["cancellation"],
                    {"cancelled": True, "status": "canceled"})
            finally:
                db.close()

    def test_scorecard_and_evaluation_surface_precise_schedule_exclusions(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "precise.db")
            try:
                store_test_boundaries(db)
                stamp = "2026-12-10T10:00:00+00:00"
                initial_games = [
                    schedule_test_game("0022600805", date="2026-12-11",
                                       tipoff="2026-12-11T23:00:00Z", week=8),
                    schedule_test_game("0022600807", date="2026-12-11",
                                       tipoff="2026-12-11T23:00:00Z", week=8,
                                       home="BOS", away="NYK",
                                       home_team="14", away_team="15"),
                    schedule_test_game("0022600808", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="DEN", away="LAL",
                                       home_team="16", away_team="17"),
                    schedule_test_game("0022600809", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="GSW", away="PHX",
                                       home_team="18", away_team="19"),
                    schedule_test_game("0022600810", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="SAC", away="LAC",
                                       home_team="20", away_team="21"),
                    schedule_test_game("0022600811", date="2026-12-13",
                                       tipoff="2026-12-13T18:00:00Z", week=8,
                                       home="DAL", away="OKC",
                                       home_team="22", away_team="23"),
                    schedule_test_game("0022600812", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="TOR", away="BKN",
                                       home_team="24", away_team="25"),
                    schedule_test_game("0022600813", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="ORL", away="ATL",
                                       home_team="26", away_team="27"),
                ]
                store_schedule_test_revision(
                    db, initial_games, "2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar")
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600805", date="2026-12-12",
                                       tipoff="2026-12-12T23:00:00Z",
                                       verified="2026-12-12T18:00:00Z", week=8),
                    schedule_test_game("0022600807", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="BOS", away="NYK",
                                       home_team="14", away_team="15"),
                    schedule_test_game("0022600808", date="2026-12-12",
                                       tipoff=None, week=8, home="DEN",
                                       away="LAL", home_team="16", away_team="17",
                                       postponed=True, postponedStatus="P"),
                    schedule_test_game("0022600809", date="2026-12-12",
                                       tipoff=None, week=8, home="GSW",
                                       away="PHX", home_team="18", away_team="19"),
                    schedule_test_game("0022600810", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8,
                                       home="SAC", away="LAC",
                                       home_team="20", away_team="21",
                                       postponedStatus="C"),
                    schedule_test_game("0022600811", date="2026-12-13",
                                       tipoff="2026-12-13T18:00:00Z",
                                       verified="2026-12-13T18:00:00Z", week=8,
                                       home="DAL", away="OKC",
                                       home_team="22", away_team="23"),
                    schedule_test_game("0022600822", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z",
                                       verified="2026-12-12T22:00:00Z", week=8,
                                       home="TOR", away="BKN",
                                       home_team="24", away_team="25"),
                    schedule_test_game("0022600823", date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z",
                                       verified="2026-12-12T22:00:00Z", week=8,
                                       home="ORL", away="ATL",
                                       home_team="26", away_team="27",
                                       replacesGameId="0022600813"),
                ], "2026-12-12T00:00:00Z", source="nba_official_record")
                store_test_boundaries(db, known_from="2026-12-12T00:00:00Z",
                                      source="sleeper_matchup_boundaries_transcription",
                                      verified=False, rows=[
                    {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                     "endAt": "2026-12-13T00:00:00Z", "verified": False},
                    {"week": 9, "startAt": "2026-12-13T00:00:00Z",
                     "endAt": "2026-12-21T00:00:00Z", "verified": False},
                ])
                snapshot_games = [
                    lock_game("0022600805", week=8, day="2026-12-11",
                              tipoff="2026-12-11T23:00:00Z", issued_at=stamp),
                    lock_game("0022600807", week=8, day="2026-12-11",
                              tipoff="2026-12-11T23:00:00Z", issued_at=stamp),
                    lock_game("0022600808", week=8, day="2026-12-12",
                              tipoff="2026-12-12T22:00:00Z", issued_at=stamp),
                    lock_game("0022600809", week=8, day="2026-12-12",
                              tipoff="2026-12-12T22:00:00Z", issued_at=stamp),
                    lock_game("0022600810", week=8, day="2026-12-12",
                              tipoff="2026-12-12T22:00:00Z", issued_at=stamp),
                    lock_game("0022600811", week=8, day="2026-12-13",
                              tipoff="2026-12-13T18:00:00Z", issued_at=stamp),
                    lock_game("0022600812", week=8, day="2026-12-12",
                              tipoff="2026-12-12T22:00:00Z", issued_at=stamp),
                    lock_game("0022600813", week=8, day="2026-12-12",
                              tipoff="2026-12-12T22:00:00Z", issued_at=stamp),
                ]
                lock_save_snapshot(db, stamp, lock_snapshot(
                    stamp, {"p1": snapshot_games}))
                _save_appearances(db, [
                    lock_appearance("0022600805", "2026-12-12", pts=25),
                    lock_appearance("0022600807", "2026-12-12", pts=25),
                    lock_appearance("0022600808", "2026-12-12", pts=25),
                    lock_appearance("0022600809", "2026-12-12", pts=25),
                    lock_appearance("0022600810", "2026-12-12", pts=25),
                    lock_appearance("0022600811", "2026-12-13", pts=25),
                    lock_appearance("0022600822", "2026-12-12", pts=25),
                    lock_appearance("0022600823", "2026-12-12", pts=25),
                ], "2026-12-13T23:00:00+00:00")
                expected_reasons = {
                    "scheduled_time_fallback_move": 1,
                    "postponed_unresolved": 1,
                    "missing_tipoff": 1,
                    "game_cancelled": 1,
                    "changed_boundary_assignment": 1,
                    "identity_unverified": 1,
                }
                updated = update_scorecard(db, "1", now=utc())
                self.assertEqual(updated["written"], 2)
                rows = {row[0]: row for row in db.execute(
                    "SELECT game,date,week,tipoff,lead_hours,actual_fpts "
                    "FROM scorecard_records WHERE league='1' ORDER BY game")}
                self.assertEqual(set(rows), {"0022600805", "0022600813"})
                self.assertEqual(rows["0022600805"][:4], (
                    "0022600805", "2026-12-12", 8,
                    "2026-12-12T18:00:00+00:00"))
                self.assertEqual(rows["0022600813"][:4], (
                    "0022600813", "2026-12-12", 8,
                    "2026-12-12T22:00:00+00:00"))
                self.assertAlmostEqual(rows["0022600805"][4], 56.0)
                self.assertAlmostEqual(rows["0022600813"][4], 60.0)
                for summary in (scorecard(db, "1"), evaluate(db, "1")):
                    self.assertEqual(summary["exclusionReasons"], expected_reasons)
                    self.assertEqual(summary["unverifiedTimingExcluded"], 4)
                self.assertEqual(scorecard(db, "1")["recordCount"], 2)
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["models"][0]["playedGames"], 2)
                self.assertEqual(evaluated["models"][0]["meanLeadHours"], 58.0)
                details = {item["reason"]: item
                           for item in evaluated["exclusionDetails"]}
                self.assertEqual(details["postponed_unresolved"]["game"],
                                 "0022600808")
                self.assertIsNone(details["postponed_unresolved"]["resolvedTipoff"])
                self.assertEqual(details["missing_tipoff"]["resolutionStatus"],
                                 "missing_tipoff")
                self.assertEqual(details["identity_unverified"]["game"],
                                 "0022600812")
                self.assertEqual(details["identity_unverified"]["resolvedGameId"],
                                 "0022600822")
                self.assertEqual(details["changed_boundary_assignment"]["game"],
                                 "0022600811")
                self.assertTrue(details["changed_boundary_assignment"]
                                ["changedBoundaryAssignment"])

                # Reads keep the same precise exclusions after snapshots expire.
                db.execute("DELETE FROM snapshots")
                db.commit()
                after = scorecard(db, "1")
                evaluated_after = evaluate(db, "1")
                self.assertEqual(after["recordCount"], 2)
                self.assertEqual(after["exclusionReasons"], expected_reasons)
                self.assertEqual(evaluated_after["exclusionReasons"], expected_reasons)
                self.assertEqual(evaluated_after["models"][0]["playedGames"], 2)
            finally:
                db.close()

    def test_scorecard_missing_tipoff_inputs_survive_snapshot_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "missing-tipoff.db")
            try:
                store_test_boundaries(db)
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600810", date="2026-12-12",
                                       tipoff=None, week=8, home="BOS",
                                       away="NYK", home_team="12", away_team="13",
                                       postponed=True, postponedStatus="P"),
                    schedule_test_game("0022600812", date="2026-12-11",
                                       tipoff=None, week=8, home="GSW",
                                       away="PHX", home_team="16", away_team="17"),
                ], "2026-12-10T00:00:00Z", source="nba_official_schedule")
                stamp = "2026-12-10T10:00:00+00:00"
                lock_save_snapshot(db, stamp, lock_snapshot(stamp, {
                    "p1": [
                        lock_game("0022600810", week=8, day="2026-12-12",
                                  tipoff="2026-12-12T22:00:00Z", issued_at=stamp),
                        lock_game("0022600812", week=8, day="2026-12-11",
                                  tipoff="2026-12-11T22:00:00Z", issued_at=stamp),
                    ],
                }))
                _save_appearances(db, [
                    lock_appearance("0022600810", "2026-12-12", pts=25),
                    lock_appearance("0022600812", "2026-12-11", pts=25),
                ], "2026-12-13T00:00:00+00:00")
                updated = update_scorecard(db, "1", now=utc())
                self.assertEqual(updated["written"], 0)
                inputs = {
                    row[0]: row for row in db.execute(
                        "SELECT game,date,week,tipoff,lead_hours "
                        "FROM scorecard_inputs WHERE league='1'")
                }
                self.assertEqual(set(inputs), {"0022600810", "0022600812"})
                self.assertEqual(inputs["0022600810"][:4], (
                    "0022600810", "2026-12-12", 8,
                    "2026-12-12T22:00:00Z"))
                self.assertEqual(inputs["0022600812"][:4], (
                    "0022600812", "2026-12-11", 8,
                    "2026-12-11T22:00:00Z"))
                self.assertIsNotNone(inputs["0022600810"][4])
                self.assertIsNotNone(inputs["0022600812"][4])
                self.assertAlmostEqual(inputs["0022600810"][4], 60.0)
                self.assertAlmostEqual(inputs["0022600812"][4], 36.0)
                expected = {"postponed_unresolved": 1, "missing_tipoff": 1}
                for summary in (scorecard(db, "1"), evaluate(db, "1")):
                    self.assertEqual(summary["exclusionReasons"], expected)
                    self.assertEqual(summary["unverifiedTimingExcluded"], 2)
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(evaluate(db, "1")["models"], [])
                db.execute("DELETE FROM snapshots")
                db.commit()
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(scorecard(db, "1")["exclusionReasons"], expected)
                self.assertEqual(evaluate(db, "1")["models"], [])
                self.assertEqual(evaluate(db, "1")["exclusionReasons"], expected)
            finally:
                db.close()

    def test_task10_boundary_metadata_revisions_validation_gaps_and_isolation(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "task10-importer.db")
            try:
                gap_rows = [
                    {"week": 8, "startAt": "2026-12-07T00:00:00-05:00",
                     "endAt": "2026-12-14T00:00:00-05:00"},
                    {"week": 10, "startAt": "2026-12-21T00:00:00-05:00",
                     "endAt": "2026-12-28T00:00:00-05:00"},
                ]
                # Verified boundaries require the explicit Sleeper calendar source.
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league="1", season="2026", boundaries=gap_rows,
                        known_from="2026-12-01T01:00:00Z",
                        source="synthetic_local_fixture", verified=True, allow_gaps=True)
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league="1", season="2026", boundaries=gap_rows,
                        known_from="2026-12-01T01:00:00Z",
                        source="sleeper_matchup_calendar", verified=True,
                        timezone="Not/A_Zone", allow_gaps=True)
                # Gaps must be explicitly declared intentional.
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league="1", season="2026", boundaries=gap_rows,
                        known_from="2026-12-01T01:00:00Z",
                        source="sleeper_matchup_calendar", verified=True,
                        timezone="America/New_York")
                first = schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=gap_rows,
                    known_from="2026-12-01T01:00:00Z",
                    observed_at="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-v1", timezone="America/New_York",
                    allow_gaps=True)
                self.assertTrue(first["created"])
                self.assertEqual(first["timezone"], "America/New_York")
                self.assertEqual(first["sourceVersion"], "calendar-v1")
                self.assertEqual(first["observedAt"], "2026-12-01T00:00:00+00:00")
                self.assertEqual(first["sourceHash"], first["payloadHash"])
                self.assertEqual(first["boundaries"][0]["startAt"],
                                 "2026-12-07T05:00:00+00:00")
                self.assertEqual(first["boundaries"][0]["inputStartAt"],
                                 "2026-12-07T00:00:00-05:00")
                self.assertEqual(first["boundaries"][0]["timezone"], "America/New_York")
                self.assertEqual(first["gaps"], [{
                    "afterWeek": 8, "beforeWeek": 10,
                    "startAt": "2026-12-14T05:00:00+00:00",
                    "endAt": "2026-12-21T05:00:00+00:00",
                    "seconds": 7 * 86400,
                }])
                duplicate = schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=gap_rows,
                    known_from="2026-12-01T01:00:00Z",
                    observed_at="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-v1", timezone="America/New_York",
                    allow_gaps=True)
                self.assertFalse(duplicate["created"])
                self.assertTrue(duplicate["duplicate"])
                self.assertEqual(duplicate["revisionId"], first["revisionId"])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM schedule_revisions WHERE kind="
                    "'sleeper_matchup_boundaries'").fetchone()[0], 1)
                # An explicit revision ID cannot be reused for a conflicting payload.
                schedule.import_boundaries(
                    db, league="conflict", season="2026",
                    boundaries=[dict(gap_rows[0]),
                                dict(gap_rows[1], endAt="2026-12-30T00:00:00-05:00")],
                    known_from="2026-12-01T01:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="rev-explicit", allow_gaps=True)
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league="conflict", season="2026",
                        boundaries=[dict(gap_rows[0]),
                                    dict(gap_rows[1], endAt="2026-12-29T00:00:00-05:00")],
                        known_from="2026-12-01T01:00:00Z",
                        source="sleeper_matchup_calendar", verified=True,
                        revision_id="rev-explicit", allow_gaps=True)
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league="conflict", season="2026",
                        boundaries=[dict(gap_rows[0]),
                                    dict(gap_rows[1], endAt="2026-12-30T00:00:00-05:00")],
                        known_from="2026-12-02T01:00:00Z",
                        source="sleeper_matchup_calendar", verified=True,
                        revision_id="rev-explicit", allow_gaps=True)
                # A later observation of the same payload is retained as a new
                # revision; the earlier revision remains available at its cutoff.
                later_same = schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=gap_rows,
                    known_from="2026-12-02T01:00:00Z",
                    observed_at="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-v1", timezone="America/New_York",
                    allow_gaps=True)
                self.assertTrue(later_same["created"])
                self.assertNotEqual(later_same["revisionId"], first["revisionId"])
                old_at_cutoff = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff="2026-12-01T12:00:00Z")
                self.assertEqual(old_at_cutoff["revisionId"], first["revisionId"])
                self.assertEqual(old_at_cutoff["knownFrom"], first["knownFrom"])
                new_at_cutoff = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff="2026-12-02T12:00:00Z")
                self.assertEqual(new_at_cutoff["revisionId"], later_same["revisionId"])
                # A changed calendar revision preserves older revisions.
                changed_rows = [dict(gap_rows[0]),
                                dict(gap_rows[1], endAt="2026-12-29T00:00:00-05:00")]
                changed = schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=changed_rows,
                    known_from="2026-12-03T01:00:00Z",
                    observed_at="2026-12-03T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-v2", timezone="America/New_York",
                    allow_gaps=True, revision_id="rev-changed")
                self.assertEqual(changed["sourceVersion"], "calendar-v2")
                prior = schedule.boundary_revision_by_id(db, first["revisionId"])
                self.assertEqual(prior["boundaries"][1]["endAt"],
                                 "2026-12-28T05:00:00+00:00")
                before_change = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff="2026-12-02T12:00:00Z")
                self.assertEqual(before_change["boundaries"][1]["endAt"],
                                 "2026-12-28T05:00:00+00:00")
                after_change = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff="2026-12-03T12:00:00Z")
                self.assertEqual(after_change["revisionId"], "rev-changed")
                self.assertEqual(after_change["boundaries"][1]["endAt"],
                                 "2026-12-29T05:00:00+00:00")
                # Explicit timezone metadata preserves DST offset changes.
                dst = schedule.normalize_boundaries(
                    [{"week": 1, "startAt": "2026-10-27T00:00:00-04:00",
                      "endAt": "2026-11-03T00:00:00-05:00"}],
                    league="1", season="2026", default_source="sleeper_matchup_calendar",
                    default_verified=True, timezone="America/New_York")
                self.assertEqual(dst[0]["startAt"], "2026-10-27T04:00:00+00:00")
                self.assertEqual(dst[0]["endAt"], "2026-11-03T05:00:00+00:00")
                self.assertEqual(dst[0]["timezone"], "America/New_York")
                validated = schedule.validate_boundary_payload(
                    {"leagueId": "1", "season": "2026", "boundaries": gap_rows},
                    timezone="America/New_York", allow_gaps=True)
                self.assertTrue(validated["valid"])
                self.assertEqual(validated["weekOrder"], [8, 10])
                self.assertEqual(len(validated["gaps"]), 1)
                with self.assertRaises(ValueError):
                    schedule.normalize_boundaries(
                        [{"week": 8, "startAt": "2026-12-07T00:00:00Z",
                          "endAt": "2026-12-14T00:00:00Z"},
                         {"week": 9, "startAt": "2026-12-13T23:00:00Z",
                          "endAt": "2026-12-21T00:00:00Z"}],
                        default_source="sleeper_matchup_calendar",
                        default_verified=True)
                # One-league isolation: another league's calendar is never visible.
                other = schedule.import_boundaries(
                    db, league="2", season="2026",
                    boundaries=[{"week": 8, "startAt": "2026-12-01T00:00:00Z",
                                 "endAt": "2026-12-08T00:00:00Z"}],
                    known_from="2026-12-04T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                league_one = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff="2026-12-05T00:00:00Z")
                self.assertEqual(league_one["revisionId"], "rev-changed")
                self.assertNotEqual(league_one["revisionId"], other["revisionId"])
                self.assertEqual(schedule.boundaries_for_cutoff(
                    db, league="2", season="2026", cutoff="2026-12-05T00:00:00Z")[0]["startAt"],
                    "2026-12-01T00:00:00+00:00")
                state = schedule.schedule_state(
                    db, league="1", season="2026", cutoff="2026-12-05T00:00:00Z")
                self.assertEqual(state["calendar"]["revisionId"], "rev-changed")
                self.assertTrue(state["boundariesVerified"])
                boundary_revisions = [
                    row for row in state["revisions"]
                    if row["kind"] == "sleeper_matchup_boundaries"]
                self.assertTrue(boundary_revisions)
                self.assertTrue(all(row["revisionId"] != other["revisionId"]
                                    for row in boundary_revisions))
                # Wrong-league/season rows inside a payload are rejected.
                with self.assertRaises(ValueError):
                    schedule.normalize_boundaries(
                        [{"week": 8, "startAt": "2026-12-07T00:00:00Z",
                          "endAt": "2026-12-14T00:00:00Z", "leagueId": "2"}],
                        league="1", season="2026",
                        default_source="sleeper_matchup_calendar",
                        default_verified=True)
                with self.assertRaises(ValueError):
                    schedule.normalize_boundaries(
                        [{"week": 8, "startAt": "2026-12-07T00:00:00Z",
                          "endAt": "2026-12-14T00:00:00Z", "season": "2027"}],
                        league="1", season="2026",
                        default_source="sleeper_matchup_calendar",
                        default_verified=True)
            finally:
                db.close()

    def test_task10_resolver_cases_ordered_calendar_and_rollover(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "task10-resolver.db")
            try:
                # Eastern-local week boundaries: Monday 00:00 ET is 05:00Z.
                schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00-05:00",
                         "endAt": "2026-12-14T00:00:00-05:00"},
                        {"week": 9, "startAt": "2026-12-14T00:00:00-05:00",
                         "endAt": "2026-12-21T00:00:00-05:00"},
                    ],
                    known_from="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    timezone="America/New_York")
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "g-before", "week": 8, "date": "2026-12-13",
                         "tipoff": "2026-12-14T04:59:59Z", "home": "DEN",
                         "away": "LAL", "homeTeamId": "1610612743",
                         "awayTeamId": "1610612747"},
                        {"gameId": "g-start", "week": 8, "date": "2026-12-14",
                         "tipoff": "2026-12-14T05:00:00Z", "home": "DEN",
                         "away": "LAL", "homeTeamId": "1610612743",
                         "awayTeamId": "1610612747"},
                        {"gameId": "g-after", "week": 9, "date": "2026-12-14",
                         "tipoff": "2026-12-14T05:30:00Z", "home": "DEN",
                         "away": "LAL", "homeTeamId": "1610612743",
                         "awayTeamId": "1610612747"},
                        {"gameId": "g-move", "week": 8, "date": "2026-12-12",
                         "tipoff": "2026-12-12T23:00:00Z", "home": "DEN",
                         "away": "LAL", "homeTeamId": "1610612743",
                         "awayTeamId": "1610612747"},
                        {"gameId": "g-cancel", "week": 8, "date": "2026-12-13",
                         "tipoff": "2026-12-13T23:00:00Z", "home": "DEN",
                         "away": "LAL", "homeTeamId": "1610612743",
                         "awayTeamId": "1610612747", "postponedStatus": "C"},
                        {"gameId": "g-missing", "week": 8, "date": "2026-12-13",
                         "home": "DEN", "away": "LAL",
                         "homeTeamId": "1610612743", "awayTeamId": "1610612747"},
                    ]},
                    source="synthetic_local_fixture",
                    known_from="2026-12-01T00:00:00Z")
                # Exact start boundary is inclusive, one second before is week 8,
                # and two games on the same local date can fall on different sides.
                before = schedule.resolve_game(db, "1", "g-before",
                                               cutoff="2026-12-13T00:00:00Z")
                at_start = schedule.resolve_game(db, "1", "g-start",
                                                 cutoff="2026-12-13T00:00:00Z")
                after = schedule.resolve_game(db, "1", "g-after",
                                              cutoff="2026-12-13T00:00:00Z")
                self.assertEqual((before["week"], at_start["week"], after["week"]),
                                 (8, 9, 9))
                self.assertEqual(before["boundaryRevisionId"],
                                 at_start["boundaryRevisionId"])
                self.assertTrue(at_start["weekAssignmentVerified"])
                self.assertEqual(at_start["date"], "2026-12-14")
                canceled = schedule.resolve_game(db, "1", "g-cancel",
                                                 cutoff="2026-12-13T00:00:00Z")
                self.assertTrue(canceled["canceled"])
                self.assertFalse(canceled["gradingEligible"])
                self.assertIn("GAME_CANCELED", canceled["coverageGaps"])
                missing = schedule.resolve_game(db, "1", "g-missing",
                                                cutoff="2026-12-13T00:00:00Z")
                self.assertEqual(missing["tipoffSource"], "missing")
                self.assertTrue(missing["rescheduleUnresolved"])
                self.assertFalse(missing["gradingEligible"])
                self.assertIn("MISSING_GAME_TIPOFF", missing["coverageGaps"])
                self.assertIn("RESCHEDULE_UNRESOLVED", missing["coverageGaps"])
                parsed = schedule.parse_nba_schedule(
                    {"leagueSchedule": {
                        "seasonYear": "2026-27",
                        "weeks": [],
                        "gameDates": [{"games": [
                            {"gameId": "0022600999", "gameDateTimeUTC":
                             "2026-12-13T23:00:00Z", "gameDateEst":
                             "2026-12-13T00:00:00Z", "gameStatusText":
                             "Cancelled", "weekNumber": 8,
                             "homeTeam": {"teamId": 1, "teamTricode": "DEN"},
                             "awayTeam": {"teamId": 2, "teamTricode": "LAL"}},
                        ]}],
                    }}, source="synthetic_local_fixture")
                self.assertTrue(parsed["games"][0]["canceled"])
                self.assertEqual(schedule.forecastable_games(
                    {"games": parsed["games"] + [{"gameId": "g-keep",
                     "week": 8, "date": "2026-12-13", "tipoff":
                     "2026-12-13T23:00:00Z", "postponedStatus": "C"}]}),
                    [])
                # Scheduled fallback vs verified actual start stay separate.
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "g-official", "week": 8, "date": "2026-12-12",
                         "scheduledTipoff": "2026-12-12T23:00:00Z",
                         "verifiedTipoff": "2026-12-13T00:05:00Z",
                         "home": "DEN", "away": "LAL",
                         "homeTeamId": "1610612743",
                         "awayTeamId": "1610612747"},
                    ]}, source="nba_official_record",
                    known_from="2026-12-02T00:00:00Z")
                official = schedule.resolve_game(db, "1", "g-official",
                                                 cutoff="2026-12-13T00:00:00Z")
                self.assertEqual(official["scheduledTipoff"],
                                 "2026-12-12T23:00:00+00:00")
                self.assertEqual(official["verifiedTipoff"],
                                 "2026-12-13T00:05:00+00:00")
                self.assertEqual(official["tipoff"],
                                 "2026-12-13T00:05:00+00:00")
                self.assertTrue(official["timingVerified"])
                self.assertEqual(official["tipoffSource"], "verified_actual_start")
                # Moved game: new revision changes date/week/time; saved snapshot
                # fields stay visible and discrepancies are explicit.
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "g-move", "week": 9, "date": "2026-12-15",
                         "tipoff": "2026-12-15T22:00:00Z", "home": "DEN",
                         "away": "LAL", "homeTeamId": "1610612743",
                         "awayTeamId": "1610612747"},
                    ]}, source="nba_official_schedule",
                    known_from="2026-12-14T12:00:00Z")
                saved = {"date": "2026-12-12", "week": 8,
                         "tipoff": "2026-12-12T23:00:00+00:00"}
                before_move = schedule.resolve_game(
                    db, "1", "g-move", cutoff="2026-12-13T00:00:00Z", saved=saved)
                self.assertEqual(before_move["week"], 8)
                moved = schedule.resolve_game(
                    db, "1", "g-move", cutoff="2026-12-13T00:00:00Z",
                    saved=saved, actual=True)
                self.assertEqual(moved["week"], 9)
                self.assertEqual(moved["date"], "2026-12-15")
                self.assertTrue(moved["rescheduled"])
                self.assertTrue(moved["gradingEligible"])
                self.assertEqual(moved["savedWeek"], 8)
                self.assertEqual(moved["savedDate"], "2026-12-12")
                discrepancy_fields = {item["field"] for item in moved["discrepancies"]}
                self.assertTrue({"week", "date", "scheduledTipoff"}
                                <= discrepancy_fields)
                # Shortened/extended fixture weeks and irregular ordered next-week
                # resolution, including final week and season rollover.
                shortened = schedule.normalize_boundaries(
                    load_task5_fixture("boundaries_shortened_extended.json")["boundaries"])
                self.assertEqual([row["week"] for row in shortened], [7, 8, 9])
                self.assertEqual(shortened[1]["endAt"], "2026-12-13T00:00:00+00:00")
                self.assertEqual(shortened[2]["endAt"], "2026-12-21T00:00:00+00:00")
                irregular = schedule.normalize_boundaries(
                    [{"week": 1, "startAt": "2026-10-20T00:00:00Z",
                      "endAt": "2026-10-27T00:00:00Z"},
                     {"week": 2, "startAt": "2026-10-27T00:00:00Z",
                      "endAt": "2026-11-03T00:00:00Z"},
                     {"week": 5, "startAt": "2026-11-10T00:00:00Z",
                      "endAt": "2026-11-17T00:00:00Z"},
                     {"week": 7, "startAt": "2026-11-17T00:00:00Z",
                      "endAt": "2026-11-24T00:00:00Z"}],
                    default_source="sleeper_matchup_calendar",
                    default_verified=True, allow_gaps=True)
                self.assertEqual(schedule.next_week_in_calendar(irregular, 2), 5)
                self.assertEqual(schedule.next_week_in_calendar(irregular, 5), 7)
                self.assertIsNone(schedule.next_week_in_calendar(irregular, 7))
                self.assertIsNone(schedule.next_week_in_calendar(irregular, 99))
                context = schedule.calendar_week_context(
                    irregular, "2026-11-12T12:00:00Z")
                self.assertEqual(context["currentWeek"], 5)
                self.assertEqual(context["nextWeek"], 7)
                self.assertEqual(context["forecastWeeks"], [5, 7])
                self.assertTrue(context["orderedCalendar"])
                self.assertTrue(context["currentWeekVerified"])
                final_context = schedule.calendar_week_context(
                    irregular, "2026-12-01T00:00:00Z", fallback_week=7)
                self.assertEqual(final_context["forecastWeeks"], [7])
                self.assertIsNone(final_context["nextWeek"])
                provisional_context = schedule.calendar_week_context(
                    [], "2026-12-01T00:00:00Z", fallback_week=24)
                self.assertEqual(provisional_context["forecastWeeks"], [24, 25])
                self.assertFalse(provisional_context["orderedCalendar"])
                self.assertFalse(provisional_context["currentWeekVerified"])
                self.assertEqual(provisional_context["currentWeekSource"],
                                 "numerical_nba_week_fallback")
                # Season rollover uses the 2027 calendar/schedule revision.
                schedule.store_schedule_revision(
                    db, load_task5_fixture("nba_schedule_raw_2027.json"),
                    known_from="2027-06-01T00:00:00Z")
                boundary_2027_rows = [
                    {key: value for key, value in row.items()
                     if key not in ("source", "verified", "leagueId")}
                    for row in load_task5_fixture("boundaries_2027.json")["boundaries"]
                ]
                boundary_2027 = schedule.normalize_boundaries(
                    boundary_2027_rows,
                    default_source="sleeper_matchup_calendar", default_verified=True)
                rollover = schedule.import_boundaries(
                    db, league="1411448359499075584", season="2027",
                    boundaries=boundary_2027,
                    known_from="2027-06-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                state = schedule.schedule_state(
                    db, league="1411448359499075584", season="2027",
                    cutoff="2027-10-20T00:00:00Z")
                self.assertEqual(state["calendar"]["revisionId"],
                                 rollover["revisionId"])
                self.assertEqual(state["calendar"]["weekContext"]["currentWeek"], 1)
                self.assertFalse(state["provisional"])
                resolved_2027 = schedule.resolve_game(
                    db, "1411448359499075584", "0022700001",
                    cutoff="2027-10-20T00:00:00Z")
                self.assertEqual(resolved_2027["season"], "2027")
                self.assertTrue(resolved_2027["weekAssignmentVerified"])
            finally:
                db.close()


class RetentionTest(unittest.TestCase):
    NOW = "2026-12-20T12:00:00+00:00"
    OLD_TIPOFF = "2026-12-05T12:00:00+00:00"
    OLD_ISSUED = "2026-12-04T12:00:00+00:00"
    RECENT_TIPOFF = "2026-12-18T12:00:00+00:00"
    RECENT_ISSUED = "2026-12-17T12:00:00+00:00"
    CLEAN_ENV = {key: value for key, value in os.environ.items()
                 if key != "FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS"}

    def test_retention_is_off_by_default_and_resolves_explicit_windows(self):
        with mock.patch.dict(os.environ, self.CLEAN_ENV, clear=True):
            self.assertIsNone(retention.resolve_retention_days())
            with mock.patch.dict(os.environ, {
                    **self.CLEAN_ENV,
                    retention.ENV_RETENTION_DAYS: "  "}, clear=True):
                self.assertIsNone(retention.resolve_retention_days())
            with TemporaryDirectory() as tmp:
                db = connect(Path(tmp) / "config.db")
                try:
                    with mock.patch.object(service, "_refresh",
                                           return_value={"ok": True}) as refreshed:
                        self.assertEqual(
                            service.refresh(db, "1", "user", roster="7"), {"ok": True})
                        self.assertIsNone(refreshed.call_args.kwargs["retention_days"])
                    with self.assertRaises(ValueError):
                        retention.run_maintenance(db)
                    for bad in (-1, float("nan"), float("inf"), True, "bad"):
                        with self.assertRaises(ValueError):
                            retention.resolve_retention_days(bad)
                finally:
                    db.close()
        with mock.patch.dict(os.environ, {
                **self.CLEAN_ENV,
                retention.ENV_RETENTION_DAYS: "14"}, clear=True):
            self.assertEqual(retention.resolve_retention_days(), 14.0)
            self.assertEqual(retention.resolve_retention_days(3), 3.0)
            with TemporaryDirectory() as tmp:
                db = connect(Path(tmp) / "config-env.db")
                try:
                    with mock.patch.object(service, "_refresh",
                                           return_value={"ok": True}) as refreshed:
                        service.refresh(db, "1", "user", roster="7")
                        self.assertEqual(refreshed.call_args.kwargs["retention_days"], 14.0)
                    with mock.patch.object(service, "_refresh",
                                           return_value={"ok": True}) as refreshed:
                        service.refresh(db, "1", "user", roster="7", retention_days=0)
                        self.assertEqual(refreshed.call_args.kwargs["retention_days"], 0.0)
                    with mock.patch.object(service, "_refresh") as refreshed:
                        with self.assertRaises(ValueError):
                            service.refresh(db, "1", "user", retention_days=True)
                        refreshed.assert_not_called()
                finally:
                    db.close()
        with mock.patch.dict(os.environ, {
                **self.CLEAN_ENV,
                retention.ENV_RETENTION_DAYS: "invalid"}, clear=True):
            with self.assertRaises(ValueError):
                retention.resolve_retention_days()


    def test_dry_run_reports_without_mutating_legacy_schema(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.db"
            db = sqlite3.connect(path)
            try:
                db.executescript("""
                  CREATE TABLE appearances (
                    game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL,
                    body BLOB NOT NULL, PRIMARY KEY(game, player)
                  ) WITHOUT ROWID;
                  CREATE TABLE scorecard_inputs (
                    league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
                    game TEXT NOT NULL, date TEXT, week INTEGER,
                    scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
                    forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
                    lead_hours REAL NOT NULL, forecast_basis TEXT NOT NULL,
                    scoring_weights TEXT NOT NULL, quantiles TEXT NOT NULL,
                    draws BLOB NOT NULL, recorded_at TEXT NOT NULL,
                    PRIMARY KEY(league, roster, player, game, scoring_version,
                                model_version, issued_at)
                  ) WITHOUT ROWID;
                  CREATE TABLE scorecard_records (
                    league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
                    game TEXT NOT NULL, date TEXT NOT NULL, week INTEGER,
                    scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
                    forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
                    lead_hours REAL NOT NULL, actual_fpts REAL NOT NULL,
                    quantiles TEXT NOT NULL, probabilities TEXT NOT NULL,
                    crps REAL NOT NULL, median_abs_error REAL NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY(league, roster, player, game, scoring_version,
                                model_version, issued_at)
                  ) WITHOUT ROWID;
                """)
                final = dict(game_row("2026-12-05", pts=25), player="p1",
                             game="g-old", min=32)
                db.execute("INSERT INTO appearances VALUES (?,?,?,?)",
                           ("g-old", "p1", "2026-12-05", pack(final)))
                draws = pack([20, 25, 30])
                quantiles = json.dumps([15, 20, 25, 30, 35])
                db.execute("INSERT INTO scorecard_inputs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           ("1", "7", "p1", "g-old", "2026-12-05", 8, "s1", "m1",
                            "f-old", self.OLD_ISSUED, self.OLD_TIPOFF, 24.0,
                            "assumes_playing", json.dumps({"pts": 1}), quantiles,
                            draws, self.OLD_ISSUED))
                db.execute("INSERT INTO scorecard_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           ("1", "7", "p1", "g-old", "2026-12-05", 8, "s1", "m1",
                            "f-old", self.OLD_ISSUED, self.OLD_TIPOFF, 24.0, 25.0,
                            quantiles, json.dumps([0.5, 1.0, 0.5, 0.0, 0.0]),
                            1.0, 0.0, self.OLD_ISSUED))
                db.commit()
                self.assertNotIn("draws_expired_at", {
                    row[1] for row in db.execute("PRAGMA table_info(scorecard_inputs)")})
                dry = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, dry_run=True,
                    league="1", roster="7")
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(dry["wouldExpireInputs"], 1)
                self.assertEqual(dry["expiredInputs"], 0)
                self.assertEqual(dry["wouldExpireDrawBytes"], len(draws))
                self.assertEqual(dry["expiredDrawInputsIfApplied"], 1)
                self.assertEqual(dry["preserved"]["scorecardRecords"], 1)
                self.assertEqual(dry["preserved"]["appearances"], 1)
                self.assertNotIn("draws_expired_at", {
                    row[1] for row in db.execute("PRAGMA table_info(scorecard_inputs)")})
                self.assertEqual(
                    db.execute("SELECT draws FROM scorecard_inputs").fetchone()[0], draws)
                applied = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW,
                    league="1", roster="7")
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["expiredInputs"], 1)
                self.assertEqual(applied["expiredDrawInputs"], 1)
                self.assertEqual(
                    db.execute("SELECT draws_expired_at FROM scorecard_inputs").fetchone()[0],
                    self.NOW)
                self.assertEqual(unpack(db.execute(
                    "SELECT draws FROM scorecard_inputs").fetchone()[0]), [])
                second = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(second["expiredInputs"], 0)
                self.assertEqual(second["alreadyExpiredInputs"], 1)
                self.assertEqual(second["expiredDrawInputs"], 1)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()


    def test_opt_in_maintenance_preserves_pending_late_finals_and_history(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "maintenance.db")
            try:
                history = [
                    dict(game_row("2026-11-29", pts=pts), player=f"h{index}",
                         game=f"h{index}")
                    for index, pts in enumerate((10, 20, 30, 40))
                ]
                _save_appearances(db, history, "2026-11-29T12:00:00+00:00")
                _save_appearances(db, [dict(history[0], pts=100)],
                                  "2026-12-02T00:00:00+00:00")
                for player, game, pts, known in (
                        ("p_old", "g-old", 25, "2026-12-06T00:00:00+00:00"),
                        ("p_recent", "g-recent", 26, "2026-12-19T00:00:00+00:00")):
                    day = "2026-12-05" if player == "p_old" else "2026-12-18"
                    save_retention_final(db, player, game, day, pts=pts, known=known)
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [
                        {"player": "p_old", "game": "g-old", "date": "2026-12-05",
                         "tipoff": self.OLD_TIPOFF, "forecast_id": "f_old",
                         "draws": [20, 25, 30], "projected": forecast_projection(25)},
                        {"player": "p_pend", "game": "g-pend", "date": "2026-12-05",
                         "tipoff": self.OLD_TIPOFF, "forecast_id": "f_pend",
                         "draws": [18, 22], "projected": forecast_projection(20)},
                        {"player": "p_cancel", "game": "g-cancel", "date": "2026-12-05",
                         "tipoff": self.OLD_TIPOFF, "forecast_id": "f_cancel",
                         "draws": [15, 20], "projected": forecast_projection(18)},
                        {"player": "p_un", "game": "g-un", "date": "2026-12-05",
                         "tipoff": self.OLD_TIPOFF, "forecast_id": "f_un",
                         "draws": [28, 32], "projected": forecast_projection(30)},
                        {"player": "p_zero", "game": "g-zero", "date": "2026-12-05",
                         "tipoff": self.OLD_TIPOFF, "forecast_id": "f_zero",
                         "basis": "official_status_zero", "draws": None,
                         "projected": forecast_projection(0)},
                    ])
                add_retention_snapshot(
                    db, "1", "7", self.RECENT_ISSUED, [
                        {"player": "p_recent", "game": "g-recent", "date": "2026-12-18",
                         "tipoff": self.RECENT_TIPOFF, "forecast_id": "f_recent",
                         "draws": [22, 26, 30], "projected": forecast_projection(26)},
                    ])
                db.execute("CREATE TABLE confirmed_canceled_games(game TEXT PRIMARY KEY, status TEXT)")
                db.execute("INSERT INTO confirmed_canceled_games VALUES ('g-cancel','confirmed')")
                db.execute("INSERT INTO team_games VALUES ('tg1','DEN',?)",
                           (pack({"game": "tg1", "team": "DEN"}),))
                first = update_scorecard(db, "1", now=utc())
                self.assertEqual(first["written"], 2)
                self.assertEqual(first["pendingInputs"], 3)
                old_before = db.execute("""SELECT quantiles, forecast_id, issued_at,
                                                  model_version, scoring_version
                                           FROM scorecard_inputs WHERE player='p_old'""").fetchone()
                # A late final arrives after the initial persist and before
                # maintenance runs: its draws must stay until it is graded.
                save_retention_final(db, "p_un", "g-un", "2026-12-05", pts=30,
                                     known="2026-12-06T12:00:00+00:00")
                preserved_before = retention._preserved_counts(db)
                self.assertEqual(preserved_before["appearanceRevisions"], 1)
                self.assertEqual(preserved_before["scorecardRecords"], 2)
                self.assertEqual(preserved_before["scorecardThresholds"], 1)
                self.assertEqual(preserved_before["scorecardGridEvidence"], 1)
                dry = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, dry_run=True,
                    league="1", roster="7")
                self.assertEqual(dry["wouldExpireInputs"], 2)
                self.assertEqual(dry["pendingInputsProtected"], 1)
                self.assertEqual(dry["ungradedInputsProtected"], 1)
                self.assertEqual(dry["confirmedCanceledInputs"], 1)
                self.assertEqual(dry["withinWindowInputs"], 1)
                result = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertTrue(result["applied"])
                self.assertEqual(result["retentionDays"], 7.0)
                self.assertEqual(result["expiredInputs"], 2)
                self.assertEqual(result["expiredDrawInputs"], 2)
                self.assertEqual(result["retainedFullDrawInputs"], 3)
                self.assertEqual(result["pendingInputsProtected"], 1)
                self.assertEqual(result["ungradedInputsProtected"], 1)
                self.assertEqual(result["confirmedCanceledInputs"], 1)
                self.assertEqual(result["pendingDecisions"], 0)
                # In the integrated build service.connect() installs the
                # task 4 decision tables, so protection support is reported.
                self.assertTrue(result["decisionProtectionSupported"])
                self.assertEqual(result["preserved"], preserved_before)
                self.assertEqual(
                    retention._preserved_counts(db), preserved_before)
                rows = {row[0]: row[1:] for row in db.execute(
                    """SELECT player, draws, draws_expired_at, quantiles,
                              forecast_id, issued_at, model_version, scoring_version
                       FROM scorecard_inputs""")}
                self.assertEqual(unpack(rows["p_old"][0]), [])
                self.assertEqual(rows["p_old"][1], self.NOW)
                self.assertEqual(json.loads(rows["p_old"][2]), json.loads(old_before[0]))
                self.assertEqual(rows["p_old"][3:], ("f_old", self.OLD_ISSUED, "m1", "s1"))
                self.assertEqual(unpack(rows["p_cancel"][0]), [])
                self.assertIsNotNone(rows["p_cancel"][1])
                self.assertIsNone(rows["p_pend"][1])
                self.assertEqual(unpack(rows["p_pend"][0]), [18, 22])
                self.assertIsNone(rows["p_un"][1])
                self.assertEqual(unpack(rows["p_un"][0]), [28, 32])
                self.assertIsNone(rows["p_recent"][1])
                self.assertEqual(unpack(rows["p_recent"][0]), [22, 26, 30])
                self.assertIsNone(rows["p_zero"][1])
                self.assertEqual(unpack(rows["p_zero"][0]), [])
                # Re-persisting the still-retained snapshot must not overwrite
                # an expired marker with the old full draws.
                regraded = update_scorecard(db, "1", now=utc())
                # p_old is regraded exactly from compact histogram evidence,
                # p_un from its now-arrived final, and p_recent stays current.
                self.assertEqual(regraded["written"], 3)
                self.assertEqual(regraded["pendingInputs"], 2)
                markers = dict(db.execute(
                    "SELECT player, draws_expired_at FROM scorecard_inputs").fetchall())
                self.assertEqual(markers["p_old"], self.NOW)
                self.assertEqual(markers["p_cancel"], self.NOW)
                self.assertIsNone(markers["p_un"])
                record_count = db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0]
                self.assertEqual(record_count, 3)
                # The late final was gradeable from retained draws; once
                # graded its draws may expire while its record remains.
                after_late = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(after_late["expiredInputs"], 1)
                self.assertEqual(after_late["alreadyExpiredInputs"], 2)
                self.assertEqual(after_late["expiredDrawInputs"], 3)
                self.assertEqual(after_late["preserved"]["scorecardRecords"], 3)
                update_scorecard(db, "1", now=utc())
                markers = dict(db.execute(
                    "SELECT player, draws_expired_at FROM scorecard_inputs").fetchall())
                self.assertEqual(markers["p_un"], self.NOW)
                self.assertEqual(unpack(db.execute(
                    "SELECT draws FROM scorecard_inputs WHERE player='p_un'").fetchone()[0]), [])
                final_pass = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(final_pass["expiredInputs"], 0)
                self.assertEqual(final_pass["alreadyExpiredInputs"], 3)
                self.assertEqual(final_pass["expiredDrawInputs"], 3)
                self.assertEqual(final_pass["preserved"], {
                    **after_late["preserved"], "scorecardRecords": 3})
                scored = scorecard(db, "1")
                self.assertEqual(scored["recordCount"], 3)
                self.assertEqual(scored["expiredDrawInputs"], 3)
                self.assertFalse(scored["drawsComplete"])
                self.assertEqual(scored["drawsStatus"], "partial_draws_expired")
                self.assertEqual(scored["thresholds"][0]["basis"], "historical_quantiles")
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_expired_draw_reporting_in_evaluation_and_scorecard(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "expired-report.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts), player=f"h{index}",
                              game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                save_retention_final(db, "p_old", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                save_retention_final(db, "p_new", "g-new", "2026-12-18", pts=23,
                                     known="2026-12-19T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p_old", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f_old",
                        "draws": [20, 25, 30], "projected": forecast_projection(25),
                    }])
                add_retention_snapshot(
                    db, "1", "7", self.RECENT_ISSUED, [{
                        "player": "p_new", "game": "g-new", "date": "2026-12-18",
                        "tipoff": self.RECENT_TIPOFF, "forecast_id": "f_new",
                        "draws": [22, 23, 24], "projected": forecast_projection(23),
                    }])
                update_scorecard(db, "1", now=utc())
                before = scorecard(db, "1")
                self.assertEqual(before["recordCount"], 2)
                self.assertEqual(before["expiredDrawInputs"], 0)
                self.assertTrue(before["drawsComplete"])
                evaluated_before = evaluate(db, "1", threshold=27)
                self.assertEqual(evaluated_before["customThreshold"]["status"], "available")
                self.assertTrue(evaluated_before["customThreshold"]["evaluable"])
                self.assertEqual(set(evaluated_before["customThreshold"]["brierByModel"]), {"m1"})
                self.assertIsNotNone(evaluated_before["customThreshold"]["brier"])
                self.assertEqual(evaluated_before["customThreshold"]["brier"],
                                 evaluated_before["customThreshold"]["brierByModel"]["m1"])
                self.assertEqual(evaluated_before["models"][0]["thresholdBrierStatus"], "available")
                old_record = db.execute(
                    """SELECT quantiles, probabilities, actual_fpts, crps
                       FROM scorecard_records WHERE player='p_old'""").fetchone()
                result = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(result["expiredInputs"], 1)
                db.execute("DELETE FROM snapshots WHERE issued=?", (self.OLD_ISSUED,))
                scored = scorecard(db, "1")
                self.assertEqual(scored["recordCount"], 2)
                self.assertEqual(scored["expiredDrawInputs"], 1)
                self.assertFalse(scored["drawsComplete"])
                self.assertEqual(scored["drawsStatus"], "partial_draws_expired")
                self.assertEqual(scored["models"], before["models"])
                self.assertEqual(scored["thresholds"], before["thresholds"])
                self.assertEqual(db.execute(
                    """SELECT quantiles, probabilities, actual_fpts, crps
                       FROM scorecard_records WHERE player='p_old'""").fetchone(),
                    old_record)
                evaluated = evaluate(db, "1", threshold=27)
                self.assertEqual(evaluated["expiredDraws"], 1)
                self.assertEqual(evaluated["expiredDrawByModel"], {"m1": 1})
                self.assertEqual(evaluated["expiredDrawModels"], ["m1"])
                self.assertEqual(evaluated["histogramEvaluated"], 1)
                self.assertEqual(evaluated["histogramEvaluatedByModel"], {"m1": 1})
                self.assertEqual(evaluated["unavailableDraws"], 0)
                self.assertEqual(evaluated["unavailableByReason"], {})
                # Full draws are physically gone, but exact compact histogram
                # evidence keeps every metric evaluable without stale data.
                self.assertFalse(evaluated["drawsComplete"])
                self.assertTrue(evaluated["distributionEvidenceComplete"])
                self.assertEqual(evaluated["metricsStatus"], "available")
                model = evaluated["models"][0]
                self.assertEqual(model["playedGames"], 2)
                self.assertEqual(model["expiredDrawRevisions"], 1)
                self.assertEqual(model["histogramEvaluatedRevisions"], 1)
                self.assertFalse(model["drawsComplete"])
                self.assertEqual(model["metricsStatus"], "available")
                self.assertIsNotNone(model["thresholdBrier"])
                self.assertEqual(model["thresholdBrier"],
                                 evaluated_before["models"][0]["thresholdBrier"])
                self.assertEqual(model["thresholdBrierStatus"], "available")
                custom = evaluated["customThreshold"]
                self.assertEqual(custom["scoreToBeat"], 27.0)
                self.assertEqual(custom["status"], "available")
                self.assertTrue(custom["evaluable"])
                self.assertIsNotNone(custom["brier"])
                self.assertEqual(custom["brier"],
                                 evaluated_before["customThreshold"]["brier"])
                self.assertEqual(custom["brierByModel"],
                                 {"m1": evaluated_before["customThreshold"]["brier"]})
                self.assertEqual(custom["expiredDrawRevisions"], 1)
                self.assertEqual(custom["expiredDrawByModel"], {"m1": 1})
                self.assertEqual(custom["histogramEvaluatedRevisions"], 1)
                self.assertEqual(custom["unavailableRevisions"], 0)
                self.assertIn("compact distribution evidence", custom["message"])
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_threshold_evidence_is_preserved_and_missing_history_reported(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "evidence.db")
            try:
                history = [
                    dict(game_row("2026-11-29", pts=pts), player=f"h{index}",
                         game=f"h{index}")
                    for index, pts in enumerate((10, 20, 30, 40))
                ]
                _save_appearances(db, history, "2026-11-29T12:00:00+00:00")
                _save_appearances(db, [dict(history[0], pts=100)],
                                  "2026-12-02T00:00:00+00:00")
                save_retention_final(db, "p1", "g1", "2026-12-01", pts=25,
                                     known="2026-12-02T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", "2026-11-30T12:00:00+00:00", [{
                        "player": "p1", "game": "g1", "date": "2026-12-01",
                        "tipoff": "2026-12-01T12:00:00+00:00",
                        "forecast_id": "f1", "issued": "2026-11-30T12:00:00+00:00",
                        "draws": [25, 26], "projected": forecast_projection(25),
                    }])
                update_scorecard(db, "1", now=utc())
                frozen = scorecard(db, "1")["thresholds"][0]
                self.assertEqual(frozen["basis"], "historical_quantiles")
                self.assertEqual(frozen["basedThrough"], "2026-11-29")
                threshold_row = db.execute(
                    """SELECT incomplete_history, missing_evidence
                       FROM scorecard_thresholds WHERE league='1'""").fetchone()
                self.assertEqual(threshold_row, (0, "[]"))
                evidence = unpack(db.execute(
                    "SELECT payload FROM scorecard_grid_evidence").fetchone()[0])
                self.assertEqual(evidence["scores"], [10.0, 20.0, 30.0, 40.0])
                self.assertEqual(score_thresholds(evidence["scores"]), frozen["scores"])
                revision_before = db.execute(
                    "SELECT body FROM appearance_revisions").fetchone()[0]
                preserved_before = retention._preserved_counts(db)
                self.assertEqual(preserved_before["appearanceRevisions"], 1)
                self.assertEqual(preserved_before["scorecardThresholds"], 1)
                self.assertEqual(preserved_before["scorecardGridEvidence"], 1)
                result = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(result["expiredInputs"], 1)
                self.assertEqual(result["preserved"], preserved_before)
                db.execute("DELETE FROM snapshots")
                update_scorecard(db, "1", now=utc())
                after = scorecard(db, "1")
                self.assertEqual(after["thresholds"][0], frozen)
                self.assertEqual(after["recordCount"], 1)
                self.assertEqual(db.execute(
                    "SELECT body FROM appearance_revisions").fetchone()[0],
                    revision_before)
                self.assertEqual(unpack(db.execute(
                    "SELECT payload FROM scorecard_grid_evidence").fetchone()[0]),
                    evidence)
                reconstructed = _grid_for(
                    db, "1", "s1", {"pts": 1}, "2026-11-30T12:00:00+00:00",
                    persist=False, now=None)
                self.assertEqual(reconstructed["scores"], frozen["scores"])
                self.assertEqual(reconstructed["basis"], "historical_quantiles")
                self.assertFalse(reconstructed["incompleteHistory"])
                # Simulate missing historical evidence for a new unfrozen grid:
                # the appearance was first known before the cutoff but its
                # version is no longer present in appearance_revisions.
                db.execute("""UPDATE appearances SET known_from=?
                              WHERE game='h3' AND player='h3'""",
                           ("2026-12-02T00:00:00+00:00",))
                save_retention_final(db, "p2", "g2", "2026-12-01", pts=22,
                                     known="2026-12-02T00:00:00+00:00")
                add_retention_snapshot(
                    db, "2", "8", "2026-11-30T12:00:00+00:00", [{
                        "player": "p2", "game": "g2", "date": "2026-12-01",
                        "tipoff": "2026-12-01T12:00:00+00:00",
                        "forecast_id": "f2", "issued": "2026-11-30T12:00:00+00:00",
                        "draws": [22, 24], "projected": forecast_projection(23),
                    }])
                update_scorecard(db, "2", now=utc())
                self.assertEqual(scorecard(db, "2")["thresholds"][0]["basis"],
                                 "incomplete_history")
                incomplete = evaluate(db, "2")["scoreThresholds"][0]
                self.assertTrue(incomplete["incompleteHistory"])
                self.assertEqual(incomplete["missingEvidenceCount"], 1)
                self.assertEqual(incomplete["missingEvidence"][0]["game"], "h3")
                self.assertEqual(incomplete["missingEvidence"][0]["player"], "h3")
                stored = db.execute(
                    """SELECT incomplete_history, missing_evidence
                       FROM scorecard_thresholds WHERE league='2'""").fetchone()
                self.assertEqual(stored[0], 1)
                self.assertEqual(json.loads(stored[1])[0]["game"], "h3")
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()


    def test_pending_decisions_protect_revisions_and_report_expired_semantics(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "decisions.db")
            try:
                players = (
                    ("p_pending", "g_pending", "f_pending", [21, 24]),
                    ("p_graded", "g_graded", "f_graded", [22, 25]),
                    ("p_latest", "g_latest", "f_latest", [23, 26]),
                    ("p_latest_graded", "g_latest_graded", "f_latest_graded", [24, 27]),
                )
                for player, game, _, _ in players:
                    save_retention_final(
                        db, player, game, "2026-12-05", pts=25,
                        known="2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [
                        {"player": player, "game": game, "date": "2026-12-05",
                         "tipoff": self.OLD_TIPOFF, "forecast_id": forecast_id,
                         "draws": draws, "projected": forecast_projection(25)}
                        for player, game, forecast_id, draws in players
                    ])
                update_scorecard(db, "1", now=utc())
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 4)
                db.executescript("""
                  DROP TABLE IF EXISTS lock_in_decisions;
                  DROP TABLE IF EXISTS lock_in_decision_results;
                  CREATE TABLE lock_in_decisions (
                    decision_id TEXT PRIMARY KEY,
                    league TEXT NOT NULL,
                    roster TEXT NOT NULL,
                    player TEXT,
                    week INTEGER,
                    decision_at TEXT NOT NULL,
                    issued_at TEXT,
                    score_to_beat REAL,
                    odds_payload TEXT NOT NULL
                  );
                  CREATE TABLE lock_in_decision_results (
                    decision_id TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    grade_status TEXT,
                    payload TEXT,
                    PRIMARY KEY(decision_id, recorded_at)
                  ) WITHOUT ROWID;
                """)
                def add_decision(decision_id, player, game, forecast_id, *, issued):
                    odds = {
                        "games": [{
                            "gameId": game, "forecastId": forecast_id,
                            "forecastBasis": "assumes_playing",
                            "pBeatsScoreIfPlays": 0.4,
                        }],
                        "selectedGameIds": [game],
                        "pBeatsScoreIfPlaysSelectedGames": 0.4,
                    }
                    db.execute(
                        """INSERT INTO lock_in_decisions VALUES (?,?,?,?,?,?,?,?,?)""",
                        (decision_id, "1", "7", player, 8, "2026-12-04T11:00:00+00:00",
                         issued, 22.0, json.dumps(odds)))
                add_decision("d_pending", "p_pending", "g_pending", "f_pending",
                             issued=self.OLD_ISSUED)
                add_decision("d_graded", "p_graded", "g_graded", "f_graded",
                             issued=self.OLD_ISSUED)
                add_decision("d_latest_pending", "p_latest", "g_latest", "f_latest",
                             issued=self.OLD_ISSUED)
                add_decision("d_latest_graded", "p_latest_graded", "g_latest_graded",
                             "f_latest_graded", issued=self.OLD_ISSUED)
                add_decision("d_snapshot", "p_snapshot", "g_snapshot", "f_protected",
                             issued=None)
                db.execute(
                    """INSERT INTO lock_in_decision_results
                       VALUES ('d_graded','2026-12-06T00:00:00+00:00','graded',NULL)""")
                db.execute(
                    """INSERT INTO lock_in_decision_results
                       VALUES ('d_latest_pending','2026-12-06T00:00:00+00:00','graded',NULL)""")
                db.execute(
                    """INSERT INTO lock_in_decision_results
                       VALUES ('d_latest_pending','2026-12-07T00:00:00+00:00','pending',NULL)""")
                db.execute(
                    """INSERT INTO lock_in_decision_results
                       VALUES ('d_latest_graded','2026-12-06T00:00:00+00:00','pending',NULL)""")
                db.execute(
                    """INSERT INTO lock_in_decision_results
                       VALUES ('d_latest_graded','2026-12-07T00:00:00+00:00',NULL,?)""",
                    (json.dumps({"gradeStatus": "excluded", "reason": "not eligible"}),))
                add_retention_snapshot(
                    db, "1", "7", "2026-11-02T00:00:00+00:00", [{
                        "player": "p_snapshot", "game": "g_snapshot",
                        "date": "2026-11-03", "tipoff": "2026-11-03T00:00:00+00:00",
                        "forecast_id": "f_protected", "draws": [10, 12],
                        "projected": forecast_projection(11),
                    }])
                add_retention_snapshot(
                    db, "1", "7", "2026-11-01T00:00:00+00:00", [{
                        "player": "p_deleted", "game": "g_deleted",
                        "date": "2026-11-02", "tipoff": "2026-11-02T00:00:00+00:00",
                        "forecast_id": "f_unprotected", "draws": [10, 12],
                        "projected": forecast_projection(11),
                    }])
                for day in range(5, 29):
                    stamp = f"2026-12-{day:02}T00:00:00+00:00"
                    add_retention_snapshot(
                        db, "1", "7", stamp, [{
                            "player": f"extra{day}", "game": f"g-extra-{day}",
                            "date": "2026-12-30", "tipoff": "2026-12-30T00:00:00+00:00",
                            "forecast_id": f"f-extra-{day}", "draws": [10, 12],
                            "projected": forecast_projection(11),
                        }])
                pruned = retention.prune_snapshots(db, "1", "7", keep=24)
                self.assertEqual(pruned["deleted"], 1)
                self.assertEqual(pruned["protected"], 2)
                self.assertEqual(pruned["retained"], 26)
                self.assertEqual(pruned["pendingDecisions"], 3)
                self.assertEqual(pruned["pendingDecisionIds"],
                                 ["d_latest_pending", "d_pending", "d_snapshot"])
                self.assertTrue(pruned["decisionProtectionSupported"])
                self.assertEqual(pruned["decisionProtectionWarnings"], [])
                protected = set(pruned["protectedIssued"])
                self.assertIn(self.OLD_ISSUED, protected)
                self.assertIn("2026-11-02T00:00:00+00:00", protected)
                remaining = {row[0] for row in db.execute("SELECT issued FROM snapshots")}
                self.assertEqual(len(remaining), 26)
                self.assertNotIn("2026-11-01T00:00:00+00:00", remaining)
                available = retention.revision_status(
                    db, "1", "7", "2026-11-02T00:00:00+00:00", "f_protected")
                self.assertEqual(available["status"], "available")
                self.assertIsNone(available["code"])
                self.assertTrue(available["snapshotRetained"])
                self.assertTrue(available["forecastIdPresent"])
                missing = retention.revision_status(
                    db, "1", "7", "2026-11-02T00:00:00+00:00", "f-wrong")
                self.assertEqual(missing["status"], "missing")
                self.assertEqual(missing["code"], retention.FORECAST_REVISION_MISSING)
                self.assertEqual(missing["error"], retention.FORECAST_REVISION_MISSING)
                self.assertFalse(missing["forecastIdPresent"])
                self.assertTrue(missing["snapshotRetained"])
                expired = retention.revision_status(
                    db, "1", "7", "2026-11-01T00:00:00+00:00", "f_unprotected")
                self.assertEqual(expired["status"], "expired")
                self.assertEqual(expired["code"], retention.FORECAST_REVISION_EXPIRED)
                self.assertEqual(expired["error"], retention.FORECAST_REVISION_EXPIRED)
                self.assertFalse(expired["snapshotRetained"])
                self.assertFalse(expired["retainedMetadata"])
                self.assertEqual(expired["metadataRows"], 0)
                self.assertEqual(expired["issuesAt"] if "issuesAt" in expired else
                                 expired["issuedAt"], "2026-11-01T00:00:00+00:00")
                self.assertIn("original decision log remains readable",
                              expired["message"])
                result = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(result["pendingDecisions"], 3)
                self.assertEqual(result["protectedForecastIds"], 3)
                self.assertTrue(result["decisionProtectionSupported"])
                self.assertEqual(result["decisionProtectionWarnings"], [])
                self.assertEqual(result["decisionProtectedInputs"], 2)
                self.assertEqual(result["expiredInputs"], 2)
                self.assertEqual(result["expiredDrawInputs"], 2)
                self.assertEqual(result["retainedFullDrawInputs"], 2)
                markers = dict(db.execute(
                    "SELECT player, draws_expired_at FROM scorecard_inputs").fetchall())
                self.assertIsNone(markers["p_pending"])
                self.assertIsNone(markers["p_latest"])
                self.assertEqual(markers["p_graded"], self.NOW)
                self.assertEqual(markers["p_latest_graded"], self.NOW)
                self.assertGreater(len(unpack(db.execute(
                    "SELECT draws FROM scorecard_inputs WHERE player='p_pending'"
                ).fetchone()[0])), 0)
                self.assertEqual(unpack(db.execute(
                    "SELECT draws FROM scorecard_inputs WHERE player='p_graded'"
                ).fetchone()[0]), [])
                # Original decision entries and all appended results stay readable.
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 5)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM lock_in_decision_results").fetchone()[0], 5)
                pending_row = db.execute(
                    """SELECT odds_payload FROM lock_in_decisions
                       WHERE decision_id='d_pending'""").fetchone()[0]
                self.assertEqual(json.loads(pending_row)["games"][0]["forecastId"],
                                 "f_pending")
                again = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(again["expiredInputs"], 0)
                self.assertEqual(again["alreadyExpiredInputs"], 2)
                self.assertEqual(again["decisionProtectedInputs"], 2)
                self.assertEqual(again["expiredDrawInputs"], 2)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()


    def test_refresh_retention_orchestration_protects_form_states(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "refresh-retention.db")
            try:
                save_retention_final(db, "p_old", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p_old", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f_old",
                        "draws": [20, 25, 30], "projected": forecast_projection(25),
                    }])
                update_scorecard(db, "1", now=utc())
                db.execute("DROP TABLE IF EXISTS lock_in_decisions")
                db.execute("DROP TABLE IF EXISTS lock_in_decision_results")
                db.execute("""CREATE TABLE lock_in_decisions (
                    decision_id TEXT PRIMARY KEY, league TEXT, roster TEXT,
                    issued_at TEXT, odds_payload TEXT)""")
                db.execute("CREATE TABLE lock_in_decision_results (decision_id TEXT)")
                db.execute(
                    """INSERT INTO lock_in_decisions VALUES ('d1','1','7',?,?)""",
                    ("2026-11-01T00:00:00+00:00", json.dumps({
                        "games": [{"gameId": "g-prot", "forecastId": "f_protected"}],
                    })))
                add_retention_snapshot(
                    db, "1", "7", "2026-11-01T00:00:00+00:00", [{
                        "player": "p_prot", "game": "g-prot", "date": "2026-11-02",
                        "tipoff": "2026-11-02T00:00:00+00:00",
                        "forecast_id": "f_protected", "draws": [10, 12],
                        "projected": forecast_projection(11),
                    }])
                add_retention_snapshot(
                    db, "1", "7", "2026-10-31T00:00:00+00:00", [{
                        "player": "p_del", "game": "g-del", "date": "2026-11-01",
                        "tipoff": "2026-11-01T00:00:00+00:00",
                        "forecast_id": "f_deleted", "draws": [10, 12],
                        "projected": forecast_projection(11),
                    }])
                for day in range(5, 29):
                    stamp = f"2026-12-{day:02}T00:00:00+00:00"
                    add_retention_snapshot(
                        db, "1", "7", stamp, [{
                            "player": f"extra{day}", "game": f"g-extra-{day}",
                            "date": "2026-12-30", "tipoff": "2026-12-30T00:00:00+00:00",
                            "forecast_id": f"f-extra-{day}", "draws": [10, 12],
                            "projected": forecast_projection(11),
                        }])
                for player, as_of in (
                        ("p_old", self.OLD_ISSUED),
                        ("p_prot", "2026-11-01T00:00:00+00:00"),
                        ("p_del", "2026-10-31T00:00:00+00:00")):
                    db.execute(
                        """INSERT INTO form_states VALUES (?,?,?,?,?)""",
                        (player, as_of, "v1", "hash", pack({"state": player})))
                summary = service._apply_refresh_retention(
                    db, "1", "7", now=self.NOW, retention_days=7)
                self.assertIsNotNone(summary)
                self.assertEqual(summary["expiredInputs"], 1)
                self.assertEqual(summary["snapshots"]["deleted"], 2)
                self.assertEqual(summary["snapshots"]["protected"], 1)
                self.assertEqual(summary["snapshots"]["retained"], 25)
                self.assertEqual(summary["snapshots"]["protectedIssued"],
                                 ["2026-11-01T00:00:00+00:00"])
                form_players = {row[0] for row in db.execute(
                    "SELECT DISTINCT player FROM form_states")}
                self.assertEqual(form_players, {"p_prot"})
                self.assertEqual(db.execute(
                    "SELECT draws_expired_at FROM scorecard_inputs"
                ).fetchone()[0], self.NOW)
                again = service._apply_refresh_retention(
                    db, "1", "7", now=self.NOW, retention_days=None)
                self.assertIsNone(again)
                self.assertEqual({row[0] for row in db.execute(
                    "SELECT DISTINCT player FROM form_states")}, {"p_prot"})
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()


    def test_maintenance_cli_requires_opt_in_and_supports_dry_run_and_apply(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cli.db"
            db = connect(path)
            try:
                save_retention_final(db, "p_old", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p_old", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f_old",
                        "draws": [20, 25, 30], "projected": forecast_projection(25),
                    }])
                update_scorecard(db, "1", now=utc())
                db.commit()
            finally:
                db.close()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            with mock.patch.dict(os.environ, self.CLEAN_ENV, clear=True):
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1"]):
                    with self.assertRaises(ValueError):
                        cli_main.cli()
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1", "--roster", "7",
                        "--retention-days", "7", "--dry-run"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    dry = json.loads(buffer.getvalue())
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(dry["wouldExpireInputs"], 1)
                check_db = sqlite3.connect(path)
                try:
                    self.assertIsNone(check_db.execute(
                        "SELECT draws_expired_at FROM scorecard_inputs").fetchone()[0])
                    self.assertEqual(unpack(check_db.execute(
                        "SELECT draws FROM scorecard_inputs").fetchone()[0]), [20, 25, 30])
                finally:
                    check_db.close()
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1", "--roster", "7",
                        "--retention-days", "7"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    applied = json.loads(buffer.getvalue())
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["expiredInputs"], 1)
                check_db = sqlite3.connect(path)
                try:
                    self.assertIsNotNone(check_db.execute(
                        "SELECT draws_expired_at FROM scorecard_inputs").fetchone()[0])
                    self.assertEqual(unpack(check_db.execute(
                        "SELECT draws FROM scorecard_inputs").fetchone()[0]), [])
                finally:
                    check_db.close()
                # The environment variable opts in without a CLI flag.
                with mock.patch.dict(os.environ, {
                        **self.CLEAN_ENV,
                        retention.ENV_RETENTION_DAYS: "7"}, clear=True):
                    with mock.patch.object(sys, "argv", [
                            "fantasy_projections", "--db", str(path),
                            "maintenance", "--league", "1", "--dry-run"]):
                        buffer = io.StringIO()
                        with redirect_stdout(buffer):
                            cli_main.cli()
                        env_dry = json.loads(buffer.getvalue())
                self.assertEqual(env_dry["retentionDays"], 7.0)
                self.assertTrue(env_dry["dryRun"])
                self.assertEqual(env_dry["wouldExpireInputs"], 0)
                self.assertEqual(env_dry["alreadyExpiredInputs"], 1)


    def test_pending_snapshot_refs_protect_without_forecast_ids_and_multi_model_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "snapshot-refs.db")
            try:
                save_retention_final(db, "p_old", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                save_retention_final(db, "p_new", "g-new", "2026-12-18", pts=23,
                                     known="2026-12-19T00:00:00+00:00")
                old_m1_issued = self.OLD_ISSUED
                old_m2_issued = "2026-12-04T13:00:00+00:00"
                recent_m1_issued = self.RECENT_ISSUED
                recent_m2_issued = "2026-12-17T13:00:00+00:00"
                # A snapshot protected only by its (league, roster, issuedAt)
                # reference, with no forecastId or player in the payload.
                db.execute("DROP TABLE IF EXISTS lock_in_decisions")
                db.execute("DROP TABLE IF EXISTS lock_in_decision_results")
                db.execute("""CREATE TABLE lock_in_decisions (
                    decision_id TEXT PRIMARY KEY, league TEXT, roster TEXT,
                    issued_at TEXT, odds_payload TEXT)""")
                db.execute("CREATE TABLE lock_in_decision_results (decision_id TEXT)")
                db.execute(
                    """INSERT INTO lock_in_decisions VALUES ('d_ref','1','7',?,?)""",
                    (old_m2_issued, json.dumps({"note": "odds saved separately"})))
                add_retention_snapshot(
                    db, "1", "7", "2026-11-01T00:00:00+00:00", [{
                        "player": "p_keep", "game": "g-keep", "date": "2026-11-02",
                        "tipoff": "2026-11-02T00:00:00+00:00",
                        "forecast_id": "f_keep", "draws": [10, 12],
                        "projected": forecast_projection(11),
                    }])
                add_retention_snapshot(
                    db, "1", "7", old_m1_issued, [{
                        "player": "p_old", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f_old_m1",
                        "draws": [20, 25, 30], "projected": forecast_projection(25),
                    }], model="m1")
                add_retention_snapshot(
                    db, "1", "7", old_m2_issued, [{
                        "player": "p_old", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f_old_m2",
                        "draws": [21, 25, 29], "projected": forecast_projection(25),
                    }], model="m2")
                add_retention_snapshot(
                    db, "1", "7", recent_m1_issued, [{
                        "player": "p_new", "game": "g-new", "date": "2026-12-18",
                        "tipoff": self.RECENT_TIPOFF, "forecast_id": "f_new_m1",
                        "draws": [22, 23, 24], "projected": forecast_projection(23),
                    }], model="m1")
                add_retention_snapshot(
                    db, "1", "7", recent_m2_issued, [{
                        "player": "p_new", "game": "g-new", "date": "2026-12-18",
                        "tipoff": self.RECENT_TIPOFF, "forecast_id": "f_new_m2",
                        "draws": [21, 23, 25], "projected": forecast_projection(23),
                    }], model="m2")
                for offset in range(22):
                    stamp = (date(2026, 12, 19) + timedelta(days=offset)).isoformat() \
                        + "T00:00:00+00:00"
                    add_retention_snapshot(
                        db, "1", "7", stamp, [{
                            "player": f"extra{offset}", "game": f"g-extra-{offset}",
                            "date": "2027-01-30", "tipoff": "2027-01-30T00:00:00+00:00",
                            "forecast_id": f"f-extra-{offset}", "draws": [10, 12],
                            "projected": forecast_projection(11),
                        }])
                update_scorecard(db, "1", now=utc())
                pruned = retention.prune_snapshots(db, "1", "7", keep=24)
                self.assertEqual(pruned["protectedIssued"], [old_m2_issued])
                self.assertEqual(pruned["deleted"], 2)
                remaining = {row[0] for row in db.execute("SELECT issued FROM snapshots")}
                self.assertIn(old_m2_issued, remaining)
                self.assertNotIn(old_m1_issued, remaining)
                self.assertNotIn("2026-11-01T00:00:00+00:00", remaining)
                self.assertEqual(pruned["pendingDecisions"], 1)
                self.assertEqual(pruned["decisionProtectionWarnings"], [])
                # OLD_ISSUED m2 is referenced by the pending decision snapshot
                # ref, so its full draws stay; the unreferenced m1 revision can
                # expire.
                result = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(result["decisionProtectedInputs"], 1)
                self.assertEqual(result["expiredInputs"], 1)
                scored = scorecard(db, "1")
                self.assertEqual(scored["recordCount"], 4)
                self.assertEqual(scored["expiredDrawInputs"], 1)
                evaluated = evaluate(db, "1", threshold=27)
                by_model = {item["modelVersion"]: item for item in evaluated["models"]}
                self.assertEqual(by_model["m1"]["expiredDrawRevisions"], 1)
                self.assertEqual(by_model["m1"]["histogramEvaluatedRevisions"], 1)
                self.assertFalse(by_model["m1"]["drawsComplete"])
                self.assertEqual(by_model["m1"]["metricsStatus"], "available")
                self.assertIsNotNone(by_model["m1"]["thresholdBrier"])
                self.assertEqual(by_model["m1"]["thresholdBrierStatus"], "available")
                self.assertTrue(by_model["m2"]["drawsComplete"])
                self.assertEqual(by_model["m2"]["thresholdBrierStatus"], "available")
                self.assertIsNotNone(by_model["m2"]["thresholdBrier"])
                self.assertEqual(evaluated["unavailableDraws"], 0)
                self.assertEqual(evaluated["metricsStatus"], "available")
                custom = evaluated["customThreshold"]
                self.assertEqual(custom["status"], "available")
                self.assertTrue(custom["evaluable"])
                self.assertIsNone(custom["brier"])
                self.assertEqual(set(custom["brierByModel"]), {"m1", "m2"})
                self.assertEqual(custom["brierByModel"]["m1"],
                                 by_model["m1"]["thresholdBrier"])
                self.assertEqual(custom["brierByModel"]["m2"],
                                 by_model["m2"]["thresholdBrier"])
                self.assertEqual(custom["expiredDrawRevisions"], 1)
                self.assertEqual(custom["expiredDrawByModel"], {"m1": 1})
                self.assertEqual(custom["unavailableRevisions"], 0)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_maintenance_cli_without_opt_in_does_not_touch_legacy_db(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy-cli.db"
            db = sqlite3.connect(path)
            try:
                db.executescript("""
                  CREATE TABLE appearances (
                    game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL,
                    body BLOB NOT NULL, PRIMARY KEY(game, player)
                  ) WITHOUT ROWID;
                  CREATE TABLE scorecard_inputs (
                    league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
                    game TEXT NOT NULL, date TEXT, week INTEGER,
                    scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
                    forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
                    lead_hours REAL NOT NULL, forecast_basis TEXT NOT NULL,
                    scoring_weights TEXT NOT NULL, quantiles TEXT NOT NULL,
                    draws BLOB NOT NULL, recorded_at TEXT NOT NULL,
                    PRIMARY KEY(league, roster, player, game, scoring_version,
                                model_version, issued_at)
                  ) WITHOUT ROWID;
                """)
                db.execute(
                    "INSERT INTO scorecard_inputs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("1", "7", "p1", "g-old", "2026-12-05", 8, "s1", "m1", "f-old",
                     self.OLD_ISSUED, self.OLD_TIPOFF, 24.0, "assumes_playing",
                     json.dumps({"pts": 1}), json.dumps([15, 20, 25, 30, 35]),
                     pack([20, 25, 30]), self.OLD_ISSUED))
                db.commit()
            finally:
                db.close()
            before = path.read_bytes()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            with mock.patch.dict(os.environ, self.CLEAN_ENV, clear=True):
                for args, expected in (
                        (["--db", str(path), "maintenance", "--league", "1"], ValueError),
                        (["--db", str(path), "maintenance", "--league", "1",
                          "--retention-days", "-1"], ValueError)):
                    with mock.patch.object(sys, "argv", ["fantasy_projections", *args]):
                        with self.assertRaises(expected):
                            cli_main.cli()
                self.assertEqual(path.read_bytes(), before)
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1", "--retention-days", "7",
                        "--dry-run"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    dry = json.loads(buffer.getvalue())
                self.assertTrue(dry["dryRun"])
                self.assertEqual(dry["wouldExpireInputs"], 0)
                # No final was recorded, so even with a window the pending
                # forecast is protected and the legacy schema stays untouched.
                self.assertEqual(dry["pendingInputsProtected"], 1)
                self.assertEqual(path.read_bytes(), before)
            check = sqlite3.connect(path)
            try:
                self.assertNotIn("draws_expired_at", {
                    row[1] for row in check.execute("PRAGMA table_info(scorecard_inputs)")})
            finally:
                check.close()


    def test_refresh_api_validates_retention_days_before_refresh(self):
        import http.client
        import threading
        from http.server import ThreadingHTTPServer

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "api.db"
            db = connect(path)
            db.close()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            server = ThreadingHTTPServer(("127.0.0.1", 0), cli_main.handler(str(path)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
                for value in (-1, True, "14"):
                    body = json.dumps({"username": "user", "retentionDays": value})
                    connection.request(
                        "POST", "/api/v1/leagues/1/refresh", body=body,
                        headers={"Content-Type": "application/json"})
                    response = connection.getresponse()
                    payload = json.loads(response.read())
                    self.assertEqual(response.status, 400)
                    self.assertIn("retentionDays", payload["error"])
                connection.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


    def test_closing_audit_cli_and_api_return_versioned_diagnostics(self):
        import http.client
        import threading
        from http.server import ThreadingHTTPServer
        from . import closing

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "closing-api.db"
            db = connect(path)
            try:
                db.execute(
                    "INSERT INTO closing_evidence VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    ("0022600001", closing.CLOSING_FEATURE_VERSION, "2026-12-01",
                     2027, "reconciled", None, "close", "2026-12-02T00:00:00+00:00",
                     "2026-12-02T00:00:00+00:00", closing.CLOSING_SOURCE,
                     pack({"game": "0022600001", "featureVersion": closing.CLOSING_FEATURE_VERSION,
                           "status": "reconciled", "close": True, "branch": "close",
                           "overtime": False, "zeroMinutePlayers": 1,
                           "closingPlayers": 2, "gameReasons": []})))
                db.commit()
            finally:
                db.close()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            with mock.patch.object(sys, "argv", [
                    "fantasy_projections", "--db", str(path), "closing-audit"]):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    cli_main.cli()
                cli_audit = json.loads(buffer.getvalue())
            self.assertEqual(cli_audit["evidence"]["statusCounts"], {"reconciled": 1})
            self.assertEqual(cli_audit["featureVersion"], closing.CLOSING_FEATURE_VERSION)
            server = ThreadingHTTPServer(("127.0.0.1", 0), cli_main.handler(str(path)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
                connection.request("GET", "/api/v1/leagues/1/closing")
                response = connection.getresponse()
                payload = json.loads(response.read())
                self.assertEqual(response.status, 200)
                connection.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
            self.assertEqual(payload["evidence"]["rows"], 1)
            self.assertEqual(payload["archives"], [])
            self.assertIn("forecastApplication", payload)
            self.assertEqual(payload["forecastApplication"]["forecastRows"], 0)

    def test_task4_expired_draw_correction_matches_retained_reference(self):
        with TemporaryDirectory() as tmp:
            expired = connect(Path(tmp) / "expired-reference.db")
            reference = connect(Path(tmp) / "retained-reference.db")
            try:
                for db in (expired, reference):
                    _save_appearances(
                        db, [dict(game_row("2026-11-29", pts=pts),
                                  player=f"h{index}", game=f"h{index}")
                             for index, pts in enumerate((10, 20, 30, 40))],
                        "2026-11-29T12:00:00+00:00")
                    save_retention_final(db, "p1", "g-old", "2026-12-05", pts=25,
                                         known="2026-12-06T00:00:00+00:00")
                    add_retention_snapshot(
                        db, "1", "7", self.OLD_ISSUED, [{
                            "player": "p1", "game": "g-old", "date": "2026-12-05",
                            "tipoff": self.OLD_TIPOFF, "forecast_id": "f1",
                            "draws": [10, 30], "projected": forecast_projection(20),
                        }])
                    initial = update_scorecard(db, "1", now=utc())
                    self.assertEqual(initial["written"], 1)
                    self.assertEqual(initial["evidenceWritten"], 1)
                evidence_row = expired.execute(
                    """SELECT format_version, sample_count, precision, payload
                       FROM scorecard_distribution_evidence""").fetchone()
                self.assertEqual(evidence_row[:3], (1, 2, 0))
                evidence = unpack(evidence_row[3])
                self.assertEqual(evidence["scores"], [10.0, 30.0])
                self.assertEqual(evidence["frequencies"], [1, 1])
                self.assertEqual(evidence["sampleCount"], 2)
                self.assertEqual(evidence["precision"], 0)
                self.assertEqual(evidence["formatVersion"], 1)
                self.assertEqual(evidence["dimension"], "fpts")
                self.assertFalse(evidence["jointDependence"])
                input_meta = expired.execute(
                    """SELECT scoring_weights, quantiles, issued_at, forecast_id,
                              tipoff, lead_hours, scoring_version, model_version
                       FROM scorecard_inputs WHERE player='p1'""").fetchone()
                maintenance = retention.run_maintenance(
                    expired, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(maintenance["expiredInputs"], 1)
                self.assertEqual(maintenance["gradesUnchanged"], 1)
                self.assertEqual(unpack(expired.execute(
                    "SELECT draws FROM scorecard_inputs").fetchone()[0]), [])
                for db in (expired, reference):
                    db.execute("DELETE FROM snapshots")
                    save_retention_final(db, "p1", "g-old", "2026-12-05", pts=45,
                                         known="2026-12-07T00:00:00+00:00")
                    corrected = update_scorecard(db, "1", now=utc())
                    self.assertEqual(corrected["written"], 1)
                    self.assertEqual(corrected["recordsUpdated"], 1)
                    self.assertEqual(corrected["histogramEvaluated"],
                                     1 if db is expired else 0)
                expired_record = expired.execute(
                    """SELECT actual_fpts, crps, quantiles, probabilities,
                              evidence_source, result_known_from, result_hash
                       FROM scorecard_records WHERE player='p1'""").fetchone()
                reference_record = reference.execute(
                    """SELECT actual_fpts, crps, quantiles, probabilities,
                              evidence_source, result_known_from, result_hash
                       FROM scorecard_records WHERE player='p1'""").fetchone()
                self.assertEqual(expired_record[:4], reference_record[:4])
                self.assertEqual(expired_record[0], 45.0)
                self.assertEqual(expired_record[1], 20.0)
                self.assertEqual(json.loads(expired_record[2]),
                                 [15.0, 18.0, 20.0, 22.0, 25.0])
                thresholds = json.loads(expired.execute(
                    """SELECT thresholds FROM scorecard_thresholds
                       WHERE scoring_version='s1'""").fetchone()[0])
                self.assertEqual(
                    json.loads(expired_record[3]),
                    [float((np.array([10.0, 30.0]) > value).mean())
                     for value in thresholds])
                self.assertEqual(expired_record[4], "compact_histogram")
                self.assertEqual(reference_record[4], "draws")
                self.assertEqual(expired_record[5], "2026-12-07T00:00:00+00:00")
                self.assertEqual(expired_record[5], reference_record[5])
                self.assertEqual(expired_record[6], reference_record[6])
                self.assertEqual(expired_record[6], hashlib.sha256(expired.execute(
                    """SELECT body FROM appearances
                       WHERE game='g-old' AND player='p1'""").fetchone()[0]).hexdigest())
                self.assertEqual(expired.execute(
                    """SELECT scoring_weights, quantiles, issued_at, forecast_id,
                              tipoff, lead_hours, scoring_version, model_version
                       FROM scorecard_inputs WHERE player='p1'""").fetchone(),
                    input_meta)
                audit_before = expired.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0]
                self.assertEqual(audit_before, 2)
                repeated = update_scorecard(expired, "1", now=utc())
                self.assertEqual(repeated["written"], 1)
                self.assertEqual(repeated["recordsUpdated"], 0)
                self.assertEqual(repeated["recordsUnchanged"], 1)
                self.assertEqual(repeated["histogramEvaluated"], 1)
                self.assertEqual(expired.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
                    audit_before)
                for label, db in (("expired", expired), ("reference", reference)):
                    scored = scorecard(db, "1")
                    self.assertEqual(scored["recordCount"], 1)
                    model = scored["models"][0]
                    self.assertEqual(model["playedGames"], 1)
                    self.assertEqual(model["crps"], 20.0)
                    self.assertEqual(model["medianMae"], 25.0)
                    self.assertEqual(scored["metricsStatus"], "available")
                    self.assertEqual(scored["unavailableDraws"], 0)
                    if label == "expired":
                        self.assertEqual(scored["expiredDrawInputs"], 1)
                        self.assertEqual(scored["drawsStatus"], "partial_draws_expired")
                        self.assertEqual(scored["histogramEvaluated"], 1)
                        self.assertEqual(scored["expiredDraws"], 1)
                    else:
                        self.assertEqual(scored["expiredDrawInputs"], 0)
                        self.assertEqual(scored["drawsStatus"], "available")
                        self.assertEqual(scored["histogramEvaluated"], 0)
                        self.assertEqual(scored["expiredDraws"], 0)
                    requested = model["thresholds"][1]
                    evaluated = evaluate(db, "1", threshold=requested)
                    evaluated_model = evaluated["models"][0]
                    self.assertEqual(evaluated_model["playedGames"], 1)
                    self.assertEqual(evaluated_model["crps"], model["crps"])
                    self.assertEqual(evaluated_model["medianMae"], model["medianMae"])
                    beat = next(item for item in model["beatOdds"]
                                if item["scoreToBeat"] == round(float(requested), 2))
                    self.assertEqual(evaluated_model["thresholdBrier"], beat["brier"])
                    self.assertEqual(evaluated_model["thresholdBrierStatus"], "available")
                    self.assertEqual(evaluated["metricsStatus"], "available")
                    self.assertEqual(evaluated["unavailableDraws"], 0)
                    if label == "expired":
                        self.assertEqual(evaluated["expiredDraws"], 1)
                        self.assertEqual(evaluated["histogramEvaluated"], 1)
                        self.assertEqual(evaluated["customThreshold"]["status"], "available")
                        self.assertEqual(evaluated["customThreshold"]["brier"], beat["brier"])
                    else:
                        self.assertEqual(evaluated["expiredDraws"], 0)
                        self.assertEqual(evaluated["histogramEvaluated"], 0)
                        self.assertEqual(evaluated["customThreshold"]["status"], "available")
            finally:
                expired.close()
                reference.close()

    def test_task4_histogram_exact_ties_negative_fractional_and_quantiles(self):
        draws = [-2.5, -0.25, 0.0, 0.0, 7.25, 7.25, 10.0]
        evidence = _build_distribution_evidence(draws)
        self.assertEqual(evidence["scores"], [-2.5, -0.25, 0.0, 7.25, 10.0])
        self.assertEqual(evidence["frequencies"], [1, 1, 2, 2, 1])
        self.assertEqual(evidence["sampleCount"], 7)
        self.assertEqual(evidence["precision"], 2)
        self.assertEqual(evidence["formatVersion"], 1)
        self.assertEqual(evidence["dimension"], "fpts")
        self.assertFalse(evidence["jointDependence"])
        for actual in (-3.25, -0.25, 0.0, 7.25, 10.0, 45.5):
            self.assertAlmostEqual(_histogram_crps(evidence, actual),
                                   _crps(np.array(draws), actual), places=12)
        values = np.array(draws)
        thresholds = [-3.0, -2.5, -0.25, 0.0, 7.25, 10.0, 12.0]
        histogram_probabilities = _histogram_probabilities(evidence, thresholds)
        self.assertEqual(len(histogram_probabilities), len(thresholds))
        for probability, threshold in zip(histogram_probabilities, thresholds):
            self.assertAlmostEqual(probability, float((values > threshold).mean()),
                                   places=12)
        self.assertEqual(
            [round(value, 4) for value in _histogram_probabilities(
                evidence, [0.0, 7.25, 10.0, -2.5])],
            [round(3 / 7, 4), round(1 / 7, 4), 0.0, round(6 / 7, 4)])
        expected_quantiles = [round(float(value), 2) for value in np.quantile(
            values, [.10, .25, .50, .75, .90])]
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "fractional.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts),
                              player=f"h{index}", game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                weights = {"pts": 1.0, "tov": -0.25}
                initial_final = dict(game_row("2026-12-05", pts=0), player="p1",
                                     game="g-frac", tov=2)
                _save_appearances(db, [initial_final],
                                  "2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p1", "game": "g-frac", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f-frac",
                        "draws": draws}], weights=weights)
                update_scorecard(db, "1", now=utc())
                self.assertEqual(db.execute(
                    """SELECT actual_fpts, crps, quantiles FROM scorecard_records
                       WHERE player='p1'""").fetchone(),
                    (-0.5, round(_crps(np.array(draws), -0.5), 6),
                     json.dumps(expected_quantiles)))
                maintenance = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(maintenance["expiredInputs"], 1)
                db.execute("DELETE FROM snapshots")
                zero_tie = dict(initial_final, tov=0)
                _save_appearances(db, [zero_tie], "2026-12-07T00:00:00+00:00")
                corrected = update_scorecard(db, "1", now=utc())
                self.assertEqual(corrected["written"], 1)
                self.assertEqual(corrected["recordsUpdated"], 1)
                self.assertEqual(corrected["histogramEvaluated"], 1)
                row = db.execute(
                    """SELECT actual_fpts, crps, quantiles, probabilities
                       FROM scorecard_records WHERE player='p1'""").fetchone()
                self.assertEqual(row[0], 0.0)
                self.assertEqual(row[1], round(_histogram_crps(evidence, 0.0), 6))
                self.assertEqual(json.loads(row[2]), expected_quantiles)
                frozen = json.loads(db.execute(
                    """SELECT thresholds FROM scorecard_thresholds
                       WHERE scoring_version=(SELECT scoring_version
                                              FROM scorecard_inputs)""").fetchone()[0])
                self.assertEqual(json.loads(row[3]), [round(value, 6)
                                                       for value in _histogram_probabilities(
                                                           evidence, frozen)])
                fractional_tie = with_pts(initial_final, 8, tov=3)
                self.assertEqual(score(fractional_tie, weights), 7.25)
                _save_appearances(db, [fractional_tie],
                                  "2026-12-08T00:00:00+00:00")
                final_update = update_scorecard(db, "1", now=utc())
                self.assertEqual(final_update["recordsUpdated"], 1)
                self.assertEqual(final_update["histogramEvaluated"], 1)
                row = db.execute(
                    """SELECT actual_fpts, crps, quantiles, probabilities,
                              result_known_from
                       FROM scorecard_records WHERE player='p1'""").fetchone()
                self.assertEqual(row[0], 7.25)
                self.assertEqual(row[1], round(_histogram_crps(evidence, 7.25), 6))
                self.assertEqual(json.loads(row[2]), expected_quantiles)
                self.assertEqual(json.loads(row[3]), [round(value, 6)
                                                       for value in _histogram_probabilities(
                                                           evidence, frozen)])
                self.assertEqual(row[4], "2026-12-08T00:00:00+00:00")
                evaluated = evaluate(db, "1", threshold=7.25)
                model = evaluated["models"][0]
                self.assertEqual(model["crps"], round(_histogram_crps(evidence, 7.25), 5))
                # Strict > at an exact tie: P(X > 7.25) is 1/7 and the outcome
                # 7.25 does not count as a beat.
                self.assertEqual(evaluated["customThreshold"]["brier"],
                                 round((1 / 7) ** 2, 5))
                self.assertEqual(evaluated["customThreshold"]["status"], "available")
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_played_dnp_played_cycle_preserves_evidence_after_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "dnp-cycle.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts),
                              player=f"h{index}", game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p1", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f1",
                        "draws": [10, 30], "projected": forecast_projection(20),
                    }])
                update_scorecard(db, "1", now=utc())
                maintenance = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(maintenance["expiredInputs"], 1)
                self.assertEqual(maintenance["gradesUnchanged"], 1)
                db.execute("DELETE FROM snapshots")
                evidence_blob = db.execute(
                    "SELECT payload FROM scorecard_distribution_evidence").fetchone()[0]
                input_row = db.execute(
                    """SELECT scoring_weights, quantiles, tipoff, lead_hours,
                              forecast_basis, draws, draws_expired_at
                       FROM scorecard_inputs WHERE player='p1'""").fetchone()
                self.assertEqual(unpack(input_row[5]), [])
                self.assertEqual(input_row[6], self.NOW)
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=0, minutes=0,
                                     known="2026-12-07T00:00:00+00:00", status="dnp")
                dnp = update_scorecard(db, "1", now=utc())
                self.assertEqual(dnp["written"], 0)
                self.assertEqual(dnp["recordsRemoved"], 1)
                self.assertEqual(dnp["recordsInvalidated"], 0)
                self.assertEqual(dnp["unavailableDraws"], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT payload FROM scorecard_distribution_evidence").fetchone()[0],
                    evidence_blob)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_inputs").fetchone()[0], 1)
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                scored_dnp = scorecard(db, "1")
                self.assertEqual(scored_dnp["nonAppearancesExcluded"], 1)
                self.assertEqual(scored_dnp["unavailableDraws"], 0)
                self.assertEqual(scored_dnp["expiredDrawInputs"], 1)
                self.assertEqual(scored_dnp["drawsStatus"], "partial_draws_expired")
                evaluated_dnp = evaluate(db, "1")
                self.assertEqual(evaluated_dnp["models"], [])
                self.assertEqual(evaluated_dnp["nonAppearancesExcluded"], 1)
                self.assertEqual(evaluated_dnp["unavailableDraws"], 0)
                audit = db.execute(
                    """SELECT grade_status, reason, actual_fpts
                       FROM scorecard_grade_audit ORDER BY audit_id""").fetchall()
                self.assertEqual(audit, [
                    ("current", None, 25.0),
                    ("removed_nonappearance", "VERIFIED_NONAPPEARANCE", 25.0),
                ])
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=45,
                                     known="2026-12-08T00:00:00+00:00")
                restored = update_scorecard(db, "1", now=utc())
                self.assertEqual(restored["written"], 1)
                self.assertEqual(restored["recordsUpdated"], 1)
                self.assertEqual(restored["recordsRemoved"], 0)
                self.assertEqual(restored["histogramEvaluated"], 1)
                self.assertEqual(restored["expiredDraws"], 1)
                record = db.execute(
                    """SELECT actual_fpts, crps, quantiles, evidence_source,
                              result_known_from
                       FROM scorecard_records WHERE player='p1'""").fetchone()
                self.assertEqual(record[0], 45.0)
                self.assertEqual(record[1], 20.0)
                self.assertEqual(json.loads(record[2]),
                                 [15.0, 18.0, 20.0, 22.0, 25.0])
                self.assertEqual(record[3], "compact_histogram")
                self.assertEqual(record[4], "2026-12-08T00:00:00+00:00")
                self.assertEqual(db.execute(
                    "SELECT payload FROM scorecard_distribution_evidence").fetchone()[0],
                    evidence_blob)
                self.assertEqual(db.execute(
                    """SELECT scoring_weights, quantiles, tipoff, lead_hours,
                              forecast_basis, draws, draws_expired_at
                       FROM scorecard_inputs WHERE player='p1'""").fetchone(),
                    input_row)
                self.assertEqual(db.execute(
                    """SELECT grade_status, reason, actual_fpts
                       FROM scorecard_grade_audit ORDER BY audit_id DESC LIMIT 1"""
                ).fetchone(), ("current", None, 45.0))
                scored = scorecard(db, "1")
                self.assertEqual(scored["recordCount"], 1)
                self.assertEqual(scored["metricsStatus"], "available")
                self.assertEqual(scored["models"][0]["crps"], 20.0)
                self.assertEqual(scored["histogramEvaluated"], 1)
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["models"][0]["playedGames"], 1)
                self.assertEqual(evaluated["models"][0]["crps"], 20.0)
                self.assertEqual(evaluated["histogramEvaluated"], 1)
                self.assertEqual(evaluated["nonAppearancesExcluded"], 0)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_timing_corrections_after_expiry_use_shared_grade_state(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "timing-task4.db")
            try:
                def add_schedule(revision_id, *, known, verified, week, day):
                    payload = {
                        "season": "2026",
                        "games": [{
                            "gameId": "0022600806", "week": week, "date": day,
                            "scheduledTipoff": "2026-12-11T23:00:00+00:00",
                            "verifiedTipoff": verified,
                            "verifiedTipoffSource": "nba_official_record",
                            "home": "MIL", "away": "CLE",
                            "homeTeamId": "1610612749", "awayTeamId": "1610612739",
                        }],
                    }
                    return schedule.store_schedule_revision(
                        db, payload, source="nba_official_record",
                        known_from=known, revision_id=revision_id)

                add_schedule("sched-t4-0", known="2026-12-01T00:00:00Z",
                             verified="2026-12-11T23:00:00Z", week=8, day="2026-12-11")
                schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-14T00:00:00Z", "verified": True},
                        {"week": 9, "startAt": "2026-12-14T00:00:00Z",
                         "endAt": "2026-12-21T00:00:00Z", "verified": True}],
                    known_from="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts),
                              player=f"h{index}", game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                _save_appearances(
                    db, [dict(game_row("2026-12-11", pts=25), player="p1",
                              game="0022600806", min=32)],
                    "2026-12-12T00:00:00+00:00")
                stamp = "2026-12-10T12:00:00+00:00"
                add_retention_snapshot(
                    db, "1", "7", stamp, [{
                        "player": "p1", "game": "0022600806", "date": "2026-12-11",
                        "week": 8, "issued": stamp, "tipoff": "2026-12-11T23:00:00+00:00",
                        "forecast_id": "f1", "draws": [10, 30],
                    }])
                update_scorecard(db, "1", now=utc())
                initial = db.execute(
                    """SELECT date, week, tipoff, lead_hours, crps, evidence_source,
                              resolved_timing
                       FROM scorecard_records WHERE player='p1'""").fetchone()
                self.assertEqual(initial[:2], ("2026-12-11", 8))
                self.assertEqual(initial[2], "2026-12-11T23:00:00+00:00")
                self.assertEqual(initial[3], 35.0)
                self.assertEqual(initial[5], "draws")
                self.assertTrue(json.loads(initial[6])["timingVerified"])
                maintenance = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(maintenance["expiredInputs"], 1)
                self.assertEqual(maintenance["gradesUnchanged"], 1)
                db.execute("DELETE FROM snapshots")
                add_schedule("sched-t4-1", known="2026-12-15T00:00:00Z",
                             verified="2026-12-14T12:00:00Z", week=9, day="2026-12-14")
                moved = update_scorecard(db, "1", now=utc())
                self.assertEqual(moved["written"], 1)
                self.assertEqual(moved["recordsUpdated"], 1)
                self.assertEqual(moved["histogramEvaluated"], 1)
                self.assertEqual(moved["recordsRemoved"], 0)
                changed = db.execute(
                    """SELECT date, week, tipoff, lead_hours, crps, evidence_source,
                              resolved_timing
                       FROM scorecard_records WHERE player='p1'""").fetchone()
                self.assertEqual(changed[:2], ("2026-12-14", 9))
                self.assertEqual(changed[2], "2026-12-14T12:00:00+00:00")
                self.assertEqual(changed[3], 96.0)
                self.assertEqual(changed[4], 5.0)
                self.assertEqual(changed[5], "compact_histogram")
                changed_timing = json.loads(changed[6])
                self.assertEqual(changed_timing["date"], "2026-12-14")
                self.assertEqual(changed_timing["week"], 9)
                self.assertEqual(changed_timing["savedDate"], "2026-12-11")
                self.assertEqual(changed_timing["savedWeek"], 8)
                self.assertEqual(changed_timing["scheduleRevisionId"], "sched-t4-1")
                self.assertTrue(changed_timing["timingVerified"])

                # Moved before the saved issuedAt: timing-ineligible, no grade.
                add_schedule("sched-t4-2", known="2026-12-16T00:00:00Z",
                             verified="2026-12-10T06:00:00Z", week=8, day="2026-12-10")
                excluded = update_scorecard(db, "1", now=utc())
                self.assertEqual(excluded["written"], 0)
                self.assertEqual(excluded["recordsRemoved"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    """SELECT grade_status, reason FROM scorecard_grade_audit
                       ORDER BY audit_id DESC LIMIT 1""").fetchone(),
                    ("removed_timing_ineligible", "TIMING_INELIGIBLE"))
                scored = scorecard(db, "1")
                evaluated = evaluate(db, "1")
                self.assertEqual(scored["recordCount"], 0)
                self.assertEqual(scored["unverifiedTimingExcluded"], 1)
                self.assertEqual(evaluated["models"], [])
                self.assertEqual(evaluated["unverifiedTimingExcluded"], 1)

                # Correcting the verified tipoff back restores the grade from
                # compact histogram evidence with the new timing provenance.
                add_schedule("sched-t4-3", known="2026-12-17T00:00:00Z",
                             verified="2026-12-14T12:00:00Z", week=9, day="2026-12-14")
                restored = update_scorecard(db, "1", now=utc())
                self.assertEqual(restored["written"], 1)
                self.assertEqual(restored["recordsUpdated"], 1)
                self.assertEqual(restored["histogramEvaluated"], 1)
                self.assertEqual(db.execute(
                    """SELECT date, week, tipoff, lead_hours, crps, evidence_source
                       FROM scorecard_records WHERE player='p1'""").fetchone(),
                    ("2026-12-14", 9, "2026-12-14T12:00:00+00:00", 96.0,
                     5.0, "compact_histogram"))
                self.assertEqual(scorecard(db, "1")["recordCount"], 1)
                self.assertEqual(evaluate(db, "1")["models"][0]["playedGames"], 1)
                self.assertEqual(evaluate(db, "1")["histogramEvaluated"], 1)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_missing_corrupt_histogram_partial_groups_match_evaluation(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "partial-evidence.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts),
                              player=f"h{index}", game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                players = (("p_valid", "g_valid"), ("p_missing", "g_missing"),
                           ("p_corrupt", "g_corrupt"))
                for player, game in players:
                    save_retention_final(db, player, game, "2026-12-05", pts=25,
                                         known="2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": player, "game": game, "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": f"f-{player}",
                        "draws": [10, 30],
                    } for player, game in players])
                initial = update_scorecard(db, "1", now=utc())
                self.assertEqual(initial["written"], 3)
                self.assertEqual(initial["evidenceWritten"], 3)
                maintenance = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(maintenance["expiredInputs"], 3)
                self.assertEqual(maintenance["gradesUnchanged"], 3)
                db.execute("DELETE FROM snapshots")
                db.execute("""DELETE FROM scorecard_distribution_evidence
                              WHERE player='p_missing'""")
                db.execute("""UPDATE scorecard_distribution_evidence SET payload=?
                              WHERE player='p_corrupt'""",
                           (b"not-a-gzip-payload",))
                for player, game in players:
                    save_retention_final(db, player, game, "2026-12-05", pts=45,
                                         known="2026-12-07T00:00:00+00:00")
                corrected = update_scorecard(db, "1", now=utc())
                self.assertEqual(corrected["written"], 1)
                self.assertEqual(corrected["recordsUpdated"], 1)
                self.assertEqual(corrected["recordsInvalidated"], 2)
                self.assertEqual(corrected["unavailableDraws"], 2)
                self.assertEqual(corrected["histogramEvaluated"], 1)
                self.assertEqual(corrected["unavailableByReason"], {
                    "CORRECTION_DISTRIBUTION_EVIDENCE_MISSING": 1,
                    "CORRECTION_DISTRIBUTION_EVIDENCE_CORRUPT": 1,
                })
                current_rows = db.execute(
                    """SELECT player, actual_fpts, crps, evidence_source
                       FROM scorecard_records ORDER BY player""").fetchall()
                self.assertEqual(current_rows,
                                 [("p_valid", 45.0, 20.0, "compact_histogram")])
                audit = db.execute(
                    """SELECT player, grade_status, reason, actual_fpts
                       FROM scorecard_grade_audit ORDER BY audit_id""").fetchall()
                by_player = defaultdict(list)
                for row in audit:
                    by_player[row[0]].append(row[1:])
                self.assertEqual(by_player["p_valid"], [
                    ("current", None, 25.0), ("current", None, 45.0)])
                self.assertIn(("invalidated_evidence_missing",
                               "CORRECTION_DISTRIBUTION_EVIDENCE_MISSING", 25.0),
                              by_player["p_missing"])
                self.assertIn(("invalidated_evidence_corrupt",
                               "CORRECTION_DISTRIBUTION_EVIDENCE_CORRUPT", 25.0),
                              by_player["p_corrupt"])
                detail = json.loads(db.execute(
                    """SELECT detail FROM scorecard_grade_audit
                       WHERE player='p_missing' ORDER BY audit_id DESC LIMIT 1"""
                ).fetchone()[0])
                self.assertTrue(detail["correction"])
                self.assertEqual(detail["message"],
                                 "A verified final result correction changed this revision, "
                                 "but its exact compact FPTS histogram is missing; the "
                                 "previous grade is retained only as a historical audit "
                                 "record and is not returned as a current metric.")

                scored = scorecard(db, "1")
                self.assertEqual(scored["recordCount"], 1)
                self.assertEqual(scored["metricsStatus"], "partial_evidence_unavailable")
                self.assertFalse(scored["distributionEvidenceComplete"])
                self.assertEqual(scored["expiredDrawInputs"], 3)
                self.assertFalse(scored["drawsComplete"])
                self.assertEqual(scored["drawsStatus"], "partial_draws_expired")
                self.assertEqual(scored["expiredDraws"], 3)
                self.assertEqual(scored["expiredDrawByModel"], {"m1": 3})
                self.assertEqual(scored["expiredDrawByGroup"], {"s1|m1": 3})
                self.assertEqual(scored["histogramEvaluated"], 1)
                self.assertEqual(scored["histogramEvaluatedByModel"], {"m1": 1})
                self.assertEqual(scored["histogramEvaluatedByGroup"], {"s1|m1": 1})
                self.assertEqual(scored["unavailableDraws"], 2)
                self.assertEqual(scored["unavailableByReason"], {
                    "CORRECTION_DISTRIBUTION_EVIDENCE_MISSING": 1,
                    "CORRECTION_DISTRIBUTION_EVIDENCE_CORRUPT": 1,
                })
                self.assertEqual(scored["unavailableByModel"], {"m1": 2})
                self.assertEqual(scored["unavailableByGroup"], {
                    "s1|m1": {
                        "unavailableRevisions": 2,
                        "unavailableByReason": scored["unavailableByReason"],
                    }})
                self.assertEqual(scored["unavailableGroups"], [{
                    "group": "s1|m1", "scoringVersion": "s1", "modelVersion": "m1",
                    "unavailableRevisions": 2,
                    "unavailableByReason": scored["unavailableByReason"],
                }])
                scored_model = scored["models"][0]
                self.assertEqual(scored_model["playedGames"], 1)
                self.assertEqual(scored_model["validRecords"], 1)
                self.assertTrue(scored_model["metricsAvailable"])
                self.assertEqual(scored_model["metricsStatus"],
                                 "partial_evidence_unavailable")
                self.assertTrue(scored_model["partial"])
                self.assertEqual(scored_model["unavailableRevisions"], 2)
                self.assertEqual(scored_model["unavailableByReason"],
                                 scored["unavailableByReason"])
                self.assertEqual(scored_model["crps"], 20.0)
                self.assertEqual(scored_model["medianMae"], 25.0)
                unavailable = {item["player"]: item
                               for item in scored["unavailableRevisions"]}
                self.assertEqual(set(unavailable), {"p_missing", "p_corrupt"})
                for player, reason in (
                        ("p_missing", "CORRECTION_DISTRIBUTION_EVIDENCE_MISSING"),
                        ("p_corrupt", "CORRECTION_DISTRIBUTION_EVIDENCE_CORRUPT")):
                    item = unavailable[player]
                    self.assertEqual(item["reason"], reason)
                    self.assertTrue(item["correction"])
                    self.assertTrue(item["drawsExpired"])
                    self.assertTrue(item["historicalGradeAvailable"])
                    self.assertEqual(item["historicalGrade"]["actualFpts"], 25.0)
                    self.assertEqual(item["historicalGrade"]["crps"], 5.0)
                    self.assertIn("historical audit record", item["message"])

                requested = scored_model["thresholds"][1]
                evaluated = evaluate(db, "1", threshold=requested)
                self.assertEqual(evaluated["metricsStatus"],
                                 "partial_evidence_unavailable")
                self.assertFalse(evaluated["distributionEvidenceComplete"])
                self.assertEqual(evaluated["expiredDraws"], 3)
                self.assertEqual(evaluated["histogramEvaluated"], 1)
                self.assertEqual(evaluated["expiredDrawByModel"], {"m1": 3})
                self.assertEqual(evaluated["histogramEvaluatedByModel"], {"m1": 1})
                self.assertEqual(evaluated["unavailableDraws"], 2)
                self.assertEqual(evaluated["unavailableByReason"],
                                 scored["unavailableByReason"])
                self.assertEqual(evaluated["unavailableByModel"], {"m1": 2})
                self.assertEqual(evaluated["unavailableByGroup"],
                                 scored["unavailableByGroup"])
                self.assertEqual(evaluated["unavailableGroups"],
                                 scored["unavailableGroups"])
                evaluated_model = evaluated["models"][0]
                self.assertEqual(evaluated_model["playedGames"], 1)
                self.assertEqual(evaluated_model["validRecords"], 1)
                self.assertTrue(evaluated_model["metricsAvailable"])
                self.assertTrue(evaluated_model["partial"])
                self.assertEqual(evaluated_model["metricsStatus"],
                                 "partial_evidence_unavailable")
                self.assertEqual(evaluated_model["unavailableRevisions"], 2)
                self.assertEqual(evaluated_model["unavailableByReason"],
                                 scored["unavailableByReason"])
                self.assertEqual(evaluated_model["crps"], scored_model["crps"])
                self.assertEqual(evaluated_model["medianMae"], scored_model["medianMae"])
                beat = next(item for item in scored_model["beatOdds"]
                            if item["scoreToBeat"] == round(float(requested), 2))
                self.assertEqual(evaluated_model["thresholdBrier"], beat["brier"])
                self.assertEqual(evaluated_model["thresholdBrierStatus"],
                                 "partial_evidence_unavailable")
                custom = evaluated["customThreshold"]
                self.assertEqual(custom["status"], "partial_evidence_unavailable")
                self.assertTrue(custom["evaluable"])
                self.assertTrue(custom["partial"])
                self.assertEqual(custom["brier"], beat["brier"])
                self.assertEqual(custom["brierByModel"], {"m1": beat["brier"]})
                self.assertEqual(custom["unavailableRevisions"], 2)
                self.assertEqual(custom["unavailableByReason"],
                                 scored["unavailableByReason"])
                self.assertEqual(custom["unavailableByGroup"],
                                 scored["unavailableByGroup"])
                self.assertIsNone(custom["unavailableReason"])
                self.assertIn("valid forecast revisions only", custom["message"])
                self.assertIn("2 revision(s) are unavailable", custom["message"])
                self.assertIsInstance(json.dumps(scored), str)
                self.assertIsInstance(json.dumps(evaluated), str)

                # Losing the last exact histogram turns the whole group into an
                # explicitly unavailable group (metrics None, not zero-valued).
                db.execute("""DELETE FROM scorecard_distribution_evidence
                              WHERE player='p_valid'""")
                invalidated = update_scorecard(db, "1", now=utc())
                self.assertEqual(invalidated["written"], 0)
                self.assertEqual(invalidated["recordsInvalidated"], 1)
                self.assertEqual(invalidated["unavailableDraws"], 3)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    """SELECT grade_status, reason, actual_fpts
                       FROM scorecard_grade_audit
                       WHERE player='p_valid' ORDER BY audit_id DESC LIMIT 1"""
                ).fetchone(),
                    ("invalidated_evidence_missing",
                     "DISTRIBUTION_EVIDENCE_MISSING", 45.0))
                unavailable_all = scorecard(db, "1")
                self.assertEqual(unavailable_all["recordCount"], 0)
                self.assertEqual(unavailable_all["metricsStatus"], "unavailable")
                self.assertFalse(unavailable_all["distributionEvidenceComplete"])
                self.assertEqual(unavailable_all["unavailableDraws"], 3)
                self.assertEqual(unavailable_all["unavailableByReason"], {
                    "DISTRIBUTION_EVIDENCE_MISSING": 1,
                    "CORRECTION_DISTRIBUTION_EVIDENCE_MISSING": 1,
                    "CORRECTION_DISTRIBUTION_EVIDENCE_CORRUPT": 1,
                })
                self.assertEqual(unavailable_all["unavailableByModel"], {"m1": 3})
                self.assertEqual(unavailable_all["unavailableByGroup"], {
                    "s1|m1": {
                        "unavailableRevisions": 3,
                        "unavailableByReason": unavailable_all["unavailableByReason"],
                    }})
                unavailable_model = unavailable_all["models"][0]
                self.assertEqual(unavailable_model["playedGames"], 0)
                self.assertEqual(unavailable_model["validRecords"], 0)
                self.assertFalse(unavailable_model["metricsAvailable"])
                self.assertEqual(unavailable_model["metricsStatus"], "unavailable")
                self.assertFalse(unavailable_model["partial"])
                self.assertEqual(unavailable_model["unavailableRevisions"], 3)
                self.assertEqual(unavailable_model["unavailableByReason"],
                                 unavailable_all["unavailableByReason"])
                self.assertIsNone(unavailable_model["crps"])
                self.assertIsNone(unavailable_model["medianMae"])
                self.assertIsNone(unavailable_model["intervals"])
                self.assertEqual(unavailable_model["beatOdds"], [])
                self.assertIsNone(unavailable_model["uncertainty"])
                evaluated_all = evaluate(db, "1", threshold=requested)
                self.assertEqual(evaluated_all["metricsStatus"], "unavailable")
                self.assertEqual(evaluated_all["unavailableDraws"], 3)
                self.assertEqual(evaluated_all["unavailableByReason"],
                                 unavailable_all["unavailableByReason"])
                self.assertEqual(evaluated_all["unavailableByModel"], {"m1": 3})
                self.assertEqual(evaluated_all["unavailableByGroup"],
                                 unavailable_all["unavailableByGroup"])
                evaluated_all_model = evaluated_all["models"][0]
                self.assertEqual(evaluated_all_model["playedGames"], 0)
                self.assertEqual(evaluated_all_model["validRecords"], 0)
                self.assertFalse(evaluated_all_model["metricsAvailable"])
                self.assertEqual(evaluated_all_model["metricsStatus"], "unavailable")
                self.assertFalse(evaluated_all_model["partial"])
                self.assertEqual(evaluated_all_model["unavailableRevisions"], 3)
                self.assertEqual(evaluated_all_model["unavailableByReason"],
                                 unavailable_all["unavailableByReason"])
                self.assertIsNone(evaluated_all_model["crps"])
                self.assertIsNone(evaluated_all_model["medianMae"])
                self.assertIsNone(evaluated_all_model["intervals"])
                self.assertIsNone(evaluated_all_model["thresholdBrier"])
                self.assertEqual(evaluated_all_model["thresholdBrierStatus"],
                                 "evidence_unavailable")
                evaluated_custom = evaluated_all["customThreshold"]
                self.assertEqual(evaluated_custom["status"], "evidence_unavailable")
                self.assertFalse(evaluated_custom["evaluable"])
                self.assertFalse(evaluated_custom["partial"])
                self.assertIsNone(evaluated_custom["brier"])
                self.assertEqual(evaluated_custom["brierByModel"], {})
                self.assertEqual(evaluated_custom["unavailableRevisions"], 3)
                self.assertEqual(evaluated_custom["unavailableByReason"],
                                 unavailable_all["unavailableByReason"])
                self.assertIsInstance(json.dumps(evaluated_all), str)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_multiple_scoring_versions_and_roster_evidence_isolation(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "multi-scoring.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts),
                              player=f"h{index}", game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                second_issued = "2026-12-04T13:00:00+00:00"
                bonus_weights = {"pts": 1.0, "fg3m": 2.0, "ast": 0.5}
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p1", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f-s1",
                        "draws": [10, 30]}], scoring="s1", weights={"pts": 1.0})
                add_retention_snapshot(
                    db, "1", "7", second_issued, [{
                        "player": "p1", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f-s2",
                        "draws": [10, 30]}], scoring="s2", weights=bonus_weights)
                add_retention_snapshot(
                    db, "1", "8", self.OLD_ISSUED, [{
                        "player": "p1", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f-r8",
                        "draws": [20, 40]}], scoring="s1", weights={"pts": 1.0})
                initial = update_scorecard(db, "1", roster="7", now=utc())
                self.assertEqual(initial["written"], 2)
                self.assertEqual(initial["scoringVersions"], ["s1", "s2"])
                self.assertEqual(initial["evidenceWritten"], 2)
                roster8_initial = update_scorecard(db, "1", roster="8", now=utc())
                self.assertEqual(roster8_initial["written"], 1)
                self.assertEqual(roster8_initial["evidenceWritten"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_distribution_evidence").fetchone()[0],
                    3)
                self.assertEqual(
                    sorted(db.execute(
                        """SELECT roster, scoring_version FROM scorecard_records
                           ORDER BY roster, scoring_version""").fetchall()),
                    [("7", "s1"), ("7", "s2"), ("8", "s1")])
                for roster, count in (("7", 2), ("8", 1)):
                    maintenance = retention.run_maintenance(
                        db, retention_days=7, now=self.NOW, league="1", roster=roster)
                    self.assertEqual(maintenance["expiredInputs"], count)
                    self.assertEqual(maintenance["gradesUnchanged"], count)
                db.execute("DELETE FROM snapshots")
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=45,
                                     known="2026-12-07T00:00:00+00:00")
                corrected7 = update_scorecard(db, "1", roster="7", now=utc())
                self.assertEqual(corrected7["written"], 2)
                self.assertEqual(corrected7["recordsUpdated"], 2)
                self.assertEqual(corrected7["histogramEvaluated"], 2)
                self.assertEqual(corrected7["expiredDraws"], 2)
                self.assertEqual(corrected7["unavailableDraws"], 0)
                corrected8 = update_scorecard(db, "1", roster="8", now=utc())
                self.assertEqual(corrected8["written"], 1)
                self.assertEqual(corrected8["recordsUpdated"], 1)
                self.assertEqual(corrected8["histogramEvaluated"], 1)
                self.assertEqual(corrected8["unavailableDraws"], 0)
                records = {
                    (row[0], row[1]): row[2:]
                    for row in db.execute(
                        """SELECT roster, scoring_version, actual_fpts, crps,
                                  quantiles, probabilities, evidence_source
                           FROM scorecard_records""")
                }
                self.assertEqual(records[("7", "s1")][:2], (45.0, 20.0))
                self.assertEqual(records[("7", "s2")][:2], (52.0, 27.0))
                self.assertEqual(records[("8", "s1")][:2], (45.0, 10.0))
                for key in records:
                    self.assertEqual(records[key][4], "compact_histogram")
                    self.assertTrue(unpack(db.execute(
                        """SELECT draws FROM scorecard_inputs
                           WHERE roster=? AND scoring_version=?""",
                        key).fetchone()[0]) == [])
                evidence_payloads = {
                    (row[0], row[1]): unpack(row[2])
                    for row in db.execute(
                        """SELECT roster, scoring_version, payload
                           FROM scorecard_distribution_evidence""")
                }
                self.assertEqual(evidence_payloads[("7", "s1")]["scores"], [10.0, 30.0])
                self.assertEqual(evidence_payloads[("7", "s2")]["scores"], [10.0, 30.0])
                self.assertEqual(evidence_payloads[("8", "s1")]["scores"], [20.0, 40.0])
                scored7 = scorecard(db, "1", roster="7")
                self.assertEqual(scored7["recordCount"], 2)
                models7 = {item["scoringVersion"]: item for item in scored7["models"]}
                self.assertEqual(set(models7), {"s1", "s2"})
                self.assertEqual(models7["s1"]["playedGames"], 1)
                self.assertEqual(models7["s2"]["playedGames"], 1)
                self.assertEqual(models7["s1"]["crps"], 20.0)
                self.assertEqual(models7["s2"]["crps"], 27.0)
                for scoring, record_key in (("s1", ("7", "s1")),
                                            ("s2", ("7", "s2"))):
                    probabilities = json.loads(records[record_key][3])
                    self.assertEqual(
                        probabilities,
                        [float((np.array([10.0, 30.0]) > threshold).mean())
                         for threshold in models7[scoring]["thresholds"]])
                evaluated7 = evaluate(db, "1", roster="7", threshold=25.0)
                evaluated_models = {item["scoringVersion"]: item
                                    for item in evaluated7["models"]}
                self.assertEqual(set(evaluated_models), {"s1", "s2"})
                self.assertEqual(evaluated_models["s1"]["crps"], 20.0)
                self.assertEqual(evaluated_models["s2"]["crps"], 27.0)
                self.assertEqual(evaluated_models["s1"]["playedGames"], 1)
                self.assertEqual(evaluated_models["s2"]["playedGames"], 1)
                self.assertEqual(evaluated7["histogramEvaluated"], 2)
                self.assertEqual(evaluated7["expiredDraws"], 2)
                self.assertEqual(evaluated7["metricsStatus"], "available")
                self.assertEqual(evaluated7["unavailableDraws"], 0)
                scored8 = scorecard(db, "1", roster="8")
                self.assertEqual(scored8["recordCount"], 1)
                self.assertEqual(scored8["models"][0]["crps"], 10.0)
                evaluated8 = evaluate(db, "1", roster="8", threshold=25.0)
                self.assertEqual(evaluated8["models"][0]["playedGames"], 1)
                self.assertEqual(evaluated8["models"][0]["crps"], 10.0)
                self.assertEqual(evaluated8["histogramEvaluated"], 1)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_maintenance_dry_run_writes_evidence_and_repeated_refresh_idempotent(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "dry-run-task4.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts),
                              player=f"h{index}", game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p1", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f1",
                        "draws": [10, 30]}])
                update_scorecard(db, "1", now=utc())
                # Simulate an older compact input whose evidence was never
                # written: maintenance must persist it before clearing draws.
                db.execute("DELETE FROM scorecard_distribution_evidence")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_distribution_evidence").fetchone()[0],
                    0)

                def snapshot_state():
                    return {
                        "tables": [row[0] for row in db.execute(
                            """SELECT name FROM sqlite_master WHERE type='table'
                               ORDER BY name""")],
                        "appearances": db.execute(
                            "SELECT * FROM appearances ORDER BY game,player").fetchall(),
                        "inputs": db.execute(
                            "SELECT * FROM scorecard_inputs ORDER BY league,roster,player,game,"
                            "scoring_version,model_version,issued_at").fetchall(),
                        "records": db.execute(
                            "SELECT * FROM scorecard_records ORDER BY league,roster,player,game,"
                            "scoring_version,model_version,issued_at").fetchall(),
                        "evidence": db.execute(
                            "SELECT * FROM scorecard_distribution_evidence ORDER BY league,"
                            "roster,player,game,scoring_version,model_version,issued_at"
                        ).fetchall(),
                        "audit": db.execute(
                            "SELECT * FROM scorecard_grade_audit ORDER BY audit_id").fetchall(),
                        "thresholds": db.execute(
                            "SELECT * FROM scorecard_thresholds ORDER BY league,scoring_version"
                        ).fetchall(),
                        "grids": db.execute(
                            "SELECT * FROM scorecard_grid_evidence ORDER BY league,"
                            "scoring_version,cutoff").fetchall(),
                        "snapshots": db.execute(
                            "SELECT * FROM snapshots ORDER BY league,roster,issued").fetchall(),
                    }

                before = snapshot_state()
                dry = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, dry_run=True,
                    league="1", roster="7")
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(dry["wouldExpireInputs"], 1)
                self.assertEqual(dry["wouldExpireDrawBytes"], len(pack([10.0, 30.0])))
                self.assertEqual(dry["wouldWriteEvidenceInputs"], 1)
                self.assertEqual(dry["wouldRegradeKnownFinals"], 1)
                self.assertEqual(dry["expiredInputs"], 0)
                self.assertEqual(dry["evidenceRowsWritten"], 0)
                self.assertEqual(dry["knownFinalsEvaluated"], 0)
                self.assertEqual(dry["gradesUpdated"], 0)
                self.assertEqual(dry["distributionEvidenceRows"], 0)
                self.assertEqual(dry["gradeAuditRows"], 1)
                self.assertEqual(dry["preserved"]["scorecardRecords"], 1)
                self.assertEqual(snapshot_state(), before)

                applied = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["expiredInputs"], 1)
                self.assertEqual(applied["expiredDrawBytes"], len(pack([10.0, 30.0])))
                self.assertEqual(applied["evidenceRowsWritten"], 1)
                self.assertEqual(applied["evidenceRowsRepaired"], 0)
                self.assertEqual(applied["knownFinalsEvaluated"], 1)
                self.assertEqual(applied["gradesUnchanged"], 1)
                self.assertEqual(applied["gradesUpdated"], 0)
                self.assertEqual(applied["invalidDistributionInputsProtected"], 0)
                self.assertEqual(applied["expiredDrawInputs"], 1)
                self.assertEqual(applied["distributionEvidenceRows"], 1)
                self.assertEqual(applied["gradeAuditRows"], 1)
                self.assertEqual(applied["preserved"]["scorecardRecords"], 1)
                self.assertEqual(unpack(db.execute(
                    "SELECT payload FROM scorecard_distribution_evidence").fetchone()[0]
                )["scores"], [10.0, 30.0])
                self.assertEqual(db.execute(
                    "SELECT draws_expired_at FROM scorecard_inputs").fetchone()[0],
                    self.NOW)
                self.assertEqual(unpack(db.execute(
                    "SELECT draws FROM scorecard_inputs").fetchone()[0]), [])
                repeated_maintenance = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(repeated_maintenance["expiredInputs"], 0)
                self.assertEqual(repeated_maintenance["alreadyExpiredInputs"], 1)
                self.assertEqual(repeated_maintenance["expiredDrawInputs"], 1)
                self.assertEqual(repeated_maintenance["evidenceRowsWritten"], 0)
                self.assertEqual(repeated_maintenance["knownFinalsEvaluated"], 0)
                self.assertEqual(repeated_maintenance["gradesUpdated"], 0)
                self.assertEqual(repeated_maintenance["gradesUnchanged"], 0)
                self.assertEqual(repeated_maintenance["distributionEvidenceRows"], 1)
                self.assertEqual(repeated_maintenance["gradeAuditRows"], 1)
                db.execute("DELETE FROM snapshots")
                audit_before = db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0]
                first_refresh = update_scorecard(db, "1", now=utc())
                self.assertEqual(first_refresh["written"], 1)
                self.assertEqual(first_refresh["recordsUpdated"], 0)
                self.assertEqual(first_refresh["recordsUnchanged"], 1)
                self.assertEqual(first_refresh["histogramEvaluated"], 1)
                self.assertEqual(first_refresh["expiredDraws"], 1)
                self.assertEqual(first_refresh["evidenceWritten"], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
                    audit_before)
                second_refresh = update_scorecard(db, "1", now=utc())
                self.assertEqual(second_refresh["written"], 1)
                self.assertEqual(second_refresh["recordsUpdated"], 0)
                self.assertEqual(second_refresh["recordsUnchanged"], 1)
                self.assertEqual(second_refresh["histogramEvaluated"], 1)
                self.assertEqual(second_refresh["expiredDraws"], 1)
                self.assertEqual(second_refresh["evidenceWritten"], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
                    audit_before)
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=45,
                                     known="2026-12-07T00:00:00+00:00")
                corrected = update_scorecard(db, "1", now=utc())
                self.assertEqual(corrected["written"], 1)
                self.assertEqual(corrected["recordsUpdated"], 1)
                self.assertEqual(corrected["recordsUnchanged"], 0)
                self.assertEqual(corrected["histogramEvaluated"], 1)
                self.assertEqual(corrected["expiredDraws"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
                    audit_before + 1)
                corrected_again = update_scorecard(db, "1", now=utc())
                self.assertEqual(corrected_again["recordsUpdated"], 0)
                self.assertEqual(corrected_again["recordsUnchanged"], 1)
                self.assertEqual(corrected_again["histogramEvaluated"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
                    audit_before + 1)
                self.assertEqual(db.execute(
                    """SELECT actual_fpts, crps, evidence_source
                       FROM scorecard_records WHERE player='p1'""").fetchone(),
                    (45.0, 20.0, "compact_histogram"))
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_maintenance_protects_rows_without_exact_evidence(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "protect-no-evidence.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts),
                              player=f"h{index}", game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p1", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f1",
                        "draws": [10, 30]}])
                update_scorecard(db, "1", now=utc())
                db.execute("UPDATE scorecard_inputs SET draws=?",
                           (b"not-a-draw-blob",))
                db.execute("DELETE FROM scorecard_distribution_evidence")
                db.execute("DELETE FROM snapshots")
                before = db.execute(
                    "SELECT draws, draws_expired_at FROM scorecard_inputs").fetchone()
                maintenance = retention.run_maintenance(
                    db, retention_days=7, now=self.NOW, league="1", roster="7")
                self.assertEqual(maintenance["expiredInputs"], 0)
                self.assertEqual(maintenance["invalidDistributionInputsProtected"], 1)
                self.assertEqual(db.execute(
                    "SELECT draws, draws_expired_at FROM scorecard_inputs").fetchone(),
                    before)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_distribution_evidence").fetchone()[0],
                    0)
                # Reads never return the stored 25-point grade as current when
                # exact distribution evidence cannot be recovered.
                scored = scorecard(db, "1")
                self.assertEqual(scored["recordCount"], 0)
                self.assertEqual(scored["metricsStatus"], "unavailable")
                self.assertEqual(scored["unavailableByReason"],
                                 {"DISTRIBUTION_EVIDENCE_MISSING": 1})
                self.assertIsNone(scored["models"][0]["crps"])
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["models"][0]["playedGames"], 0)
                self.assertIsNone(evaluated["models"][0]["crps"])
                self.assertEqual(evaluated["unavailableByReason"],
                                 scored["unavailableByReason"])
                self.assertEqual(evaluated["metricsStatus"], "unavailable")
                refreshed = update_scorecard(db, "1", now=utc())
                self.assertEqual(refreshed["written"], 0)
                self.assertEqual(refreshed["recordsInvalidated"], 1)
                self.assertEqual(refreshed["unavailableByReason"],
                                 {"DISTRIBUTION_EVIDENCE_MISSING": 1})
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    """SELECT grade_status, reason, actual_fpts
                       FROM scorecard_grade_audit ORDER BY audit_id DESC LIMIT 1"""
                ).fetchone(),
                    ("invalidated_evidence_missing",
                     "DISTRIBUTION_EVIDENCE_MISSING", 25.0))
                unavailable = scorecard(db, "1")["unavailableRevisions"][0]
                self.assertTrue(unavailable["historicalGradeAvailable"])
                self.assertEqual(unavailable["historicalGrade"]["actualFpts"], 25.0)
                self.assertEqual(unavailable["historicalGrade"]["crps"], 5.0)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_maintenance_rolls_back_evidence_and_grade_writes_on_failure(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "rollback-task4.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-11-29", pts=pts),
                              player=f"h{index}", game=f"h{index}")
                         for index, pts in enumerate((10, 20, 30, 40))],
                    "2026-11-29T12:00:00+00:00")
                save_retention_final(db, "p1", "g-old", "2026-12-05", pts=25,
                                     known="2026-12-06T00:00:00+00:00")
                add_retention_snapshot(
                    db, "1", "7", self.OLD_ISSUED, [{
                        "player": "p1", "game": "g-old", "date": "2026-12-05",
                        "tipoff": self.OLD_TIPOFF, "forecast_id": "f1",
                        "draws": [10, 30]}])
                update_scorecard(db, "1", now=utc())
                db.execute("DELETE FROM scorecard_distribution_evidence")
                draws_before = db.execute(
                    "SELECT draws, draws_expired_at FROM scorecard_inputs").fetchone()
                record_before = db.execute(
                    """SELECT actual_fpts, crps, result_hash, evidence_source
                       FROM scorecard_records""").fetchone()
                audit_before = db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0]
                snapshots_before = db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0]
                from . import scorecard as scorecard_module
                with mock.patch.object(scorecard_module, "_persist_revision_state",
                                       side_effect=RuntimeError("simulated failure")):
                    with self.assertRaises(RuntimeError):
                        retention.run_maintenance(
                            db, retention_days=7, now=self.NOW,
                            league="1", roster="7")
                self.assertEqual(db.execute(
                    "SELECT draws, draws_expired_at FROM scorecard_inputs").fetchone(),
                    draws_before)
                self.assertEqual(db.execute(
                    """SELECT actual_fpts, crps, result_hash, evidence_source
                       FROM scorecard_records""").fetchone(), record_before)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_distribution_evidence").fetchone()[0],
                    0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
                    audit_before)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0], snapshots_before)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_migration_is_idempotent_on_restored_older_schema(self):
        with TemporaryDirectory() as tmp:
            old_path = Path(tmp) / "older-schema.db"
            restored_path = Path(tmp) / "restored-older-schema.db"
            old = sqlite3.connect(old_path)
            try:
                old.executescript("""
                  CREATE TABLE appearances (
                    game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL,
                    body BLOB NOT NULL, PRIMARY KEY(game, player)
                  ) WITHOUT ROWID;
                  CREATE TABLE scorecard_inputs (
                    league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
                    game TEXT NOT NULL, date TEXT, week INTEGER,
                    scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
                    forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
                    lead_hours REAL NOT NULL, forecast_basis TEXT NOT NULL,
                    scoring_weights TEXT NOT NULL, quantiles TEXT NOT NULL,
                    draws BLOB NOT NULL, recorded_at TEXT NOT NULL,
                    PRIMARY KEY(league, roster, player, game, scoring_version,
                                model_version, issued_at)
                  ) WITHOUT ROWID;
                  CREATE TABLE scorecard_records (
                    league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
                    game TEXT NOT NULL, date TEXT NOT NULL, week INTEGER,
                    scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
                    forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
                    lead_hours REAL NOT NULL, actual_fpts REAL NOT NULL,
                    quantiles TEXT NOT NULL, probabilities TEXT NOT NULL,
                    crps REAL NOT NULL, median_abs_error REAL NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY(league, roster, player, game, scoring_version,
                                model_version, issued_at)
                  ) WITHOUT ROWID;
                  CREATE TABLE scorecard_thresholds (
                    league TEXT NOT NULL, scoring_version TEXT NOT NULL,
                    thresholds TEXT NOT NULL, basis TEXT NOT NULL,
                    based_through TEXT, cutoff TEXT,
                    incomplete_history INTEGER NOT NULL DEFAULT 0,
                    missing_evidence TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(league, scoring_version)
                  ) WITHOUT ROWID;
                  CREATE TABLE scorecard_grid_evidence (
                    league TEXT NOT NULL, scoring_version TEXT NOT NULL,
                    cutoff TEXT NOT NULL, payload BLOB NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY(league, scoring_version, cutoff)
                  ) WITHOUT ROWID;
                """)
                final = dict(game_row("2026-12-05", pts=25), player="p1",
                             game="g-old", min=32)
                draws = pack([10, 30])
                quantiles = json.dumps([12.0, 15.0, 20.0, 25.0, 28.0])
                probabilities = json.dumps([0.5, 0.5, 0.5, 0.0, 0.0])
                old.execute("INSERT INTO appearances VALUES (?,?,?,?)",
                            ("g-old", "p1", "2026-12-05", pack(final)))
                old.execute(
                    "INSERT INTO scorecard_inputs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("1", "7", "p1", "g-old", "2026-12-05", 8, "s1", "m1",
                     "f-old", self.OLD_ISSUED, self.OLD_TIPOFF, 24.0,
                     "assumes_playing", json.dumps({"pts": 1}), quantiles,
                     draws, self.OLD_ISSUED))
                old.execute(
                    "INSERT INTO scorecard_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("1", "7", "p1", "g-old", "2026-12-05", 8, "s1", "m1",
                     "f-old", self.OLD_ISSUED, self.OLD_TIPOFF, 24.0, 25.0,
                     quantiles, probabilities, 5.0, 5.0, self.OLD_ISSUED))
                old.execute(
                    "INSERT INTO scorecard_thresholds VALUES (?,?,?,?,?,?,?,?,?)",
                    ("1", "s1", json.dumps([15.0, 20.0, 25.0, 30.0, 35.0]),
                     "historical_quantiles", "2026-11-29", self.OLD_ISSUED, 0,
                     "[]", self.OLD_ISSUED))
                old.execute(
                    "INSERT INTO scorecard_grid_evidence VALUES (?,?,?,?,?)",
                    ("1", "s1", self.OLD_ISSUED,
                     pack({"scores": [10.0, 20.0, 30.0, 40.0],
                           "basedThrough": "2026-11-29", "missingEvidence": []}),
                     self.OLD_ISSUED))
                old.commit()
                old_counts = {
                    table: old.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("appearances", "scorecard_inputs",
                                  "scorecard_records", "scorecard_thresholds",
                                  "scorecard_grid_evidence")}
                old_rows = {
                    "inputs": old.execute("SELECT * FROM scorecard_inputs").fetchall(),
                    "records": old.execute("SELECT * FROM scorecard_records").fetchall(),
                    "thresholds": old.execute(
                        "SELECT * FROM scorecard_thresholds").fetchall(),
                    "grids": old.execute(
                        "SELECT * FROM scorecard_grid_evidence").fetchall(),
                }
                restored = sqlite3.connect(restored_path)
                try:
                    old.backup(restored)
                finally:
                    restored.close()
            finally:
                old.close()

            db = connect(restored_path)
            try:
                input_info = db.execute(
                    "PRAGMA table_info(scorecard_inputs)").fetchall()
                input_columns = [row[1] for row in input_info]
                self.assertIn("draws_expired_at", input_columns)
                self.assertEqual(len(input_columns), len(set(input_columns)))
                record_columns = [row[1] for row in db.execute(
                    "PRAGMA table_info(scorecard_records)")]
                for column in ("result_known_from", "result_hash",
                               "resolved_timing", "evidence_source"):
                    self.assertIn(column, record_columns)
                self.assertEqual(len(record_columns), len(set(record_columns)))
                tables = {row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
                self.assertTrue({"scorecard_distribution_evidence",
                                 "scorecard_grade_audit",
                                 "scorecard_thresholds",
                                 "scorecard_grid_evidence"}.issubset(tables))
                for table, count in old_counts.items():
                    self.assertEqual(db.execute(
                        f"SELECT COUNT(*) FROM {table}").fetchone()[0], count)
                self.assertEqual(
                    db.execute("SELECT * FROM scorecard_thresholds").fetchall(),
                    old_rows["thresholds"])
                self.assertEqual(
                    db.execute("SELECT * FROM scorecard_grid_evidence").fetchall(),
                    old_rows["grids"])
                input_row = db.execute(
                    """SELECT league, roster, player, game, date, week,
                              scoring_version, model_version, forecast_id,
                              issued_at, tipoff, lead_hours, forecast_basis,
                              scoring_weights, quantiles, draws, recorded_at,
                              draws_expired_at
                       FROM scorecard_inputs""").fetchone()
                self.assertEqual(input_row[:17], old_rows["inputs"][0])
                self.assertEqual(unpack(input_row[15]), [10, 30])
                self.assertIsNone(input_row[17])
                record_row = db.execute(
                    """SELECT league, roster, player, game, date, week,
                              scoring_version, model_version, forecast_id,
                              issued_at, tipoff, lead_hours, actual_fpts,
                              quantiles, probabilities, crps, median_abs_error,
                              recorded_at, result_known_from, result_hash,
                              resolved_timing, evidence_source
                       FROM scorecard_records""").fetchone()
                self.assertEqual(record_row[:18], old_rows["records"][0])
                self.assertEqual(record_row[18:], (None, None, None, None))

                migrated = scorecard_migrations.migrate(db)
                self.assertEqual(migrated["schemaVersion"], 2)
                self.assertEqual(migrated["tables"], [
                    "scorecard_distribution_evidence", "scorecard_grade_audit"])
                retention.ensure_schema(db)
                self.assertEqual(
                    [row[1] for row in db.execute(
                        "PRAGMA table_info(scorecard_inputs)")],
                    input_columns)
                self.assertEqual(
                    [row[1] for row in db.execute(
                        "PRAGMA table_info(scorecard_records)")],
                    record_columns)
                for table, count in old_counts.items():
                    self.assertEqual(db.execute(
                        f"SELECT COUNT(*) FROM {table}").fetchone()[0], count)
                self.assertEqual(
                    db.execute("SELECT * FROM scorecard_thresholds").fetchall(),
                    old_rows["thresholds"])
                self.assertEqual(db.execute(
                    "SELECT * FROM scorecard_grid_evidence").fetchall(),
                    old_rows["grids"])
                self.assertEqual(db.execute(
                    "SELECT * FROM scorecard_distribution_evidence").fetchall(), [])
                self.assertEqual(db.execute(
                    "SELECT * FROM scorecard_grade_audit").fetchall(), [])
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()

    def test_task4_legacy_record_only_provenance_correction_and_threshold_mismatch(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy-records.db")
            try:
                db.execute(
                    """INSERT INTO scorecard_thresholds
                       (league,scoring_version,thresholds,basis,based_through,cutoff,
                        incomplete_history,missing_evidence,created_at)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    ("1", "s1", json.dumps([15.0, 20.0, 25.0, 30.0, 35.0]),
                     "historical_quantiles", "2026-11-29", self.OLD_ISSUED, 0,
                     "[]", self.OLD_ISSUED))
                finals = (
                    ("p_ok", "g_ok", 25, "2026-12-06T00:00:00+00:00"),
                    ("p_hash", "g_hash", 45, "2026-12-07T00:00:00+00:00"),
                    ("p_stale", "g_stale", 45, "2026-12-07T00:00:00+00:00"),
                    ("p_grid", "g_grid", 25, "2026-12-06T00:00:00+00:00"),
                )
                for player, game, pts, known in finals:
                    _save_appearances(
                        db, [dict(game_row("2026-12-05", pts=pts), player=player,
                                  game=game)], known)
                quantiles = json.dumps([12.0, 15.0, 20.0, 25.0, 28.0])
                probabilities = json.dumps([0.5, 0.5, 0.5, 0.0, 0.0])
                records = (
                    ("p_ok", "g_ok", "2026-12-06T01:00:00+00:00",
                     probabilities, None),
                    ("p_hash", "g_hash", "2026-12-08T01:00:00+00:00",
                     probabilities, "old-result-digest"),
                    ("p_stale", "g_stale", "2026-12-06T01:00:00+00:00",
                     probabilities, None),
                    ("p_grid", "g_grid", "2026-12-06T01:00:00+00:00",
                     json.dumps([0.5, 0.5, 0.5, 0.0]), None),
                )
                for player, game, recorded_at, probs, result_hash in records:
                    db.execute(
                        """INSERT INTO scorecard_records
                           (league,roster,player,game,date,week,scoring_version,
                            model_version,forecast_id,issued_at,tipoff,lead_hours,
                            actual_fpts,quantiles,probabilities,crps,
                            median_abs_error,recorded_at,result_hash)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        ("1", "7", player, game, "2026-12-05", 8, "s1", "m1",
                         f"f-{player}", self.OLD_ISSUED, self.OLD_TIPOFF, 24.0,
                         25.0, quantiles, probs, 5.0, 5.0, recorded_at, result_hash))
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 4)
                scored = scorecard(db, "1")
                self.assertEqual(scored["recordCount"], 1)
                self.assertEqual(scored["metricsStatus"],
                                 "partial_evidence_unavailable")
                self.assertEqual(scored["unavailableDraws"], 3)
                reasons = {
                    "CORRECTION_SCORING_FAILED": 2,
                    "CORRECTION_THRESHOLD_GRID_UNAVAILABLE": 1,
                }
                self.assertEqual(scored["unavailableByReason"], reasons)
                self.assertEqual(scored["unavailableByModel"], {"m1": 3})
                self.assertEqual(scored["unavailableByGroup"], {
                    "s1|m1": {"unavailableRevisions": 3,
                              "unavailableByReason": reasons}})
                unavailable = {item["player"]: item
                               for item in scored["unavailableRevisions"]}
                self.assertEqual(set(unavailable),
                                 {"p_hash", "p_stale", "p_grid"})
                self.assertEqual(unavailable["p_hash"]["reason"],
                                 "CORRECTION_SCORING_FAILED")
                self.assertEqual(unavailable["p_stale"]["reason"],
                                 "CORRECTION_SCORING_FAILED")
                self.assertEqual(unavailable["p_grid"]["reason"],
                                 "CORRECTION_THRESHOLD_GRID_UNAVAILABLE")
                for player in ("p_hash", "p_stale", "p_grid"):
                    self.assertTrue(unavailable[player]["correction"])
                    self.assertTrue(unavailable[player]["historicalGradeAvailable"])
                    self.assertEqual(
                        unavailable[player]["historicalGrade"]["actualFpts"], 25.0)
                    self.assertEqual(
                        unavailable[player]["historicalGrade"]["crps"], 5.0)
                scored_model = scored["models"][0]
                self.assertEqual(scored_model["playedGames"], 1)
                self.assertEqual(scored_model["validRecords"], 1)
                self.assertTrue(scored_model["metricsAvailable"])
                self.assertEqual(scored_model["metricsStatus"],
                                 "partial_evidence_unavailable")
                self.assertTrue(scored_model["partial"])
                self.assertEqual(scored_model["unavailableRevisions"], 3)
                self.assertEqual(scored_model["unavailableByReason"], reasons)
                self.assertEqual(scored_model["crps"], 5.0)
                self.assertEqual(scored_model["medianMae"], 5.0)
                evaluated = evaluate(db, "1", threshold=20.0)
                self.assertEqual(evaluated["metricsStatus"],
                                 "partial_evidence_unavailable")
                self.assertEqual(evaluated["unavailableDraws"], 3)
                self.assertEqual(evaluated["unavailableByReason"], reasons)
                self.assertEqual(evaluated["unavailableByModel"], {"m1": 3})
                self.assertEqual(evaluated["unavailableByGroup"],
                                 scored["unavailableByGroup"])
                evaluated_model = evaluated["models"][0]
                self.assertEqual(evaluated_model["playedGames"], 1)
                self.assertEqual(evaluated_model["validRecords"], 1)
                self.assertTrue(evaluated_model["metricsAvailable"])
                self.assertTrue(evaluated_model["partial"])
                self.assertEqual(evaluated_model["metricsStatus"],
                                 "partial_evidence_unavailable")
                self.assertEqual(evaluated_model["unavailableRevisions"], 3)
                self.assertEqual(evaluated_model["unavailableByReason"], reasons)
                self.assertEqual(evaluated_model["crps"], 5.0)
                self.assertEqual(evaluated_model["medianMae"], 5.0)
                beat = next(item for item in scored_model["beatOdds"]
                            if item["scoreToBeat"] == 20.0)
                self.assertEqual(evaluated_model["thresholdBrier"], beat["brier"])
                self.assertEqual(evaluated_model["thresholdBrierStatus"],
                                 "partial_evidence_unavailable")
                custom = evaluated["customThreshold"]
                self.assertEqual(custom["status"], "partial_evidence_unavailable")
                self.assertTrue(custom["evaluable"])
                self.assertTrue(custom["partial"])
                self.assertEqual(custom["brier"], beat["brier"])
                self.assertEqual(custom["brierByModel"], {"m1": beat["brier"]})
                self.assertEqual(custom["unavailableRevisions"], 3)
                self.assertEqual(custom["unavailableByReason"], reasons)
                self.assertIsInstance(json.dumps(scored), str)
                self.assertIsInstance(json.dumps(evaluated), str)
                # Read-only grading never mutates or audits legacy rows.
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 4)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0], 0)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                db.close()


class JointAndOpportunityTest(unittest.TestCase):
    def _quarter_row(self, index, *, player="p1", day=None, team="DEN", opponent="LAL",
                     minutes=30.0, starter=True, fga=16, fgm=7, fg3a=5, fg3m=2,
                     fta=4, ftm=3, oreb=1, dreb=5, ast=4, stl=1, blk=1, tov=2):
        day = day or (date(2026, 1, 1) + timedelta(days=index * 2)).isoformat()
        row = {
            "game": f"g{index}", "date": day, "player": player, "team": team,
            "opponent": opponent, "min": minutes, "starter": starter, "status": "played",
            "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m, "fta": fta, "ftm": ftm,
            "oreb": oreb, "dreb": dreb, "ast": ast, "stl": stl, "blk": blk,
            "tov": tov, "pf": 2, "tf": 0, "ff": 0,
            "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
        }
        seconds = minutes * 60 / 4
        cells = [{"seconds": seconds, "attempts": [0, 0, 0], "makes": [0, 0, 0]} for _ in range(4)]
        cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
        cells[2]["attempts"] = [fga - fg3a, fg3a, fta]
        cells[2]["makes"] = [fgm - fg3m, fg3m, ftm]
        row["quarter"] = cells
        row["periodCounts"] = {
            stat: [0, 0, value, 0, 0]
            for stat, value in (("oreb", oreb), ("dreb", dreb), ("ast", ast),
                                ("stl", stl), ("blk", blk), ("tov", tov))
        }
        return row


    def _synthetic_quarter_rows(self, count=12, player="p1"):
        rows = []
        for i in range(count):
            rows.append(self._quarter_row(
                i, player=player, minutes=30 + (i % 3),
                fga=14 + i % 3, fgm=6 + i % 2, fg3a=4 + i % 2, fg3m=1 + i % 2,
                fta=3 + i % 2, ftm=2 + i % 2, oreb=1 + i % 2, dreb=4 + i % 3,
                ast=3 + i % 4, stl=1 + i % 2, blk=i % 3, tov=1 + i % 2))
        return rows


    def test_rank_reorder_preserves_marginals_and_restores_signed_dependence(self):
        rng = np.random.default_rng(11)
        donor = []
        for i in range(700):
            twos, threes, free = (i % 8) + 4, (i // 8) % 3, i % 3
            fgm, fg3m, ftm = twos + threes, threes, free
            pts = 2 * twos + 3 * threes + free
            ast = int(pts * .45) + i % 3
            reb = max(0, 18 - int(pts * .4) + i % 3)
            oreb = min(reb, i % 4)
            blk = max(0, 7 - int(pts * .25) + i % 2)
            stl = abs(i % 11 - 5)
            donor.append({
                "min": float(24 + min(18, i % 31)),
                "pts": pts, "fgm": fgm, "fga": fgm + 4 + i % 3,
                "fg3m": fg3m, "fg3a": fg3m + 2, "ftm": ftm, "fta": ftm + (i % 2),
                "oreb": oreb, "dreb": reb - oreb, "reb": reb,
                "ast": ast, "stl": stl, "blk": blk, "tov": 1 + i % 3, "pf": 2,
            })
        profile = {"rows": donor, "weights": np.full(len(donor), 1.0 / len(donor))}
        base = [dict(donor[int(i)]) for i in rng.integers(0, len(donor), 700)]
        # Independently permute every channel block to make a valid but
        # dependence-free baseline with the same marginals.
        def permute(values):
            return [values[i] for i in rng.permutation(len(values))]
        shooting = permute([tuple(row[f] for f in joint.SHOOTING_FIELDS) for row in base])
        rebounds = permute([(row["oreb"], row["dreb"]) for row in base])
        scalar = {name: permute([row[name] for row in base])
                  for name in ("min", "ast", "stl", "blk")}
        for i, row in enumerate(base):
            for field, value in zip(joint.SHOOTING_FIELDS, shooting[i]):
                row[field] = value
            row["pts"] = 2 * (row["fgm"] - row["fg3m"]) + 3 * row["fg3m"] + row["ftm"]
            row["oreb"], row["dreb"] = rebounds[i]
            row["reb"] = row["oreb"] + row["dreb"]
            for name in scalar:
                row[name] = scalar[name][i]
            joint.validate_line(row)
        reordered = joint.rank_reorder_lines(base, profile, seed=17)
        for field in ("min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                      "oreb", "dreb", "reb", "ast", "stl", "blk"):
            self.assertEqual(sorted(row[field] for row in base),
                             sorted(row[field] for row in reordered), field)
        self.assertEqual(sorted(tuple(row[f] for f in joint.SHOOTING_FIELDS) for row in base),
                         sorted(tuple(row[f] for f in joint.SHOOTING_FIELDS) for row in reordered))
        for row in reordered:
            joint.validate_line(row)
            self.assertGreaterEqual(row["pts"], 0)
        def corr(left, right, rows):
            return float(np.corrcoef([row[left] for row in rows],
                                     [row[right] for row in rows])[0, 1])
        self.assertGreater(corr("pts", "ast", reordered), .35)
        self.assertLess(corr("pts", "reb", reordered), -.35)
        self.assertLess(corr("pts", "blk", reordered), -.20)
        self.assertTrue(all(abs(corr("pts", name, base)) < .15
                            for name in ("ast", "reb", "blk")))


    def test_validate_line_rejects_invalid_and_scores_bonuses(self):
        line = {
            "min": 40.0, "fgm": 18, "fga": 25, "fg3m": 3, "fg3a": 7, "ftm": 6, "fta": 7,
            "oreb": 5, "dreb": 16, "reb": 21, "ast": 16, "stl": 2, "blk": 1,
            "tov": 2, "pf": 2, "pts": 2 * (18 - 3) + 3 * 3 + 6,
        }
        self.assertTrue(joint.validate_line(line))
        weights = {"pts": 1, "reb": 1, "ast": 1, "dd": 1.25, "td": 2.5,
                   "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0,
                   "bonus_ast_15p": 3.0, "bonus_reb_20p": 3.0}
        # 45 pts + 21 reb + 16 ast + dd 1.25 + td 2.5 + 40pt 2.5 + ast15 3 + reb20 3
        self.assertEqual(score(line, weights), 94.25)
        for field, value in (("pts", 44), ("fgm", 26), ("fg3m", 8), ("ftm", 8),
                             ("oreb", -1), ("reb", 20), ("tov", 1.5)):
            bad = dict(line)
            bad[field] = value
            with self.assertRaises(ValueError):
                joint.validate_line(bad)
        missing = dict(line)
        missing.pop("tov")
        with self.assertRaises(ValueError):
            joint.validate_line(missing)


    def test_blend_lines_uses_whole_component_lines_and_weights(self):
        current = [{"id": f"c{i}", "value": i} for i in range(10)]
        candidate = [{"id": f"j{i}", "value": i} for i in range(10)]
        blended = joint.blend_lines(current, candidate, .5, seed=4)
        self.assertEqual(len(blended), 10)
        self.assertEqual(sum(row["id"].startswith("j") for row in blended), 5)
        for row in blended:
            self.assertTrue(row in current or row in candidate)
            self.assertTrue((row["id"] == f"c{row['value']}")
                            or (row["id"] == f"j{row['value']}"))
        self.assertEqual(blended, joint.blend_lines(current, candidate, .5, seed=4))
        self.assertEqual(joint.blend_lines(current, candidate, 0, seed=4), current)
        self.assertEqual(joint.blend_lines(current, candidate, 1, seed=4), candidate)
        with self.assertRaises(ValueError):
            joint.blend_lines(current, candidate, 1.2)


    def test_joint_forecast_metadata_scoring_and_default_unchanged(self):
        rows = self._synthetic_quarter_rows()
        game = {"id": "target", "week": 9, "date": "2026-02-01", "home": "DEN",
                "away": "LAL", "tipoff": "2026-02-01T00:00:00Z"}
        player = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
        weights = {"pts": .5, "reb": 1, "ast": .75, "stl": 1.5, "blk": 1.5,
                   "to": -.5, "dd": 1.25, "td": 2.5, "bonus_pt_40p": 2.5,
                   "bonus_pt_50p": 5.0, "bonus_ast_15p": 3.0, "bonus_reb_20p": 3.0}
        box_stats = ["oreb", "dreb", "ast", "stl", "blk"]
        default = forecast(player, game, rows, weights, None, n=64)
        disabled = forecast(player, game, rows, weights, None, n=64,
                            joint_config={"enabled": False})
        self.assertEqual(default["_draws"], disabled["_draws"])
        self.assertFalse(default["jointSimulator"]["appliedToProjection"])
        self.assertFalse(default["jointSimulator"]["defaultEnabled"])
        self.assertEqual(default["jointSimulator"]["version"], joint.JOINT_VERSION)
        self.assertEqual(default["jointSimulator"]["reason"], "OPTIONAL_CANDIDATE_NOT_ACTIVE")
        cal = {"boxScoreCountStats": box_stats, "countStats": []}
        count_only = forecast(player, game, rows, weights, None, n=64,
                              calibration={"boxScoreCountStats": box_stats,
                                           "countStats": box_stats})
        self.assertFalse(count_only["jointSimulator"]["appliedToProjection"])
        joint_row = forecast(player, game, rows, weights, None, n=64,
                             calibration=cal,
                             joint_config={"enabled": True, "mode": "joint",
                                           "countStats": box_stats})
        self.assertTrue(joint_row["jointSimulator"]["appliedToProjection"])
        self.assertEqual(joint_row["jointSimulator"]["mode"], "joint")
        self.assertEqual(joint_row["jointSimulator"]["countStats"], box_stats)
        self.assertEqual(joint_row["jointSimulator"]["reason"], "JOINT_RANK_REORDER_APPLIED")
        self.assertIn("JOINT_RANK_REORDER_APPLIED", joint_row["reasonCodes"])
        blend_row = forecast(player, game, rows, weights, None, n=64,
                             calibration=cal,
                             joint_config={"enabled": True, "mode": "blend",
                                           "blendWeight": .5, "countStats": box_stats})
        self.assertTrue(blend_row["jointSimulator"]["appliedToProjection"])
        self.assertEqual(blend_row["jointSimulator"]["mode"], "blend")
        self.assertEqual(blend_row["jointSimulator"]["blendWeight"], .5)
        self.assertEqual(blend_row["jointSimulator"]["reason"], "JOINT_CURRENT_BLEND_APPLIED")
        empirical = forecast(player, game, rows, weights, None, n=64,
                             calibration={"historicalWeight": 1.0,
                                          "boxScoreCountStats": box_stats},
                             joint_config={"enabled": True, "mode": "joint",
                                           "countStats": box_stats})
        self.assertFalse(empirical["jointSimulator"]["appliedToProjection"])
        self.assertEqual(empirical["jointSimulator"]["reason"], "JOINT_EMPIRICAL_ONLY")
        # Every draw is scored with model.score, including stacked bonuses.
        high = {
            "min": 40.0, "fgm": 18, "fga": 25, "fg3m": 3, "fg3a": 7, "ftm": 6, "fta": 7,
            "oreb": 5, "dreb": 16, "reb": 21, "ast": 16, "stl": 2, "blk": 1,
            "tov": 2, "pf": 2, "pts": 2 * (18 - 3) + 3 * 3 + 6,
        }
        from unittest.mock import patch
        with patch.object(joint, "rank_reorder_lines",
                          side_effect=lambda lines, profile, rng, channels=joint.CHANNELS:
                          [dict(high) for _ in lines]):
            bonus_row = forecast(player, game, rows, weights, None, n=12, calibration=cal,
                                 joint_config={"enabled": True, "mode": "joint",
                                               "countStats": box_stats})
        self.assertTrue(all(value == score(high, weights) for value in bonus_row["_draws"]))


    def test_opportunity_event_derivation_metadata_and_cutoff(self):
        team_games = [
            {"game_id": "g1", "team_id": "DEN", "opp_team_id": "LAL",
             "game_date": date(2026, 12, 1), "poss": 100.0, "stl": 7, "blk": 4,
             "tov": 12, "fga": 88, "fgm": 42, "season": 2027},
            {"game_id": "g1", "team_id": "LAL", "opp_team_id": "DEN",
             "game_date": date(2026, 12, 1), "poss": 100.0, "stl": 6, "blk": 3,
             "tov": 11, "fga": 86, "fgm": 40, "season": 2027},
            {"game_id": "g2", "team_id": "DEN", "opp_team_id": "LAL",
             "game_date": date(2026, 12, 5), "poss": 100.0, "stl": 5, "blk": 2,
             "tov": 10, "fga": 84, "fgm": 39, "season": 2027},
            {"game_id": "g2", "team_id": "LAL", "opp_team_id": "DEN",
             "game_date": date(2026, 12, 5), "poss": 100.0, "stl": 4, "blk": 2,
             "tov": 9, "fga": 82, "fgm": 38, "season": 2027},
        ]
        events = [
            {"game_id": "g1", "team_id": "DEN", "action_type": "turnover",
             "sub_type": "Bad Pass", "description": "Den Bad Pass Turnover"},
            {"game_id": "g1", "team_id": "LAL", "action_type": "",
             "sub_type": None, "description": "Laker STEAL (1 STL)"},
            {"game_id": "g1", "team_id": "DEN", "action_type": "turnover",
             "sub_type": "Traveling", "description": "Den Traveling Turnover"},
            {"game_id": "g1", "team_id": "DEN", "action_type": "turnover",
             "sub_type": "Out of Bounds - Bad Pass Turnover",
             "description": "Den Out of Bounds Bad Pass Turnover"},
            {"game_id": "g1", "team_id": "DEN", "action_type": "turnover",
             "sub_type": "Shot Clock Turnover", "description": "Den Shot Clock"},
            {"game_id": "g1", "team_id": "LAL", "action_type": "turnover",
             "sub_type": "Lost Ball", "description": "Laker Lost Ball"},
            {"game_id": "g1", "team_id": "DEN", "action_type": "",
             "sub_type": None, "description": "Denver BLOCK (1 BLK)"},
            {"game_id": "g1", "team_id": "DEN", "action_type": "made shot",
             "sub_type": None, "is_field_goal": True, "shot_result": "made",
             "shot_distance": 4.0, "description": "Den Layup"},
            {"game_id": "g1", "team_id": "DEN", "action_type": "missed shot",
             "sub_type": None, "is_field_goal": True, "shot_result": "missed",
             "shot_distance": 0.0, "description": "Den Miss"},
            {"game_id": "g1", "team_id": "DEN", "action_type": "made shot",
             "sub_type": None, "is_field_goal": True, "shot_result": "made",
             "shot_distance": 5.0, "description": "Den Long Two"},
            {"game_id": "g1", "team_id": "LAL", "action_type": "made shot",
             "sub_type": None, "is_field_goal": True, "shot_result": "made",
             "shot_distance": 2.0, "description": "Laker Layup"},
            {"game_id": "g1", "team_id": "LAL", "action_type": "made shot",
             "sub_type": None, "is_field_goal": True, "shot_result": "made",
             "shot_distance": None, "description": "Laker Unknown"},
            {"game_id": "g2", "team_id": "DEN", "action_type": "turnover",
             "sub_type": "Bad Pass", "description": "Future Bad Pass"},
        ]
        computed = "2026-12-20T01:02:03+00:00"
        features, evidence = opportunities.derive_event_features(
            events, team_games, cutoff="2026-12-03", computed_at=computed,
            return_evidence=True)
        self.assertEqual(len(features), 2)
        den = next(f for f in features if f["team"] == "DEN")
        self.assertEqual(den["featureVersion"], opportunities.FEATURE_VERSION)
        self.assertEqual(den["source"], opportunities.SOURCE)
        self.assertEqual(den["observedDate"], "2026-12-01")
        self.assertEqual(den["availableFrom"], "2026-12-02T12:00:00+00:00")
        self.assertEqual(den["computedAt"], computed)
        self.assertEqual(den["liveBallTurnoversCommitted"], 1)
        self.assertEqual(den["deadBallTurnoversCommitted"], 3)
        self.assertEqual(den["stealsCredited"], 0)
        self.assertEqual(den["blocksCredited"], 1)
        lal = next(f for f in features if f["team"] == "LAL")
        self.assertEqual(lal["stealsCredited"], 1)
        self.assertEqual(lal["blocksCredited"], 0)
        self.assertEqual(lal["liveBallTurnoversCommitted"], 1)
        self.assertEqual(lal["deadBallTurnoversCommitted"], 0)
        self.assertEqual(den["nearRimFga"], 2)
        self.assertEqual(den["nearRimFgm"], 1)
        self.assertEqual(den["opponentLiveBallTurnovers"], 1)
        self.assertEqual(den["opponentNearRimFga"], 1)
        self.assertEqual(den["liveBallTurnoversCommittedPer100"], 1.0)
        self.assertEqual(den["nearRimFgaPer100"], 2.0)
        self.assertEqual(den["opponentLiveBallTurnoversPer100"], 1.0)
        self.assertEqual(den["opponentNearRimFgaPer100"], 1.0)
        self.assertEqual(evidence["rawEventRows"], len(events))
        self.assertEqual(evidence["liveBallTurnovers"], 2)
        self.assertEqual(evidence["deadBallTurnovers"], 3)
        self.assertEqual(evidence["explicitStealCredits"], 1)
        self.assertEqual(evidence["explicitBlockCredits"], 1)
        self.assertEqual(evidence["nearRimFieldGoals"], 3)
        self.assertEqual(evidence["fieldGoalsMissingShotDistance"], 1)
        self.assertEqual(evidence["dateMax"], "2026-12-01")
        self.assertEqual(opportunities.classify_turnover("Bad Pass"), "live_ball")
        self.assertEqual(opportunities.classify_turnover("Lost Ball"), "live_ball")
        self.assertEqual(opportunities.classify_turnover(
            "Out of Bounds - Bad Pass Turnover"), "dead_ball")
        self.assertEqual(opportunities.classify_turnover("Nope", paired_steal=True), "live_ball")
        self.assertIsNone(opportunities.classify_turnover(None))


    def test_opportunity_storage_version_metadata_and_point_in_time_filtering(self):
        def feature(game, team, opponent, day, live, near):
            return {
                "featureVersion": opportunities.FEATURE_VERSION,
                "source": opportunities.SOURCE, "game": game, "team": team,
                "opponent": opponent, "date": day, "observedDate": day,
                "availableFrom": opportunities.availability_timestamp(day),
                "computedAt": "2026-12-20T00:00:00+00:00",
                "liveBallTurnoversCommitted": 8, "deadBallTurnoversCommitted": 2,
                "nearRimFga": 20, "nearRimFgm": 10,
                "liveBallTurnoversCommittedPer100": live, "nearRimFgaPer100": near,
                "opponentLiveBallTurnoversPer100": live,
                "opponentNearRimFgaPer100": near,
                "stealsCredited": 8, "blocksCredited": 3,
            }
        first = feature("g1", "LAL", "DEN", "2026-12-01", 10.0, 20.0)
        second = feature("g2", "LAL", "DEN", "2026-12-10", 30.0, 40.0)
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "opp.db")
            try:
                opportunities.store_features(db, [first, second])
                metadata = opportunities.store_feature_metadata(
                    db, 2027, {"rawEventRows": 10}, computed_at="2026-12-20T00:00:00+00:00")
                self.assertEqual(metadata["featureVersion"], opportunities.FEATURE_VERSION)
                self.assertEqual(opportunities.store_features(db, [first], replace=False), 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM opportunity_features").fetchone()[0], 2)
                row = db.execute(
                    "SELECT feature_version, available_from, source, computed_at "
                    "FROM opportunity_features WHERE game='g1'").fetchone()
                self.assertEqual(row[0], opportunities.FEATURE_VERSION)
                self.assertEqual(row[1], "2026-12-02T12:00:00+00:00")
                self.assertEqual(row[2], opportunities.SOURCE)
                self.assertEqual(row[3], "2026-12-20T00:00:00+00:00")
                self.assertEqual(opportunities.load_features(
                    db, as_of="2026-12-02T11:59:59+00:00"), [])
                self.assertEqual([f["game"] for f in opportunities.load_features(
                    db, as_of="2026-12-02T12:00:00+00:00")], ["g1"])
                self.assertEqual([f["game"] for f in opportunities.load_features(
                    db, as_of="2026-12-11T12:00:00+00:00")], ["g1", "g2"])
                self.assertEqual(opportunities.load_features(db, version="other"), [])
                self.assertEqual(opportunities.load_features(
                    db, as_of="2026-12-02T12:00:00+00:00", team="DEN"), [])
                stored_meta = unpack(db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (f"opportunity_features:{opportunities.FEATURE_VERSION}:2027",)).fetchone()[0])
                self.assertEqual(stored_meta["source"], opportunities.SOURCE)
            finally:
                db.close()
        rolling = opportunities.rolling_team_rates(
            [first, second], "LAL", as_of="2026-12-02T12:00:00+00:00", window=15)
        self.assertEqual(rolling["games"], 1)
        self.assertEqual(rolling["liveBallTurnoversCommittedPer100"], 10.0)
        self.assertEqual(rolling["through"], "2026-12-01")
        wrapped = opportunities.rolling_team_rates(
            [first, second], "LAL", as_of="2026-12-11T12:00:00+00:00", window=15)
        self.assertEqual(wrapped["games"], 2)
        self.assertEqual(wrapped["liveBallTurnoversCommittedPer100"], 20.0)
        self.assertEqual(rolling["availableFromMax"], "2026-12-02T12:00:00+00:00")
        self.assertEqual(opportunities.available_features(
            [first, second], as_of="2026-12-02T12:00:00+00:00"), [first])


    def test_opportunity_forecast_ignores_future_features_and_observations(self):
        def feature(game, team, opponent, day, live, near):
            return {
                "featureVersion": opportunities.FEATURE_VERSION,
                "source": opportunities.SOURCE, "game": game, "team": team,
                "opponent": opponent, "date": day, "observedDate": day,
                "availableFrom": opportunities.availability_timestamp(day),
                "computedAt": "2026-12-20T00:00:00+00:00",
                "liveBallTurnoversCommittedPer100": live, "nearRimFgaPer100": near,
                "opponentLiveBallTurnoversPer100": live,
                "opponentNearRimFgaPer100": near,
                "liveBallTurnoversCommitted": 8, "nearRimFga": 20,
            }
        features = []
        for index, day in enumerate(("2026-11-20", "2026-11-22", "2026-11-24",
                                     "2026-11-26", "2026-11-28")):
            features.append(feature(f"g{index}", "DEN", "LAL", day, 10.0 + index, 20.0 + index))
            features.append(feature(f"g{index}", "LAL", "DEN", day, 12.0 + index, 24.0 + index))
        features.extend([
            feature("future", "DEN", "LAL", "2026-12-10", 99.0, 99.0),
            feature("future", "LAL", "DEN", "2026-12-10", 99.0, 99.0),
        ])
        def row(game, day, stl, blk):
            return {"game": game, "date": day, "player": "p1", "team": "DEN",
                    "opponent": "LAL", "min": 32.0, "starter": True,
                    "stl": stl, "blk": blk}
        histories = {"p1": [
            row("g0", "2026-11-20", 0, 1), row("g1", "2026-11-22", 1, 0),
            row("g2", "2026-11-24", 2, 1), row("g3", "2026-11-26", 1, 0),
            row("g4", "2026-11-28", 0, 2), row("future", "2026-12-25", 9, 9),
        ]}
        observations = opportunities.build_observations(histories, features)
        target_obs = opportunities.filter_observations(
            observations["stl"], as_of="2026-12-05T00:00:00+00:00", before_date="2026-12-05")
        self.assertEqual([o["game"] for o in target_obs], ["g3", "g4"])
        future_obs = opportunities.filter_observations(
            observations["stl"], as_of="2026-12-26T00:00:00+00:00",
            before_date="2026-12-26")
        self.assertEqual([o["game"] for o in future_obs], ["g3", "g4", "future"])
        full = opportunities.forecast_rare_event(
            observations["stl"], features, player="p1", opponent="LAL", stat="stl",
            role="starter_heavy", minutes_draws=[32.0, 30.0, 34.0],
            origin="2026-12-05T00:00:00+00:00", before_date="2026-12-05", seed=5)
        truncated_features = [f for f in features
                              if f["availableFrom"] <= "2026-12-05T00:00:00+00:00"]
        truncated_obs = opportunities.filter_observations(
            observations["stl"], as_of="2026-12-05T00:00:00+00:00",
            before_date="2026-12-05")
        truncated = opportunities.forecast_rare_event(
            truncated_obs, truncated_features, player="p1", opponent="LAL", stat="stl",
            role="starter_heavy", minutes_draws=[32.0, 30.0, 34.0],
            origin="2026-12-05T00:00:00+00:00", before_date="2026-12-05", seed=5)
        self.assertEqual(full["baseline"]["draws"].tolist(), truncated["baseline"]["draws"].tolist())
        self.assertEqual(full["opportunity"]["draws"].tolist(),
                         truncated["opportunity"]["draws"].tolist())
        self.assertEqual(full["rollingOpportunity"]["ratePer100"],
                         truncated["rollingOpportunity"]["ratePer100"])
        self.assertEqual(full["rollingOpportunity"]["through"], "2026-11-28")
        self.assertEqual(full["rollingOpportunity"]["games"], 5)


    def test_rare_event_metrics_calibration_and_role_pooling(self):
        metrics = opportunities.rare_event_metrics([0, 1, 1, 2], 1)
        self.assertEqual(metrics["pAtLeastOne"], .75)
        self.assertEqual(metrics["pAtLeastTwo"], .25)
        self.assertAlmostEqual(metrics["brierAtLeastOne"], .0625)
        self.assertAlmostEqual(metrics["brierAtLeastTwo"], .0625)
        self.assertAlmostEqual(metrics["logScoreAtLeastOne"], -math.log(.75))
        self.assertAlmostEqual(metrics["logScoreAtLeastTwo"], -math.log(.75))
        scores = opportunities.probability_scores([.5, .8], [0, 1])
        self.assertEqual(scores["n"], 2)
        self.assertAlmostEqual(scores["brier"], .145)
        self.assertAlmostEqual(scores["logScore"], (-math.log(.5) - math.log(.8)) / 2)
        table = opportunities.calibration_table([.1, .2, .9], [0, 1, 1], bins=5)
        self.assertEqual(table["n"], 3)
        self.assertAlmostEqual(table["meanPredicted"], .4)
        self.assertAlmostEqual(table["observedRate"], 2 / 3)
        self.assertAlmostEqual(table["calibrationInTheLarge"], .4 - 2 / 3)
        self.assertEqual(sum(row["n"] for row in table["bins"]), 3)
        observations = [
            {"player": "p1", "roleBucket": "starter_heavy", "minutes": 36.0,
             "exposure": 6.0, "event": 2},
            {"player": "p2", "roleBucket": "starter_heavy", "minutes": 36.0,
             "exposure": 6.0, "event": 3},
            {"player": "p3", "roleBucket": "starter_heavy", "minutes": 30.0,
             "exposure": 4.0, "event": 1},
            {"player": "p4", "roleBucket": "bench_limited", "minutes": 10.0,
             "exposure": 1.0, "event": 0},
        ]
        pooled = opportunities.posterior_rate(
            observations, "p1", "starter_heavy", "stl", basis="opportunity")
        # Cohort excludes p1 and uses role peers p2+p3: events 4 exposure 10.
        expected_cohort = ((4 + 40 * .10) / (10 + 40))
        self.assertAlmostEqual(pooled["cohortRate"], expected_cohort)
        self.assertEqual(pooled["cohortObservations"], 2)
        self.assertAlmostEqual(pooled["shape"], 2 + opportunities.PRIOR_SHAPE)
        baseline = opportunities.posterior_rate(
            observations, "p1", "starter_heavy", "stl", basis="minutes")
        self.assertEqual(baseline["playerExposure"], 36.0 / 48.0)
        self.assertAlmostEqual(baseline["cohortRate"],
                               ((4 + 4.0 * .9) / ((36 + 30) / 48.0 + 4.0)))
        with self.assertRaises(ValueError):
            opportunities.opportunity_draws(1, 1, [-1], np.random.default_rng(1))
        with self.assertRaises(ValueError):
            opportunities.posterior_rate(observations, "p1", "starter_heavy", "stl",
                                         basis="unknown")


    def test_opportunity_validation_paired_sample_metrics(self):
        features = []
        histories = defaultdict(list)
        base_day = date(2026, 11, 1)
        for index in range(16):
            day = (base_day + timedelta(days=index * 2)).isoformat()
            game = f"og{index}"
            for team, opponent in (("DEN", "LAL"), ("LAL", "DEN")):
                features.append({
                    "featureVersion": opportunities.FEATURE_VERSION,
                    "source": opportunities.SOURCE, "game": game, "team": team,
                    "opponent": opponent, "date": day, "observedDate": day,
                    "availableFrom": opportunities.availability_timestamp(day),
                    "computedAt": "2026-12-20T00:00:00+00:00",
                    "liveBallTurnoversCommittedPer100": 10.0 if team == "DEN" else 11.0,
                    "nearRimFgaPer100": 25.0, "opponentLiveBallTurnoversPer100": 10.0,
                    "opponentNearRimFgaPer100": 25.0,
                    "liveBallTurnoversCommitted": 8, "nearRimFga": 20,
                    "season": 2027,
                })
            for p in range(4):
                histories[f"p{p}"].append({
                    "game": game, "date": day, "player": f"p{p}",
                    "team": "DEN" if p % 2 == 0 else "LAL",
                    "opponent": "LAL" if p % 2 == 0 else "DEN",
                    "min": 30.0 + p, "starter": p < 2,
                    "status": "played",
                    "known_from": (
                        date.fromisoformat(day) + timedelta(days=1)
                    ).isoformat() + "T12:00:00+00:00",
                    "stl": (index + p) % 3, "blk": (index + 2 * p) % 2,
                })
        report = evaluate_rare_events(
            dict(histories), features, start="2026-11-20", end="2026-12-05",
            max_cases=20, draws=40, min_prior_games=4, min_opponent_games=2,
            lookback_days=180)
        self.assertEqual(report["featureVersion"], opportunities.FEATURE_VERSION)
        self.assertGreater(report["sample"]["casesByStat"]["stl"], 0)
        for stat in ("stl", "blk"):
            block = report["stats"][stat]
            self.assertEqual(block["n"], report["sample"]["casesByStat"][stat])
            for arm in ("baseline", "opportunity"):
                self.assertIn("brierAtLeastOne", block[arm])
                self.assertIn("brierAtLeastTwo", block[arm])
                self.assertIn("logScoreAtLeastOne", block[arm])
                self.assertIn("logScoreAtLeastTwo", block[arm])
                self.assertEqual(block[arm]["calibrationAtLeastOne"]["n"], block["n"])
            self.assertIn("brierAtLeastOne",
                          block["pairedDifferenceOpportunityMinusBaseline"])
        self.assertFalse(report["supportInspection"]["unavailableFeatureGroups"]
                         ["reboundChances"]["available"])
        self.assertFalse(report["supportInspection"]["unavailableFeatureGroups"]
                         ["potentialAssists"]["available"])


    def test_joint_validation_strict_metrics_helpers(self):
        from . import joint_validation
        metrics = joint_validation._case_metrics([22.0, 23.0], 22.0, (22.0,), 22.0)
        self.assertEqual(metrics["referenceStrictBeatBrier"], .25)
        wide = joint_validation._case_metrics([20.0, 21.0, 22.0, 23.0, 24.0], 22.0, (22.0,), 22.0)
        self.assertEqual(wide["coverage50"], 1.0)
        self.assertEqual(wide["coverage80"], 1.0)
        thresholds, meta = joint_validation._frozen_thresholds(
            {"p": [game_row("2026-11-01", pts=10), game_row("2026-11-02", pts=30)]},
            {"pts": 1}, "2026-12-01", 22.0, (0.50, 0.75, 0.85, 0.90))
        self.assertEqual(thresholds[-1], 22.0)
        self.assertIn(22.0, thresholds)
        self.assertEqual(meta["trainingGames"], 2)


class JointChannelSelectionTest(unittest.TestCase):
    def _valid_lines(self, n=24):
        rows = []
        for i in range(n):
            fgm = 4 + i % 6
            fg3m = min(fgm, 1 + i % 3)
            fta = 2 + i % 5
            ftm = min(fta, 1 + i % 4)
            oreb = i % 4
            dreb = 2 + i % 5
            rows.append({
                "min": float(18 + (i * 7) % 22),
                "fgm": fgm, "fga": fgm + 3 + i % 4,
                "fg3m": fg3m, "fg3a": fg3m + 1 + i % 2,
                "ftm": ftm, "fta": fta,
                "oreb": oreb, "dreb": dreb, "reb": oreb + dreb,
                "ast": i % 7, "stl": i % 3, "blk": i % 2,
                "tov": 1 + i % 3, "pf": 2, "tf": 0, "ff": 0,
                "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
            })
        return rows

    def _profile(self, rows):
        weights = np.linspace(2.0, 1.0, len(rows))
        return {"rows": rows, "weights": weights / weights.sum()}

    def _synthetic_forecast_inputs(self):
        donor = JointAndOpportunityTest()
        rows = donor._synthetic_quarter_rows()
        game = {"id": "target", "week": 9, "date": "2026-02-01", "home": "DEN",
                "away": "LAL", "tipoff": "2026-02-01T00:00:00Z"}
        player = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
        weights = {"pts": .5, "reb": 1, "ast": .75, "stl": 1.5, "blk": 1.5,
                   "to": -.5, "dd": 1.25, "td": 2.5, "bonus_pt_40p": 2.5,
                   "bonus_pt_50p": 5.0, "bonus_ast_15p": 3.0, "bonus_reb_20p": 3.0}
        box_stats = ["oreb", "dreb", "ast", "stl", "blk"]
        calibration = {"boxScoreCountStats": box_stats, "countStats": []}
        return player, game, rows, weights, box_stats, calibration

    def test_point_assists_channels_reproduce_and_unselected_components_stay_unchanged(self):
        base = self._valid_lines(24)
        original = copy.deepcopy(base)
        profile = self._profile(list(reversed(base)))
        reordered = joint.rank_reorder_lines(base, profile, seed=7, channels=("pts", "ast"))
        self.assertEqual(len(reordered), len(base))
        self.assertEqual(base, original)
        for line in reordered:
            joint.validate_line(line)
        for field in ("pts", "ast"):
            self.assertEqual(sorted(row[field] for row in base),
                             sorted(row[field] for row in reordered), field)
        self.assertEqual(
            sorted(tuple(row[field] for field in joint.SHOOTING_FIELDS) for row in base),
            sorted(tuple(row[field] for field in joint.SHOOTING_FIELDS) for row in reordered))
        for before, after in zip(base, reordered):
            for field in ("min", "oreb", "dreb", "reb", "stl", "blk"):
                self.assertEqual(before[field], after[field], field)
            self.assertEqual(after["pts"], 2 * (after["fgm"] - after["fg3m"])
                             + 3 * after["fg3m"] + after["ftm"])
            self.assertEqual(after["reb"], after["oreb"] + after["dreb"])
        self.assertEqual(reordered, joint.rank_reorder_lines(
            base, profile, seed=7, channels=("pts", "ast")))

        # Donor history may omit raw total points/rebounds when the underlying
        # shooting or offensive/defensive split is present.
        fallback_rows = [{key: value for key, value in row.items()
                          if key not in {"pts", "reb"}} for row in base]
        fallback_donor = {"rows": fallback_rows, "weights": profile["weights"]}
        fallback = joint.rank_reorder_lines(base, fallback_donor, seed=7)
        for field in ("min", "pts", "reb", "ast", "stl", "blk"):
            self.assertEqual(sorted(row[field] for row in base),
                             sorted(row[field] for row in fallback), field)
        for line in fallback:
            joint.validate_line(line)

        # Omitting rebounds and minutes leaves both blocks untouched per draw.
        no_reb_min = joint.rank_reorder_lines(
            base, profile, seed=7, channels=("pts", "ast", "stl", "blk"))
        for field in ("pts", "ast", "stl", "blk"):
            self.assertEqual(sorted(row[field] for row in base),
                             sorted(row[field] for row in no_reb_min), field)
        for before, after in zip(base, no_reb_min):
            joint.validate_line(after)
            for field in ("min", "oreb", "dreb", "reb"):
                self.assertEqual(before[field], after[field], field)

        minutes_only = joint.rank_reorder_lines(base, profile, seed=7, channels=("min",))
        self.assertEqual(sorted(row["min"] for row in base),
                         sorted(row["min"] for row in minutes_only))
        for before, after in zip(base, minutes_only):
            joint.validate_line(after)
            for field in ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                          "oreb", "dreb", "reb", "ast", "stl", "blk"):
                self.assertEqual(before[field], after[field], field)

        # The default remains the full channel set including minutes.
        full = joint.rank_reorder_lines(base, profile, seed=7)
        self.assertEqual(full, joint.rank_reorder_lines(
            base, profile, seed=7, channels=joint.REORDER_CHANNELS))
        for field in ("min", "pts", "ast", "stl", "blk", "reb"):
            self.assertEqual(sorted(row[field] for row in base),
                             sorted(row[field] for row in full), field)
        self.assertEqual(
            sorted(tuple(row[field] for field in joint.SHOOTING_FIELDS) for row in base),
            sorted(tuple(row[field] for field in joint.SHOOTING_FIELDS) for row in full))
        self.assertEqual(
            sorted((row["oreb"], row["dreb"]) for row in base),
            sorted((row["oreb"], row["dreb"]) for row in full))
        for line in full:
            joint.validate_line(line)

        # Every reordered line keeps score and stacking-bonus identities valid.
        scoring = {"pts": 1, "reb": 1, "ast": 1, "dd": 1.25, "td": 2.5,
                   "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0,
                   "bonus_ast_15p": 3.0, "bonus_reb_20p": 3.0}
        high = dict(base[0], min=42.0, pts=50, fgm=18, fga=27, fg3m=4,
                    fg3a=8, ftm=10, fta=11, oreb=4, dreb=17, reb=21, ast=16)
        high["pts"] = 2 * (high["fgm"] - high["fg3m"]) + 3 * high["fg3m"] + high["ftm"]
        high_set = list(base[:-1]) + [high]
        scored = joint.rank_reorder_lines(high_set, self._profile(high_set), seed=5)
        for line in scored:
            joint.validate_line(line)
            doubles = sum(line[key] >= 10 for key in ("pts", "reb", "ast", "stl", "blk"))
            expected = (line["pts"] + line["reb"] + line["ast"]
                        + 1.25 * int(doubles >= 2) + 2.5 * int(doubles >= 3)
                        + 2.5 * int(line["pts"] >= 40) + 5.0 * int(line["pts"] >= 50)
                        + 3.0 * int(line["ast"] >= 15) + 3.0 * int(line["reb"] >= 20))
            self.assertEqual(score(line, scoring), expected)
        self.assertGreaterEqual(max(line["pts"] for line in scored), 50)
        self.assertGreaterEqual(max(line["ast"] for line in scored), 16)
        self.assertGreaterEqual(max(line["reb"] for line in scored), 21)

        # Real structured quarter draws omit the total rebound field; subset
        # reordering adds the reconciled total and leaves omitted blocks alone.
        player, game, rows, weights, box_stats, calibration = self._synthetic_forecast_inputs()
        forecast_profile = make_profile(rows, "DEN", date(2026, 2, 1))
        real_draws = structured_lines(forecast_profile, 16, np.random.default_rng(5), True,
                                      None, tuple(box_stats), None)
        self.assertNotIn("reb", real_draws[0])
        real_subset = joint.rank_reorder_lines(real_draws, forecast_profile, seed=3,
                                               channels=("pts", "ast"))
        self.assertEqual(len(real_subset), len(real_draws))
        for field in ("pts", "ast"):
            self.assertEqual(sorted(row[field] for row in real_draws),
                             sorted(row[field] for row in real_subset), field)
        for before, after in zip(real_draws, real_subset):
            joint.validate_line(after)
            self.assertEqual(after["reb"], after["oreb"] + after["dreb"])
            for field in ("min", "oreb", "dreb", "stl", "blk"):
                self.assertEqual(before[field], after[field], field)

    def test_channel_and_donor_validation_happens_before_sampling(self):
        base = self._valid_lines(8)
        profile = self._profile(base)
        for channels, kwargs in [
            ((), {}), ([], {}), (("pts", "pts"), {}), (("unknown",), {}),
            ("pts", {}), ((1,), {}), (None, {}), (("min",), {"reorder_minutes": False}),
        ]:
            rng = np.random.default_rng(19)
            state = rng.bit_generator.state
            with self.assertRaises(joint.JointConfigError):
                joint.rank_reorder_lines(base, profile, rng=rng, channels=channels, **kwargs)
            self.assertEqual(rng.bit_generator.state, state, channels)
        with self.assertRaises(joint.JointConfigError):
            joint.rank_reorder_lines(base, profile, seed=1, channels=("pts",),
                                     reorder_minutes="yes")
        invalid_line = dict(base[0], pts=base[0]["pts"] + 1)
        rng = np.random.default_rng(29)
        state = rng.bit_generator.state
        with self.assertRaises(ValueError):
            joint.rank_reorder_lines([invalid_line, *base[1:]], profile, rng=rng,
                                     channels=("pts", "ast"))
        self.assertEqual(rng.bit_generator.state, state)
        # Explicit minutes flag can add or remove the optional minutes channel.
        added = joint.rank_reorder_lines(base, profile, seed=1, channels=("pts", "ast"),
                                         reorder_minutes=True)
        self.assertEqual(sorted(row["min"] for row in base),
                         sorted(row["min"] for row in added))
        removed = joint.rank_reorder_lines(base, profile, seed=1,
                                           channels=("pts", "min", "ast"),
                                           reorder_minutes=False)
        for before, after in zip(base, removed):
            self.assertEqual(before["min"], after["min"])
        for bad_profile in [
            {"rows": [], "weights": []},
            {"rows": base, "weights": [1.0]},
            {"rows": base, "weights": [-1.0] * len(base)},
            {"rows": base, "weights": [np.nan] * len(base)},
            {"rows": base, "weights": [np.inf] * len(base)},
            {"rows": base, "weights": [[1.0] * len(base)]},
            {"rows": base, "weights": [0.0] * len(base)},
            {"rows": [{k: v for k, v in row.items() if k != "ast"} for row in base],
             "weights": np.ones(len(base)) / len(base)},
            {"rows": [{**base[0], "ast": -1}, *base[1:]],
             "weights": np.ones(len(base)) / len(base)},
            {"rows": [{**base[0], "ast": 1.5}, *base[1:]],
             "weights": np.ones(len(base)) / len(base)},
            {"rows": "not-a-row-sequence", "weights": []},
            None,
        ]:
            rng = np.random.default_rng(23)
            state = rng.bit_generator.state
            with self.assertRaises(joint.JointDonorError):
                joint.rank_reorder_lines(base, bad_profile, rng=rng, channels=("pts", "ast"))
            self.assertEqual(rng.bit_generator.state, state)
        # Donor validation only requires the selected channel fields.
        without_blocks = [{key: value for key, value in row.items()
                           if key not in {"stl", "blk"}} for row in base]
        partial_profile = {"rows": without_blocks, "weights": np.ones(len(base)) / len(base)}
        partial = joint.rank_reorder_lines(base, partial_profile, seed=2, channels=("pts", "ast"))
        for field in ("pts", "ast"):
            self.assertEqual(sorted(row[field] for row in base),
                             sorted(row[field] for row in partial), field)
        ast_only = {"rows": [{"ast": row["ast"]} for row in base],
                    "weights": np.ones(len(base)) / len(base)}
        ast_reordered = joint.rank_reorder_lines(base, ast_only, seed=2, channels=("ast",))
        self.assertEqual(sorted(row["ast"] for row in base),
                         sorted(row["ast"] for row in ast_reordered))
        uniform = joint.rank_reorder_lines(
            base, {"rows": base, "weights": np.ones(len(base))},
            seed=2, channels=("pts", "ast"))
        huge_weights = joint.rank_reorder_lines(
            base, {"rows": base, "weights": [1e308] * len(base)},
            seed=2, channels=("pts", "ast"))
        self.assertEqual(uniform, huge_weights)
        for bad_weight in (-0.1, 1.1, float("nan"), float("inf"), None, "bad", 10**400):
            with self.assertRaises(ValueError):
                joint.blend_lines(base, base, bad_weight)
            with self.assertRaises(ValueError):
                joint.blend_count(8, bad_weight)
        with self.assertRaises(ValueError):
            joint.blend_lines(base, base[:-1], .5)
        self.assertEqual(joint.blend_count(10, .5), 5)
        self.assertEqual(joint.blend_count(1, .5), 0)
        self.assertEqual(joint.blend_count(0, .5), 0)
        # Full-line validation rejects missing identities, non-integers and
        # non-finite values.
        bad_line = dict(base[0])
        bad_line.pop("reb")
        with self.assertRaises(ValueError):
            joint.validate_line(bad_line)
        bad_line = dict(base[0])
        bad_line.pop("pts")
        with self.assertRaises(ValueError):
            joint.validate_line(bad_line)
        bad_line = dict(base[0], reb=base[0]["reb"] + .5)
        with self.assertRaises(ValueError):
            joint.validate_line(bad_line)
        bad_line = dict(base[0], min=float("nan"))
        with self.assertRaises(ValueError):
            joint.validate_line(bad_line)

    def test_forecast_rejects_invalid_channel_config_before_sampling_and_falls_back_cleanly(self):
        player, game, rows, weights, box_stats, calibration = self._synthetic_forecast_inputs()
        invalid_configs = [
            {"enabled": True, "mode": "joint", "channels": [], "countStats": box_stats},
            {"enabled": True, "mode": "joint", "channels": ["pts", "pts"],
             "countStats": box_stats},
            {"enabled": True, "mode": "joint", "channels": ["bogus"],
             "countStats": box_stats},
            {"enabled": True, "mode": "joint", "channels": ["pts"], "blendWeight": .5,
             "countStats": box_stats},
            {"enabled": True, "mode": "joint", "channels": ["pts"],
             "reorderMinutes": "yes", "countStats": box_stats},
            {"enabled": True, "mode": "joint", "channels": ["pts"],
             "reorderMinutes": 1, "countStats": box_stats},
            {"enabled": True, "mode": "joint", "channels": ["min"],
             "reorderMinutes": False, "countStats": box_stats},
            {"enabled": True, "mode": "joint", "channels": "pts",
             "countStats": box_stats},
            {"enabled": True, "mode": "joint", "channels": [1],
             "countStats": box_stats},
            {"enabled": True, "mode": "bogus", "channels": ["pts"],
             "countStats": box_stats},
            {"enabled": True, "mode": "blend", "blendWeight": True,
             "countStats": box_stats},
            {"enabled": True, "mode": "blend", "blendWeight": float("nan"),
             "countStats": box_stats},
        ]
        for config in invalid_configs:
            with mock.patch("fantasy_projections.model.structured_lines",
                            side_effect=AssertionError("sampled before validation")):
                with self.assertRaises(ValueError):
                    forecast(player, game, rows, weights, None, n=8,
                             calibration=calibration, joint_config=config)
        with mock.patch("fantasy_projections.model.structured_lines",
                        side_effect=AssertionError("sampled before validation")):
            with self.assertRaises(ValueError):
                forecast(player, game, rows, weights, None, n=8,
                         calibration=calibration, joint_config="bogus")

        profile = make_profile(rows, "DEN", date(2026, 2, 1))
        joint_config = {"enabled": True, "mode": "joint", "countStats": box_stats}
        disabled = forecast(player, game, rows, weights, None, n=16, profile=profile,
                            calibration=calibration, joint_config={"enabled": False})
        missing_ast = dict(profile, rows=[
            {key: value for key, value in row.items() if key != "ast"}
            for row in profile["rows"]])
        bad_profiles = (
            dict(profile, rows=[], weights=[]),
            dict(profile, weights=[-1.0] * len(profile["rows"])),
            missing_ast,
        )
        for bad_profile in bad_profiles:
            disabled_bad = forecast(player, game, rows, weights, None, n=16,
                                    profile=bad_profile, calibration=calibration,
                                    joint_config={"enabled": False})
            result = forecast(player, game, rows, weights, None, n=16, profile=bad_profile,
                              calibration=calibration, joint_config=joint_config)
            self.assertFalse(result["jointSimulator"]["appliedToProjection"])
            self.assertEqual(result["jointSimulator"]["reason"],
                             "JOINT_DONOR_HISTORY_UNAVAILABLE")
            self.assertEqual(result["jointSimulator"]["mixtureShare"], 0.0)
            self.assertIn("JOINT_DONOR_HISTORY_UNAVAILABLE", result["reasonCodes"])
            self.assertEqual(result["_draws"], disabled_bad["_draws"])
            self.assertEqual(result["_draws"], disabled["_draws"])
            self.assertEqual(result["projectedFpts"], disabled["projectedFpts"])
            self.assertEqual(json.dumps(result["projectedFpts"], sort_keys=True),
                             json.dumps(disabled_bad["projectedFpts"], sort_keys=True))

        # Unselected donor fields are not required.
        selective = forecast(player, game, rows, weights, None, n=16, profile=missing_ast,
                             calibration=calibration,
                             joint_config={**joint_config, "channels": ["pts", "reb"],
                                           "reorderMinutes": False})
        self.assertTrue(selective["jointSimulator"]["appliedToProjection"])
        self.assertEqual(selective["jointSimulator"]["channels"], ["pts", "reb"])
        self.assertFalse(selective["jointSimulator"]["minutesReordered"])

        # Subset selection and optional minutes are reflected in diagnostics.
        subset = forecast(player, game, rows, weights, None, n=16, profile=profile,
                          calibration=calibration,
                          joint_config={**joint_config, "channels": ["pts", "ast"],
                                        "reorderMinutes": False})
        self.assertTrue(subset["jointSimulator"]["appliedToProjection"])
        self.assertEqual(subset["jointSimulator"]["channels"], ["pts", "ast"])
        self.assertFalse(subset["jointSimulator"]["minutesReordered"])
        with_minutes = forecast(
            player, game, rows, weights, None, n=16, profile=profile,
            calibration=calibration,
            joint_config={**joint_config, "channels": ["pts", "ast"],
                          "reorderMinutes": True})
        self.assertTrue(with_minutes["jointSimulator"]["appliedToProjection"])
        self.assertEqual(with_minutes["jointSimulator"]["channels"],
                         ["min", "pts", "ast"])
        self.assertTrue(with_minutes["jointSimulator"]["minutesReordered"])
        minutes_only = forecast(player, game, rows, weights, None, n=16, profile=profile,
                                calibration=calibration,
                                joint_config={**joint_config, "channels": ["min"]})
        self.assertTrue(minutes_only["jointSimulator"]["appliedToProjection"])
        self.assertTrue(minutes_only["jointSimulator"]["minutesReordered"])
        self.assertEqual(minutes_only["jointSimulator"]["channels"], ["min"])
        true_config = forecast(player, game, rows, weights, None, n=16, profile=profile,
                               calibration=calibration, joint_config=True)
        self.assertTrue(true_config["jointSimulator"]["appliedToProjection"])
        self.assertEqual(true_config["jointSimulator"]["channels"],
                         list(joint.REORDER_CHANNELS))

    def test_joint_edge_cases_ties_zeros_low_minutes_blend_and_diagnostics(self):
        base = self._valid_lines(12)
        profile = self._profile(base)
        # One draw is valid and deterministic.
        single = joint.rank_reorder_lines(base[:1], profile, seed=4, channels=("pts", "ast"))
        self.assertEqual(len(single), 1)
        joint.validate_line(single[0])
        self.assertEqual(single, joint.rank_reorder_lines(
            base[:1], profile, seed=4, channels=("pts", "ast")))

        # Identical donor ranks still preserve marginals and are deterministic.
        identical = [dict(base[0]) for _ in range(6)]
        tied_profile = {"rows": identical, "weights": np.ones(6) / 6}
        tied = joint.rank_reorder_lines(base, tied_profile, seed=11, channels=("reb", "ast"))
        for field in ("reb", "ast"):
            self.assertEqual(sorted(row[field] for row in base),
                             sorted(row[field] for row in tied), field)
        for line in tied:
            joint.validate_line(line)
        self.assertEqual(tied, joint.rank_reorder_lines(
            base, tied_profile, seed=11, channels=("reb", "ast")))

        # Zero steals/blocks, low-minute draws and omitted blocks are handled.
        zero_rows = [dict(row, stl=0, blk=0, min=float(i % 2)) for i, row in enumerate(base)]
        zeroed = joint.rank_reorder_lines(zero_rows, profile, seed=2,
                                          channels=("stl", "blk"))
        for line in zeroed:
            joint.validate_line(line)
            self.assertEqual((line["stl"], line["blk"]), (0, 0))
            self.assertGreaterEqual(line["min"], 0.0)
        self.assertEqual(sorted(row["min"] for row in zero_rows),
                         sorted(row["min"] for row in zeroed))
        low_minutes = [dict(base[i], min=[0.0, 0.5, 1.0, 2.0][i % 4])
                       for i in range(len(base))]
        low_reordered = joint.rank_reorder_lines(
            low_minutes, self._profile(low_minutes), seed=5)
        self.assertEqual(sorted(row["min"] for row in low_minutes),
                         sorted(row["min"] for row in low_reordered))
        for line in low_reordered:
            joint.validate_line(line)
            self.assertGreaterEqual(line["min"], 0.0)
            self.assertGreaterEqual(line["pts"], 0)

        # Whole-line blend weights 0/0.5/1 are deterministic and coherent.
        current = [{"id": f"c{i}"} for i in range(8)]
        candidate = [{"id": f"j{i}"} for i in range(8)]
        self.assertEqual(joint.blend_lines(current, candidate, 0, seed=3), current)
        self.assertEqual(joint.blend_lines(current, candidate, 1, seed=3), candidate)
        half = joint.blend_lines(current, candidate, .5, seed=3)
        self.assertEqual(half, joint.blend_lines(current, candidate, .5, seed=3))
        self.assertEqual(sum(row["id"].startswith("j") for row in half), 4)
        for row in half:
            self.assertTrue(row in current or row in candidate)
        self.assertEqual(joint.blend_lines([current[0]], [candidate[0]], .5, seed=3), [current[0]])
        self.assertEqual(joint.blend_lines([current[0]], [candidate[0]], 1, seed=3), [candidate[0]])

        player, game, rows, weights, box_stats, calibration = self._synthetic_forecast_inputs()
        full_config = {"enabled": True, "mode": "joint", "countStats": box_stats}

        def run(config, n=32, cal=None):
            return forecast(player, game, rows, weights, None, n=n,
                            calibration=cal or calibration, joint_config=config)

        disabled = run({"enabled": False}, cal={"historicalWeight": 0,
                                                "boxScoreCountStats": box_stats})
        full = run(full_config)
        self.assertTrue(full["jointSimulator"]["appliedToProjection"])
        self.assertEqual(full["jointSimulator"]["mode"], "joint")
        self.assertEqual(full["jointSimulator"]["mixtureShare"], 1.0)
        self.assertEqual(full["jointSimulator"]["channels"],
                         list(joint.REORDER_CHANNELS))
        self.assertTrue(full["jointSimulator"]["minutesReordered"])
        self.assertEqual(full["jointSimulator"]["reason"], "JOINT_RANK_REORDER_APPLIED")
        self.assertEqual(full["jointSimulator"]["requestedMode"], "joint")
        self.assertEqual(full["jointSimulator"]["configuredBlendWeight"], 1.0)

        blend = run({"enabled": True, "mode": "blend", "blendWeight": .5,
                     "countStats": box_stats})
        self.assertTrue(blend["jointSimulator"]["appliedToProjection"])
        self.assertEqual(blend["jointSimulator"]["mode"], "blend")
        self.assertEqual(blend["jointSimulator"]["blendWeight"], .5)
        self.assertEqual(blend["jointSimulator"]["mixtureShare"], .5)
        self.assertEqual(blend["jointSimulator"]["reason"], "JOINT_CURRENT_BLEND_APPLIED")

        blend_one = run({"enabled": True, "mode": "blend", "blendWeight": 1,
                         "countStats": box_stats})
        self.assertEqual(blend_one["jointSimulator"]["mode"], "joint")
        self.assertEqual(blend_one["jointSimulator"]["mixtureShare"], 1.0)
        self.assertEqual(blend_one["jointSimulator"]["blendWeight"], None)
        self.assertEqual(blend_one["jointSimulator"]["requestedMode"], "blend")
        self.assertEqual(blend_one["jointSimulator"]["configuredBlendWeight"], 1.0)

        blend_zero = run({"enabled": True, "mode": "blend", "blendWeight": 0,
                          "countStats": box_stats})
        self.assertFalse(blend_zero["jointSimulator"]["appliedToProjection"])
        self.assertEqual(blend_zero["jointSimulator"]["reason"], "JOINT_WEIGHT_ZERO")
        self.assertEqual(blend_zero["jointSimulator"]["mixtureShare"], 0.0)
        self.assertEqual(blend_zero["_draws"], disabled["_draws"])

        empirical = run({"enabled": True, "mode": "joint", "countStats": box_stats},
                        n=32, cal={"historicalWeight": 1.0,
                                   "boxScoreCountStats": box_stats})
        empirical_disabled = run({"enabled": False}, n=32,
                                 cal={"historicalWeight": 1.0,
                                      "boxScoreCountStats": box_stats})
        self.assertFalse(empirical["jointSimulator"]["appliedToProjection"])
        self.assertEqual(empirical["jointSimulator"]["reason"], "JOINT_EMPIRICAL_ONLY")
        self.assertEqual(empirical["jointSimulator"]["mixtureShare"], 0.0)
        self.assertEqual(empirical["_draws"], empirical_disabled["_draws"])

        mixed = run({"enabled": True, "mode": "blend", "blendWeight": .5,
                     "countStats": box_stats}, n=32,
                    cal={"historicalWeight": .5, "boxScoreCountStats": box_stats})
        self.assertTrue(mixed["jointSimulator"]["appliedToProjection"])
        self.assertEqual(mixed["jointSimulator"]["mode"], "blend")
        self.assertEqual(mixed["jointSimulator"]["blendWeight"], .5)
        self.assertEqual(mixed["jointSimulator"]["mixtureShare"], .25)

        mixed_joint = run(full_config, n=32,
                          cal={"historicalWeight": .5, "boxScoreCountStats": box_stats})
        self.assertTrue(mixed_joint["jointSimulator"]["appliedToProjection"])
        self.assertEqual(mixed_joint["jointSimulator"]["mode"], "joint")
        self.assertEqual(mixed_joint["jointSimulator"]["blendWeight"], None)
        self.assertEqual(mixed_joint["jointSimulator"]["mixtureShare"], .5)

        # Small whole-draw mixtures report the realized rounded share.
        rounded = run({"enabled": True, "mode": "blend", "blendWeight": .5,
                       "countStats": box_stats}, n=3)
        self.assertTrue(rounded["jointSimulator"]["appliedToProjection"])
        self.assertEqual(rounded["jointSimulator"]["mode"], "blend")
        self.assertEqual(rounded["jointSimulator"]["blendWeight"], .6667)
        self.assertEqual(rounded["jointSimulator"]["mixtureShare"], .6667)

        one_0 = run({"enabled": True, "mode": "blend", "blendWeight": .5,
                     "countStats": box_stats}, n=1)
        one_1 = run({"enabled": True, "mode": "blend", "blendWeight": 1,
                     "countStats": box_stats}, n=1)
        one_disabled = run({"enabled": False}, n=1)
        self.assertFalse(one_0["jointSimulator"]["appliedToProjection"])
        self.assertEqual(one_0["jointSimulator"]["reason"], "JOINT_BLEND_ZERO_DRAWS")
        self.assertEqual(one_0["jointSimulator"]["mixtureShare"], 0.0)
        self.assertEqual(one_0["_draws"], one_disabled["_draws"])
        self.assertTrue(one_1["jointSimulator"]["appliedToProjection"])
        self.assertEqual(one_1["jointSimulator"]["mode"], "joint")
        self.assertEqual(one_1["jointSimulator"]["mixtureShare"], 1.0)

    def test_disabled_joint_mode_is_identical_and_has_no_new_diagnostics(self):
        player, game, rows, weights, box_stats, calibration = self._synthetic_forecast_inputs()
        self.assertFalse(joint.DEFAULT_ENABLED)
        default = forecast(player, game, rows, weights, None, n=24)
        disabled = forecast(player, game, rows, weights, None, n=24,
                            joint_config={"enabled": False})
        self.assertEqual(json.dumps(default, sort_keys=True),
                         json.dumps(disabled, sort_keys=True))
        self.assertFalse(any(code.startswith("JOINT_") for code in default["reasonCodes"]))
        profile = make_profile(rows, "DEN", date(2026, 2, 1))
        with_cal_disabled = forecast(
            player, game, rows, weights, None, n=24, profile=profile,
            calibration={**calibration, "jointSimulator": {"enabled": False}})
        with_cal_disabled_explicit = forecast(
            player, game, rows, weights, None, n=24, profile=profile,
            calibration=calibration, joint_config={"enabled": False})
        self.assertEqual(json.dumps(with_cal_disabled, sort_keys=True),
                         json.dumps(with_cal_disabled_explicit, sort_keys=True))
        expected_keys = {
            "version", "available", "defaultEnabled", "appliedToProjection",
            "mode", "blendWeight", "channels", "dependenceScope", "countStats",
            "donorWeighting", "applicationScope", "reason", "modelVersion",
        }
        self.assertEqual(set(default["jointSimulator"]), expected_keys)
        self.assertEqual(default["jointSimulator"]["channels"], list(joint.CHANNELS))
        self.assertEqual(default["jointSimulator"]["dependenceScope"],
                         "points, rebounds, assists, steals, blocks (plus reordered minutes)")
        self.assertEqual(default["jointSimulator"]["reason"],
                         "OPTIONAL_CANDIDATE_NOT_ACTIVE")
        with_calibration = forecast(
            player, game, rows, weights, None, n=24,
            calibration=calibration,
            joint_config={"enabled": True, "mode": "joint", "channels": ["pts", "ast"],
                          "reorderMinutes": False, "countStats": box_stats})
        self.assertTrue(with_calibration["jointSimulator"]["appliedToProjection"])
        self.assertNotIn("JOINT_CURRENT_BLEND_APPLIED", with_calibration["reasonCodes"])


class LockInDecisionTest(unittest.TestCase):
    def test_lock_in_migrations_are_idempotent_and_preserve_snapshots(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "lockin.db"
            db = connect(path)
            try:
                lock_in_migrations.migrate(db)
                lock_in_migrations.migrate(db)
                decision_info = db.execute("PRAGMA table_info(lock_in_decisions)").fetchall()
                decision_pk = [row[1] for row in sorted(
                    (row for row in decision_info if row[5]), key=lambda row: row[5])]
                self.assertEqual(decision_pk, ["decision_id"])
                result_info = db.execute("PRAGMA table_info(lock_in_decision_results)").fetchall()
                result_pk = [row[1] for row in sorted(
                    (row for row in result_info if row[5]), key=lambda row: row[5])]
                self.assertEqual(result_pk, ["decision_id", "recorded_at"])
                stamp = "2026-12-10T10:00:00+00:00"
                snapshot = lock_snapshot(stamp, {
                    "p1": [lock_game("0022600001", tipoff="2026-12-11T00:00:00Z",
                                     issued_at=stamp)],
                })
                lock_save_snapshot(db, stamp, snapshot)
                before = db.execute(
                    "SELECT body FROM snapshots WHERE league='1' AND roster='7' AND issued=?",
                    (stamp,)).fetchone()[0]
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids="0022600001")
                after = db.execute(
                    "SELECT body FROM snapshots WHERE league='1' AND roster='7' AND issued=?",
                    (stamp,)).fetchone()[0]
                self.assertEqual(before, after)
                lock_in_migrations.migrate(db)
                listed = lock_in.list_decisions(db, league="1", roster="7")
                self.assertEqual(len(listed["decisions"]), 1)
                self.assertEqual(listed["decisions"][0]["decisionId"], decision["decisionId"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 1)
            finally:
                db.close()
            # Reopening through service.connect() keeps the existing log readable.
            db = connect(path)
            try:
                listed = lock_in.list_decisions(db, league="1", roster="7")
                self.assertEqual(len(listed["decisions"]), 1)
                cols = {row[1] for row in db.execute("PRAGMA table_info(lock_in_decisions)")}
                self.assertIn("forecast_issued_at", cols)
                self.assertIn("scoring_weights", cols)
                self.assertIn("schedule_version", cols)
                self.assertIn("odds", cols)
            finally:
                db.close()


    def test_lock_in_exact_revision_selection_and_no_later_forecast(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "revisions.db")
            try:
                first = "2026-12-10T10:00:00+00:00"
                second = "2026-12-10T14:00:00+00:00"
                first_snapshot = lock_snapshot(first, {
                    "p1": [lock_game("0022600001", tipoff="2026-12-12T00:00:00Z",
                                     draws=(10, 10, 10, 25), forecast_id="first-f1",
                                     issued_at=first)],
                }, model="m1", scoring="s1", schedule_version="sched-1")
                second_snapshot = lock_snapshot(second, {
                    "p1": [lock_game("0022600001", tipoff="2026-12-12T00:00:00Z",
                                     draws=(20, 30), forecast_id="second-f1",
                                     issued_at=second)],
                }, model="m2", scoring="s2", schedule_version="sched-2")
                lock_save_snapshot(db, first, first_snapshot)
                lock_save_snapshot(db, second, second_snapshot)
                original_bodies = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued").fetchall()

                # Explicit issue time selects the exact earlier revision even
                # when a newer snapshot is retained.
                explicit = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T07:30:00-05:00", score_to_beat=20,
                    game_ids="0022600001", forecast_issued_at="2026-12-10T10:00:00Z",
                    action="lock", score_source="sleeper_verified",
                    eligibility_source="sleeper_verified")
                self.assertEqual(explicit["forecastIssuedAt"], first)
                self.assertEqual(explicit["decisionAt"], "2026-12-10T12:30:00+00:00")
                self.assertEqual(explicit["modelVersion"], "m1")
                self.assertEqual(explicit["scoringVersion"], "s1")
                self.assertEqual(explicit["scheduleVersion"], "sched-1")
                self.assertEqual(explicit["odds"]["games"][0]["forecastId"], "first-f1")
                self.assertEqual(explicit["odds"]["games"][0]["pBeatsScoreIfPlays"], 0.25)
                self.assertEqual(explicit["odds"]["selectedGameIds"], ["0022600001"])
                self.assertEqual(explicit["action"], "lock")
                self.assertEqual(explicit["scoreSource"], "sleeper_verified")
                self.assertEqual(explicit["comparisonScope"], "assumed_eligible_if_plays")
                self.assertEqual(
                    db.execute("SELECT issued, body FROM snapshots ORDER BY issued").fetchall(),
                    original_bodies)

                # Default selection takes the latest retained snapshot at or
                # before decisionAt, never the later one.
                before_second = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids="0022600001", deadline="2026-12-10T12:00:00+00:00")
                self.assertEqual(before_second["forecastIssuedAt"], first)
                self.assertEqual(before_second["odds"]["games"][0]["pBeatsScoreIfPlays"], 0.25)
                self.assertEqual(before_second["action"], "unknown")
                self.assertEqual(before_second["scoreSource"], "user_entered")
                self.assertEqual(before_second["eligibilitySource"], "user_entered")
                after_second = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T15:00:00+00:00", score_to_beat=20,
                    game_ids="0022600001")
                self.assertEqual(after_second["forecastIssuedAt"], second)
                self.assertEqual(after_second["modelVersion"], "m2")
                self.assertEqual(after_second["odds"]["games"][0]["pBeatsScoreIfPlays"], 0.5)

                # Identical replay returns the original immutable record.
                replay = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:30:00+00:00", score_to_beat=20,
                    game_ids="0022600001", forecast_issued_at=first,
                    action="lock", score_source="sleeper_verified",
                    eligibility_source="sleeper_verified")
                self.assertEqual(replay["decisionId"], explicit["decisionId"])
                self.assertTrue(replay["idempotentReplay"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 3)

                # A decision before the first revision cannot use a later one.
                with self.assertRaises(LookupError):
                    lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at="2026-12-10T09:00:00+00:00", score_to_beat=20,
                        game_ids="0022600001")
                # Explicit future revision or revision after decisionAt fails.
                with self.assertRaises(ValueError):
                    lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at="2026-12-10T11:00:00+00:00", score_to_beat=20,
                        game_ids="0022600001", forecast_issued_at=second)
                with self.assertRaises(LookupError):
                    lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at="2026-12-10T16:00:00+00:00", score_to_beat=20,
                        game_ids="0022600001",
                        forecast_issued_at="2026-12-10T18:00:00+00:00")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 3)
            finally:
                db.close()


    def test_lock_in_record_validation_game_week_tipoff_and_ids(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "validation.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                snapshot = lock_snapshot(stamp, {
                    "p1": [lock_game("0022600001", week=8, day="2026-12-11",
                                     tipoff="2026-12-12T00:00:00Z",
                                     issued_at=stamp)],
                })
                lock_save_snapshot(db, stamp, snapshot)
                base = dict(
                    db=db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids="0022600001")
                bad_cases = [
                    {"decision_at": "2026-12-10T12:00:00"},          # missing timezone
                    {"deadline": "2026-12-10T13:00:00"},             # missing timezone
                    {"deadline": "2026-12-10T11:00:00+00:00"},       # before decision
                    {"week": 0},
                    {"week": -1},
                    {"week": "8.5"},
                    {"score_to_beat": float("nan")},
                    {"score_to_beat": float("inf")},
                    {"score_to_beat": "not-a-number"},
                    {"action": "maybe"},
                    {"score_source": "manual"},
                    {"eligibility_source": "manual"},
                    {"game_ids": "0022600001,0022600001"},
                    {"game_ids": ""},
                    {"game_ids": "0022600001,"},
                    {"player": ""},
                    {"decision_at": "2026-12-12T00:00:00+00:00"},    # at tipoff
                    {"decision_at": "2026-12-12T01:00:00+00:00"},    # after tipoff
                    {"forecast_issued_at": "2026-12-10T10:00:00"},   # missing timezone
                ]
                for override in bad_cases:
                    with self.subTest(override=override):
                        with self.assertRaises(ValueError):
                            lock_in.record(**{**base, **override})
                with self.assertRaises(LookupError):
                    lock_in.record(**{**base, "game_ids": "0022600999"})
                with self.assertRaises(ValueError):
                    lock_in.record(**{**base, "week": 9})
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 0)
                saved = lock_in.record(
                    **{**base, "decision_at": "2026-12-10T07:00:00-05:00",
                       "deadline": "2026-12-10T12:00:00+00:00"})
                self.assertEqual(saved["decisionAt"], "2026-12-10T12:00:00+00:00")
                self.assertEqual(saved["deadline"], "2026-12-10T12:00:00+00:00")
                self.assertEqual(saved["gameIds"], ["0022600001"])
                self.assertEqual(saved["odds"]["games"][0]["gameId"], "0022600001")
            finally:
                db.close()


    def test_lock_in_status_zero_unavailable_evidence_and_comparisons_match(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "evidence.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                games = [
                    lock_game("0022600001", week=8, draws=(10, 30),
                              tipoff="2026-12-11T00:00:00Z", issued_at=stamp),
                    lock_game("0022600002", week=8, draws=None,
                              basis="official_status_zero",
                              tipoff="2026-12-12T00:00:00Z", issued_at=stamp),
                    lock_game("0022600003", week=8, draws=(10, 30),
                              basis="unavailable",
                              tipoff="2026-12-13T00:00:00Z", issued_at=stamp),
                ]
                snapshot = lock_snapshot(stamp, {"p1": games})
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids="0022600001,0022600002,0022600003")
                odds = decision["odds"]
                self.assertEqual(odds["scope"], "assumed_eligible_if_plays")
                self.assertEqual(odds["games"], [
                    {"gameId": "0022600001", "forecastId": "f-0022600001",
                     "forecastBasis": "assumes_playing", "pBeatsScoreIfPlays": 0.5},
                    {"gameId": "0022600002", "forecastId": "f-0022600002",
                     "forecastBasis": "official_status_zero", "pBeatsScoreIfPlays": 0.0},
                    {"gameId": "0022600003", "forecastId": "f-0022600003",
                     "forecastBasis": "unavailable", "pBeatsScoreIfPlays": None},
                ])
                self.assertEqual(odds["selectedGameIds"], ["0022600001"])
                self.assertEqual(odds["missingGameIds"], ["0022600003"])
                self.assertEqual(odds["pBeatsScoreIfPlaysSelectedGames"], 0.5)
                self.assertEqual(
                    [item["forecastBasis"] for item in decision["gameInputs"]],
                    ["assumes_playing", "official_status_zero", "unavailable"])
                # A decision with only status-zero/unavailable evidence has an
                # empty selected set and a null weekly probability.
                empty = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:05:00+00:00", score_to_beat=20,
                    game_ids="0022600002,0022600003")
                self.assertEqual(empty["odds"]["selectedGameIds"], [])
                self.assertIsNone(empty["odds"]["pBeatsScoreIfPlaysSelectedGames"])
                # Official status-zero odds stay zero even against a negative score.
                negative = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:06:00+00:00", score_to_beat=-5,
                    game_ids="0022600002")
                self.assertEqual(negative["odds"]["games"][0]["pBeatsScoreIfPlays"], 0.0)

                # The saved weekly odds use the same deterministic per-game
                # permutations and strict rule as model.comparisons.
                multi_stamp = "2026-12-10T11:00:00+00:00"
                multi_games = [
                    lock_game("0022600010", week=8, draws=(10, 25),
                              tipoff="2026-12-11T00:00:00Z", issued_at=multi_stamp),
                    lock_game("0022600011", week=8, draws=(18, 40),
                              tipoff="2026-12-12T00:00:00Z", issued_at=multi_stamp),
                    lock_game("0022600012", week=8, draws=(20, 20),
                              tipoff="2026-12-13T00:00:00Z", issued_at=multi_stamp),
                ]
                multi_snapshot = lock_snapshot(multi_stamp, {"p2": multi_games})
                lock_save_snapshot(db, multi_stamp, multi_snapshot)
                multi = lock_in.record(
                    db, league="1", roster="7", player="p2", week=8,
                    decision_at="2026-12-10T12:30:00+00:00", score_to_beat=20,
                    game_ids="0022600010,0022600011,0022600012")
                expected = comparisons(multi_games, 20, 8)[0]
                self.assertEqual(
                    [(item["gameId"], item["forecastBasis"], item["pBeatsScoreIfPlays"])
                     for item in multi["odds"]["games"]],
                    [(item["gameId"], "assumes_playing", item["pBeatsScoreIfPlays"])
                     for item in expected["games"]])
                self.assertEqual(multi["odds"]["selectedGameIds"],
                                 expected["selectedGameIds"])
                self.assertEqual(multi["odds"]["pBeatsScoreIfPlaysSelectedGames"],
                                 expected["pBeatsScoreIfPlaysSelectedGames"])
                # Ties at the score are not beats in the saved single-game odds.
                self.assertEqual(multi["odds"]["games"][2]["pBeatsScoreIfPlays"], 0.0)
            finally:
                db.close()


    def test_lock_in_pending_dnp_strict_ties_and_append_only_supersession(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "finalize.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                g1, g2 = "0022600001", "0022600002"
                snapshot = lock_snapshot(stamp, {
                    "p1": [
                        lock_game(g1, week=8, day="2026-12-11",
                                  tipoff="2026-12-12T00:00:00Z", draws=(10, 30),
                                  issued_at=stamp),
                        lock_game(g2, week=8, day="2026-12-12",
                                  tipoff="2026-12-13T00:00:00Z", draws=(15, 25),
                                  issued_at=stamp),
                    ],
                })
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=f"{g1},{g2}", eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                original_odds = decision["odds"]
                decision_id = decision["decisionId"]

                pending = lock_in.finalize(db, decision_id, now="2026-12-11T00:00:00+00:00")
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "pending_final")
                self.assertEqual(pending["missingGameIds"], [g1, g2])
                self.assertEqual([g["status"] for g in pending["games"]],
                                 ["unknown", "unknown"])
                self.assertTrue(pending["appended"])
                self.assertIsNone(pending["beat"])
                self.assertIsNone(pending["weekly"]["beat"])
                unchanged = lock_in.finalize(db, decision_id, now="2026-12-11T01:00:00+00:00")
                self.assertFalse(unchanged["appended"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results").fetchone()[0], 1)

                _save_appearances(
                    db, [lock_appearance(g1, "2026-12-11", player="p1", pts=25)],
                    "2026-12-11T06:00:00+00:00")
                half = lock_in.finalize(db, decision_id, now="2026-12-12T00:00:00+00:00")
                self.assertEqual(half["gradeStatus"], "pending")
                self.assertEqual(half["missingGameIds"], [g2])
                self.assertEqual(half["games"][0]["status"], "played")
                self.assertEqual(half["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(half["games"][0]["beat"])
                self.assertIsNone(half["games"][1]["realizedFpts"])
                self.assertTrue(half["appended"])

                _save_appearances(
                    db, [lock_appearance(g2, "2026-12-12", player="p1", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                graded = lock_in.finalize(db, decision_id, now="2026-12-13T00:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertEqual(graded["reason"], "graded")
                self.assertTrue(graded["beat"])
                self.assertTrue(graded["weekly"]["beat"])
                self.assertEqual(graded["weekly"]["realizedBestFpts"], 25.0)
                self.assertEqual(
                    [(item["gameId"], item["beat"], item["graded"])
                     for item in graded["singleGame"]],
                    [(g1, True, True), (g2, False, True)])
                # A realized tie does not count as a strict beat.
                self.assertEqual(graded["games"][1]["realizedFpts"], 20.0)
                self.assertFalse(graded["games"][1]["beat"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results").fetchone()[0], 3)
                repeat = lock_in.finalize(db, decision_id, now="2026-12-13T01:00:00+00:00")
                self.assertFalse(repeat["appended"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results").fetchone()[0], 3)

                # Corrected final to DNP supersedes by appending; the original
                # graded and odds entries stay readable.
                _save_appearances(
                    db, [lock_appearance(g2, "2026-12-12", player="p1", status="dnp")],
                    "2026-12-13T06:00:00+00:00")
                corrected_dnp = lock_in.finalize(db, decision_id, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(corrected_dnp["gradeStatus"], "excluded")
                self.assertEqual(corrected_dnp["reason"], "non_appearance")
                self.assertEqual(corrected_dnp["nonAppearanceGameIds"], [g2])
                self.assertEqual(corrected_dnp["games"][1]["status"], "dnp")
                self.assertFalse(corrected_dnp["games"][1]["played"])
                self.assertIsNone(corrected_dnp["beat"])
                self.assertTrue(corrected_dnp["appended"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results").fetchone()[0], 4)

                # Corrected back to a played final restores the grade as a new entry.
                _save_appearances(
                    db, [lock_appearance(g2, "2026-12-12", player="p1", pts=30)],
                    "2026-12-14T06:00:00+00:00")
                restored = lock_in.finalize(db, decision_id, now="2026-12-15T00:00:00+00:00")
                self.assertEqual(restored["gradeStatus"], "graded")
                self.assertTrue(restored["appended"])
                self.assertTrue(restored["games"][1]["beat"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results").fetchone()[0], 5)
                listed = lock_in.list_decisions(
                    db, league="1", roster="7", decision_id=decision_id)
                self.assertEqual(len(listed["decisions"]), 1)
                item = listed["decisions"][0]
                self.assertEqual(item["odds"], original_odds)
                history = item["results"]
                self.assertEqual(len(history), 5)
                self.assertEqual(history[2]["gradeStatus"], "graded")
                self.assertEqual(history[3]["gradeStatus"], "excluded")
                self.assertEqual(history[3]["reason"], "non_appearance")
                self.assertEqual(item["latestResult"]["gradeStatus"], "graded")
                self.assertEqual(item["latestResult"]["recordedAt"],
                                 history[-1]["recordedAt"])
                self.assertEqual(listed["summary"]["gradeStatusCounts"]["graded"], 1)
                self.assertEqual(listed["summary"]["sampleSizes"]["weeklyGraded"], 1)
            finally:
                db.close()


    def test_lock_in_grading_counts_eligibility_reschedule_filters_and_grid_separate(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "summary.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                db.execute(
                    "INSERT INTO scorecard_thresholds "
                    "(league,scoring_version,thresholds,basis,based_through,cutoff,"
                    "incomplete_history,missing_evidence,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    ("1", "s1", json.dumps([20, 22]), "sentinel", "2026-11-01", None,
                     0, "[]", "2026-11-01T00:00:00+00:00"))
                db.commit()
                grid_before = db.execute(
                    "SELECT * FROM scorecard_thresholds ORDER BY scoring_version").fetchall()

                def make_game(game_id, draws=(10, 30), day="2026-12-11",
                              tipoff="2026-12-12T00:00:00Z", basis="assumes_playing"):
                    return lock_game(game_id, week=8, day=day, tipoff=tipoff,
                                     draws=draws, basis=basis, issued_at=stamp)

                forecasts = {
                    "p1": [make_game("0022600101", draws=(10, 30))],
                    "p2": [make_game("0022600102", draws=(10, 30, 30, 30))],
                    "p3": [make_game("0022600103")],
                    "p4": [make_game("0022600104")],
                    "p5": [make_game("0022600105")],
                    "p6": [make_game("0022600106", day="2026-12-13",
                                     tipoff="2026-12-14T00:00:00Z")],
                    "p7": [make_game("0022600107", draws=None,
                                     basis="official_status_zero")],
                    "p8": [make_game("0022600108")],
                }
                lock_save_snapshot(db, stamp, lock_snapshot(stamp, forecasts))

                decisions = {}
                for player in ("p1", "p2", "p4", "p5", "p6", "p7", "p8"):
                    decisions[player] = lock_in.record(
                        db, league="1", roster="7", player=player, week=8,
                        decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                        game_ids=forecasts[player][0]["gameId"],
                        eligibility_source="sleeper_verified",
                        now="2026-12-10T12:00:00+00:00")
                decisions["p3"] = lock_in.record(
                    db, league="1", roster="7", player="p3", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=forecasts["p3"][0]["gameId"],
                    eligibility_source="user_entered",
                    now="2026-12-10T12:00:00+00:00")

                finals = [
                    lock_appearance("0022600101", "2026-12-11", player="p1", pts=25),
                    lock_appearance("0022600102", "2026-12-11", player="p2", pts=10),
                    lock_appearance("0022600103", "2026-12-11", player="p3", pts=30),
                    lock_appearance("0022600104", "2026-12-11", player="p4", status="dnp"),
                    lock_appearance("0022600106", "2026-12-15", player="p6", pts=25),
                    lock_appearance("0022600107", "2026-12-11", player="p7", status="dnp"),
                ]
                _save_appearances(db, finals, "2026-12-16T00:00:00+00:00")
                now = "2026-12-16T01:00:00+00:00"
                results = {}
                for player in ("p1", "p2", "p3", "p4", "p5", "p6", "p7"):
                    results[player] = lock_in.finalize(
                        db, decisions[player]["decisionId"], now=now)
                # p8 is left unfinalized to demonstrate notFinalized accounting.
                self.assertEqual(results["p1"]["gradeStatus"], "graded")
                self.assertTrue(results["p1"]["beat"])
                self.assertEqual(results["p2"]["gradeStatus"], "graded")
                self.assertFalse(results["p2"]["beat"])
                self.assertEqual(results["p3"]["gradeStatus"], "excluded")
                self.assertEqual(results["p3"]["reason"], "unverifiable_eligibility")
                self.assertTrue(results["p3"]["flags"]["unverifiableEligibility"])
                self.assertEqual(results["p4"]["gradeStatus"], "excluded")
                self.assertEqual(results["p4"]["reason"], "non_appearance")
                self.assertEqual(results["p5"]["gradeStatus"], "pending")
                self.assertEqual(results["p5"]["reason"], "pending_final")
                self.assertFalse(results["p5"]["flags"]["reschedulePendingVerification"])
                self.assertEqual(results["p6"]["gradeStatus"], "pending")
                self.assertEqual(results["p6"]["reason"], "reschedule_pending_verification")
                self.assertTrue(results["p6"]["flags"]["reschedulePendingVerification"])
                self.assertTrue(results["p6"]["scheduleVerification"]["pendingVerification"])
                self.assertIn("0022600106",
                              results["p6"]["scheduleVerification"]["rescheduleGameIds"])
                self.assertTrue(results["p6"]["games"][0]["reschedulePendingVerification"])
                self.assertEqual(results["p6"]["games"][0]["status"], "played")
                self.assertEqual(results["p6"]["games"][0]["realizedFpts"], 25.0)
                self.assertIsNone(results["p6"]["beat"])
                self.assertEqual(results["p7"]["gradeStatus"], "excluded")
                self.assertEqual(results["p7"]["reason"], "no_selected_games")

                listed = lock_in.list_decisions(db, league="1", roster="7")
                self.assertEqual(len(listed["decisions"]), 8)
                summary = listed["summary"]
                self.assertEqual(summary["decisions"], 8)
                self.assertEqual(summary["gradeStatusCounts"], {
                    "graded": 2, "pending": 2, "excluded": 3, "notFinalized": 1})
                self.assertEqual(summary["sampleSizes"], {
                    "decisions": 8, "graded": 2, "pending": 2, "excluded": 3,
                    "notFinalized": 1, "singleGameGraded": 2, "weeklyGraded": 2,
                    "unverifiableEligibility": 1, "nonAppearances": 1,
                    "incompleteResults": 1, "reschedulePendingVerification": 1,
                    "forecastAfterTipoff": 0, "noSelectedGames": 1})
                self.assertEqual(summary["excludedReasons"], {
                    "no_selected_games": 1, "non_appearance": 1,
                    "unverifiable_eligibility": 1})
                self.assertEqual(summary["pendingReasons"], {
                    "pending_final": 1, "reschedule_pending_verification": 1})
                self.assertEqual(summary["eligibilitySourceCounts"], {
                    "user_entered": 1, "sleeper_verified": 7})
                self.assertEqual(summary["scoreSourceCounts"], {
                    "user_entered": 8, "sleeper_verified": 0})
                # p1 .5 -> beat, p2 .75 -> no beat: Brier (0.25 + 0.5625)/2.
                self.assertEqual(summary["singleGame"]["n"], 2)
                self.assertAlmostEqual(summary["singleGame"]["brier"], 0.40625, places=5)
                self.assertAlmostEqual(summary["singleGame"]["ece"], 0.625, places=5)
                self.assertEqual(summary["weekly"]["n"], 2)
                self.assertAlmostEqual(summary["weekly"]["brier"], 0.40625, places=5)
                self.assertEqual(sum(summary["weekly"]["reliability"][i]["count"]
                                     for i in range(5)), 2)

                by_week = lock_in.list_decisions(db, league="1", roster="7", week=8)
                self.assertEqual(by_week["summary"]["decisions"], 8)
                empty_week = lock_in.list_decisions(db, league="1", roster="7", week=9)
                self.assertEqual(empty_week["summary"]["decisions"], 0)
                self.assertEqual(empty_week["summary"]["gradeStatusCounts"], {
                    "graded": 0, "pending": 0, "excluded": 0, "notFinalized": 0})
                by_id = lock_in.list_decisions(
                    db, league="1", roster="7",
                    decision_id=decisions["p1"]["decisionId"])
                self.assertEqual(len(by_id["decisions"]), 1)
                self.assertEqual(by_id["decisions"][0]["latestResult"]["gradeStatus"], "graded")
                other_roster = lock_in.list_decisions(db, league="1", roster="8")
                self.assertEqual(other_roster["summary"]["decisions"], 0)
                # League-scaled threshold grid is kept separate and unchanged.
                self.assertEqual(
                    db.execute("SELECT * FROM scorecard_thresholds "
                               "ORDER BY scoring_version").fetchall(),
                    grid_before)
            finally:
                db.close()


    def test_lock_in_revision_expired_errors_preserve_decision_and_results(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "expired.db")
            try:
                first = "2026-12-10T10:00:00+00:00"
                second = "2026-12-11T10:00:00+00:00"
                tipoff = "2026-12-12T00:00:00Z"
                lock_save_snapshot(db, first, lock_snapshot(first, {
                    "p1": [lock_game("0022600001", day="2026-12-11",
                                     tipoff=tipoff, draws=(10, 30),
                                     issued_at=first)],
                }, model="m1"))
                lock_save_snapshot(db, second, lock_snapshot(second, {
                    "p1": [lock_game("0022600001", tipoff=tipoff, draws=(15, 25),
                                     issued_at=second)],
                }, model="m2"))
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids="0022600001", forecast_issued_at=first,
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                _save_appearances(
                    db, [lock_appearance("0022600001", "2026-12-11", player="p1", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                graded = lock_in.finalize(
                    db, decision["decisionId"], now="2026-12-13T00:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "graded")
                stored = db.execute(
                    "SELECT recorded_at,grade_status,reason,payload "
                    "FROM lock_in_decision_results ORDER BY recorded_at").fetchall()
                self.assertEqual(len(stored), 1)

                # Retention expiry of the exact referenced snapshot revision.
                db.execute("DELETE FROM snapshots WHERE league='1' AND roster='7' AND issued=?",
                           (first,))
                db.commit()
                with self.assertRaises(ForecastRevisionExpired) as caught:
                    lock_in.finalize(db, decision["decisionId"])
                self.assertEqual(caught.exception.code, "FORECAST_REVISION_EXPIRED")
                self.assertIn("FORECAST_REVISION_EXPIRED", str(caught.exception))
                self.assertIn(first, str(caught.exception))
                self.assertEqual(caught.exception.issued_at, first)
                self.assertEqual(
                    db.execute("SELECT recorded_at,grade_status,reason,payload "
                               "FROM lock_in_decision_results ORDER BY recorded_at").fetchall(),
                    stored)
                listed = lock_in.list_decisions(
                    db, league="1", roster="7", decision_id=decision["decisionId"])
                self.assertEqual(len(listed["decisions"]), 1)
                self.assertEqual(listed["decisions"][0]["odds"], decision["odds"])
                self.assertEqual(listed["decisions"][0]["latestResult"]["gradeStatus"], "graded")
                self.assertEqual(len(listed["decisions"][0]["results"]), 1)

                # Recording against the expired exact revision also fails with
                # the same explicit code and issue time.
                with self.assertRaises(ForecastRevisionExpired) as caught_record:
                    lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at="2026-12-10T12:30:00+00:00", score_to_beat=20,
                        game_ids="0022600001", forecast_issued_at=first)
                self.assertIn(first, str(caught_record.exception))
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 1)

                # With no snapshots retained at all, finalization still reports
                # the expired revision rather than substituting a later state.
                db.execute("DELETE FROM snapshots")
                db.commit()
                with self.assertRaises(ForecastRevisionExpired) as caught_none:
                    lock_in.finalize(db, decision["decisionId"])
                self.assertIn(first, str(caught_none.exception))
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results").fetchone()[0], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 1)
            finally:
                db.close()


    def test_lock_in_cli_record_list_finalize_and_expired_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cli.db"
            db = connect(path)
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                snapshot = lock_snapshot(stamp, {
                    "p1": [lock_game("0022600001", week=8, day="2026-12-11",
                                     tipoff="2026-12-12T00:00:00Z",
                                     draws=(10, 30), issued_at=stamp)],
                })
                lock_save_snapshot(db, stamp, snapshot)
                _save_appearances(
                    db, [lock_appearance("0022600001", "2026-12-11", player="p1", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                db.commit()
            finally:
                db.close()
            root = Path(__file__).resolve().parent.parent

            def run(*args):
                return subprocess.run(
                    [sys.executable, "-m", "fantasy_projections", "--db", str(path), *args],
                    cwd=str(root), capture_output=True, text=True, check=False)

            recorded = run(
                "lock-in", "record", "--league", "1", "--roster", "7",
                "--player", "p1", "--week", "8",
                "--decision-at", "2026-12-10T07:00:00-05:00",
                "--deadline", "2026-12-10T13:00:00+00:00",
                "--score-to-beat", "20", "--game-ids", "0022600001",
                "--forecast-issued-at", "2026-12-10T10:00:00Z",
                "--action", "lock", "--score-source", "sleeper_verified",
                "--eligibility-source", "sleeper_verified")
            self.assertEqual(recorded.returncode, 0, recorded.stderr)
            decision = json.loads(recorded.stdout)
            self.assertEqual(decision["decisionAt"], "2026-12-10T12:00:00+00:00")
            self.assertEqual(decision["forecastIssuedAt"], stamp)
            self.assertEqual(decision["odds"]["games"][0]["pBeatsScoreIfPlays"], 0.5)
            decision_id = decision["decisionId"]

            listed = run("lock-in", "list", "--league", "1", "--roster", "7",
                         "--week", "8")
            self.assertEqual(listed.returncode, 0, listed.stderr)
            data = json.loads(listed.stdout)
            self.assertEqual(len(data["decisions"]), 1)
            self.assertEqual(data["summary"]["gradeStatusCounts"]["notFinalized"], 1)

            finalized = run("lock-in", "finalize", "--decision-id", decision_id)
            self.assertEqual(finalized.returncode, 0, finalized.stderr)
            result = json.loads(finalized.stdout)
            self.assertTrue(result["appended"])
            self.assertEqual(result["gradeStatus"], "graded")
            self.assertTrue(result["beat"])

            listed = run("lock-in", "list", "--league", "1", "--roster", "7")
            self.assertEqual(listed.returncode, 0, listed.stderr)
            data = json.loads(listed.stdout)
            self.assertEqual(data["summary"]["gradeStatusCounts"]["graded"], 1)
            self.assertEqual(data["summary"]["sampleSizes"]["weeklyGraded"], 1)

            # Simulate snapshot expiry, then the CLI finalize must fail with
            # the explicit code and issue time while the log stays readable.
            db = connect(path)
            try:
                db.execute("DELETE FROM snapshots WHERE league='1' AND roster='7' AND issued=?",
                           (stamp,))
                db.commit()
            finally:
                db.close()
            expired = run("lock-in", "finalize", "--decision-id", decision_id)
            self.assertNotEqual(expired.returncode, 0)
            error = json.loads(expired.stderr)
            self.assertEqual(error["code"], "FORECAST_REVISION_EXPIRED")
            self.assertEqual(error["issuedAt"], stamp)
            self.assertIn("FORECAST_REVISION_EXPIRED", error["error"])
            expired_record = run(
                "lock-in", "record", "--league", "1", "--roster", "7",
                "--player", "p1", "--week", "8",
                "--decision-at", "2026-12-12T12:00:00+00:00",
                "--score-to-beat", "20", "--game-ids", "0022600001",
                "--forecast-issued-at", stamp)
            self.assertNotEqual(expired_record.returncode, 0)
            record_error = json.loads(expired_record.stderr)
            self.assertEqual(record_error["code"], "FORECAST_REVISION_EXPIRED")
            self.assertEqual(record_error["issuedAt"], stamp)
            self.assertIn("FORECAST_REVISION_EXPIRED", record_error["error"])
            listed = run("lock-in", "list", "--league", "1", "--roster", "7")
            self.assertEqual(listed.returncode, 0, listed.stderr)
            data = json.loads(listed.stdout)
            self.assertEqual(len(data["decisions"]), 1)
            self.assertEqual(data["decisions"][0]["latestResult"]["gradeStatus"], "graded")


    def test_lock_in_task5_resolver_seam_keeps_original_week_and_games(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "resolver.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                g1, g2 = "0022600201", "0022600202"
                snapshot = lock_snapshot(stamp, {
                    "p1": [
                        lock_game(g1, week=8, day="2026-12-11",
                                  tipoff="2026-12-12T00:00:00Z", draws=(10, 30),
                                  issued_at=stamp),
                        lock_game(g2, week=8, day="2026-12-12",
                                  tipoff="2026-12-13T00:00:00Z", draws=(15, 25),
                                  issued_at=stamp),
                    ],
                })
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=f"{g1},{g2}", eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                decision_id = decision["decisionId"]
                saved_week = decision["week"]
                saved_games = decision["gameIds"]
                saved_inputs = decision["gameInputs"]

                # A task 5 resolver reports moved dates/weeks and verified
                # tipoffs without changing the original decision week or set.
                def moved_resolver(_db, _decision, game_input, _now):
                    game_id = game_input["gameId"]
                    moved = game_id == g2
                    return {
                        "status": "played", "played": True,
                        "realizedFpts": 25.0 if moved else 30.0,
                        "realizedRawFpts": 25.0 if moved else 30.0,
                        "beat": True,
                        "appearanceStatus": "played",
                        "appearanceDate": "2026-12-15" if moved else "2026-12-11",
                        "verifiedTipoff": ("2026-12-16T00:00:00+00:00" if moved
                                           else "2026-12-12T00:00:00+00:00"),
                        "actualWeek": 9 if moved else 8,
                        "source": "task5_schedule_resolver",
                        "reschedulePendingVerification": moved,
                    }

                pending = lock_in.finalize(db, decision_id, resolver=moved_resolver,
                                           now="2026-12-17T00:00:00+00:00")
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "reschedule_pending_verification")
                self.assertEqual(pending["decision"]["week"], saved_week)
                self.assertEqual(pending["decision"]["gameIds"], saved_games)
                self.assertEqual(pending["decision"]["gameInputs"], saved_inputs)
                self.assertEqual(pending["week"], 8)
                self.assertEqual(pending["scheduleVerification"]["resolver"],
                                 "moved_resolver")
                self.assertTrue(pending["scheduleVerification"]["task5ResolverIntegrated"])
                self.assertTrue(pending["scheduleVerification"]["pendingVerification"])
                self.assertEqual(pending["scheduleVerification"]["rescheduleGameIds"], [g2])
                g2_result = next(item for item in pending["games"] if item["gameId"] == g2)
                self.assertEqual(g2_result["savedWeek"], 8)
                self.assertEqual(g2_result["actualWeek"], 9)
                self.assertEqual(g2_result["savedDate"], "2026-12-12")
                self.assertEqual(g2_result["appearanceDate"], "2026-12-15")
                self.assertEqual(g2_result["verifiedTipoff"], "2026-12-16T00:00:00+00:00")
                self.assertTrue(g2_result["reschedulePendingVerification"])
                self.assertIsNone(pending["beat"])

                # Once the resolver verifies the actual schedule and matches the
                # saved date, the same original week/game set grades normally.
                def verified_resolver(_db, _decision, game_input, _now):
                    game_id = game_input["gameId"]
                    return {
                        "status": "played", "played": True,
                        "realizedFpts": 25.0,
                        "realizedRawFpts": 25.0,
                        "beat": True,
                        "appearanceStatus": "played",
                        "appearanceDate": game_input["date"],
                        "verifiedTipoff": game_input["tipoff"],
                        "actualWeek": 8,
                        "source": "task5_schedule_resolver",
                        "reschedulePendingVerification": False,
                    }

                graded = lock_in.finalize(db, decision_id, resolver=verified_resolver,
                                          now="2026-12-17T01:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertTrue(graded["beat"])
                self.assertTrue(graded["appended"])
                self.assertEqual(graded["decision"]["week"], 8)
                self.assertEqual(graded["decision"]["gameIds"], saved_games)
                self.assertEqual(graded["scheduleVerification"]["resolver"],
                                 "verified_resolver")
                self.assertFalse(graded["scheduleVerification"]["pendingVerification"])
                self.assertEqual(graded["games"][0]["verifiedTipoff"],
                                 "2026-12-12T00:00:00+00:00")
                listed = lock_in.list_decisions(
                    db, league="1", roster="7", decision_id=decision_id)
                self.assertEqual(len(listed["decisions"][0]["results"]), 2)
                self.assertEqual(listed["decisions"][0]["week"], saved_week)
                self.assertEqual(listed["decisions"][0]["gameIds"], saved_games)
                self.assertEqual(listed["decisions"][0]["odds"], decision["odds"])
            finally:
                db.close()


    def test_lock_in_default_resolver_uses_task5_schedule_and_pending_reschedule(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "task5-resolver.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                game_id = "0022600805"
                fixtures = Path(__file__).with_name("fixtures") / "task5"
                schedule.load_fixture(
                    db, fixtures / "nba_schedule_raw.json",
                    known_from="2026-12-01T00:00:00Z")
                snapshot = lock_snapshot(stamp, {
                    "p1": [lock_game(game_id, week=8, day="2026-12-12",
                                     tipoff="2026-12-12T00:00:00Z",
                                     draws=(10, 30), issued_at=stamp)],
                })
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                _save_appearances(db, [dict(game_row("2026-12-12", pts=25),
                                            player="p1", game=game_id,
                                            status="played")],
                                  "2026-12-13T00:00:00+00:00")
                pending = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-17T00:00:00+00:00")
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"],
                                 "reschedule_pending_verification")
                self.assertEqual(pending["scheduleVerification"]["resolver"],
                                 "resolve_game_final")
                self.assertTrue(
                    pending["scheduleVerification"]["task5ResolverIntegrated"])
                self.assertTrue(
                    pending["scheduleVerification"]["pendingVerification"])
                self.assertEqual(
                    pending["scheduleVerification"]["rescheduleGameIds"], [game_id])
                self.assertEqual(pending["decision"]["week"], 8)
                self.assertEqual(pending["decision"]["gameIds"], [game_id])
                game = pending["games"][0]
                self.assertEqual(game["savedWeek"], 8)
                self.assertEqual(game["actualWeek"], 8)
                self.assertEqual(game["savedDate"], "2026-12-12")
                self.assertEqual(game["actualDate"], "2026-12-12")
                self.assertIsNone(game["verifiedTipoff"])
                self.assertFalse(game["timingVerified"])
                self.assertIsNone(game["scheduledTipoff"])
                self.assertTrue(game["rescheduleUnresolved"])
                self.assertTrue(game["reschedulePendingVerification"])
                self.assertEqual(game["scheduleSource"], "nba_official_schedule")
                self.assertIsNone(pending["beat"])

                schedule.load_fixture(
                    db, fixtures / "nba_schedule_raw_rev2.json",
                    known_from="2026-12-14T12:00:00Z")
                db.execute("""UPDATE appearances SET known_from=?
                              WHERE game=? AND player=?""",
                           ("2026-12-16T00:00:00+00:00", game_id, "p1"))
                _save_appearances(
                    db, [dict(game_row("2026-12-15", pts=37), player="p1",
                              game=game_id, status="played")],
                    "2026-12-16T12:00:00+00:00")
                moved = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-17T01:00:00+00:00")
                self.assertEqual(moved["gradeStatus"], "pending")
                self.assertEqual(moved["reason"], "reschedule_pending_verification")
                self.assertEqual(moved["decision"]["week"], 8)
                self.assertEqual(moved["decision"]["gameIds"], [game_id])
                self.assertEqual(moved["week"], 8)
                game = moved["games"][0]
                self.assertEqual(game["savedWeek"], 8)
                self.assertEqual(game["actualWeek"], 9)
                self.assertEqual(game["savedDate"], "2026-12-12")
                self.assertEqual(game["actualDate"], "2026-12-15")
                self.assertEqual(game["appearanceDate"], "2026-12-15")
                self.assertIsNone(game["verifiedTipoff"])
                self.assertFalse(game["timingVerified"])
                self.assertEqual(game["scheduledTipoff"],
                                 "2026-12-15T22:00:00+00:00")
                self.assertEqual(game["tipoffSource"], "scheduled_time_fallback")
                self.assertFalse(game["rescheduleUnresolved"])
                self.assertTrue(game["reschedulePendingVerification"])
                self.assertIsNone(moved["beat"])
            finally:
                db.close()


    def test_lock_in_resolver_forecast_after_tipoff_excludes(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "timing.db")
            try:
                stamp = "2026-12-10T10:00:00+00:00"
                snapshot = lock_snapshot(stamp, {
                    "p1": [lock_game("0022600301", week=8, day="2026-12-11",
                                     tipoff="2026-12-12T00:00:00Z",
                                     issued_at=stamp)],
                })
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids="0022600301", eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")

                def late_resolver(_db, _decision, game_input, _now):
                    return {
                        "status": "played", "played": True,
                        "realizedFpts": 25.0, "realizedRawFpts": 25.0,
                        "beat": True, "appearanceStatus": "played",
                        "appearanceDate": game_input["date"],
                        "verifiedTipoff": "2026-12-09T23:00:00+00:00",
                        "actualWeek": 8, "timingVerified": True,
                        "leadHours": -1.0, "forecastAfterTipoff": True,
                        "scheduleSource": "task5_schedule_resolver",
                        "reschedulePendingVerification": False,
                    }

                result = lock_in.finalize(db, decision["decisionId"],
                                          resolver=late_resolver,
                                          now="2026-12-13T00:00:00+00:00")
                self.assertEqual(result["gradeStatus"], "excluded")
                self.assertEqual(result["reason"], "forecast_after_tipoff")
                self.assertTrue(result["flags"]["forecastAfterTipoff"])
                self.assertIn("forecast_after_tipoff", result["reasonCodes"])
                self.assertIsNone(result["beat"])
                game = result["games"][0]
                self.assertEqual(game["verifiedTipoff"], "2026-12-09T23:00:00+00:00")
                self.assertEqual(game["leadHours"], -1.0)
                self.assertTrue(game["timingVerified"])
                self.assertTrue(game["forecastAfterTipoff"])
                self.assertEqual(game["scheduleSource"], "task5_schedule_resolver")
                listed = lock_in.list_decisions(db, league="1", roster="7")
                self.assertEqual(listed["summary"]["excludedReasons"],
                                 {"forecast_after_tipoff": 1})
                self.assertEqual(
                    listed["summary"]["sampleSizes"]["forecastAfterTipoff"], 1)
            finally:
                db.close()

    def test_lock_in_same_week_verified_reschedule_pending_then_graded_idempotent(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "same-week.db")
            try:
                store_test_boundaries(db)
                game_id = "0022600805"
                store_schedule_test_revision(db, [
                    schedule_test_game(game_id, date="2026-12-10",
                                       tipoff="2026-12-11T22:00:00Z",
                                       week=8, rescheduled=True),
                ], "2026-12-08T00:00:00Z", source="sleeper_matchup_calendar")
                store_schedule_test_revision(db, [
                    schedule_test_game(game_id, date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z",
                                       week=8, rescheduled=True),
                ], "2026-12-09T00:00:00Z", source="nba_official_schedule")
                stamp = "2026-12-10T10:00:00+00:00"
                lock_save_snapshot(db, stamp, lock_snapshot(stamp, {
                    "p1": [lock_game(game_id, week=8, day="2026-12-10",
                                     tipoff="2026-12-11T22:00:00Z",
                                     draws=(10, 30), issued_at=stamp)],
                }))
                snapshot_before = db.execute(
                    "SELECT body FROM snapshots WHERE league='1' AND roster='7' "
                    "AND issued=?", (stamp,)).fetchone()[0]
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                decision_id = decision["decisionId"]
                decision_row_before = db.execute(
                    "SELECT * FROM lock_in_decisions WHERE decision_id=?",
                    (decision_id,)).fetchone()
                _save_appearances(db, [
                    lock_appearance(game_id, "2026-12-12", player="p1", pts=25),
                ], "2026-12-13T00:00:00+00:00")

                # A moved game with only a scheduled time stays pending even
                # though its date change was verified in the same week.
                pending = lock_in.finalize(
                    db, decision_id, now="2026-12-13T01:00:00+00:00")
                self.assertTrue(pending["appended"])
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"],
                                 "reschedule_pending_verification")
                self.assertTrue(pending["flags"]["reschedulePendingVerification"])
                self.assertIsNone(pending["beat"])
                self.assertIsNone(pending["weekly"]["beat"])
                self.assertEqual(pending["weekly"]["gradeStatus"], "pending")
                self.assertEqual(pending["weekly"]["reason"],
                                 "reschedule_pending_verification")
                pending_game = pending["games"][0]
                self.assertEqual(pending_game["resolutionStatus"],
                                 "scheduled_time_fallback")
                self.assertEqual(pending_game["resolutionReason"],
                                 "scheduled_time_fallback_move")
                self.assertEqual(pending_game["singleGameGradeStatus"], "pending")
                self.assertEqual(pending_game["singleGameReason"],
                                 "reschedule_pending_verification")
                self.assertFalse(pending_game["timingVerified"])
                self.assertTrue(pending_game["disputedMove"])
                self.assertEqual(pending_game["resolvedDate"], "2026-12-12")
                self.assertEqual(pending_game["resolvedTipoff"],
                                 "2026-12-12T22:00:00+00:00")
                self.assertEqual(pending["singleGame"][0]["gradeStatus"], "pending")
                self.assertFalse(pending["singleGame"][0]["graded"])

                # Official verified actual start resolves the same-week move.
                store_schedule_test_revision(db, [
                    schedule_test_game(game_id, date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z",
                                       verified="2026-12-12T22:00:00Z",
                                       week=8, rescheduled=True),
                ], "2026-12-13T00:00:00Z", source="nba_official_record")
                graded = lock_in.finalize(
                    db, decision_id, now="2026-12-13T01:00:00+00:00")
                self.assertTrue(graded["appended"])
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertEqual(graded["reason"], "graded")
                self.assertTrue(graded["beat"])
                self.assertTrue(graded["weekly"]["beat"])
                self.assertEqual(graded["weekly"]["realizedBestFpts"], 25.0)
                self.assertEqual(
                    (graded["singleGame"][0]["gameId"],
                     graded["singleGame"][0]["gradeStatus"],
                     graded["singleGame"][0]["reason"],
                     graded["singleGame"][0]["graded"],
                     graded["singleGame"][0]["beat"]),
                    (game_id, "graded", "graded", True, True))
                game = graded["games"][0]
                self.assertEqual(game["savedDate"], "2026-12-10")
                self.assertEqual(game["savedWeek"], 8)
                self.assertEqual(game["savedTipoff"],
                                 "2026-12-11T22:00:00+00:00")
                self.assertEqual(game["resolvedDate"], "2026-12-12")
                self.assertEqual(game["resolvedWeek"], 8)
                self.assertEqual(game["resolvedTipoff"],
                                 "2026-12-12T22:00:00+00:00")
                self.assertEqual(game["resolutionStatus"], "verified")
                self.assertEqual(game["resolutionReason"], "graded")
                self.assertEqual(game["tipoffSource"], "verified_actual_start")
                self.assertTrue(game["timingVerified"])
                self.assertTrue(game["weekAssignmentVerified"])
                self.assertEqual(game["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries")
                self.assertTrue(game["disputedMove"])
                self.assertEqual(game["singleGameGradeStatus"], "graded")
                self.assertEqual(game["singleGameReason"], "graded")
                self.assertEqual(game["scheduleSource"], "nba_official_record")
                provenance = game["provenance"]
                self.assertEqual(provenance["schedule"]["saved"], {
                    "date": "2026-12-10", "week": 8,
                    "tipoff": "2026-12-11T22:00:00+00:00",
                    "source": "saved_decision_input"})
                self.assertEqual(provenance["schedule"]["resolved"], {
                    "date": "2026-12-12", "week": 8,
                    "tipoff": "2026-12-12T22:00:00+00:00",
                    "source": "verified_actual_start"})
                self.assertEqual(provenance["schedule"]["revision"]["source"],
                                 "nba_official_record")
                self.assertEqual(provenance["schedule"]["boundary"]["week"], 8)
                self.assertTrue(provenance["schedule"]["boundary"]["verified"])
                self.assertEqual(provenance["timing"], {
                    "forecastIssuedAt": "2026-12-10T10:00:00+00:00",
                    "decisionAt": "2026-12-10T12:00:00+00:00",
                    "resolvedTipoff": "2026-12-12T22:00:00+00:00",
                    "leadHours": 60.0,
                    "forecastAfterTipoff": False,
                    "decisionAfterTipoff": False,
                    "timingVerified": True,
                    "tipoffSource": "verified_actual_start",
                    "equalityIneligible": False,
                })
                self.assertEqual(
                    (graded["decision"]["week"], graded["decision"]["gameIds"],
                     graded["decision"]["odds"], graded["decision"]["gameInputs"]),
                    (8, [game_id], decision["odds"], decision["gameInputs"]))

                # Repeated finalization is idempotent and append-only history
                # keeps the superseded pending result readable.
                repeat = lock_in.finalize(
                    db, decision_id, now="2026-12-13T02:00:00+00:00")
                self.assertFalse(repeat["appended"])
                self.assertFalse(repeat["changed"])
                self.assertEqual(repeat["gradeStatus"], "graded")
                self.assertEqual(repeat["decisionId"], decision_id)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_results")
                    .fetchone()[0], 2)
                self.assertEqual(
                    db.execute("SELECT body FROM snapshots WHERE league='1' "
                               "AND roster='7' AND issued=?", (stamp,)).fetchone()[0],
                    snapshot_before)
                self.assertEqual(
                    db.execute("SELECT * FROM lock_in_decisions WHERE decision_id=?",
                               (decision_id,)).fetchone(),
                    decision_row_before)
                listed = lock_in.list_decisions(
                    db, league="1", roster="7", decision_id=decision_id)
                item = listed["decisions"][0]
                self.assertEqual([history["gradeStatus"]
                                  for history in item["results"]],
                                 ["pending", "graded"])
                self.assertEqual(item["week"], 8)
                self.assertEqual(item["gameIds"], [game_id])
                self.assertEqual(item["odds"], decision["odds"])
                self.assertEqual(item["gameInputs"], decision["gameInputs"])
                self.assertEqual(item["latestResult"]["gradeStatus"], "graded")
                summary = listed["summary"]
                self.assertEqual(summary["weeklyGradeStatusCounts"]["graded"], 1)
                self.assertEqual(summary["singleGameGradeStatusCounts"]["graded"], 1)
                self.assertEqual(summary["resolutionStatusCounts"].get("verified"), 1)
                self.assertEqual(summary["flagCounts"], {})
            finally:
                db.close()

    def test_lock_in_cross_week_move_excluded_weekly_single_graded_and_evidence_history(self):
        with TemporaryDirectory() as tmp:
            game_id = "0022600805"
            stamp = "2026-12-10T10:00:00+00:00"

            def run_cross_week(name, game_extra, schedule_extra, expect_graded,
                               expect_source=None):
                db = connect(Path(tmp) / f"cross-{name}.db")
                try:
                    store_test_boundaries(db)
                    store_schedule_test_revision(db, [
                        schedule_test_game(game_id, date="2026-12-12",
                                           tipoff="2026-12-12T22:00:00Z",
                                           week=8),
                    ], "2026-12-01T00:00:00Z",
                        source="sleeper_matchup_calendar")
                    store_test_boundaries(
                        db, known_from="2026-12-11T00:00:00Z", rows=[
                            {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                             "endAt": "2026-12-12T00:00:00Z",
                             "verified": True},
                            {"week": 9, "startAt": "2026-12-12T00:00:00Z",
                             "endAt": "2026-12-21T00:00:00Z",
                             "verified": True},
                        ])
                    store_schedule_test_revision(db, [
                        schedule_test_game(
                            game_id, date="2026-12-12",
                            tipoff="2026-12-12T22:00:00Z",
                            verified="2026-12-12T22:00:00Z",
                            week=8, **schedule_extra),
                    ], "2026-12-11T12:00:00Z", source="nba_official_record")
                    game = lock_game(
                        game_id, week=8, day="2026-12-12",
                        tipoff="2026-12-12T22:00:00Z", draws=(10, 30),
                        issued_at=stamp)
                    game.update(game_extra)
                    lock_save_snapshot(db, stamp, lock_snapshot(stamp, {
                        "p1": [game],
                    }))
                    decision = lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at="2026-12-10T12:00:00+00:00",
                        score_to_beat=20, game_ids=game_id,
                        eligibility_source="sleeper_verified",
                        now="2026-12-10T12:00:00+00:00")
                    _save_appearances(db, [
                        lock_appearance(game_id, "2026-12-12", player="p1",
                                        pts=25),
                    ], "2026-12-13T00:00:00+00:00")
                    resolved = schedule.resolve_game(
                        db, "1", game_id, saved={
                            "date": "2026-12-12", "week": 8,
                            "tipoff": "2026-12-12T22:00:00Z"}, actual=True)
                    self.assertEqual(resolved["savedWeek"], 8)
                    self.assertEqual(resolved["resolvedWeek"], 9)
                    self.assertTrue(resolved["weekAssignmentChanged"])
                    self.assertTrue(resolved["weekAssignmentVerified"])
                    self.assertFalse(resolved["changedBoundaryAssignment"])
                    self.assertEqual(resolved["resolutionStatus"], "verified")
                    self.assertTrue(resolved["timingVerified"])
                    self.assertTrue(resolved["disputedMove"])
                    if name == "schedule_official":
                        self.assertTrue(resolved["weeklyEligibilityVerified"])
                        self.assertEqual(resolved["weeklyEligibilitySource"],
                                         "nba_official_schedule")
                    else:
                        self.assertFalse(resolved["weeklyEligibilityVerified"])
                    result = lock_in.finalize(
                        db, decision["decisionId"],
                        now="2026-12-13T01:00:00+00:00")
                    self.assertTrue(result["appended"])
                    game_result = result["games"][0]
                    single = result["singleGame"][0]
                    self.assertEqual(single["gradeStatus"], "graded")
                    self.assertEqual(single["reason"], "graded")
                    self.assertTrue(single["graded"])
                    self.assertTrue(single["beat"])
                    self.assertEqual(game_result["resolutionReason"], "graded")
                    self.assertEqual(game_result["singleGameGradeStatus"], "graded")
                    if expect_graded:
                        self.assertEqual(result["gradeStatus"], "graded")
                        self.assertEqual(result["reason"], "graded")
                        self.assertTrue(result["beat"])
                        self.assertEqual(result["weekly"]["beat"], True)
                        self.assertEqual(result["weekly"]["realizedBestFpts"], 25.0)
                        self.assertFalse(
                            result["flags"]["movedOutsideDecisionWeek"])
                        self.assertTrue(
                            game_result["authoritativeWeeklyEligibility"])
                        self.assertEqual(game_result["weeklyEligibilitySource"],
                                         expect_source)
                        self.assertTrue(game_result["movedOutsideDecisionWeek"])
                        self.assertFalse(game_result["crossWeekExcluded"])
                        self.assertEqual(result["movedOutsideDecisionWeekGameIds"], [])
                        provenance = result["weekly"]["provenance"]
                        self.assertEqual(
                            provenance["authoritativeWeeklyEligibilityGameIds"],
                            [game_id])
                        self.assertEqual(provenance["crossWeekExcludedGameIds"], [])
                    else:
                        self.assertEqual(result["gradeStatus"], "excluded")
                        self.assertEqual(result["reason"],
                                         "moved_outside_decision_week")
                        self.assertIsNone(result["beat"])
                        self.assertIsNone(result["weekly"]["beat"])
                        self.assertIsNone(result["weekly"]["realizedBestFpts"])
                        self.assertTrue(
                            result["flags"]["movedOutsideDecisionWeek"])
                        self.assertEqual(result["reasonCodes"],
                                         ["moved_outside_decision_week"])
                        self.assertFalse(
                            game_result["authoritativeWeeklyEligibility"])
                        self.assertTrue(game_result["movedOutsideDecisionWeek"])
                        self.assertTrue(game_result["crossWeekExcluded"])
                        self.assertEqual(result["movedOutsideDecisionWeekGameIds"],
                                         [game_id])
                        provenance = result["weekly"]["provenance"]
                        self.assertEqual(
                            provenance["authoritativeWeeklyEligibilityGameIds"],
                            [])
                        self.assertEqual(provenance["crossWeekExcludedGameIds"],
                                         [game_id])
                    self.assertEqual(result["decision"]["week"], 8)
                    self.assertEqual(result["decision"]["gameIds"], [game_id])
                    self.assertEqual(result["decision"]["odds"], decision["odds"])
                    return decision
                finally:
                    db.close()

            run_cross_week("none", {}, {}, False)
            run_cross_week("user", {
                "weeklyEligibilityVerified": True,
                "weeklyEligibilitySource": "user_entered",
            }, {
                "weeklyEligibilityVerified": True,
                "weeklyEligibilitySource": "user_entered",
            }, False)
            run_cross_week("bare", {
                "authoritativeWeeklyEligibility": True,
            }, {}, False)
            run_cross_week("decision_verified", {
                "weeklyEligibilityVerified": True,
                "weeklyEligibilitySource": "sleeper_verified",
                "weeklyEligibilityEvidence": {
                    "source": "sleeper_verified", "note": "fixture"},
            }, {}, True, "sleeper_verified")
            run_cross_week("schedule_official", {}, {
                "weeklyEligibilityVerified": True,
                "weeklyEligibilitySource": "nba_official_schedule",
                "weeklyEligibilityEvidence": {
                    "source": "nba_official_schedule"},
            }, True, "nba_official_schedule")

            # New authoritative evidence appends a graded result after an
            # earlier excluded weekly result without rewriting history.
            db = connect(Path(tmp) / "cross-transition.db")
            try:
                store_test_boundaries(db)
                store_schedule_test_revision(db, [
                    schedule_test_game(game_id, date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z", week=8),
                ], "2026-12-01T00:00:00Z", source="sleeper_matchup_calendar")
                store_test_boundaries(
                    db, known_from="2026-12-11T00:00:00Z", rows=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-12T00:00:00Z", "verified": True},
                        {"week": 9, "startAt": "2026-12-12T00:00:00Z",
                         "endAt": "2026-12-21T00:00:00Z", "verified": True},
                    ])
                store_schedule_test_revision(db, [
                    schedule_test_game(game_id, date="2026-12-12",
                                       tipoff="2026-12-12T22:00:00Z",
                                       verified="2026-12-12T22:00:00Z", week=8),
                ], "2026-12-11T12:00:00Z", source="nba_official_record")
                lock_save_snapshot(db, stamp, lock_snapshot(stamp, {
                    "p1": [lock_game(game_id, week=8, day="2026-12-12",
                                     tipoff="2026-12-12T22:00:00Z",
                                     draws=(10, 30), issued_at=stamp)],
                }))
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                _save_appearances(db, [
                    lock_appearance(game_id, "2026-12-12", player="p1", pts=25),
                ], "2026-12-13T00:00:00+00:00")
                first = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T01:00:00+00:00")
                self.assertEqual(first["gradeStatus"], "excluded")
                self.assertEqual(first["reason"], "moved_outside_decision_week")
                self.assertTrue(first["appended"])
                store_schedule_test_revision(db, [
                    schedule_test_game(
                        game_id, date="2026-12-12",
                        tipoff="2026-12-12T22:00:00Z",
                        verified="2026-12-12T22:00:00Z", week=8,
                        weeklyEligibilityVerified=True,
                        weeklyEligibilitySource="nba_official_schedule",
                        weeklyEligibilityEvidence={
                            "source": "nba_official_schedule"}),
                ], "2026-12-13T02:00:00Z", source="nba_official_record")
                second = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T03:00:00+00:00")
                self.assertTrue(second["appended"])
                self.assertEqual(second["gradeStatus"], "graded")
                self.assertTrue(second["beat"])
                self.assertTrue(
                    second["games"][0]["authoritativeWeeklyEligibility"])
                repeat = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T04:00:00+00:00")
                self.assertFalse(repeat["appended"])
                listed = lock_in.list_decisions(
                    db, league="1", roster="7",
                    decision_id=decision["decisionId"])
                item = listed["decisions"][0]
                self.assertEqual([history["gradeStatus"]
                                  for history in item["results"]],
                                 ["excluded", "graded"])
                self.assertEqual([history["reason"]
                                  for history in item["results"]],
                                 ["moved_outside_decision_week", "graded"])
                self.assertIsNone(item["results"][0]["beat"])
                self.assertEqual(item["odds"], decision["odds"])
            finally:
                db.close()

    def test_lock_in_timing_validation_equality_and_utc_offsets(self):
        with TemporaryDirectory() as tmp:
            game_id = "0022600805"

            def timing_case(name, saved_tipoff, verified_tipoff,
                            forecast_issued, decision_at):
                db = connect(Path(tmp) / f"timing-{name}.db")
                try:
                    store_test_boundaries(db)
                    store_schedule_test_revision(db, [
                        schedule_test_game(game_id, date="2026-12-11",
                                           tipoff="2026-12-11T18:00:00Z",
                                           week=8),
                    ], "2026-12-09T00:00:00Z",
                        source="sleeper_matchup_calendar")
                    store_schedule_test_revision(db, [
                        schedule_test_game(game_id, date="2026-12-11",
                                           tipoff="2026-12-11T18:00:00Z",
                                           verified=verified_tipoff, week=8),
                    ], "2026-12-12T00:00:00Z", source="nba_official_record")
                    lock_save_snapshot(db, forecast_issued, lock_snapshot(
                        forecast_issued, {
                            "p1": [lock_game(
                                game_id, week=8, day="2026-12-11",
                                tipoff=saved_tipoff, draws=(10, 30),
                                issued_at=forecast_issued)],
                        }))
                    decision = lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at=decision_at, score_to_beat=20,
                        game_ids=game_id, eligibility_source="sleeper_verified",
                        now=decision_at)
                    _save_appearances(db, [
                        lock_appearance(game_id, "2026-12-11", player="p1",
                                        pts=25),
                    ], "2026-12-13T00:00:00+00:00")
                    result = lock_in.finalize(
                        db, decision["decisionId"],
                        now="2026-12-13T01:00:00+00:00")
                    return decision, result
                finally:
                    db.close()

            decision, result = timing_case(
                "decision_after", "2026-12-11T18:00:00Z",
                "2026-12-11T13:00:00Z", "2026-12-10T10:00:00Z",
                "2026-12-11T14:00:00Z")
            self.assertEqual(decision["decisionAt"],
                             "2026-12-11T14:00:00+00:00")
            self.assertEqual(result["gradeStatus"], "excluded")
            self.assertEqual(result["reason"], "decision_after_tipoff")
            self.assertFalse(result["flags"]["forecastAfterTipoff"])
            self.assertTrue(result["flags"]["decisionAfterTipoff"])
            self.assertEqual(result["reasonCodes"], ["decision_after_tipoff"])
            game = result["games"][0]
            self.assertEqual(game["resolvedTipoff"], "2026-12-11T13:00:00+00:00")
            self.assertEqual(game["leadHours"], 27.0)
            self.assertTrue(game["timingVerified"])
            self.assertFalse(game["forecastAfterTipoff"])
            self.assertTrue(game["decisionAfterTipoff"])
            self.assertEqual(game["resolutionReason"], "decision_after_tipoff")
            self.assertEqual(game["singleGameReason"], "decision_after_tipoff")
            self.assertFalse(result["singleGame"][0]["graded"])
            timing = game["provenance"]["timing"]
            self.assertEqual(timing["resolvedTipoff"],
                             "2026-12-11T13:00:00+00:00")
            self.assertEqual(timing["tipoffSource"], "verified_actual_start")
            self.assertTrue(timing["timingVerified"])
            self.assertFalse(timing["equalityIneligible"])

            decision, result = timing_case(
                "decision_equal", "2026-12-11T18:00:00Z",
                "2026-12-11T12:00:00Z", "2026-12-10T10:00:00Z",
                "2026-12-11T12:00:00Z")
            self.assertEqual(decision["decisionAt"],
                             "2026-12-11T12:00:00+00:00")
            self.assertEqual(result["gradeStatus"], "excluded")
            self.assertEqual(result["reason"], "decision_after_tipoff")
            self.assertTrue(result["flags"]["decisionAfterTipoff"])
            game = result["games"][0]
            self.assertEqual(game["resolvedTipoff"], "2026-12-11T12:00:00+00:00")
            self.assertEqual(game["leadHours"], 26.0)
            self.assertTrue(game["decisionAfterTipoff"])
            self.assertTrue(
                game["provenance"]["timing"]["equalityIneligible"])
            self.assertEqual(game["singleGameReason"], "decision_after_tipoff")

            decision, result = timing_case(
                "forecast_equal", "2026-12-11T18:00:00Z",
                "2026-12-11T12:00:00Z", "2026-12-11T12:00:00Z",
                "2026-12-11T13:00:00Z")
            self.assertEqual(decision["forecastIssuedAt"],
                             "2026-12-11T12:00:00+00:00")
            self.assertEqual(result["gradeStatus"], "excluded")
            self.assertEqual(result["reason"], "forecast_after_tipoff")
            self.assertTrue(result["flags"]["forecastAfterTipoff"])
            self.assertTrue(result["flags"]["decisionAfterTipoff"])
            self.assertEqual(result["reasonCodes"], [
                "forecast_after_tipoff", "decision_after_tipoff"])
            game = result["games"][0]
            self.assertEqual(game["leadHours"], 0.0)
            self.assertTrue(game["forecastAfterTipoff"])
            self.assertTrue(game["decisionAfterTipoff"])
            timing = game["provenance"]["timing"]
            self.assertEqual(timing["leadHours"], 0.0)
            self.assertTrue(timing["forecastAfterTipoff"])
            self.assertTrue(timing["decisionAfterTipoff"])
            self.assertTrue(timing["equalityIneligible"])
            self.assertEqual(game["singleGameReason"], "forecast_after_tipoff")

            decision, result = timing_case(
                "utc_same_instant", "2026-12-11T13:00:00-05:00",
                "2026-12-11T18:00:00Z", "2026-12-11T07:00:00-05:00",
                "2026-12-11T08:00:00-05:00")
            self.assertEqual(decision["forecastIssuedAt"],
                             "2026-12-11T12:00:00+00:00")
            self.assertEqual(decision["decisionAt"],
                             "2026-12-11T13:00:00+00:00")
            self.assertEqual(result["gradeStatus"], "graded")
            self.assertTrue(result["beat"])
            game = result["games"][0]
            self.assertEqual(game["savedTipoff"],
                             "2026-12-11T18:00:00+00:00")
            self.assertEqual(game["resolvedTipoff"],
                             "2026-12-11T18:00:00+00:00")
            self.assertEqual(game["leadHours"], 6.0)
            self.assertTrue(game["timingVerified"])
            self.assertFalse(game["forecastAfterTipoff"])
            self.assertFalse(game["decisionAfterTipoff"])
            self.assertFalse(game["disputedMove"])
            timing = game["provenance"]["timing"]
            self.assertFalse(timing["forecastAfterTipoff"])
            self.assertFalse(timing["decisionAfterTipoff"])
            self.assertFalse(timing["equalityIneligible"])
            self.assertTrue(result["singleGame"][0]["graded"])

            decision, result = timing_case(
                "utc_equal_diff_zone", "2026-12-11T20:00:00-05:00",
                "2026-12-11T18:00:00Z", "2026-12-11T13:00:00-05:00",
                "2026-12-11T14:00:00-05:00")
            self.assertEqual(decision["forecastIssuedAt"],
                             "2026-12-11T18:00:00+00:00")
            self.assertEqual(decision["decisionAt"],
                             "2026-12-11T19:00:00+00:00")
            self.assertEqual(result["gradeStatus"], "excluded")
            self.assertEqual(result["reason"], "forecast_after_tipoff")
            self.assertTrue(result["flags"]["forecastAfterTipoff"])
            self.assertTrue(result["flags"]["decisionAfterTipoff"])
            game = result["games"][0]
            self.assertEqual(game["savedTipoff"],
                             "2026-12-12T01:00:00+00:00")
            self.assertEqual(game["resolvedTipoff"],
                             "2026-12-11T18:00:00+00:00")
            self.assertEqual(game["leadHours"], 0.0)
            self.assertTrue(game["disputedMove"])
            self.assertTrue(game["forecastAfterTipoff"])
            self.assertTrue(game["decisionAfterTipoff"])
            timing = game["provenance"]["timing"]
            self.assertTrue(timing["equalityIneligible"])
            self.assertEqual(game["singleGameReason"], "forecast_after_tipoff")

    def test_lock_in_missing_tipoff_cancellation_and_user_vs_verified_eligibility(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "statuses.db")
            try:
                store_test_boundaries(db)
                store_schedule_test_revision(db, [
                    schedule_test_game("0022600805", date="2026-12-11",
                                       tipoff="2026-12-11T22:00:00Z", week=8,
                                       home="MIA", away="CHI", home_team="10",
                                       away_team="11"),
                    schedule_test_game("0022600810", date="2026-12-12",
                                       tipoff=None, week=8, home="BOS",
                                       away="NYK", home_team="12",
                                       away_team="13", postponed=True,
                                       postponedStatus="P"),
                    schedule_test_game("0022600811", date="2026-12-13",
                                       tipoff="2026-12-13T22:00:00Z", week=8,
                                       home="DEN", away="LAL", home_team="14",
                                       away_team="15", postponedStatus="C"),
                    schedule_test_game("0022600812", date="2026-12-11",
                                       tipoff=None, week=8, home="GSW",
                                       away="PHX", home_team="16",
                                       away_team="17"),
                ], "2026-12-10T00:00:00Z", source="nba_official_schedule")
                stamp = "2026-12-10T10:00:00+00:00"
                lock_save_snapshot(db, stamp, lock_snapshot(stamp, {
                    "p1": [
                        lock_game("0022600805", week=8, day="2026-12-11",
                                  tipoff="2026-12-11T22:00:00Z",
                                  draws=(10, 30), issued_at=stamp),
                        lock_game("0022600810", week=8, day="2026-12-12",
                                  tipoff="2026-12-12T22:00:00Z",
                                  draws=(10, 30), issued_at=stamp),
                        lock_game("0022600811", week=8, day="2026-12-13",
                                  tipoff="2026-12-13T22:00:00Z",
                                  draws=(10, 30), issued_at=stamp),
                        lock_game("0022600812", week=8, day="2026-12-11",
                                  tipoff="2026-12-11T22:00:00Z",
                                  draws=(10, 30), issued_at=stamp),
                    ],
                }))
                user_decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="0022600805",
                    eligibility_source="user_entered",
                    now="2026-12-10T12:00:00+00:00")
                verified_decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:01:00+00:00",
                    score_to_beat=20, game_ids="0022600805",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:01:00+00:00")
                mixed_decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:02:00+00:00",
                    score_to_beat=20,
                    game_ids="0022600805,0022600810,0022600811,0022600812",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:02:00+00:00")
                missing_decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:03:00+00:00",
                    score_to_beat=20, game_ids="0022600812",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:03:00+00:00")
                _save_appearances(db, [
                    lock_appearance("0022600805", "2026-12-11",
                                    player="p1", pts=25),
                    lock_appearance("0022600810", "2026-12-12",
                                    player="p1", pts=25),
                ], "2026-12-12T06:00:00+00:00")

                user = lock_in.finalize(
                    db, user_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(user["gradeStatus"], "excluded")
                self.assertEqual(user["reason"], "unverifiable_eligibility")
                self.assertTrue(user["flags"]["unverifiableEligibility"])
                self.assertIsNone(user["beat"])
                self.assertEqual(user["reasonCodes"],
                                 ["unverifiable_eligibility"])
                self.assertEqual(user["weekly"]["reason"],
                                 "unverifiable_eligibility")
                self.assertEqual(user["singleGame"][0]["gradeStatus"],
                                 "excluded")
                self.assertEqual(user["singleGame"][0]["reason"],
                                 "unverifiable_eligibility")
                user_game = user["games"][0]
                self.assertEqual(user_game["resolutionStatus"],
                                 "scheduled_time_fallback")
                self.assertEqual(user_game["resolutionReason"],
                                 "unverifiable_eligibility")
                self.assertEqual(user_game["singleGameGradeStatus"], "excluded")
                self.assertEqual(user_game["singleGameReason"],
                                 "unverifiable_eligibility")
                self.assertFalse(user_game["timingVerified"])
                self.assertEqual(user_game["resolvedTipoff"],
                                 "2026-12-11T22:00:00+00:00")

                verified = lock_in.finalize(
                    db, verified_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(verified["gradeStatus"], "graded")
                self.assertEqual(verified["reason"], "graded")
                self.assertTrue(verified["beat"])
                self.assertTrue(verified["weekly"]["beat"])
                self.assertEqual(verified["weekly"]["realizedBestFpts"], 25.0)
                self.assertEqual(verified["singleGame"][0]["gradeStatus"],
                                 "graded")
                self.assertTrue(verified["singleGame"][0]["graded"])
                verified_game = verified["games"][0]
                self.assertEqual(verified_game["resolutionStatus"],
                                 "scheduled_time_fallback")
                self.assertEqual(verified_game["resolutionReason"], "graded")
                self.assertEqual(verified_game["singleGameGradeStatus"], "graded")
                self.assertEqual(verified_game["singleGameReason"], "graded")
                self.assertFalse(verified_game["timingVerified"])
                self.assertFalse(verified_game["disputedMove"])
                self.assertEqual(verified_game["resolvedTipoff"],
                                 "2026-12-11T22:00:00+00:00")
                self.assertFalse(any(verified["flags"].values()))

                mixed = lock_in.finalize(
                    db, mixed_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(mixed["gradeStatus"], "excluded")
                self.assertEqual(mixed["reason"], "game_cancelled")
                self.assertTrue(mixed["flags"]["gameCancelled"])
                self.assertTrue(mixed["flags"]["incompleteResults"])
                self.assertTrue(
                    mixed["flags"]["reschedulePendingVerification"])
                self.assertFalse(mixed["flags"]["nonAppearance"])
                self.assertEqual(mixed["reasonCodes"], [
                    "game_cancelled", "pending_final",
                    "reschedule_pending_verification"])
                self.assertEqual(mixed["cancelledGameIds"], ["0022600811"])
                self.assertEqual(mixed["missingGameIds"], ["0022600812"])
                self.assertEqual(mixed["playedGameIds"],
                                 ["0022600805", "0022600810"])
                singles = {item["gameId"]: item
                           for item in mixed["singleGame"]}
                self.assertEqual(
                    (singles["0022600805"]["gradeStatus"],
                     singles["0022600805"]["reason"],
                     singles["0022600805"]["graded"],
                     singles["0022600805"]["beat"]),
                    ("graded", "graded", True, True))
                self.assertEqual(
                    (singles["0022600810"]["gradeStatus"],
                     singles["0022600810"]["reason"],
                     singles["0022600810"]["graded"]),
                    ("pending", "reschedule_pending_verification", False))
                self.assertEqual(
                    (singles["0022600811"]["gradeStatus"],
                     singles["0022600811"]["reason"],
                     singles["0022600811"]["graded"],
                     singles["0022600811"]["beat"]),
                    ("excluded", "game_cancelled", False, None))
                self.assertEqual(
                    (singles["0022600812"]["gradeStatus"],
                     singles["0022600812"]["reason"],
                     singles["0022600812"]["graded"],
                     singles["0022600812"]["beat"]),
                    ("pending", "pending_final", False, None))
                games = {item["gameId"]: item for item in mixed["games"]}
                self.assertEqual(
                    (games["0022600805"]["resolutionStatus"],
                     games["0022600805"]["resolutionReason"],
                     games["0022600805"]["singleGameGradeStatus"],
                     games["0022600805"]["singleGameReason"],
                     games["0022600805"]["timingVerified"]),
                    ("scheduled_time_fallback", "graded", "graded",
                     "graded", False))
                self.assertEqual(
                    (games["0022600810"]["resolutionStatus"],
                     games["0022600810"]["resolutionReason"],
                     games["0022600810"]["singleGameGradeStatus"],
                     games["0022600810"]["singleGameReason"],
                     games["0022600810"]["resolvedTipoff"],
                     games["0022600810"]["tipoffSource"],
                     games["0022600810"]["scheduledTipoff"]),
                    ("postponed_unresolved", "postponed_unresolved",
                     "pending", "reschedule_pending_verification",
                     None, "missing", None))
                self.assertTrue(games["0022600810"]["postponed"])
                self.assertFalse(games["0022600810"]["cancelled"])
                self.assertEqual(
                    (games["0022600811"]["resolutionStatus"],
                     games["0022600811"]["resolutionReason"],
                     games["0022600811"]["singleGameGradeStatus"],
                     games["0022600811"]["singleGameReason"]),
                    ("cancelled", "cancelled", "excluded",
                     "game_cancelled"))
                self.assertTrue(games["0022600811"]["cancelled"])
                self.assertEqual(
                    (games["0022600812"]["status"],
                     games["0022600812"]["resolutionStatus"],
                     games["0022600812"]["resolutionReason"],
                     games["0022600812"]["singleGameGradeStatus"],
                     games["0022600812"]["singleGameReason"],
                     games["0022600812"]["resolvedTipoff"],
                     games["0022600812"]["tipoffSource"]),
                    ("unknown", "missing_tipoff", "pending_final",
                     "pending", "pending_final", None, "missing"))

                # A missing actual start with a final still stays pending
                # instead of grading against the saved snapshot tipoff.
                _save_appearances(db, [
                    lock_appearance("0022600812", "2026-12-11",
                                    player="p1", pts=25),
                ], "2026-12-12T07:00:00+00:00")
                missing = lock_in.finalize(
                    db, missing_decision["decisionId"],
                    now="2026-12-13T00:01:00+00:00")
                self.assertEqual(missing["gradeStatus"], "pending")
                self.assertEqual(missing["reason"],
                                 "reschedule_pending_verification")
                self.assertTrue(
                    missing["flags"]["reschedulePendingVerification"])
                self.assertEqual(missing["reasonCodes"],
                                 ["reschedule_pending_verification"])
                self.assertEqual(missing["missingGameIds"], [])
                missing_game = missing["games"][0]
                self.assertEqual(missing_game["status"], "played")
                self.assertEqual(missing_game["realizedFpts"], 25.0)
                self.assertEqual(missing_game["resolutionStatus"],
                                 "missing_tipoff")
                self.assertEqual(missing_game["resolutionReason"],
                                 "missing_tipoff")
                self.assertIsNone(missing_game["resolvedTipoff"])
                self.assertEqual(missing_game["savedTipoff"],
                                 "2026-12-11T22:00:00+00:00")
                self.assertEqual(missing_game["tipoffSource"], "missing")
                self.assertFalse(missing_game["timingVerified"])
                self.assertEqual(missing_game["singleGameGradeStatus"],
                                 "pending")
                self.assertEqual(missing_game["singleGameReason"],
                                 "reschedule_pending_verification")
                self.assertEqual(missing["singleGame"][0]["gradeStatus"],
                                 "pending")
                self.assertIsNone(missing["beat"])
            finally:
                db.close()

    def test_lock_in_mixed_dnp_and_incomplete_keep_independent_single_grades(self):
        with TemporaryDirectory() as tmp:
            for case in ("dnp", "incomplete"):
                db = connect(Path(tmp) / f"mixed-{case}.db")
                try:
                    store_test_boundaries(db)
                    store_schedule_test_revision(db, [
                        schedule_test_game(
                            "0022600805", date="2026-12-11",
                            tipoff="2026-12-11T22:00:00Z",
                            verified="2026-12-11T22:00:00Z", week=8,
                            home="MIA", away="CHI", home_team="10",
                            away_team="11"),
                        schedule_test_game(
                            "0022600806", date="2026-12-12",
                            tipoff="2026-12-12T22:00:00Z",
                            verified="2026-12-12T22:00:00Z", week=8,
                            home="BOS", away="NYK", home_team="12",
                            away_team="13"),
                    ], "2026-12-10T00:00:00Z", source="nba_official_record")
                    stamp = "2026-12-10T10:00:00+00:00"
                    lock_save_snapshot(db, stamp, lock_snapshot(stamp, {
                        "p1": [
                            lock_game("0022600805", week=8, day="2026-12-11",
                                      tipoff="2026-12-11T22:00:00Z",
                                      draws=(10, 30), issued_at=stamp),
                            lock_game("0022600806", week=8, day="2026-12-12",
                                      tipoff="2026-12-12T22:00:00Z",
                                      draws=(10, 30), issued_at=stamp),
                        ],
                    }))
                    decision = lock_in.record(
                        db, league="1", roster="7", player="p1", week=8,
                        decision_at="2026-12-10T12:00:00+00:00",
                        score_to_beat=20,
                        game_ids="0022600805,0022600806",
                        eligibility_source="sleeper_verified",
                        now="2026-12-10T12:00:00+00:00")
                    appearances = [
                        lock_appearance("0022600805", "2026-12-11",
                                        player="p1", pts=25),
                    ]
                    if case == "dnp":
                        appearances.append(lock_appearance(
                            "0022600806", "2026-12-12", player="p1",
                            status="dnp"))
                    _save_appearances(db, appearances,
                                      "2026-12-13T00:00:00+00:00")
                    result = lock_in.finalize(
                        db, decision["decisionId"],
                        now="2026-12-14T00:00:00+00:00")
                    singles = {item["gameId"]: item
                               for item in result["singleGame"]}
                    games = {item["gameId"]: item for item in result["games"]}
                    # The independently gradeable played result stays valid
                    # regardless of the weekly all-selected outcome.
                    self.assertEqual(
                        (singles["0022600805"]["gradeStatus"],
                         singles["0022600805"]["reason"],
                         singles["0022600805"]["graded"],
                         singles["0022600805"]["beat"]),
                        ("graded", "graded", True, True))
                    self.assertEqual(
                        (games["0022600805"]["resolutionReason"],
                         games["0022600805"]["singleGameGradeStatus"],
                         games["0022600805"]["singleGameReason"],
                         games["0022600805"]["timingVerified"]),
                        ("graded", "graded", "graded", True))
                    if case == "dnp":
                        self.assertEqual(result["gradeStatus"], "excluded")
                        self.assertEqual(result["reason"], "non_appearance")
                        self.assertTrue(result["flags"]["nonAppearance"])
                        self.assertIsNone(result["beat"])
                        self.assertIsNone(result["weekly"]["beat"])
                        self.assertIsNone(result["weekly"]["realizedBestFpts"])
                        self.assertEqual(result["nonAppearanceGameIds"],
                                         ["0022600806"])
                        self.assertEqual(
                            (singles["0022600806"]["gradeStatus"],
                             singles["0022600806"]["reason"],
                             singles["0022600806"]["graded"],
                             singles["0022600806"]["beat"]),
                            ("excluded", "non_appearance", False, None))
                        self.assertEqual(
                            (games["0022600806"]["status"],
                             games["0022600806"]["resolutionStatus"],
                             games["0022600806"]["resolutionReason"],
                             games["0022600806"]["singleGameGradeStatus"],
                             games["0022600806"]["singleGameReason"]),
                            ("dnp", "verified", "non_appearance",
                             "excluded", "non_appearance"))
                    else:
                        self.assertEqual(result["gradeStatus"], "pending")
                        self.assertEqual(result["reason"], "pending_final")
                        self.assertTrue(result["flags"]["incompleteResults"])
                        self.assertEqual(result["missingGameIds"],
                                         ["0022600806"])
                        self.assertIsNone(result["beat"])
                        self.assertEqual(
                            (singles["0022600806"]["gradeStatus"],
                             singles["0022600806"]["reason"],
                             singles["0022600806"]["graded"],
                             singles["0022600806"]["beat"]),
                            ("pending", "pending_final", False, None))
                        self.assertEqual(
                            (games["0022600806"]["status"],
                             games["0022600806"]["resolutionStatus"],
                             games["0022600806"]["resolutionReason"],
                             games["0022600806"]["singleGameGradeStatus"],
                             games["0022600806"]["singleGameReason"]),
                            ("unknown", "verified", "pending_final",
                             "pending", "pending_final"))
                        _save_appearances(db, [
                            lock_appearance("0022600806", "2026-12-12",
                                            player="p1", pts=20),
                        ], "2026-12-13T06:00:00+00:00")
                        completed = lock_in.finalize(
                            db, decision["decisionId"],
                            now="2026-12-14T01:00:00+00:00")
                        self.assertTrue(completed["appended"])
                        self.assertEqual(completed["gradeStatus"], "graded")
                        self.assertTrue(completed["beat"])
                        self.assertEqual(completed["weekly"]["realizedBestFpts"],
                                         25.0)
                        completed_singles = {
                            item["gameId"]: item
                            for item in completed["singleGame"]}
                        self.assertTrue(
                            completed_singles["0022600805"]["graded"])
                        self.assertTrue(
                            completed_singles["0022600805"]["beat"])
                        self.assertTrue(
                            completed_singles["0022600806"]["graded"])
                        # FPTS == scoreToBeat is not a strict beat.
                        self.assertFalse(
                            completed_singles["0022600806"]["beat"])
                        repeat = lock_in.finalize(
                            db, decision["decisionId"],
                            now="2026-12-14T02:00:00+00:00")
                        self.assertFalse(repeat["appended"])
                        listed = lock_in.list_decisions(
                            db, league="1", roster="7",
                            decision_id=decision["decisionId"])
                        history = listed["decisions"][0]["results"]
                        self.assertEqual([entry["gradeStatus"]
                                          for entry in history],
                                         ["pending", "graded"])
                        self.assertEqual(len(history), 2)
                finally:
                    db.close()

    def test_lock_in_changed_boundary_pending_and_changed_game_id_identity(self):
        with TemporaryDirectory() as tmp:
            # A provisional boundary revision that moves a verified game's
            # week stays pending with a precise changed-boundary reason.
            db = connect(Path(tmp) / "changed-boundary.db")
            try:
                store_test_boundaries(db)
                game_id = "0022600805"
                store_schedule_test_revision(db, [
                    schedule_test_game(game_id, date="2026-12-13",
                                       tipoff="2026-12-13T18:00:00Z",
                                       week=8),
                ], "2026-12-01T00:00:00Z", source="sleeper_matchup_calendar")
                stamp = "2026-12-10T10:00:00+00:00"
                lock_save_snapshot(db, stamp, lock_snapshot(stamp, {
                    "p1": [lock_game(game_id, week=8, day="2026-12-13",
                                     tipoff="2026-12-13T18:00:00Z",
                                     draws=(10, 30), issued_at=stamp)],
                }))
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                store_schedule_test_revision(db, [
                    schedule_test_game(game_id, date="2026-12-13",
                                       tipoff="2026-12-13T18:00:00Z",
                                       verified="2026-12-13T18:00:00Z",
                                       week=8),
                ], "2026-12-12T00:00:00Z", source="nba_official_record")
                store_test_boundaries(
                    db, known_from="2026-12-14T00:00:00Z",
                    source="sleeper_matchup_boundaries_transcription",
                    verified=False, rows=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-13T00:00:00Z", "verified": False},
                        {"week": 9, "startAt": "2026-12-13T00:00:00Z",
                         "endAt": "2026-12-21T00:00:00Z", "verified": False},
                    ])
                _save_appearances(db, [
                    lock_appearance(game_id, "2026-12-13", player="p1", pts=25),
                ], "2026-12-14T00:00:00+00:00")
                resolved = schedule.resolve_game(
                    db, "1", game_id, saved={
                        "date": "2026-12-13", "week": 8,
                        "tipoff": "2026-12-13T18:00:00Z"}, actual=True)
                self.assertEqual(resolved["savedWeek"], 8)
                self.assertEqual(resolved["resolvedWeek"], 9)
                self.assertEqual(resolved["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries_provisional")
                self.assertFalse(resolved["weekAssignmentVerified"])
                self.assertTrue(resolved["changedBoundaryAssignment"])
                self.assertTrue(resolved["weekAssignmentChanged"])
                self.assertEqual(resolved["resolutionStatus"], "verified")
                self.assertTrue(resolved["timingVerified"])
                self.assertTrue(resolved["disputedMove"])
                result = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-15T00:00:00+00:00")
                self.assertTrue(result["appended"])
                self.assertEqual(result["gradeStatus"], "pending")
                self.assertEqual(result["reason"],
                                 "changed_boundary_assignment")
                self.assertTrue(result["flags"]["changedBoundaryAssignment"])
                self.assertIsNone(result["beat"])
                self.assertEqual(result["reasonCodes"],
                                 ["changed_boundary_assignment"])
                self.assertEqual(result["changedBoundaryGameIds"], [game_id])
                self.assertEqual(
                    result["scheduleVerification"]["changedBoundaryGameIds"],
                    [game_id])
                game = result["games"][0]
                self.assertEqual(game["resolutionStatus"], "verified")
                self.assertEqual(game["resolutionReason"],
                                 "changed_boundary_assignment")
                self.assertEqual(game["singleGameGradeStatus"], "pending")
                self.assertEqual(game["singleGameReason"],
                                 "changed_boundary_assignment")
                self.assertTrue(game["changedBoundaryAssignment"])
                self.assertFalse(game["weekAssignmentVerified"])
                self.assertTrue(game["timingVerified"])
                self.assertTrue(game["disputedMove"])
                updated = update_scorecard(db, "1", now=utc())
                self.assertEqual(updated["written"], 0)
                self.assertEqual(scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(scorecard(db, "1")["exclusionReasons"],
                                 {"changed_boundary_assignment": 1})
                self.assertEqual(evaluate(db, "1")["exclusionReasons"],
                                 {"changed_boundary_assignment": 1})
            finally:
                db.close()

            # A changed game ID matched only by team/date is not sufficient;
            # explicit verified replacement evidence unlocks grading.
            db = connect(Path(tmp) / "identity.db")
            try:
                store_test_boundaries(db)
                game_id = "0022600805"
                replacement = "0022600899"
                store_schedule_test_revision(db, [
                    schedule_test_game(game_id, date="2026-12-11",
                                       tipoff="2026-12-11T22:00:00Z",
                                       week=8),
                ], "2026-12-01T00:00:00Z", source="nba_official_schedule")
                stamp = "2026-12-10T10:00:00+00:00"
                lock_save_snapshot(db, stamp, lock_snapshot(stamp, {
                    "p1": [lock_game(game_id, week=8, day="2026-12-11",
                                     tipoff="2026-12-11T22:00:00Z",
                                     draws=(10, 30), issued_at=stamp)],
                }))
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                _save_appearances(db, [
                    lock_appearance(game_id, "2026-12-11", player="p1", pts=10),
                ], "2026-12-12T00:00:00+00:00")
                store_schedule_test_revision(db, [
                    schedule_test_game(
                        replacement, date="2026-12-11",
                        tipoff="2026-12-11T22:00:00Z",
                        verified="2026-12-11T22:00:00Z", week=8),
                ], "2026-12-10T12:00:00Z", source="nba_official_record")
                pending = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertTrue(pending["appended"])
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "identity_unverified")
                self.assertTrue(pending["flags"]["identityUnverified"])
                self.assertEqual(pending["identityUnverifiedGameIds"], [game_id])
                self.assertEqual(pending["reasonCodes"], ["identity_unverified"])
                pending_game = pending["games"][0]
                self.assertEqual(pending_game["resolvedGameId"], replacement)
                self.assertFalse(pending_game["identityVerified"])
                self.assertTrue(pending_game["changedGameId"])
                self.assertEqual(pending_game["resolutionStatus"],
                                 "identity_unverified")
                self.assertEqual(pending_game["resolutionReason"],
                                 "identity_unverified")
                self.assertEqual(pending_game["singleGameGradeStatus"],
                                 "pending")
                self.assertEqual(pending_game["singleGameReason"],
                                 "identity_unverified")
                self.assertEqual(
                    pending_game["provenance"]["identity"]["identityStatus"],
                    "unverified_alias")
                self.assertEqual(
                    pending_game["provenance"]["identity"]["identitySource"],
                    "nba_official_record")
                self.assertEqual(
                    pending_game["provenance"]["identity"]["identityEvidence"]
                    ["matchBasis"], "team_and_date_only")
                self.assertEqual(pending["singleGame"][0]["gradeStatus"],
                                 "pending")

                store_schedule_test_revision(db, [
                    schedule_test_game(
                        replacement, date="2026-12-11",
                        tipoff="2026-12-11T22:00:00Z",
                        verified="2026-12-11T22:00:00Z", week=8,
                        replacesGameId=game_id),
                ], "2026-12-12T00:00:00Z", source="nba_official_record")
                _save_appearances(db, [
                    lock_appearance(replacement, "2026-12-11",
                                    player="p1", pts=25),
                ], "2026-12-12T06:00:00+00:00")
                graded = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T01:00:00+00:00")
                self.assertTrue(graded["appended"])
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertEqual(graded["reason"], "graded")
                self.assertTrue(graded["beat"])
                self.assertEqual(graded["weekly"]["realizedBestFpts"], 25.0)
                graded_game = graded["games"][0]
                self.assertEqual(graded_game["gameId"], game_id)
                self.assertEqual(graded_game["resolvedGameId"], replacement)
                self.assertTrue(graded_game["changedGameId"])
                self.assertTrue(graded_game["identityVerified"])
                self.assertEqual(graded_game["resolutionStatus"], "verified")
                self.assertEqual(graded_game["resolutionReason"], "graded")
                self.assertEqual(graded_game["singleGameGradeStatus"], "graded")
                self.assertEqual(graded_game["singleGameReason"], "graded")
                self.assertEqual(
                    graded_game["provenance"]["identity"]["identityStatus"],
                    "verified_alias")
                self.assertEqual(graded["singleGame"][0]["gradeStatus"], "graded")
                self.assertEqual(graded["singleGame"][0]["gameId"], game_id)
                self.assertTrue(graded["singleGame"][0]["beat"])
                listed = lock_in.list_decisions(
                    db, league="1", roster="7",
                    decision_id=decision["decisionId"])
                history = listed["decisions"][0]["results"]
                self.assertEqual([entry["gradeStatus"] for entry in history],
                                 ["pending", "graded"])
                self.assertEqual(history[0]["reason"], "identity_unverified")
                self.assertEqual(listed["decisions"][0]["odds"], decision["odds"])
                updated = update_scorecard(db, "1", now=utc())
                self.assertEqual(updated["written"], 1)
                self.assertEqual(scorecard(db, "1")["recordCount"], 1)
                self.assertEqual(scorecard(db, "1")["exclusionReasons"], {})
                evaluated = evaluate(db, "1")
                self.assertEqual(evaluated["exclusionReasons"], {})
                self.assertEqual(evaluated["models"][0]["playedGames"], 1)
                rows = db.execute(
                    "SELECT player,game,date,week,actual_fpts "
                    "FROM scorecard_records WHERE league='1'").fetchall()
                self.assertEqual(rows, [
                    ("p1", game_id, "2026-12-11", 8, 25.0)])
            finally:
                db.close()

    def test_task2_cli_api_shared_resolver_and_snapshot_expiry_immutability(self):
        import http.client
        import threading
        from http.server import ThreadingHTTPServer

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "task2-integration.db"
            db = connect(path)
            try:
                fixtures = Path(__file__).with_name("fixtures") / "task5"
                schedule.load_fixture(
                    db, fixtures / "nba_schedule_raw.json",
                    known_from="2026-12-01T00:00:00Z")
                schedule.load_fixture(
                    db, fixtures / "nba_schedule_raw_rev2.json",
                    known_from="2026-12-14T12:00:00Z")
                official = load_task5_fixture("nba_schedule_raw_rev2.json")
                for game_date in official["leagueSchedule"]["gameDates"]:
                    for game in game_date["games"]:
                        if game.get("gameId") == "0022600805":
                            game["verifiedTipoff"] = "2026-12-15T22:00:00Z"
                schedule.store_schedule_revision(
                    db, official, source="nba_official_record",
                    known_from="2026-12-16T00:00:00Z")
                schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-14T00:00:00Z", "verified": True},
                        {"week": 9, "startAt": "2026-12-14T00:00:00Z",
                         "endAt": "2026-12-21T00:00:00Z", "verified": True},
                    ], known_from="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                s1 = "2026-12-10T10:00:00+00:00"
                s2 = "2026-12-10T00:00:00+00:00"
                s3 = "2026-12-15T00:00:00+00:00"
                lock_save_snapshot(db, s1, lock_snapshot(s1, {
                    "p1": [lock_game("0022600805", week=8, day="2026-12-12",
                                     tipoff="2026-12-12T22:00:00Z",
                                     draws=(10, 30), issued_at=s1)],
                }))
                lock_save_snapshot(db, s2, lock_snapshot(s2, {
                    "p2": [lock_game("0022600806", week=8, day="2026-12-11",
                                     tipoff="2026-12-11T23:00:00Z",
                                     draws=(10, 30), issued_at=s2)],
                }))
                lock_save_snapshot(db, s3, lock_snapshot(s3, {
                    "p3": [lock_game("0022600902", week=9, day="2026-12-16",
                                     tipoff="2026-12-16T23:00:00Z",
                                     draws=(10, 30), issued_at=s3)],
                }))
                _save_appearances(db, [
                    lock_appearance("0022600805", "2026-12-15",
                                    player="p1", pts=25),
                    lock_appearance("0022600806", "2026-12-12",
                                    player="p2", pts=25),
                    lock_appearance("0022600902", "2026-12-16",
                                    player="p3", pts=25),
                ], "2026-12-17T00:00:00+00:00")
                db.commit()
                snapshot_before = db.execute(
                    "SELECT roster,issued,body FROM snapshots "
                    "ORDER BY roster,issued").fetchall()
                self.assertEqual(len(snapshot_before), 3)
                updated = update_scorecard(db, "1", now=utc())
                self.assertEqual(updated["written"], 1)
                db.commit()
                self.assertEqual(
                    db.execute("SELECT roster,issued,body FROM snapshots "
                               "ORDER BY roster,issued").fetchall(),
                    snapshot_before)
                expected_exclusions = {
                    "postponed_unresolved": 1,
                    "scheduled_time_fallback_move": 1,
                }
                sc = scorecard(db, "1")
                ev = evaluate(db, "1")
                self.assertEqual(sc["recordCount"], 1)
                self.assertEqual(sc["exclusionReasons"], expected_exclusions)
                self.assertEqual(sc["unverifiedTimingExcluded"], 2)
                self.assertEqual(sc["pendingFinalsExcluded"], 0)
                self.assertEqual(
                    [(model["modelVersion"], model["playedGames"],
                      model["meanLeadHours"]) for model in ev["models"]],
                    [("m1", 1, 132.0)])
                self.assertEqual(ev["exclusionReasons"], expected_exclusions)
                self.assertEqual(ev["unverifiedTimingExcluded"], 2)
                details = {item["game"]: item
                           for item in ev["exclusionDetails"]}
                self.assertEqual(details["0022600806"]["reason"],
                                 "scheduled_time_fallback_move")
                self.assertEqual(details["0022600806"]["player"], "p2")
                self.assertEqual(details["0022600806"]["resolvedTipoff"],
                                 "2026-12-12T00:30:00+00:00")
                self.assertEqual(details["0022600902"]["reason"],
                                 "postponed_unresolved")
                self.assertEqual(details["0022600902"]["player"], "p3")
                self.assertIsNone(details["0022600902"]["resolvedTipoff"])
                record_rows = db.execute(
                    "SELECT player,game,date,week,tipoff,lead_hours,actual_fpts "
                    "FROM scorecard_records WHERE league='1'").fetchall()
                self.assertEqual(len(record_rows), 1)
                self.assertEqual(record_rows[0][:4],
                                 ("p1", "0022600805", "2026-12-15", 9))
                self.assertEqual(record_rows[0][4],
                                 "2026-12-15T22:00:00+00:00")
                self.assertAlmostEqual(record_rows[0][5], 132.0)
                self.assertAlmostEqual(record_rows[0][6], 25.0)
                input_rows = db.execute(
                    "SELECT player,game,date,week,tipoff,lead_hours "
                    "FROM scorecard_inputs WHERE league='1' "
                    "ORDER BY player").fetchall()
                self.assertEqual(len(input_rows), 3)
                self.assertEqual(
                    [row[:5] for row in input_rows],
                    [("p1", "0022600805", "2026-12-12", 8,
                      "2026-12-12T22:00:00Z"),
                     ("p2", "0022600806", "2026-12-11", 8,
                      "2026-12-11T23:00:00Z"),
                     ("p3", "0022600902", "2026-12-16", 9,
                      "2026-12-16T23:00:00Z")])
                self.assertAlmostEqual(input_rows[0][5], 60.0)
                self.assertAlmostEqual(input_rows[1][5], 47.0)
                self.assertAlmostEqual(input_rows[2][5], 47.0)
            finally:
                db.close()

            root = Path(__file__).resolve().parent.parent

            def run(*args):
                return subprocess.run(
                    [sys.executable, "-B", "-m", "fantasy_projections",
                     "--db", str(path), *args],
                    cwd=str(root), capture_output=True, text=True, check=False)

            def run_json(*args):
                proc = run(*args)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(proc.stdout)

            decisions = {}
            for player, issued, week, game, decision_at in (
                    ("p1", s1, "8", "0022600805", "2026-12-10T12:00:00Z"),
                    ("p2", s2, "8", "0022600806", "2026-12-10T12:01:00Z"),
                    ("p3", s3, "9", "0022600902", "2026-12-15T12:00:00Z")):
                proc = run(
                    "lock-in", "record", "--league", "1", "--roster", "7",
                    "--player", player, "--week", week,
                    "--decision-at", decision_at, "--score-to-beat", "20",
                    "--game-ids", game, "--forecast-issued-at", issued,
                    "--action", "lock", "--score-source", "sleeper_verified",
                    "--eligibility-source", "sleeper_verified")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                record = json.loads(proc.stdout)
                decisions[player] = record["decisionId"]
                self.assertEqual(record["week"], int(week))
                self.assertEqual(record["gameIds"], [game])
                self.assertEqual(
                    record["odds"]["games"][0]["pBeatsScoreIfPlays"], 0.5)
                self.assertEqual(record["gameInputs"][0]["gameId"], game)
            listed_before = run_json(
                "lock-in", "list", "--league", "1", "--roster", "7")
            self.assertEqual(len(listed_before["decisions"]), 3)
            self.assertEqual(
                listed_before["summary"]["gradeStatusCounts"]["notFinalized"],
                3)
            db = connect(path)
            try:
                decision_rows_recorded = db.execute(
                    "SELECT * FROM lock_in_decisions ORDER BY decision_id").fetchall()
                self.assertEqual(len(decision_rows_recorded), 3)
                self.assertEqual(
                    db.execute("SELECT roster,issued,body FROM snapshots "
                               "ORDER BY roster,issued").fetchall(),
                    snapshot_before)
            finally:
                db.close()

            finalized = {
                "p1": run_json(
                    "lock-in", "finalize", "--decision-id", decisions["p1"]),
                "p2": run_json(
                    "lock-in", "finalize", "--decision-id", decisions["p2"]),
                "p3": run_json(
                    "lock-in", "finalize", "--decision-id", decisions["p3"]),
            }
            p1_result = finalized["p1"]
            self.assertTrue(p1_result["appended"])
            self.assertEqual(p1_result["gradeStatus"], "excluded")
            self.assertEqual(p1_result["reason"], "moved_outside_decision_week")
            self.assertTrue(p1_result["flags"]["movedOutsideDecisionWeek"])
            self.assertEqual(p1_result["weekly"]["gradeStatus"], "excluded")
            self.assertEqual(p1_result["weekly"]["reason"],
                             "moved_outside_decision_week")
            self.assertIsNone(p1_result["weekly"]["beat"])
            self.assertEqual(p1_result["movedOutsideDecisionWeekGameIds"],
                             ["0022600805"])
            p1_single = p1_result["singleGame"][0]
            self.assertEqual(
                (p1_single["gameId"], p1_single["gradeStatus"],
                 p1_single["reason"], p1_single["graded"],
                 p1_single["beat"]),
                ("0022600805", "graded", "graded", True, True))
            p1_game = p1_result["games"][0]
            self.assertEqual(
                (p1_game["gameId"], p1_game["savedDate"], p1_game["savedWeek"],
                 p1_game["savedTipoff"]),
                ("0022600805", "2026-12-12", 8,
                 "2026-12-12T22:00:00+00:00"))
            self.assertEqual(
                (p1_game["resolvedDate"], p1_game["resolvedWeek"],
                 p1_game["resolvedTipoff"]),
                ("2026-12-15", 9, "2026-12-15T22:00:00+00:00"))
            self.assertEqual(
                (p1_game["resolutionStatus"], p1_game["resolutionReason"],
                 p1_game["singleGameGradeStatus"], p1_game["singleGameReason"]),
                ("verified", "graded", "graded", "graded"))
            self.assertTrue(p1_game["timingVerified"])
            self.assertTrue(p1_game["weekAssignmentVerified"])
            self.assertTrue(p1_game["disputedMove"])
            p1_timing = p1_game["provenance"]["timing"]
            self.assertEqual(p1_timing["resolvedTipoff"],
                             "2026-12-15T22:00:00+00:00")
            self.assertEqual(p1_timing["leadHours"], 132.0)
            self.assertTrue(p1_timing["timingVerified"])
            self.assertEqual(p1_timing["tipoffSource"], "verified_actual_start")
            self.assertFalse(p1_timing["forecastAfterTipoff"])
            self.assertFalse(p1_timing["decisionAfterTipoff"])
            p1_schedule_prov = p1_game["provenance"]["schedule"]
            self.assertEqual(p1_schedule_prov["resolved"]["source"],
                             "verified_actual_start")
            self.assertEqual(p1_schedule_prov["revision"]["source"],
                             "nba_official_record")
            self.assertEqual(p1_schedule_prov["boundary"]["week"], 9)
            self.assertTrue(p1_schedule_prov["boundary"]["verified"])
            self.assertFalse(
                p1_game["provenance"]["eligibility"]
                ["authoritativeWeeklyEligibility"])

            p2_result = finalized["p2"]
            self.assertTrue(p2_result["appended"])
            self.assertEqual(
                (p2_result["gradeStatus"], p2_result["reason"]),
                ("pending", "reschedule_pending_verification"))
            self.assertTrue(
                p2_result["flags"]["reschedulePendingVerification"])
            self.assertEqual(p2_result["weekly"]["gradeStatus"], "pending")
            self.assertIsNone(p2_result["beat"])
            p2_game = p2_result["games"][0]
            self.assertEqual(p2_game["savedDate"], "2026-12-11")
            self.assertEqual(p2_game["resolvedDate"], "2026-12-11")
            self.assertEqual(p2_game["savedTipoff"],
                             "2026-12-11T23:00:00+00:00")
            self.assertEqual(p2_game["resolvedTipoff"],
                             "2026-12-12T00:30:00+00:00")
            self.assertEqual(
                (p2_game["resolutionStatus"], p2_game["resolutionReason"]),
                ("scheduled_time_fallback", "scheduled_time_fallback_move"))
            self.assertFalse(p2_game["timingVerified"])
            self.assertTrue(p2_game["disputedMove"])
            self.assertEqual(
                (p2_game["singleGameGradeStatus"],
                 p2_game["singleGameReason"]),
                ("pending", "reschedule_pending_verification"))
            self.assertEqual(p2_result["singleGame"][0]["gradeStatus"],
                             "pending")

            p3_result = finalized["p3"]
            self.assertTrue(p3_result["appended"])
            self.assertEqual(
                (p3_result["gradeStatus"], p3_result["reason"]),
                ("pending", "reschedule_pending_verification"))
            p3_game = p3_result["games"][0]
            self.assertEqual(p3_game["savedDate"], "2026-12-16")
            self.assertEqual(p3_game["savedWeek"], 9)
            self.assertEqual(p3_game["savedTipoff"],
                             "2026-12-16T23:00:00+00:00")
            self.assertIsNone(p3_game["resolvedTipoff"])
            self.assertIsNone(p3_game["scheduledTipoff"])
            self.assertIsNone(p3_game["verifiedTipoff"])
            self.assertEqual(p3_game["tipoffSource"], "missing")
            self.assertEqual(
                (p3_game["resolutionStatus"], p3_game["resolutionReason"]),
                ("postponed_unresolved", "postponed_unresolved"))
            self.assertFalse(p3_game["timingVerified"])
            self.assertTrue(p3_game["postponed"])
            self.assertEqual(p3_game["singleGameReason"],
                             "reschedule_pending_verification")

            repeat = run_json(
                "lock-in", "finalize", "--decision-id", decisions["p1"])
            self.assertFalse(repeat["appended"])
            self.assertFalse(repeat["changed"])
            self.assertEqual(repeat["decisionId"], decisions["p1"])
            self.assertEqual(repeat["gradeStatus"], "excluded")

            db = connect(path)
            try:
                self.assertEqual(
                    db.execute("SELECT roster,issued,body FROM snapshots "
                               "ORDER BY roster,issued").fetchall(),
                    snapshot_before)
                counts = dict(db.execute(
                    "SELECT decision_id, COUNT(*) FROM lock_in_decision_results "
                    "GROUP BY decision_id").fetchall())
                self.assertEqual(counts, {
                    decisions[player]: 1 for player in ("p1", "p2", "p3")})
                self.assertEqual(
                    db.execute("SELECT * FROM lock_in_decisions "
                               "ORDER BY decision_id").fetchall(),
                    decision_rows_recorded)
                result_rows_before_expiry = db.execute(
                    "SELECT decision_id,recorded_at,grade_status,reason,payload "
                    "FROM lock_in_decision_results "
                    "ORDER BY decision_id,recorded_at").fetchall()
                input_rows_before_expiry = db.execute(
                    "SELECT * FROM scorecard_inputs ORDER BY league,roster,"
                    "player,game,scoring_version,model_version,issued_at"
                ).fetchall()
                record_rows_before_expiry = db.execute(
                    "SELECT * FROM scorecard_records ORDER BY league,roster,"
                    "player,game,scoring_version,model_version,issued_at"
                ).fetchall()
            finally:
                db.close()

            listed = run_json("lock-in", "list", "--league", "1", "--roster", "7")
            self.assertEqual(len(listed["decisions"]), 3)
            summary = listed["summary"]
            self.assertEqual(summary["gradeStatusCounts"], {
                "graded": 0, "pending": 2, "excluded": 1, "notFinalized": 0})
            self.assertEqual(summary["excludedReasons"],
                             {"moved_outside_decision_week": 1})
            self.assertEqual(summary["pendingReasons"],
                             {"reschedule_pending_verification": 2})
            self.assertEqual(summary["weeklyGradeStatusCounts"], {
                "graded": 0, "pending": 2, "excluded": 1, "notFinalized": 0})
            self.assertEqual(summary["weeklyExcludedReasons"],
                             {"moved_outside_decision_week": 1})
            self.assertEqual(summary["weeklyPendingReasons"],
                             {"reschedule_pending_verification": 2})
            self.assertEqual(summary["singleGameGradeStatusCounts"], {
                "graded": 1, "pending": 2, "excluded": 0})
            self.assertEqual(summary["singleGameExcludedReasons"], {})
            self.assertEqual(summary["singleGamePendingReasons"],
                             {"reschedule_pending_verification": 2})
            self.assertEqual(summary["resolutionStatusCounts"], {
                "postponed_unresolved": 1, "scheduled_time_fallback": 1,
                "verified": 1})
            self.assertEqual(summary["resolutionReasonCounts"], {
                "graded": 1, "postponed_unresolved": 1,
                "scheduled_time_fallback_move": 1})
            self.assertEqual(summary["flagCounts"], {
                "movedOutsideDecisionWeek": 1,
                "reschedulePendingVerification": 2})
            by_player = {item["playerId"]: item for item in listed["decisions"]}
            for player, week, game in (
                    ("p1", 8, "0022600805"),
                    ("p2", 8, "0022600806"),
                    ("p3", 9, "0022600902")):
                item = by_player[player]
                self.assertEqual(item["week"], week)
                self.assertEqual(item["gameIds"], [game])
                self.assertEqual(
                    item["odds"]["games"][0]["pBeatsScoreIfPlays"], 0.5)
                self.assertEqual(len(item["results"]), 1)
                self.assertEqual(item["latestResult"]["decisionId"],
                                 decisions[player])

            cli_eval = run_json("evaluate", "--league", "1")
            cli_score = run_json("scorecard", "--league", "1")
            cli_schedule = run_json(
                "schedule", "show", "--league", "1",
                "--game-id", "0022600805")
            self.assertEqual(
                [(model["modelVersion"], model["playedGames"],
                  model["meanLeadHours"]) for model in cli_eval["models"]],
                [("m1", 1, 132.0)])
            self.assertEqual(cli_eval["exclusionReasons"], expected_exclusions)
            self.assertEqual(cli_eval["unverifiedTimingExcluded"], 2)
            self.assertEqual(cli_score["recordCount"], 1)
            self.assertEqual(cli_score["exclusionReasons"], expected_exclusions)
            self.assertEqual(cli_score["unverifiedTimingExcluded"], 2)
            actual = cli_schedule["actualResolution"]
            self.assertEqual(
                (actual["savedDate"], actual["savedWeek"],
                 actual["savedTipoff"]), (None, None, None))
            self.assertEqual(
                (actual["resolvedDate"], actual["resolvedWeek"],
                 actual["resolvedTipoff"]),
                ("2026-12-15", 9, "2026-12-15T22:00:00+00:00"))
            self.assertTrue(actual["timingVerified"])
            self.assertTrue(actual["weekAssignmentVerified"])
            self.assertEqual(actual["resolutionStatus"], "verified")
            self.assertEqual(actual["provenance"]["resolved"]["source"],
                             "verified_actual_start")
            self.assertEqual(actual["provenance"]["revision"]["source"],
                             "nba_official_record")
            self.assertEqual(actual["provenance"]["boundary"]["week"], 9)
            self.assertTrue(actual["provenance"]["boundary"]["verified"])

            cli_main = importlib.import_module("fantasy_projections.__main__")

            def start_server():
                server = ThreadingHTTPServer(
                    ("127.0.0.1", 0), cli_main.handler(str(path)))
                thread = threading.Thread(target=server.serve_forever,
                                          daemon=True)
                thread.start()
                return server, thread

            def get_json(server, url):
                connection = http.client.HTTPConnection(
                    "127.0.0.1", server.server_port)
                try:
                    connection.request("GET", url)
                    response = connection.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    connection.close()

            server, thread = start_server()
            try:
                status, api_eval = get_json(
                    server, "/api/v1/leagues/1/evaluation")
                self.assertEqual(status, 200)
                self.assertEqual(
                    [(model["modelVersion"], model["playedGames"],
                      model["meanLeadHours"])
                     for model in api_eval["models"]],
                    [("m1", 1, 132.0)])
                self.assertEqual(api_eval["exclusionReasons"],
                                 expected_exclusions)
                self.assertEqual(api_eval["unverifiedTimingExcluded"], 2)
                status, api_score = get_json(
                    server, "/api/v1/leagues/1/scorecard")
                self.assertEqual(status, 200)
                self.assertEqual(api_score["recordCount"], 1)
                self.assertEqual(api_score["exclusionReasons"],
                                 expected_exclusions)
                status, api_schedule = get_json(
                    server,
                    "/api/v1/leagues/1/schedule?gameId=0022600805")
                self.assertEqual(status, 200)
                api_actual = api_schedule["actualResolution"]
                self.assertEqual(
                    (api_actual["savedDate"], api_actual["savedWeek"],
                     api_actual["savedTipoff"]), (None, None, None))
                self.assertEqual(
                    (api_actual["resolvedDate"], api_actual["resolvedWeek"],
                     api_actual["resolvedTipoff"]),
                    ("2026-12-15", 9, "2026-12-15T22:00:00+00:00"))
                self.assertTrue(api_actual["timingVerified"])
                self.assertEqual(api_actual["resolutionStatus"], "verified")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            db = connect(path)
            try:
                db.execute("DELETE FROM snapshots")
                db.commit()
            finally:
                db.close()

            listed_after = run_json(
                "lock-in", "list", "--league", "1", "--roster", "7")
            self.assertEqual(len(listed_after["decisions"]), 3)
            self.assertEqual(listed_after["summary"]["gradeStatusCounts"], {
                "graded": 0, "pending": 2, "excluded": 1, "notFinalized": 0})
            self.assertEqual(
                listed_after["summary"]["singleGameGradeStatusCounts"],
                {"graded": 1, "pending": 2, "excluded": 0})
            by_player_after = {
                item["playerId"]: item for item in listed_after["decisions"]}
            for player in ("p1", "p2", "p3"):
                self.assertEqual(len(by_player_after[player]["results"]), 1)
                self.assertEqual(by_player_after[player]["latestResult"]
                                 ["decisionId"], decisions[player])
            cli_eval_after = run_json("evaluate", "--league", "1")
            cli_score_after = run_json("scorecard", "--league", "1")
            self.assertEqual(
                [(model["modelVersion"], model["playedGames"],
                  model["meanLeadHours"])
                 for model in cli_eval_after["models"]],
                [(model["modelVersion"], model["playedGames"],
                  model["meanLeadHours"]) for model in cli_eval["models"]])
            self.assertEqual(cli_eval_after["exclusionReasons"],
                             cli_eval["exclusionReasons"])
            self.assertEqual(cli_eval_after["unverifiedTimingExcluded"],
                             cli_eval["unverifiedTimingExcluded"])
            self.assertEqual(
                [(item["game"], item["reason"], item["player"])
                 for item in cli_eval_after["exclusionDetails"]],
                [(item["game"], item["reason"], item["player"])
                 for item in cli_eval["exclusionDetails"]])
            self.assertEqual(cli_score_after["recordCount"],
                             cli_score["recordCount"])
            self.assertEqual(cli_score_after["exclusionReasons"],
                             cli_score["exclusionReasons"])
            self.assertEqual(cli_score_after["unverifiedTimingExcluded"],
                             cli_score["unverifiedTimingExcluded"])
            cli_schedule_after = run_json(
                "schedule", "show", "--league", "1",
                "--game-id", "0022600805")
            self.assertEqual(
                cli_schedule_after["actualResolution"]["resolvedTipoff"],
                "2026-12-15T22:00:00+00:00")
            self.assertEqual(
                cli_schedule_after["actualResolution"]["resolutionStatus"],
                "verified")

            server, thread = start_server()
            try:
                status, api_eval_after = get_json(
                    server, "/api/v1/leagues/1/evaluation")
                self.assertEqual(status, 200)
                self.assertEqual(api_eval_after["exclusionReasons"],
                                 expected_exclusions)
                self.assertEqual(
                    [(model["modelVersion"], model["playedGames"],
                      model["meanLeadHours"])
                     for model in api_eval_after["models"]],
                    [("m1", 1, 132.0)])
                status, api_score_after = get_json(
                    server, "/api/v1/leagues/1/scorecard")
                self.assertEqual(status, 200)
                self.assertEqual(api_score_after["recordCount"], 1)
                self.assertEqual(api_score_after["exclusionReasons"],
                                 expected_exclusions)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            issued_by_decision = {
                decisions["p1"]: s1,
                decisions["p2"]: s2,
                decisions["p3"]: s3,
            }
            for player in ("p1", "p2", "p3"):
                expired = run(
                    "lock-in", "finalize", "--decision-id", decisions[player])
                self.assertNotEqual(expired.returncode, 0)
                error = json.loads(expired.stderr)
                self.assertEqual(error["code"], "FORECAST_REVISION_EXPIRED")
                self.assertEqual(error["issuedAt"],
                                 issued_by_decision[decisions[player]])
                self.assertIn("FORECAST_REVISION_EXPIRED", error["error"])

            db = connect(path)
            try:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0],
                    0)
                self.assertEqual(
                    db.execute("SELECT * FROM lock_in_decisions "
                               "ORDER BY decision_id").fetchall(),
                    decision_rows_recorded)
                self.assertEqual(
                    db.execute(
                        "SELECT decision_id,recorded_at,grade_status,reason,payload "
                        "FROM lock_in_decision_results "
                        "ORDER BY decision_id,recorded_at").fetchall(),
                    result_rows_before_expiry)
                self.assertEqual(
                    db.execute(
                        "SELECT * FROM scorecard_inputs ORDER BY league,roster,"
                        "player,game,scoring_version,model_version,issued_at"
                    ).fetchall(),
                    input_rows_before_expiry)
                self.assertEqual(
                    db.execute(
                        "SELECT * FROM scorecard_records ORDER BY league,roster,"
                        "player,game,scoring_version,model_version,issued_at"
                    ).fetchall(),
                    record_rows_before_expiry)
                self.assertEqual(len(snapshot_before), 3)
            finally:
                db.close()

    def test_task10_decision_odds_and_finalization_share_boundary_revision(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "task10-lockin.db")
            try:
                boundary = schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-14T00:00:00Z"},
                        {"week": 9, "startAt": "2026-12-14T00:00:00Z",
                         "endAt": "2026-12-21T00:00:00Z"},
                    ],
                    known_from="2026-12-01T00:00:00Z",
                    observed_at="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-v1")
                self.assertTrue(boundary["verified"])
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "0022600805", "week": 8,
                         "date": "2026-12-12",
                         "tipoff": "2026-12-12T00:00:00Z",
                         "home": "DEN", "away": "LAL",
                         "homeTeamId": "1610612743",
                         "awayTeamId": "1610612747"},
                    ]}, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00Z")
                stamp = "2026-12-10T10:00:00+00:00"
                game = lock_game("0022600805", week=8, day="2026-12-12",
                                 tipoff="2026-12-12T00:00:00Z",
                                 draws=(10, 30), issued_at=stamp)
                game["weekAssignmentSource"] = "sleeper_matchup_boundaries"
                game["weekAssignmentVerified"] = True
                snapshot = lock_snapshot(stamp, {"p1": [game]})
                snapshot.update({
                    "boundaryRevisionId": boundary["revisionId"],
                    "nextWeek": 9, "forecastWeeks": [8, 9],
                    "weekOrder": [8, 9],
                    "currentWeekSource": "sleeper_matchup_boundaries",
                    "currentWeekVerified": True,
                    "scheduleCalendar": {
                        **{key: boundary[key] for key in (
                            "revisionId", "leagueId", "season", "source",
                            "sourceVersion", "sourceHash", "knownFrom",
                            "observedAt", "verified", "provisional", "gaps",
                            "boundaries")},
                        "available": True, "weekOrder": [8, 9],
                    },
                    "sources": {"schedule": {
                        "boundaryRevisionId": boundary["revisionId"],
                        "boundariesVerified": True,
                        "boundarySource": "sleeper_matchup_calendar",
                        "boundarySourceVersion": boundary["sourceVersion"],
                        "boundarySourceHash": boundary["sourceHash"],
                    }},
                })
                lock_save_snapshot(db, stamp, snapshot)
                decision = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="0022600805",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                odds = decision["odds"]
                self.assertEqual(odds["boundaryRevisionId"], boundary["revisionId"])
                self.assertEqual(odds["boundaryRevisionSource"],
                                 "sleeper_matchup_calendar")
                self.assertEqual(odds["boundaryRevisionSourceVersion"],
                                 "calendar-v1")
                self.assertEqual(odds["boundaryRevisionSourceHash"],
                                 boundary["sourceHash"])
                self.assertTrue(odds["boundaryRevisionVerified"])
                self.assertFalse(odds["boundaryRevisionProvisional"])
                self.assertEqual(odds["weekOrder"], [8, 9])
                game_input = decision["gameInputs"][0]
                self.assertEqual(game_input["boundaryRevisionId"],
                                 boundary["revisionId"])
                self.assertEqual(game_input["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries")
                self.assertTrue(game_input["weekAssignmentVerified"])
                self.assertTrue(game_input["boundaryRevisionVerified"])
                replay = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20, game_ids="0022600805",
                    eligibility_source="sleeper_verified")
                self.assertTrue(replay["idempotentReplay"])
                self.assertEqual(replay["decisionId"], decision["decisionId"])
                _save_appearances(
                    db, [dict(game_row("2026-12-12", pts=25), player="p1",
                              game="0022600805", status="played")],
                    "2026-12-13T00:00:00+00:00")
                result = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(result["gradeStatus"], "graded")
                verification = result["scheduleVerification"]
                self.assertEqual(verification["boundaryRevisionIds"],
                                 [boundary["revisionId"]])
                self.assertEqual(
                    verification["boundaryRevisionByGame"]["0022600805"],
                    boundary["revisionId"])
                self.assertIn("ACTUAL_TIPOFF_UNVERIFIED",
                              verification["coverageGaps"])
                self.assertEqual(
                    result["games"][0]["boundaryRevisionId"],
                    boundary["revisionId"])
                self.assertTrue(result["games"][0]["weekAssignmentVerified"])
            finally:
                db.close()


class WeeklyPlayerOutputsTest(unittest.TestCase):
    def test_weekly_paths_challenger_marginals_single_game_and_determinism(self):
        rng = np.random.default_rng(7)
        draws = np.round(rng.normal(24, 7, 320), 2)
        games = [
            {"gameId": "0022600902", "draws": draws},
            {"gameId": "0022600901", "draws": draws.copy()},
        ]
        independent = weekly.simulate_weekly_paths(
            games, 24, path_model="independent", n_paths=8000)
        reordered = weekly.simulate_weekly_paths(
            list(reversed(games)), 24, path_model="independent", n_paths=8000)
        self.assertEqual(independent["pathModelVersion"], weekly.INDEPENDENT_PATH_VERSION)
        self.assertEqual(independent["pBeats"], reordered["pBeats"])
        self.assertEqual(independent["weeklyBest"], reordered["weeklyBest"])
        self.assertEqual(set(independent["weeklyBest"]),
                         {"p10", "p25", "p50", "p75", "p90"})
        self.assertEqual(independent["pathDraws"], 0)
        self.assertEqual(len(independent["samples"]), 0)
        self.assertEqual(independent["probabilityMethod"], "exact_empirical_cdf")
        self.assertEqual(independent["quantileConvention"],
                         weekly.INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION)
        self.assertIsNone(independent["roleCorrelation"])
        self.assertFalse(independent["singleGame"])
        self.assertEqual(independent["pathModelVersion"],
                         "weekly-lockin-independent-2")
        shared = weekly.simulate_weekly_paths(
            games, 24, path_model="shared_role", n_paths=8000)
        repeated = weekly.simulate_weekly_paths(
            games, 24, path_model="shared_role", n_paths=8000)
        self.assertEqual(shared["pathModelVersion"], weekly.SHARED_ROLE_PATH_VERSION)
        self.assertEqual(shared["roleCorrelation"], weekly.SHARED_ROLE_CORRELATION)
        self.assertEqual(shared["pBeats"], repeated["pBeats"])
        self.assertEqual(shared["weeklyBest"], repeated["weeklyBest"])
        # Identical marginals with positive shared-role dependence cluster
        # successes, so at-least-one beat odds fall relative to independence.
        self.assertLess(shared["pBeats"], independent["pBeats"] - 0.02)

        single = weekly.simulate_weekly_paths(
            [games[0]], 24, path_model="shared_role", n_paths=8000)
        self.assertTrue(single["singleGame"])
        self.assertEqual(single["pathDraws"], len(draws))
        self.assertAlmostEqual(single["pBeats"], float(np.mean(draws > 24)))
        self.assertEqual(single["weeklyBest"], weekly.quantiles(draws))
        self.assertIsNone(single["roleCorrelation"])
        self.assertEqual(single["pathModelVersion"], weekly.SHARED_ROLE_PATH_VERSION)

        empty = weekly.simulate_weekly_paths([], 24, path_model="shared_role")
        self.assertIsNone(empty["pBeats"])
        self.assertIsNone(empty["weeklyBest"])
        self.assertEqual(empty["pathDraws"], 0)
        self.assertEqual(empty["pathModelVersion"], weekly.SHARED_ROLE_PATH_VERSION)
        with self.assertRaises(ValueError):
            weekly.simulate_weekly_paths(games, 24, path_model="other")
        with self.assertRaises(ValueError):
            weekly.simulate_weekly_paths(games, 24, path_model="shared_role",
                                         role_correlation=1.0)
        with self.assertRaises(ValueError):
            weekly.simulate_weekly_paths(games, 24, n_paths=0)


    def test_lockin_comparisons_add_weekly_best_and_keep_existing_keys(self):
        draws_a = [round(20 + i * .1, 1) for i in range(80)]
        draws_b = [round(18 + i * .15, 1) for i in range(80)]
        games = [
            {"gameId": "g1", "week": 9, "forecastBasis": "assumes_playing",
             "_draws": draws_a},
            {"gameId": "g2", "week": 9, "forecastBasis": "assumes_playing",
             "_draws": draws_b},
        ]
        item = comparisons(games, 22, 9)[0]
        for key in ("week", "comparisonScore", "scope", "dependence", "selectedGameIds",
                    "pBeatsScoreIfPlaysSelectedGames", "missingGameIds", "games"):
            self.assertIn(key, item)
        self.assertEqual(item["dependence"], "independent_played_game_draws")
        self.assertEqual(item["pathModelVersion"], weekly.INDEPENDENT_PATH_VERSION)
        self.assertEqual(set(item["weeklyBestIfPlays"]),
                         {"p10", "p25", "p50", "p75", "p90"})
        self.assertEqual(item["selectedGameIds"], ["g1", "g2"])
        self.assertGreaterEqual(item["pBeatsScoreIfPlaysSelectedGames"], 0)
        self.assertLessEqual(item["pBeatsScoreIfPlaysSelectedGames"], 1)
        shared = comparisons(games, 22, 9, path_model="shared_role")[0]
        self.assertEqual(shared["dependence"], "shared_role_weekly_paths")
        self.assertEqual(shared["pathModelVersion"], weekly.SHARED_ROLE_PATH_VERSION)
        self.assertEqual(shared["selectedGameIds"], item["selectedGameIds"])
        self.assertIsNotNone(shared["weeklyBestIfPlays"])

        single = comparisons([games[0]], 22, 9)[0]
        self.assertEqual(single["weeklyBestIfPlays"], weekly.quantiles(draws_a))
        self.assertAlmostEqual(
            single["pBeatsScoreIfPlaysSelectedGames"],
            round(float(np.mean(np.asarray(draws_a) > 22)), 5))

        unavailable = dict(games[0], forecastBasis="unavailable", _draws=None)
        zero = dict(games[1], forecastBasis="official_status_zero", _draws=None)
        empty = comparisons([unavailable, zero], 22, 9)[0]
        self.assertIsNone(empty["pBeatsScoreIfPlaysSelectedGames"])
        self.assertIsNone(empty["weeklyBestIfPlays"])
        self.assertEqual(empty["pathModelVersion"], weekly.INDEPENDENT_PATH_VERSION)
        self.assertIsNone(empty["games"][0]["pBeatsScoreIfPlays"])
        self.assertEqual(empty["games"][1]["pBeatsScoreIfPlays"], 0)
        self.assertEqual(empty["missingGameIds"], ["g1"])
        with self.assertRaises(ValueError):
            comparisons(games, 22, 9, path_model="unknown")


    def test_weekly_highs_buckets_floor_sensitivity_restrictions_and_schedule(self):
        rows = [
            dict(game_row("2026-12-07", 18), game="w8-1", team="1610612743"),
            dict(game_row("2026-12-09", 40), game="w9-1", team="1610612743"),
            dict(game_row("2026-12-11", 55), game="w9-2", min=15, team="1610612743"),
            dict(game_row("2026-12-14", 25), game="w10-1", team="1610612743"),
            dict(game_row("2026-12-16", 45), game="w10-2", team="1610612743"),
            dict(game_row("2026-12-18", 30), game="w10-3", team="1610612743"),
            dict(game_row("2026-12-21", 20), game="w11-1", team="1610612743"),
            dict(game_row("2026-12-23", 50), game="w11-2", team="1610612743"),
        ]
        week_by_date = {
            "2026-12-07": 8,
            "2026-12-09": 9, "2026-12-11": 9,
            "2026-12-14": 10, "2026-12-16": 10, "2026-12-18": 10,
            "2026-12-21": 11, "2026-12-23": 11,
        }
        weights = {"pts": 1}
        result = history(rows, weights, 10, "appearances", date(2027, 1, 10),
                         week_by_date, current_week=12)
        highs = result["weeklyHighs"]
        self.assertEqual(highs["median"], 42.5)
        self.assertEqual(highs["medianTwoPlus"], 47.5)
        self.assertEqual(highs["weeks"], 4)
        self.assertEqual(highs["tentativeWeeks"], 2)
        self.assertEqual(highs["twoPlusWeeks"], 2)
        buckets = highs["byQualifyingGames"]
        self.assertEqual(set(buckets), {"one", "two", "threePlus"})
        self.assertEqual(buckets["one"], {"median": 29.0, "weeks": 2})
        self.assertEqual(buckets["two"], {"median": 50.0, "weeks": 1})
        self.assertEqual(buckets["threePlus"], {"median": 45.0, "weeks": 1})
        for variant in ("default", "percent50", "percent70", "fixed10", "fixed15", "fixed20"):
            self.assertIn(variant, highs["floorSensitivity"])
            self.assertIn("byQualifyingGames", highs["floorSensitivity"][variant])
        self.assertEqual(highs["floorSensitivity"]["default"]["median"], 42.5)
        self.assertEqual(highs["floorSensitivity"]["fixed10"]["median"], 47.5)
        week9 = next(row for row in highs["highs"] if row["week"] == "9")
        self.assertEqual(week9["playedGames"], 2)
        self.assertEqual(week9["qualifyingGames"], 1)
        self.assertTrue(week9["tentative"])
        self.assertIsNone(week9["scheduledGames"])
        self.assertIsNone(week9["scheduleVerified"])
        self.assertFalse(highs["scheduleCoverage"]["available"])
        self.assertEqual(highs["restrictionExclusions"], 0)

        restricted = history(
            rows, weights, 10, "appearances", date(2027, 1, 10), week_by_date,
            current_week=12, as_of="2026-12-30T00:00:00+00:00",
            restrictions=[{
                "type": "minutes_cap", "effectiveDate": "2026-12-23",
                "endDate": "2026-12-23", "knownFrom": "2026-12-22T12:00:00+00:00",
                "note": "documented cap",
            }])
        restricted_highs = restricted["weeklyHighs"]
        self.assertEqual(restricted_highs["restrictionExclusions"], 1)
        self.assertEqual(restricted_highs["byQualifyingGames"]["two"],
                         {"median": None, "weeks": 0})
        self.assertEqual(restricted_highs["byQualifyingGames"]["one"],
                         {"median": 20.0, "weeks": 3})
        self.assertEqual(restricted_highs["median"], 30.0)
        restricted_game = next(row for row in restricted["games"]
                               if row["date"] == "2026-12-23")
        self.assertTrue(restricted_game["minutesRestricted"])
        self.assertEqual(restricted_game["restriction"]["types"], ["minutes_cap"])
        self.assertEqual(restricted["summary"]["restrictedAppearances"], 1)
        # A restriction known only after the as-of cutoff does not apply.
        late = history(
            rows, weights, 10, "appearances", date(2027, 1, 10), week_by_date,
            current_week=12, as_of="2026-12-22T00:00:00+00:00",
            restrictions=[{
                "type": "minutes_cap", "effectiveDate": "2026-12-23",
                "knownFrom": "2026-12-22T12:00:00+00:00",
            }])
        self.assertEqual(late["weeklyHighs"]["restrictionExclusions"], 0)
        self.assertEqual(late["weeklyHighs"]["median"], 42.5)
        # Undated restriction evidence is ignored and cannot exclude a week.
        undated = history(
            rows, weights, 10, "appearances", date(2027, 1, 10), week_by_date,
            current_week=12, restrictions=[{
                "type": "minutes_cap", "effectiveDate": "2026-12-23",
            }])
        self.assertEqual(undated["weeklyHighs"]["restrictionExclusions"], 0)

        fixture_path = Path(__file__).parent / "fixtures" / "task6" / "schedule.json"
        scheduled = history(
            rows, weights, 10, "appearances", date(2027, 1, 10), week_by_date,
            current_week=12, as_of="2026-12-31T00:00:00+00:00",
            schedule=fixture_path)
        schedule_highs = scheduled["weeklyHighs"]
        self.assertTrue(schedule_highs["scheduleCoverage"]["available"])
        by_week = {row["week"]: row for row in schedule_highs["highs"]}
        self.assertEqual(by_week["9"]["scheduledGames"], 2)
        self.assertEqual(by_week["10"]["scheduledGames"], 1)
        self.assertEqual(by_week["11"]["scheduledGames"], 1)
        self.assertTrue(by_week["9"]["scheduleVerified"])
        self.assertTrue(by_week["10"]["scheduleVerified"])
        self.assertEqual(by_week["10"]["scheduleSource"],
                         "confirmed_cross_week_postponement_fixture")
        self.assertIsNone(by_week["8"]["scheduledGames"])
        early = history(
            rows, weights, 10, "appearances", date(2027, 1, 10), week_by_date,
            current_week=12, as_of="2026-12-16T00:00:00+00:00",
            schedule=fixture_path)
        self.assertFalse(early["weeklyHighs"]["scheduleCoverage"]["available"])
        self.assertEqual(early["weeklyHighs"]["scheduleCoverage"]["reason"],
                         "SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF")
        self.assertIsNone(early["weeklyHighs"]["highs"][0]["scheduledGames"])


    def test_role_comparison_last8_prior20_coverage_pooled_evidence_and_as_of(self):
        rows = []
        for index in range(35):
            day = (date(2026, 1, 1) + timedelta(days=index)).isoformat()
            team = "DEN" if index < 27 else "LAL"
            starter = True if index % 3 else False
            if index == 10:
                starter = None
            fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
                10 + index, fgm=5, fg3m=2, ftm=2, fga=12, fg3a=4, fta=2)
            rows.append({
                "game": f"r{index:02d}", "date": day, "team": team, "min": 24 + index % 5,
                "pts": 10 + index, "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m,
                "fta": fta, "ftm": ftm, "oreb": 1, "dreb": 4, "ast": 3, "stl": 1,
                "blk": 0, "tov": 1, "starter": starter,
                "status": "played", "disciplineVerified": True,
            })
        weights = {"pts": 1}
        result = history(rows, weights, 10, "appearances", date(2026, 3, 1),
                         {}, current_week="2026-03-01",
                         as_of="2026-02-10T00:00:00+00:00", cutoff_date="2026-02-10")
        role = result["roleComparison"]
        recent, prior = role["recent"], role["prior"]
        self.assertEqual(recent["playedGames"], 8)
        self.assertEqual(prior["playedGames"], 20)
        self.assertEqual(recent["sampleSize"], 8)
        self.assertEqual(prior["sampleSize"], 20)
        self.assertEqual(role["totalPlayedGames"], 35)
        self.assertEqual(recent["from"], "2026-01-28")
        self.assertEqual(recent["to"], "2026-02-04")
        self.assertEqual(prior["from"], "2026-01-08")
        self.assertEqual(prior["to"], "2026-01-27")
        self.assertLess(prior["to"], recent["from"])
        self.assertEqual(set(recent["teams"]), {"LAL"})
        self.assertEqual(set(prior["teams"]), {"DEN"})
        self.assertEqual(role["teamChanges"], 1)
        self.assertEqual(len(role["teamSpells"]), 2)
        recent_rows = [r for r in rows if "2026-01-28" <= r["date"] <= "2026-02-04"]
        expected_fpts = sum(float(r["pts"]) for r in recent_rows)
        expected_minutes = sum(float(r["min"]) for r in recent_rows)
        self.assertAlmostEqual(recent["totalMinutes"], expected_minutes, places=2)
        self.assertAlmostEqual(recent["minutesWeightedFptsPer36"],
                               round(36.0 * expected_fpts / expected_minutes, 2), places=2)
        self.assertAlmostEqual(recent["fptsPer36"], recent["minutesWeightedFptsPer36"], places=2)
        self.assertEqual(recent["starts"], sum(1 for r in recent_rows if r["starter"] is True))
        self.assertEqual(recent["startStatusKnown"], 8)
        self.assertEqual(recent["missingStarterLabels"], 0)
        self.assertEqual(prior["missingStarterLabels"], 1)
        self.assertIn("MISSING_STARTER_LABELS", prior["missingCoverage"])
        self.assertEqual(prior["coverageStatus"], "partial")
        self.assertIn("MISSING_STARTER_LABELS", role["missingCoverage"])
        self.assertIn("MISSING_STARTER_LABELS", role["coverage"]["reasons"])

        # A cutoff before the later rows excludes them from both windows.
        early = history(rows, weights, 10, "appearances", date(2026, 3, 1),
                        {}, current_week="2026-03-01", as_of="2026-01-20",
                        cutoff_date="2026-01-20")
        early_role = early["roleComparison"]
        self.assertEqual(early_role["totalPlayedGames"], 20)
        self.assertEqual(early_role["recent"]["playedGames"], 8)
        self.assertEqual(early_role["recent"]["to"], "2026-01-20")
        self.assertEqual(early_role["prior"]["playedGames"], 12)
        self.assertEqual(early_role["prior"]["coverageStatus"], "partial")
        self.assertIn("FEWER_THAN_TARGET_PLAYED_GAMES", early_role["prior"]["missingCoverage"])

        observations = [o for o in form.prepare_observations(rows[:-8]) if o["played"]]
        features = form._profile_features(observations)
        priors = {
            "version": "role-cohorts-1", "through": "2026-02-05",
            "featureMean": features, "featureScale": [1.0] * 5,
            "cohorts": [{
                "centroid": [0.0] * 5,
                "rates": {"fga2": 0.11, "fga3": 0.09, "fta": 0.07, "ast": 0.08,
                          "oreb": 0.04, "dreb": 0.12, "stl": 0.02, "blk": 0.015,
                          "tov": 0.03, "pf": 0.05, "tf": 0.0, "ff": 0.0},
                "conversion": {"fg2": 0.51, "fg3": 0.36, "ft": 0.81},
            }],
            "league": {
                "rates": {"fga2": 0.20, "fga3": 0.20, "fta": 0.20, "ast": 0.20,
                          "oreb": 0.20, "dreb": 0.20, "stl": 0.20, "blk": 0.20,
                          "tov": 0.20, "pf": 0.20, "tf": 0.20, "ff": 0.20},
                "conversion": {"fg2": 0.50, "fg3": 0.35, "ft": 0.78},
            },
        }
        pooled = history(rows, weights, 10, "appearances", date(2026, 3, 1), {},
                         current_week="2026-03-01", cutoff_date="2026-02-10",
                         role_priors=priors)["roleComparison"]
        self.assertTrue(pooled["pooledPrior"]["available"])
        self.assertEqual(pooled["pooledPrior"]["priorSource"], "role_cohort")
        self.assertEqual(pooled["pooledPrior"]["cohort"], 0)
        self.assertIsNone(pooled["pooledPrior"]["cohortFallbackReason"])
        self.assertAlmostEqual(pooled["pooledPrior"]["rates"]["fga2"], 0.11)
        self.assertAlmostEqual(pooled["pooledPrior"]["conversion"]["fg3"], 0.36)
        self.assertEqual(pooled["pooledPrior"]["pooledPriorWeight"], 240.0)
        self.assertEqual(pooled["pooledPrior"]["conversionPooledPriorWeight"], 250.0)
        evidence = pooled["observedVersusPooled"]
        self.assertEqual(evidence["recent"]["observedGames"], 8)
        self.assertEqual(evidence["prior"]["observedGames"], 20)
        self.assertEqual(evidence["all"]["observedGames"], 35)
        self.assertAlmostEqual(
            evidence["recent"]["observedRateShare"]
            + evidence["recent"]["pooledRateShare"], 1.0, places=4)
        self.assertAlmostEqual(
            evidence["recent"]["observedConversionShare"]
            + evidence["recent"]["pooledConversionShare"], 1.0, places=4)
        self.assertLess(evidence["recent"]["observedRateShare"],
                        evidence["all"]["observedRateShare"])

        # Fewer than eight prior appearances fall back to the league prior.
        small = rows[-10:]
        fallback = history(small, weights, 10, "appearances", date(2026, 3, 1), {},
                           current_week="2026-03-01", cutoff_date="2026-02-10",
                           role_priors=priors)["roleComparison"]
        self.assertEqual(fallback["pooledPrior"]["priorSource"], "league")
        self.assertIsNone(fallback["pooledPrior"]["cohort"])
        self.assertEqual(fallback["pooledPrior"]["cohortFallbackReason"],
                         "FEWER_THAN_8_PRIOR_PLAYED_GAMES")
        self.assertAlmostEqual(fallback["pooledPrior"]["rates"]["fga2"], 0.20)
        self.assertEqual(fallback["prior"]["playedGames"], 2)
        self.assertEqual(fallback["prior"]["coverageStatus"], "partial")
        missing = history([], weights, 10, "appearances", date(2026, 3, 1), {},
                          current_week="2026-03-01", cutoff_date="2026-02-10",
                          role_priors=priors)["roleComparison"]
        self.assertEqual(missing["recent"]["coverageStatus"], "missing")
        self.assertIn("NO_PLAYED_APPEARANCES", missing["missingCoverage"])
        self.assertEqual(missing["observedVersusPooled"]["recent"]
                         ["observedRateShare"], 0.0)
        self.assertEqual(missing["observedVersusPooled"]["recent"]
                         ["pooledRateShare"], 1.0)
        no_priors = history(rows, weights, 10, "appearances", date(2026, 3, 1), {},
                            current_week="2026-03-01", cutoff_date="2026-02-10")
        self.assertFalse(no_priors["roleComparison"]["pooledPrior"]["available"])
        self.assertEqual(no_priors["roleComparison"]["pooledPrior"]["reason"],
                         "ROLE_PRIORS_NOT_AVAILABLE_AT_SELECTED_REVISION")


    def test_task6_fixtures_contract_and_validation(self):
        base = Path(__file__).parent / "fixtures" / "task6"
        schedule_path = base / "schedule.json"
        decisions_path = base / "decisions.json"
        schedule = weekly.schedule_fixture(schedule_path)
        self.assertEqual(schedule, player_outputs.load_schedule_fixture(schedule_path))
        self.assertEqual(schedule["scheduleVersion"],
                         "task6-schedule-fixture-2026-12-17T00:00:00+00:00")
        self.assertTrue(schedule["knownFrom"].endswith("+00:00"))
        self.assertEqual(len(schedule["boundaries"]), 3)
        for boundary in schedule["boundaries"]:
            for key in ("leagueId", "season", "week", "startAt", "endAt", "source", "verified"):
                self.assertIn(key, boundary)
        for game in schedule["games"]:
            for key in ("gameId", "week", "tipoff", "verifiedTipoff",
                        "weekAssignmentSource", "weekAssignmentVerified"):
                self.assertIn(key, game)
        self.assertEqual(weekly.boundaries_for(schedule, "1411448359499075584", "2026")[0]["week"], 9)
        self.assertEqual(weekly.provisional_week_for(schedule, "0022600904"), 9)
        postponed = weekly.schedule_game(schedule, "0022600903")
        self.assertEqual(postponed["previousWeek"], 9)
        self.assertEqual(postponed["week"], 10)
        self.assertTrue(postponed["weekAssignmentVerified"])
        unknown = weekly.schedule_game(schedule, "0022600904")
        self.assertIsNone(unknown["tipoff"])
        self.assertIsNone(unknown["verifiedTipoff"])
        counts = weekly.verified_schedule_counts(schedule, "1610612743")
        self.assertEqual(counts["9"]["scheduledGames"], 2)
        self.assertEqual(counts["10"]["scheduledGames"], 1)
        self.assertEqual(counts["11"]["scheduledGames"], 1)
        decisions = weekly.decisions_fixture(decisions_path)
        self.assertEqual(decisions, player_outputs.load_decisions_fixture(decisions_path))
        evidence = player_outputs.fixture_evidence(schedule, decisions)
        self.assertTrue(evidence["trueOneGameWeek"])
        self.assertTrue(evidence["crossWeekPostponement"])
        self.assertTrue(evidence["unknownTipoff"])
        self.assertTrue(evidence["unresolvedFinalDecision"])
        self.assertEqual(evidence["decisionCount"], 3)
        self.assertIn({"team": "1610612743", "week": 10}, evidence["oneGameWeekTeams"])
        self.assertIsNone(weekly.provisional_week_for({"games": [
            {"gameId": "g-u", "week": 9, "weekAssignmentVerified": False,
             "weekAssignmentSource": "unverified", "tipoff": None, "verifiedTipoff": None}]},
            "g-u"))
        unverified_counts, metadata = player_outputs.schedule_week_counts(
            {"scheduleVersion": "v", "knownFrom": "2026-12-17T00:00:00+00:00",
             "games": [dict(unknown, weekAssignmentVerified=False)]},
            {"1610612747"}, as_of="2026-12-18T00:00:00+00:00")
        self.assertFalse(unverified_counts["9"]["verified"])
        self.assertIsNone(unverified_counts["9"]["scheduledGames"])
        self.assertEqual(unverified_counts["9"]["unverifiedGames"], 1)
        self.assertEqual(unverified_counts["9"]["tipoffUnknown"], 1)
        self.assertTrue(metadata["available"])

        saved = next(item for item in decisions if item["decisionId"] == "task6-dec-0002")
        self.assertEqual(saved["odds"]["selectedGameIds"], ["0022600903", "0022601002"])
        self.assertIn("weeklyBestIfPlays", saved["odds"])
        self.assertIn("pathModelVersion", saved["odds"])
        self.assertEqual(saved["gradeStatus"], "pending")
        self.assertEqual(saved["result"]["reason"], "FINAL_UNRESOLVED")
        self.assertIsNone(saved["result"]["strictBeat"])
        for item in decisions:
            self.assertEqual(item["leagueId"], "1411448359499075584")
            self.assertEqual(item["rosterId"], "7")
            for game in item["odds"]["games"]:
                self.assertIn("pBeatsScoreIfPlays", game)
        with TemporaryDirectory() as tmp:
            broken = json.loads(schedule_path.read_text())
            del broken["games"][0]["weekAssignmentVerified"]
            bad_schedule = Path(tmp) / "schedule.json"
            bad_schedule.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                weekly.schedule_fixture(bad_schedule)
            bad_boundary = json.loads(schedule_path.read_text())
            bad_boundary["boundaries"][0]["startAt"] = bad_boundary["boundaries"][0]["endAt"]
            bad_boundary_path = Path(tmp) / "boundaries.json"
            bad_boundary_path.write_text(json.dumps(bad_boundary))
            with self.assertRaises(ValueError):
                player_outputs.load_schedule_fixture(bad_boundary_path)
            bad_decisions = json.loads(decisions_path.read_text())
            del bad_decisions["decisions"][0]["odds"]["games"][0]["pBeatsScoreIfPlays"]
            bad_decisions_path = Path(tmp) / "decisions.json"
            bad_decisions_path.write_text(json.dumps(bad_decisions))
            with self.assertRaises(ValueError):
                weekly.decisions_fixture(bad_decisions_path)
            bad_decisions_two = json.loads(decisions_path.read_text())
            del bad_decisions_two["decisions"][0]["gradeStatus"]
            bad_decisions_two_path = Path(tmp) / "decisions2.json"
            bad_decisions_two_path.write_text(json.dumps(bad_decisions_two))
            with self.assertRaises(ValueError):
                player_outputs.load_decisions_fixture(bad_decisions_two_path)


    def test_task6_predeclaration_artifact_and_validation_gate_helpers(self):
        criteria = weekly_validation.load_predeclared()
        self.assertEqual(criteria["criteriaVersion"], "task6-weekly-path-gate-1")
        self.assertEqual(criteria["frozenAt"], "2026-12-19T11:14:58Z")
        self.assertEqual(criteria["cohort"]["developmentWeeks"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(criteria["cohort"]["holdoutWeeks"], [8, 9])
        self.assertEqual(criteria["metricsAndGate"]["meaningfulBrierImprovementAbsolute"], 0.002)
        self.assertEqual(criteria["metricsAndGate"]["crpsWorseningTolerance"], 0.005)
        self.assertEqual(criteria["pathModels"]["default"], "independent")
        self.assertEqual(criteria["pathModels"]["challenger"], "shared_role")
        with TemporaryDirectory() as tmp:
            tampered = json.loads(Path(weekly_validation.CRITERIA_PATH).read_text())
            tampered["metricsAndGate"]["meaningfulBrierImprovementAbsolute"] = 0.0
            path = Path(tmp) / "criteria.json"
            path.write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                weekly_validation.load_predeclared(path)
        self.assertAlmostEqual(weekly_validation._crps([1, 2, 3], 2), 2 / 9, places=9)
        self.assertEqual(weekly_validation._quantiles([1, 2, 3])[0]["p50"], 2.0)
        cases = ([{"week": 8, "pairedBrierGainIndependentMinusShared": 0.003}] * 4
                 + [{"week": 9, "pairedBrierGainIndependentMinusShared": 0.0}] * 4)
        first = weekly_validation._week_block_bootstrap(cases, [8, 9], 200, 20261219)
        second = weekly_validation._week_block_bootstrap(cases, [8, 9], 200, 20261219)
        self.assertEqual(first, second)
        self.assertEqual(first["availableWeeks"], [8, 9])
        self.assertEqual(first["pointEstimateIndependentMinusShared"], 0.0015)
        self.assertEqual(first["lower"], 0.0)
        self.assertGreater(first["upper"], 0.0)
        failed = weekly_validation._week_block_bootstrap([], [8, 9], 200, 20261219)
        self.assertEqual(failed["n"], 0)
        self.assertEqual(failed["reason"], "NO_HOLDOUT_CASES")


class PlayerScheduleCountsTest(unittest.TestCase):
    """Task 3 audit coverage for complete team schedules in player lookups."""

    DEN = "1610612743"
    UTA = "1610612762"
    BOS = "1610612738"
    PHX = "1610612756"
    DAL = "1610612742"
    LAL = "1610612747"
    LAC = "1610612746"
    GSW = "1610612744"
    MIA = "1610612748"
    SAC = "1610612758"
    BKN = "1610612751"
    ISSUED = "2026-12-24T12:00:00+00:00"

    @staticmethod
    def _fixture():
        return json.loads(
            (Path(__file__).with_name("fixtures") / "task3" / "schedule.json").read_text())

    @staticmethod

    def _appearance(player, team, game, day, minutes=30.0, pts=20.0,
                    status="played", reason=None):
        minutes = float(minutes)
        played = minutes > 0
        fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
            pts, fgm=7, fg3m=2, ftm=4, fga=16, fg3a=5, fta=4)
        return {
            "game": game, "date": day, "player": str(player), "team": team,
            "opponent": "OPP", "min": minutes, "starter": played,
            "status": status if played else (status or "dnp"), "reason": reason,
            "pts": float(pts) if played else 0.0,
            "fgm": fgm if played else 0, "fga": fga if played else 0,
            "fg3m": fg3m if played else 0, "fg3a": fg3a if played else 0,
            "ftm": ftm if played else 0, "fta": fta if played else 0,
            "oreb": 1 if played else 0, "dreb": 4 if played else 0,
            "ast": 6 if played else 0, "stl": 1 if played else 0,
            "blk": 0, "tov": 2 if played else 0, "pf": 1 if played else 0,
            "tf": 0, "ff": 0,
        }

    @staticmethod

    def _forecast(game_id, day, tipoff, week, draws=(20, 25, 30)):
        return {
            "gameId": game_id, "date": day, "week": week, "tipoff": tipoff,
            "forecastBasis": "assumes_playing", "_draws": list(draws),
        }

    @staticmethod

    def _insert_snapshot(db, snapshot, roster="7"):
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                   (str(snapshot["leagueId"]), str(roster), snapshot["issuedAt"],
                    pack(snapshot)))

    @staticmethod

    def _run_cli(path, argv):
        cli_main = importlib.import_module("fantasy_projections.__main__")
        buffer = io.StringIO()
        with mock.patch.object(sys, "argv", [
                "fantasy_projections", "--db", str(path), *argv]):
            with redirect_stdout(buffer):
                cli_main.cli()
        return json.loads(buffer.getvalue())

    @staticmethod

    def _week(week_counts, week):
        return next(row for row in week_counts if str(row["week"]) == str(week))


    def _seed_task3_fixture(self, path):
        db = connect(path)
        fixture = self._fixture()
        imported = schedule.import_contract_schedule(db, fixture, league="1")
        known = "2026-12-23T12:00:00+00:00"
        rows_by_player = {
            "101": [
                self._appearance("101", self.DEN, "0022600801", "2026-12-07", 32, 30),
                self._appearance("101", self.DEN, "0022600802", "2026-12-09", 32, 28),
                self._appearance("101", self.DEN, "0022600901", "2026-12-14", 32, 31),
                self._appearance("101", self.DEN, "0022600902", "2026-12-16", 0, 0,
                                 status="dnp", reason="rest"),
            ],
            "102": [
                self._appearance("102", self.BOS, "0022600904", "2026-12-15", 8, 5),
            ],
            "103": [
                self._appearance("103", self.PHX, "0022600803", "2026-12-08", 30, 25),
                self._appearance("103", self.PHX, "0022600905", "2026-12-15", 30, 27),
                self._appearance("103", self.PHX, "0022600906", "2026-12-17", 0, 0,
                                 status="dnp", reason="rest"),
            ],
            "104": [
                self._appearance("104", self.LAL, "0022600804", "2026-12-10", 30, 20),
            ],
            "105": [
                self._appearance("105", self.GSW, "0022600805", "2026-12-08", 30, 24),
                self._appearance("105", self.GSW, "0022600907", "2026-12-14", 30, 26),
                self._appearance("105", self.MIA, "0022600910", "2026-12-17", 30, 33),
                self._appearance("105", self.MIA, "0022600911", "2026-12-19", 0, 0,
                                 status="dnp", reason="rest"),
            ],
            "106": [
                self._appearance("106", self.SAC, "0022600806", "2026-12-09", 36, 18),
                self._appearance("106", self.SAC, "0022600912", "2026-12-16", 30, 35),
            ],
            "107": [
                self._appearance("107", self.BKN, "0022600807", "2026-12-10", 30, 21),
            ],
            "108": [
                self._appearance("108", self.LAC, "0022601001", "2026-12-21", 30, 40),
            ],
        }
        rows = [row for pid in sorted(rows_by_player)
                for row in rows_by_player[pid]]
        _save_appearances(db, rows, known)
        trade = service.add_role_event(
            db, player="105", event_type="trade", effective_date="2026-12-17",
            known_from="2026-12-16T12:00:00+00:00", team=self.MIA,
            note="midweek trade")
        service.add_role_event(
            db, player="106", event_type="minutes_cap", effective_date="2026-12-16",
            end_date="2026-12-16", known_from="2026-12-15T12:00:00+00:00",
            note="documented cap above numeric floor")
        people = {
            "101": {"id": "101", "name": "Player 101", "team": "DEN",
                    "nbaTeamId": self.DEN},
            "102": {"id": "102", "name": "Player 102", "team": "BOS",
                    "nbaTeamId": self.BOS},
            "103": {"id": "103", "name": "Player 103", "team": "PHX",
                    "nbaTeamId": self.PHX},
            "104": {"id": "104", "name": "Player 104", "team": "LAL",
                    "nbaTeamId": self.LAL},
            "105": {"id": "105", "name": "Player 105", "team": "MIA",
                    "nbaTeamId": self.MIA},
            "106": {"id": "106", "name": "Player 106", "team": "SAC",
                    "nbaTeamId": self.SAC},
            "107": {"id": "107", "name": "Player 107", "team": "BKN",
                    "nbaTeamId": self.BKN},
            "108": {"id": "108", "name": "Player 108", "team": "LAC",
                    "nbaTeamId": self.LAC},
        }
        forecasts = {
            "101": [
                self._forecast("0022601101", "2026-12-29",
                               "2026-12-30T00:00:00+00:00", 11),
                self._forecast("0022601102", "2026-12-31",
                               "2027-01-01T02:00:00+00:00", 11),
            ],
            "102": [],
            "103": [],
            "104": [
                self._forecast("0022601002", "2026-12-25",
                               "2026-12-26T03:00:00+00:00", 10),
            ],
            "105": [],
            "106": [],
            "107": [
                self._forecast("0022600913", "2026-12-17",
                               "2026-12-18T00:30:00+00:00", 9),
            ],
            "108": [
                self._forecast("0022601002", "2026-12-25",
                               "2026-12-26T03:00:00+00:00", 10),
            ],
        }
        snapshot = {
            "schemaVersion": 1, "modelVersion": "quarter-role-closing-6",
            "scoringVersion": "s1", "leagueId": "1", "leagueName": "Task 3",
            "rosterId": "7", "username": "tester", "issuedAt": self.ISSUED,
            "dataThrough": "2026-12-23", "season": "2026", "currentWeek": 10,
            "scheduleVersion": fixture["scheduleVersion"],
            "scheduleKnownFrom": fixture["knownFrom"],
            "boundaryRevisionId": imported["boundaryRevisionId"],
            "scoringWeights": {"pts": 1.0}, "scheduleWeeksByDate": {},
            "sources": {}, "state": "complete", "validation": None,
            "people": people,
            "roster": [{"playerId": pid, "sleeperId": str(1000 + int(pid)),
                        "name": people[pid]["name"]} for pid in sorted(people)],
            "forecasts": forecasts,
            "results": {pid: [] for pid in sorted(people)},
            "forms": {},
        }
        self._insert_snapshot(db, snapshot)
        db.commit()
        return db, snapshot, rows_by_player, imported, trade


    def test_integration_fixture_cli_api_and_three_one_game_distinctions(self):
        import http.client
        import threading
        from http.server import ThreadingHTTPServer

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "task3.db"
            db, snapshot, _, imported, _ = self._seed_task3_fixture(path)
            try:
                resolved = schedule.resolved_schedule_games(
                    db, league="1", season="2026", cutoff=self.ISSUED)
                self.assertEqual(resolved["scheduleVersion"],
                                 self._fixture()["scheduleVersion"])
                self.assertEqual(resolved["boundaryRevisionId"],
                                 imported["boundaryRevisionId"])
                den_week9 = sorted({
                    str(game["gameId"]) for game in resolved["games"]
                    if int(game["week"]) == 9 and self.DEN in {
                        str(game.get("homeTeamId")), str(game.get("awayTeamId"))}})
                self.assertEqual(den_week9, ["0022600901", "0022600902", "0022600903"])
                self.assertEqual(
                    sum(1 for game in resolved["games"]
                        if str(game["gameId"]) == "0022600901"), 2)

                view_101 = service.player_view(snapshot, "101", db=db)
                coverage_101 = view_101["weekScheduleCoverage"]
                self.assertTrue(coverage_101["available"])
                self.assertEqual(coverage_101["sourceKind"], "stored_schedule_revision")
                self.assertEqual(coverage_101["scheduleVersion"],
                                 self._fixture()["scheduleVersion"])
                self.assertEqual(coverage_101["duplicateGameIds"], ["0022600901"])
                weeks_101 = {row["week"]: row for row in view_101["weekCounts"]}
                self.assertEqual(set(weeks_101), {8, 9, 10, 11})
                week8 = weeks_101[8]
                self.assertEqual(week8["scheduled"], 2)
                self.assertEqual(week8["scheduledGameIds"],
                                 ["0022600801", "0022600802"])
                self.assertEqual(week8["verifiedScheduledGameIds"],
                                 ["0022600801", "0022600802"])
                self.assertEqual(week8["played"], 2)
                self.assertEqual(week8["missingOutcomes"], 0)
                self.assertEqual(week8["minutesFloor"], 10.0)
                self.assertTrue(week8["weekComplete"])
                self.assertFalse(week8["finalHighMayChange"])
                week9 = weeks_101[9]
                self.assertEqual(week9["scheduled"], 3)
                self.assertEqual(week9["provisionalScheduled"], 0)
                self.assertEqual(week9["scheduledGameIds"],
                                 ["0022600901", "0022600902", "0022600903"])
                self.assertEqual(week9["verifiedScheduledGameIds"],
                                 ["0022600901", "0022600902", "0022600903"])
                self.assertEqual(week9["completed"], 3)
                self.assertEqual(week9["completedGameIds"],
                                 ["0022600901", "0022600902", "0022600903"])
                self.assertEqual(week9["played"], 1)
                self.assertEqual(week9["playedGameIds"], ["0022600901"])
                self.assertEqual(week9["verifiedDnp"], 1)
                self.assertEqual(week9["verifiedDnpGameIds"], ["0022600902"])
                self.assertEqual(week9["missingOutcomes"], 1)
                self.assertEqual(week9["missingCompletedOutcomeGameIds"],
                                 ["0022600903"])
                self.assertEqual(week9["qualifying"], 1)
                self.assertEqual(week9["qualifyingGameIds"], ["0022600901"])
                self.assertFalse(week9["teamScheduledOneGame"])
                self.assertTrue(week9["singleQualifyingAppearance"])
                self.assertFalse(week9["oneEligibleGameRemaining"])
                self.assertEqual(week9["minutesFloor"], 19.2)
                self.assertEqual(week9["minutesFloorUsualMinutes"], 32.0)
                self.assertEqual(week9["minutesFloorPriorAppearances"], 2)
                self.assertEqual(week9["coverageGaps"], ["DUPLICATE_GAME_ID_DEDUPED"])
                self.assertIn("MISSING_COMPLETED_PLAYER_OUTCOMES",
                              week9["incompleteReasons"])
                self.assertTrue(week9["finalHighMayChange"])
                self.assertFalse(week9["weekComplete"])
                week10 = weeks_101[10]
                self.assertEqual(week10["scheduled"], 0)
                self.assertTrue(week10["scheduleVerified"])
                self.assertFalse(week10["teamScheduledOneGame"])
                self.assertIn("CURRENT_WEEK_INCOMPLETE",
                              week10["incompleteReasons"])
                self.assertEqual(week10["completed"], 0)
                self.assertEqual(week10["missingOutcomes"], 0)
                self.assertTrue(week10["finalHighMayChange"])
                week11 = weeks_101[11]
                self.assertEqual(week11["scheduled"], 2)
                self.assertEqual(week11["scheduledGameIds"],
                                 ["0022601101", "0022601102"])
                self.assertEqual(week11["scheduledFuture"], 2)
                self.assertEqual(week11["scheduledFutureGameIds"],
                                 ["0022601101", "0022601102"])
                self.assertEqual(week11["forecastGames"], 2)
                self.assertEqual(week11["eligibleForecasts"], 2)
                self.assertEqual(week11["eligibleForecastGameIds"],
                                 ["0022601101", "0022601102"])
                self.assertFalse(week11["oneEligibleGameRemaining"])
                self.assertFalse(week11["teamScheduledOneGame"])
                self.assertIn("SCHEDULED_FUTURE_GAME", week11["incompleteReasons"])

                # All three one-game distinctions on the same fixture.
                view_102 = service.player_view(snapshot, "102", db=db)
                week_102 = self._week(view_102["weekCounts"], 9)
                self.assertTrue(week_102["teamScheduledOneGame"])
                self.assertEqual(week_102["scheduled"], 1)
                self.assertEqual(week_102["scheduledGameIds"], ["0022600904"])
                self.assertEqual(week_102["played"], 1)
                self.assertEqual(week_102["qualifying"], 0)
                self.assertFalse(week_102["singleQualifyingAppearance"])
                self.assertFalse(week_102["oneEligibleGameRemaining"])
                self.assertEqual(week_102["minutesFloor"], 10.0)

                view_103 = service.player_view(snapshot, "103", db=db)
                week_103 = self._week(view_103["weekCounts"], 9)
                self.assertFalse(week_103["teamScheduledOneGame"])
                self.assertEqual(week_103["scheduled"], 2)
                self.assertEqual(week_103["scheduledGameIds"],
                                 ["0022600905", "0022600906"])
                self.assertEqual(week_103["played"], 1)
                self.assertEqual(week_103["verifiedDnp"], 1)
                self.assertEqual(week_103["verifiedDnpGameIds"], ["0022600906"])
                self.assertEqual(week_103["qualifying"], 1)
                self.assertEqual(week_103["qualifyingGameIds"], ["0022600905"])
                self.assertTrue(week_103["singleQualifyingAppearance"])
                self.assertFalse(week_103["oneEligibleGameRemaining"])
                self.assertTrue(week_103["weekComplete"])

                view_104 = service.player_view(snapshot, "104", db=db)
                week_104 = self._week(view_104["weekCounts"], 10)
                self.assertFalse(week_104["teamScheduledOneGame"])
                self.assertEqual(week_104["scheduled"], 2)
                self.assertEqual(week_104["scheduledGameIds"],
                                 ["0022601001", "0022601002"])
                self.assertEqual(week_104["completed"], 1)
                self.assertEqual(week_104["completedGameIds"], ["0022601001"])
                self.assertEqual(week_104["missingOutcomes"], 1)
                self.assertEqual(week_104["missingCompletedOutcomeGameIds"],
                                 ["0022601001"])
                self.assertEqual(week_104["scheduledFuture"], 1)
                self.assertEqual(week_104["scheduledFutureGameIds"], ["0022601002"])
                self.assertEqual(week_104["eligibleForecasts"], 1)
                self.assertEqual(week_104["eligibleForecastGameIds"], ["0022601002"])
                self.assertTrue(week_104["oneEligibleGameRemaining"])
                self.assertFalse(week_104["singleQualifyingAppearance"])

                # Midweek trade: only games played for each verified team
                # spell count, across both teams.
                view_105 = service.player_view(snapshot, "105", db=db)
                week_105 = self._week(view_105["weekCounts"], 9)
                self.assertEqual(week_105["scheduled"], 3)
                self.assertEqual(week_105["scheduledGameIds"],
                                 ["0022600907", "0022600910", "0022600911"])
                self.assertEqual(week_105["verifiedScheduledGameIds"],
                                 ["0022600907", "0022600910", "0022600911"])
                self.assertEqual(week_105["teams"], [self.GSW, self.MIA])
                self.assertIsNone(week_105["team"])
                self.assertEqual(week_105["played"], 2)
                self.assertEqual(week_105["playedGameIds"],
                                 ["0022600907", "0022600910"])
                self.assertEqual(week_105["verifiedDnp"], 1)
                self.assertEqual(week_105["verifiedDnpGameIds"], ["0022600911"])
                self.assertEqual(week_105["missingOutcomes"], 0)
                self.assertEqual(week_105["qualifying"], 2)
                self.assertFalse(week_105["teamScheduledOneGame"])
                self.assertTrue(week_105["weekComplete"])
                self.assertEqual(week_105["incompleteReasons"], [])
                self.assertTrue(view_105["weekScheduleCoverage"]["membershipVerified"])

                # Documented cap above the numeric floor still excludes.
                view_106 = service.player_view(snapshot, "106", db=db)
                week_106 = self._week(view_106["weekCounts"], 9)
                self.assertEqual(week_106["scheduled"], 1)
                self.assertTrue(week_106["teamScheduledOneGame"])
                self.assertEqual(week_106["minutesFloor"], 20.0)
                self.assertEqual(week_106["played"], 1)
                self.assertEqual(week_106["restrictedAppearances"], 1)
                self.assertEqual(week_106["restrictedGameIds"], ["0022600912"])
                self.assertEqual(week_106["qualifying"], 0)
                self.assertFalse(week_106["singleQualifyingAppearance"])

                # Postponement with a stale scheduled tipoff stays unresolved.
                view_107 = service.player_view(snapshot, "107", db=db)
                week_107 = self._week(view_107["weekCounts"], 9)
                self.assertIsNone(week_107["scheduled"])
                self.assertEqual(week_107["provisionalScheduled"], 1)
                self.assertEqual(week_107["provisionalScheduledGameIds"],
                                 ["0022600913"])
                self.assertEqual(week_107["verifiedScheduledGameIds"], [])
                self.assertIsNone(week_107["teamScheduledOneGame"])
                self.assertFalse(week_107["scheduleVerified"])
                self.assertEqual(week_107["unresolvedGameIds"], ["0022600913"])
                self.assertTrue(week_107["oneEligibleGameRemaining"])
                self.assertIn("GAME_RESCHEDULE_OR_TIMING_UNRESOLVED",
                              week_107["incompleteReasons"])
                self.assertIn("WEEK_ASSIGNMENT_PROVISIONAL",
                              week_107["incompleteReasons"])
                self.assertIn("WEEK_ASSIGNMENT_PROVISIONAL",
                              week_107["coverageGaps"])
                self.assertTrue(week_107["finalHighMayChange"])

                # Incomplete current week is counted but excluded from highs.
                view_108 = service.player_view(snapshot, "108", db=db)
                week_108 = self._week(view_108["weekCounts"], 10)
                self.assertEqual(week_108["scheduled"], 2)
                self.assertEqual(week_108["completed"], 1)
                self.assertEqual(week_108["played"], 1)
                self.assertEqual(week_108["scheduledFuture"], 1)
                self.assertEqual(week_108["eligibleForecasts"], 1)
                self.assertFalse(week_108["teamScheduledOneGame"])
                self.assertIn("CURRENT_WEEK_INCOMPLETE",
                              week_108["incompleteReasons"])
                self.assertIn("SCHEDULED_FUTURE_GAME",
                              week_108["incompleteReasons"])
                self.assertTrue(week_108["finalHighMayChange"])

                # History uses the same resolver, floor, restrictions and
                # incomplete-week high exclusions.
                history_101 = service.player_history(
                    db, snapshot, "101", 10, "appearances")
                highs_101 = {row["week"]: row for row in
                             history_101["weeklyHighs"]["highs"]}
                self.assertEqual(set(highs_101), {"8"})
                self.assertEqual(highs_101["8"]["high"], 30.0)
                self.assertEqual(highs_101["8"]["scheduledGames"], 2)
                self.assertEqual(highs_101["8"]["scheduledGameIds"],
                                 ["0022600801", "0022600802"])
                self.assertFalse(highs_101["8"]["teamScheduledOneGame"])
                excluded_101 = {
                    row["week"]: row["reasons"]
                    for row in history_101["weeklyHighs"]["excludedIncompleteWeeks"]}
                self.assertIn("9", excluded_101)
                self.assertIn("MISSING_COMPLETED_PLAYER_OUTCOMES",
                              excluded_101["9"])
                self.assertTrue(history_101["weeklyHighs"]["scheduleCoverage"]["available"])
                self.assertEqual(history_101["weekCounts"],
                                 view_101["weekCounts"])

                history_102 = service.player_history(
                    db, snapshot, "102", 10, "appearances")
                self.assertEqual(history_102["weeklyHighs"]["highs"], [])
                self.assertEqual(history_102["weeklyHighs"]["weeks"], 0)

                history_103 = service.player_history(
                    db, snapshot, "103", 10, "appearances")
                highs_103 = {row["week"]: row for row in
                             history_103["weeklyHighs"]["highs"]}
                self.assertEqual(highs_103["9"]["high"], 27.0)
                self.assertEqual(highs_103["9"]["qualifyingGames"], 1)
                self.assertTrue(highs_103["9"]["tentative"])
                self.assertEqual(highs_103["9"]["scheduledGames"], 2)
                self.assertFalse(highs_103["9"]["teamScheduledOneGame"])
                self.assertEqual(highs_103["9"]["scheduledGameIds"],
                                 ["0022600905", "0022600906"])
                self.assertEqual(highs_103["9"]["minutesFloor"], 18.0)

                history_105 = service.player_history(
                    db, snapshot, "105", 10, "appearances")
                highs_105 = {row["week"]: row for row in
                             history_105["weeklyHighs"]["highs"]}
                self.assertEqual(highs_105["9"]["high"], 33.0)
                self.assertEqual(highs_105["9"]["qualifyingGames"], 2)
                self.assertFalse(highs_105["9"]["tentative"])
                self.assertEqual(highs_105["9"]["scheduledGames"], 3)
                self.assertEqual(highs_105["9"]["scheduledGameIds"],
                                 ["0022600907", "0022600910", "0022600911"])
                self.assertFalse(highs_105["9"]["teamScheduledOneGame"])
                self.assertTrue(highs_105["9"]["scheduleVerified"])
                self.assertNotIn("9", {
                    row["week"] for row in
                    history_105["weeklyHighs"]["excludedIncompleteWeeks"]})

                history_106 = service.player_history(
                    db, snapshot, "106", 10, "appearances")
                highs_106 = {row["week"]: row for row in
                             history_106["weeklyHighs"]["highs"]}
                self.assertEqual(set(highs_106), {"8"})
                self.assertEqual(history_106["weeklyHighs"]["restrictionExclusions"], 1)
                self.assertEqual(history_106["summary"]["restrictedAppearances"], 1)
                restricted_game = next(
                    row for row in history_106["games"]
                    if row["date"] == "2026-12-16")
                self.assertTrue(restricted_game["minutesRestricted"])

                history_108 = service.player_history(
                    db, snapshot, "108", 10, "appearances")
                self.assertEqual(history_108["weeklyHighs"]["highs"], [])
                excluded_108 = {
                    row["week"]: row["reasons"]
                    for row in history_108["weeklyHighs"]["excludedIncompleteWeeks"]}
                self.assertIn("10", excluded_108)
                self.assertIn("CURRENT_WEEK_INCOMPLETE", excluded_108["10"])

                # Normal CLI entry points: roster projections, player-lookup
                # (with date-filtered forecast selection), player-history.
                projections = self._run_cli(
                    path, ["projections", "--league", "1", "--roster", "7"])
                cli_players = {row["playerId"]: row
                               for row in projections["players"]}
                for pid in snapshot["people"]:
                    self.assertIn("weekCounts", cli_players[pid])
                    self.assertIn("weekScheduleCoverage", cli_players[pid])
                cli_102 = self._week(cli_players["102"]["weekCounts"], 9)
                cli_103 = self._week(cli_players["103"]["weekCounts"], 9)
                cli_104 = self._week(cli_players["104"]["weekCounts"], 10)
                self.assertTrue(cli_102["teamScheduledOneGame"])
                self.assertTrue(cli_103["singleQualifyingAppearance"])
                self.assertTrue(cli_104["oneEligibleGameRemaining"])
                self.assertFalse(cli_102["singleQualifyingAppearance"])
                self.assertFalse(cli_103["oneEligibleGameRemaining"])
                self.assertFalse(cli_104["teamScheduledOneGame"])

                lookup_105 = self._run_cli(
                    path, ["player-lookup", "--league", "1", "--roster", "7",
                           "--player", "105"])
                self.assertEqual(lookup_105["player"]["id"], "105")
                self.assertEqual(self._week(lookup_105["weekCounts"], 9)
                                 ["scheduledGameIds"],
                                 ["0022600907", "0022600910", "0022600911"])

                filtered = self._run_cli(
                    path, ["player-lookup", "--league", "1", "--roster", "7",
                           "--player", "101", "--from", "2026-12-30",
                           "--to", "2026-12-31"])
                self.assertEqual([game["gameId"] for game in filtered["games"]],
                                 ["0022601102"])
                filtered_week11 = self._week(filtered["weekCounts"], 11)
                self.assertEqual(filtered_week11["scheduled"], 2)
                self.assertEqual(filtered_week11["eligibleForecasts"], 2)
                self.assertEqual(filtered_week11["forecastGameIds"],
                                 ["0022601101", "0022601102"])

                cli_history = self._run_cli(
                    path, ["player-history", "--league", "1", "--roster", "7",
                           "--player", "105", "--last-n", "10"])
                cli_highs = {row["week"]: row for row in
                             cli_history["weeklyHighs"]["highs"]}
                self.assertEqual(cli_highs["9"]["high"], 33.0)
                self.assertEqual(cli_highs["9"]["scheduledGames"], 3)
                self.assertEqual(self._week(cli_history["weekCounts"], 9)
                                 ["scheduledGameIds"],
                                 ["0022600907", "0022600910", "0022600911"])

                # Normal REST API entry points on the same fixture.
                cli_main = importlib.import_module("fantasy_projections.__main__")
                server = ThreadingHTTPServer(
                    ("127.0.0.1", 0), cli_main.handler(str(path)))
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                connection = None
                try:
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", server.server_port)

                    def get_json(endpoint):
                        connection.request("GET", endpoint)
                        response = connection.getresponse()
                        body = json.loads(response.read())
                        self.assertEqual(response.status, 200, body)
                        return body

                    api_roster = get_json(
                        "/api/v1/leagues/1/rosters/7/projections")
                    api_players = {row["playerId"]: row
                                   for row in api_roster["players"]}
                    api_102 = self._week(api_players["102"]["weekCounts"], 9)
                    api_103 = self._week(api_players["103"]["weekCounts"], 9)
                    api_104 = self._week(api_players["104"]["weekCounts"], 10)
                    self.assertTrue(api_102["teamScheduledOneGame"])
                    self.assertTrue(api_103["singleQualifyingAppearance"])
                    self.assertTrue(api_104["oneEligibleGameRemaining"])
                    self.assertFalse(api_102["singleQualifyingAppearance"])
                    self.assertFalse(api_103["oneEligibleGameRemaining"])
                    self.assertFalse(api_104["teamScheduledOneGame"])
                    self.assertEqual(
                        api_players["105"]["weekScheduleCoverage"]["sourceKind"],
                        "stored_schedule_revision")

                    api_lookup = get_json(
                        "/api/v1/leagues/1/players/101/projections"
                        "?from=2026-12-30&to=2026-12-31")
                    self.assertEqual([game["gameId"]
                                      for game in api_lookup["games"]],
                                     ["0022601102"])
                    api_week11 = self._week(api_lookup["weekCounts"], 11)
                    self.assertEqual(api_week11["scheduled"], 2)
                    self.assertEqual(api_week11["eligibleForecasts"], 2)

                    api_history = get_json(
                        "/api/v1/leagues/1/players/105/history"
                        "?lastN=10&window=teamGames")
                    api_highs = {row["week"]: row for row in
                                 api_history["weeklyHighs"]["highs"]}
                    self.assertEqual(api_highs["9"]["high"], 33.0)
                    self.assertEqual(api_highs["9"]["scheduledGames"], 3)
                    self.assertEqual(self._week(api_history["weekCounts"], 9)
                                     ["scheduledGameIds"],
                                     ["0022600907", "0022600910", "0022600911"])
                    self.assertTrue(api_history["weekScheduleCoverage"]["available"])
                finally:
                    if connection is not None:
                        connection.close()
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=5)
            finally:
                db.close()


    def test_provisional_membership_and_missing_schedule_are_nullable(self):
        with TemporaryDirectory() as tmp:
            # Legacy snapshot with no schedule revision and no compact copy.
            path_a = Path(tmp) / "legacy.db"
            db_a = connect(path_a)
            snapshot = {
                "schemaVersion": 1, "modelVersion": "quarter-role-closing-6",
                "scoringVersion": "s1", "leagueId": "9", "rosterId": "7",
                "issuedAt": self.ISSUED, "dataThrough": "2026-12-23",
                "currentWeek": 10, "scoringWeights": {"pts": 1.0},
                "scheduleWeeksByDate": {"2026-12-15": 9},
                "people": {"401": {"id": "401", "name": "Proxy",
                                   "nbaTeamId": "100"}},
                "forecasts": {"401": [self._forecast(
                    "9001", "2026-12-15", "2026-12-16T00:00:00+00:00", 9)]},
                "results": {"401": []}, "roster": [{"playerId": "401"}]}
            try:
                _save_appearances(db_a, [self._appearance(
                    "401", "100", "9001", "2026-12-15", 30, 20)],
                    "2026-12-18T00:00:00+00:00")
                db_a.commit()
                no_db = service.player_view(snapshot, "401")
                self.assertFalse(no_db["weekScheduleCoverage"]["available"])
                self.assertEqual(no_db["weekScheduleCoverage"]["reason"],
                                 "SCHEDULE_WEEK_COUNTS_NOT_SAVED")
                self.assertTrue(no_db["weekScheduleCoverage"]["legacySnapshot"])
                legacy_week = self._week(no_db["weekCounts"], 9)
                self.assertIsNone(legacy_week["scheduled"])
                self.assertIsNone(legacy_week["provisionalScheduled"])
                self.assertIsNone(legacy_week["scheduleVerified"])
                self.assertIsNone(legacy_week["teamScheduledOneGame"])
                self.assertEqual(legacy_week["played"], 0)
                self.assertIn("SCHEDULE_WEEK_COUNTS_NOT_SAVED",
                              legacy_week["coverageGaps"])

                with_db = service.player_view(snapshot, "401", db=db_a)
                self.assertEqual(with_db["weekScheduleCoverage"]["reason"],
                                 "SCHEDULE_NOT_AVAILABLE")
                missing_week = self._week(with_db["weekCounts"], 9)
                self.assertIsNone(missing_week["scheduled"])
                self.assertIsNone(missing_week["teamScheduledOneGame"])
                self.assertIsNone(missing_week["completed"])
                self.assertIsNone(missing_week["missingOutcomes"])
                self.assertIsNone(missing_week["scheduledFuture"])
                self.assertEqual(missing_week["played"], 1)
                self.assertEqual(missing_week["eligibleForecasts"], 1)
                self.assertIn("SCHEDULE_NOT_AVAILABLE", missing_week["coverageGaps"])

                legacy_history = service.player_history(
                    db_a, snapshot, "401", 10, "appearances")
                self.assertFalse(
                    legacy_history["weeklyHighs"]["scheduleCoverage"]["available"])
                legacy_high = next(
                    row for row in legacy_history["weeklyHighs"]["highs"]
                    if row["week"] == "9")
                self.assertEqual(legacy_high["high"], 20.0)
                self.assertIsNone(legacy_high["scheduledGames"])
                self.assertIsNone(legacy_high["scheduleVerified"])
                self.assertIn("SCHEDULE_NOT_AVAILABLE",
                              legacy_high["coverageGaps"])
            finally:
                db_a.close()

            # Unverified week assignment: one represented game stays provisional.
            path_b = Path(tmp) / "unverified.db"
            db_b = connect(path_b)
            try:
                schedule.store_schedule_revision(
                    db_b, {
                        "season": "2026", "teams": {"100": "AAA", "200": "BBB"},
                        "games": [{
                            "gameId": "9001", "week": 9, "date": "2026-12-15",
                            "tipoff": "2026-12-16T00:00:00+00:00",
                            "verifiedTipoff": "2026-12-16T00:00:00+00:00",
                            "status": 3, "homeTeamId": "100", "awayTeamId": "200",
                        }],
                    }, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00+00:00", season="2026")
                _save_appearances(db_b, [self._appearance(
                    "401", "100", "9001", "2026-12-15", 30, 20)],
                    "2026-12-18T00:00:00+00:00")
                db_b.commit()
                unverified = service.player_view(snapshot, "401", db=db_b)
                self.assertTrue(unverified["weekScheduleCoverage"]["available"])
                self.assertIsNone(unverified["weekScheduleCoverage"]["boundaryRevisionId"])
                unverified_week = self._week(unverified["weekCounts"], 9)
                self.assertIsNone(unverified_week["scheduled"])
                self.assertEqual(unverified_week["provisionalScheduled"], 1)
                self.assertEqual(unverified_week["provisionalScheduledGameIds"],
                                 ["9001"])
                self.assertEqual(unverified_week["verifiedScheduledGameIds"], [])
                self.assertFalse(unverified_week["scheduleVerified"])
                self.assertIsNone(unverified_week["teamScheduledOneGame"])
                self.assertIn("WEEK_ASSIGNMENT_PROVISIONAL",
                              unverified_week["coverageGaps"])
                self.assertIn("WEEK_ASSIGNMENT_PROVISIONAL",
                              unverified_week["incompleteReasons"])

                unverified_history = service.player_history(
                    db_b, snapshot, "401", 10, "appearances")
                unverified_high = next(
                    row for row in unverified_history["weeklyHighs"]["highs"]
                    if row["week"] == "9")
                self.assertIsNone(unverified_high["scheduledGames"])
                self.assertFalse(unverified_high["scheduleVerified"])
                self.assertEqual(unverified_high["provisionalScheduledGames"], 1)
                self.assertEqual(unverified_high["provisionalScheduledGameIds"],
                                 ["9001"])
                self.assertEqual(unverified_high["scheduledGameIds"], ["9001"])
                self.assertNotIn("teamScheduledOneGame", unverified_high)
            finally:
                db_b.close()

            # Verified boundary but only a snapshot-team proxy membership.
            path_c = Path(tmp) / "proxy.db"
            db_c = connect(path_c)
            try:
                schedule.store_schedule_revision(
                    db_c, {
                        "season": "2026", "teams": {"100": "AAA", "200": "BBB"},
                        "games": [{
                            "gameId": "9001", "week": 9, "date": "2026-12-15",
                            "tipoff": "2026-12-16T00:00:00+00:00",
                            "verifiedTipoff": "2026-12-16T00:00:00+00:00",
                            "status": 3, "homeTeamId": "100", "awayTeamId": "200",
                        }],
                    }, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00+00:00", season="2026")
                schedule.import_boundaries(
                    db_c, league="9", season="2026",
                    boundaries=[{"week": 9, "startAt": "2026-12-14T05:00:00+00:00",
                                 "endAt": "2026-12-21T05:00:00+00:00"}],
                    known_from="2026-12-01T00:00:00+00:00",
                    source="sleeper_matchup_calendar", verified=True)
                snapshot_c = {
                    "schemaVersion": 1, "leagueId": "9", "rosterId": "7",
                    "issuedAt": self.ISSUED, "currentWeek": 9, "season": "2026",
                    "scoringWeights": {"pts": 1.0},
                    "people": {"402": {"id": "402", "name": "Proxy Only",
                                       "nbaTeamId": "100"}},
                    "forecasts": {"402": []}, "results": {"402": []},
                    "roster": [{"playerId": "402"}],
                }
                proxy = service.player_view(snapshot_c, "402", db=db_c)
                coverage = proxy["weekScheduleCoverage"]
                self.assertTrue(coverage["available"])
                self.assertFalse(coverage["membershipVerified"])
                self.assertEqual(coverage["proxyTeam"], "100")
                self.assertEqual(coverage["proxyBasis"], "snapshot_team_proxy")
                proxy_week = self._week(proxy["weekCounts"], 9)
                self.assertIsNone(proxy_week["scheduled"])
                self.assertEqual(proxy_week["provisionalScheduled"], 1)
                self.assertEqual(proxy_week["provisionalScheduledGameIds"],
                                 ["9001"])
                self.assertFalse(proxy_week["scheduleVerified"])
                self.assertIsNone(proxy_week["teamScheduledOneGame"])
                self.assertIn("TEAM_MEMBERSHIP_PROVISIONAL",
                              proxy_week["coverageGaps"])
                self.assertNotIn("WEEK_ASSIGNMENT_PROVISIONAL",
                                 proxy_week["coverageGaps"])
                self.assertTrue(proxy_week["finalHighMayChange"])
            finally:
                db_c.close()

            # Last-played-team proxy for a game before the first verified row.
            path_d = Path(tmp) / "last-played.db"
            db_d = connect(path_d)
            try:
                schedule.store_schedule_revision(
                    db_d, {
                        "season": "2026", "teams": {"100": "AAA", "200": "BBB"},
                        "games": [
                            {"gameId": "9002", "week": 9, "date": "2026-12-15",
                             "tipoff": "2026-12-16T00:00:00+00:00",
                             "verifiedTipoff": "2026-12-16T00:00:00+00:00",
                             "status": 3, "homeTeamId": "200",
                             "awayTeamId": "100"},
                            {"gameId": "9003", "week": 9, "date": "2026-12-17",
                             "tipoff": "2026-12-18T00:00:00+00:00",
                             "verifiedTipoff": "2026-12-18T00:00:00+00:00",
                             "status": 3, "homeTeamId": "200",
                             "awayTeamId": "100"},
                        ],
                    }, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00+00:00", season="2026")
                schedule.import_boundaries(
                    db_d, league="9", season="2026",
                    boundaries=[{"week": 9, "startAt": "2026-12-14T05:00:00+00:00",
                                 "endAt": "2026-12-21T05:00:00+00:00"}],
                    known_from="2026-12-01T00:00:00+00:00",
                    source="sleeper_matchup_calendar", verified=True)
                _save_appearances(db_d, [self._appearance(
                    "403", "200", "9003", "2026-12-17", 30, 22)],
                    "2026-12-18T00:00:00+00:00")
                db_d.commit()
                snapshot_d = {
                    "schemaVersion": 1, "leagueId": "9", "rosterId": "7",
                    "issuedAt": self.ISSUED, "currentWeek": 10, "season": "2026",
                    "scoringWeights": {"pts": 1.0},
                    "people": {"403": {"id": "403", "name": "Traded Proxy",
                                       "nbaTeamId": "100"}},
                    "forecasts": {"403": []}, "results": {"403": []},
                    "roster": [{"playerId": "403"}],
                }
                last_played = service.player_view(snapshot_d, "403", db=db_d)
                coverage_d = last_played["weekScheduleCoverage"]
                self.assertEqual(coverage_d["proxyTeam"], "200")
                self.assertEqual(coverage_d["proxyBasis"], "last_played_team_proxy")
                self.assertEqual(coverage_d["snapshotTeam"], "100")
                self.assertTrue(coverage_d["membershipVerified"])
                week_d = self._week(last_played["weekCounts"], 9)
                self.assertIsNone(week_d["scheduled"])
                self.assertEqual(week_d["provisionalScheduled"], 1)
                self.assertEqual(week_d["verifiedScheduledGameIds"], ["9003"])
                self.assertEqual(week_d["provisionalScheduledGameIds"], ["9002"])
                self.assertEqual(week_d["scheduledGameIds"], ["9002", "9003"])
                self.assertIsNone(week_d["teamScheduledOneGame"])
                self.assertEqual(week_d["completed"], 2)
                self.assertEqual(week_d["missingCompletedOutcomeGameIds"], ["9002"])
                self.assertEqual(week_d["played"], 1)
                self.assertEqual(week_d["matchedPlayedGameIds"], ["9003"])
                self.assertIn("TEAM_MEMBERSHIP_PROVISIONAL",
                              week_d["coverageGaps"])
            finally:
                db_d.close()


    def test_custom_boundary_same_local_date_and_before_after_correction(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "boundary.db"
            db = connect(path)
            try:
                schedule.store_schedule_revision(
                    db, {
                        "season": "2026", "teams": {"101": "TMA", "201": "TMB"},
                        "games": [
                            {"gameId": "g0", "week": 8, "date": "2026-12-10",
                             "tipoff": "2026-12-11T00:00:00+00:00",
                             "verifiedTipoff": "2026-12-11T00:00:00+00:00",
                             "status": 3, "homeTeamId": "101",
                             "awayTeamId": "201"},
                            {"gameId": "g1", "week": 9, "date": "2026-12-16",
                             "tipoff": "2026-12-16T18:00:00+00:00",
                             "verifiedTipoff": "2026-12-16T18:00:00+00:00",
                             "status": 1, "homeTeamId": "101",
                             "awayTeamId": "201"},
                            {"gameId": "g2", "week": 9, "date": "2026-12-16",
                             "tipoff": "2026-12-17T02:00:00+00:00",
                             "verifiedTipoff": "2026-12-17T02:00:00+00:00",
                             "status": 1, "homeTeamId": "101",
                             "awayTeamId": "201"},
                        ],
                    }, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00+00:00", season="2026",
                    revision_id="sched-custom-v1")
                schedule.import_boundaries(
                    db, league="2", season="2026", known_from="2026-12-01T00:00:00+00:00",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-custom-v1", boundaries=[
                        {"week": 8, "startAt": "2026-12-08T05:00:00+00:00",
                         "endAt": "2026-12-15T05:00:00+00:00"},
                        {"week": 9, "startAt": "2026-12-15T05:00:00+00:00",
                         "endAt": "2026-12-18T05:00:00+00:00"},
                        {"week": 10, "startAt": "2026-12-18T05:00:00+00:00",
                         "endAt": "2026-12-25T05:00:00+00:00"},
                    ])
                _save_appearances(db, [self._appearance(
                    "601", "101", "g0", "2026-12-10", 30, 21)],
                    "2026-12-12T00:00:00+00:00")
                issued1 = "2026-12-15T12:00:00+00:00"
                issued2 = "2026-12-18T00:00:00+00:00"
                base = {
                    "schemaVersion": 1, "leagueId": "2", "rosterId": "7",
                    "season": "2026", "scoringWeights": {"pts": 1.0},
                    "scheduleVersion": "sched-custom-v1",
                    "people": {"601": {"id": "601", "name": "Boundary",
                                       "team": "TMA", "nbaTeamId": "101"}},
                    "forecasts": {"601": [
                        self._forecast("g1", "2026-12-16",
                                       "2026-12-16T18:00:00+00:00", 9),
                        self._forecast("g2", "2026-12-16",
                                       "2026-12-17T02:00:00+00:00", 9),
                    ]},
                    "results": {"601": []},
                    "roster": [{"playerId": "601", "sleeperId": "1",
                                "name": "Boundary"}],
                }
                snap1 = dict(base, issuedAt=issued1, dataThrough="2026-12-14",
                             currentWeek=9)
                snap2 = dict(base, issuedAt=issued2, dataThrough="2026-12-17",
                             currentWeek=10)
                self._insert_snapshot(db, snap1)
                self._insert_snapshot(db, snap2)
                db.commit()

                resolved1 = schedule.resolved_schedule_games(
                    db, league="2", season="2026", cutoff=issued1)
                self.assertEqual(resolved1["boundaryRevisionId"], "bnd-custom-v1")
                weeks1 = {game["gameId"]: game["week"]
                          for game in resolved1["games"]}
                self.assertEqual(weeks1, {"g0": 8, "g1": 9, "g2": 9})
                view1 = service.player_view(snap1, "601", db=db)
                self.assertEqual(view1["weekScheduleCoverage"]["boundaryRevisionId"],
                                 "bnd-custom-v1")
                week1_9 = self._week(view1["weekCounts"], 9)
                self.assertEqual(week1_9["scheduled"], 2)
                self.assertEqual(week1_9["scheduledGameIds"], ["g1", "g2"])
                self.assertFalse(week1_9["teamScheduledOneGame"])
                self.assertEqual(week1_9["scheduledFuture"], 2)
                self.assertTrue(week1_9["finalHighMayChange"])

                # Boundary correction moves the second late local-date game
                # across the week 9/10 boundary without changing its date.
                schedule.import_boundaries(
                    db, league="2", season="2026",
                    known_from="2026-12-16T12:00:00+00:00",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-custom-v2", boundaries=[
                        {"week": 8, "startAt": "2026-12-08T05:00:00+00:00",
                         "endAt": "2026-12-15T05:00:00+00:00"},
                        {"week": 9, "startAt": "2026-12-15T05:00:00+00:00",
                         "endAt": "2026-12-17T00:00:00+00:00"},
                        {"week": 10, "startAt": "2026-12-17T00:00:00+00:00",
                         "endAt": "2026-12-25T05:00:00+00:00"},
                    ])
                _save_appearances(db, [self._appearance(
                    "601", "101", "g1", "2026-12-16", 30, 24)],
                    "2026-12-17T12:00:00+00:00")
                db.commit()
                resolved2 = schedule.resolved_schedule_games(
                    db, league="2", season="2026", cutoff=issued2)
                self.assertEqual(resolved2["boundaryRevisionId"], "bnd-custom-v2")
                games2 = {game["gameId"]: game for game in resolved2["games"]}
                self.assertEqual(games2["g1"]["week"], 9)
                self.assertEqual(games2["g2"]["week"], 10)
                self.assertEqual(games2["g1"]["date"], "2026-12-16")
                self.assertEqual(games2["g2"]["date"], "2026-12-16")
                self.assertLess(games2["g1"]["verifiedTipoff"],
                                "2026-12-17T00:00:00+00:00")
                self.assertGreater(games2["g2"]["verifiedTipoff"],
                                   "2026-12-17T00:00:00+00:00")

                # Earlier snapshot still resolves the older boundary revision.
                view1_again = service.player_view(snap1, "601", db=db)
                self.assertEqual(
                    view1_again["weekScheduleCoverage"]["boundaryRevisionId"],
                    "bnd-custom-v1")
                self.assertEqual(
                    self._week(view1_again["weekCounts"], 9)["scheduledGameIds"],
                    ["g1", "g2"])

                view2 = service.player_view(snap2, "601", db=db)
                self.assertEqual(view2["weekScheduleCoverage"]["boundaryRevisionId"],
                                 "bnd-custom-v2")
                weeks2 = {row["week"]: row for row in view2["weekCounts"]}
                self.assertEqual(weeks2[9]["scheduled"], 1)
                self.assertEqual(weeks2[9]["scheduledGameIds"], ["g1"])
                self.assertTrue(weeks2[9]["teamScheduledOneGame"])
                self.assertEqual(weeks2[9]["completed"], 1)
                self.assertEqual(weeks2[9]["played"], 1)
                self.assertTrue(weeks2[9]["weekComplete"])
                self.assertEqual(weeks2[10]["scheduled"], 1)
                self.assertEqual(weeks2[10]["scheduledGameIds"], ["g2"])
                self.assertTrue(weeks2[10]["teamScheduledOneGame"])
                self.assertEqual(weeks2[10]["completed"], 1)
                self.assertEqual(weeks2[10]["missingOutcomes"], 1)
                self.assertEqual(weeks2[10]["missingCompletedOutcomeGameIds"],
                                 ["g2"])
                self.assertIn("CURRENT_WEEK_INCOMPLETE",
                              weeks2[10]["incompleteReasons"])

                history2 = service.player_history(
                    db, snap2, "601", 10, "appearances")
                highs2 = {row["week"]: row for row in
                          history2["weeklyHighs"]["highs"]}
                self.assertEqual(highs2["9"]["high"], 24.0)
                self.assertEqual(highs2["9"]["scheduledGames"], 1)
                self.assertEqual(highs2["9"]["scheduledGameIds"], ["g1"])
                self.assertTrue(highs2["9"]["teamScheduledOneGame"])

                # Normal CLI as-of path selects each historical revision.
                early = self._run_cli(
                    path, ["player-lookup", "--league", "2", "--roster", "7",
                           "--player", "601", "--as-of", issued1])
                late = self._run_cli(
                    path, ["player-lookup", "--league", "2", "--roster", "7",
                           "--player", "601", "--as-of", issued2])
                self.assertEqual(
                    self._week(early["weekCounts"], 9)["scheduledGameIds"],
                    ["g1", "g2"])
                self.assertEqual(
                    self._week(late["weekCounts"], 9)["scheduledGameIds"], ["g1"])
                self.assertEqual(
                    self._week(late["weekCounts"], 10)["scheduledGameIds"], ["g2"])
            finally:
                db.close()


    def test_rescheduled_duplicate_game_id_is_deduped_across_weeks(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reschedule.db"
            db = connect(path)
            try:
                schedule.store_schedule_revision(
                    db, {
                        "season": "2026", "teams": {"100": "AAA", "200": "BBB"},
                        "games": [
                            {"gameId": "8001", "week": 8, "date": "2026-12-09",
                             "tipoff": "2026-12-10T00:00:00+00:00",
                             "verifiedTipoff": "2026-12-10T00:00:00+00:00",
                             "status": 3, "homeTeamId": "100",
                             "awayTeamId": "200"},
                            {"gameId": "1201", "week": 9, "date": "2026-12-18",
                             "tipoff": "2026-12-19T00:00:00+00:00",
                             "verifiedTipoff": "2026-12-19T00:00:00+00:00",
                             "status": 1, "homeTeamId": "100",
                             "awayTeamId": "200"},
                            {"gameId": "1201", "week": 10, "date": "2026-12-22",
                             "tipoff": "2026-12-22T18:00:00+00:00",
                             "verifiedTipoff": "2026-12-22T18:00:00+00:00",
                             "status": 1, "homeTeamId": "100",
                             "awayTeamId": "200"},
                        ],
                    }, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00+00:00", season="2026",
                    revision_id="sched-reschedule-v1")
                schedule.import_boundaries(
                    db, league="3", season="2026",
                    known_from="2026-12-01T00:00:00+00:00",
                    source="sleeper_matchup_calendar", verified=True,
                    boundaries=[
                        {"week": 8, "startAt": "2026-12-07T05:00:00+00:00",
                         "endAt": "2026-12-14T05:00:00+00:00"},
                        {"week": 9, "startAt": "2026-12-14T05:00:00+00:00",
                         "endAt": "2026-12-21T05:00:00+00:00"},
                        {"week": 10, "startAt": "2026-12-21T05:00:00+00:00",
                         "endAt": "2026-12-28T05:00:00+00:00"},
                    ])
                _save_appearances(db, [self._appearance(
                    "501", "100", "8001", "2026-12-09", 30, 22)],
                    "2026-12-11T00:00:00+00:00")
                issued = "2026-12-20T12:00:00+00:00"
                snapshot = {
                    "schemaVersion": 1, "leagueId": "3", "rosterId": "7",
                    "issuedAt": issued, "dataThrough": "2026-12-19",
                    "season": "2026", "currentWeek": 9,
                    "scoringWeights": {"pts": 1.0},
                    "scheduleVersion": "sched-reschedule-v1",
                    "people": {"501": {"id": "501", "name": "Reschedule",
                                       "team": "AAA", "nbaTeamId": "100"}},
                    "forecasts": {"501": [
                        self._forecast("1201", "2026-12-22",
                                       "2026-12-22T18:00:00+00:00", 10)]},
                    "results": {"501": []},
                    "roster": [{"playerId": "501"}],
                }
                view = service.player_view(snapshot, "501", db=db)
                self.assertEqual(view["weekScheduleCoverage"]["duplicateGameIds"],
                                 ["1201"])
                weeks = {row["week"]: row for row in view["weekCounts"]}
                self.assertEqual(weeks[9]["scheduled"], 0)
                self.assertTrue(weeks[9]["scheduleVerified"])
                self.assertFalse(weeks[9]["teamScheduledOneGame"])
                self.assertEqual(weeks[10]["scheduled"], 1)
                self.assertEqual(weeks[10]["scheduledGameIds"], ["1201"])
                self.assertTrue(weeks[10]["teamScheduledOneGame"])
                self.assertEqual(weeks[10]["scheduledFuture"], 1)
                self.assertIn("DUPLICATE_GAME_ID_DEDUPED",
                              weeks[10]["coverageGaps"])
                self.assertEqual(weeks[8]["scheduledGameIds"], ["8001"])
            finally:
                db.close()


    def test_compact_snapshot_week_schedule_replays_without_stored_revision(self):
        with TemporaryDirectory() as tmp:
            path_a = Path(tmp) / "source.db"
            db_a, snapshot, rows_by_player, _, trade = self._seed_task3_fixture(path_a)
            try:
                issued = snapshot["issuedAt"]
                context = player_schedule.context_from_db(
                    db_a, league="1", season="2026", as_of=issued,
                    people=snapshot["people"])
                self.assertTrue(context["available"])
                memberships = {
                    "101": player_schedule.build_player_membership(
                        "101", snapshot["people"]["101"],
                        rows_by_player["101"], [], context, as_of=issued),
                    "105": player_schedule.build_player_membership(
                        "105", snapshot["people"]["105"],
                        rows_by_player["105"], [trade], context, as_of=issued),
                }
                compact = player_schedule.build_snapshot_week_schedule(
                    context, snapshot={
                        "leagueId": "1", "season": "2026",
                        "scheduleVersion": self._fixture()["scheduleVersion"],
                        "issuedAt": issued},
                    memberships=memberships)
                converged_version = self._fixture()["scheduleVersion"]
                self.assertEqual(compact["schemaVersion"],
                                 player_schedule.WEEK_SCHEDULE_SCHEMA)
                self.assertTrue(compact["available"])
                self.assertEqual(compact["duplicateGameIds"], ["0022600901"])
                den_week9 = sorted(
                    str(game["gameId"])
                    for game in compact["teamWeeks"][self.DEN]["9"]["games"])
                self.assertEqual(den_week9,
                                 ["0022600901", "0022600902", "0022600903"])

                path_b = Path(tmp) / "replay.db"
                db_b = connect(path_b)
                try:
                    replay_rows = rows_by_player["101"] + rows_by_player["105"]
                    _save_appearances(db_b, replay_rows,
                                      "2026-12-23T12:00:00+00:00")
                    replay_snapshot = dict(snapshot, weekSchedule=compact)
                    self._insert_snapshot(db_b, replay_snapshot)
                    db_b.commit()
                    resolved_a = schedule.resolved_schedule_games(
                        db_a, league="1", season="2026", cutoff=issued)
                    self.assertIsNotNone(resolved_a)
                    for pid in ("101", "105"):
                        stored_view = service.player_view(snapshot, pid, db=db_a)
                        replay_view = service.player_view(
                            replay_snapshot, pid, db=db_b)
                        self.assertEqual(
                            replay_view["weekScheduleCoverage"]["sourceKind"],
                            "snapshot_week_schedule")
                        self.assertEqual(
                            replay_view["weekScheduleCoverage"]["scheduleVersion"],
                            converged_version)
                        self.assertEqual(
                            replay_view["weekScheduleCoverage"]["duplicateGameIds"],
                            ["0022600901"])
                        self.assertEqual(replay_view["weekCounts"],
                                         stored_view["weekCounts"])
                    replay_101 = service.player_view(
                        replay_snapshot, "101", db=db_b)
                    week9_101 = self._week(replay_101["weekCounts"], 9)
                    self.assertEqual(week9_101["scheduled"], 3)
                    self.assertEqual(week9_101["scheduledGameIds"],
                                     ["0022600901", "0022600902", "0022600903"])
                    self.assertEqual(week9_101["played"], 1)
                    self.assertEqual(week9_101["verifiedDnp"], 1)
                    self.assertEqual(week9_101["missingOutcomes"], 1)
                    self.assertIn("DUPLICATE_GAME_ID_DEDUPED",
                                  week9_101["coverageGaps"])
                    replay_105 = service.player_view(
                        replay_snapshot, "105", db=db_b)
                    week9_105 = self._week(replay_105["weekCounts"], 9)
                    self.assertEqual(week9_105["scheduledGameIds"],
                                     ["0022600907", "0022600910", "0022600911"])
                    self.assertEqual(week9_105["teams"], [self.GSW, self.MIA])
                    self.assertTrue(week9_105["weekComplete"])

                    replay_history = service.player_history(
                        db_b, replay_snapshot, "105", 10, "appearances")
                    self.assertTrue(
                        replay_history["weeklyHighs"]["scheduleCoverage"]["available"])
                    self.assertEqual(
                        replay_history["weeklyHighs"]["scheduleCoverage"]["sourceKind"],
                        "snapshot_week_schedule")
                    replay_high9 = next(
                        row for row in replay_history["weeklyHighs"]["highs"]
                        if row["week"] == "9")
                    self.assertEqual(replay_high9["high"], 33.0)
                    self.assertEqual(replay_high9["scheduledGames"], 3)
                    self.assertEqual(replay_high9["scheduledGameIds"],
                                     ["0022600907", "0022600910", "0022600911"])
                    self.assertFalse(replay_high9["teamScheduledOneGame"])
                finally:
                    db_b.close()
            finally:
                db_a.close()


    def test_point_in_time_late_result_and_restriction_cutoff(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cutoff.db"
            db = connect(path)
            try:
                schedule.store_schedule_revision(
                    db, {
                        "season": "2026",
                        "teams": {"100": "AAA", "200": "BBB"},
                        "games": [
                            {"gameId": "g8a", "week": 8, "date": "2026-12-09",
                             "tipoff": "2026-12-09T18:00:00+00:00",
                             "verifiedTipoff": "2026-12-09T18:00:00+00:00",
                             "status": 3, "homeTeamId": "100",
                             "awayTeamId": "200"},
                            {"gameId": "g9a", "week": 9, "date": "2026-12-16",
                             "tipoff": "2026-12-16T18:00:00+00:00",
                             "verifiedTipoff": "2026-12-16T18:00:00+00:00",
                             "status": 3, "homeTeamId": "100",
                             "awayTeamId": "200"},
                            {"gameId": "g9b", "week": 9, "date": "2026-12-18",
                             "tipoff": "2026-12-18T18:00:00+00:00",
                             "verifiedTipoff": "2026-12-18T18:00:00+00:00",
                             "status": 3, "homeTeamId": "100",
                             "awayTeamId": "200"},
                        ],
                    }, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00+00:00", season="2026",
                    revision_id="sched-cutoff-v1")
                schedule.import_boundaries(
                    db, league="4", season="2026",
                    known_from="2026-12-01T00:00:00+00:00",
                    source="sleeper_matchup_calendar", verified=True,
                    boundaries=[
                        {"week": 8, "startAt": "2026-12-07T05:00:00+00:00",
                         "endAt": "2026-12-14T05:00:00+00:00"},
                        {"week": 9, "startAt": "2026-12-14T05:00:00+00:00",
                         "endAt": "2026-12-21T05:00:00+00:00"},
                        {"week": 10, "startAt": "2026-12-21T05:00:00+00:00",
                         "endAt": "2026-12-28T05:00:00+00:00"},
                    ])
                _save_appearances(db, [
                    self._appearance("701", "100", "g8a", "2026-12-09", 20, 12),
                    self._appearance("701", "100", "g9a", "2026-12-16", 30, 22),
                ], "2026-12-17T12:00:00+00:00")
                service.add_role_event(
                    db, player="701", event_type="minutes_cap",
                    effective_date="2026-12-18", end_date="2026-12-18",
                    known_from="2026-12-18T23:00:00+00:00",
                    note="cap 25 above numeric floor 12")
                # The late g9b result becomes known after the early snapshot
                # was issued, and the restriction becomes known after both the
                # game and the early snapshot.
                _save_appearances(db, [self._appearance(
                    "701", "100", "g9b", "2026-12-18", 32, 40)],
                    "2026-12-19T12:00:00+00:00")
                db.commit()
                base = {
                    "schemaVersion": 1, "leagueId": "4", "rosterId": "7",
                    "season": "2026", "dataThrough": "2026-12-18",
                    "currentWeek": 10, "scoringWeights": {"pts": 1.0},
                    "scheduleVersion": "sched-cutoff-v1",
                    "scheduleWeeksByDate": {
                        "2026-12-09": 8, "2026-12-16": 9,
                        "2026-12-18": 9},
                    "people": {"701": {"id": "701", "name": "Cutoff",
                                       "team": "AAA", "nbaTeamId": "100"}},
                    "forecasts": {"701": []}, "results": {"701": []},
                    "roster": [{"playerId": "701"}],
                }
                early = dict(base, issuedAt="2026-12-18T22:00:00+00:00")
                late = dict(base, issuedAt="2026-12-20T00:00:00+00:00")

                early_view = service.player_view(early, "701", db=db)
                early_week = self._week(early_view["weekCounts"], 9)
                self.assertEqual(early_week["scheduled"], 2)
                self.assertEqual(early_week["completed"], 2)
                self.assertEqual(early_week["played"], 1)
                self.assertEqual(early_week["playedGameIds"], ["g9a"])
                self.assertEqual(early_week["missingCompletedOutcomeGameIds"],
                                 ["g9b"])
                self.assertEqual(early_week["restrictedAppearances"], 0)
                self.assertEqual(early_week["qualifyingGameIds"], ["g9a"])
                self.assertEqual(early_week["minutesFloor"], 12.0)
                self.assertTrue(early_week["finalHighMayChange"])
                self.assertIn("MISSING_COMPLETED_PLAYER_OUTCOMES",
                              early_week["incompleteReasons"])
                early_history = service.player_history(
                    db, early, "701", 10, "appearances")
                self.assertNotIn("9", {
                    row["week"] for row in
                    early_history["weeklyHighs"]["highs"]})
                self.assertEqual(
                    early_history["weeklyHighs"]["restrictionExclusions"], 0)
                self.assertIn("9", {
                    row["week"] for row in
                    early_history["weeklyHighs"]["excludedIncompleteWeeks"]})

                late_view = service.player_view(late, "701", db=db)
                late_week = self._week(late_view["weekCounts"], 9)
                self.assertEqual(late_week["scheduled"], 2)
                self.assertEqual(late_week["played"], 2)
                self.assertEqual(late_week["playedGameIds"], ["g9a", "g9b"])
                self.assertEqual(late_week["missingOutcomes"], 0)
                self.assertEqual(late_week["minutesFloor"], 12.0)
                self.assertEqual(late_week["qualifying"], 1)
                self.assertEqual(late_week["qualifyingGameIds"], ["g9a"])
                self.assertEqual(late_week["restrictedAppearances"], 1)
                self.assertEqual(late_week["restrictedGameIds"], ["g9b"])
                self.assertTrue(late_week["weekComplete"])
                late_history = service.player_history(
                    db, late, "701", 10, "appearances")
                late_highs = {row["week"]: row for row in
                              late_history["weeklyHighs"]["highs"]}
                self.assertEqual(late_highs["9"]["high"], 22.0)
                self.assertEqual(late_highs["9"]["qualifyingGames"], 1)
                self.assertTrue(late_highs["9"]["tentative"])
                self.assertEqual(late_highs["9"]["minutesFloor"], 12.0)
                self.assertEqual(late_highs["9"]["restrictedGames"], 1)
                self.assertEqual(
                    late_history["weeklyHighs"]["restrictionExclusions"], 1)
                self.assertEqual(
                    late_history["summary"]["restrictedAppearances"], 1)
            finally:
                db.close()


    def test_legacy_snapshot_with_schedule_revision_known_then_and_not_yet(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy-revisions.db"
            db = connect(path)
            try:
                fixture = self._fixture()
                imported = schedule.import_contract_schedule(db, fixture, league="1")
                _save_appearances(db, [self._appearance(
                    "102", self.BOS, "0022600904", "2026-12-15", 8, 5)],
                    "2026-12-23T12:00:00+00:00")
                db.commit()
                old_shape = {
                    "schemaVersion": 1, "modelVersion": "quarter-role-closing-6",
                    "scoringVersion": "s1", "leagueId": "1", "rosterId": "7",
                    "issuedAt": self.ISSUED, "dataThrough": "2026-12-23",
                    "currentWeek": 10, "scoringWeights": {"pts": 1.0},
                    "people": {"102": {"id": "102", "name": "Legacy",
                                       "team": "BOS", "nbaTeamId": self.BOS}},
                    "forecasts": {"102": []}, "results": {"102": []},
                    "roster": [{"playerId": "102"}],
                }
                # Old shape has no weekSchedule/season/boundary metadata and
                # still resolves from the stored revision known at issuedAt.
                view = service.player_view(old_shape, "102", db=db)
                self.assertTrue(view["weekScheduleCoverage"]["available"])
                self.assertEqual(view["weekScheduleCoverage"]["sourceKind"],
                                 "stored_schedule_revision")
                self.assertEqual(view["weekScheduleCoverage"]["boundaryRevisionId"],
                                 imported["boundaryRevisionId"])
                week = self._week(view["weekCounts"], 9)
                self.assertEqual(week["scheduled"], 1)
                self.assertEqual(week["scheduledGameIds"], ["0022600904"])
                self.assertTrue(week["teamScheduledOneGame"])

                early = dict(old_shape, issuedAt="2026-11-25T12:00:00+00:00",
                             season="2026", dataThrough="2026-11-24")
                early_view = service.player_view(early, "102", db=db)
                coverage = early_view["weekScheduleCoverage"]
                self.assertFalse(coverage["available"])
                self.assertEqual(coverage["reason"],
                                 "SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF")
                self.assertEqual(coverage["scheduleVersion"],
                                 fixture["scheduleVersion"])
                self.assertEqual(coverage["knownFrom"], fixture["knownFrom"])
                for row in early_view["weekCounts"]:
                    self.assertIsNone(row["scheduled"])
                    self.assertIsNone(row["teamScheduledOneGame"])
                    self.assertIn("SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF",
                                  row["coverageGaps"])
                early_history = service.player_history(
                    db, early, "102", 10, "appearances")
                self.assertFalse(
                    early_history["weeklyHighs"]["scheduleCoverage"]["available"])
                self.assertEqual(
                    early_history["weeklyHighs"]["scheduleCoverage"]["reason"],
                    "SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF")
            finally:
                db.close()


class VersionedIdentityAndMatchingTest(unittest.TestCase):
    """Task 8: scoring-version identity and bounded retained-revision matching."""

    @staticmethod
    def _row(model, issued, lead, *, roster="7", player="p1", game="g1",
             scoring="s1", league="1", forecast_id=None, tipoff="t"):
        return {
            "league": league, "roster": roster, "player": player, "game": game,
            "scoring_version": scoring, "model_version": model,
            "issued_at": issued, "tipoff": tipoff, "leadHours": float(lead),
            "forecastId": forecast_id or f"f-{model}-{issued}-{lead}",
        }

    @staticmethod
    def _iso(epoch, offset_minutes=0):
        zone = timezone(timedelta(minutes=offset_minutes))
        return datetime.fromtimestamp(epoch, tz=zone).isoformat()

    @staticmethod
    def _oracle_match(rows, model_versions):
        """Exhaustive small-fixture oracle for the documented match rule."""
        from collections import defaultdict as _defaultdict
        revisions = {model: _defaultdict(list) for model in model_versions}
        for row in rows:
            model = row.get("model_version")
            if model not in revisions:
                continue
            if row.get("leadHours") is None:
                continue
            key = (
                "" if row.get("league") is None else str(row.get("league")),
                "" if row.get("scoring_version") is None
                else str(row.get("scoring_version")),
                str(row["roster"]), str(row["player"]), str(row["game"]),
            )
            revisions[model][key].append(row)
        for model in model_versions:
            for key in revisions[model]:
                revisions[model][key].sort(key=_row_canonical_sort_key)
        key_sets = [set(revisions[model]) for model in model_versions]
        all_keys = set().union(*key_sets) if key_sets else set()
        common = set.intersection(*key_sets) if key_sets else set()
        matched_keys = []
        selected = {}
        spreads = []
        leads = []
        for key in sorted(common):
            per_model = [revisions[model][key] for model in model_versions]
            origins = []
            for choices in per_model:
                mapping = {}
                for row in choices:
                    origin = _origin_key(row)
                    if origin is not None and origin not in mapping:
                        mapping[origin] = row
                origins.append(mapping)
            common_origins = set.intersection(*(set(mapping) for mapping in origins))
            chosen = None
            match_type = None
            if common_origins:
                best = max(
                    common_origins,
                    key=lambda origin: (
                        (1, origin, "") if isinstance(origin, (int, float))
                        else (0, 0.0, str(origin))),
                )
                chosen = [origins[index][best] for index in range(len(model_versions))]
                match_type = "common_origin"
            else:
                best_rank = None
                for combo in itertools.product(*per_model):
                    combo_leads = [float(row["leadHours"]) for row in combo]
                    spread = max(combo_leads) - min(combo_leads)
                    if spread > 24.0 + 1e-9:
                        continue
                    issued = [_issued_key(_row_issued(row)) for row in combo]
                    rank = (round(spread, 6), -min(issued), -max(issued))
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        chosen = list(combo)
                        match_type = "lead_window"
            if chosen is None:
                continue
            matched_keys.append(key)
            selected[key] = {
                model: (row["model_version"], row.get("forecastId"),
                        row["issued_at"], float(row["leadHours"]))
                for model, row in zip(model_versions, chosen)
            }
            chosen_leads = [float(row["leadHours"]) for row in chosen]
            spreads.append(max(chosen_leads) - min(chosen_leads))
            leads.extend(chosen_leads)
        return {
            "matchedKeys": matched_keys,
            "selected": selected,
            "matchedPlayerGames": len(matched_keys),
            "candidatePlayerGames": len(common),
            "missingModelPlayerGames": len(all_keys) - len(common),
            "excludedForLeadMismatch": len(common) - len(matched_keys),
            "minMatchedLeadDifferenceHours": (round(min(spreads), 4) if spreads else None),
            "maxMatchedLeadDifferenceHours": (round(max(spreads), 4) if spreads else 0.0),
            "minMatchedLeadHours": (round(min(leads), 4) if leads else None),
            "maxMatchedLeadHours": (round(max(leads), 4) if leads else None),
        }

    @staticmethod
    def _add_snapshot(db, league, roster, stamp, model, scoring, weights, forecasts):
        snapshot = {
            "leagueId": league, "rosterId": roster, "modelVersion": model,
            "scoringVersion": scoring, "scoringWeights": weights,
            "roster": [{"playerId": player} for player in sorted(forecasts)],
            "forecasts": {
                player: [dict(game) for game in games]
                for player, games in forecasts.items()
            },
        }
        db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                   (str(league), str(roster), stamp, pack(snapshot)))

    @staticmethod
    def _forecast(game, tipoff, issued, draws, p50, forecast_id):
        return {
            "gameId": game, "date": "2026-12-01", "week": 8,
            "issuedAt": issued, "tipoff": tipoff, "forecastBasis": "assumes_playing",
            "forecastId": forecast_id, "_draws": list(draws),
            "projectedFpts": {"p10": p50 - 5, "p25": p50 - 2, "p50": p50,
                              "p75": p50 + 2, "p90": p50 + 5},
        }

    def test_scoring_versions_preserve_distinct_brier_and_expiry_diagnostics(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "versioned-brier.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-12-03", pts=25), player="p1", game="g1")],
                    "2026-12-04T03:00:00+00:00")
                tipoff = "2026-12-04T00:00:00+00:00"
                for scoring, stamp, weights in (
                    ("s1", "2026-12-03T00:00:00+00:00", {"pts": 1}),
                    ("s2", "2026-12-03T00:00:01+00:00", {"pts": 2}),
                ):
                    self._add_snapshot(
                        db, "1", "7", stamp, "m1", scoring, weights,
                        {"p1": [self._forecast(
                            "g1", tipoff, stamp, [40, 40], 40, f"f-{scoring}")]})
                update_scorecard(db, "1", now=utc())

                evaluated = evaluate(db, "1", threshold=30)
                by_version = {
                    (entry["scoringVersion"], entry["modelVersion"]): entry
                    for entry in evaluated["customThreshold"]["brierByScoringModel"]
                }
                self.assertEqual(set(by_version), {("s1", "m1"), ("s2", "m1")})
                self.assertAlmostEqual(by_version[("s1", "m1")]["brier"], 1.0)
                self.assertAlmostEqual(by_version[("s2", "m1")]["brier"], 0.0)
                self.assertEqual(by_version[("s1", "m1")]["scoringVersion"], "s1")
                self.assertEqual(by_version[("s2", "m1")]["scoringVersion"], "s2")
                self.assertEqual(by_version[("s1", "m1")]["sampleStatus"], "complete")
                self.assertEqual(by_version[("s2", "m1")]["sampleStatus"], "complete")
                custom = evaluated["customThreshold"]
                self.assertIsNone(custom["brier"])
                self.assertIsNone(custom["brierByModel"])
                self.assertEqual(custom["brierByModelStatus"],
                                 "unavailable_ambiguous_scoring_versions")
                self.assertEqual(custom["summaryStatus"],
                                 "unavailable_ambiguous_scoring_versions")
                self.assertTrue(custom["evaluable"])
                self.assertEqual(evaluated["expiredDrawByScoringModel"], [])
                evaluated_coverage = {
                    (entry["scoringVersion"], entry["modelVersion"], entry["rosterId"]):
                        entry
                    for entry in evaluated["coverageByScoringModel"]}
                self.assertEqual(set(evaluated_coverage),
                                 {("s1", "m1", "7"), ("s2", "m1", "7")})
                self.assertTrue(all(entry["sampleStatus"] == "complete"
                                    for entry in evaluated_coverage.values()))

                scored = scorecard(db, "1")
                self.assertEqual(
                    {(model["scoringVersion"], model["modelVersion"])
                     for model in scored["models"]},
                    {("s1", "m1"), ("s2", "m1")})
                self.assertEqual(
                    {(model["scoringVersion"], model["modelVersion"])
                     for model in scored["models"]},
                    {(model["scoringVersion"], model["modelVersion"])
                     for model in evaluated["models"]})
                self.assertEqual(
                    [entry["identity"] for entry in evaluated["models"]],
                    [entry["identity"] for entry in scored["models"]])
                self.assertEqual(scored["coverageByScoringModel"],
                                 evaluated["coverageByScoringModel"])

                # Expire draws only for s1 and drop snapshots so direct
                # evaluation must use the persisted inputs.
                db.execute(
                    """UPDATE scorecard_inputs SET draws=?, draws_expired_at=?
                       WHERE scoring_version='s1'""",
                    (pack([]), "2026-12-20T00:00:00+00:00"))
                db.execute("DELETE FROM snapshots")
                expired = evaluate(db, "1", threshold=30)
                self.assertEqual(expired["expiredDraws"], 1)
                self.assertIsNone(expired["expiredDrawByModel"])
                self.assertIsNone(expired["expiredDrawModels"])
                self.assertEqual(expired["expiredDrawByModelStatus"],
                                 "unavailable_ambiguous_scoring_versions")
                self.assertEqual(expired["expiredDrawModelsStatus"],
                                 "unavailable_ambiguous_scoring_versions")
                expired_by_version = {
                    (entry["scoringVersion"], entry["modelVersion"]): entry
                    for entry in expired["expiredDrawByScoringModel"]}
                self.assertEqual(set(expired_by_version), {("s1", "m1")})
                self.assertEqual(expired_by_version[("s1", "m1")]["count"], 1)
                self.assertEqual(expired_by_version[("s1", "m1")]["rosterId"], "7")
                expired_brier = {
                    (entry["scoringVersion"], entry["modelVersion"]): entry
                    for entry in expired["customThreshold"]["brierByScoringModel"]}
                # Exact compact histogram evidence lets expired s1 draws
                # continue to grade while expiry diagnostics remain visible.
                self.assertAlmostEqual(expired_brier[("s1", "m1")]["brier"], 1.0)
                self.assertEqual(expired_brier[("s1", "m1")]["thresholdBrierStatus"],
                                 "available")
                self.assertEqual(expired_brier[("s1", "m1")]["sampleStatus"],
                                 "partial_draws_expired")
                self.assertEqual(expired_brier[("s1", "m1")]["scoringWeights"],
                                 {"pts": 1})
                self.assertAlmostEqual(expired_brier[("s2", "m1")]["brier"], 0.0)
                self.assertEqual(expired_brier[("s2", "m1")]["sampleStatus"], "complete")
                self.assertEqual(expired_brier[("s2", "m1")]["scoringWeights"],
                                 {"pts": 2})
                expired_custom = expired["customThreshold"]
                self.assertEqual(expired_custom["status"], "FORECAST_REVISION_EXPIRED")
                self.assertFalse(expired_custom["evaluable"])
                self.assertIsNone(expired_custom["brier"])
                self.assertIsNone(expired_custom["brierByModel"])
                self.assertEqual(expired_custom["brierByModelStatus"],
                                 "unavailable_ambiguous_scoring_versions")
                self.assertEqual(expired_custom["summaryStatus"],
                                 "unavailable_ambiguous_scoring_versions")
                self.assertIn("fixed-threshold", expired_custom["message"])
                self.assertIn("brierByScoringModel", expired_custom["message"])
                expired_coverage = {
                    (entry["scoringVersion"], entry["modelVersion"]):
                        entry
                    for entry in expired["coverageByScoringModel"]}
                self.assertEqual(
                    expired_coverage[("s1", "m1")]["sampleStatus"],
                    "partial_draws_expired")
                self.assertEqual(
                    expired_coverage[("s1", "m1")]["expiredDrawRevisions"], 1)
                self.assertEqual(
                    expired_coverage[("s2", "m1")]["sampleStatus"], "complete")
                self.assertEqual(
                    expired_coverage[("s2", "m1")]["expiredDrawRevisions"], 0)
                expired_match_coverage = {
                    entry["scoringVersion"]: entry
                    for entry in expired["matchedComparisonCoverage"]}
                self.assertIn("s1", expired_match_coverage)
                # The histogram-backed s1 model remains valid, but a single
                # model cannot form a matched comparison; expiry provenance
                # is still reported on the coverage entry.
                self.assertEqual(
                    expired_match_coverage["s1"]["excludedByReason"],
                    {"insufficientModels": 1})
                self.assertEqual(
                    expired_match_coverage["s1"]["expiredModelVersions"],
                    ["m1"])

                scored_expired = scorecard(db, "1")
                self.assertEqual(scored_expired["recordCount"], 2)
                self.assertEqual(scored_expired["expiredDrawInputs"], 1)
                self.assertFalse(scored_expired["drawsComplete"])
                scorecard_expired = {
                    (entry["scoringVersion"], entry["modelVersion"]):
                        entry
                    for entry in scored_expired["expiredDrawByScoringModel"]}
                self.assertEqual(set(scorecard_expired), {("s1", "m1")})
                self.assertEqual(scorecard_expired[("s1", "m1")]["count"], 1)
                scorecard_coverage = {
                    (entry["scoringVersion"], entry["modelVersion"]):
                        entry
                    for entry in scored_expired["coverageByScoringModel"]}
                self.assertEqual(
                    scorecard_coverage[("s1", "m1")]["sampleStatus"], "complete")
                self.assertEqual(
                    scorecard_coverage[("s1", "m1")]["drawsStatus"],
                    "partial_draws_expired")
                self.assertEqual(
                    scorecard_coverage[("s1", "m1")]["gradedSamples"], 1)
                self.assertEqual(
                    scorecard_coverage[("s1", "m1")]["sampleSize"], 1)
            finally:
                db.close()

    def test_zero_cases_and_one_usable_model_diagnostics(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "empty.db")
            try:
                evaluated = evaluate(db, "empty", threshold=22)
                self.assertEqual(evaluated["models"], [])
                self.assertEqual(evaluated["matchedComparisons"], [])
                self.assertEqual(evaluated["matchedComparisonCoverage"], [])
                self.assertEqual(evaluated["expiredDrawByScoringModel"], [])
                self.assertEqual(evaluated["coverageByScoringModel"], [])
                self.assertEqual(evaluated["customThreshold"]["brierByModel"], {})
                self.assertEqual(
                    evaluated["customThreshold"]["brierByScoringModel"], [])
                scored = scorecard(db, "empty")
                self.assertEqual(scored["matchedComparisons"], [])
                self.assertEqual(scored["matchedComparisonCoverage"], [])
                self.assertEqual(scored["expiredDrawByScoringModel"], [])
                self.assertEqual(scored["coverageByScoringModel"], [])
            finally:
                db.close()

        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "single-model.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-12-03", pts=25), player="p1", game="g1")],
                    "2026-12-04T03:00:00+00:00")
                stamp = "2026-12-03T00:00:00+00:00"
                tipoff = "2026-12-04T00:00:00+00:00"
                self._add_snapshot(
                    db, "1", "7", stamp, "m1", "s1", {"pts": 1},
                    {"p1": [self._forecast(
                        "g1", tipoff, stamp, [40, 40], 40, "f1")]})
                update_scorecard(db, "1", now=utc())
                evaluated = evaluate(db, "1", threshold=30)
                scored = scorecard(db, "1")
                self.assertEqual(evaluated["matchedComparisons"], [])
                self.assertEqual(scored["matchedComparisons"], [])
                self.assertEqual(
                    set(evaluated["customThreshold"]["brierByModel"]), {"m1"})
                self.assertIsNotNone(evaluated["customThreshold"]["brier"])
                self.assertEqual(
                    evaluated["customThreshold"]["brier"],
                    evaluated["customThreshold"]["brierByModel"]["m1"])
                self.assertEqual(
                    len(evaluated["customThreshold"]["brierByScoringModel"]), 1)
                self.assertEqual(
                    evaluated["customThreshold"]["brierByScoringModel"][0]
                    ["sampleStatus"], "complete")
                self.assertEqual(
                    len(evaluated["customThreshold"]["brierByScoringModel"]), 1)
                for output in (evaluated, scored):
                    self.assertEqual(len(output["matchedComparisonCoverage"]), 1)
                    entry = output["matchedComparisonCoverage"][0]
                    self.assertFalse(entry["sufficientModels"])
                    self.assertEqual(entry["excludedByReason"],
                                     {"insufficientModels": 1})
                    self.assertEqual(entry["matchedPlayerGames"], 0)
                    self.assertEqual(entry["selectedOriginTimes"], [])
                    self.assertEqual(entry["minMatchedLeadHours"], None)
                    self.assertEqual(entry["maxMatchedLeadHours"], None)
                    self.assertEqual(entry["minMatchedLeadDifferenceHours"], None)
                    self.assertEqual(entry["maxMatchedLeadDifferenceHours"], 0.0)
                self.assertEqual(evaluated["coverageByScoringModel"],
                                 scored["coverageByScoringModel"])
            finally:
                db.close()

    def test_matcher_audit_cases_origin_roster_window_and_models(self):
        details = _match_rows_by_model_detailed([
            self._row("a", "2026-12-01T00:00:00+00:00", 12.0,
                      forecast_id="a-origin"),
            self._row("b", "2026-12-01T05:30:00+05:30", 12.0,
                      forecast_id="b-origin"),
        ], ["a", "b"])
        self.assertEqual(details["matchedPlayerGames"], 1)
        self.assertEqual(details["selectedOriginTimes"],
                         ["2026-12-01T00:00:00+00:00"])
        self.assertEqual(details["selectedOriginsByModel"], {
            "a": ["2026-12-01T00:00:00+00:00"],
            "b": ["2026-12-01T00:00:00+00:00"],
        })
        case = details["cases"][0]
        self.assertEqual(case["matchType"], "common_origin")
        self.assertEqual(case["selectedOrigins"]["b"],
                         "2026-12-01T00:00:00+00:00")
        self.assertEqual(case["minLeadHours"], 12.0)
        self.assertEqual(case["maxLeadHours"], 12.0)

        # Common-origin priority wins over a narrower lead-window spread.
        details = _match_rows_by_model_detailed([
            self._row("a", "2026-11-26T12:00:00+00:00", 120.0,
                      forecast_id="a-common"),
            self._row("b", "2026-11-26T12:00:00+00:00", 110.0,
                      forecast_id="b-common"),
            self._row("a", "2026-12-01T02:00:00+00:00", 10.0,
                      forecast_id="a-window"),
            self._row("b", "2026-12-01T03:00:00+00:00", 9.5,
                      forecast_id="b-window"),
        ], ["a", "b"])
        self.assertEqual(details["cases"][0]["matchType"], "common_origin")
        self.assertEqual(details["matchedRows"]["a"][details["matchedKeys"][0]]
                         ["forecastId"], "a-common")
        self.assertEqual(details["matchedRows"]["b"][details["matchedKeys"][0]]
                         ["forecastId"], "b-common")
        self.assertEqual(details["maxLeadDifferenceHours"], 10.0)

        # An older comparable pair beats a newer near-tip-only revision.
        details = _match_rows_by_model_detailed([
            self._row("a", "2026-11-26T12:00:00+00:00", 120.0,
                      forecast_id="a-old"),
            self._row("a", "2026-12-01T10:00:00+00:00", 2.0,
                      forecast_id="a-new"),
            self._row("b", "2026-11-26T13:00:00+00:00", 119.0,
                      forecast_id="b-old"),
        ], ["a", "b"])
        key = details["matchedKeys"][0]
        self.assertEqual(details["matchedRows"]["a"][key]["forecastId"], "a-old")
        self.assertEqual(details["matchedRows"]["b"][key]["forecastId"], "b-old")
        self.assertEqual(details["cases"][0]["matchType"], "lead_window")
        self.assertEqual(details["minMatchedLeadHours"], 119.0)
        self.assertEqual(details["maxMatchedLeadHours"], 120.0)
        self.assertEqual(details["minLeadDifferenceHours"], 1.0)
        self.assertEqual(details["maxLeadDifferenceHours"], 1.0)
        self.assertEqual(details["selectedOriginTimes"], [
            "2026-11-26T12:00:00+00:00", "2026-11-26T13:00:00+00:00"])

        # Equally good lead windows are broken toward the later origin.
        details = _match_rows_by_model_detailed([
            self._row("a", "2026-11-30T00:00:00+00:00", 10.0,
                      forecast_id="a-early-10"),
            self._row("a", "2026-12-01T00:00:00+00:00", 50.0,
                      forecast_id="a-late-50"),
            self._row("b", "2026-11-30T00:15:00+00:00", 10.5,
                      forecast_id="b-early-10"),
            self._row("b", "2026-12-01T00:15:00+00:00", 50.5,
                      forecast_id="b-late-50"),
        ], ["a", "b"])
        key = details["matchedKeys"][0]
        self.assertEqual(details["matchedRows"]["a"][key]["forecastId"], "a-late-50")
        self.assertEqual(details["matchedRows"]["b"][key]["forecastId"], "b-late-50")
        self.assertEqual(details["maxLeadDifferenceHours"], 0.5)
        # Exact rank ties remain deterministic via canonical row ordering.
        tied_rows = [
            self._row("a", "2026-11-30T00:00:00+00:00", 10.0,
                      forecast_id="a-10"),
            self._row("a", "2026-11-30T00:00:00+00:00", 20.0,
                      forecast_id="a-20"),
            self._row("b", "2026-12-01T00:00:00+00:00", 10.0,
                      forecast_id="b-10"),
            self._row("b", "2026-12-01T00:00:00+00:00", 20.0,
                      forecast_id="b-20"),
        ]
        first = _match_rows_by_model_detailed(tied_rows, ["a", "b"])
        second = _match_rows_by_model_detailed(tied_rows, ["a", "b"])
        key = first["matchedKeys"][0]
        self.assertEqual(
            first["matchedRows"]["a"][key]["forecastId"],
            second["matchedRows"]["a"][key]["forecastId"])
        self.assertEqual(
            first["matchedRows"]["a"][key]["leadHours"],
            first["matchedRows"]["b"][key]["leadHours"])
        self.assertLessEqual(first["maxLeadDifferenceHours"], 0.0)

        # Exactly 24 hours matches; just beyond does not.
        details = _match_rows_by_model_detailed([
            self._row("a", "2026-11-30T00:00:00+00:00", 100.0,
                      player="p1", game="g1", forecast_id="a1"),
            self._row("b", "2026-11-29T12:00:00+00:00", 124.0,
                      player="p1", game="g1", forecast_id="b1"),
            self._row("a", "2026-11-30T00:00:00+00:00", 100.0,
                      player="p2", game="g2", forecast_id="a2"),
            self._row("b", "2026-11-29T11:59:00+00:00", 124.01,
                      player="p2", game="g2", forecast_id="b2"),
        ], ["a", "b"])
        self.assertEqual(len(details["matchedKeys"]), 1)
        self.assertEqual(details["matchedKeys"][0][3], "p1")
        self.assertEqual(details["maxLeadDifferenceHours"], 24.0)
        self.assertEqual(details["excludedForLeadMismatch"], 1)
        self.assertEqual(details["excludedByReason"], {
            "noComparableLeadWithinWindow": 1,
            "missingModelRevision": 0,
        })

        # Three-or-more models: minimum spread across all lists, plus missing
        # and unmatched exclusions.
        models = ["m1", "m2", "m3", "m4"]
        rows = []
        for player, leads in (
            ("p1", (10.0, 11.0, 12.0, 13.0)),
            ("p2", (10.0, 11.0, 12.0, None)),
            ("p3", (10.0, 50.0, 10.0, 60.0)),
        ):
            for index, (model, lead) in enumerate(zip(models, leads)):
                if lead is None:
                    continue
                rows.append(self._row(
                    model, f"2026-11-30T0{index}:00:00+00:00", lead,
                    player=player, game="g-" + player,
                    forecast_id=f"{model}-{player}"))
        details = _match_rows_by_model_detailed(rows, models)
        self.assertEqual([key[3] for key in details["matchedKeys"]], ["p1"])
        self.assertEqual(details["matchedPlayerGames"], 1)
        self.assertEqual(details["matchedModelRecords"], 4)
        self.assertEqual(details["candidatePlayerGames"], 2)
        self.assertEqual(details["missingModelPlayerGames"], 1)
        self.assertEqual(details["excludedForLeadMismatch"], 1)
        self.assertEqual(details["excludedByReason"], {
            "noComparableLeadWithinWindow": 1,
            "missingModelRevision": 1,
        })
        self.assertEqual(details["minMatchedLeadHours"], 10.0)
        self.assertEqual(details["maxMatchedLeadHours"], 13.0)
        self.assertEqual(details["maxLeadDifferenceHours"], 3.0)
        self.assertEqual(details["cases"][0]["minLeadHours"], 10.0)
        self.assertEqual(details["cases"][0]["maxLeadHours"], 13.0)
        self.assertEqual(details["cases"][0]["leadSpreadHours"], 3.0)

        # Roster is part of the matching key: two roster records for the same
        # game produce two matched cases.
        roster_rows = []
        for roster in ("7", "8"):
            roster_rows.append(self._row(
                "a", "2026-12-01T00:00:00+00:00", 12.0, roster=roster,
                forecast_id=f"a-{roster}"))
            roster_rows.append(self._row(
                "b", "2026-12-01T01:00:00+00:00", 11.0, roster=roster,
                forecast_id=f"b-{roster}"))
        details = _match_rows_by_model_detailed(roster_rows, ["a", "b"])
        self.assertEqual(details["matchedPlayerGames"], 2)
        self.assertEqual([key[2] for key in details["matchedKeys"]], ["7", "8"])
        self.assertEqual(details["matchedModelRecords"], 4)

    def test_status_exclusions_and_minimum_lead_apply_before_matching(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "status-match.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-12-01", pts=25), player="p1", game="g1")],
                    "2026-12-02T00:00:00+00:00")
                tipoff = "2026-12-01T12:00:00+00:00"
                early = "2026-11-26T12:00:00+00:00"
                early_b = "2026-11-26T12:01:00+00:00"
                late = "2026-12-01T10:00:00+00:00"
                self._add_snapshot(
                    db, "1", "7", early, "modelA", "s1", {"pts": 1},
                    {"p1": [self._forecast(
                        "g1", tipoff, early, [24, 26], 25, "a-early")]})
                self._add_snapshot(
                    db, "1", "7", early_b, "modelB", "s1", {"pts": 1},
                    {"p1": [self._forecast(
                        "g1", tipoff, early_b, [24, 26], 25, "b-early")]})
                self._add_snapshot(
                    db, "1", "7", late, "modelA", "s1", {"pts": 1},
                    {"p1": [{
                        "gameId": "g1", "date": "2026-12-01", "week": 8,
                        "issuedAt": late, "tipoff": tipoff,
                        "forecastBasis": "official_status_zero",
                        "forecastId": "a-status",
                        "projectedFpts": {"p10": 20, "p25": 23, "p50": 25,
                                          "p75": 27, "p90": 30},
                    }]})
                update_scorecard(db, "1", now=utc())
                for output in (scorecard(db, "1"), evaluate(db, "1")):
                    self.assertEqual(output["matchedComparisons"], [])
                    self.assertEqual(
                        {model["modelVersion"] for model in output["models"]},
                        {"modelB"})
                    self.assertEqual(len(output["matchedComparisonCoverage"]), 1)
                    self.assertFalse(
                        output["matchedComparisonCoverage"][0]["sufficientModels"])
                self.assertEqual(evaluate(db, "1")["statusZeroExcluded"], 1)
                self.assertEqual(scorecard(db, "1")["recordCount"], 1)

                for output in (scorecard(db, "1", min_lead_hours=36),
                               evaluate(db, "1", min_lead_hours=36)):
                    self.assertEqual(len(output["matchedComparisons"]), 1)
                    comparison = output["matchedComparisons"][0]
                    self.assertEqual(comparison["matchedPlayerGames"], 1)
                    self.assertEqual(comparison["matchedModelRecords"], 2)
                    self.assertAlmostEqual(
                        comparison["maxMatchedLeadDifferenceHours"],
                        1 / 60, places=4)
                    cases = comparison["cases"]
                    self.assertEqual(len(cases), 1)
                    selected = {item["modelVersion"]: item["forecastId"]
                                for item in cases[0]["models"]}
                    self.assertEqual(selected, {
                        "modelA": "a-early", "modelB": "b-early"})
                    self.assertEqual(cases[0]["matchType"], "lead_window")
                    self.assertEqual(
                        {model["modelVersion"] for model in output["models"]},
                        {"modelA", "modelB"})
                    overall = {model["modelVersion"]: model
                               for model in output["models"]}
                    self.assertEqual(overall["modelA"]["playedGames"], 1)
                    self.assertEqual(
                        output["matchedComparisonCoverage"][0]["sufficientModels"],
                        True)
            finally:
                db.close()

    def test_direct_and_persistent_apis_agree_on_identity_revisions_and_coverage(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "parity.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-12-01", pts=25), player="p1", game="g1")],
                    "2026-12-02T00:00:00+00:00")
                tipoff = "2026-12-01T12:00:00+00:00"
                snapshots = [
                    ("2026-11-26T12:00:00+00:00", "m1", "s1", {"pts": 1},
                     [25, 27], 26, "s1-m1-old"),
                    ("2026-12-01T10:00:00+00:00", "m1", "s1", {"pts": 1},
                     [34, 36], 35, "s1-m1-new"),
                    ("2026-11-26T13:00:00+00:00", "m2", "s1", {"pts": 1},
                     [24, 26], 25, "s1-m2-old"),
                    ("2026-11-25T12:00:00+00:00", "m1", "s2", {"pts": 2},
                     [24, 26], 25, "s2-m1"),
                    ("2026-11-25T13:00:00+00:00", "m2", "s2", {"pts": 2},
                     [23, 25], 24, "s2-m2"),
                ]
                for stamp, model, scoring, weights, draws, p50, forecast_id in snapshots:
                    self._add_snapshot(
                        db, "1", "7", stamp, model, scoring, weights,
                        {"p1": [self._forecast(
                            "g1", tipoff, stamp, draws, p50, forecast_id)]})
                update_scorecard(db, "1", now=utc())

                def compare_outputs(label):
                    evaluated = evaluate(db, "1", threshold=30)
                    scored = scorecard(db, "1")
                    evaluated_models = {
                        (model["scoringVersion"], model["modelVersion"]): model
                        for model in evaluated["models"]}
                    scored_models = {
                        (model["scoringVersion"], model["modelVersion"]): model
                        for model in scored["models"]}
                    self.assertEqual(set(evaluated_models), set(scored_models), label)
                    self.assertEqual(
                        {key: model["identity"]
                         for key, model in evaluated_models.items()},
                        {key: model["identity"]
                         for key, model in scored_models.items()}, label)
                    self.assertEqual(
                        {key: (model["scoringVersion"], model["modelVersion"],
                               model["playedGames"])
                         for key, model in evaluated_models.items()},
                        {key: (model["scoringVersion"], model["modelVersion"],
                               model["playedGames"])
                         for key, model in scored_models.items()}, label)
                    self.assertEqual(evaluated["coverageByScoringModel"],
                                     scored["coverageByScoringModel"], label)
                    self.assertEqual(
                        [(entry["scoringVersion"], entry["modelVersions"])
                         for entry in evaluated["matchedComparisonCoverage"]],
                        [(entry["scoringVersion"], entry["modelVersions"])
                         for entry in scored["matchedComparisonCoverage"]], label)
                    self.assertEqual(
                        evaluated["matchedComparisonCoverage"],
                        scored["matchedComparisonCoverage"], label)
                    evaluated_matches = {
                        item["scoringVersion"]: item
                        for item in evaluated["matchedComparisons"]}
                    scored_matches = {
                        item["scoringVersion"]: item
                        for item in scored["matchedComparisons"]}
                    self.assertEqual(set(evaluated_matches), {"s1", "s2"}, label)
                    self.assertEqual(set(evaluated_matches), set(scored_matches), label)
                    for scoring in ("s1", "s2"):
                        left = evaluated_matches[scoring]
                        right = scored_matches[scoring]
                        self.assertEqual(left["cases"], right["cases"], label)
                        self.assertEqual(left["selectedOriginTimes"],
                                         right["selectedOriginTimes"], label)
                        self.assertEqual(left["minMatchedLeadHours"],
                                         right["minMatchedLeadHours"], label)
                        self.assertEqual(left["maxMatchedLeadHours"],
                                         right["maxMatchedLeadHours"], label)
                        self.assertEqual(left["matchedPlayerGames"],
                                         right["matchedPlayerGames"], label)
                        self.assertEqual(left["excludedByReason"],
                                         right["excludedByReason"], label)
                    selected_by_scoring = {
                        scoring: {
                            item["modelVersion"]: (
                                item["forecastId"], item["originTime"],
                                item["leadHours"])
                            for item in evaluated_matches[scoring]["cases"][0]["models"]}
                        for scoring in ("s1", "s2")}
                    self.assertEqual(selected_by_scoring["s1"]["m1"][0],
                                     "s1-m1-old")
                    self.assertEqual(selected_by_scoring["s1"]["m1"][2], 120.0)
                    self.assertEqual(selected_by_scoring["s1"]["m2"][2], 119.0)
                    self.assertEqual(selected_by_scoring["s2"]["m1"][2], 144.0)
                    self.assertEqual(selected_by_scoring["s2"]["m2"][2], 143.0)
                    # Individual summaries keep the latest eligible revision.
                    self.assertEqual(
                        evaluated_models[("s1", "m1")]["medianMae"], 10.0)
                    self.assertEqual(
                        scored_models[("s1", "m1")]["medianMae"], 10.0)
                    return evaluated, scored

                first = compare_outputs("snapshots retained")
                self.assertEqual(
                    len(first[0]["coverageByScoringModel"]), 4)
                self.assertTrue(all(
                    entry["sampleStatus"] == "complete"
                    for entry in first[0]["coverageByScoringModel"]))
                self.assertTrue(all(
                    entry["expiredDrawRevisions"] == 0
                    for entry in first[0]["coverageByScoringModel"]))
                # Snapshot retention no longer matters once compact inputs and
                # grades exist: both APIs see the same retained draws.
                db.execute("DELETE FROM snapshots")
                compare_outputs("snapshots expired, inputs retained")
            finally:
                db.close()

    def test_roster_is_preserved_in_dedup_matching_and_coverage(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "rosters.db")
            try:
                _save_appearances(
                    db, [dict(game_row("2026-12-01", pts=25), player="p1", game="g1")],
                    "2026-12-02T00:00:00+00:00")
                tipoff = "2026-12-01T12:00:00+00:00"
                for roster in ("7", "8"):
                    self._add_snapshot(
                        db, "1", roster, "2026-12-01T00:00:00+00:00", "m1", "s1",
                        {"pts": 1}, {"p1": [self._forecast(
                            "g1", tipoff, "2026-12-01T00:00:00+00:00",
                            [25, 27], 26, f"m1-r{roster}")]})
                    self._add_snapshot(
                        db, "1", roster, "2026-12-01T01:00:00+00:00", "m2", "s1",
                        {"pts": 1}, {"p1": [self._forecast(
                            "g1", tipoff, "2026-12-01T01:00:00+00:00",
                            [24, 26], 25, f"m2-r{roster}")]})
                update_scorecard(db, "1", now=utc())
                for output in (evaluate(db, "1", threshold=30), scorecard(db, "1")):
                    models = {model["modelVersion"]: model
                              for model in output["models"]}
                    self.assertEqual(models["m1"]["playedGames"], 2)
                    self.assertEqual(models["m2"]["playedGames"], 2)
                    self.assertEqual(len(output["matchedComparisons"]), 1)
                    comparison = output["matchedComparisons"][0]
                    self.assertEqual(comparison["matchedPlayerGames"], 2)
                    self.assertEqual(comparison["matchedModelRecords"], 4)
                    self.assertEqual(
                        sorted(case["roster"] for case in comparison["cases"]),
                        ["7", "8"])
                    coverage = {
                        (entry["rosterId"], entry["modelVersion"]): entry
                        for entry in output["coverageByScoringModel"]}
                    self.assertEqual(set(coverage), {
                        ("7", "m1"), ("7", "m2"), ("8", "m1"), ("8", "m2")})
                    self.assertTrue(all(entry["sampleSize"] == 1
                                        and entry["gradedSamples"] == 1
                                        for entry in coverage.values()))
            finally:
                db.close()

    def test_randomized_matcher_matches_exhaustive_oracle(self):
        base = datetime(2026, 11, 25, tzinfo=timezone.utc).timestamp()
        for seed in range(60):
            rng = random.Random(20261220 + seed)
            model_count = rng.choice([2, 2, 3, 4])
            models = [f"m{i}" for i in range(model_count)]
            rows = []
            serial = 0
            for player_index in range(rng.randint(1, 2)):
                player = f"p{player_index}"
                game = f"g{player_index}"
                rosters = (["7", "8"] if player_index == 0 and rng.random() < 0.2
                           else ["7"])
                for roster in rosters:
                    for model in models:
                        for _ in range(rng.randint(0, 4)):
                            serial += 1
                            epoch = (base + rng.choice([0, 1800, 3600, 7200, 43200])
                                     * rng.randint(0, 8))
                            offset = rng.choice([0, 0, 0, 60, -240, 330])
                            lead = round(rng.choice([
                                2.0, 12.0, 24.0, 24.0001, 48.0, 72.0, 96.0,
                                120.0, rng.uniform(1.0, 130.0)]), 4)
                            rows.append(self._row(
                                model, self._iso(epoch, offset), lead,
                                roster=roster, player=player, game=game,
                                forecast_id=f"f-{seed}-{serial}"))
                    if rng.random() < 0.2:
                        epoch = base + rng.randint(0, 80) * 3600
                        for model in models:
                            serial += 1
                            lead = round(rng.uniform(5.0, 130.0), 4)
                            offset = rng.choice([0, 120, -180])
                            rows.append(self._row(
                                model, self._iso(epoch, offset), lead,
                                roster=roster, player=player, game=game,
                                forecast_id=f"co-{seed}-{serial}"))
            details = _match_rows_by_model_detailed(rows, models)
            oracle = self._oracle_match(rows, models)
            self.assertEqual(details["matchedKeys"], oracle["matchedKeys"],
                             f"seed={seed}")
            self.assertEqual(details["matchedPlayerGames"],
                             oracle["matchedPlayerGames"], f"seed={seed}")
            self.assertEqual(details["candidatePlayerGames"],
                             oracle["candidatePlayerGames"], f"seed={seed}")
            self.assertEqual(details["missingModelPlayerGames"],
                             oracle["missingModelPlayerGames"], f"seed={seed}")
            self.assertEqual(details["excludedForLeadMismatch"],
                             oracle["excludedForLeadMismatch"], f"seed={seed}")
            self.assertEqual(details["minMatchedLeadHours"],
                             oracle["minMatchedLeadHours"], f"seed={seed}")
            self.assertEqual(details["maxMatchedLeadHours"],
                             oracle["maxMatchedLeadHours"], f"seed={seed}")
            self.assertEqual(round(details["maxLeadDifferenceHours"], 4),
                             oracle["maxMatchedLeadDifferenceHours"], f"seed={seed}")
            min_difference = (None if details["minLeadDifferenceHours"] is None
                              else round(details["minLeadDifferenceHours"], 4))
            self.assertEqual(min_difference,
                             oracle["minMatchedLeadDifferenceHours"], f"seed={seed}")
            for key in details["matchedKeys"]:
                for model in models:
                    row = details["matchedRows"][model][key]
                    actual = (row["model_version"], row.get("forecastId"),
                              row["issued_at"], float(row["leadHours"]))
                    self.assertEqual(actual, oracle["selected"][key][model],
                                     f"seed={seed} key={key} model={model}")

    def test_lead_window_matcher_benchmark_and_brute_force_reference(self):
        tipoff = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
        rng = random.Random(20261220)
        models = [f"m{i}" for i in range(6)]
        rows = []
        for model in models:
            for index in range(34):
                lead = round(rng.uniform(2.0, 180.0), 4)
                issued = tipoff - timedelta(hours=lead)
                rows.append(self._row(
                    model, issued.isoformat(), lead,
                    forecast_id=f"{model}-{index}",
                    tipoff=tipoff.isoformat()))
        tracemalloc.start()
        started = time.perf_counter()
        details = _match_rows_by_model_detailed(rows, models)
        elapsed = time.perf_counter() - started
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(details["matchedPlayerGames"], 1)
        self.assertEqual(details["candidatePlayerGames"], 1)
        self.assertEqual(details["matchedModelRecords"], len(models))
        self.assertEqual(details["excludedForLeadMismatch"], 0)
        self.assertLessEqual(details["maxLeadDifferenceHours"], 24.0 + 1e-9)
        self.assertEqual(len(details["matchedKeys"]), 1)
        self.assertLess(elapsed, 2.0)
        self.assertLess(peak, 16_000_000)
        self.assertGreater(len(rows), 6 * 30)

        # Compare against exhaustive search only on a manageable fixture.
        small_models = ["m0", "m1", "m2"]
        small_rows = []
        for model in small_models:
            for index in range(5):
                lead = round(rng.uniform(4.0, 90.0), 4)
                issued = tipoff - timedelta(hours=lead)
                small_rows.append(self._row(
                    model, issued.isoformat(), lead,
                    forecast_id=f"small-{model}-{index}"))
        details = _match_rows_by_model_detailed(small_rows, small_models)
        oracle = self._oracle_match(small_rows, small_models)
        self.assertEqual(details["matchedKeys"], oracle["matchedKeys"])
        for key in details["matchedKeys"]:
            for model in small_models:
                row = details["matchedRows"][model][key]
                self.assertEqual(
                    (row["model_version"], row.get("forecastId"),
                     row["issued_at"], float(row["leadHours"])),
                    oracle["selected"][key][model])


class Task11aCalendarAndTimingTest(unittest.TestCase):
    LEAGUE = "1411448359499075584"
    SEASON = "2026"

    def _bka_payloads(self):
        week4 = load_task11a_fixture("bka_league_week_week4_2026-11-11.json")
        week5 = load_task11a_fixture("bka_league_week_week5_2026-11-16.json")
        return (
            week4,
            week5,
            schedule.bka_league_week_boundary_payload(week4),
            schedule.bka_league_week_boundary_payload([week4, week5]),
        )

    def test_task11a_fixture_manifest_hashes_and_real_bka_week_spans(self):
        manifest = load_task11a_fixture("manifest.json")
        self.assertEqual(manifest["schemaVersion"], 1)
        self.assertEqual(manifest["fixtureSet"], "task11a")
        self.assertEqual(len(manifest["fixtures"]), 6)
        for entry in manifest["fixtures"]:
            raw = (TASK11A_FIXTURES / entry["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"])
            self.assertEqual(len(raw), entry["bytes"])
            self.assertFalse(entry["verifiedSource"])
        by_file = {row["file"]: row for row in manifest["fixtures"]}
        self.assertEqual(by_file["bka_league_week_week4_2026-11-11.json"]["kind"],
                         "real_evidence")
        self.assertEqual(by_file["synthetic_calendar_cases.json"]["kind"],
                         "synthetic_local_fixture")
        self.assertTrue(by_file["synthetic_calendar_cases.json"]["provisionalOnly"])

        week4, week5, p4, p45 = self._bka_payloads()
        self.assertEqual(
            (week4["week"], week4["week_span"], week4["as_of"]),
            (4, [1794200400, 1794805200], "2026-11-11T09:53:09.267127+00:00"))
        self.assertEqual(
            (week5["week"], week5["week_span"], week5["as_of"]),
            (5, [1794805200, 1795410000], "2026-11-16T12:38:18.078645+00:00"))
        self.assertEqual(p4["leagueId"], self.LEAGUE)
        self.assertEqual(p4["season"], self.SEASON)
        self.assertEqual(p4["source"], schedule.BKA_WEEK_SPAN_SOURCE)
        self.assertFalse(p4["verified"])
        self.assertTrue(p4["provisional"])
        self.assertEqual(p4["timezone"], "UTC")
        self.assertEqual(p4["knownFrom"], "2026-11-11T09:53:09.267127+00:00")
        self.assertEqual(p4["observedAt"], "2026-11-11T09:53:09.267127+00:00")
        self.assertEqual(p4["boundaries"], [{
            "week": 4,
            "startAt": "2026-11-09T05:00:00+00:00",
            "endAt": "2026-11-16T05:00:00+00:00",
            "source": "bka_league_week_span",
            "verified": False,
            "timezone": "UTC",
        }])
        source_observation = p4["sourceObservation"]
        self.assertEqual(source_observation["provider"], "ballknowersalmanac")
        self.assertEqual(source_observation["endpoint"], "/api/league-week")
        self.assertEqual(source_observation["field"], "week_span")
        self.assertEqual(source_observation["unit"], "unix_epoch_seconds")
        self.assertFalse(source_observation["authoritativeSleeperCalendar"])
        observed = source_observation["observations"][0]
        self.assertEqual(observed["weekSpan"], [1794200400, 1794805200])
        self.assertEqual(observed["asOf"], "2026-11-11T09:53:09.267127+00:00")
        self.assertEqual(
            observed["provenance"]["sourceSha256"],
            "87a476260943ff53c06228d8ef678c2baf53a670ac803be391bd7ef26fe78b1f")
        self.assertEqual(p45["boundaries"], [
            {"week": 4, "startAt": "2026-11-09T05:00:00+00:00",
             "endAt": "2026-11-16T05:00:00+00:00",
             "source": "bka_league_week_span", "verified": False, "timezone": "UTC"},
            {"week": 5, "startAt": "2026-11-16T05:00:00+00:00",
             "endAt": "2026-11-23T05:00:00+00:00",
             "source": "bka_league_week_span", "verified": False, "timezone": "UTC"},
        ])
        # Real week 4 and week 5 spans are contiguous, with no fabricated gap.
        self.assertEqual(p45["boundaries"][0]["endAt"],
                         p45["boundaries"][1]["startAt"])
        self.assertEqual(p45["sourceObservation"]["observations"][1]["provenance"]
                         ["sourceSha256"],
                         "ba4b5cc1b3bec34846bc15f5d50d5983d691a8ce357eb653061994d4acbfcfbf")
        self.assertEqual(p45["knownFrom"], "2026-11-16T12:38:18.078645+00:00")
        self.assertEqual(p45["observedAt"], "2026-11-16T12:38:18.078645+00:00")
        self.assertIn("4@2026-11-11T09:53:09.267127+00:00", p45["sourceVersion"])
        self.assertIn("5@2026-11-16T12:38:18.078645+00:00", p45["sourceVersion"])
        self.assertFalse(p45["verified"])
        self.assertTrue(p45["provisional"])

    def test_task11a_bka_import_as_of_revisions_labels_and_verified_rejection(self):
        with task11a_tempdir() as tmp:
            db = connect(Path(tmp) / "a11a-bka-import.db")
            try:
                week4, week5, p4, p45 = self._bka_payloads()
                first = schedule.import_boundary_payload(db, p4)
                self.assertTrue(first["created"])
                self.assertEqual(first["source"], "bka_league_week_span")
                self.assertFalse(first["verified"])
                self.assertTrue(first["provisional"])
                self.assertEqual(first["knownFrom"], p4["knownFrom"])
                self.assertEqual(first["observedAt"], p4["observedAt"])
                self.assertEqual(first["timezone"], "UTC")
                self.assertEqual(first["gaps"], [])
                self.assertEqual(first["sourceObservation"]["provider"],
                                 "ballknowersalmanac")
                self.assertEqual(first["boundaries"][0]["source"],
                                 "bka_league_week_span")
                self.assertFalse(first["boundaries"][0]["verified"])
                self.assertEqual(first["boundaries"][0]["inputStartAt"],
                                 "2026-11-09T05:00:00+00:00")
                duplicate = schedule.import_boundary_payload(db, p4)
                self.assertFalse(duplicate["created"])
                self.assertTrue(duplicate["duplicate"])
                self.assertEqual(duplicate["revisionId"], first["revisionId"])

                # BKA evidence can never be promoted to verified boundaries.
                with self.assertRaises(ValueError):
                    schedule.import_boundary_payload(db, p4, verified=True)
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league=self.LEAGUE, season=self.SEASON,
                        boundaries=[{"week": 4,
                                     "startAt": "2026-11-09T05:00:00Z",
                                     "endAt": "2026-11-16T05:00:00Z"}],
                        known_from="2026-11-11T09:53:09Z",
                        source="bka_league_week_span", verified=True)
                with self.assertRaises(ValueError):
                    schedule.normalize_boundaries(
                        [{"week": 4, "startAt": "2026-11-09T05:00:00Z",
                          "endAt": "2026-11-16T05:00:00Z",
                          "source": "bka_league_week_span", "verified": True}],
                        default_verified=True)

                both = schedule.import_boundary_payload(db, p45)
                self.assertTrue(both["created"])
                self.assertNotEqual(both["revisionId"], first["revisionId"])
                self.assertFalse(both["verified"])
                self.assertTrue(both["provisional"])
                self.assertEqual(len(both["sourceObservation"]["observations"]), 2)

                # Point-in-time resolution preserves observation ordering.
                self.assertIsNone(schedule.boundary_revision_for_cutoff(
                    db, league=self.LEAGUE, season=self.SEASON,
                    cutoff="2026-11-11T09:00:00Z"))
                before_week5 = schedule.boundary_revision_for_cutoff(
                    db, league=self.LEAGUE, season=self.SEASON,
                    cutoff="2026-11-16T12:00:00Z")
                self.assertEqual(before_week5["revisionId"], first["revisionId"])
                self.assertEqual([row["week"] for row in before_week5["boundaries"]],
                                 [4])
                at_week5 = schedule.boundary_revision_for_cutoff(
                    db, league=self.LEAGUE, season=self.SEASON,
                    cutoff="2026-11-16T13:00:00Z")
                self.assertEqual(at_week5["revisionId"], both["revisionId"])
                self.assertEqual([row["week"] for row in at_week5["boundaries"]],
                                 [4, 5])
                self.assertEqual(
                    schedule.boundary_revision_by_id(
                        db, first["revisionId"])["boundaries"][0]["endAt"],
                    "2026-11-16T05:00:00+00:00")
                # League and season isolation (including rollover).
                self.assertIsNone(schedule.boundary_revision_for_cutoff(
                    db, league="other-league", season=self.SEASON,
                    cutoff="2026-11-17T00:00:00Z"))
                self.assertIsNone(schedule.boundary_revision_for_cutoff(
                    db, league=self.LEAGUE, season="2027",
                    cutoff="2026-11-17T00:00:00Z"))
                with self.assertRaises(ValueError):
                    schedule.bka_league_week_boundary_payload(
                        week4, league="other-league")
                with self.assertRaises(ValueError):
                    schedule.bka_league_week_boundary_payload(week4, season="2027")

                state = schedule.schedule_state(
                    db, league=self.LEAGUE, season=self.SEASON,
                    cutoff="2026-11-17T00:00:00Z")
                calendar = state["calendar"]
                self.assertTrue(calendar["available"])
                self.assertEqual(calendar["source"], "bka_league_week_span")
                self.assertFalse(calendar["verified"])
                self.assertTrue(calendar["provisional"])
                self.assertEqual(calendar["weekOrder"], [4, 5])
                self.assertFalse(state["boundariesVerified"])
                self.assertTrue(state["provisional"])
                self.assertIn("UNVERIFIED_MATCHUP_BOUNDARIES",
                              state["coverageGaps"])
                context = calendar["weekContext"]
                self.assertEqual(
                    (context["currentWeek"], context["nextWeek"],
                     context["forecastWeeks"], context["orderedCalendar"]),
                    (5, None, [5], True))
                self.assertEqual(context["currentWeekSource"],
                                 "bka_league_week_span_provisional")
                self.assertFalse(context["currentWeekVerified"])

                # Source-distinct labels: BKA is provisional with its own label;
                # verified Sleeper and legacy provisional sources keep theirs.
                self.assertEqual(
                    schedule.calendar_week_context(
                        p45["boundaries"], "2026-11-10T12:00:00Z")
                    ["currentWeekSource"],
                    "bka_league_week_span_provisional")
                self.assertEqual(
                    schedule.calendar_week_context(
                        p45["boundaries"], "2026-11-10T12:00:00Z")
                    ["nextWeek"], 5)
                self.assertEqual(schedule.boundary_assignment_source(
                    "sleeper_matchup_calendar", True),
                    "sleeper_matchup_boundaries")
                self.assertEqual(schedule.boundary_assignment_source(
                    "synthetic_local_fixture", False),
                    "sleeper_matchup_boundaries_provisional")
                synthetic_rows = schedule.normalize_boundaries(
                    [{"week": 4, "startAt": "2026-11-09T05:00:00Z",
                      "endAt": "2026-11-16T05:00:00Z"}],
                    default_source="synthetic_local_fixture")
                self.assertEqual(
                    schedule.calendar_week_context(
                        synthetic_rows, "2026-11-10T12:00:00Z")
                    ["currentWeekSource"],
                    "sleeper_matchup_boundaries_provisional")
                self.assertEqual(
                    schedule.assign_game_week(
                        {"gameId": "probe", "tipoff": "2026-11-12T00:00:00Z",
                         "week": 4}, synthetic_rows)["weekAssignmentSource"],
                    "sleeper_matchup_boundaries_provisional")
                edge_before = schedule.assign_game_week(
                    {"gameId": "edge-before",
                     "tipoff": "2026-11-16T04:59:59Z", "week": 5},
                    p45["boundaries"])
                edge_start = schedule.assign_game_week(
                    {"gameId": "edge-start",
                     "tipoff": "2026-11-16T05:00:00Z", "week": 4},
                    p45["boundaries"])
                self.assertEqual((edge_before["week"], edge_start["week"]),
                                 (4, 5))
                self.assertEqual(edge_before["weekAssignmentSource"],
                                 "bka_league_week_span_provisional")
                self.assertFalse(edge_before["weekAssignmentVerified"])
                self.assertFalse(edge_start["weekAssignmentVerified"])
            finally:
                db.close()

    def test_task11a_missing_provider_span_rejects_and_fallback_has_no_boundaries(self):
        missing = load_task11a_fixture(
            "bka_league_week_week9_missing_span_2026-12-16.json")
        self.assertEqual(missing["week"], 9)
        self.assertEqual(missing["weekSpan"], [])
        self.assertFalse(missing["raw"]["leagueWeek"]["week_span_present"])
        with self.assertRaisesRegex(ValueError, "no week_span"):
            schedule.bka_league_week_boundary_payload(missing)
        week4 = load_task11a_fixture("bka_league_week_week4_2026-11-11.json")
        week5 = load_task11a_fixture("bka_league_week_week5_2026-11-16.json")
        malformed = [
            {**week4, "week_span": []},
            {**week4, "week_span": [1794200400]},
            {**week4, "week_span": [1794805200, 1794200400]},
            {**week4, "week_span": [1794200400000, 1794805200000]},
            {**week4, "week_span": ["1794200400", "1794805200"]},
            {**week4, "as_of": None},
        ]
        for observation in malformed:
            with self.assertRaises(ValueError):
                schedule.bka_league_week_boundary_payload(observation)
        conflicting = {
            **week4,
            "week_span": [1794200400, 1794805201],
            "as_of": "2026-11-12T05:31:11.573765+00:00",
        }
        with self.assertRaisesRegex(ValueError, "conflicting week_span"):
            schedule.bka_league_week_boundary_payload([week4, conflicting])
        # A repeated observation with an identical span is collapsed, not guessed.
        repeated = {**week5, "as_of": "2026-11-17T00:00:00+00:00"}
        collapsed = schedule.bka_league_week_boundary_payload(
            [week5, repeated])
        self.assertEqual(len(collapsed["boundaries"]), 1)
        self.assertEqual(collapsed["observedAt"], "2026-11-17T00:00:00+00:00")

        with task11a_tempdir() as tmp:
            db = connect(Path(tmp) / "a11a-missing-span.db")
            try:
                state = schedule.schedule_state(
                    db, league=self.LEAGUE, season=self.SEASON,
                    cutoff="2026-12-16T12:00:00Z")
                self.assertFalse(state["calendar"]["available"])
                self.assertEqual(state["calendar"]["reason"],
                                 "NO_MATCHUP_BOUNDARY_REVISION")
                self.assertEqual(state["calendar"]["boundaries"], [])
                self.assertIn("NO_MATCHUP_BOUNDARY_REVISION",
                              state["coverageGaps"])
                fallback = schedule.calendar_week_context(
                    [], "2026-12-16T12:00:00Z", fallback_week=9)
                self.assertEqual(
                    (fallback["currentWeek"], fallback["nextWeek"],
                     fallback["forecastWeeks"], fallback["orderedCalendar"]),
                    (9, 10, [9, 10], False))
                self.assertEqual(fallback["currentWeekSource"],
                                 "numerical_nba_week_fallback")
                self.assertFalse(fallback["currentWeekVerified"])
                self.assertIsNone(fallback["boundaryWeek"])
                window = service.refresh_week_window(
                    league=self.LEAGUE, season=self.SEASON, boundaries=[],
                    boundary_revision=None, issued="2026-12-16T12:00:00+00:00",
                    et_day=date(2026, 12, 16),
                    games=[{"id": "g9", "date": "2026-12-15", "week": 9}])
                self.assertEqual(
                    (window["currentWeek"], window["nextWeek"],
                     window["forecastWeeks"]),
                    (9, 10, [9, 10]))
                self.assertEqual(window["currentWeekSource"],
                                 "numerical_nba_week_fallback")
                self.assertFalse(window["calendar"]["available"])
                self.assertEqual(window["calendar"]["reason"],
                                 "NO_MATCHUP_BOUNDARY_REVISION")
                # No revision is written when the provider omitted the span.
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0], 0)
            finally:
                db.close()

    def test_task11a_real_nba_schedule_scheduled_semantics_and_unverified_actual_start(self):
        fixture = load_task11a_fixture("nba_schedule_excerpt_weeks4_5.json")
        self.assertTrue(fixture["_provenance"]["note"].startswith(
            "Compact extract of real NBA"))
        self.assertIn("no actual-start field",
                      fixture["_provenance"]["note"])
        raw_text = (TASK11A_FIXTURES /
                    "nba_schedule_excerpt_weeks4_5.json").read_text()
        self.assertNotIn("timeActual", raw_text)
        self.assertNotIn("verifiedTipoff", raw_text)
        parsed = schedule.parse_nba_schedule(fixture)
        self.assertEqual(parsed["season"], self.SEASON)
        self.assertEqual(parsed["source"], "nba_official_schedule")
        self.assertEqual(len(parsed["games"]), 6)
        for game in parsed["games"]:
            self.assertIsNone(game["verifiedTipoff"])
            self.assertFalse(game["postponed"])
            self.assertFalse(game["canceled"])
            self.assertEqual(game["weekAssignmentSource"], "nba_schedule_week")

        with task11a_tempdir() as tmp:
            db = connect(Path(tmp) / "a11a-nba-semantics.db")
            try:
                _, _, _, both_payload = self._bka_payloads()
                both = schedule.import_boundary_payload(db, both_payload)
                stored = schedule.store_schedule_revision(
                    db, parsed, known_from=fixture["_provenance"]["sourceMetaTime"])
                self.assertEqual(stored["source"], "nba_official_schedule")
                cutoff = "2026-12-21T00:00:00Z"
                resolved = schedule.resolved_schedule_games(
                    db, league=self.LEAGUE, season=self.SEASON, cutoff=cutoff)
                self.assertIsNotNone(resolved)
                coverage = resolved["coverage"]
                self.assertTrue(coverage["scheduleAvailable"])
                self.assertTrue(coverage["boundariesAvailable"])
                self.assertFalse(coverage["boundariesVerified"])
                self.assertTrue(coverage["provisionalBoundaries"])
                self.assertEqual(coverage["boundaryRevisionId"], both["revisionId"])
                self.assertEqual(coverage["boundaryAssignedGames"], 6)
                self.assertEqual(coverage["verifiedWeekAssignments"], 0)
                self.assertEqual(coverage["unverifiedWeekAssignments"], 6)
                self.assertEqual(coverage["verifiedTipoffs"], 0)
                self.assertEqual(coverage["unverifiedTipoffs"], 6)
                self.assertEqual(coverage["postponedGameIds"], [])
                self.assertEqual(coverage["canceledGameIds"], [])
                self.assertEqual(coverage["unresolvedRescheduleGameIds"], [])
                for game in resolved["games"]:
                    self.assertEqual(game["weekAssignmentSource"],
                                     "bka_league_week_span_provisional")
                    self.assertFalse(game["weekAssignmentVerified"])
                    self.assertIsNone(game["verifiedTipoff"])
                    self.assertFalse(game["timingVerified"])

                # Sunday 2026-11-15 21:00 ET is inside the provisional BKA
                # week 4 span ending Monday 2026-11-16T05:00Z; only the
                # scheduled tipoff is known, never the actual start.
                sunday_game = schedule.resolve_game(
                    db, self.LEAGUE, "0022600244", cutoff=cutoff,
                    season=self.SEASON)
                self.assertEqual(sunday_game["week"], 4)
                self.assertEqual(sunday_game["weekAssignmentSource"],
                                 "bka_league_week_span_provisional")
                self.assertFalse(sunday_game["weekAssignmentVerified"])
                self.assertEqual(sunday_game["scheduledTipoff"],
                                 "2026-11-16T02:00:00+00:00")
                self.assertEqual(sunday_game["tipoff"],
                                 "2026-11-16T02:00:00+00:00")
                self.assertIsNone(sunday_game["verifiedTipoff"])
                self.assertFalse(sunday_game["timingVerified"])
                self.assertTrue(sunday_game["scheduledTimeFallback"])
                self.assertEqual(sunday_game["tipoffSource"],
                                 "scheduled_time_fallback")
                self.assertEqual(sunday_game["boundaryRevisionId"],
                                 both["revisionId"])
                actual_query = schedule.resolve_game(
                    db, self.LEAGUE, "0022600244", cutoff=cutoff,
                    season=self.SEASON, actual=True)
                self.assertEqual(actual_query["tipoff"],
                                 "2026-11-16T02:00:00+00:00")
                self.assertIsNone(actual_query["verifiedTipoff"])
                self.assertFalse(actual_query["timingVerified"])

                monday_game = schedule.resolve_game(
                    db, self.LEAGUE, "0022600245", cutoff=cutoff,
                    season=self.SEASON)
                self.assertEqual(monday_game["week"], 5)
                self.assertEqual(monday_game["weekAssignmentSource"],
                                 "bka_league_week_span_provisional")
                self.assertEqual(monday_game["scheduledTipoff"],
                                 "2026-11-17T00:00:00+00:00")
                self.assertIsNone(monday_game["verifiedTipoff"])
                self.assertFalse(monday_game["timingVerified"])
                self.assertTrue(monday_game["scheduledTimeFallback"])
                # One game on each theoretical side of the observed BKA
                # boundary; synthetic probe values derived from the real span.
                edge_probe = []
                for stamp in ("2026-11-16T04:59:59Z", "2026-11-16T05:00:00Z"):
                    assignment = schedule.assign_game_week(
                        {"gameId": "synthetic-edge-" + stamp,
                         "tipoff": stamp, "week": 4},
                        both["boundaries"])
                    edge_probe.append((assignment["week"],
                                       assignment["weekAssignmentSource"],
                                       assignment["weekAssignmentVerified"]))
                self.assertEqual(edge_probe, [
                    (4, "bka_league_week_span_provisional", False),
                    (5, "bka_league_week_span_provisional", False),
                ])
            finally:
                db.close()

    def test_task11a_real_one_game_counts_break_gap_and_cli_import_path(self):
        fixture = load_task11a_fixture(
            "nba_schedule_excerpt_onegame_break.json")
        provenance = fixture["_provenance"]
        one_game_rows = provenance["oneGameTeamWeeks"]
        self.assertEqual(len(one_game_rows), 7)
        self.assertEqual(
            [(row["week"], row["teamTricode"]) for row in one_game_rows],
            [(7, "GSW"), (8, "DAL"), (8, "LAL"), (18, "BKN"), (18, "DEN"),
             (18, "SAC"), (19, "GSW")])
        self.assertTrue(all(row["fullWeekGameCount"] == 1
                            for row in one_game_rows))
        self.assertEqual(provenance["weekSummary"]["7"]
                         ["teamGameCountDistribution"]["1"], 1)
        self.assertEqual(provenance["weekSummary"]["18"]
                         ["fullWeekGameCount"], 30)
        self.assertEqual(provenance["weekSummary"]["18"]["gameDateEstDays"],
                         {"2027-02-15": 8, "2027-02-16": 5,
                          "2027-02-17": 13, "2027-02-18": 4})
        self.assertEqual(provenance["weekSummary"]["19"]["gameDateEstDays"],
                         {"2027-02-25": 10, "2027-02-26": 7,
                          "2027-02-27": 6, "2027-02-28": 9})
        self.assertEqual(len(fixture["leagueSchedule"]["weeks"]), 5)
        parsed = schedule.parse_nba_schedule(fixture)
        self.assertEqual(len(parsed["games"]), 7)
        self.assertEqual(len(parsed["nbaWeeks"]), 4)
        self.assertEqual([row["week"] for row in parsed["nbaWeeks"]],
                         [7, 8, 18, 19])
        for game in parsed["games"]:
            self.assertIsNone(game["verifiedTipoff"])
        selected_ids = {game["gameId"] for game in parsed["games"]}
        self.assertTrue(all(row["gameId"] in selected_ids
                            for row in one_game_rows))
        # NBA week metadata starts week 19 on 2027-02-22 while the first real
        # game is 2027-02-25 ET; no game-date gap is promoted to a boundary.
        self.assertEqual(parsed["nbaWeeks"][3]["startAt"],
                         "2027-02-22T00:00:00+00:00")

        with task11a_tempdir() as tmp:
            db = connect(Path(tmp) / "a11a-one-game.db")
            try:
                schedule.store_schedule_revision(
                    db, parsed,
                    known_from=provenance["sourceMetaTime"])
                cutoff = "2026-12-21T00:00:00Z"
                context = player_schedule.context_from_db(
                    db, league=self.LEAGUE, season=self.SEASON, as_of=cutoff)
                self.assertTrue(context["available"])
                self.assertTrue(context["provisional"])
                self.assertFalse(context["boundaryVerified"])
                self.assertEqual(context["coverage"]["assignmentSources"],
                                 ["nba_schedule_week"])
                self.assertEqual(context["boundaries"], [])
                self.assertEqual(context["coverage"]["knownFrom"],
                                 "2026-12-13T00:34:55.345500+00:00")
                for row in one_game_rows:
                    week_games = context["teamWeeks"][row["teamId"]][
                        str(row["week"])]["games"]
                    self.assertEqual(len(week_games), 1, row)
                    self.assertEqual(week_games[0]["gameId"], row["gameId"])
                    self.assertEqual(week_games[0]["weekAssignmentSource"],
                                     "nba_schedule_week")
                    self.assertFalse(week_games[0]["weekAssignmentVerified"])
                    self.assertIsNone(week_games[0]["verifiedTipoff"])
                    self.assertTrue(week_games[0]["scheduledTipoff"])
                for week in (7, 8, 18, 19):
                    start = context["weekStarts"][str(week)]
                    self.assertEqual(start["source"], "nba_schedule_week")
                    self.assertFalse(start["verified"])
                    self.assertFalse(start["boundary"])
                state = schedule.schedule_state(
                    db, league=self.LEAGUE, season=self.SEASON, cutoff=cutoff)
                self.assertFalse(state["calendar"]["available"])
                self.assertEqual(state["calendar"]["reason"],
                                 "NO_MATCHUP_BOUNDARY_REVISION")
                self.assertEqual(state["boundaries"], [])

                # CLI normal import path writes provisional BKA rows; the
                # missing-span extract fails without adding a revision.
                db_path = Path(tmp) / "a11a-cli.db"
                root = Path(__file__).resolve().parent.parent
                env = dict(os.environ)
                env["PYTHONPATH"] = (
                    str(root) + os.pathsep + env.get("PYTHONPATH", ""))
                week4_path = TASK11A_FIXTURES / "bka_league_week_week4_2026-11-11.json"
                week5_path = TASK11A_FIXTURES / "bka_league_week_week5_2026-11-16.json"
                week9_path = TASK11A_FIXTURES / (
                    "bka_league_week_week9_missing_span_2026-12-16.json")
                ok = subprocess.run(
                    [sys.executable, "-m", "fantasy_projections",
                     "--db", str(db_path), "schedule", "import-bka-week",
                     "--file", str(week4_path), "--file", str(week5_path)],
                    cwd=str(root), env=env, capture_output=True, text=True)
                self.assertEqual(ok.returncode, 0, ok.stderr)
                result = json.loads(ok.stdout)
                self.assertTrue(result["created"])
                self.assertEqual(result["source"], "bka_league_week_span")
                self.assertFalse(result["verified"])
                self.assertTrue(result["provisional"])
                self.assertEqual([row["week"] for row in result["boundaries"]],
                                 [4, 5])
                cli_db = sqlite3.connect(db_path)
                try:
                    stored_rows = cli_db.execute(
                        "SELECT week,start_at,end_at,source,verified FROM "
                        "matchup_week_boundaries ORDER BY week").fetchall()
                finally:
                    cli_db.close()
                self.assertEqual(stored_rows, [
                    (4, "2026-11-09T05:00:00+00:00",
                     "2026-11-16T05:00:00+00:00", "bka_league_week_span", 0),
                    (5, "2026-11-16T05:00:00+00:00",
                     "2026-11-23T05:00:00+00:00", "bka_league_week_span", 0),
                ])
                bad = subprocess.run(
                    [sys.executable, "-m", "fantasy_projections",
                     "--db", str(db_path), "schedule", "import-bka-week",
                     "--file", str(week9_path)],
                    cwd=str(root), env=env, capture_output=True, text=True)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("no week_span", bad.stderr)
                cli_db = sqlite3.connect(db_path)
                try:
                    self.assertEqual(cli_db.execute(
                        "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0],
                        1)
                finally:
                    cli_db.close()
            finally:
                db.close()

    def test_task11a_source_distinct_labels_through_resolver_and_service(self):
        fixture = load_task11a_fixture("nba_schedule_excerpt_weeks4_5.json")
        parsed = schedule.parse_nba_schedule(fixture)
        with task11a_tempdir() as tmp:
            db = connect(Path(tmp) / "a11a-resolver-service.db")
            try:
                _, _, _, p45 = self._bka_payloads()
                boundary = schedule.import_boundary_payload(db, p45)
                stored = schedule.store_schedule_revision(
                    db, parsed,
                    known_from=fixture["_provenance"]["sourceMetaTime"])
                cutoff = "2026-12-21T00:00:00Z"
                resolved = schedule.resolved_schedule_games(
                    db, league=self.LEAGUE, season=self.SEASON, cutoff=cutoff)
                self.assertEqual(resolved["coverage"]["boundaryAssignedGames"], 6)
                self.assertEqual(resolved["coverage"]["verifiedWeekAssignments"], 0)
                self.assertEqual(resolved["boundaryRevision"]["source"],
                                 "bka_league_week_span")
                self.assertFalse(resolved["boundaryRevision"]["verified"])
                self.assertEqual(
                    {game["weekAssignmentSource"] for game in resolved["games"]},
                    {"bka_league_week_span_provisional"})

                context = player_schedule.context_from_db(
                    db, league=self.LEAGUE, season=self.SEASON, as_of=cutoff)
                self.assertTrue(context["available"])
                self.assertTrue(context["provisional"])
                self.assertFalse(context["boundaryVerified"])
                self.assertEqual(context["coverage"]["assignmentSources"],
                                 ["bka_league_week_span_provisional"])
                game = context["gamesById"]["0022600244"]
                self.assertEqual(game["week"], 4)
                self.assertEqual(game["weekAssignmentSource"],
                                 "bka_league_week_span_provisional")
                self.assertFalse(game["weekAssignmentVerified"])
                self.assertEqual(game["scheduledTipoff"],
                                 "2026-11-16T02:00:00+00:00")
                self.assertIsNone(game["verifiedTipoff"])
                week4_start = context["weekStarts"]["4"]
                self.assertEqual(week4_start["source"], "bka_league_week_span")
                self.assertFalse(week4_start["verified"])
                self.assertTrue(week4_start["boundary"])
                self.assertEqual(week4_start["startAt"],
                                 "2026-11-09T05:00:00+00:00")
                self.assertEqual(week4_start["endAt"],
                                 "2026-11-16T05:00:00+00:00")
                week5_start = context["weekStarts"]["5"]
                self.assertEqual(week5_start["source"], "bka_league_week_span")
                self.assertTrue(week5_start["boundary"])

                revision = schedule.boundary_revision_for_cutoff(
                    db, league=self.LEAGUE, season=self.SEASON,
                    cutoff=cutoff)
                window = service.refresh_week_window(
                    league=self.LEAGUE, season=self.SEASON,
                    boundaries=revision["boundaries"],
                    boundary_revision=revision,
                    issued="2026-11-17T12:00:00+00:00",
                    et_day=date(2026, 11, 17), games=parsed["games"])
                self.assertEqual(window["currentWeek"], 5)
                self.assertIsNone(window["nextWeek"])
                self.assertEqual(window["forecastWeeks"], [5])
                self.assertEqual(window["currentWeekSource"],
                                 "bka_league_week_span_provisional")
                self.assertFalse(window["currentWeekVerified"])
                self.assertEqual(window["calendar"]["source"],
                                 "bka_league_week_span")
                self.assertFalse(window["calendar"]["verified"])
                self.assertTrue(window["calendar"]["provisional"])
                self.assertEqual(
                    window["weekContext"]["currentWeekSource"],
                    "bka_league_week_span_provisional")

                snapshot = {
                    "schemaVersion": 1, "modelVersion": "m1",
                    "scoringVersion": "s1",
                    "issuedAt": "2026-12-21T10:00:00+00:00",
                    "dataThrough": "2026-12-20", "leagueId": self.LEAGUE,
                    "leagueName": "L", "rosterId": "7", "username": "u",
                    "currentWeek": 5, "nextWeek": None,
                    "forecastWeeks": [5], "weekOrder": [4, 5],
                    "currentWeekSource": "bka_league_week_span_provisional",
                    "currentWeekVerified": False,
                    "scheduleVersion": stored["revisionId"],
                    "boundaryRevisionId": boundary["revisionId"],
                    "state": "complete", "validation": None,
                    "scoringWeights": {"pts": 1.0},
                    "people": {"p1": {
                        "id": "p1", "name": "Player", "team": "GSW",
                        "nbaTeamId": "1610612744"}},
                    "forecasts": {"p1": []}, "results": {}, "forms": {},
                    "roster": [{"playerId": "p1"}],
                    "scheduleWeeksByDate": {},
                }
                history = service.player_history(
                    db, snapshot, "p1", 10, "appearances")
                calendar = history["scheduleCalendar"]
                self.assertEqual(calendar["revisionId"], boundary["revisionId"])
                self.assertEqual(calendar["source"], "bka_league_week_span")
                self.assertFalse(calendar["verified"])
                self.assertTrue(calendar["provisional"])
                self.assertEqual(calendar["weekOrder"], [4, 5])
                week_context = calendar["weekContext"]
                self.assertEqual(
                    (week_context["currentWeek"], week_context["nextWeek"],
                     week_context["forecastWeeks"]),
                    (5, None, [5]))
                self.assertEqual(week_context["currentWeekSource"],
                                 "bka_league_week_span_provisional")
                self.assertEqual(week_context["currentWeekSource"],
                                 history["currentWeekSource"])
                self.assertFalse(week_context["currentWeekVerified"])
                self.assertFalse(history["weekScheduleCoverage"]["boundaryVerified"])
                self.assertTrue(history["weekScheduleCoverage"]["provisional"])
                self.assertEqual(
                    history["weekScheduleCoverage"]["assignmentSources"],
                    ["bka_league_week_span_provisional"])
            finally:
                db.close()

    def test_task11a_synthetic_short_split_irregular_postponement_rollover_cases(self):
        cases = load_task11a_fixture("synthetic_calendar_cases.json")
        self.assertTrue(cases["synthetic"])
        self.assertFalse(cases["verified"])
        with task11a_tempdir() as tmp:
            db = connect(Path(tmp) / "a11a-synthetic-cases.db")
            try:
                short = cases["cases"]["shortened_extended"]
                normalized = schedule.normalize_boundaries(
                    short["boundaries"], league=short["leagueId"],
                    season=short["season"], default_source="synthetic_local_fixture",
                    timezone="UTC", allow_gaps=False)
                self.assertEqual([row["week"] for row in normalized], [7, 8, 9])
                durations = [
                    (schedule.parse_timestamp(row["endAt"]) -
                     schedule.parse_timestamp(row["startAt"])).total_seconds()
                    / 86400 for row in normalized
                ]
                self.assertEqual(durations, [8.0, 5.0, 8.0])
                imported = schedule.import_boundaries(
                    db, league=short["leagueId"], season=short["season"],
                    boundaries=short["boundaries"], known_from="2026-11-25T00:00:00Z",
                    source="synthetic_local_fixture", timezone="UTC",
                    allow_gaps=False)
                self.assertFalse(imported["verified"])
                self.assertTrue(imported["provisional"])
                self.assertEqual(imported["gaps"], [])
                short_context = schedule.calendar_week_context(
                    imported["boundaries"], "2026-12-10T12:00:00Z")
                self.assertEqual(
                    (short_context["currentWeek"], short_context["nextWeek"],
                     short_context["forecastWeeks"]),
                    (8, 9, [8, 9]))
                self.assertEqual(short_context["currentWeekSource"],
                                 "sleeper_matchup_boundaries_provisional")
                self.assertFalse(short_context["currentWeekVerified"])
                assigned = schedule.assign_game_week(
                    {"gameId": "synthetic-short", "week": 9,
                     "tipoff": "2026-12-12T12:00:00Z"},
                    imported["boundaries"])
                self.assertEqual(assigned["week"], 8)
                self.assertEqual(assigned["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries_provisional")
                self.assertFalse(assigned["weekAssignmentVerified"])

                irregular = cases["cases"]["irregular_gap"]
                irregular_rows = schedule.normalize_boundaries(
                    irregular["boundaries"], default_source="synthetic_local_fixture",
                    allow_gaps=True)
                self.assertEqual([row["week"] for row in irregular_rows],
                                 [1, 2, 5, 7])
                gaps = schedule.boundary_gaps(irregular_rows)
                self.assertEqual(len(gaps), 1)
                self.assertEqual((gaps[0]["afterWeek"], gaps[0]["beforeWeek"]),
                                 (2, 5))
                self.assertEqual(gaps[0]["seconds"], 7 * 86400)
                self.assertEqual(schedule.next_week_in_calendar(
                    irregular_rows, 2), 5)
                self.assertEqual(schedule.next_week_in_calendar(
                    irregular_rows, 5), 7)
                irregular_context = schedule.calendar_week_context(
                    irregular_rows, "2026-11-12T12:00:00Z")
                self.assertEqual(
                    (irregular_context["currentWeek"],
                     irregular_context["nextWeek"],
                     irregular_context["forecastWeeks"]),
                    (5, 7, [5, 7]))
                self.assertEqual(irregular_context["currentWeekSource"],
                                 "sleeper_matchup_boundaries_provisional")
                in_gap = schedule.calendar_week_context(
                    irregular_rows, "2026-11-05T12:00:00Z", fallback_week=2)
                self.assertIsNone(in_gap["boundaryWeek"])
                self.assertEqual(in_gap["currentWeekSource"],
                                 "numerical_nba_week_fallback")

                break_split = cases["cases"]["break_split"]
                break_rows = schedule.normalize_boundaries(
                    break_split["boundaries"],
                    default_source="synthetic_local_fixture",
                    timezone="UTC", allow_gaps=True)
                break_gaps = schedule.boundary_gaps(break_rows)
                self.assertEqual(len(break_gaps), 1)
                self.assertEqual((break_gaps[0]["afterWeek"],
                                  break_gaps[0]["beforeWeek"]), (18, 19))
                self.assertEqual(break_gaps[0]["seconds"], 6 * 86400)
                self.assertEqual(break_gaps[0]["startAt"],
                                 "2027-02-19T05:00:00+00:00")
                self.assertEqual(break_gaps[0]["endAt"],
                                 "2027-02-25T05:00:00+00:00")
                before_break = schedule.calendar_week_context(
                    break_rows, "2027-02-17T12:00:00Z")
                self.assertEqual(
                    (before_break["currentWeek"], before_break["nextWeek"]),
                    (18, 19))
                during_break = schedule.calendar_week_context(
                    break_rows, "2027-02-21T12:00:00Z", fallback_week=18)
                self.assertIsNone(during_break["boundaryWeek"])
                self.assertEqual(during_break["currentWeekSource"],
                                 "numerical_nba_week_fallback")
                after_break = schedule.calendar_week_context(
                    break_rows, "2027-02-26T12:00:00Z")
                self.assertEqual(
                    (after_break["currentWeek"], after_break["nextWeek"]),
                    (19, None))
                break_import = schedule.import_boundaries(
                    db, league=break_split["leagueId"],
                    season=break_split["season"],
                    boundaries=break_split["boundaries"],
                    known_from="2027-02-01T00:00:00Z",
                    source="synthetic_local_fixture", timezone="UTC",
                    allow_gaps=True)
                self.assertEqual(len(break_import["gaps"]), 1)
                self.assertFalse(break_import["verified"])

                games = cases["games"]
                postponed = games["postponedRevision"]
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": postponed["games"]},
                    source="synthetic_local_fixture",
                    known_from=postponed["knownFrom"])
                pending = schedule.resolve_game(
                    db, games["leagueId"], "syn-postponed-001",
                    cutoff="2027-02-10T00:00:00Z", season="2026")
                self.assertTrue(pending["postponed"])
                self.assertTrue(pending["rescheduleUnresolved"])
                self.assertEqual(pending["resolutionStatus"],
                                 "postponed_unresolved")
                self.assertFalse(pending["gradingEligible"])
                self.assertFalse(pending["timingVerified"])
                self.assertEqual(pending["week"], 18)
                self.assertEqual(pending["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries_provisional")
                rescheduled = games["rescheduledRevision"]
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": rescheduled["games"]},
                    source="synthetic_local_fixture",
                    known_from=rescheduled["knownFrom"])
                saved = {"week": 18, "date": "2027-02-17",
                         "tipoff": "2027-02-18T00:00:00Z"}
                moved = schedule.resolve_game(
                    db, games["leagueId"], "syn-postponed-001",
                    cutoff="2027-02-21T00:00:00Z", season="2026",
                    saved=saved, actual=True)
                self.assertEqual(moved["week"], 19)
                self.assertEqual(moved["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries_provisional")
                self.assertTrue(moved["rescheduled"])
                self.assertFalse(moved["rescheduleUnresolved"])
                self.assertFalse(moved["timingVerified"])
                self.assertEqual(moved["savedWeek"], 18)
                self.assertEqual(moved["savedDate"], "2027-02-17")
                self.assertTrue(
                    {"week", "date", "scheduledTipoff"}
                    <= {item["field"] for item in moved["discrepancies"]})

                # Season rollover remains isolated and verified Sleeper keeps
                # its separate verified label.
                schedule.store_schedule_revision(
                    db, load_task5_fixture("nba_schedule_raw_2027.json"),
                    known_from="2027-06-01T00:00:00Z")
                boundary_2027 = schedule.normalize_boundaries(
                    [{key: value for key, value in row.items()
                      if key not in ("source", "verified", "leagueId")}
                     for row in load_task5_fixture(
                         "boundaries_2027.json")["boundaries"]],
                    default_source="sleeper_matchup_calendar",
                    default_verified=True)
                rollover = schedule.import_boundaries(
                    db, league=self.LEAGUE, season="2027",
                    boundaries=boundary_2027,
                    known_from="2027-06-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                self.assertTrue(rollover["verified"])
                state_2027 = schedule.schedule_state(
                    db, league=self.LEAGUE, season="2027",
                    cutoff="2027-10-20T00:00:00Z")
                self.assertFalse(state_2027["provisional"])
                self.assertTrue(state_2027["boundariesVerified"])
                self.assertEqual(
                    state_2027["calendar"]["weekContext"]["currentWeek"], 1)
                self.assertEqual(
                    state_2027["calendar"]["weekContext"]["currentWeekSource"],
                    "sleeper_matchup_boundaries")
                self.assertTrue(
                    state_2027["calendar"]["weekContext"]["currentWeekVerified"])
                resolved_2027 = schedule.resolve_game(
                    db, self.LEAGUE, "0022700001",
                    cutoff="2027-10-20T00:00:00Z")
                self.assertEqual(resolved_2027["season"], "2027")
                self.assertEqual(resolved_2027["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries")
                self.assertTrue(resolved_2027["weekAssignmentVerified"])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
