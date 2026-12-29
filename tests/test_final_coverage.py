"""Regression tests for final coverage."""
from __future__ import annotations

from contextlib import contextmanager
from contextlib import redirect_stdout
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import copy
import gzip
import hashlib
import http.client
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest

from . import closing as closing_model
from . import evaluation as ev
from . import final_coverage as fc
from . import final_resolution as fr
from . import periods
from . import revision_store
from . import schedule as schedule_model
from . import scorecard as sc
from . import service
from . import sources
from . import test_final_coverage as tfc
from . import test_grading_consumers as tgc
from . import test_projections as tp
from .service import _save_appearances
from .service import connect
from .service import utc


# Final coverage

def _stats(points=10, fgm=4, fga=8, fg3m=1, fg3a=3, ftm=1, fta=2,
           oreb=1, dreb=2, ast=2, stl=1, blk=0, tov=1, pf=2,
           minutes="PT30M"):
    return {
        "minutes": minutes, "points": points,
        "fieldGoalsMade": fgm, "fieldGoalsAttempted": fga,
        "threePointersMade": fg3m, "threePointersAttempted": fg3a,
        "freeThrowsMade": ftm, "freeThrowsAttempted": fta,
        "reboundsOffensive": oreb, "reboundsDefensive": dreb,
        "assists": ast, "steals": stl, "blocks": blk,
        "turnovers": tov, "foulsPersonal": pf,
    }


def _played_player(pid="p1", **stats_overrides):
    return {"personId": pid, "played": "1", "starter": "1",
            "statistics": _stats(**stats_overrides)}


def _dnp_player(pid="p2", reason="Coach's Decision"):
    return {"personId": pid, "played": "0",
            "notPlayingDescription": reason}


def _minutes_from_stats(stats):
    raw = str((stats or {}).get("minutes") or "")
    match = __import__("re").fullmatch(
        r"PT(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?", raw)
    if not match:
        return None
    return float(match.group(1) or 0) + float(match.group(2) or 0) / 60.0


def _zero_stats(minutes):
    return {
        "minutes": f"PT{float(minutes):.4f}M", "points": 0,
        "fieldGoalsMade": 0, "fieldGoalsAttempted": 0,
        "threePointersMade": 0, "threePointersAttempted": 0,
        "freeThrowsMade": 0, "freeThrowsAttempted": 0,
        "reboundsOffensive": 0, "reboundsDefensive": 0,
        "assists": 0, "steals": 0, "blocks": 0, "turnovers": 0,
        "foulsPersonal": 0,
    }


def _complete_team_players(players, side):
    """Pad a miniature team fixture to a physically complete regulation game.

    Explicit empty rosters stay empty (incomplete-roster tests).  Anchor rows
    keep their supplied stats/minutes/starter values; deterministic filler
    players add the remaining minutes so team totals equal 240 and complete
    starter flags total five.
    """
    players = list(players or [])
    if players == []:
        return []
    played_anchors = []
    for player in players:
        if not isinstance(player, dict):
            continue
        stats = player.get("statistics") if isinstance(
            player.get("statistics"), dict) else {}
        minutes = _minutes_from_stats(stats)
        played_flag = str(player.get("played", "")).strip().lower()
        if played_flag in {"1", "true", "played"} and minutes is not None:
            played_anchors.append((player, minutes))
    if any(minutes > 48.0 + 0.5 or minutes <= 0 for _, minutes in played_anchors):
        return players
    anchor_total = sum(minutes for _, minutes in played_anchors)
    if anchor_total > 240.0 + 0.5:
        return players
    count = len(played_anchors)
    remaining = max(0.0, 240.0 - anchor_total)
    need = max(0, 5 - count)
    if remaining > 2.0:
        import math
        need = max(need, int(math.ceil(remaining / 48.0)))
    elif remaining <= 2.0 and count >= 5:
        need = 0
    if need <= 0:
        return players
    each = remaining / need if remaining > 0 else 0.1
    # Split deterministically under the 48-minute per-player cap.
    filler_minutes = []
    left = remaining
    for index in range(need):
        slots = need - index
        if slots == 1:
            value = left
        else:
            value = min(48.0, left / slots)
            if left - value > 48.0 * (slots - 1):
                value = left - 48.0 * (slots - 1)
        filler_minutes.append(max(0.1, value))
        left -= value
    starter_affirmative = 0
    for player, _minutes in played_anchors:
        raw = player.get("starter")
        if raw is True or str(raw).strip().lower() in {"1", "true"}:
            starter_affirmative += 1
    desired_starters = max(0, 5 - starter_affirmative)
    fillers = []
    for index in range(need):
        starters_left = desired_starters - sum(
            1 for item in fillers if item.get("starter") == "1")
        starter_flag = "1" if starters_left > 0 else "0"
        fillers.append({
            "personId": f"{side}_fill_{index + 1}", "played": "1",
            "starter": starter_flag,
            "statistics": _zero_stats(filler_minutes[index]),
        })
    return players + fillers


def _payload(game_id="g1", *, home_team="teamA", away_team="teamB",
             home_players=None, away_players=None, game_status=3,
             period=4, complete=True):
    if home_players is None:
        home_players = [_played_player("p1")]
    if away_players is None:
        away_players = [_dnp_player("p2")]
    home_players = list(home_players)
    away_players = list(away_players)
    if complete:
        home_players = _complete_team_players(home_players, "home")
        away_players = _complete_team_players(away_players, "away")
    return {"game": {
        "gameId": game_id, "gameStatus": game_status, "period": period,
        "homeTeam": {"teamId": home_team, "players": home_players},
        "awayTeam": {"teamId": away_team, "players": away_players},
    }}


def _schedule_game(game_id="g1", day="2026-12-01", *, status=3,
                   home="teamA", away="teamB", postponed=False,
                   cancelled=False, tipoff=None):
    if tipoff is None:
        tipoff = f"{day}T23:00:00Z" if day else None
    return {"gameId": game_id, "date": day, "tipoff": tipoff,
            "status": status, "homeTeamId": home,
            "awayTeamId": away, "home": "H", "away": "A",
            "postponed": postponed, "cancelled": cancelled,
            "source": "nba_official_schedule"}


def _seed_appearance(db, *, game="g1", player="p1", day="2026-12-01",
                     team="teamA", opponent="teamB", known="2026-12-02T11:00:00+00:00",
                     pts=10, **overrides):
    from .test_projections import consistent_shooting_counts
    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
        pts, fgm=4, fg3m=1, ftm=1, fga=8, fg3a=3, fta=2)
    row = {
        "game": game, "player": player, "date": day, "team": team,
        "opponent": opponent, "min": 30.0, "starter": True,
        "status": "played", "pts": pts, "fgm": fgm, "fga": fga,
        "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
        "oreb": 1, "dreb": 2,
        "ast": 2, "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
    }
    row.update(overrides)
    service._save_appearances(db, [row], known)
    db.commit()
    return row


def _write_archive(directory, season, game_id, day, *, home_score=2,
                   team_logs=True):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    date_value = date.fromisoformat(day)
    box = {
        "tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
        "ftm": 0, "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0,
        "blk": 0, "pf": 0,
    }
    zero_box = {key: 0 for key in box}
    player_rows = [
        {"game_id": game_id, "player_id": "p1", "team_id": "1",
         "game_date": date_value, "opp_team_id": "2", "min": 48.0, **box},
        {"game_id": game_id, "player_id": "p2", "team_id": "2",
         "game_date": date_value, "opp_team_id": "1", "min": 43.0,
         **zero_box},
    ]
    # D31 plausible team participation: complete an ordinary regulation box
    # (5+ played players, 240 team minutes per side).  These bench rows carry
    # no synthetic turnover/rebound/shot credits so existing period/closing
    # assertions for p1/p2 stay unchanged.
    for index in range(1, 5):
        player_rows.append({
            "game_id": game_id, "player_id": f"home_fill_{index}",
            "team_id": "1", "game_date": date_value,
            "opp_team_id": "2", "min": 48.0, **zero_box})
    for index in range(1, 5):
        player_rows.append({
            "game_id": game_id, "player_id": f"away_fill_{index}",
            "team_id": "2", "game_date": date_value,
            "opp_team_id": "1", "min": 48.0, **zero_box})
    player_rows.append({
        "game_id": game_id, "player_id": "away_fill_5", "team_id": "2",
        "game_date": date_value, "opp_team_id": "1", "min": 5.0,
        **zero_box})
    pq.write_table(pa.Table.from_pylist(player_rows),
                   directory / f"fantasy-player_game_logs-{season}.parquet")
    common = {"game_id": game_id, "home_team_id": "1",
              "away_team_id": "2", "matches_box_score": True,
              "description": "", "sub_type": None, "is_field_goal": False,
              "shot_value": None, "person_id": None, "shot_result": None,
              "pts": 0}
    events = [
        {**common, "action_id": 1, "action_number": 1, "period": 1,
         "time": 0.0, "home_score": 0, "away_score": 0,
         "action_type": "period"},
        {**common, "action_id": 2, "action_number": 2, "period": 1,
         "time": 10.0, "home_score": 0, "away_score": 0,
         "action_type": "Rebound", "person_id": "p1",
         "description": "REBOUND (Off:1 Def:0)"},
        {**common, "action_id": 3, "action_number": 3, "period": 2,
         "time": 720.0, "home_score": 0, "away_score": 0,
         "action_type": "period"},
        {**common, "action_id": 4, "action_number": 4, "period": 3,
         "time": 1440.0, "home_score": 0, "away_score": 0,
         "action_type": "period"},
        {**common, "action_id": 5, "action_number": 5, "period": 4,
         "time": 2160.0, "home_score": 0, "away_score": 0,
         "action_type": "period"},
        {**common, "action_id": 6, "action_number": 6, "period": 4,
         "time": 2600.0, "home_score": home_score, "away_score": 0,
         "action_type": "Made Shot", "person_id": "p1",
         "shot_result": "Made", "shot_value": 2, "pts": 2,
         "is_field_goal": True},
        {**common, "action_id": 7, "action_number": 7, "period": 4,
         "time": 2880.0, "home_score": home_score, "away_score": 0,
         "action_type": "period"},
    ]
    pq.write_table(pa.Table.from_pylist(events),
                   directory / f"fantasy-game_events-{season}.parquet")
    rotation_rows = [
        {"game_id": game_id, "player_id": "p1", "in_time": 0.0,
         "out_time": 2880.0, "matches_box_score": True},
        {"game_id": game_id, "player_id": "p2", "in_time": 0.0,
         "out_time": 2580.0, "matches_box_score": True},
    ]
    for index in range(1, 5):
        rotation_rows.append({
            "game_id": game_id, "player_id": f"home_fill_{index}",
            "in_time": 0.0, "out_time": 2880.0,
            "matches_box_score": True})
    for index in range(1, 5):
        rotation_rows.append({
            "game_id": game_id, "player_id": f"away_fill_{index}",
            "in_time": 0.0, "out_time": 2880.0,
            "matches_box_score": True})
    rotation_rows.append({
        "game_id": game_id, "player_id": "away_fill_5",
        "in_time": 0.0, "out_time": 300.0, "matches_box_score": True})
    pq.write_table(pa.Table.from_pylist(rotation_rows),
                   directory / f"fantasy-game_rotations-{season}.parquet")
    if team_logs:
        team_rows = []
        for team, opponent, off, dfn in (("1", "2", 110.0, 108.0),
                                         ("2", "1", 108.0, 110.0)):
            team_rows.append({
                "game_id": game_id, "team_id": team,
                "opp_team_id": opponent, "game_date": date_value,
                "pace": 100.0, "off_rating": off, "def_rating": dfn,
                "poss": 100.0, "fga": 45.0, "fgm": 20.0, "fta": 10.0,
                "tov": 12.0,
            })
        pq.write_table(pa.Table.from_pylist(team_rows),
                       directory / f"fantasy-team_game_logs-{season}.parquet")
    return directory


def _archive_payload(game_id="0022600001", *, changed=False):
    if not changed:
        p1 = _played_player(
            "p1", points=2, fgm=1, fga=1, fg3m=0, fg3a=0, ftm=0, fta=0,
            oreb=1, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0,
            minutes="PT48M")
        p2 = _played_player(
            "p2", points=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0,
            oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0,
            minutes="PT43M")
    else:
        p1 = _played_player(
            "p1", points=4, fgm=2, fga=2, fg3m=0, fg3a=0, ftm=0, fta=0,
            oreb=1, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0,
            minutes="PT48M")
        p2 = _played_player(
            "p2", points=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0,
            oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0,
            minutes="PT43M")
    return _payload(game_id, home_team="1", away_team="2",
                    home_players=[p1], away_players=[p2])


class FinalCoverageMigrationTest(unittest.TestCase):
    def test_migration_is_idempotent_and_preserves_existing_rows(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "migrate.db")
            try:
                _seed_appearance(db)
                first = fc.migrate(db)
                self.assertFalse(first["applied"])
                second = fc.migrate(db)
                self.assertFalse(second["applied"])
                self.assertEqual(first["version"], fc.SCHEMA_VERSION)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances").fetchone()[0], 1)
                self.assertNotIn("final_coverage_migrations", [])
            finally:
                db.close()


class FinalCoverageCatchUpTest(unittest.TestCase):
    def test_one_player_known_final_requests_and_verifies_official_final(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "one.db")
            try:
                _seed_appearance(db)
                games = [_schedule_game()]
                offline = fc.catch_up_finals(
                    db, games, datetime(2026, 12, 2, 12, 0,
                                        tzinfo=timezone.utc), offline=True)
                self.assertEqual(offline["status"], "saved")
                self.assertEqual(offline["backlog"]["pending"], 1)
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "incomplete")
                self.assertEqual(cov["verified_final"], 0)
                self.assertIn("missing_official_final",
                              json.loads(cov["unresolved_reasons"]))
                calls = []

                def fake_http_json(url):
                    calls.append(url)
                    return _payload()

                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                with mock.patch.object(sources, "http_json",
                                       side_effect=fake_http_json):
                    result = fc.catch_up_finals(db, games, now)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["games"], 1)
                self.assertEqual(result["backlog"]["pending"], 0)
                self.assertEqual(len(calls), 1)
                self.assertTrue(calls[0].endswith("/boxscore_g1.json"))
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["verified_final"], 1)
                self.assertEqual(cov["box_complete"], 1)
                self.assertEqual(cov["dnp_status_complete"], 1)
                required = json.loads(cov["required_players"])
                self.assertIn("p1", required)
                self.assertIn("p2", required)
                self.assertTrue(all(item in required for item in (
                    "home_fill_1", "away_fill_1")))
                players = {
                    row["player"]: row for row in fc.audit(db, game="g1")["players"]
                }
                self.assertEqual(players["p1"]["box_complete"], 1)
                self.assertEqual(players["p2"]["status_canonical"], "dnp")
                self.assertEqual(players["p2"]["result_state"], "verified_dnp")
                self.assertEqual(players["p2"]["status_documented"], 1)
                # Same-origin retry is idempotent and makes no request.
                with mock.patch.object(sources, "http_json",
                                       side_effect=fake_http_json):
                    again = fc.catch_up_finals(db, games, now)
                self.assertEqual(again["status"], "not_needed")
                self.assertEqual(again["requested"], 0)
                self.assertEqual(len(calls), 1)
            finally:
                db.close()

    def test_two_team_incomplete_status_roster_rolls_back_and_keeps_pending(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "roster.db")
            try:
                _seed_appearance(db)
                games = [_schedule_game()]
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                incomplete = _payload(
                    away_players=[])  # away status roster missing entirely
                result = fc.catch_up_finals(
                    db, games, now, fetch=lambda game: incomplete)
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["games"], 0)
                self.assertEqual(len(result["missing"]), 1)
                self.assertEqual(result["missing"][0]["reason"],
                                 "incomplete_status_roster")
                self.assertEqual(result["backlog"]["pending"], 1)
                # Prior good appearance is untouched.
                rows = db.execute(
                    "SELECT body FROM appearances WHERE game='g1'").fetchall()
                self.assertEqual(len(rows), 1)
                self.assertEqual(json.loads(gzip.decompress(rows[0][0]))["pts"], 10)
                observation = fc.load_observation(db, "nba_final:g1")
                self.assertEqual(observation["status"], "failed")
                self.assertIn("status roster", observation["error"])
                backlog = fc.load_backlog(db, "g1")
                self.assertEqual(backlog["state"], "pending")
                self.assertEqual(backlog["attempts"], 1)
                self.assertEqual(backlog["reason"], "incomplete_status_roster")
                # A payload omitting a previously required player is likewise
                # incomplete and never converts that player to DNP.
                _seed_appearance(db, game="g2", player="p3",
                                 known="2026-12-02T11:05:00+00:00")
                games2 = [_schedule_game("g2")]
                missing_person = _payload(
                    "g2", away_players=[_dnp_player("p2")])
                result2 = fc.catch_up_finals(
                    db, games2, now, fetch=lambda game: missing_person)
                self.assertEqual(result2["status"], "partial")
                self.assertEqual(result2["backlog"]["pending"], 2)
                players = fc.audit(db, game="g2")["players"]
                p3 = next(item for item in players if item["player"] == "p3")
                self.assertNotEqual(p3["status_canonical"], "dnp")
                self.assertNotEqual(p3["result_state"], "verified_dnp")
            finally:
                db.close()

    def test_final_older_than_two_days_and_missed_result_are_caught_up(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "old.db")
            try:
                now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
                old_final = _schedule_game("old-final", "2026-11-20")
                stale_schedule = _schedule_game(
                    "past-due", "2026-12-01", status=1)
                offline = fc.catch_up_finals(
                    db, [old_final, stale_schedule], now, offline=True)
                self.assertEqual(offline["backlog"]["pending"], 2)
                pending = {item["game"]: item
                           for item in fc.audit(db)["backlog"]["pendingItems"]}
                self.assertIn("missing_official_final",
                              pending["old-final"]["reasons"])
                self.assertIn("missing_final",
                              pending["past-due"]["reasons"])
                fetched = []

                def fetch(game):
                    fetched.append(game["id"])
                    if game["id"] == "old-final":
                        return _payload("old-final")
                    return _payload("past-due",
                                    home_players=[_played_player(
                                        "p1", minutes="PT32M")],
                                    away_players=[_played_player("p2")])

                result = fc.catch_up_finals(
                    db, [old_final, stale_schedule], now, fetch=fetch)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(set(fetched), {"old-final", "past-due"})
                for game_id in ("old-final", "past-due"):
                    cov = fc.load_coverage(db, game_id)
                    self.assertEqual(cov["coverage_status"], "complete")
                    self.assertEqual(cov["verified_final"], 1)
                    self.assertEqual(cov["final_status"], "verified_final")
                self.assertEqual(result["backlog"]["pending"], 0)
            finally:
                db.close()

    def test_bounded_batch_persists_truthful_backlog_over_twelve_and_prioritizes(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "backlog.db")
            try:
                games = [_schedule_game(f"g{i:02d}", f"2026-11-{i:02d}")
                         for i in range(1, 16)]
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                # Saved Lock-In decision for the oldest game must be first.
                db.execute(
                    """INSERT INTO lock_in_decisions
                       (decision_id,league_id,roster_id,player_id,week,
                        decision_at,deadline,score_to_beat,game_ids,action,
                        score_source,eligibility_source,forecast_issued_at,
                        schedule_version,model_version,scoring_version,
                        scoring_weights,comparison_scope,odds,game_inputs,
                        recorded_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    ("d1", "1", "7", "p1", 8,
                     "2026-11-30T12:00:00+00:00", None, 20.0,
                     json.dumps(["g01"]), "over", "user_entered",
                     "user_entered", "2026-11-30T11:00:00+00:00",
                     "s1", "m1", "v1", "{}", "week", "{}", "{}",
                     "2026-11-30T12:00:00+00:00"))
                db.commit()
                calls = []

                def fetch(game):
                    calls.append(game["id"])
                    return _payload(game["id"])

                first = fc.catch_up_finals(db, games, now, fetch=fetch)
                self.assertEqual(first["status"], "partial")
                self.assertEqual(first["processed"], 12)
                self.assertEqual(first["games"], 12)
                self.assertEqual(first["pendingBefore"], 15)
                self.assertEqual(first["pendingAfter"], 3)
                self.assertEqual(first["backlog"]["pending"], 3)
                self.assertEqual(calls[0], "g01")
                pending = fc.audit(db)["backlog"]["pendingItems"]
                self.assertEqual(len(pending), 3)
                offline = fc.catch_up_finals(db, games, now, offline=True)
                self.assertNotIn("saved_decision",
                                 offline["backlog"]["byPriorityClass"])
                second = fc.catch_up_finals(db, games, now, fetch=fetch)
                self.assertEqual(second["status"], "ok")
                self.assertEqual(second["processed"], 3)
                self.assertEqual(second["pendingAfter"], 0)
                self.assertEqual(len(calls), 15)
                self.assertEqual(
                    fc.audit(db)["coverage"]["complete"], 15)
            finally:
                db.close()

    def test_official_correction_after_initial_final_keeps_old_revision(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "correct.db")
            try:
                _seed_appearance(db, known="2026-12-02T10:00:00+00:00")
                games = [_schedule_game()]
                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                result = fc.catch_up_finals(
                    db, games, t1, fetch=lambda game: _payload())
                self.assertEqual(result["status"], "ok")
                t2 = datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc)
                corrected = _payload(
                    home_players=[_played_player(
                        "p1", points=12, fgm=5, fga=8, fg3m=1, fg3a=3,
                        ftm=1, fta=2)])
                result2 = fc.catch_up_finals(
                    db, games, t2, fetch=lambda game: corrected)
                self.assertEqual(result2["status"], "ok")
                self.assertEqual(result2["corrections"], 1)
                old_rows = revision_store.appearance_rows_at(
                    db, t1.isoformat(), player="p1")
                new_rows = revision_store.appearance_rows_at(
                    db, t2.isoformat(), player="p1")
                self.assertEqual(old_rows[0]["pts"], 10)
                self.assertEqual(new_rows[0]["pts"], 12)
                revisions = db.execute(
                    """SELECT known_from,known_until FROM appearance_revisions
                       WHERE game='g1' AND player='p1'""").fetchall()
                self.assertTrue(revisions)
                self.assertIn((t1.isoformat(), t2.isoformat()), revisions)
                current = json.loads(gzip.decompress(db.execute(
                    "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
                ).fetchone()[0]))
                self.assertEqual(current["pts"], 12)
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertNotEqual(cov["final_revision"], None)
            finally:
                db.close()

    def test_missing_box_and_optional_unverified_discipline_are_separate(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "evidence.db")
            try:
                games = [_schedule_game()]
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                bad_stats = _stats()
                del bad_stats["points"]
                missing_box = _payload(
                    home_players=[{"personId": "p1", "played": "1",
                                   "statistics": bad_stats}],
                    away_players=[_dnp_player("p2")])
                result = fc.catch_up_finals(
                    db, games, now, fetch=lambda game: missing_box)
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["missing"][0]["reason"],
                                 "missing_box_counts")
                cov = fc.load_coverage(db, "g1")
                self.assertNotEqual(cov["coverage_status"], "complete")
                self.assertEqual(fc.load_backlog(db, "g1")["state"], "pending")
                # Valid box + unverified discipline: core coverage is complete
                # and the discipline gap is recorded separately as optional.
                fixed = fc.catch_up_finals(
                    db, games, now + timedelta(minutes=5),
                    fetch=lambda game: _payload())
                self.assertEqual(fixed["status"], "ok")
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["box_complete"], 1)
                self.assertEqual(cov["discipline_status"], "unverified")
                self.assertIn("discipline:unverified",
                              json.loads(cov["optional_gaps"]))
                self.assertEqual(cov["period_status"], "missing")
                self.assertIn("period:missing",
                              json.loads(cov["optional_gaps"]))
                audit = fc.audit(db)
                self.assertGreaterEqual(
                    audit["optionalGapCounts"].get("discipline:unverified", 0), 1)
            finally:
                db.close()

    def test_verified_dnp_versus_absent_row_never_inferred(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "dnp.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                games = [_schedule_game()]
                payload = _payload(
                    away_players=[_dnp_player("p2", "Injury/Illness")])
                result = fc.catch_up_finals(
                    db, games, now, fetch=lambda game: payload)
                self.assertEqual(result["status"], "ok")
                players = {p["player"]: p
                           for p in fc.audit(db, game="g1")["players"]}
                self.assertEqual(players["p2"]["status_canonical"], "dnp")
                self.assertEqual(players["p2"]["status_documented"], 1)
                self.assertEqual(players["p2"]["result_state"], "verified_dnp")
                self.assertEqual(players["p2"]["box_complete"], 0)
                # An absent row is not in requiredPlayers unless previously
                # known; when known, omission fails the payload rather than
                # creating a DNP.
                _seed_appearance(db, game="g2", player="p9",
                                 known="2026-12-02T11:00:00+00:00")
                absent_game = [_schedule_game("g2")]
                absent_payload = _payload(
                    "g2", away_players=[_dnp_player("p2")])
                result2 = fc.catch_up_finals(
                    db, absent_game, now, fetch=lambda game: absent_payload)
                self.assertEqual(result2["status"], "partial")
                self.assertEqual(result2["missing"][0]["reason"],
                                 "incomplete_status_roster")
                detail = fc.audit(db, game="g2")
                p9 = next(p for p in detail["players"] if p["player"] == "p9")
                self.assertNotEqual(p9["status_canonical"], "dnp")
                self.assertNotEqual(p9["result_state"], "verified_dnp")
            finally:
                db.close()

    def test_postponed_detection_and_rescheduled_final_catch_up(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "postponed.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                postponed = _schedule_game(
                    "post", "2026-12-01", status=1, postponed=True)
                calls = []
                result = fc.catch_up_finals(
                    db, [postponed], now,
                    fetch=lambda game: calls.append(game["id"]))
                self.assertEqual(calls, [])
                self.assertEqual(result["status"], "not_needed")
                self.assertEqual(result["backlog"]["postponed"], 1)
                cov = fc.load_coverage(db, "post")
                self.assertEqual(cov["coverage_status"], "postponed")
                self.assertEqual(cov["final_status"], "postponed")
                # Rescheduled into the future: not due yet.
                future = _schedule_game(
                    "post", "2026-12-10", status=1)
                fc.catch_up_finals(db, [future], now)
                self.assertEqual(fc.load_coverage(db, "post")["coverage_status"],
                                 "scheduled")
                # Now completed: promoted to pending and caught up.
                final = _schedule_game("post", "2026-12-10", status=3)
                later = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
                caught = fc.catch_up_finals(
                    db, [final], later,
                    fetch=lambda game: _payload("post"))
                self.assertEqual(caught["status"], "ok")
                self.assertEqual(fc.load_coverage(db, "post")["coverage_status"],
                                 "complete")
            finally:
                db.close()

    def test_schedule_change_marks_stale_and_reverification_updates_identity(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "changed.db")
            try:
                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                first = _schedule_game("g1", "2026-12-01")
                fc.catch_up_finals(
                    db, [first], t1, fetch=lambda game: _payload())
                self.assertEqual(fc.load_coverage(db, "g1")["coverage_status"],
                                 "complete")
                t2 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
                moved = _schedule_game("g1", "2026-12-02")
                # Offline sync identifies the changed schedule identity.
                offline = fc.catch_up_finals(
                    db, [moved], t2, offline=True)
                self.assertEqual(offline["backlog"]["pending"], 1)
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "stale")
                self.assertEqual(cov["stale"], 1)
                self.assertEqual(cov["stale_reason"], "schedule_date_changed")
                fetched = []
                result = fc.catch_up_finals(
                    db, [moved], t2,
                    fetch=lambda game: (fetched.append(game["date"]),
                                        _payload("g1"))[1])
                self.assertEqual(result["status"], "ok")
                self.assertEqual(fetched, ["2026-12-02"])
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["stale"], 0)
                current = json.loads(gzip.decompress(db.execute(
                    "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
                ).fetchone()[0]))
                self.assertEqual(current["date"], "2026-12-02")
                self.assertTrue(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions WHERE game='g1'"
                ).fetchone()[0] >= 1)
            finally:
                db.close()


class FinalCoverageArchiveAndFailureTest(unittest.TestCase):
    def test_final_writer_reconciles_at_observation_time_not_later_current(self):
        quarter = [
            {"seconds": 450.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
            {"seconds": 450.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
            {"seconds": 450.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
            {"seconds": 450.0, "attempts": [5, 3, 2], "makes": [3, 1, 1]},
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
        ]
        counts = {stat: [0, 0, 0, 0, 0] for stat in periods.PERIOD_COUNTS}
        counts["oreb"][3] = 1
        counts["dreb"][3] = 2
        counts["ast"][3] = 2
        counts["stl"][3] = 1
        counts["tov"][3] = 1
        evidence = {
            "featureVersion": periods.PERIOD_FEATURE_VERSION,
            "source": periods.PERIOD_SOURCE,
            "quarter": {"status": "verified"},
            "periodCounts": {"status": "verified",
                             "stats": list(periods.PERIOD_COUNTS)},
        }
        closing = {
            "featureVersion": closing_model.CLOSING_FEATURE_VERSION,
            "reconciled": True, "minutes": 5.0, "fg2m": 1, "fg2a": 2,
            "fg3m": 1, "fg3a": 1, "ftm": 0, "fta": 0, "fga": 3, "pts": 5,
        }
        t1 = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 2, 6, 0, tzinfo=timezone.utc)
        t3 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "final-writer.db")
            try:
                rich = {
                    "game": "g1", "player": "p1", "date": "2026-12-01",
                    "team": "teamA", "opponent": "teamB", "min": 30.0,
                    "starter": True, "status": "played", "pts": 10,
                    "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 3, "ftm": 1,
                    "fta": 2, "oreb": 1, "dreb": 2, "ast": 2, "stl": 1,
                    "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
                    "disciplineVerified": True, "quarter": quarter,
                    "periodCounts": counts, "periodEvidence": evidence,
                    "closing": closing,
                }
                service._save_appearances(db, [rich], t1.isoformat())
                later = dict(rich, starter=False, disciplineVerified=False)
                for key in ("quarter", "periodCounts", "periodEvidence",
                            "closing"):
                    later.pop(key, None)
                # Later current row deliberately lacks richer fields and has
                # different starter/discipline flags.
                service._save_appearances(
                    db, [later], t3.isoformat(), merge_periods=False)
                db.commit()
                captured = []

                def capture(rows, issued):
                    captured.extend(copy.deepcopy(rows))

                result = fc.apply_official_final(
                    db, _schedule_game("g1", "2026-12-01"), _payload(), t2,
                    writer=capture)
                self.assertTrue(result["needsWrite"])
                merged = next(row for row in captured
                              if str(row["player"]) == "p1")
                # Reconciles against the verified T1 predecessor observable at
                # T2, not the later less-rich current T3 row.
                self.assertIn("quarter", merged)
                self.assertIn("closing", merged)
                self.assertIs(merged.get("disciplineVerified"), True)
                self.assertIs(merged.get("starter"), True)
                self.assertTrue(merged["periodEvidence"]["quarter"]["preserved"])
                report = result["reconciliation"]["p1"]
                self.assertEqual(report["provenanceStatus"],
                                 revision_store.PROVENANCE_VERIFIED)
                self.assertEqual(report["oldProvenance"]["knownFrom"],
                                 t1.isoformat())
                self.assertFalse(report["oldProvenance"]["current"])

                # A first earlier observation (no predecessor at T2) does not
                # inherit any richer fields from the later current T3 row.
                db2 = service.connect(Path(tmp) / "final-first.db")
                try:
                    service._save_appearances(db2, [rich], t3.isoformat())
                    db2.commit()
                    captured2 = []

                    def capture2(rows, issued):
                        captured2.extend(copy.deepcopy(rows))

                    result2 = fc.apply_official_final(
                        db2, _schedule_game("g1", "2026-12-01"), _payload(),
                        t2, writer=capture2)
                    merged2 = next(row for row in captured2
                                   if str(row["player"]) == "p1")
                    self.assertEqual(result2["reconciliation"]["p1"]
                                     ["provenanceStatus"],
                                     revision_store.PROVENANCE_UNAVAILABLE)
                    for absent in ("quarter", "periodCounts",
                                   "periodEvidence", "closing"):
                        self.assertNotIn(absent, merged2)
                    self.assertIs(merged2.get("disciplineVerified"), False)
                finally:
                    db2.close()
            finally:
                db.close()

    def test_archive_richer_pbp_preserved_when_compatible_and_invalidated_on_conflict(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game_id = "0022600001"
            _write_archive(archive, 2027, game_id, "2026-12-01")
            now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
            db = service.connect(tmp / "archive.db")
            try:
                reports, states = service._import_archive(
                    db, (2027,), now, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                cov = fc.load_coverage(db, game_id)
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["final_source"], "archive")
                row = json.loads(gzip.decompress(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game_id,)).fetchone()[0]))
                self.assertIn("quarter", row)
                self.assertIn("periodCounts", row)
                self.assertIn("closing", row)
                self.assertTrue(row["disciplineVerified"])
                # Box-only official final with compatible totals preserves all
                # richer archive groups.
                compatible = _archive_payload(game_id)
                scheduled = _schedule_game(
                    game_id, "2026-12-01", home="1", away="2")
                fc.mark_stale(db, game_id, now=now + timedelta(minutes=5))
                result = fc.catch_up_finals(
                    db, [scheduled], now + timedelta(minutes=6),
                    fetch=lambda game: compatible)
                self.assertEqual(result["status"], "ok")
                current = json.loads(gzip.decompress(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game_id,)).fetchone()[0]))
                self.assertIn("quarter", current)
                self.assertIn("periodCounts", current)
                self.assertIn("closing", current)
                self.assertTrue(current["disciplineVerified"])
                summary = json.loads(fc.load_coverage(db, game_id)["evidence_summary"])
                preserved = summary["reconciliation"]["p1"]["preserved"]
                self.assertIn("quarter", preserved)
                self.assertIn("closing", preserved)
                self.assertIn("discipline", preserved)
                # Authoritative conflicting totals drop period/closing groups
                # only when they contradict the new box line.
                fc.mark_stale(db, game_id, now=now + timedelta(minutes=10))
                conflict = _archive_payload(game_id, changed=True)
                result2 = fc.catch_up_finals(
                    db, [scheduled], now + timedelta(minutes=11),
                    fetch=lambda game: conflict)
                self.assertEqual(result2["status"], "ok")
                conflicted = json.loads(gzip.decompress(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game_id,)).fetchone()[0]))
                self.assertEqual(conflicted["pts"], 4)
                self.assertNotIn("quarter", conflicted)
                self.assertNotIn("periodCounts", conflicted)
                self.assertNotIn("closing", conflicted)
                self.assertTrue(conflicted["disciplineVerified"])
                summary2 = json.loads(fc.load_coverage(db, game_id)["evidence_summary"])
                invalidated = summary2["reconciliation"]["p1"]["invalidated"]
                self.assertIn("quarter", invalidated)
                self.assertIn("periodCounts", invalidated)
                self.assertIn("closing", invalidated)
                self.assertEqual(fc.load_coverage(db, game_id)["coverage_status"],
                                 "complete")
                old_rows = revision_store.appearance_rows_at(
                    db, (now + timedelta(minutes=9)).isoformat(), player="p1")
                self.assertIn("closing", old_rows[0])
                older = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions WHERE game=?",
                    (game_id,)).fetchone()[0]
                self.assertGreaterEqual(older, 2)
            finally:
                db.close()

    def test_archive_box_only_partition_preserves_richer_period_and_closing(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game_id = "0022600001"
            _write_archive(archive, 2027, game_id, "2026-12-01")
            now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
            db = service.connect(tmp / "box-only.db")
            try:
                _, states = service._import_archive(
                    db, (2027,), now, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                before = json.loads(gzip.decompress(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game_id,)).fetchone()[0]))
                self.assertIn("quarter", before)
                self.assertIn("closing", before)
                (archive / "fantasy-game_events-2027.parquet").unlink()
                (archive / "fantasy-game_rotations-2027.parquet").unlink()
                _, states = service._import_archive(
                    db, (2027,), now + timedelta(minutes=5), archive,
                    False, set())
                self.assertEqual(states[0]["status"], "ok")
                after = json.loads(gzip.decompress(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game_id,)).fetchone()[0]))
                self.assertIn("quarter", after)
                self.assertIn("periodCounts", after)
                self.assertIn("closing", after)
                self.assertTrue(after["disciplineVerified"])
                cov = fc.load_coverage(db, game_id)
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertIn(cov["period_status"], {"verified", "partial"})
                self.assertIn(cov["closing_status"], {"verified", "partial"})
            finally:
                db.close()

    def test_failure_after_stage_wrote_rolls_back_and_retry_succeeds(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "rollback.db")
            try:
                _seed_appearance(db, known="2026-12-02T10:00:00+00:00")
                games = [_schedule_game()]
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                original_observe = fc._upsert_observation
                attempts = {"count": 0}

                def flaky_observe(*args, **kwargs):
                    attempts["count"] += 1
                    if attempts["count"] == 1:
                        raise RuntimeError("stage2 boom")
                    return original_observe(*args, **kwargs)

                with mock.patch.object(fc, "_upsert_observation",
                                       side_effect=flaky_observe):
                    result = fc.catch_up_finals(
                        db, games, now, fetch=lambda game: _payload())
                self.assertEqual(result["status"], "partial")
                self.assertIn("stage2 boom", result["missing"][0]["error"])
                # Appearance stage writes were rolled back to prior good data.
                stored = db.execute(
                    "SELECT player, body FROM appearances WHERE game='g1'"
                ).fetchall()
                self.assertEqual([row[0] for row in stored], ["p1"])
                self.assertEqual(json.loads(gzip.decompress(stored[0][1]))["pts"], 10)
                observation = fc.load_observation(db, "nba_final:g1")
                self.assertEqual(observation["status"], "failed")
                self.assertIn("stage2 boom", observation["error"])
                backlog = fc.load_backlog(db, "g1")
                self.assertEqual(backlog["state"], "pending")
                self.assertEqual(backlog["attempts"], 1)
                # Drop the injected failure and retry idempotently.
                retry = fc.catch_up_finals(
                    db, games, now, fetch=lambda game: _payload())
                self.assertEqual(retry["status"], "ok")
                self.assertEqual(retry["backlog"]["pending"], 0)
                self.assertEqual(fc.load_coverage(db, "g1")["coverage_status"],
                                 "complete")
                observation = fc.load_observation(db, "nba_final:g1")
                self.assertEqual(observation["status"], "ok")
                self.assertEqual(observation["attempts"], 2)
                expected_rows = (
                    len(_payload()["game"]["homeTeam"]["players"])
                    + len(_payload()["game"]["awayTeam"]["players"]))
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances WHERE game='g1'"
                ).fetchone()[0], expected_rows)
            finally:
                db.close()

    def test_archive_failure_after_stage_rolls_back_and_retry_recovers(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game_id = "0022600001"
            _write_archive(archive, 2027, game_id, "2026-12-01")
            now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
            db = service.connect(tmp / "archive-rollback.db")
            try:
                with mock.patch.object(service, "_save_closing_evidence",
                                       side_effect=ValueError("boom stage")):
                    _, states = service._import_archive(
                        db, (2027,), now, archive, False, set())
                self.assertEqual(states[0]["status"], "unavailable")
                self.assertIn("boom stage", states[0]["error"])
                for table in ("appearances", "appearance_revisions",
                              "appearance_coverage", "team_games",
                              "closing_evidence", "final_game_coverage",
                              "final_player_coverage"):
                    self.assertEqual(db.execute(
                        f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0,
                        table)
                self.assertIsNone(service._get(db, "archive:2027"))
                observation = fc.load_observation(db, "archive:2027")
                self.assertEqual(observation["status"], "failed")
                self.assertIn("boom stage", observation["error"])
                self.assertFalse(fc.archive_source_settled(db, 2027))
                _, states = service._import_archive(
                    db, (2027,), now + timedelta(minutes=5), archive,
                    False, set())
                self.assertEqual(states[0]["status"], "ok")
                observation = fc.load_observation(db, "archive:2027")
                self.assertEqual(observation["status"], "ok")
                self.assertEqual(observation["attempts"], 2)
                self.assertEqual(fc.load_coverage(db, game_id)["coverage_status"],
                                 "complete")
            finally:
                db.close()

    def test_partial_success_batch_and_partial_archive_partition(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "partial.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                games = [_schedule_game("g1"), _schedule_game("g2")]
                payloads = {
                    "g1": _payload("g1"),
                    "g2": _payload("g2", away_players=[]),
                }
                result = fc.catch_up_finals(
                    db, games, now, fetch=lambda game: payloads[game["id"]])
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["games"], 1)
                self.assertEqual(result["pendingAfter"], 1)
                self.assertEqual(fc.load_coverage(db, "g1")["coverage_status"],
                                 "complete")
                self.assertEqual(fc.load_observation(db, "nba_final:g1")["status"],
                                 "ok")
                self.assertEqual(fc.load_observation(db, "nba_final:g2")["status"],
                                 "failed")
                payloads["g2"] = _payload("g2")
                retry = fc.catch_up_finals(
                    db, games, now + timedelta(minutes=1),
                    fetch=lambda game: payloads[game["id"]])
                self.assertEqual(retry["status"], "ok")
                self.assertEqual(retry["pendingAfter"], 0)
                self.assertEqual(fc.load_observation(db, "nba_final:g2")["status"],
                                 "ok")
                # Archive partial success when a required partition is missing.
                archive = tmp / "partial-archive"
                _write_archive(archive, 2027, "0022600002", "2026-12-01",
                               team_logs=False)
                _, states = service._import_archive(
                    db, (2027,), now + timedelta(minutes=2), archive,
                    False, set())
                self.assertEqual(states[0]["status"], "partial")
                self.assertIn("team_game_logs",
                              states[0]["finalCoverage"]["missingPartitions"])
                obs = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs["status"], "partial")
                self.assertIn("team_game_logs",
                              json.loads(obs["missing_partitions"]))
                self.assertFalse(fc.archive_source_settled(db, 2027))

                # Missing box counts reject the archive unit before writes.
                bad_archive = tmp / "bad-archive"
                _write_archive(bad_archive, 2027, "0022600003", "2026-12-01")
                _write_archive(bad_archive, 2026, "0022500001", "2026-01-01")
                (bad_archive / "fantasy-player_game_logs-2027.parquet").unlink()
                rows = [{
                    "game": "0022600003", "player": "p1",
                    "date": "2026-12-01", "team": "1", "opponent": "2",
                    "min": 30.0, "status": "played", "statusSource": "player_game_logs",
                }]
                with self.assertRaises(fc.FinalCoverageError):
                    fc.validate_archive_rows(rows)
            finally:
                db.close()

    def test_final_coverage_audit_cli_and_mark_stale(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.db"
            db = service.connect(path)
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                games = [_schedule_game("g1")]
                fc.catch_up_finals(db, games, now,
                                   fetch=lambda game: _payload())
                db.commit()
            finally:
                db.close()
            cli_main = __import__("fantasy_projections.__main__",
                                  fromlist=["cli"])
            import sys
            with mock.patch.object(sys, "argv", [
                    "fantasy_projections", "--db", str(path),
                    "final-coverage-audit"]):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    cli_main.cli()
                audit = json.loads(buffer.getvalue())
            self.assertEqual(audit["coverage"]["complete"], 1)
            self.assertEqual(audit["backlog"]["pending"], 0)
            self.assertEqual(audit["observations"]["total"], 1)
            db = service.connect(path)
            try:
                stale = service.mark_final_coverage_stale(
                    db, ["g1"], reason="manual_recheck",
                    now="2026-12-02T13:00:00+00:00")
                self.assertEqual(stale, ["g1"])
                self.assertEqual(fc.load_coverage(db, "g1")["coverage_status"],
                                 "stale")
            finally:
                db.close()


class ControlledRefreshCatchUpTest(unittest.TestCase):
    def test_controlled_official_shape_catch_up_through_explicit_refresh(self):
        from . import calibration
        from . import test_replay_origin as origin
        from .test_replay_origin import build_refresh_fixture, STANDARD_WEIGHTS
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.db")
            try:
                fixture = build_refresh_fixture(db)
                raw_schedule = service._get(db, "schedule")[0]
                requests = []
                official = _payload(
                    "0022600901", home_team="1610612743",
                    away_team="1610612747",
                    home_players=[_played_player("12345", minutes="PT30M")],
                    away_players=[_dnp_player("99999", "Coach's Decision")])

                def fake_http_json(url):
                    requests.append(url)
                    if url.endswith("scheduleLeagueV2_1.json"):
                        return raw_schedule
                    if url.endswith("boxscore_0022600901.json"):
                        return official
                    raise AssertionError(f"unexpected URL {url}")

                fitted = {
                    "through": fixture["coverage"],
                    "modelVersion": service.VERSION,
                    "matchupEnabled": False, "historicalWeight": 0.0,
                    "cdf": None, "countStats": [], "boxScoreCountStats": [],
                }
                issued = service.ts(fixture["issued"])
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(fixture["settings"], fixture["rosters"],
                                      fixture["directory"], "owner1")), \
                        mock.patch.object(
                            sources, "http_json",
                            side_effect=fake_http_json), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={"12345": "Test Player",
                                          "99999": "Other Player"}), \
                        mock.patch.object(
                            sources, "build_identity",
                            return_value=(fixture["people"],
                                          fixture["bySleeper"])), \
                        mock.patch.object(
                            sources, "latest_injuries",
                            return_value=(issued, {}, set())), \
                        mock.patch.object(calibration, "fit_release",
                                          return_value=fitted):
                    result = service.refresh(
                        db, "L", "tester", roster="7", now=issued,
                        archive_dir=tmp / "empty-archive")
                row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (fixture["issued"],)).fetchone()
                self.assertIsNotNone(row)
                snapshot = service.unpack(row[0])
                recent = snapshot["sources"]["recentFinals"]
                self.assertEqual(recent["status"], "ok")
                self.assertEqual(recent["games"], 1)
                self.assertEqual(recent["backlog"]["pending"], 0)
                self.assertTrue(any(url.endswith("/boxscore_0022600901.json")
                                    for url in requests))
                cov = fc.load_coverage(db, "0022600901")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["final_source"], "nba_final_box")
                self.assertEqual(cov["verified_final"], 1)
                # Second refresh at a later origin re-validates the complete
                # final (bounded recheck) and remains idempotent.
                later = issued + timedelta(hours=1)
                before_revisions = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(fixture["settings"], fixture["rosters"],
                                      fixture["directory"], "owner1")), \
                        mock.patch.object(
                            sources, "http_json",
                            side_effect=fake_http_json), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={"12345": "Test Player",
                                          "99999": "Other Player"}), \
                        mock.patch.object(
                            sources, "build_identity",
                            return_value=(fixture["people"],
                                          fixture["bySleeper"])), \
                        mock.patch.object(
                            sources, "latest_injuries",
                            return_value=(later, {}, set())), \
                        mock.patch.object(calibration, "fit_release",
                                          return_value=fitted):
                    service.refresh(
                        db, "L", "tester", roster="7", now=later,
                        archive_dir=tmp / "empty-archive")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    before_revisions)
            finally:
                db.close()


class FinalCoverageHistoryTest(unittest.TestCase):
    def _played_p2(self, **overrides):
        stats = dict(points=5, fgm=2, fga=4, fg3m=1, fg3a=2, ftm=0, fta=0,
                     oreb=1, dreb=2, ast=1, stl=0, blk=0, tov=1, pf=1,
                     minutes="PT20M")
        stats.update(overrides)
        return _played_player("p2", **stats)

    def test_identical_refetch_preserves_completion_and_correction_intervals(self):
        from . import final_resolution
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "history.db")
            try:
                _seed_appearance(db, known="2026-12-02T10:00:00+00:00")
                games = [_schedule_game()]
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                first = fc.catch_up_finals(
                    db, games, t2, fetch=lambda game: _payload())
                self.assertEqual(first["status"], "ok")
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["final_known_from"], t2.isoformat())
                revision = cov["final_revision"]
                self.assertEqual(
                    len(fc.coverage_history(db, game="g1")["game"]), 1)
                p1_revs = fc.coverage_history(db, game="g1", player="p1")["player"]
                p2_revs = fc.coverage_history(db, game="g1", player="p2")["player"]
                self.assertEqual(len(p1_revs), 1)
                self.assertEqual(len(p2_revs), 1)
                self.assertEqual(p1_revs[0]["available_from"], t2.isoformat())
                self.assertIsNone(p1_revs[0]["available_until"])
                self.assertEqual(p1_revs[0]["legacy"], 0)
                self.assertEqual(p1_revs[0]["availability_known"], 1)
                self.assertEqual(p1_revs[0]["change_reason"], "official_final")
                self.assertEqual(p1_revs[0]["source"], "nba_final_box")
                self.assertEqual(
                    p1_revs[0]["source_revision"], revision)
                self.assertTrue(p1_revs[0]["payload_hash"])

                before = final_resolution.final_completion_at(
                    db, "g1", "p1", "2026-12-01T12:00:00+00:00")
                self.assertTrue(before["blocksScoring"])
                self.assertEqual(before["reason"], "verified_completion_not_yet_observed")
                self.assertEqual(before["finalKnownFrom"], t2.isoformat())
                dec3 = final_resolution.final_completion_at(
                    db, "g1", "p1", "2026-12-03T12:00:00+00:00")
                self.assertFalse(dec3["blocksScoring"])
                self.assertTrue(dec3["verifiedFinal"])
                self.assertEqual(dec3["finalKnownFrom"], t2.isoformat())

                t4 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                again = fc.catch_up_finals(
                    db, games, t4, fetch=lambda game: _payload())
                self.assertEqual(again["status"], "ok")
                self.assertEqual(again["rechecked"], 1)
                self.assertEqual(again["corrections"], 0)
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["final_known_from"], t2.isoformat())
                self.assertEqual(cov["final_revision"], revision)
                self.assertEqual(cov["final_observed_at"], t4.isoformat())
                self.assertEqual(cov["last_success_at"], t4.isoformat())
                self.assertEqual(cov["attempts"], 2)
                obs = fc.load_observation(db, "nba_final:g1")
                self.assertEqual(obs["known_from"], t2.isoformat())
                self.assertEqual(obs["observed_at"], t4.isoformat())
                self.assertEqual(obs["attempts"], 2)
                self.assertEqual(
                    len(fc.coverage_history(db, game="g1")["game"]), 1)
                self.assertEqual(
                    len(fc.coverage_history(db, game="g1", player="p1")["player"]),
                    1)
                self.assertEqual(
                    len(fc.coverage_history(db, game="g1", player="p2")["player"]),
                    1)
                dec3_after = final_resolution.final_completion_at(
                    db, "g1", "p1", "2026-12-03T12:00:00+00:00")
                self.assertFalse(dec3_after["blocksScoring"])
                self.assertEqual(dec3_after["finalKnownFrom"], t2.isoformat())
                self.assertEqual(
                    dec3_after["stateRevision"], dec3["stateRevision"])

                t5 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
                corrected = _payload(
                    "g1",
                    home_players=[_dnp_player("p1", "Coach's Decision")],
                    away_players=[self._played_p2()])
                change = fc.catch_up_finals(
                    db, games, t5, fetch=lambda game: corrected)
                self.assertEqual(change["status"], "ok")
                self.assertEqual(change["corrections"], 1)
                cov = fc.load_coverage(db, "g1")
                self.assertEqual(cov["final_known_from"], t5.isoformat())
                self.assertNotEqual(cov["final_revision"], revision)
                self.assertEqual(cov["final_source"], "nba_final_box")
                revisions = fc.coverage_history(db, game="g1")["game"]
                self.assertEqual(len(revisions), 2)
                self.assertEqual(revisions[0]["available_from"], t2.isoformat())
                self.assertEqual(revisions[0]["available_until"], t5.isoformat())
                self.assertEqual(revisions[1]["available_from"], t5.isoformat())
                self.assertIsNone(revisions[1]["available_until"])
                self.assertIn("material_correction",
                              revisions[1]["change_reason"])
                self.assertIn("playerManifest",
                              revisions[1]["change_details"]["changedFields"])
                self.assertEqual(revisions[1]["source_revision"],
                                 cov["final_revision"])
                self.assertEqual(revisions[1]["payload_hash"],
                                 cov["final_payload_hash"])
                p1_revs = fc.coverage_history(db, game="g1", player="p1")["player"]
                p2_revs = fc.coverage_history(db, game="g1", player="p2")["player"]
                self.assertEqual(len(p1_revs), 2)
                self.assertEqual(len(p2_revs), 2)
                self.assertEqual(p1_revs[0]["status_canonical"], "played")
                self.assertEqual(p1_revs[0]["available_until"], t5.isoformat())
                self.assertEqual(p1_revs[1]["status_canonical"], "dnp")
                self.assertEqual(p1_revs[1]["result_state"], "verified_dnp")
                self.assertEqual(p2_revs[0]["status_canonical"], "dnp")
                self.assertEqual(p2_revs[1]["status_canonical"], "played")

                for cutoff, expected_status in (
                        ("2026-12-03T12:00:00+00:00", "played"),
                        ("2026-12-06T12:00:00+00:00", "dnp")):
                    resolved = fc.resolve_at(db, "g1", "p1", cutoff)
                    self.assertTrue(resolved["verifiedFinal"])
                    self.assertFalse(resolved["blocksScoring"])
                    self.assertEqual(
                        resolved["playerCoverage"]["status"], expected_status)
                self.assertEqual(
                    fc.resolve_at(db, "g1", "p1",
                                  "2026-12-03T12:00:00+00:00")["finalKnownFrom"],
                    t2.isoformat())
                self.assertEqual(
                    fc.resolve_at(db, "g1", "p1",
                                  "2026-12-06T12:00:00+00:00")["finalKnownFrom"],
                    t5.isoformat())
                self.assertNotEqual(
                    fc.resolve_at(db, "g1", "p1",
                                  "2026-12-03T12:00:00+00:00")["stateRevision"],
                    fc.resolve_at(db, "g1", "p1",
                                  "2026-12-06T12:00:00+00:00")["stateRevision"])
            finally:
                db.close()

    def test_player_only_correction_preserves_unchanged_player_revision(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "player-only.db")
            try:
                _seed_appearance(
                    db, game="g2", player="p1", day="2026-12-01",
                    team="teamA", opponent="teamB",
                    known="2026-12-02T10:00:00+00:00")
                games = [_schedule_game("g2", "2026-12-01",
                                        home="teamA", away="teamB")]
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                fc.catch_up_finals(db, games, t2, fetch=lambda game: _payload("g2"))
                p1_before = fc.coverage_history(
                    db, game="g2", player="p1")["player"]
                self.assertEqual(len(p1_before), 1)
                t5 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
                updated = _payload(
                    "g2", home_players=[_played_player("p1")],
                    away_players=[self._played_p2()])
                result = fc.catch_up_finals(
                    db, games, t5, fetch=lambda game: updated)
                self.assertEqual(result["corrections"], 1)
                p1_after = fc.coverage_history(
                    db, game="g2", player="p1")["player"]
                p2_after = fc.coverage_history(
                    db, game="g2", player="p2")["player"]
                self.assertEqual(len(p1_after), 1)
                self.assertEqual(p1_after[0]["available_from"], t2.isoformat())
                self.assertIsNone(p1_after[0]["available_until"])
                self.assertEqual(p1_after[0]["state_revision"],
                                 p1_before[0]["state_revision"])
                self.assertEqual(len(p2_after), 2)
                self.assertEqual(p2_after[0]["status_canonical"], "dnp")
                self.assertEqual(p2_after[1]["status_canonical"], "played")
                self.assertEqual(p2_after[1]["available_from"], t5.isoformat())
                game_revs = fc.coverage_history(db, game="g2")["game"]
                self.assertEqual(len(game_revs), 2)
                self.assertIn("playerManifest",
                              game_revs[1]["change_details"]["changedFields"])
                self.assertEqual(
                    fc.resolve_at(db, "g2", "p2",
                                  "2026-12-03T12:00:00+00:00")
                    ["playerCoverage"]["status"], "dnp")
                self.assertEqual(
                    fc.resolve_at(db, "g2", "p2",
                                  "2026-12-06T12:00:00+00:00")
                    ["playerCoverage"]["status"], "played")
            finally:
                db.close()

    def test_partial_player_coverage_blocks_missing_player_without_zero_grade(self):
        from . import history_window
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "partial.db")
            try:
                game_id = "g_part"
                _seed_appearance(
                    db, game=game_id, player="p1", day="2026-12-01",
                    team="1", opponent="2",
                    known="2026-12-02T10:00:00+00:00", pts=2)
                service._save_appearances(db, [{
                    "game": game_id, "player": "p2", "date": "2026-12-01",
                    "team": "2", "opponent": "1", "min": 0,
                    "status": "unknown", "statusSource": "player_game_logs",
                }], "2026-12-02T10:00:00+00:00")
                archive_row = {
                    "game": game_id, "player": "p1", "date": "2026-12-01",
                    "team": "1", "opponent": "2", "min": 30.0,
                    "status": "played", "statusSource": "player_game_logs",
                    "statusRaw": "played", "pts": 2, "fgm": 1, "fga": 1,
                    "fg3m": 0, "fg3a": 0, "ftm": 0, "fta": 0, "oreb": 1,
                    "dreb": 0, "ast": 0, "stl": 0, "blk": 0, "tov": 0,
                    "pf": 0,
                }
                fc.validate_archive_rows([archive_row])
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                fc.record_archive_success(
                    db, season=2027, rows=[archive_row], team_rows=[],
                    closing_evidence=[], now=t2,
                    available_partitions=["player_game_logs",
                                          "team_game_logs"],
                    required_partitions=["player_game_logs",
                                         "team_game_logs"],
                    missing_partitions=[])
                cov = fc.load_coverage(db, game_id)
                self.assertEqual(cov["coverage_status"], "incomplete")
                self.assertEqual(cov["verified_final"], 1)
                self.assertEqual(json.loads(cov["required_players"]),
                                 ["p1", "p2"])
                self.assertEqual(json.loads(cov["available_players"]), ["p1"])
                self.assertEqual(json.loads(cov["missing_players"]), ["p2"])
                players = {
                    rev["player"]: rev
                    for rev in fc.coverage_history(db, game=game_id)["player"]}
                self.assertEqual(players["p1"]["available"], 1)
                self.assertEqual(players["p1"]["status_canonical"], "played")
                self.assertEqual(players["p2"]["available"], 0)
                self.assertEqual(players["p2"]["result_state"],
                                 "unknown_incomplete")
                cutoff = "2026-12-03T12:00:00+00:00"
                p1_completion = fc.resolve_at(db, game_id, "p1", cutoff)
                self.assertFalse(p1_completion["blocksScoring"])
                self.assertTrue(p1_completion["playerCoverage"]["available"])
                p2_completion = fc.resolve_at(db, game_id, "p2", cutoff)
                self.assertTrue(p2_completion["blocksScoring"])
                self.assertEqual(p2_completion["completionReason"],
                                 "verified_final_missing_player_status")
                self.assertFalse(p2_completion["playerCoverage"]["available"])

                row2 = revision_store.appearance_rows_at(
                    db, cutoff, player="p2")[0]
                resolution = history_window.resolve_history_window(
                    [row2], n=10, window="teamGames",
                    weights={"pts": 1.0}, cutoff_date="2026-12-03",
                    as_of=cutoff,
                    team_game_rows=[{"game": game_id,
                                     "date": "2026-12-01", "team": "2"}],
                    db=db, player_id="p2")
                entry = resolution["games"][0]
                self.assertNotEqual(entry["outcome"], "played")
                self.assertIsNone(entry["minutes"])
                self.assertIsNone(entry["fpts"])
                self.assertIn("PLAYER_COVERAGE_UNAVAILABLE",
                              entry["coverageGaps"])
                self.assertTrue(entry["finalCoverage"]["verifiedFinal"])
                self.assertEqual(
                    resolution["finalCoverage"]["states"][game_id]
                    ["stateRevision"],
                    fc.resolve_game_coverage_at(db, game_id, cutoff)
                    ["stateRevision"])
                # The known-good player still scores from its own revision.
                row1 = revision_store.appearance_rows_at(
                    db, cutoff, player="p1")[0]
                p1_resolution = history_window.resolve_history_window(
                    [row1], n=10, window="teamGames",
                    weights={"pts": 1.0}, cutoff_date="2026-12-03",
                    as_of=cutoff,
                    team_game_rows=[{"game": game_id,
                                     "date": "2026-12-01", "team": "1"}],
                    db=db, player_id="p1")
                p1_entry = p1_resolution["games"][0]
                self.assertEqual(p1_entry["outcome"], "played")
                self.assertEqual(p1_entry["fpts"], 2.0)
            finally:
                db.close()

    def test_schedule_states_stale_history_and_canceled_exclusion(self):
        from . import history_window
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "states.db")
            try:
                t1 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
                sched = [
                    _schedule_game("g_cancel", "2026-12-05", status=1,
                                   cancelled=True),
                    _schedule_game("g_post", "2026-12-05", status=1,
                                   postponed=True),
                    _schedule_game("g_unknown", "2026-12-01", status=0),
                ]
                fc.sync_schedule_coverage(db, sched, t1)
                for game_id, expected in (
                        ("g_cancel", "cancelled"),
                        ("g_post", "postponed"),
                        ("g_unknown", "unknown")):
                    cov = fc.load_coverage(db, game_id)
                    self.assertEqual(cov["coverage_status"], expected)
                    revs = fc.coverage_history(db, game=game_id)["game"]
                    self.assertEqual(len(revs), 1)
                    self.assertEqual(revs[0]["available_from"], t1.isoformat())
                    self.assertEqual(revs[0]["verified_final"], 0)
                    self.assertEqual(revs[0]["schedule_state"], expected)
                    resolved = fc.resolve_game_coverage_at(
                        db, game_id, "2026-12-02T12:00:00+00:00")
                    self.assertEqual(resolved["coverageStatus"], expected)
                    self.assertFalse(resolved["verifiedFinal"])

                t3 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
                fc.sync_schedule_coverage(
                    db,
                    [_schedule_game("g_post", "2026-12-10", status=1)],
                    t3)
                post_revs = fc.coverage_history(db, game="g_post")["game"]
                self.assertEqual(len(post_revs), 2)
                self.assertEqual(post_revs[0]["coverage_status"], "postponed")
                self.assertEqual(post_revs[0]["available_until"], t3.isoformat())
                self.assertEqual(post_revs[1]["coverage_status"], "scheduled")
                self.assertEqual(
                    fc.resolve_game_coverage_at(
                        db, "g_post", "2026-12-02T00:00:00+00:00")
                    ["coverageStatus"], "postponed")
                self.assertEqual(
                    fc.resolve_game_coverage_at(
                        db, "g_post", "2026-12-04T00:00:00+00:00")
                    ["coverageStatus"], "scheduled")

                t4 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                fc.catch_up_finals(
                    db,
                    [_schedule_game("g_unknown", "2026-12-01", status=3)],
                    t4, fetch=lambda game: _payload("g_unknown"))
                unknown_revs = fc.coverage_history(db, game="g_unknown")["game"]
                self.assertEqual(len(unknown_revs), 2)
                self.assertEqual(unknown_revs[0]["coverage_status"], "unknown")
                self.assertEqual(unknown_revs[0]["available_until"],
                                 t4.isoformat())
                self.assertEqual(unknown_revs[1]["coverage_status"], "complete")
                self.assertEqual(unknown_revs[1]["verified_final"], 1)
                self.assertEqual(
                    fc.resolve_game_coverage_at(
                        db, "g_unknown", "2026-12-03T12:00:00+00:00")
                    ["verifiedFinal"], False)
                self.assertEqual(
                    fc.resolve_game_coverage_at(
                        db, "g_unknown", "2026-12-05T12:00:00+00:00")
                    ["verifiedFinal"], True)

                fc.catch_up_finals(
                    db, [_schedule_game("g_final")],
                    datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
                    fetch=lambda game: _payload("g_final"))
                fc.mark_stale(
                    db, ["g_final"], reason="manual_recheck",
                    now="2026-12-04T12:00:00+00:00")
                final_revs = fc.coverage_history(db, game="g_final")["game"]
                self.assertEqual(len(final_revs), 2)
                self.assertEqual(final_revs[1]["coverage_status"], "stale")
                self.assertEqual(final_revs[1]["verified_final"], 0)
                self.assertEqual(final_revs[1]["stale_reason"], "manual_recheck")
                self.assertEqual(
                    fc.resolve_game_coverage_at(
                        db, "g_final", "2026-12-03T12:00:00+00:00")
                    ["verifiedFinal"], True)
                stale_view = fc.resolve_game_coverage_at(
                    db, "g_final", "2026-12-05T12:00:00+00:00")
                self.assertFalse(stale_view["verifiedFinal"])
                self.assertEqual(stale_view["coverageStatus"], "stale")
                # Re-verification appends a fresh complete revision while the
                # older complete and stale states remain in history.
                fc.catch_up_finals(
                    db, [_schedule_game("g_final")],
                    datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
                    fetch=lambda game: _payload("g_final"))
                final_revs = fc.coverage_history(db, game="g_final")["game"]
                self.assertEqual(len(final_revs), 3)
                self.assertEqual(final_revs[2]["coverage_status"], "complete")
                self.assertEqual(final_revs[2]["verified_final"], 1)
                self.assertEqual(
                    fc.resolve_game_coverage_at(
                        db, "g_final", "2026-12-04T18:00:00+00:00")
                    ["coverageStatus"], "stale")
                self.assertTrue(
                    fc.resolve_game_coverage_at(
                        db, "g_final", "2026-12-06T12:00:00+00:00")
                    ["verifiedFinal"])

                # History excludes canceled/postponed/scheduled coverage when
                # no verified schedule context is present and exposes the state.
                row = _seed_appearance(
                    db, game="g_cancel", player="p1", day="2026-12-05",
                    team="teamA", opponent="teamB",
                    known="2026-12-01T12:00:00+00:00")
                team_rows = [{"game": "g_cancel", "date": "2026-12-05",
                              "team": "teamA"}]
                excluded = history_window.resolve_history_window(
                    [dict(row)], n=10, window="teamGames",
                    weights={"pts": 1.0}, cutoff_date="2026-12-06",
                    as_of="2026-12-06T12:00:00+00:00",
                    team_game_rows=team_rows, db=db, player_id="p1")
                self.assertEqual(excluded["teamGameWindow"]["windowGames"], 0)
                self.assertTrue(any(
                    item["gameId"] == "g_cancel"
                    and item["reason"] == "CANCELLED"
                    for item in excluded["teamGameWindow"]["excludedGames"]))
            finally:
                db.close()

    def test_archive_retry_preserves_observation_and_correction_appends(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game_id = "0022600001"
            _write_archive(archive, 2027, game_id, "2026-12-01")
            db = service.connect(tmp / "archive-retry.db")
            try:
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = service._import_archive(
                    db, (2027,), t2, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                cov = fc.load_coverage(db, game_id)
                revision = cov["final_revision"]
                self.assertEqual(cov["final_known_from"], t2.isoformat())
                self.assertEqual(
                    len(fc.coverage_history(db, game=game_id)["game"]), 1)
                blob = db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game_id,)).fetchone()[0]
                self.assertIn("quarter", json.loads(gzip.decompress(blob)))
                obs1 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs1["known_from"], t2.isoformat())
                self.assertEqual(obs1["attempts"], 1)

                t4 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                _, states = service._import_archive(
                    db, (2027,), t4, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                cov = fc.load_coverage(db, game_id)
                self.assertEqual(cov["final_known_from"], t2.isoformat())
                self.assertEqual(cov["final_revision"], revision)
                self.assertEqual(cov["final_observed_at"], t4.isoformat())
                self.assertEqual(
                    len(fc.coverage_history(db, game=game_id)["game"]), 1)
                self.assertEqual(
                    len(fc.coverage_history(
                        db, game=game_id, player="p1")["player"]), 1)
                obs2 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs2["known_from"], t2.isoformat())
                self.assertEqual(obs2["observed_at"], t4.isoformat())
                self.assertEqual(obs2["attempts"], 2)

                # A real changed archive/player row appends a new state
                # revision while preserving the original Dec 2 interval.
                t5 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
                changed = revision_store.appearance_rows_at(
                    db, t4.isoformat(), player="p1")[0]
                changed = dict(changed)
                changed["starter"] = not bool(changed.get("starter"))
                service._save_appearances(db, [changed], t5.isoformat())
                fc.record_archive_success(
                    db, season=2027, rows=[changed], team_rows=[],
                    closing_evidence=[], now=t5,
                    available_partitions=["player_game_logs",
                                          "team_game_logs"],
                    required_partitions=["player_game_logs",
                                         "team_game_logs"],
                    missing_partitions=[])
                cov = fc.load_coverage(db, game_id)
                self.assertEqual(cov["final_known_from"], t5.isoformat())
                revs = fc.coverage_history(db, game=game_id)["game"]
                self.assertEqual(len(revs), 2)
                self.assertEqual(revs[0]["available_until"], t5.isoformat())
                self.assertEqual(revs[1]["available_from"], t5.isoformat())
                self.assertIn("material_correction",
                              revs[1]["change_reason"])
                p1_revs = fc.coverage_history(
                    db, game=game_id, player="p1")["player"]
                p2_revs = fc.coverage_history(
                    db, game=game_id, player="p2")["player"]
                self.assertEqual(len(p1_revs), 2)
                self.assertEqual(len(p2_revs), 1)
                self.assertEqual(
                    fc.resolve_game_coverage_at(
                        db, game_id, "2026-12-03T12:00:00+00:00")
                    ["finalKnownFrom"], t2.isoformat())
                self.assertEqual(
                    fc.resolve_game_coverage_at(
                        db, game_id, "2026-12-06T12:00:00+00:00")
                    ["finalKnownFrom"], t5.isoformat())
            finally:
                db.close()

    def test_schedule_sync_before_archive_rebuilds_same_instant_final(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game_id = "0022600001"
            _write_archive(archive, 2027, game_id, "2026-12-01")
            db = service.connect(tmp / "rebuild.db")
            try:
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                schedule = [_schedule_game(
                    game_id, "2026-12-01", status=3,
                    home="1", away="2")]
                # Production refresh syncs schedule coverage before archive
                # import so the archive final inherits the same schedule
                # identity at the shared observation instant.
                fc.sync_schedule_coverage(
                    db, schedule, t2, season="2027")
                _, states = service._import_archive(
                    db, (2027,), t2, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                history = fc.coverage_history(db, game=game_id)["game"]
                self.assertEqual(len(history), 1)
                cov = fc.load_coverage(db, game_id)
                self.assertEqual(cov["season"], "2027")
                self.assertEqual(cov["tipoff"], "2026-12-01T23:00:00+00:00")
                self.assertEqual(cov["scheduled_status"], 3)
                self.assertEqual(cov["verified_final"], 1)
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["final_known_from"], t2.isoformat())
                # Catch-up schedule synchronization at the same instant is
                # idempotent instead of conflicting with the archive final.
                fc.sync_schedule_coverage(
                    db, schedule, t2, season="2027")
                self.assertEqual(
                    len(fc.coverage_history(db, game=game_id)["game"]), 1)
                cov = fc.load_coverage(db, game_id)
                self.assertEqual(cov["verified_final"], 1)
                self.assertEqual(cov["final_known_from"], t2.isoformat())
            finally:
                db.close()

    def test_archive_import_does_not_relabel_current_schedule_for_prior_season(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            _write_archive(archive, 2026, "0022500001", "2026-11-20")
            _write_archive(archive, 2027, "0022600001", "2026-12-01")
            db = service.connect(tmp / "seasons.db")
            try:
                t = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                current_game = _schedule_game(
                    "0022600001", "2026-12-01", status=3,
                    home="1", away="2")
                # Production stores the current 2026-27 schedule under the
                # Sleeper start-year label 2026, while the archive partition
                # and final-coverage season label are end-year 2027.
                schedule_model.store_schedule_revision(
                    db, {"season": "2026", "games": [current_game]},
                    source="nba_official_schedule",
                    known_from=t.isoformat(), season="2026")
                fc.sync_schedule_coverage(
                    db, [current_game], t, season="2027")
                _, states = service._import_archive(
                    db, (2026, 2027), t, archive, False, set())
                self.assertEqual([state["status"] for state in states],
                                 ["ok", "ok"])
                cov = fc.load_coverage(db, "0022600001")
                self.assertEqual(cov["season"], "2027")
                self.assertEqual(cov["final_source"], "archive")
                self.assertEqual(cov["verified_final"], 1)
                self.assertEqual(cov["coverage_status"], "complete")
                revisions = fc.coverage_history(
                    db, game="0022600001")["game"]
                self.assertEqual(len(revisions), 1)
                self.assertEqual(revisions[0]["season"], "2027")
                prior = fc.load_coverage(db, "0022500001")
                self.assertEqual(prior["season"], "2026")
                self.assertEqual(prior["coverage_status"], "complete")
            finally:
                db.close()

    def test_archive_missing_final_survives_schedule_resync(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            _write_archive(archive, 2027, "0022600001", "2026-12-01")
            db = service.connect(tmp / "missing-final.db")
            try:
                t = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                known = (t - timedelta(seconds=1)).isoformat()
                games = [
                    _schedule_game(
                        "0022600001", "2026-12-01", status=3,
                        home="1", away="2"),
                    _schedule_game(
                        "0022600002", "2026-12-01", status=3,
                        home="1", away="2"),
                ]
                for game in games:
                    game["statusText"] = "Final"
                schedule_model.store_schedule_revision(
                    db, {"season": "2026", "games": games},
                    source="nba_official_schedule",
                    known_from=known, season="2026")
                _, states = service._import_archive(
                    db, (2027,), t, archive, False, set())
                self.assertEqual(states[0]["status"], "partial")
                missing = fc.load_coverage(db, "0022600002")
                self.assertEqual(missing["verified_final"], 1)
                self.assertEqual(missing["coverage_status"], "incomplete")
                self.assertEqual(
                    json.loads(missing["unresolved_reasons"]),
                    ["missing_player_coverage"])
                # The same-instant schedule sync must preserve the archive's
                # verified missing-player final instead of re-deriving team
                # coverage reasons and raising a timestamp conflict.
                # The real catch-up path normalizes schedule games before
                # sync_schedule_coverage normalizes them again.  Reuse that
                # double-normalized shape to verify status text is not lost.
                normalized_games = [
                    fc.normalize_schedule_game(game) for game in games]
                self.assertEqual(
                    fc.normalize_schedule_game(
                        normalized_games[0])["status_text"], "Final")
                fc.sync_schedule_coverage(
                    db, normalized_games, t, season="2027",
                    schedule_revision_id=(
                        db.execute(
                            "SELECT revision_id FROM schedule_revisions "
                            "ORDER BY known_from DESC LIMIT 1").fetchone()[0]),
                    schedule_source="nba_official_schedule",
                    schedule_known_from=known)
                after = fc.load_coverage(db, "0022600002")
                self.assertEqual(after["verified_final"], 1)
                self.assertEqual(after["coverage_status"], "incomplete")
                self.assertEqual(
                    json.loads(after["unresolved_reasons"]),
                    ["missing_player_coverage"])
                self.assertEqual(
                    len(fc.coverage_history(
                        db, game="0022600002")["game"]), 1)
            finally:
                db.close()

    def test_same_timestamp_conflict_preserves_previous_revision(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "conflict.db")
            try:
                _seed_appearance(db, known="2026-12-02T10:00:00+00:00")
                games = [_schedule_game()]
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                # Direct apply exercises the same-timestamp path without the
                # schedule-sync placeholder from catch_up.
                applied = fc.apply_official_final(db, games[0], _payload(), t2)
                self.assertEqual(applied["status"], "ok")
                cov = fc.load_coverage(db, "g1")
                revision = cov["final_revision"]
                p1_before = fc.coverage_history(
                    db, game="g1", player="p1")["player"]
                corrected = _payload(
                    home_players=[_played_player(
                        "p1", points=12, fgm=5, fga=8, fg3m=1, fg3a=3,
                        ftm=1, fta=2)])
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.apply_official_final(db, games[0], corrected, t2)
                self.assertEqual(raised.exception.code,
                                 "final_coverage_same_timestamp_conflict")
                db.commit()
                self.assertEqual(
                    len(fc.coverage_history(db, game="g1")["game"]), 1)
                self.assertEqual(
                    len(fc.coverage_history(
                        db, game="g1", player="p1")["player"]), 1)
                cov_after = fc.load_coverage(db, "g1")
                self.assertEqual(cov_after["final_known_from"], t2.isoformat())
                self.assertEqual(cov_after["final_revision"], revision)
                conflict = db.execute(
                    "SELECT kind, game, available_from, detail "
                    "FROM final_coverage_conflicts").fetchone()
                self.assertEqual(conflict[0], "game")
                self.assertEqual(conflict[1], "g1")
                self.assertEqual(conflict[2], t2.isoformat())
                self.assertIn("same availability timestamp", conflict[3])
                # An identical observation at that timestamp is idempotent.
                repeat = fc.apply_official_final(db, games[0], _payload(), t2)
                self.assertEqual(repeat["status"], "ok")
                self.assertFalse(repeat["stateChanged"])
                self.assertEqual(
                    len(fc.coverage_history(db, game="g1")["game"]), 1)
                self.assertEqual(
                    fc.coverage_history(
                        db, game="g1", player="p1")["player"][0]
                    ["state_revision"],
                    p1_before[0]["state_revision"])
            finally:
                db.close()

    def test_legacy_migration_conservative_explicit_unknown_and_repeatable(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "legacy.db")
            try:
                for table in ("final_game_coverage_revisions",
                              "final_player_coverage_revisions",
                              "final_coverage_conflicts"):
                    db.execute(f"DROP TABLE IF EXISTS {table}")
                db.execute(
                    "DELETE FROM final_coverage_migrations WHERE version=2")
                db.execute(
                    "INSERT INTO final_game_coverage "
                    "(game, coverage_status, verified_final, final_source, "
                    "final_revision, final_known_from, final_observed_at, "
                    "final_payload_hash, required_players, available_players, "
                    "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    ("g_known", "complete", 1, "nba_final_box", "rev1",
                     "2026-12-02T12:00:00+00:00",
                     "2026-12-04T12:00:00+00:00", "hash",
                     '["p1"]', '["p1"]', "2026-12-04T12:00:00+00:00"))
                db.execute(
                    "INSERT INTO final_player_coverage "
                    "(game, player, available, status_canonical, result_state, "
                    "box_complete, observed_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    ("g_known", "p1", 1, "played", "verified_played", 1,
                     "2026-12-02T12:00:00+00:00",
                     "2026-12-04T12:00:00+00:00"))
                db.execute(
                    "INSERT INTO final_game_coverage "
                    "(game, coverage_status, verified_final, updated_at) "
                    "VALUES (?,?,?,?)",
                    ("g_unknown", "complete", 1,
                     "2026-12-02T12:00:00+00:00"))
                db.commit()
                first = fc.migrate(
                    db, applied_at="2026-12-05T00:00:00+00:00")
                self.assertTrue(first["applied"])
                self.assertEqual(first["version"], fc.SCHEMA_VERSION)
                self.assertEqual(first["backfilled"]["games"], 2)
                self.assertEqual(first["backfilled"]["players"], 1)
                self.assertEqual(
                    db.execute(
                        "SELECT game, coverage_status, final_known_from "
                        "FROM final_game_coverage ORDER BY game").fetchall(),
                    [("g_known", "complete", "2026-12-02T12:00:00+00:00"),
                     ("g_unknown", "complete", None)])
                known_revs = fc.coverage_history(db, game="g_known")["game"]
                self.assertEqual(len(known_revs), 1)
                self.assertEqual(known_revs[0]["legacy"], 1)
                self.assertEqual(known_revs[0]["availability_known"], 1)
                self.assertEqual(
                    known_revs[0]["availability_basis"],
                    "legacy_declared_final_known_from")
                self.assertEqual(known_revs[0]["available_from"],
                                 "2026-12-02T12:00:00+00:00")
                player_revs = fc.coverage_history(
                    db, game="g_known", player="p1")["player"]
                self.assertEqual(len(player_revs), 1)
                self.assertEqual(player_revs[0]["legacy"], 1)
                unknown_revs = fc.coverage_history(db, game="g_unknown")["game"]
                self.assertEqual(len(unknown_revs), 1)
                self.assertEqual(unknown_revs[0]["legacy"], 1)
                self.assertEqual(unknown_revs[0]["availability_known"], 0)
                self.assertEqual(unknown_revs[0]["availability_basis"],
                                 "legacy_unknown")
                pre = fc.resolve_at(
                    db, "g_known", "p1", "2026-12-01T12:00:00+00:00")
                self.assertTrue(pre["blocksScoring"])
                self.assertTrue(pre["legacy"])
                self.assertFalse(pre["knownAtCutoff"])
                post = fc.resolve_at(
                    db, "g_known", "p1", "2026-12-03T12:00:00+00:00")
                self.assertFalse(post["blocksScoring"])
                self.assertTrue(post["legacy"])
                self.assertTrue(post["knownAtCutoff"])
                unknown_view = fc.resolve_at(
                    db, "g_unknown", None, "2026-12-03T12:00:00+00:00")
                self.assertTrue(unknown_view["blocksScoring"])
                self.assertIsNone(unknown_view["finalKnownFrom"])
                self.assertFalse(unknown_view["availabilityKnown"])
                self.assertFalse(unknown_view["knownAtCutoff"])
                second = fc.migrate(
                    db, applied_at="2026-12-06T00:00:00+00:00")
                self.assertFalse(second["applied"])
                self.assertEqual(
                    len(fc.coverage_history(db, game="g_known")["game"]), 1)
                self.assertEqual(
                    len(fc.coverage_history(db, game="g_unknown")["game"]), 1)
                self.assertEqual(
                    len(fc.coverage_history(
                        db, game="g_known", player="p1")["player"]), 1)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM final_game_coverage_revisions"
                    ).fetchone()[0], 2)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM final_player_coverage_revisions"
                    ).fetchone()[0], 1)
            finally:
                db.close()

    def test_scorecard_stable_after_identical_refetch_and_clears_on_dnp(self):
        from . import scorecard
        from . import test_projections as projections_tests
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "scorecard-history.db")
            try:
                snapshot = projections_tests.lock_snapshot(
                    "2026-11-30T12:00:00+00:00",
                    {"p1": [projections_tests.lock_game(
                        "g1", week=8, day="2026-12-01",
                        tipoff="2026-12-01T12:00:00+00:00",
                        draws=(10.0, 20.0),
                        issued_at="2026-11-30T12:00:00+00:00")]},
                    weights={"pts": 1.0})
                projections_tests.lock_save_snapshot(
                    db, "2026-11-30T12:00:00+00:00", snapshot)
                games = [_schedule_game("g1", "2026-12-01")]
                t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                fc.catch_up_finals(db, games, t2, fetch=lambda game: _payload("g1"))
                scorecard.update_scorecard(
                    db, "1", now=datetime(2026, 12, 2, 13, 0,
                                         tzinfo=timezone.utc))
                first = scorecard.scorecard(db, "1")
                self.assertEqual(first["recordCount"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit"
                ).fetchone()[0], 1)
                t4 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                fc.catch_up_finals(db, games, t4, fetch=lambda game: _payload("g1"))
                scorecard.update_scorecard(
                    db, "1", now=datetime(2026, 12, 4, 13, 0,
                                         tzinfo=timezone.utc))
                second = scorecard.scorecard(db, "1")
                self.assertEqual(second["recordCount"], 1)
                self.assertEqual(first["models"][0]["crps"],
                                 second["models"][0]["crps"])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit"
                ).fetchone()[0], 1)
                actual = db.execute(
                    "SELECT actual_fpts FROM scorecard_records").fetchone()[0]
                self.assertEqual(actual, 10.0)
                t5 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
                corrected = _payload(
                    "g1", home_players=[_dnp_player("p1")],
                    away_players=[self._played_p2()])
                fc.catch_up_finals(
                    db, games, t5, fetch=lambda game: corrected)
                scorecard.update_scorecard(
                    db, "1", now=datetime(2026, 12, 5, 13, 0,
                                         tzinfo=timezone.utc))
                cleared = scorecard.scorecard(db, "1")
                self.assertEqual(cleared["recordCount"], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records"
                ).fetchone()[0], 0)
                audit = db.execute(
                    "SELECT grade_status, reason FROM scorecard_grade_audit "
                    "ORDER BY audit_id").fetchall()
                self.assertEqual(audit[-1][0], "removed_nonappearance")
                self.assertEqual(audit[-1][1], "VERIFIED_NONAPPEARANCE")
            finally:
                db.close()


# Final completion

def _dt(year, month, day, hour=12):
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def _played_p2(pts=12, **overrides):
    from .test_projections import consistent_shooting_counts
    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
        pts, fgm=5, fg3m=2, ftm=0, fga=10, fg3a=4, fta=0)
    row = {
        "game": "g1", "player": "p2", "date": "2026-12-01",
        "team": "teamB", "opponent": "teamA", "min": 24.0,
        "starter": True, "status": "played", "pts": pts, "fgm": fgm,
        "fga": fga, "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
        "oreb": 1, "dreb": 3, "ast": 2, "stl": 1, "blk": 0,
        "tov": 1, "pf": 2, "tf": 0, "ff": 0, "disciplineVerified": True,
    }
    row.update(overrides)
    return row


def _archive_row(game="g1", player="p1", team="teamA", opponent="teamB",
                 day="2026-12-01", pts=10, status="played", minutes=30.0):
    from .test_projections import consistent_shooting_counts
    row = {
        "game": game, "player": player, "date": day, "team": team,
        "opponent": opponent, "min": minutes, "status": status,
        "statusSource": "player_game_logs", "statusRaw": status,
    }
    if status == "played":
        fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
            pts, fgm=4, fg3m=1, ftm=1, fga=8, fg3a=3, fta=2)
        row.update({
            "pts": pts, "fgm": fgm, "fga": fga, "fg3m": fg3m,
            "fg3a": fg3a, "ftm": ftm, "fta": fta, "oreb": 1, "dreb": 2,
            "ast": 2, "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0,
            "ff": 0,
        })
    else:
        row.update({"pts": 0, "min": 0, "reason": "Coach's Decision"})
    fc.validate_archive_rows([row])
    return row


class C09FinalCompletionTest(unittest.TestCase):
    def _db(self, name="c09.db"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = connect(Path(tmp.name) / name)
        self.addCleanup(db.close)
        return db

    def _audit_partial_fixture(self, db):
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p2", weights={"pts": 1.0})
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            team="teamA", opponent="teamB",
            known="2026-12-02T10:00:00+00:00", pts=10)
        _save_appearances(db, [{
            "game": "g1", "player": "p2", "date": "2026-12-01",
            "team": "teamB", "opponent": "teamA", "min": 0,
            "status": "unknown", "statusSource": "player_game_logs",
        }], "2026-12-02T10:00:00+00:00")
        r1 = _archive_row(player="p1", team="teamA", opponent="teamB", pts=10)
        fc.record_archive_success(
            db, season=2027, rows=[r1], team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 2),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        _save_appearances(db, [_played_p2(12)],
                          "2026-12-03T10:00:00+00:00")
        db.commit()
        return r1

    def _full_completion_fixture(self, db, p2_pts=12, p2_known="2026-12-02T10:00:00+00:00"):
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p2", weights={"pts": 1.0})
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            team="teamA", opponent="teamB",
            known="2026-12-02T10:00:00+00:00", pts=10)
        _save_appearances(db, [_played_p2(p2_pts)], p2_known)
        rows = [
            _archive_row(player="p1", team="teamA", opponent="teamB", pts=10),
            _archive_row(player="p2", team="teamB", opponent="teamA",
                         pts=p2_pts),
        ]
        fc.record_archive_success(
            db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 2),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        return rows

    def _row_counts(self, db):
        tables = (
            "appearances", "appearance_revisions", "final_game_coverage",
            "final_player_coverage", "final_game_coverage_revisions",
            "final_player_coverage_revisions", "scorecard_records",
            "scorecard_grade_audit", "scorecard_inputs",
            "scorecard_thresholds", "scorecard_grid_evidence", "snapshots",
        )
        counts = {}
        for table in tables:
            try:
                counts[table] = db.execute(
                    f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except Exception:
                counts[table] = None
        return counts

    def test_audit_repro_completion_blocks_then_verified_completion_agrees(self):
        db = self._db("audit.db")
        r1 = self._audit_partial_fixture(db)
        cutoff = "2026-12-03T12:00:00+00:00"
        completion = fr.final_completion_at(db, "g1", "p2", cutoff)
        self.assertTrue(completion["blocksScoring"])
        self.assertEqual(completion["reason"],
                         "verified_final_missing_player_status")
        self.assertTrue(completion["verifiedFinal"])
        self.assertEqual(completion["coverageStatus"], "incomplete")
        self.assertFalse(completion["playerCoverage"]["available"])

        selection = fr.resolve_grading_evidence_at(
            db, game_ids=["g1"], player_id="p2", as_of=cutoff,
            scoring_weights={"pts": 1.0})
        self.assertFalse(selection["gradingAllowed"])
        self.assertEqual(selection["completionState"],
                         "pending_player_coverage")
        self.assertEqual(selection["reason"],
                         "verified_final_missing_player_status")
        self.assertEqual(selection["surfaceRevision"]["stateRevision"],
                         completion["stateRevision"])
        self.assertEqual(selection["surfaceRevision"]["finalRevision"],
                         completion["finalRevision"])
        self.assertEqual(selection["resultState"], "missing_final")
        self.assertEqual(selection["gradeAvailability"],
                         "pending_missing_final")
        self.assertFalse(selection["legacyAbsent"])
        p1_selection = fr.resolve_grading_evidence_at(
            db, game_ids=["g1"], player_id="p1", as_of=cutoff,
            scoring_weights={"pts": 1.0})
        self.assertTrue(p1_selection["gradingAllowed"])
        self.assertEqual(p1_selection["completionState"], "complete")
        self.assertEqual(p1_selection["authoritativeFpts"], 10.0)

        upd = sc.update_scorecard(db, "1", as_of=cutoff)
        # True execution time is recorded separately from the historical cutoff.
        self.assertEqual(upd["evaluationCutoff"], cutoff)
        self.assertEqual(upd["asOf"], cutoff)
        self.assertEqual(upd["evaluationClock"], "requested_as_of")
        self.assertTrue(upd["historicalView"])
        self.assertNotEqual(upd["recordedAt"], cutoff)
        self.assertGreater(service.ts(upd["recordedAt"]), service.ts(cutoff))
        self.assertEqual(upd["written"], 0)
        self.assertEqual(upd["completionBlocked"], 1)
        self.assertEqual(upd["completionBlockedByReason"],
                         {"verified_final_missing_player_status": 1})
        self.assertEqual(upd["pendingCompletion"], 1)
        self.assertEqual(
            upd["pendingCompletionRevisions"][0]["reason"],
            "verified_final_missing_player_status")
        self.assertEqual(
            upd["pendingCompletionRevisions"][0]["completionStateRevision"],
            completion["stateRevision"])
        self.assertEqual(
            upd["pendingCompletionRevisions"][0]["finalRevision"],
            completion["finalRevision"])
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0], 0)

        card = sc.scorecard(db, "1", as_of=cutoff)
        self.assertTrue(card["readOnly"])
        self.assertTrue(card["historicalView"])
        self.assertEqual(card["evaluationCutoff"], cutoff)
        self.assertGreater(service.ts(card["evaluationExecutedAt"]),
                           service.ts(cutoff))
        self.assertEqual(card["recordCount"], 0)
        self.assertEqual(card["pendingFinalsExcluded"], 1)
        self.assertEqual(card["nonAppearancesExcluded"], 0)
        self.assertEqual(card["completionBlocked"], 1)
        self.assertEqual(card["completionBlockedByReason"],
                         {"verified_final_missing_player_status": 1})
        blocked = card["completionBlockedRevisions"][0]
        self.assertEqual(blocked["reason"],
                         "verified_final_missing_player_status")
        self.assertEqual(blocked["verifiedCompletion"]["stateRevision"],
                         completion["stateRevision"])
        self.assertEqual(blocked["verifiedCompletion"]["finalRevision"],
                         completion["finalRevision"])
        self.assertEqual(blocked["verifiedCompletion"]["blocksScoring"], True)
        self.assertEqual(card["gradeAvailabilityCounts"]["authoritative"], 0)
        self.assertEqual(card["gradeAvailabilityCounts"]["pending_missing_final"],
                         1)
        self.assertEqual(card["nonAppearancesExcluded"], 0)

        evaluated = ev.evaluate(db, "1", threshold=22.0, as_of=cutoff)
        self.assertTrue(evaluated["readOnly"])
        self.assertTrue(evaluated["historicalView"])
        self.assertEqual(evaluated["evaluationCutoff"], cutoff)
        self.assertEqual(evaluated["models"], [])
        self.assertEqual(evaluated["pendingFinalsExcluded"], 1)
        self.assertEqual(evaluated["completionBlocked"], 1)
        self.assertEqual(evaluated["completionBlockedByReason"],
                         {"verified_final_missing_player_status": 1})
        blocked_eval = evaluated["completionBlockedRevisions"][0]
        self.assertEqual(blocked_eval["reason"],
                         "verified_final_missing_player_status")
        self.assertEqual(blocked_eval["completionStateRevision"],
                         completion["stateRevision"])
        self.assertEqual(evaluated["nonAppearancesExcluded"], 0)

        # Apply verified completion at Dec 3 12; all consumers agree on 12.0.
        rows = [
            r1,
            _archive_row(player="p2", team="teamB", opponent="teamA", pts=12),
        ]
        fc.record_archive_success(
            db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 3),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        after_cutoff = "2026-12-03T13:00:00+00:00"
        completed = fr.final_completion_at(db, "g1", "p2", after_cutoff)
        self.assertFalse(completed["blocksScoring"])
        self.assertEqual(completed["playerCoverage"]["status"], "played")
        upd2 = sc.update_scorecard(db, "1", as_of=after_cutoff)
        self.assertEqual(upd2["written"], 1)
        self.assertEqual(upd2["completionBlocked"], 0)
        self.assertEqual(upd2["pendingCompletion"], 0)
        card2 = sc.scorecard(db, "1", as_of=after_cutoff)
        self.assertEqual(card2["recordCount"], 1)
        self.assertEqual(card2["models"][0]["playedGames"], 1)
        recorded = db.execute(
            """SELECT actual_fpts, result_hash, result_known_from
               FROM scorecard_records WHERE player='p2'""").fetchone()
        self.assertEqual(recorded[0], 12.0)
        self.assertEqual(recorded[2], "2026-12-03T10:00:00+00:00")
        raw_body = db.execute(
            "SELECT body FROM appearances WHERE game='g1' AND player='p2'"
        ).fetchone()[0]
        self.assertEqual(recorded[1],
                         hashlib.sha256(bytes(raw_body)).hexdigest())
        evaluated2 = ev.evaluate(db, "1", threshold=22.0, as_of=after_cutoff)
        self.assertEqual([m["playedGames"] for m in evaluated2["models"]], [1])
        self.assertEqual(card2["models"][0]["crps"],
                         evaluated2["models"][0]["crps"])
        self.assertEqual(card2["models"][0]["medianMae"],
                         evaluated2["models"][0]["medianMae"])
        self.assertEqual(card2["gradeAvailabilityCounts"]["authoritative"], 1)
        self.assertEqual(evaluated2["gradeAvailabilityCounts"]["authoritative"], 1)

    def test_invalidated_completion_preserves_audit_retry_idempotent_and_asof(self):
        db = self._db("invalidation.db")
        self._full_completion_fixture(db, p2_pts=12)
        upd = sc.update_scorecard(db, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(upd["written"], 1)
        initial_card = sc.scorecard(db, "1", as_of="2026-12-02T13:00:00+00:00")
        initial_eval = ev.evaluate(db, "1", as_of="2026-12-02T13:00:00+00:00")
        initial_crps = initial_card["models"][0]["crps"]
        self.assertEqual(initial_eval["models"][0]["crps"], initial_crps)
        audit_rows = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit_rows, [("current", None, 12.0)])

        # Partial correction: new p2 appearance revision without completion update.
        _save_appearances(db, [_played_p2(25)],
                          "2026-12-03T10:00:00+00:00")
        db.commit()
        upd2 = sc.update_scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(upd2["written"], 0)
        self.assertEqual(upd2["completionBlocked"], 1)
        self.assertEqual(upd2["completionBlockedByReason"],
                         {"coverage_appearance_revision_mismatch": 1})
        card2 = sc.scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(card2["recordCount"], 0)
        self.assertEqual(card2["completionBlockedByReason"],
                         {"coverage_appearance_revision_mismatch": 1})
        mismatch = card2["completionBlockedRevisions"][0]["mismatch"]
        self.assertEqual(mismatch["appearanceKnownFrom"],
                         "2026-12-03T10:00:00+00:00")
        self.assertEqual(mismatch["finalKnownFrom"],
                         "2026-12-02T12:00:00+00:00")
        self.assertIsNotNone(mismatch["appearanceRevisionId"])
        self.assertIsNotNone(mismatch["stateRevision"])
        evaluated2 = ev.evaluate(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(evaluated2["models"], [])
        self.assertEqual(evaluated2["pendingFinalsExcluded"], 1)
        self.assertEqual(evaluated2["completionBlockedByReason"],
                         {"coverage_appearance_revision_mismatch": 1})
        # Prior grade preserved only as append-only audit history, not current.
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        audit_rows = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit_rows, [
            ("current", None, 12.0),
            ("removed_unknown_evidence",
             "coverage_appearance_revision_mismatch", 12.0),
        ])

        # Identical retry preserves history (no duplicate audit/state).
        retry = sc.update_scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(retry["written"], 0)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0], 2)
        self.assertEqual(sc.scorecard(
            db, "1", as_of="2026-12-03T12:00:00+00:00")["recordCount"], 0)

        # Reconciled completion at Dec 3 12 grades the corrected 25.0 value.
        rows = [
            _archive_row(player="p1", team="teamA", opponent="teamB", pts=10),
            _archive_row(player="p2", team="teamB", opponent="teamA", pts=25),
        ]
        fc.record_archive_success(
            db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 3),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        corrected = sc.update_scorecard(
            db, "1", as_of="2026-12-03T13:00:00+00:00")
        self.assertEqual(corrected["written"], 1)
        self.assertEqual(corrected["recordsUpdated"], 1)
        self.assertEqual(db.execute(
            "SELECT actual_fpts FROM scorecard_records WHERE player='p2'"
        ).fetchone()[0], 25.0)
        audit_rows = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit_rows[-1], ("current", None, 25.0))
        self.assertEqual(len(audit_rows), 3)
        # Earlier as-of read still resolves the Dec 2 appearance/completion
        # state (12.0) despite the later correction, without mutating the DB.
        counts_before = self._row_counts(db)
        historical_card = sc.scorecard(
            db, "1", as_of="2026-12-02T13:00:00+00:00")
        historical_eval = ev.evaluate(
            db, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(historical_card["recordCount"], 1)
        self.assertEqual(historical_card["models"][0]["crps"], initial_crps)
        self.assertEqual(historical_eval["models"][0]["playedGames"], 1)
        self.assertEqual(historical_eval["models"][0]["crps"], initial_crps)
        self.assertEqual(self._row_counts(db), counts_before)

        # Identical completion re-fetch at Dec 4 preserves grade history and
        # first completion availability.
        fc.record_archive_success(
            db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 4),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        completion = fr.final_completion_at(
            db, "g1", "p2", "2026-12-04T13:00:00+00:00")
        self.assertEqual(completion["finalKnownFrom"],
                         "2026-12-03T12:00:00+00:00")
        identical = sc.update_scorecard(
            db, "1", as_of="2026-12-04T13:00:00+00:00")
        self.assertEqual(identical["written"], 1)
        self.assertEqual(identical["recordsUpdated"], 0)
        self.assertEqual(identical["recordsUnchanged"], 1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0], 3)
        self.assertEqual(db.execute(
            "SELECT actual_fpts FROM scorecard_records WHERE player='p2'"
        ).fetchone()[0], 25.0)

    def test_failed_refetch_fallback_and_explicit_stale_unknown_completion(self):
        db = self._db("fallback.db")
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        games = [tfc._schedule_game("g1", "2026-12-01")]
        fc.catch_up_finals(
            db, games, _dt(2026, 12, 2),
            fetch=lambda game: tfc._payload("g1"))
        db.commit()
        self.assertEqual(sc.update_scorecard(
            db, "1", now=_dt(2026, 12, 2, 13))["written"], 1)
        initial_audit = db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0]

        # Failed later re-fetch keeps the earlier still-valid verified result.
        fc.record_game_failure(
            db, games[0], RuntimeError("network down"), _dt(2026, 12, 3),
            code="fetch_error")
        db.commit()
        raw_completion = fr.final_completion_at(
            db, "g1", "p1", "2026-12-03T12:00:00+00:00")
        self.assertFalse(raw_completion["verifiedFinal"])
        self.assertEqual(raw_completion["coverageStatus"], "failed")
        sel = fr.resolve_completion_for_grading(
            db, "g1", "p1", "2026-12-03T12:00:00+00:00")
        self.assertEqual(sel["completionState"],
                         "complete_failed_refetch_fallback")
        self.assertTrue(sel["eligibleForGrading"])
        self.assertTrue(sel["failedRefetchFallback"]["applied"])
        self.assertEqual(sel["failedRefetchFallback"]["failedAttemptChangeReason"],
                         "attempt_failed:fetch_error")
        self.assertIsNotNone(
            sel["failedRefetchFallback"]["effectiveStateRevision"])
        upd = sc.update_scorecard(db, "1", now=_dt(2026, 12, 3, 13))
        self.assertEqual(upd["written"], 1)
        self.assertEqual(upd["recordsUpdated"], 0)
        self.assertEqual(upd["recordsUnchanged"], 1)
        self.assertEqual(upd["completionBlocked"], 0)
        self.assertEqual(sc.scorecard(
            db, "1", as_of="2026-12-03T13:00:00+00:00")["recordCount"], 1)
        self.assertEqual(ev.evaluate(
            db, "1", as_of="2026-12-03T13:00:00+00:00")["models"][0]["playedGames"],
            1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0],
            initial_audit)

        # Explicit stale completion blocks and invalidates current grade.
        fc.mark_stale(db, ["g1"], reason="manual_recheck", now=_dt(2026, 12, 4))
        db.commit()
        stale = sc.update_scorecard(db, "1", as_of="2026-12-04T13:00:00+00:00")
        self.assertEqual(stale["written"], 0)
        self.assertEqual(stale["recordsInvalidated"], 1)
        self.assertEqual(stale["completionBlockedByReason"],
                         {"verified_final_stale": 1})
        card = sc.scorecard(db, "1", as_of="2026-12-04T13:00:00+00:00")
        self.assertEqual(card["recordCount"], 0)
        self.assertEqual(card["unavailableByReason"],
                         {"verified_final_stale": 1})
        evaluated = ev.evaluate(db, "1", as_of="2026-12-04T13:00:00+00:00")
        self.assertEqual(
            [m["playedGames"] for m in evaluated["models"]], [0])
        audit_rows = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit_rows[-1], (
            "invalidated_completion_evidence", "verified_final_stale", 10.0))
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)

        # Unknown/incomplete coverage also blocks without fabricating a grade.
        db2 = self._db("unknown.db")
        tgc.setup_scorecard_forecast(
            db2, game="g2", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db2, game="g2", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        fc.sync_schedule_coverage(
            db2, [tfc._schedule_game("g2", "2026-12-01", status=0)],
            _dt(2026, 12, 2))
        db2.commit()
        unknown_sel = fr.resolve_completion_for_grading(
            db2, "g2", "p1", "2026-12-02T13:00:00+00:00")
        self.assertFalse(unknown_sel["eligibleForGrading"])
        self.assertEqual(unknown_sel["blockKind"], "unavailable")
        self.assertIn(unknown_sel["completionState"],
                      {"incomplete", "not_final", "unverified"})
        upd2 = sc.update_scorecard(db2, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(upd2["written"], 0)
        self.assertEqual(upd2["completionBlocked"], 1)
        card2 = sc.scorecard(db2, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(card2["recordCount"], 0)
        self.assertEqual(card2["nonAppearancesExcluded"], 0)
        evaluated2 = ev.evaluate(db2, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(
            [m["playedGames"] for m in evaluated2["models"]], [0])
        self.assertEqual(db2.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        unknown_audit = db2.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit"
        ).fetchall()
        self.assertEqual(len(unknown_audit), 1)
        self.assertEqual(unknown_audit[0][0],
                         "unavailable_completion_evidence")
        self.assertEqual(unknown_audit[0][2], None)

        # Failed attempt without any earlier verified result is unavailable.
        db3 = self._db("failed-no-prior.db")
        tgc.setup_scorecard_forecast(
            db3, game="g3", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db3, game="g3", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        fc.record_game_failure(
            db3, tfc._schedule_game("g3", "2026-12-01"),
            RuntimeError("first fetch failed"), _dt(2026, 12, 2),
            code="fetch_error")
        db3.commit()
        failed_sel = fr.resolve_completion_for_grading(
            db3, "g3", "p1", "2026-12-02T13:00:00+00:00")
        self.assertEqual(failed_sel["completionState"], "failed")
        self.assertEqual(failed_sel["reason"], "verified_final_failed")
        self.assertFalse(failed_sel["eligibleForGrading"])
        self.assertEqual(sc.update_scorecard(
            db3, "1", as_of="2026-12-02T13:00:00+00:00")["written"], 0)
        self.assertEqual(sc.scorecard(
            db3, "1", as_of="2026-12-02T13:00:00+00:00")["recordCount"], 0)

    def test_late_appearance_dnp_correction_historical_readonly_and_no_zero(self):
        db = self._db("timeline.db")
        tgc.setup_scorecard_forecast(
            db, game="g1", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            known="2026-12-05T10:00:00+00:00", pts=10)
        # Requested cutoff before the appearance was known: never grade.
        before = sc.update_scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(before["written"], 0)
        self.assertEqual(before["pendingInputs"], 0)
        card_before = sc.scorecard(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(card_before["recordCount"], 0)
        self.assertEqual(card_before["pendingFinalsExcluded"], 1)
        self.assertEqual(card_before["nonAppearancesExcluded"], 0)
        eval_before = ev.evaluate(db, "1", as_of="2026-12-03T12:00:00+00:00")
        self.assertEqual(eval_before["models"], [])
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)

        # Legacy appearance-only path remains valid without a coverage row.
        legacy_sel = fr.resolve_grading_evidence_at(
            db, game_ids=["g1"], player_id="p1",
            as_of="2026-12-05T12:00:00+00:00", scoring_weights={"pts": 1.0})
        self.assertEqual(legacy_sel["completionState"], "absent_legacy")
        self.assertTrue(legacy_sel["legacyAbsent"])
        self.assertTrue(legacy_sel["legacyCoverage"])
        self.assertTrue(legacy_sel["gradingAllowed"])
        self.assertEqual(legacy_sel["authoritativeFpts"], 10.0)

        # Verified completion becomes available Dec 6 12 -> grade at Dec 6 13.
        r1 = _archive_row(
            game="g1", player="p1", team="teamA", opponent="teamB", pts=10)
        fc.record_archive_success(
            db, season=2027, rows=[r1], team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 6),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        graded = sc.update_scorecard(db, "1", as_of="2026-12-06T13:00:00+00:00")
        self.assertEqual(graded["written"], 1)
        initial_card = sc.scorecard(db, "1", as_of="2026-12-06T13:00:00+00:00")
        initial_eval = ev.evaluate(db, "1", as_of="2026-12-06T13:00:00+00:00")
        self.assertEqual(initial_card["recordCount"], 1)
        self.assertEqual(initial_eval["models"][0]["playedGames"], 1)
        initial_crps = initial_card["models"][0]["crps"]
        self.assertEqual(initial_eval["models"][0]["crps"], initial_crps)
        self.assertEqual(db.execute(
            "SELECT actual_fpts FROM scorecard_records").fetchone()[0], 10.0)

        # Verified DNP correction: never fabricated zero, prior grade retained
        # only in append-only audit history and still readable as-of Dec 6.
        applied = fc.apply_official_final(
            db, tfc._schedule_game("g1", "2026-12-01"),
            tfc._payload(
                "g1", home_players=[tfc._dnp_player("p1")],
                away_players=[tfc._played_player("p2")]),
            _dt(2026, 12, 7))
        self.assertEqual(applied["status"], "ok")
        db.commit()
        dnp_update = sc.update_scorecard(
            db, "1", as_of="2026-12-07T13:00:00+00:00")
        self.assertEqual(dnp_update["written"], 0)
        self.assertEqual(dnp_update["recordsRemoved"], 1)
        self.assertEqual(dnp_update["recordsInvalidated"], 0)
        self.assertEqual(sc.scorecard(
            db, "1", as_of="2026-12-07T13:00:00+00:00")["recordCount"], 0)
        dnp_card = sc.scorecard(db, "1", as_of="2026-12-07T13:00:00+00:00")
        self.assertEqual(dnp_card["nonAppearancesExcluded"], 1)
        self.assertEqual(dnp_card["unavailableDraws"], 0)
        dnp_eval = ev.evaluate(db, "1", as_of="2026-12-07T13:00:00+00:00")
        self.assertEqual(dnp_eval["models"], [])
        self.assertEqual(dnp_eval["nonAppearancesExcluded"], 1)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        audit = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit, [
            ("current", None, 10.0),
            ("removed_nonappearance", "VERIFIED_NONAPPEARANCE", 10.0),
        ])

        # Historical as-of read remains byte/metric stable and read-only.
        counts_before = self._row_counts(db)
        historical_card = sc.scorecard(
            db, "1", as_of="2026-12-06T13:00:00+00:00")
        historical_eval = ev.evaluate(
            db, "1", as_of="2026-12-06T13:00:00+00:00")
        self.assertEqual(historical_card["recordCount"], 1)
        self.assertEqual(historical_card["models"][0]["crps"], initial_crps)
        self.assertEqual(historical_eval["models"][0]["playedGames"], 1)
        self.assertEqual(historical_eval["models"][0]["crps"], initial_crps)
        self.assertTrue(historical_card["historicalView"])
        self.assertTrue(historical_eval["historicalView"])
        self.assertEqual(historical_card["evaluationCutoff"],
                         "2026-12-06T13:00:00+00:00")
        self.assertGreater(
            service.ts(historical_card["evaluationExecutedAt"]),
            service.ts(historical_card["evaluationCutoff"]))
        self.assertEqual(self._row_counts(db), counts_before)

    def test_rescheduled_game_id_uses_canonical_completion(self):
        db = self._db("rescheduled.db")
        tp.store_test_boundaries(db)
        old_id = "0022600805"
        replacement = "0022600899"
        tp.store_schedule_test_revision(db, [
            tp.schedule_test_game(old_id, date="2026-12-11",
                                  tipoff="2026-12-11T22:00:00Z", week=8),
        ], "2026-12-01T00:00:00Z", source="nba_official_schedule")
        stamp = "2026-12-10T10:00:00+00:00"
        tp.lock_save_snapshot(db, stamp, tp.lock_snapshot(stamp, {
            "p1": [tp.lock_game(
                old_id, week=8, day="2026-12-11",
                tipoff="2026-12-11T22:00:00Z", draws=(10, 30),
                issued_at=stamp)]}, weights={"pts": 1.0}))
        tp.store_schedule_test_revision(db, [
            tp.schedule_test_game(
                replacement, date="2026-12-11",
                tipoff="2026-12-11T22:00:00Z",
                verified="2026-12-11T22:00:00Z", week=8,
                replacesGameId=old_id),
        ], "2026-12-12T00:00:00Z", source="nba_official_record")
        tp._save_appearances(db, [
            tp.lock_appearance(replacement, "2026-12-11", player="p1", pts=25)
        ], "2026-12-12T06:00:00+00:00")
        row = _archive_row(
            game=replacement, player="p1", team="teamA", opponent="teamB",
            day="2026-12-11", pts=25)
        fc.record_archive_success(
            db, season=2027, rows=[row], team_rows=[], closing_evidence=[],
            now=_dt(2026, 12, 12),
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        selection = fr.resolve_grading_evidence_at(
            db, requested_game_id=old_id, resolved_game_id=replacement,
            player_id="p1", as_of="2026-12-13T01:00:00+00:00",
            scoring_weights={"pts": 1.0})
        self.assertEqual(selection["requestedGameId"], old_id)
        self.assertEqual(selection["resolvedGameId"], replacement)
        self.assertEqual(selection["matchedGameId"], replacement)
        self.assertTrue(selection["gradingAllowed"])
        self.assertEqual(selection["completionState"], "complete")
        self.assertEqual(selection["authoritativeFpts"], 25.0)
        upd = sc.update_scorecard(db, "1", now=_dt(2026, 12, 13, 1))
        self.assertEqual(upd["written"], 1)
        card = sc.scorecard(db, "1", as_of="2026-12-13T01:00:00+00:00")
        self.assertEqual(card["recordCount"], 1)
        self.assertEqual(db.execute(
            """SELECT player, game, date, week, actual_fpts
               FROM scorecard_records WHERE league='1'""").fetchall(),
            [("p1", old_id, "2026-12-11", 8, 25.0)])
        evaluated = ev.evaluate(db, "1", as_of="2026-12-13T01:00:00+00:00")
        self.assertEqual([m["playedGames"] for m in evaluated["models"]], [1])
        self.assertEqual(card["models"][0]["crps"],
                         evaluated["models"][0]["crps"])

    def test_legacy_multiple_scoring_versions_and_missing_histogram(self):
        db = self._db("versions.db")
        for issued, model_version, scoring_version in (
                ("2026-11-30T12:00:00+00:00", "m1", "s1"),
                ("2026-11-30T13:00:00+00:00", "m2", "s2")):
            snapshot = tp.lock_snapshot(issued, {"p1": [tp.lock_game(
                "g1", week=8, day="2026-12-01",
                tipoff="2026-12-01T12:00:00+00:00", draws=(10, 30),
                issued_at=issued)]}, weights={"pts": 1.0},
                model=model_version, scoring=scoring_version)
            tp.lock_save_snapshot(db, issued, snapshot)
        tfc._seed_appearance(
            db, game="g1", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        upd = sc.update_scorecard(db, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(upd["written"], 2)
        card = sc.scorecard(db, "1", as_of="2026-12-02T13:00:00+00:00")
        evaluated = ev.evaluate(db, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(card["recordCount"], 2)
        self.assertEqual(
            sorted((m["scoringVersion"], m["modelVersion"],
                    m["playedGames"]) for m in evaluated["models"]),
            [("s1", "m1", 1), ("s2", "m2", 1)])
        card_crps = {m["scoringVersion"]: m["crps"] for m in card["models"]}
        eval_crps = {m["scoringVersion"]: m["crps"]
                     for m in evaluated["models"]}
        self.assertEqual(card_crps, eval_crps)
        raw_body = db.execute(
            "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
        ).fetchone()[0]
        expected_hash = hashlib.sha256(bytes(raw_body)).hexdigest()
        rows = db.execute(
            """SELECT scoring_version, model_version, actual_fpts, result_hash
               FROM scorecard_records ORDER BY scoring_version""").fetchall()
        self.assertEqual(rows, [
            ("s1", "m1", 10.0, expected_hash),
            ("s2", "m2", 10.0, expected_hash),
        ])

        # Verified completion + missing compact histogram is unavailable with
        # prior history retained, never regraded from a guessed value.
        db2 = self._db("missing-histogram.db")
        tgc.setup_scorecard_forecast(
            db2, game="g1", player="p1", weights={"pts": 1.0})
        tfc._seed_appearance(
            db2, game="g1", player="p1", day="2026-12-01",
            known="2026-12-02T10:00:00+00:00", pts=10)
        fc.catch_up_finals(
            db2, [tfc._schedule_game("g1", "2026-12-01")], _dt(2026, 12, 2),
            fetch=lambda game: tfc._payload("g1"))
        db2.commit()
        self.assertEqual(sc.update_scorecard(
            db2, "1", as_of="2026-12-02T13:00:00+00:00")["written"], 1)
        db2.execute("UPDATE scorecard_inputs SET draws=?", (b"not-a-draw-blob",))
        db2.execute("DELETE FROM scorecard_distribution_evidence")
        db2.execute("DELETE FROM snapshots")
        db2.commit()
        refreshed = sc.update_scorecard(
            db2, "1", as_of="2026-12-03T13:00:00+00:00")
        self.assertEqual(refreshed["written"], 0)
        self.assertEqual(refreshed["recordsInvalidated"], 1)
        self.assertEqual(refreshed["unavailableByReason"],
                         {"DISTRIBUTION_EVIDENCE_MISSING": 1})
        self.assertEqual(sc.scorecard(
            db2, "1", as_of="2026-12-03T13:00:00+00:00")["recordCount"], 0)
        evaluated2 = ev.evaluate(db2, "1", as_of="2026-12-03T13:00:00+00:00")
        self.assertEqual(
            [m["playedGames"] for m in evaluated2["models"]], [0])
        audit = db2.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit[-1], (
            "invalidated_evidence_missing",
            "DISTRIBUTION_EVIDENCE_MISSING", 10.0))
        self.assertEqual(db2.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)

    def test_threshold_grid_completion_gating_and_retention_protection(self):
        # Legacy history grid includes all four earlier played appearances.
        base = self._db("grid-legacy.db")
        history = [
            dict(tp.game_row("2026-11-29", pts=pts),
                 player=f"h{index}", game=f"h{index}")
            for index, pts in enumerate((10, 20, 30, 40))
        ]
        _save_appearances(base, history, "2026-11-29T12:00:00+00:00")
        tgc.setup_scorecard_forecast(
            base, game="g1", player="p1", weights={"pts": 1.0},
            issued="2026-12-01T12:00:00+00:00",
            tipoff="2026-12-02T12:00:00+00:00")
        _save_appearances(base, [dict(tp.game_row("2026-12-01", pts=25),
                                      player="p1", game="g1")],
                          "2026-12-02T12:00:00+00:00")
        base.commit()
        sc.update_scorecard(base, "1", as_of="2026-12-02T13:00:00+00:00")
        legacy_grid = sc.scorecard(
            base, "1", as_of="2026-12-02T13:00:00+00:00")["thresholds"][0]
        self.assertEqual(legacy_grid["basis"], "historical_quantiles")
        self.assertEqual(
            legacy_grid["scores"],
            sc.score_thresholds([10.0, 20.0, 30.0, 40.0], sc.GRID_QUANTILES))

        # Same history, but h3's game coverage is explicitly unverified
        # (unknown/non-final) before the forecast origin cutoff: its 40-point
        # legacy appearance must not choose the frozen threshold grid.
        gated = self._db("grid-gated.db")
        _save_appearances(gated, history, "2026-11-29T12:00:00+00:00")
        tgc.setup_scorecard_forecast(
            gated, game="g1", player="p1", weights={"pts": 1.0},
            issued="2026-12-01T12:00:00+00:00",
            tipoff="2026-12-02T12:00:00+00:00")
        _save_appearances(gated, [dict(tp.game_row("2026-12-01", pts=25),
                                       player="p1", game="g1")],
                          "2026-12-02T12:00:00+00:00")
        fc.sync_schedule_coverage(
            gated, [tfc._schedule_game("h3", "2026-11-29", status=0)],
            _dt(2026, 11, 30))
        gated.commit()
        sc.update_scorecard(gated, "1", as_of="2026-12-02T13:00:00+00:00")
        gated_grid = sc.scorecard(
            gated, "1", as_of="2026-12-02T13:00:00+00:00")["thresholds"][0]
        self.assertEqual(gated_grid["basis"], "historical_quantiles")
        self.assertEqual(gated_grid["basedThrough"], "2026-11-29")
        self.assertEqual(
            gated_grid["scores"],
            sc.score_thresholds([10.0, 20.0, 30.0], sc.GRID_QUANTILES))
        self.assertNotEqual(gated_grid["scores"], legacy_grid["scores"])
        # A later non-final coverage state after the cutoff does not leak
        # backwards into an earlier historical grid cutoff.
        base_counts = self._row_counts(base)
        historical = sc.scorecard(
            base, "1", as_of="2026-12-02T13:00:00+00:00")
        self.assertEqual(historical["thresholds"][0]["scores"],
                         legacy_grid["scores"])
        self.assertEqual(self._row_counts(base), base_counts)

        # Retention protects draws while final completion blocks scoring.
        partial = self._db("retention-pending.db")
        self._audit_partial_fixture(partial)
        self.assertEqual(sc.update_scorecard(
            partial, "1", as_of="2026-12-03T12:00:00+00:00")["written"], 0)
        from . import retention
        maintenance = retention.run_maintenance(
            partial, retention_days=7, now="2026-12-20T00:00:00+00:00",
            league="1", roster="7")
        self.assertEqual(maintenance["expiredInputs"], 0)
        self.assertEqual(maintenance["pendingInputsProtected"], 1)
        self.assertEqual(maintenance["unknownEvidenceInputsProtected"], 0)
        self.assertEqual(partial.execute(
            "SELECT COUNT(*) FROM scorecard_inputs WHERE draws_expired_at IS NOT NULL"
        ).fetchone()[0], 0)
        self.assertIsNotNone(partial.execute(
            "SELECT draws FROM scorecard_inputs").fetchone()[0])

    def test_cli_api_as_of_and_ordinary_consumers(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "cli-api.db"
        db = connect(path)
        try:
            self._audit_partial_fixture(db)
            cutoff = "2026-12-03T12:00:00+00:00"
            root = Path(__file__).resolve().parent.parent

            def run_cli(*args):
                proc = subprocess.run(
                    [sys.executable, "-B", "-m", "fantasy_projections",
                     "--db", str(path), *args],
                    cwd=str(root), capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(proc.stdout)

            cli_card = run_cli("scorecard", "--league", "1", "--as-of", cutoff)
            self.assertEqual(cli_card["recordCount"], 0)
            self.assertEqual(cli_card["completionBlockedByReason"],
                             {"verified_final_missing_player_status": 1})
            self.assertEqual(cli_card["evaluationCutoff"], cutoff)
            cli_eval = run_cli("evaluate", "--league", "1", "--as-of", cutoff)
            self.assertEqual(cli_eval["models"], [])
            self.assertEqual(cli_eval["completionBlockedByReason"],
                             {"verified_final_missing_player_status": 1})

            import importlib
            cli_main = importlib.import_module("fantasy_projections.__main__")
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0), cli_main.handler(str(path)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

            def get_json(url):
                connection = http.client.HTTPConnection(
                    "127.0.0.1", server.server_port)
                try:
                    connection.request("GET", url)
                    response = connection.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    connection.close()

            from urllib.parse import quote
            status, api_card = get_json(
                "/api/v1/leagues/1/scorecard?asOf=" + quote(cutoff))
            self.assertEqual(status, 200)
            self.assertEqual(api_card["recordCount"], 0)
            self.assertEqual(api_card["completionBlockedByReason"],
                             {"verified_final_missing_player_status": 1})
            status, api_eval = get_json(
                "/api/v1/leagues/1/evaluation?asOf=" + quote(cutoff))
            self.assertEqual(status, 200)
            self.assertEqual(api_eval["models"], [])
            self.assertEqual(api_eval["completionBlockedByReason"],
                             {"verified_final_missing_player_status": 1})
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
