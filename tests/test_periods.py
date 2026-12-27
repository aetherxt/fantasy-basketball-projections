"""Audit tests for reconciled quarter/period persistence (assignment A02a)."""
from __future__ import annotations

import copy
import importlib
import io
import json
import sqlite3
import sys
import unittest
from contextlib import contextmanager, redirect_stdout
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from fantasy_projections import closing, model, periods, replay_origin, service, sources
from fantasy_projections.service import connect, pack, unpack

BOX_FIELDS = ("tov", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
              "oreb", "dreb", "ast", "stl", "blk", "pf")
P1_DEFAULT = {"tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
              "ftm": 0, "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0,
              "blk": 0, "pf": 0}
P2_DEFAULT = {key: 0 for key in BOX_FIELDS}


def event(game_id, action_number, period, time, action_type, *, teams=("1", "2"),
          home_score=0, away_score=0, person_id=None, shot_value=None,
          is_field_goal=False, shot_result=None, pts=0, description="",
          sub_type=None):
    return {
        "game_id": game_id, "home_team_id": teams[0], "away_team_id": teams[1],
        "matches_box_score": True, "description": description, "sub_type": sub_type,
        "is_field_goal": is_field_goal, "shot_value": shot_value,
        "person_id": person_id, "shot_result": shot_result, "pts": pts,
        "action_id": action_number, "action_number": action_number,
        "period": period, "time": float(time), "home_score": home_score,
        "away_score": away_score, "action_type": action_type,
    }


def renumber(events):
    ordered = sorted(events, key=lambda item: (float(item["time"]), item["action_number"]))
    result = []
    for index, item in enumerate(ordered, 1):
        result.append({**item, "action_number": index, "action_id": index})
    return result


def default_events(game_id, teams=("1", "2"), home_score=2):
    return [
        event(game_id, 1, 1, 0.0, "period", teams=teams),
        event(game_id, 2, 1, 10.0, "Rebound", teams=teams, person_id="p1",
              description="REBOUND (Off:1 Def:0)"),
        event(game_id, 3, 2, 720.0, "period", teams=teams),
        event(game_id, 4, 3, 1440.0, "period", teams=teams),
        event(game_id, 5, 4, 2160.0, "period", teams=teams),
        event(game_id, 6, 4, 2600.0, "Made Shot", teams=teams, home_score=home_score,
              person_id="p1", shot_result="Made", shot_value=2, pts=2,
              is_field_goal=True),
        event(game_id, 7, 4, 2880.0, "period", teams=teams, home_score=home_score),
    ]


SYNTHETIC_NAMES = {"p1": "Player One", "p2": "Player Two", "p3": "Player Three"}


def add_full_count_game(builder, game_id, day, *, complete_team=False):
    """Add a game whose home player p1 has all six verified period counts."""
    events = renumber([
        event(game_id, 1, 1, 0.0, "period"),
        event(game_id, 2, 1, 10.0, "Rebound", person_id="p1",
              description="REBOUND (Off:1 Def:0)"),
        event(game_id, 3, 1, 20.0, "Rebound", person_id="p1",
              description="REBOUND (Off:1 Def:1)"),
        event(game_id, 4, 1, 30.0, "", person_id="p1",
              description="Player One STEAL (1 STL)"),
        event(game_id, 5, 1, 40.0, "", person_id="p1",
              description="Player One BLOCK (1 BLK)"),
        event(game_id, 6, 1, 50.0, "Turnover", person_id="p1",
              description="Player One Turnover"),
        event(game_id, 7, 2, 720.0, "period"),
        event(game_id, 8, 2, 800.0, "Made Shot", home_score=2,
              person_id="p3", shot_result="Made", shot_value=2, pts=2,
              is_field_goal=True,
              description="Player Three Made Shot (Player One 1 AST)"),
        event(game_id, 9, 3, 1440.0, "period", home_score=2),
        event(game_id, 10, 4, 2160.0, "period", home_score=2),
        event(game_id, 11, 4, 2600.0, "Made Shot", home_score=4,
              person_id="p1", shot_result="Made", shot_value=2, pts=2,
              is_field_goal=True),
        event(game_id, 12, 4, 2880.0, "period", home_score=4),
    ])
    day_value = date.fromisoformat(day)
    teammate = {"game_id": game_id, "player_id": "p3", "team_id": "1",
                "game_date": day_value, "opp_team_id": "2", "min": 48.0,
                "tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
                "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0, "stl": 0,
                "blk": 0, "pf": 0}
    builder.add_game(
        game_id, day, p1_box={"oreb": 1, "dreb": 1, "ast": 1, "stl": 1,
                              "blk": 1, "tov": 1},
        rotations={"p1": [(0.0, 2880.0, True)],
                   "p2": [(0.0, 2580.0, True)],
                   "p3": [(0.0, 2880.0, True)]},
        events=events, extra_player_rows=[teammate],
        complete_team=complete_team)
    return builder


class ArchiveBuilder:
    """Small multi-game synthetic archive writer for period audit tests."""

    def __init__(self):
        self.tables = {table: [] for table in sources.TABLES}

    def add_game(self, game_id, day, *, teams=("1", "2"), p1_box=None, p2_box=None,
                 p1_min=48.0, p2_min=43.0, rotations="default", events=None,
                 include_events=True, include_rotations=True, home_score=2,
                 include_team_logs=True, extra_player_rows=(), complete_team=False):
        day_value = date.fromisoformat(day)
        p1 = {**P1_DEFAULT, **(p1_box or {})}
        p2 = {**P2_DEFAULT, **(p2_box or {})}
        self.tables["player_game_logs"].extend([
            {"game_id": game_id, "player_id": "p1", "team_id": teams[0],
             "game_date": day_value, "opp_team_id": teams[1], "min": float(p1_min), **p1},
            {"game_id": game_id, "player_id": "p2", "team_id": teams[1],
             "game_date": day_value, "opp_team_id": teams[0], "min": float(p2_min), **p2},
            *extra_player_rows,
        ])
        if include_rotations:
            if rotations == "default":
                rotations = {
                    "p1": [(0.0, p1_min * 60.0, True)],
                    "p2": [(0.0, p2_min * 60.0, True)],
                }
            else:
                rotations = dict(rotations)
        filler_rotations = {}
        if complete_team:
            # D31 physically plausible participation: pad each side with
            # deterministic bench rows so every team has 5+ played players
            # and duration * 5 team minutes.  Fillers carry zero box stats
            # and full valid stints so period/closing evidence is unchanged
            # in shape for the original players.
            event_rows = (events if events is not None
                          else default_events(game_id, teams, home_score))
            duration_seconds = 2880.0
            if include_events:
                max_period = max((int(item.get("period") or 4)
                                  for item in event_rows), default=4)
                duration_seconds = 2880.0 + max(0, max_period - 4) * 300.0
            duration_minutes = duration_seconds / 60.0
            for team, opponent, side in ((teams[0], teams[1], "home"),
                                         (teams[1], teams[0], "away")):
                existing = [item for item in self.tables["player_game_logs"]
                            if item["game_id"] == game_id
                            and str(item["team_id"]) == str(team)
                            and float(item.get("min") or 0) > 0]
                used = sum(float(item["min"]) for item in existing)
                remaining = duration_minutes * 5.0 - used
                need = max(0, 5 - len(existing))
                if remaining > 0:
                    need = max(need, int(-(-remaining // duration_minutes)))
                if need <= 0:
                    continue
                left = remaining
                for index in range(need):
                    take = min(duration_minutes, left)
                    left -= take
                    player = f"{side}_fill_{index + 1}"
                    self.tables["player_game_logs"].append({
                        "game_id": game_id, "player_id": player,
                        "team_id": team, "game_date": day_value,
                        "opp_team_id": opponent, "min": round(take, 4),
                        **dict(P2_DEFAULT)})
                    filler_rotations[player] = [(0.0, take * 60.0, True)]
        if include_events:
            self.tables["game_events"].extend(
                events if events is not None else default_events(game_id, teams, home_score))
        if include_rotations:
            for player_id, stints in {**rotations, **filler_rotations}.items():
                for start, end, matches in stints:
                    self.tables["game_rotations"].append({
                        "game_id": game_id, "player_id": player_id,
                        "in_time": float(start), "out_time": float(end),
                        "matches_box_score": bool(matches),
                    })
        if include_team_logs:
            for team, opponent, off, dfn in ((teams[0], teams[1], 110.0, 108.0),
                                             (teams[1], teams[0], 108.0, 110.0)):
                self.tables["team_game_logs"].append({
                    "game_id": game_id, "team_id": team, "opp_team_id": opponent,
                    "game_date": day_value, "pace": 100.0, "off_rating": off,
                    "def_rating": dfn, "poss": 100.0, "fga": 45.0, "fgm": 20.0,
                    "fta": 10.0, "tov": 12.0,
                })
        return self

    def write(self, directory, season):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for table in sources.TABLES:
            target = directory / f"fantasy-{table}-{season}.parquet"
            rows = self.tables[table]
            if rows:
                pq.write_table(pa.Table.from_pylist(rows), target)
            elif target.exists():
                target.unlink()
        return directory


def archive_paths(directory, season):
    directory = Path(directory)
    return {table: directory / f"fantasy-{table}-{season}.parquet"
            for table in sources.TABLES
            if (directory / f"fantasy-{table}-{season}.parquet").is_file()}


def load_rows(directory, season, now, same_day_finals=()):
    return sources.load_archive(archive_paths(directory, season), now,
                                set(same_day_finals), return_evidence=True)


def strip_periods(row):
    old = copy.deepcopy(row)
    for key in ("quarter", "periodCounts", "periodEvidence", "closing",
                "disciplineVerified", "starter"):
        old.pop(key, None)
    old.pop("teamGame", None)
    return old


def old_played_rows(rows):
    return [strip_periods(row) for row in rows if float(row.get("min") or 0) > 0]


def resolved_histories(db, origin, target_date):
    index = replay_origin.EvidenceIndex(db)
    evidence = index.evidence(
        origin, target_date=target_date, policy="strict",
        scoring_weights={"pts": 1.0}, scoring_provenance="test_explicit",
        calibration_mode="none", include_team=False, include_role_events=False,
        include_injuries=False, include_schedule=False)
    return evidence["histories"], evidence


class PeriodEvidenceTest(unittest.TestCase):
    def test_old_snapshot_import_asof_boundary_and_model_inputs(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            builder = ArchiveBuilder()
            for index in range(10):
                day = (date(2026, 12, 1) + timedelta(days=index)).isoformat()
                add_full_count_game(builder, f"00226000{index + 1:02d}", day,
                                    complete_team=True)
            builder.write(archive, 2027)
            old_issued = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)
            import_now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
            db = connect(tmp / "periods.sqlite3")
            try:
                with patch.object(sources, "player_directory",
                                  return_value=SYNTHETIC_NAMES):
                    archive_rows, _, _, _ = load_rows(archive, 2027, import_now)
                    old_rows = old_played_rows(archive_rows)
                    self.assertEqual(len(old_rows), 110)
                    service._save_appearances(db, old_rows, old_issued.isoformat())
                    db.commit()
                    reports, states = service._import_archive(
                        db, (2027,), import_now, archive, False, set())
                state = states[0]
                self.assertEqual(state["status"], "ok")
                self.assertEqual(state["periodFeatureVersion"], periods.PERIOD_FEATURE_VERSION)
                self.assertEqual(state["periodSource"], periods.PERIOD_SOURCE)
                self.assertTrue(service._period_archive_complete(state))
                coverage = state["periodCoverage"]
                self.assertEqual(coverage["playedRows"], 110)
                self.assertEqual(coverage["quarterRows"], 110)
                self.assertEqual(coverage["periodCountRows"], 110)
                self.assertEqual(coverage["availableFrom"], import_now.isoformat())
                self.assertEqual(coverage["quarterStatusCounts"], {"verified": 110})
                self.assertEqual(coverage["periodCountStatusCounts"], {"verified": 110})
                self.assertEqual(coverage["overtimeRows"], 0)

                current = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game='0022600001' AND player='p1'"
                ).fetchone()[0])
                self.assertEqual(len(current["quarter"]), 5)
                self.assertEqual(set(current["periodCounts"]), set(periods.PERIOD_COUNTS))
                self.assertEqual(current["periodEvidence"]["featureVersion"],
                                 periods.PERIOD_FEATURE_VERSION)
                self.assertEqual(current["periodEvidence"]["quarter"], {"status": "verified"})
                self.assertEqual(current["periodEvidence"]["periodCounts"]["status"], "verified")
                history = db.execute(
                    "SELECT known_from, known_until, body FROM appearance_revisions "
                    "WHERE game='0022600001' AND player='p1'").fetchall()
                self.assertEqual(len(history), 1)
                self.assertEqual(history[0][0], old_issued.isoformat())
                self.assertEqual(history[0][1], import_now.isoformat())
                old_body = unpack(history[0][2])
                self.assertNotIn("quarter", old_body)
                self.assertNotIn("periodCounts", old_body)
                self.assertNotIn("periodEvidence", old_body)
                self.assertEqual(old_body["date"], "2026-12-01")
                first = db.execute(
                    "SELECT first_known_from FROM appearance_coverage "
                    "WHERE game='0022600001' AND player='p1'").fetchone()[0]
                self.assertEqual(first, old_issued.isoformat())

                # An origin strictly before the observation cannot see the new
                # period feature revision; the exact observation instant can.
                before = datetime(2026, 12, 12, 11, 59, 59, tzinfo=timezone.utc)
                histories_before, evidence_before = resolved_histories(
                    db, before, "2026-12-13")
                self.assertEqual(len(histories_before["p1"]), 10)
                for row in histories_before["p1"]:
                    self.assertNotIn("quarter", row)
                    self.assertNotIn("periodCounts", row)
                    self.assertNotIn("periodEvidence", row)
                profiles_before = model.make_profile(
                    histories_before["p1"], "1", date(2026, 12, 13))
                self.assertNotIn("rates", profiles_before)
                self.assertEqual(profiles_before.get("quarterGames"), 0)
                self.assertFalse(profiles_before.get("countParameters"))
                self.assertEqual(
                    evidence_before["appearanceProvenance"]["revisionRowsSelected"], 110)
                self.assertEqual(
                    evidence_before["appearanceProvenance"]["currentRowsSelected"], 0)

                histories_after, evidence_after = resolved_histories(
                    db, import_now, "2026-12-13")
                self.assertEqual(len(histories_after["p1"]), 10)
                for row in histories_after["p1"]:
                    self.assertEqual(len(row["quarter"]), 5)
                    self.assertEqual(set(row["periodCounts"]), set(periods.PERIOD_COUNTS))
                    self.assertEqual(row["periodEvidence"]["quarter"]["status"], "verified")
                self.assertEqual(
                    evidence_after["appearanceProvenance"]["currentRowsSelected"], 110)
                self.assertEqual(
                    evidence_after["appearanceProvenance"]["revisionRowsSelected"], 0)
                profile = model.make_profile(histories_after["p1"], "1", date(2026, 12, 13))
                self.assertEqual(profile["quarterGames"], 10)
                self.assertEqual(set(profile["countParameters"]), set(periods.PERIOD_COUNTS))
                self.assertEqual(profile["countGames"], {
                    stat: 10 for stat in periods.PERIOD_COUNTS})
                # Resolved new-origin rows reach the actual quarter/joint model inputs.
                weights = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 1.5,
                           "blk": 1.5, "to": -1.0, "fg3m": 0.5}
                game = {"id": "target", "date": "2026-12-13", "home": "1",
                        "away": "2", "tipoff": "2026-12-13T00:00:00Z", "week": 10}
                player = {"id": "p1", "team": "1", "nbaTeamId": "1"}
                results = model.forecast(
                    player, game, histories_after["p1"], weights, None, n=32,
                    calibration={"boxScoreCountStats": list(periods.PERIOD_COUNTS)},
                    joint_config={"enabled": True, "mode": "joint",
                                  "countStats": list(periods.PERIOD_COUNTS)})
                self.assertTrue(results["jointSimulator"]["appliedToProjection"])
                self.assertEqual(results["jointSimulator"]["reason"],
                                 "JOINT_RANK_REORDER_APPLIED")
            finally:
                db.close()

    def test_repeat_import_static_preserved_metadata_and_idempotence(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game = "0022600001"
            ArchiveBuilder().add_game(game, "2026-12-01",
                                      complete_team=True).write(archive, 2027)
            db = connect(tmp / "repeat.sqlite3")
            try:
                first = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = service._import_archive(db, (2027,), first, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                body1 = db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0]
                revisions1 = db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                self.assertEqual(revisions1, 0)
                closing_observed = db.execute(
                    "SELECT observed_at FROM closing_evidence WHERE game=?", (game,)).fetchone()[0]
                meta1 = service._get(db, "archive:2027")

                # Byte-identical repeat import at the same observation time.
                _, states = service._import_archive(db, (2027,), first, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertEqual(db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                                 revisions1)
                self.assertEqual(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0], body1)
                self.assertEqual(service._get(db, "archive:2027"), meta1)

                # A later observation of the same unchanged archive appends no
                # duplicate appearance revision.
                later = first + timedelta(minutes=10)
                _, states = service._import_archive(db, (2027,), later, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertEqual(db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                                 revisions1)
                self.assertEqual(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0], body1)
                self.assertEqual(db.execute(
                    "SELECT observed_at FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0], closing_observed)

                # A correction whose event stream is missing must not erase
                # verified period groups; preserved metadata is static so a
                # repeat observation produces no new revision.
                ArchiveBuilder().add_game(
                    game, "2026-12-01", include_events=False,
                    complete_team=True).write(archive, 2027)
                third = later + timedelta(minutes=10)
                _, states = service._import_archive(db, (2027,), third, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                current = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertEqual(len(current["quarter"]), 5)
                self.assertEqual(set(current["periodCounts"]), set(periods.PERIOD_COUNTS))
                evidence = current["periodEvidence"]
                self.assertTrue(evidence["quarter"]["preserved"])
                self.assertEqual(evidence["quarter"]["preservedFrom"],
                                 {"featureVersion": periods.PERIOD_FEATURE_VERSION,
                                  "source": periods.PERIOD_SOURCE})
                self.assertEqual(evidence["quarter"]["incomingStatus"], "missing")
                self.assertEqual(evidence["quarter"]["incomingReasons"], ["missing_events"])
                self.assertTrue(evidence["periodCounts"]["preservedStats"])
                self.assertEqual(evidence["periodCounts"]["preservedStats"],
                                 list(periods.PERIOD_COUNTS))
                self.assertEqual(evidence["periodCounts"]["incomingStatus"], "missing")
                # Incoming archive metadata is honest about the missing groups.
                self.assertEqual(states[0]["quarterRows"], 0)
                self.assertEqual(states[0]["periodCountRows"], 0)
                self.assertFalse(service._period_archive_complete(states[0]))
                revisions2 = db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                self.assertEqual(revisions2, 11)
                old_body = unpack(db.execute(
                    "SELECT body FROM appearance_revisions WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertEqual(old_body, unpack(body1))

                fourth = third + timedelta(minutes=10)
                _, states = service._import_archive(db, (2027,), fourth, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0], revisions2)
                again = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertEqual(again, current)
            finally:
                db.close()

    def test_corrected_game_revision_chain_and_incompatible_box_drop(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game = "0022600001"
            ArchiveBuilder().add_game(game, "2026-12-01",
                                      complete_team=True).write(archive, 2027)
            db = connect(tmp / "corrected.sqlite3")
            try:
                first = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                service._import_archive(db, (2027,), first, archive, False, set())
                original = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertAlmostEqual(sum(cell["seconds"] for cell in original["quarter"]),
                                       2880.0)
                self.assertEqual(original["periodCounts"]["tov"], [0, 0, 0, 0, 0])

                # Corrected box: 46 minutes and one turnover in period 2.
                corrected_events = [
                    *default_events(game),
                    event(game, 8, 2, 900.0, "Turnover", person_id="p1",
                          description="Turnover"),
                ]
                ArchiveBuilder().add_game(
                    game, "2026-12-01", p1_box={"tov": 1}, p1_min=46.0,
                    rotations={"p1": [(0.0, 2760.0, True)],
                               "p2": [(0.0, 2580.0, True)]},
                    events=renumber(corrected_events),
                    complete_team=True).write(archive, 2027)
                second = first + timedelta(minutes=10)
                _, states = service._import_archive(db, (2027,), second, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                corrected = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertEqual(corrected["tov"], 1)
                self.assertAlmostEqual(corrected["min"], 46.0)
                self.assertAlmostEqual(sum(cell["seconds"] for cell in corrected["quarter"]),
                                       2760.0)
                self.assertEqual(corrected["periodCounts"]["tov"], [0, 1, 0, 0, 0])
                self.assertEqual(corrected["periodEvidence"]["quarter"], {"status": "verified"})
                self.assertEqual(corrected["periodEvidence"]["periodCounts"]["status"], "verified")
                self.assertIn("closing", corrected)
                history = db.execute(
                    "SELECT known_from, known_until, body FROM appearance_revisions "
                    "WHERE game=? AND player='p1' ORDER BY known_from", (game,)).fetchall()
                self.assertEqual(len(history), 1)
                old_row = unpack(history[0][2])
                self.assertEqual(old_row, original)
                self.assertEqual((history[0][0], history[0][1]),
                                 (first.isoformat(), second.isoformat()))
                # Old origin resolves the corrected revision; the prior origin
                # resolves the original pre-correction body.
                histories_old, _ = resolved_histories(
                    db, second - timedelta(seconds=1), "2026-12-03")
                self.assertEqual(histories_old["p1"][0]["tov"], 0)
                self.assertAlmostEqual(
                    sum(cell["seconds"] for cell in histories_old["p1"][0]["quarter"]),
                    2880.0)
                histories_new, _ = resolved_histories(db, second, "2026-12-03")
                self.assertEqual(histories_new["p1"][0]["tov"], 1)
                self.assertEqual(histories_new["p1"][0]["periodCounts"]["tov"],
                                 [0, 1, 0, 0, 0])

                # A later missing-period correction with an incompatible box
                # line must not preserve the stale 46-minute period groups.
                ArchiveBuilder().add_game(
                    game, "2026-12-01", p1_box={"tov": 1}, p1_min=40.0,
                    include_events=False, include_rotations=False,
                    complete_team=True).write(archive, 2027)
                third = second + timedelta(minutes=10)
                _, states = service._import_archive(db, (2027,), third, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                dropped = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertNotIn("quarter", dropped)
                self.assertNotIn("periodCounts", dropped)
                self.assertEqual(dropped["periodEvidence"]["quarter"]["status"], "missing")
                self.assertEqual(dropped["periodEvidence"]["quarter"]["reasons"],
                                 ["missing_rotation_stints"])
                revisions = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0]
                self.assertEqual(revisions, 2)
            finally:
                db.close()

    def test_missing_vs_observed_zero_and_overtime_aggregation(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            builder = ArchiveBuilder()
            builder.add_game("0022600001", "2026-12-01")  # observed zero p2
            builder.add_game("0022600002", "2026-12-02", include_events=False)
            builder.add_game("0022600003", "2026-12-03", include_events=False,
                             include_rotations=False)
            ot_events = renumber([
                event("0022600004", 1, 1, 0.0, "period"),
                event("0022600004", 2, 1, 10.0, "Rebound", person_id="p1",
                      description="REBOUND (Off:1 Def:0)"),
                event("0022600004", 3, 2, 720.0, "period"),
                event("0022600004", 4, 3, 1440.0, "period"),
                event("0022600004", 5, 4, 2160.0, "period"),
                event("0022600004", 6, 4, 2600.0, "Made Shot", home_score=2,
                      person_id="p1", shot_result="Made", shot_value=2,
                      pts=2, is_field_goal=True),
                event("0022600004", 7, 5, 2880.0, "period", home_score=2),
                event("0022600004", 8, 5, 3000.0, "Made Shot", home_score=4,
                      person_id="p1", shot_result="Made", shot_value=2,
                      pts=2, is_field_goal=True),
                event("0022600004", 9, 5, 3180.0, "period", home_score=4),
            ])
            builder.add_game(
                "0022600004", "2026-12-04", p1_box={"pts": 4, "fgm": 2, "fga": 2},
                p1_min=53.0, p2_min=48.0,
                rotations={"p1": [(0.0, 3180.0, True)],
                           "p2": [(0.0, 2880.0, True)]},
                events=ot_events)
            builder.write(archive, 2027)
            rows, _, _, _ = load_rows(
                archive, 2027, datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc))
            by_key = {(row["game"], row["player"]): row for row in rows}

            # Observed zero: valid events/stints and all-zero box -> verified zero arrays.
            zero = by_key[("0022600001", "p2")]
            self.assertEqual(zero["periodEvidence"]["quarter"], {"status": "verified"})
            self.assertEqual(zero["periodEvidence"]["periodCounts"],
                             {"status": "verified", "stats": list(periods.PERIOD_COUNTS)})
            self.assertEqual(len(zero["quarter"]), 5)
            self.assertTrue(all(cell["seconds"] > 0 for cell in zero["quarter"][:4]))
            self.assertEqual(zero["quarter"][4]["seconds"], 0.0)
            self.assertTrue(all(cell["attempts"] == [0, 0, 0]
                                and cell["makes"] == [0, 0, 0] for cell in zero["quarter"]))
            self.assertEqual(set(zero["periodCounts"]), set(periods.PERIOD_COUNTS))
            for stat in periods.PERIOD_COUNTS:
                self.assertEqual(zero["periodCounts"][stat], [0, 0, 0, 0, 0])

            # Missing events: no period arrays are fabricated as zeros.
            missing = by_key[("0022600002", "p1")]
            self.assertNotIn("quarter", missing)
            self.assertNotIn("periodCounts", missing)
            self.assertEqual(missing["periodEvidence"]["quarter"],
                             {"status": "missing", "reasons": ["missing_events"]})
            self.assertEqual(missing["periodEvidence"]["periodCounts"],
                             {"status": "missing", "stats": [],
                              "reasons": ["missing_events"]})
            missing_stints = by_key[("0022600003", "p1")]
            self.assertNotIn("quarter", missing_stints)
            self.assertNotIn("periodCounts", missing_stints)
            self.assertEqual(missing_stints["periodEvidence"]["quarter"],
                             {"status": "missing", "reasons": ["missing_rotation_stints"]})

            # Overtime exposure/shots/counts aggregate into cell index 4.
            overtime = by_key[("0022600004", "p1")]
            quarter = overtime["quarter"]
            self.assertEqual(len(quarter), 5)
            self.assertEqual([cell["seconds"] for cell in quarter],
                             [720.0, 720.0, 720.0, 720.0, 300.0])
            self.assertEqual(quarter[3]["attempts"], [1, 0, 0])
            self.assertEqual(quarter[4]["attempts"], [1, 0, 0])
            self.assertEqual(quarter[4]["makes"], [1, 0, 0])
            self.assertEqual(overtime["periodCounts"]["oreb"], [1, 0, 0, 0, 0])
            self.assertEqual(overtime["periodCounts"]["tov"], [0, 0, 0, 0, 0])
            self.assertEqual(overtime["periodEvidence"]["quarter"], {"status": "verified"})
            self.assertEqual(overtime["periodEvidence"]["periodCounts"]["status"], "verified")
            self.assertIn("closing", overtime)
            summary = periods.period_coverage_summary(rows)
            self.assertEqual(summary["overtimeRows"], 1)
            self.assertEqual(summary["overtimeGames"], 1)

    def test_partial_counts_rejected_stints_and_trade_preservation(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            builder = ArchiveBuilder()
            # Box assist without an event assist: counts partial, quarter survives
            # even though closing is rejected for event/box reconciliation.
            builder.add_game("0022600001", "2026-12-01", p1_box={"ast": 1})
            # Missing p1 stints.
            builder.add_game(
                "0022600002", "2026-12-02",
                rotations={"p2": [(0.0, 2580.0, True)]})
            # Overlapping stints reject p1 without dropping p2.
            builder.add_game(
                "0022600003", "2026-12-03",
                rotations={"p1": [(0.0, 2880.0, True), (100.0, 200.0, True)],
                           "p2": [(0.0, 2580.0, True)]})
            # Reconciliation-flag failure: structural fallback preserves periods
            # for p1 while closing is withheld only from p1.
            builder.add_game(
                "0022600004", "2026-12-04",
                rotations={"p1": [(0.0, 2880.0, False)],
                           "p2": [(0.0, 2580.0, True)]})
            builder.write(archive, 2027)
            rows, _, _, evidence = load_rows(
                archive, 2027, datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc))
            by_key = {(row["game"], row["player"]): row for row in rows}
            evidence_by_game = {item["game"]: item for item in evidence}

            partial = by_key[("0022600001", "p1")]
            self.assertEqual(partial["periodEvidence"]["quarter"], {"status": "verified"})
            self.assertIn("quarter", partial)
            group = partial["periodEvidence"]["periodCounts"]
            self.assertEqual(group["status"], "partial")
            self.assertEqual(group["stats"], ["oreb", "dreb", "stl", "blk", "tov"])
            self.assertEqual(group["statReasons"], {"ast": "period_count_total_mismatch"})
            self.assertEqual(set(partial["periodCounts"]),
                             {"oreb", "dreb", "stl", "blk", "tov"})
            self.assertNotIn("ast", partial["periodCounts"])
            # A non-shot box mismatch does not fabricate closing or period zeros;
            # the verified quarter and partial counts remain independently usable.
            self.assertEqual(evidence_by_game["0022600001"]["status"], "reconciled")
            self.assertEqual(by_key[("0022600001", "p2")]["periodEvidence"]
                             ["periodCounts"]["status"], "verified")

            missing_stint = by_key[("0022600002", "p1")]
            self.assertNotIn("quarter", missing_stint)
            self.assertEqual(missing_stint["periodEvidence"]["quarter"],
                             {"status": "missing", "reasons": ["missing_rotation_stints"]})
            self.assertEqual(by_key[("0022600002", "p2")]["periodEvidence"]["quarter"],
                             {"status": "verified"})
            self.assertIn("closing", by_key[("0022600002", "p2")])

            overlap = by_key[("0022600003", "p1")]
            self.assertNotIn("quarter", overlap)
            self.assertNotIn("periodCounts", overlap)
            self.assertEqual(overlap["periodEvidence"]["quarter"],
                             {"status": "rejected", "reasons": ["overlapping_stints"]})
            self.assertEqual(by_key[("0022600003", "p2")]["periodEvidence"]["quarter"],
                             {"status": "verified"})

            fallback = by_key[("0022600004", "p1")]
            self.assertIn("quarter", fallback)
            self.assertEqual(fallback["periodEvidence"]["quarter"]["status"], "verified")
            self.assertEqual(fallback["periodEvidence"]["periodCounts"]["status"], "verified")
            self.assertNotIn("closing", fallback)
            self.assertIn("closing", by_key[("0022600004", "p2")])

            # Trade/team correction on an incoming observation that lacks
            # period evidence preserves old verified groups and records provenance.
            old = copy.deepcopy(by_key[("0022600002", "p2")])
            incoming = copy.deepcopy(old)
            incoming["team"], incoming["opponent"] = "9", "4"
            for key in ("quarter", "periodCounts", "periodEvidence", "closing"):
                incoming.pop(key, None)
            merged = periods.merge_archive_row(old, incoming)
            self.assertEqual((merged["team"], merged["opponent"]), ("9", "4"))
            self.assertEqual(merged["quarter"], old["quarter"])
            self.assertEqual(merged["periodCounts"], old["periodCounts"])
            evidence_out = merged["periodEvidence"]
            self.assertEqual(evidence_out["featureVersion"], periods.PERIOD_FEATURE_VERSION)
            self.assertTrue(evidence_out["quarter"]["preserved"])
            self.assertEqual(evidence_out["quarter"]["preservedFrom"],
                             {"featureVersion": periods.PERIOD_FEATURE_VERSION,
                              "source": periods.PERIOD_SOURCE})
            self.assertEqual(evidence_out["quarter"]["incomingStatus"], "missing")
            self.assertEqual(evidence_out["periodCounts"]["incomingStatus"], "missing")
            self.assertEqual(evidence_out["periodCounts"]["preservedStats"],
                             list(periods.PERIOD_COUNTS))
            # The old row itself remains untouched (revision safety).
            self.assertIn("periodEvidence", old)
            self.assertEqual(old["team"], "2")

    def test_backdated_archive_observation_does_not_inherit_later_periods(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive-b01"
            builder = ArchiveBuilder()
            add_full_count_game(builder, "0022600001", "2026-12-01")
            add_full_count_game(builder, "0022600002", "2026-12-02")
            builder.write(archive, 2027)
            t3 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
            t2 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
            db = connect(tmp / "backdated-periods.sqlite3")
            try:
                with patch.object(sources, "player_directory",
                                  return_value=SYNTHETIC_NAMES):
                    rows, _, _, _ = load_rows(archive, 2027, t3)
                archive_rows = rows
                full = {(row["game"], row["player"]): copy.deepcopy(row)
                        for row in archive_rows}
                service._save_appearances(db, archive_rows, t3.isoformat())
                db.commit()
                later_body = unpack(db.execute(
                    """SELECT body FROM appearances
                       WHERE game='0022600001' AND player='p1'""").fetchone()[0])
                self.assertIn("quarter", later_body)
                self.assertIn("periodCounts", later_body)
                plain = strip_periods(full[("0022600001", "p1")])
                summary = service._save_appearances(
                    db, [plain], t2.isoformat(), verified_backdated=True)
                self.assertEqual(summary["backdated"], 1)
                # Resolved backdated body stays observation-local: no later
                # quarter/period, closing, discipline or starter fields.
                current = unpack(db.execute(
                    """SELECT body FROM appearances
                       WHERE game='0022600001' AND player='p1'""").fetchone()[0])
                self.assertIn("quarter", current)
                self.assertIn("periodCounts", current)
                t2_origin = (t2 + timedelta(hours=1)).isoformat()
                histories_before, evidence_before = resolved_histories(
                    db, t2_origin, "2026-12-10")
                row_before = next(
                    row for row in histories_before["p1"]
                    if row["game"] == "0022600001")
                for absent in ("quarter", "periodCounts", "periodEvidence",
                               "closing", "disciplineVerified", "starter"):
                    self.assertNotIn(absent, row_before)
                self.assertGreaterEqual(
                    evidence_before["appearanceProvenance"]
                    ["revisionRowsSelected"], 1)
                t3_origin = (t3 + timedelta(hours=1)).isoformat()
                histories_after, _ = resolved_histories(
                    db, t3_origin, "2026-12-10")
                row_after = next(
                    row for row in histories_after["p1"]
                    if row["game"] == "0022600001")
                self.assertIn("quarter", row_after)
                self.assertIn("periodCounts", row_after)
                self.assertTrue(row_after.get("disciplineVerified"))
            finally:
                db.close()

    def test_backfill_dry_run_repeat_include_missing_replace_and_unrelated_fields(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            builder = ArchiveBuilder()
            builder.add_game("0022600001", "2026-12-01")
            builder.add_game("0022600002", "2026-12-02")
            # Game 3 has a missing event stream so its incoming period evidence
            # is missing/rejected for exercise of include-missing/replace.
            builder.add_game("0022600003", "2026-12-03", include_events=False)
            builder.write(archive, 2027)
            first = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
            archive_rows, _, _, _ = load_rows(archive, 2027, first)
            by_key = {(row["game"], row["player"]): row for row in archive_rows}
            old_issued = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
            old_rows = old_played_rows(archive_rows)
            for row in old_rows:
                row["starter"] = False
                row["closing"] = {"marker": "keep-me"}
                row["customTag"] = "preserve-unrelated"
            # Game 1 copy supplies verified legacy period arrays for game 3 p1
            # (identical box line) to exercise preserve vs replace.
            legacy_source = copy.deepcopy(by_key[("0022600001", "p1")])
            for row in old_rows:
                if row["game"] == "0022600003" and row["player"] == "p1":
                    row["quarter"] = copy.deepcopy(legacy_source["quarter"])
                    row["periodCounts"] = copy.deepcopy(legacy_source["periodCounts"])
                if row["game"] == "0022600002" and row["player"] == "p2":
                    row["min"] = 40.0  # box-line mismatch guard
            db = connect(tmp / "backfill.sqlite3")
            try:
                service._save_appearances(db, old_rows, old_issued.isoformat())
                service._put(db, "archive:2027", {"marker": "unchanged"})
                db.commit()
                bodies_before = {key: body for key, body in db.execute(
                    "SELECT game||':'||player, body FROM appearances")}
                revisions_before = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]

                dry = service.backfill_period_evidence(
                    db, seasons=[2027], archive_dir=archive, now=first,
                    offline=True, dry_run=True)
                self.assertTrue(dry["dryRun"])
                self.assertEqual(dry["issued"], first.isoformat())
                self.assertEqual(dry["totals"]["wouldPatchRows"], 3)
                self.assertEqual(dry["totals"]["patchedRows"], 0)
                self.assertEqual(dry["totals"]["matchedRows"], 6)
                self.assertEqual(dry["totals"]["skippedBoxLineMismatch"], 1)
                self.assertEqual(dry["totals"]["skippedMissingExisting"], 0)
                self.assertEqual(dry["totals"]["skippedMissingEvidence"], 2)
                self.assertEqual(
                    {key: body for key, body in db.execute(
                        "SELECT game||':'||player, body FROM appearances")}, bodies_before)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    revisions_before)
                self.assertEqual(service._get(db, "archive:2027"), {"marker": "unchanged"})

                # Real targeted backfill at first: only verified box-matching rows,
                # preserving unrelated fields and legacy period evidence on skipped rows.
                result = service.backfill_period_evidence(
                    db, seasons=[2027], archive_dir=archive, now=first, offline=True)
                self.assertEqual(result["issued"], first.isoformat())
                self.assertFalse(result["dryRun"])
                entry = result["seasons"][0]
                self.assertEqual(entry["status"], "ok")
                self.assertEqual(entry["archiveRows"], 6)
                self.assertEqual(entry["playedRows"], 6)
                self.assertEqual(entry["matchedRows"], 6)
                self.assertEqual(entry["skippedBoxLineMismatch"], 1)
                # Missing evidence: game 2? verified; game 3 p1 missing but legacy; p2?
                # game 3 p2 incoming has periodEvidence missing (blocked by box match yes)
                # so skippedMissingEvidence counts those without include-missing.
                self.assertEqual(entry["skippedMissingEvidence"], 2)
                self.assertEqual(entry["wouldPatchRows"], 3)
                self.assertEqual(entry["patchedRows"], 3)
                self.assertEqual(entry["verifiedQuarterRows"], 3)
                self.assertEqual(entry["verifiedPeriodCountRows"], 3)
                for key in ("0022600001:p1", "0022600001:p2", "0022600002:p1"):
                    row = unpack(db.execute(
                        "SELECT body FROM appearances WHERE game||':'||player=?",
                        (key,)).fetchone()[0])
                    self.assertIn("quarter", row)
                    self.assertEqual(row["periodEvidence"]["featureVersion"],
                                     periods.PERIOD_FEATURE_VERSION)
                    self.assertEqual(row["starter"], False)
                    self.assertEqual(row["closing"], {"marker": "keep-me"})
                    self.assertEqual(row["customTag"], "preserve-unrelated")
                    self.assertEqual(row["min"], unpack(bodies_before[key])["min"])
                # Legacy game 3 p1 kept its existing verified arrays untouched; only
                # game 2 p2 got skipped for mismatch, game 3 p2 skipped missing.
                legacy_untouched = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game='0022600003' AND player='p1'"
                ).fetchone()[0])
                self.assertEqual(legacy_untouched["quarter"], legacy_source["quarter"])
                self.assertEqual(legacy_untouched["periodCounts"], legacy_source["periodCounts"])
                self.assertNotIn("periodEvidence", legacy_untouched)
                # Archive metadata input is not modified by targeted backfill.
                self.assertEqual(service._get(db, "archive:2027"), {"marker": "unchanged"})
                revisions_after_first = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                self.assertEqual(revisions_after_first, revisions_before + 3)
                coverage = db.execute(
                    "SELECT first_known_from FROM appearance_coverage "
                    "WHERE game='0022600001' AND player='p1'").fetchone()[0]
                self.assertEqual(coverage, old_issued.isoformat())

                # Repeating at a later observation is idempotent: no duplicate
                # revision and deterministic evidence metadata.
                second = first + timedelta(minutes=10)
                bodies_after = {key: body for key, body in db.execute(
                    "SELECT game||':'||player, body FROM appearances")}
                repeat = service.backfill_period_evidence(
                    db, seasons=[2027], archive_dir=archive, now=second, offline=True)
                entry2 = repeat["seasons"][0]
                self.assertEqual(entry2["patchedRows"], 0)
                self.assertEqual(entry2["wouldPatchRows"], 0)
                self.assertEqual(entry2["unchangedRows"], 3)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    revisions_after_first)
                self.assertEqual({key: body for key, body in db.execute(
                    "SELECT game||':'||player, body FROM appearances")}, bodies_after)

                # include_missing merges provenance for the missing row while
                # preserving its verified legacy period groups.
                third = second + timedelta(minutes=10)
                included = service.backfill_period_evidence(
                    db, seasons=[2027], archive_dir=archive, now=third,
                    offline=True, include_missing=True)
                entry3 = included["seasons"][0]
                self.assertEqual(entry3["patchedRows"], 2)
                merged = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game='0022600003' AND player='p1'"
                ).fetchone()[0])
                self.assertEqual(merged["quarter"], legacy_source["quarter"])
                self.assertEqual(merged["periodCounts"], legacy_source["periodCounts"])
                self.assertEqual(merged["starter"], False)
                self.assertEqual(merged["closing"], {"marker": "keep-me"})
                evidence_out = merged["periodEvidence"]
                self.assertTrue(evidence_out["quarter"]["preserved"])
                self.assertEqual(evidence_out["quarter"]["preservedFrom"],
                                 {"featureVersion": "legacy-unversioned",
                                  "source": "existing-appearance-row"})
                self.assertEqual(evidence_out["quarter"]["incomingStatus"], "missing")
                self.assertEqual(evidence_out["periodCounts"]["incomingStatus"], "missing")
                self.assertEqual(merged["closing"], {"marker": "keep-me"})

                # replace_period_fields explicitly drops stale period groups when
                # incoming evidence is missing/unreconciled.
                fourth = third + timedelta(minutes=10)
                replaced = service.backfill_period_evidence(
                    db, seasons=[2027], archive_dir=archive, now=fourth,
                    offline=True, include_missing=True, replace_period_fields=True)
                entry4 = replaced["seasons"][0]
                self.assertEqual(entry4["patchedRows"], 1)
                dropped = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game='0022600003' AND player='p1'"
                ).fetchone()[0])
                self.assertNotIn("quarter", dropped)
                self.assertNotIn("periodCounts", dropped)
                self.assertEqual(dropped["periodEvidence"]["quarter"]["status"], "missing")
                self.assertEqual(dropped["periodEvidence"]["periodCounts"]["status"], "missing")
                self.assertEqual(dropped["closing"], {"marker": "keep-me"})

                # Naive timestamps and offline without archive fail loudly.
                with self.assertRaises(ValueError):
                    service.backfill_period_evidence(
                        db, seasons=[2027], archive_dir=archive,
                        now=datetime(2026, 12, 4, 12, 0), offline=True)
                with self.assertRaises(ValueError):
                    service.backfill_period_evidence(
                        db, seasons=[2027], now=first, offline=True)
            finally:
                db.close()

    def test_savepoint_and_archive_import_rollback(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            ArchiveBuilder().add_game("0022600001", "2026-12-01").write(archive, 2027)
            now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
            archive_rows, _, _, _ = load_rows(archive, 2027, now)
            old = old_played_rows(archive_rows)
            db = connect(tmp / "savepoint.sqlite3")
            try:
                issued = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                service._save_appearances(db, old, issued.isoformat())
                db.commit()
                db.execute(
                    "CREATE TRIGGER fail_bad BEFORE INSERT ON appearances "
                    "WHEN NEW.player='bad' BEGIN SELECT RAISE(ABORT,'boom'); END")
                db.commit()
                good = dict(old[0], status="changed")
                bad = dict(old[0], player="bad", status="changed")
                before_current = list(db.execute(
                    "SELECT game,player,body,known_from FROM appearances ORDER BY player"))
                before_revisions = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                before_coverage = list(db.execute(
                    "SELECT * FROM appearance_coverage ORDER BY player"))
                with self.assertRaises(sqlite3.IntegrityError):
                    service._save_appearances(
                        db, [good, bad], (issued + timedelta(minutes=5)).isoformat())
                self.assertEqual(list(db.execute(
                    "SELECT game,player,body,known_from FROM appearances ORDER BY player")),
                    before_current)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    before_revisions)
                self.assertEqual(list(db.execute(
                    "SELECT * FROM appearance_coverage ORDER BY player")),
                    before_coverage)
                # No open savepoint remains and the connection is still usable.
                self.assertEqual(db.execute("SELECT 1").fetchone()[0], 1)
                db.rollback()
            finally:
                db.close()

            # Archive import rollback: a closing-evidence failure rolls back
            # appearances, team games, closing evidence and archive metadata.
            db = connect(tmp / "archive-rollback.sqlite3")
            try:
                with patch.object(service, "_save_closing_evidence",
                                  side_effect=ValueError("boom")):
                    _, states = service._import_archive(
                        db, (2027,), now, archive, False, set())
                self.assertEqual(states[0]["status"], "unavailable")
                self.assertIn("boom", states[0]["error"])
                for table in ("appearances", "appearance_revisions",
                              "appearance_coverage", "team_games", "closing_evidence"):
                    self.assertEqual(db.execute(
                        f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0, table)
                self.assertIsNone(service._get(db, "archive:2027"))
            finally:
                db.close()

    def test_archive_metadata_completeness_audit_refresh_and_cli(self):
        legacy = {"status": "ok", "season": 2026, "rows": 10,
                  "quarterRows": 8, "periodCountRows": 8, "teamRows": 2,
                  "through": "2026-04-12"}
        self.assertFalse(periods.period_archive_complete(legacy))
        coverage = periods.period_coverage_summary([{
            "game": "g1", "player": "p1", "date": "2026-12-01", "min": 48.0,
            "quarter": [*[{"seconds": 720.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                          for _ in range(4)],
                        {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}],
            "periodCounts": {stat: [0, 0, 0, 0, 0] for stat in periods.PERIOD_COUNTS},
            "periodEvidence": {"featureVersion": periods.PERIOD_FEATURE_VERSION,
                               "source": periods.PERIOD_SOURCE,
                               "quarter": {"status": "verified"},
                               "periodCounts": {"status": "verified",
                                                "stats": list(periods.PERIOD_COUNTS)}},
        }])
        complete_meta = {"periodFeatureVersion": periods.PERIOD_FEATURE_VERSION,
                         "periodSource": periods.PERIOD_SOURCE,
                         "quarterRows": coverage["quarterRows"],
                         "periodCountRows": coverage["periodCountRows"],
                         "periodCoverage": coverage}
        self.assertTrue(periods.period_archive_complete(complete_meta))
        self.assertFalse(periods.period_archive_complete(
            {**complete_meta, "quarterRows": 0}))
        self.assertFalse(periods.period_archive_complete(
            {**complete_meta, "periodFeatureVersion": "old"}))
        self.assertFalse(periods.period_archive_complete(
            {**complete_meta, "periodCoverage": {**coverage, "periodCountRows": 9}}))
        empty_ok = {**complete_meta, "quarterRows": 0, "periodCountRows": 0,
                    "periodCoverage": {**coverage, "playedRows": 0,
                                       "quarterRows": 0, "periodCountRows": 0}}
        self.assertTrue(periods.period_archive_complete(empty_ok))
        self.assertFalse(periods.period_archive_complete(
            {**empty_ok, "periodCoverage": {**empty_ok["periodCoverage"],
                                           "playedRows": 1}}))

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            ArchiveBuilder().add_game("0022500001", "2026-01-01",
                                      complete_team=True).write(archive, 2026)
            ArchiveBuilder().add_game("0022600001", "2026-12-01",
                                      complete_team=True).write(archive, 2027)
            db = connect(tmp / "audit.sqlite3")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = service._import_archive(
                    db, (2026, 2027), now, archive, False, set())
                self.assertTrue(service._period_archive_complete(states[0]))
                self.assertTrue(service._period_archive_complete(states[1]))
                meta = service._get(db, "archive:2026")
                self.assertTrue(meta["periodCoverage"]["quarterRows"] > 0)
                self.assertEqual(meta["periodCoverage"]["availableFrom"], now.isoformat())

                audit = service.period_audit(db)
                self.assertEqual(audit["featureVersion"], periods.PERIOD_FEATURE_VERSION)
                self.assertEqual(audit["current"]["playedRows"], 22)
                self.assertEqual(audit["current"]["quarterRows"], 22)
                self.assertEqual(audit["current"]["periodCountRows"], 22)
                self.assertEqual(audit["current"]["quarterGames"], 2)
                self.assertEqual(audit["current"]["periodCountGames"], 2)
                self.assertEqual(audit["current"]["quarterStatusCounts"], {"verified": 22})
                self.assertEqual(audit["current"]["periodCountStatusCounts"], {"verified": 22})
                self.assertEqual(audit["current"]["evidenceRows"], 22)
                self.assertEqual(audit["current"]["currentFeatureRows"], 22)
                self.assertEqual(audit["current"]["knownFromRange"],
                                 {"from": now.isoformat(), "to": now.isoformat()})
                self.assertEqual(audit["revisions"]["rows"], 0)
                self.assertEqual(audit["revisions"]["rowsWithQuarter"], 0)
                self.assertEqual(len(audit["archives"]), 2)
                self.assertTrue(all(item["periodArchiveComplete"]
                                    for item in audit["archives"]))
                self.assertEqual(audit["archives"][0]["periodCoverage"]["playedRows"], 11)

                # Same additive diagnostics are exposed by closing_audit.
                closing_result = service.closing_audit(db)
                self.assertEqual(closing_result["periods"], audit)

                # Refresh-path staleness: legacy period metadata for the
                # non-current season forces a requested reimport; complete
                # current metadata is skipped as saved.
                tampered = {key: value for key, value in meta.items()
                            if key not in {"periodFeatureVersion", "periodSource",
                                           "periodCoverage"}}
                service._put(db, "archive:2026", tampered)
                db.commit()
                self.assertFalse(service._period_archive_complete(tampered))
                calls = []

                @contextmanager
                def fake_archive_files(season, supplied):
                    calls.append(season)
                    yield archive_paths(archive, season)

                with patch.object(service.sources, "archive_files", fake_archive_files):
                    _, refreshed = service._import_archive(
                        db, (2026, 2027), now + timedelta(minutes=5), None, False, set())
                self.assertIn(2026, calls)
                self.assertEqual(refreshed[0]["status"], "ok")
                self.assertEqual(refreshed[1]["status"], "ok")
                self.assertTrue(service._period_archive_complete(
                    service._get(db, "archive:2026")))
                calls.clear()
                with patch.object(service.sources, "archive_files", fake_archive_files):
                    _, refreshed = service._import_archive(
                        db, (2026, 2027), now + timedelta(minutes=10), None, False, set())
                self.assertEqual(calls, [2027])
                self.assertEqual(refreshed[0]["status"], "saved")
                self.assertEqual(refreshed[1]["status"], "ok")

                # CLI JSON surface for period-audit and dry-run period-backfill.
                db_path = tmp / "cli.sqlite3"
                cli_db = connect(db_path)
                try:
                    service._save_appearances(
                        cli_db, old_played_rows(load_rows(
                            archive, 2027, now)[0]), now.isoformat())
                    cli_db.commit()
                finally:
                    cli_db.close()
                cli_main = importlib.import_module("fantasy_projections.__main__")
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(db_path), "period-audit"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    cli_audit = json.loads(buffer.getvalue())
                self.assertEqual(cli_audit["current"]["playedRows"], 11)
                self.assertEqual(cli_audit["current"]["quarterRows"], 0)
                self.assertEqual(cli_audit["revisions"]["rowsWithQuarter"], 0)
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(db_path), "period-backfill",
                        "--season", "2027", "--archive-dir", str(archive),
                        "--now", "2026-12-02T12:00:00+00:00", "--offline",
                        "--dry-run"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    backfill = json.loads(buffer.getvalue())
                self.assertTrue(backfill["dryRun"])
                self.assertEqual(backfill["seasons"][0]["wouldPatchRows"], 11)
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(db_path), "period-backfill",
                        "--season", "2027", "--archive-dir", str(archive),
                        "--now", "2026-12-02T12:00:00", "--offline"]):
                    with self.assertRaises(ValueError):
                        cli_main.cli()
            finally:
                db.close()

    def test_validation_helpers_and_merge_period_patch_edges(self):
        row = {
            "date": "2026-12-01", "game": "g", "player": "p", "team": "1",
            "min": 32.0, "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 3,
            "ftm": 2, "fta": 2, "oreb": 2, "dreb": 3, "ast": 4, "stl": 1,
            "blk": 1, "tov": 2,
        }
        cell = {"seconds": 480.0, "attempts": [2, 1, 0], "makes": [1, 0, 0]}
        row["quarter"] = [
            copy.deepcopy(cell),
            {"seconds": 480.0, "attempts": [2, 1, 1], "makes": [1, 1, 1]},
            {"seconds": 480.0, "attempts": [1, 1, 1], "makes": [1, 0, 1]},
            {"seconds": 480.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
        ]
        self.assertEqual(periods.validate_quarter(row), (True, None))
        bad_total = copy.deepcopy(row)
        bad_total["quarter"][0]["attempts"][0] += 1
        self.assertEqual(periods.validate_quarter(bad_total),
                         (False, "quarter_shot_totals_mismatch"))
        bad_makes = copy.deepcopy(row)
        bad_makes["quarter"][1]["makes"][0] = 3
        self.assertEqual(periods.validate_quarter(bad_makes),
                         (False, "quarter_makes_exceed_attempts"))
        bad_exposure = copy.deepcopy(row)
        bad_exposure["quarter"][0]["seconds"] += 5.0
        self.assertEqual(periods.validate_quarter(bad_exposure),
                         (False, "quarter_exposure_mismatch"))
        self.assertEqual(periods.validate_quarter({**row, "quarter": None}),
                         (False, "missing_quarter"))
        row["periodCounts"] = {
            "oreb": [2, 0, 0, 0, 0], "dreb": [0, 3, 0, 0, 0],
            "ast": [0, 0, 4, 0, 0], "stl": [0, 0, 0, 1, 0],
            "blk": [0, 0, 1, 0, 0], "tov": [0, 0, 0, 0, 1],
        }
        status, stats, reasons, stat_reasons = periods.period_counts_status(row)
        self.assertEqual(status, "partial")
        self.assertEqual(stats, ["oreb", "dreb", "ast", "stl", "blk"])
        self.assertEqual(stat_reasons, {"tov": "period_count_total_mismatch"})
        row["periodCounts"]["tov"] = [0, 0, 0, 2, 0]
        status, stats, _, _ = periods.period_counts_status(row)
        self.assertEqual(status, "verified")
        self.assertEqual(stats, list(periods.PERIOD_COUNTS))
        zero_exposure = {**row, "quarter": [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(5)]}
        zero_exposure["periodCounts"] = {
            "oreb": [1, 0, 0, 0, 0], "dreb": [0, 0, 0, 0, 0],
            "ast": [0, 0, 0, 0, 0], "stl": [0, 0, 0, 0, 0],
            "blk": [0, 0, 0, 0, 0], "tov": [0, 0, 0, 0, 0],
        }
        self.assertEqual(periods.validate_period_stat(
            zero_exposure, "oreb", [2, 0, 0, 0, 0], [0, 0, 0, 0, 0]),
            (False, "period_count_without_exposure"))
        rejected = copy.deepcopy(row)
        rejected["periodCounts"] = {
            stat: [0, 0, 0, 0, 0] for stat in periods.PERIOD_COUNTS}
        status, stats, _, stat_reasons = periods.period_counts_status(rejected)
        self.assertEqual(status, "rejected")
        self.assertEqual(stats, [])
        self.assertEqual(set(stat_reasons.values()), {"period_count_total_mismatch"})
        missing = copy.deepcopy(row)
        missing.pop("periodCounts")
        self.assertEqual(periods.period_counts_status(missing)[0], "missing")

        # box_line_matches rejects date/min/shooting/count changes and accepts exact copies.
        incoming = {key: row[key] for key in (
            "date", "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
            "oreb", "dreb", "ast", "stl", "blk", "tov")}
        self.assertTrue(periods.box_line_matches(row, incoming))
        self.assertFalse(periods.box_line_matches(row, {**incoming, "ast": 5}))
        self.assertFalse(periods.box_line_matches(row, {**incoming, "min": 31.0}))
        self.assertFalse(periods.box_line_matches(row, {**incoming, "date": "2026-12-02"}))
        # Targeted patch preserves unrelated fields even when incoming differs.
        old = {"game": "g", "player": "p", "date": "2026-12-01", "min": 32.0,
               "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 3, "ftm": 2, "fta": 2,
               "oreb": 2, "dreb": 3, "ast": 4, "stl": 1, "blk": 1, "tov": 2,
               "starter": False, "closing": {"marker": 1}, "team": "old"}
        fresh = {key: old[key] for key in old if key not in {
            "starter", "closing", "team"}}
        fresh["quarter"] = copy.deepcopy(row["quarter"])
        fresh["periodCounts"] = copy.deepcopy(row["periodCounts"])
        fresh["periodEvidence"] = {
            "featureVersion": periods.PERIOD_FEATURE_VERSION,
            "source": periods.PERIOD_SOURCE,
            "quarter": {"status": "verified"},
            "periodCounts": {"status": "verified",
                             "stats": list(periods.PERIOD_COUNTS)},
        }
        fresh["team"] = "incoming-ignored"
        merged = periods.merge_period_patch(old, fresh)
        self.assertEqual(merged["team"], "old")
        self.assertEqual(merged["starter"], False)
        self.assertEqual(merged["closing"], {"marker": 1})
        self.assertEqual(merged["quarter"], fresh["quarter"])
        self.assertEqual(merged["periodEvidence"]["quarter"], {"status": "verified"})
        # Non-period payload leaves the row untouched.
        self.assertEqual(periods.merge_period_patch(old, {"status": "dnp"}), old)
        # Legacy rows without evidence metadata keep plain archive replacement semantics.
        self.assertEqual(periods.merge_archive_row({"a": 1}, {"a": 2}), {"a": 2})


if __name__ == "__main__":
    unittest.main()
